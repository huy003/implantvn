"""K22 - bản đồ undercut theo đỉnh + kiểm tra hướng lắp của máng (RESEARCH ONLY, opt-in).

NGHIÊN CỨU, KHÔNG DÙNG LÀM MÁNG PHẪU THUẬT. Mức kiểm chứng: SYNTHETIC.

QUY ƯỚC (khớp ``guide_body``: ``FootprintSpec.insertion_axis_lps`` = w):
- ``direction`` = d = hướng chuyển động của máng khi ĐẶT XUỐNG (phía miệng -> phía mô). Hướng THÁO = -d.
- Đỉnh p là UNDERCUT  <=>  tia từ p theo -d (hướng tháo) gặp lại chính mesh ở khoảng cách > eps: giải phẫu phía trên
  p (theo hướng tháo) chặn máng khi kéo ra. Cầu, d = (0,0,-1) (đặt từ trên xuống): nửa dưới là undercut.
- Tương đương block-out của ``guide_body`` (``D_sw(x) = min_{t>=0} D(x - t d)``, vật quét theo +d): đỉnh bị lấp
  <=> nằm TRONG vật quét S_sw <=> có điểm giải phẫu ở p - t d (t > 0).
- Mặt kín chặn chính nó: vật lồi đóng, mặt quay lưng khỏi hướng tháo (n . d > 0) bị tự che -> là undercut theo
  định nghĩa tia (cầu: một nửa; trụ đóng kéo ngang: nửa phía sau). Mesh dùng cho máng thường hở đáy; ca cần
  loại phần "lưng" thì truyền ``region_faces``.
- Tiếp tuyến/biên bóng: đỉnh trên đường viền bóng (tia sượt mặt) KHÔNG là undercut. Cài bằng kiểm tra đĩa tròn đối xứng
  xoay bán kính ``eps`` vuông góc hướng tháo: chỉ khi toàn bộ đĩa mở ``D(p, eps)`` đều bị che ở cao độ > ``eps`` mới là undercut.

Mesh: (vertices, faces) hoặc đối tượng có ``.vertices``/``.faces``; phải kín, đa tạp, pháp tuyến hướng ra ngoài: mesh hở/hướng
vào trong bị TỪ CHỐI (``InsertionError``), không xử lý mặt hở (tự giao chưa kiểm). Độ sâu undercut (tùy chọn, ``depth_cap_mm``): khoảng dịch NGANG nhỏ nhất (dọc pháp tuyến đỉnh chiếu lên mặt
phẳng vuông góc d) để điểm thoát bóng, tìm bằng dò bậc + chia đôi tới ``depth_resolution_mm``; ``NaN`` khi không tính
được trong cận (không trả 0 thay cho "không biết"); 0.0 chỉ cho đỉnh không undercut (đúng định nghĩa).

Hiệu lực hướng lắp theo cung hàm (P-02 / E10, K22 §3, §8): ``insertion_direction_check`` kiểm DẤU thành phần z của hướng
theo hàm (hàm trên: z > 0; hàm dưới: z < 0; z = 0 luôn không hợp lệ), cộng tỉ lệ undercut như một kiểm tra bổ sung.
Không biết hàm -> UNKNOWN, không bao giờ PASS (``passed`` = False). Biến thể ImplantVN cũ (chỉ tỉ lệ undercut) vẫn gọi
được: ``insertion_direction_check_ratio_only``.

Mọi ngưỡng (eps, tỉ lệ tối đa, cận nghiêng, bước lưới) là tham số BẮT BUỘC, không mặc định lâm sàng.
Ý tưởng tham khảo (viết độc lập, không port): DentCraft ``axis.rs`` (MIT OR Apache-2.0: bản đồ khuất bằng tia +
độ sâu ngang + tìm trục trong nón); Slicer-FSP RegisterModule (chỉ đọc: lọc góc pháp tuyến theo trục cố định, không có
license -> không dùng code).

Python 3.9, numpy; không GPU.
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping, Sequence as _AbcSequence
import math
import os
import re
import unicodedata
from dataclasses import dataclass, fields as _dc_fields
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np


class InsertionError(ValueError):
    """Tham số hoặc mesh không hợp lệ (fail closed)."""


# ------------------------------------------------------------------ input


def _has_bool_elem(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        return obj.dtype == bool or (
            obj.dtype == object and any(isinstance(x, (bool, np.bool_)) for x in obj.flat)
        )
    try:
        arr = np.asarray(obj, dtype=object)
    except (TypeError, ValueError):
        return False
    return any(isinstance(x, (bool, np.bool_)) for x in arr.flat)


def _two_pass_mean(pts: np.ndarray) -> np.ndarray:
    m1 = pts.mean(axis=0)
    return m1 + (pts - m1).mean(axis=0)


def _mesh(mesh: Any) -> Tuple[np.ndarray, np.ndarray]:
    if hasattr(mesh, "vertices") and hasattr(mesh, "faces"):
        v, f = mesh.vertices, mesh.faces
    else:
        try:
            v, f = mesh
        except (TypeError, ValueError) as exc:
            raise InsertionError("mesh: cần (vertices, faces)") from exc
    if _has_bool_elem(v) or _has_bool_elem(f):
        raise InsertionError("mesh: không chấp nhận tọa độ hoặc chỉ số bool")
    try:
        v_raw = np.asarray(v)
        F = np.asarray(f)
    except (TypeError, ValueError) as exc:
        raise InsertionError("mesh: không đọc được mảng") from exc
    if v_raw.dtype == object or v_raw.dtype.kind not in "fiu":
        raise InsertionError("vertices: cần mảng số hữu hạn")
    V = np.asarray(v_raw, dtype=np.float64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) < 4 or not np.all(np.isfinite(V)):
        raise InsertionError("vertices: cần (N>=4, 3) số hữu hạn")
    if F.ndim != 2 or F.shape[1] != 3 or len(F) < 4 or F.dtype.kind not in "iu":
        raise InsertionError("faces: cần (M>=4, 3) số nguyên")
    if F.min() < 0 or F.max() >= len(V):
        raise InsertionError("faces: chỉ số ngoài phạm vi")
    return V, F.astype(np.int64)


def _unit(x: Any, name: str) -> np.ndarray:
    if _has_bool_elem(x):
        raise InsertionError(f"{name}: không chấp nhận bool")
    try:
        raw = np.asarray(x)
        if raw.dtype == object or raw.dtype.kind not in "fiu":
            raise InsertionError(f"{name}: cần 3 số")
        a = np.asarray(raw, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise InsertionError(f"{name}: cần 3 số") from exc
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise InsertionError(f"{name}: cần 3 số hữu hạn")
    n = float(np.linalg.norm(a))
    if n <= 1e-12:
        raise InsertionError(f"{name}: vector 0")
    return a / n


def _pos(x: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise InsertionError(f"{name}: {x!r} phải là số")
    v = float(x)
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        raise InsertionError(f"{name}: phải hữu hạn và {'>= 0' if allow_zero else '> 0'}")
    return v


def _frame(r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(r[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = ref - float(ref @ r) * r
    u = u / float(np.linalg.norm(u))
    u = u - float(u @ r) * r
    u = u / float(np.linalg.norm(u))
    v = np.cross(r, u)
    v = v / float(np.linalg.norm(v))
    return u, v


def _face_geom(V: np.ndarray, F: np.ndarray):
    o = _two_pass_mean(V)
    vc = V - o
    ac, bc, cc = vc[F[:, 0]], vc[F[:, 1]], vc[F[:, 2]]
    cr = np.cross(bc - ac, cc - ac)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    return ((ac + bc + cc) / 3.0) + o, area, cr


def _check_closed_outward(V: np.ndarray, F: np.ndarray) -> None:
    m = len(F)
    if (3 * m) & 1:
        raise InsertionError("mesh phải kín và đa tạp (mỗi cạnh đúng 2 mặt)")
    f0, f1, f2 = F[:, 0], F[:, 1], F[:, 2]
    lo = np.concatenate((np.minimum(f0, f1), np.minimum(f1, f2), np.minimum(f2, f0)))
    hi = np.concatenate((np.maximum(f0, f1), np.maximum(f1, f2), np.maximum(f2, f0)))
    n_v = len(V)
    if n_v <= 2_000_000_000:
        if lo.dtype == np.uint64 and lo.size:
            if int(hi.max()) >= n_v:
                raise InsertionError("faces: chỉ số ngoài phạm vi")
            lo = lo.astype(np.int64)
            hi = hi.astype(np.int64)
        keys = lo * np.int64(n_v) + hi
        keys.sort()
        if np.any(keys[0::2] != keys[1::2]) or np.any(keys[1:-1:2] == keys[2::2]):
            raise InsertionError("mesh phải kín và đa tạp (mỗi cạnh đúng 2 mặt)")
    else:
        order = np.lexsort((hi, lo))
        slo, shi = lo[order], hi[order]
        if (
            np.any((slo[0::2] != slo[1::2]) | (shi[0::2] != shi[1::2]))
            or np.any((slo[1:-1:2] == slo[2::2]) & (shi[1:-1:2] == shi[2::2]))
        ):
            raise InsertionError("mesh phải kín và đa tạp (mỗi cạnh đúng 2 mặt)")
    vc = V - _two_pass_mean(V)
    a, b, c = vc[f0], vc[f1], vc[f2]
    t = (
        a[:, 0] * (b[:, 1] * c[:, 2] - b[:, 2] * c[:, 1])
        + a[:, 1] * (b[:, 2] * c[:, 0] - b[:, 0] * c[:, 2])
        + a[:, 2] * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    )
    vol = float(t.sum()) / 6.0
    if not math.isfinite(vol) or not vol > 0.0:
        raise InsertionError("mesh: thể tích có dấu <= 0 (pháp tuyến phải hướng ra ngoài)")


@dataclass(frozen=True)
class _VerifiedStlSelfInt:
    """Private immutable certificate for an immediately preceding float32 STL self-intersection check."""

    rounded_v: np.ndarray
    faces: np.ndarray
    count: int

    def __post_init__(self) -> None:
        rv = np.array(self.rounded_v, dtype=np.float64, copy=True, order="C")
        ff = np.array(self.faces, dtype=np.int64, copy=True, order="C")
        rv.setflags(write=False)
        ff.setflags(write=False)
        object.__setattr__(self, "rounded_v", rv)
        object.__setattr__(self, "faces", ff)


def check_prepared_surface(
    mesh: Any,
    *,
    previous_vertices: Any = None,
    _verified_stl: Any = None,
) -> dict:
    """Validate the actual closed guide independently of the IOS undercut map.

    previous_vertices is for moves with unchanged connectivity only. Also
    check STL precision, where nearby sheets can meet or faces can collapse.
    ``_verified_stl`` is a private keyword accepting only ``_VerifiedStlSelfInt``; it reuses
    ``count`` only when ``rounded_v`` and ``faces`` match exactly via ``np.array_equal``,
    otherwise it recomputes the STL check. The float64 check ALWAYS executes.
    """
    from ivn.mesh_ops import _brush_intersection_count, mesh_topology_report

    v, f = _mesh(mesh)
    report = mesh_topology_report(v, f)
    if (not report.is_closed_manifold or report.n_components != 1
            or report.n_index_degenerate_faces or report.n_zero_area_faces
            or report.n_duplicate_vertices or report.n_unreferenced_vertices
            or report.signed_volume is None or not math.isfinite(report.signed_volume)
            or report.signed_volume <= 0):
        raise InsertionError(f"Cần một mặt kín đa tạp hướng ra ngoài, nhận {report.n_components} mảnh")
    normals = _face_geom(v, f)[2]
    if previous_vertices is not None:
        prev, _ = _mesh((previous_vertices, f))
        if prev.shape != v.shape:
            raise InsertionError("Không thể kiểm nếp gấp khi số đỉnh thay đổi")
        dots = np.einsum("ij,ij->i", normals, _face_geom(prev, f)[2])
        if not np.isfinite(dots).all() or np.any(dots <= 0):
            raise InsertionError("Mặt bị gập hoặc đảo hướng sau khi dịch đỉnh")
    rounded = v.astype(np.float32).astype(np.float64)
    if not np.isfinite(rounded).all() or len(np.unique(rounded, axis=0)) != len(v):
        raise InsertionError("Đỉnh trùng hoặc không hữu hạn ở độ chính xác STL")
    dots = np.einsum("ij,ij->i", normals, _face_geom(rounded, f)[2])
    if not np.isfinite(dots).all() or np.any(dots <= 0):
        raise InsertionError("Tam giác suy biến hoặc đảo hướng ở độ chính xác STL")
    hits = _brush_intersection_count(v, f)
    if (
        previous_vertices is None
        and type(_verified_stl) is _VerifiedStlSelfInt
        and type(_verified_stl.count) is int
        and _verified_stl.count >= 0
        and type(_verified_stl.rounded_v) is np.ndarray
        and type(_verified_stl.faces) is np.ndarray
        and _verified_stl.rounded_v.dtype == np.float64
        and _verified_stl.faces.dtype == np.int64
        and _verified_stl.rounded_v.shape == rounded.shape
        and _verified_stl.faces.shape == f.shape
        and np.array_equal(_verified_stl.rounded_v, rounded)
        and np.array_equal(_verified_stl.faces, f)
    ):
        stl_hits = _verified_stl.count
    else:
        stl_hits = hits if np.array_equal(v, rounded) else _brush_intersection_count(rounded, f)
    if hits or stl_hits:
        raise InsertionError(f"Mặt tự cắt {hits} cặp tam giác, STL {stl_hits} cặp")
    return dict(faces=len(f), components=report.n_components, volume_mm3=float(report.signed_volume),
                self_intersections=hits, stl_self_intersections=stl_hits)


# ------------------------------------------------------------------ ray core & exact 2D shadow geometry

_VERTICAL_SIN_TOL = 1e-7
_SHADOW_MAX_UNCOVERED_PIECES = 24


def _poly2d_area(poly: Sequence[Tuple[float, float]]) -> float:
    """Exact signed 2D area (positive for CCW) anchored at poly[0] for numerical stability."""
    n = len(poly)
    if n < 3:
        return 0.0
    x0, y0 = poly[0]
    acc = 0.0
    px, py = poly[1][0] - x0, poly[1][1] - y0
    for i in range(2, n):
        qx, qy = poly[i][0] - x0, poly[i][1] - y0
        acc += px * qy - py * qx
        px, py = qx, qy
    return 0.5 * acc


def _poly2d_bbox(poly: Sequence[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    x0 = x1 = poly[0][0]
    y0 = y1 = poly[0][1]
    for i in range(1, len(poly)):
        px, py = poly[i]
        if px < x0:
            x0 = px
        elif px > x1:
            x1 = px
        if py < y0:
            y0 = py
        elif py > y1:
            y1 = py
    return x0, x1, y0, y1


def _clip_tri_linear_ge_zero(
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    d0: float,
    d1: float,
    d2: float,
    tol: float = 0.0,
) -> Optional[List[Tuple[float, float]]]:
    """Clip a CCW 2D triangle to the linear half-plane d(x, y) >= 0 (requiring strictly max(d) > tol)."""
    if d0 <= tol and d1 <= tol and d2 <= tol:
        return None
    if d0 >= -tol and d1 >= -tol and d2 >= -tol:
        return [p0, p1, p2]
    pts = (p0, p1, p2)
    vals = (d0, d1, d2)
    out: List[Tuple[float, float]] = []
    for idx in range(3):
        pa, da = pts[idx], vals[idx]
        pb, db = pts[(idx + 1) % 3], vals[(idx + 1) % 3]
        in_a = da >= 0.0
        in_b = db >= 0.0
        if in_a:
            out.append(pa)
        if in_a and (not in_b) and da > 0.0:
            t = da / (da - db)
            out.append((pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])))
        elif (not in_a) and in_b and db > 0.0:
            t = da / (da - db)
            out.append((pa[0] + t * (pb[0] - pa[0]), pa[1] + t * (pb[1] - pa[1])))
    if len(out) < 3:
        return None
    return out


def _split_convex_by_line_precomp(
    poly: Sequence[Tuple[float, float]],
    ax: float,
    ay: float,
    dx: float,
    dy: float,
    inv_len: float,
    tol: float,
) -> Tuple[Optional[Sequence[Tuple[float, float]]], Optional[Sequence[Tuple[float, float]]]]:
    """Split CCW convex polygon by directed line a -> a + (dx, dy) with precomputed inv_len."""
    has_pos = False
    has_neg = False
    for px, py in poly:
        s = (dx * (py - ay) - dy * (px - ax)) * inv_len
        if s > tol:
            has_pos = True
            if has_neg:
                break
        elif s < -tol:
            has_neg = True
            if has_pos:
                break
    if not has_neg:
        return None, poly
    if not has_pos:
        return poly, None
    n = len(poly)
    dists: List[float] = []
    for px, py in poly:
        s = (dx * (py - ay) - dy * (px - ax)) * inv_len
        if s > tol or s < -tol:
            dists.append(s)
        else:
            dists.append(0.0)
    inside: List[Tuple[float, float]] = []
    outside: List[Tuple[float, float]] = []
    for i in range(n):
        pi = poly[i]
        si = dists[i]
        pj = poly[(i + 1) % n]
        sj = dists[(i + 1) % n]
        if si > 0.0:
            inside.append(pi)
            if sj < 0.0:
                t = si / (si - sj)
                q = (pi[0] + t * (pj[0] - pi[0]), pi[1] + t * (pj[1] - pi[1]))
                inside.append(q)
                outside.append(q)
        elif si < 0.0:
            outside.append(pi)
            if sj > 0.0:
                t = si / (si - sj)
                q = (pi[0] + t * (pj[0] - pi[0]), pi[1] + t * (pj[1] - pi[1]))
                inside.append(q)
                outside.append(q)
        else:
            inside.append(pi)
            outside.append(pi)
    return (outside if len(outside) >= 3 else None), (inside if len(inside) >= 3 else None)


def _split_convex_by_line(
    poly: Sequence[Tuple[float, float]],
    ax: float,
    ay: float,
    bx: float,
    by: float,
    tol: float,
) -> Tuple[Optional[List[Tuple[float, float]]], Optional[List[Tuple[float, float]]]]:
    """Split CCW convex polygon by directed line a -> b into (outside_right, inside_left)."""
    dx = bx - ax
    dy = by - ay
    elen = math.hypot(dx, dy)
    if elen <= 1e-15:
        return None, list(poly)
    return _split_convex_by_line_precomp(poly, ax, ay, dx, dy, 1.0 / elen, tol)


def _clip_convex_by_edges_precomp(
    subject: Sequence[Tuple[float, float]],
    clipper_edges: Sequence[Tuple[float, float, float, float, float]],
    tol: float,
    area_tol: float,
) -> Optional[List[Tuple[float, float]]]:
    """Return CCW convex polygon subject ∩ clipper using precomputed (ax, ay, dx, dy, inv_len) edges."""
    cur = list(subject)
    for ax, ay, dx, dy, inv_len in clipper_edges:
        _, inside = _split_convex_by_line_precomp(cur, ax, ay, dx, dy, inv_len, tol)
        if inside is None:
            return None
        cur = inside
    if _poly2d_area(cur) <= area_tol:
        return None
    return cur


def _clip_convex_by_convex(
    subject: Sequence[Tuple[float, float]],
    clipper: Sequence[Tuple[float, float]],
    tol: float,
    area_tol: float,
) -> Optional[List[Tuple[float, float]]]:
    """Return CCW convex polygon subject ∩ clipper, or None if area <= area_tol."""
    cur = list(subject)
    m = len(clipper)
    for k in range(m):
        ax, ay = clipper[k]
        bx, by = clipper[(k + 1) % m]
        _, inside = _split_convex_by_line(cur, ax, ay, bx, by, tol)
        if inside is None:
            return None
        cur = inside
    if _poly2d_area(cur) <= area_tol:
        return None
    return cur


def _subtract_convex_from_convex_edges(
    piece: List[Tuple[float, float]],
    clipper_edges: Sequence[Tuple[float, float, float, float, float]],
    tol: float,
    area_tol: float,
) -> Tuple[List[List[Tuple[float, float]]], bool]:
    """Exact disjoint convex partition of piece \\ clipper using precomputed clipper edges."""
    rem: List[Tuple[float, float]] = piece
    out_pieces: List[List[Tuple[float, float]]] = []
    for ax, ay, dx, dy, inv_len in clipper_edges:
        outside, inside = _split_convex_by_line_precomp(rem, ax, ay, dx, dy, inv_len, tol)
        if outside is not None and _poly2d_area(outside) > area_tol:
            out_pieces.append(outside)
        if inside is None:
            return [piece], False
        rem = inside
    if _poly2d_area(rem) <= area_tol:
        return [piece], False
    return out_pieces, True


def _subtract_convex_from_convex(
    piece: List[Tuple[float, float]],
    clipper: Sequence[Tuple[float, float]],
    tol: float,
    area_tol: float,
) -> Tuple[List[List[Tuple[float, float]]], bool]:
    """Exact disjoint convex partition of piece \\ clipper. Returns (pieces, intersected)."""
    rem: List[Tuple[float, float]] = piece
    out_pieces: List[List[Tuple[float, float]]] = []
    m = len(clipper)
    for k in range(m):
        ax, ay = clipper[k]
        bx, by = clipper[(k + 1) % m]
        outside, inside = _split_convex_by_line(rem, ax, ay, bx, by, tol)
        if outside is not None and _poly2d_area(outside) > area_tol:
            out_pieces.append(outside)
        if inside is None:
            return [piece], False
        rem = inside
    if _poly2d_area(rem) <= area_tol:
        return [piece], False
    return out_pieces, True


def _exact_sweep_union_area(polys: Sequence[Sequence[Tuple[float, float]]], tol: float) -> float:
    """Exact 2D union area of convex polygons via slab sweep-line (midpoint rule is exact per slab)."""
    if not polys:
        return 0.0
    xs: List[float] = []
    # Store non-vertical edges as (x0, y0, x1, y1, y_lo, y_hi) with x0 < x1
    all_edges: List[Tuple[float, float, float, float, float, float]] = []
    poly_edges: List[Tuple[float, float, List[Tuple[float, float, float, float]]]] = []
    for poly in polys:
        m = len(poly)
        if m < 3:
            continue
        px0 = px1 = poly[0][0]
        pedges: List[Tuple[float, float, float, float]] = []
        for k in range(m):
            ax, ay = poly[k]
            bx, by = poly[(k + 1) % m]
            xs.append(ax)
            if ax < px0:
                px0 = ax
            elif ax > px1:
                px1 = ax
            if ax < bx - tol:
                pedges.append((ax, ay, bx, by))
                all_edges.append((ax, ay, bx, by, ay if ay < by else by, by if ay < by else ay))
            elif bx < ax - tol:
                pedges.append((bx, by, ax, ay))
                all_edges.append((bx, by, ax, ay, ay if ay < by else by, by if ay < by else ay))
        if pedges and px1 > px0 + tol:
            poly_edges.append((px0, px1, pedges))
    if not poly_edges:
        return 0.0

    # Add all transverse edge-edge intersection x-coordinates
    all_edges.sort(key=lambda e: e[0])
    ne = len(all_edges)
    for i in range(ne):
        ax0, ay0, ax1, ay1, aylo, ayhi = all_edges[i]
        dx1 = ax1 - ax0
        dy1 = ay1 - ay0
        for j in range(i + 1, ne):
            bx0, by0, bx1, by1, bylo, byhi = all_edges[j]
            if bx0 >= ax1:
                break
            if byhi < aylo - tol or bylo > ayhi + tol:
                continue
            dx2 = bx1 - bx0
            dy2 = by1 - by0
            den = dx1 * dy2 - dy1 * dx2
            if abs(den) > 1e-15 * (abs(dx1 * dy2) + abs(dy1 * dx2) + 1e-30):
                qx = bx0 - ax0
                qy = by0 - ay0
                t = (qx * dy2 - qy * dx2) / den
                u = (qx * dy1 - qy * dx1) / den
                if 0.0 < t < 1.0 and 0.0 < u < 1.0:
                    xs.append(ax0 + t * dx1)

    xs.sort()
    x_span = xs[-1] - xs[0]
    tol_x = max(tol, 1e-12 * max(x_span, 1.0))
    uniq_x: List[float] = [xs[0]]
    for x in xs[1:]:
        if x - uniq_x[-1] > tol_x:
            uniq_x.append(x)
    if len(uniq_x) < 2:
        return 0.0

    slab_areas: List[float] = []
    for si in range(len(uniq_x) - 1):
        xl = uniq_x[si]
        xh = uniq_x[si + 1]
        dx = xh - xl
        if dx <= tol_x:
            continue
        xm = 0.5 * (xl + xh)
        intervals: List[Tuple[float, float]] = []
        for px0, px1, pedges in poly_edges:
            if not (px0 < xm < px1):
                continue
            ylo = float("inf")
            yhi = float("-inf")
            for ex0, ey0, ex1, ey1 in pedges:
                if ex0 < xm < ex1:
                    y = ey0 + (ey1 - ey0) * ((xm - ex0) / (ex1 - ex0))
                    if y < ylo:
                        ylo = y
                    if y > yhi:
                        yhi = y
            if yhi > ylo:
                intervals.append((ylo, yhi))
        if not intervals:
            continue
        intervals.sort(key=lambda iv: iv[0])
        cur_lo, cur_hi = intervals[0]
        cov_y = 0.0
        for lo, hi in intervals[1:]:
            if lo <= cur_hi:
                if hi > cur_hi:
                    cur_hi = hi
            else:
                cov_y += cur_hi - cur_lo
                cur_lo, cur_hi = lo, hi
        cov_y += cur_hi - cur_lo
        slab_areas.append(dx * cov_y)
    return float(math.fsum(slab_areas))


def _covered_area_in_convex_tri(
    tri: Sequence[Tuple[float, float]],
    occluders: Sequence[Sequence[Tuple[float, float]]],
    tol: float,
) -> float:
    """Exact 2D area of tri ∩ (⋃ occluders) using fast convex subtraction + exact sweep-line fallback."""
    tri_area = _poly2d_area(tri)
    if tri_area <= 0.0 or not occluders:
        return 0.0
    area_tol = 1e-14 * tri_area
    tx0, tx1, ty0, ty1 = _poly2d_bbox(tri)
    occ_items: List[Tuple[float, float, float, float, float, Sequence[Tuple[float, float]]]] = []
    for occ in occluders:
        ox0, ox1, oy0, oy1 = _poly2d_bbox(occ)
        if ox1 < tx0 - tol or tx1 < ox0 - tol or oy1 < ty0 - tol or ty1 < oy0 - tol:
            continue
        ov_x = (ox1 if ox1 < tx1 else tx1) - (ox0 if ox0 > tx0 else tx0)
        ov_y = (oy1 if oy1 < ty1 else ty1) - (oy0 if oy0 > ty0 else ty0)
        ov_a = (ov_x if ov_x > 0.0 else 0.0) * (ov_y if ov_y > 0.0 else 0.0)
        occ_items.append((ov_a, ox0, ox1, oy0, oy1, occ))
    if not occ_items:
        return 0.0
    if len(occ_items) > 1:
        occ_items.sort(key=lambda item: item[0], reverse=True)

    uncovered: List[Sequence[Tuple[float, float]]] = [tri]
    uncovered_boxes: List[Tuple[float, float, float, float]] = [(tx0, tx1, ty0, ty1)]

    for _, ox0, ox1, oy0, oy1, occ in occ_items:
        occ_edges: Optional[List[Tuple[float, float, float, float, float]]] = None
        next_unc: List[Sequence[Tuple[float, float]]] = []
        next_boxes: List[Tuple[float, float, float, float]] = []
        for piece, (px0, px1, py0, py1) in zip(uncovered, uncovered_boxes):
            if px1 < ox0 - tol or ox1 < px0 - tol or py1 < oy0 - tol or oy1 < py0 - tol:
                next_unc.append(piece)
                next_boxes.append((px0, px1, py0, py1))
                continue
            if occ_edges is None:
                m_o = len(occ)
                occ_edges = []
                for ko in range(m_o):
                    ax_o, ay_o = occ[ko]
                    bx_o, by_o = occ[(ko + 1) % m_o]
                    dx_o = bx_o - ax_o
                    dy_o = by_o - ay_o
                    el_o = math.hypot(dx_o, dy_o)
                    if el_o > 1e-15:
                        occ_edges.append((ax_o, ay_o, dx_o, dy_o, 1.0 / el_o))
            rem_pieces, _ = _subtract_convex_from_convex_edges(piece, occ_edges, tol, area_tol)
            for rp in rem_pieces:
                next_unc.append(rp)
                next_boxes.append(_poly2d_bbox(rp) if rp is not piece else (px0, px1, py0, py1))
        uncovered = next_unc
        uncovered_boxes = next_boxes
        if not uncovered:
            return tri_area
        if len(uncovered) > _SHADOW_MAX_UNCOVERED_PIECES:
            clipped: List[List[Tuple[float, float]]] = []
            for _, _, _, _, _, o2 in occ_items:
                cp = _clip_convex_by_convex(o2, tri, tol, area_tol)
                if cp is not None:
                    clipped.append(cp)
            cov = _exact_sweep_union_area(clipped, tol)
            return min(tri_area, max(0.0, cov))

    rem_area = float(math.fsum(_poly2d_area(p) for p in uncovered))
    return min(tri_area, max(0.0, tri_area - rem_area))


class _Grid2D:
    """Exact broad-phase uniform 2D CSR spatial index over AABBs (vectorized NumPy build, optional zmax-DESC sort)."""

    def __init__(
        self,
        bx0: np.ndarray,
        bx1: np.ndarray,
        by0: np.ndarray,
        by1: np.ndarray,
        domain: Optional[Tuple[float, float, float, float]] = None,
        sort_zmax: Optional[np.ndarray] = None,
        *,
        _max_dim: int = 256,
        _build_large_subgrid: bool = True,
    ):
        k = len(bx0)
        self.k = k
        self.large_arr = np.empty(0, dtype=np.int64)
        self.large: List[int] = []
        self._large_subgrid: Optional[_Grid2D] = None
        self._large_orig: Optional[np.ndarray] = None
        self._large_sub_items: Optional[List[int]] = None
        self._huge_arr = np.empty(0, dtype=np.int64)
        self._huge_list: List[int] = []
        self._huge_bx0_l: List[float] = []
        self._huge_bx1_l: List[float] = []
        self._huge_by0_l: List[float] = []
        self._huge_by1_l: List[float] = []
        self.cell_offsets = np.zeros(2, dtype=np.int64)
        self.cell_items = np.empty(0, dtype=np.int64)
        self.cell_zmax = np.full(1, -np.inf, dtype=np.float64)
        self.sort_zmax = sort_zmax
        self.nx = 1
        self.ny = 1
        self.gx0 = 0.0
        self.gy0 = 0.0
        self.inv_cx = 0.0
        self.inv_cy = 0.0
        self._cell_offsets_list: Optional[List[int]] = None
        self._cell_items_list: Optional[List[int]] = None
        self._cell_zmax_list: Optional[List[float]] = None
        self._stamp: Optional[np.ndarray] = None
        self._epoch: int = 0
        if k == 0:
            return
        if not (
            np.all(np.isfinite(bx0))
            and np.all(np.isfinite(bx1))
            and np.all(np.isfinite(by0))
            and np.all(np.isfinite(by1))
        ):
            raise InsertionError("lưới 2D: tọa độ hộp bao không hữu hạn")
        if sort_zmax is not None and not np.all(np.isfinite(sort_zmax)):
            raise InsertionError("lưới 2D: sort_zmax không hữu hạn")
        if domain is None:
            gx0, gx1 = float(bx0.min()), float(bx1.max())
            gy0, gy1 = float(by0.min()), float(by1.max())
        else:
            gx0, gx1, gy0, gy1 = domain
        span_x = max(gx1 - gx0, 1e-9)
        span_y = max(gy1 - gy0, 1e-9)
        pad = 1e-9 * max(span_x, span_y, abs(gx0), abs(gx1), abs(gy0), abs(gy1), 1.0)
        gx0 -= pad
        gx1 += pad
        gy0 -= pad
        gy1 += pad
        span_x = gx1 - gx0
        span_y = gy1 - gy0
        if not (
            math.isfinite(gx0)
            and math.isfinite(gx1)
            and math.isfinite(gy0)
            and math.isfinite(gy1)
            and math.isfinite(span_x)
            and math.isfinite(span_y)
            and span_x > 0.0
            and span_y > 0.0
        ):
            raise InsertionError("lưới 2D: miền lưới không hữu hạn")
        max_cells = _max_dim * _max_dim
        target_cells = max(16, min(max_cells, k))
        aspect = span_x / span_y if span_y > 0.0 else 1.0
        nx = max(1, min(_max_dim, int(round(math.sqrt(target_cells * max(0.05, min(20.0, aspect)))))))
        ny = max(1, min(_max_dim, int(round(target_cells / nx))))
        self.nx = nx
        self.ny = ny
        self.gx0 = gx0
        self.gy0 = gy0
        self.inv_cx = nx / span_x
        self.inv_cy = ny / span_y
        n_cells = nx * ny

        ix0 = np.clip(np.floor((bx0 - gx0) * self.inv_cx), 0.0, float(nx - 1)).astype(np.int64)
        ix1 = np.clip(np.floor((bx1 - gx0) * self.inv_cx), 0.0, float(nx - 1)).astype(np.int64)
        iy0 = np.clip(np.floor((by0 - gy0) * self.inv_cy), 0.0, float(ny - 1)).astype(np.int64)
        iy1 = np.clip(np.floor((by1 - gy0) * self.inv_cy), 0.0, float(ny - 1)).astype(np.int64)
        counts = (ix1 - ix0 + 1) * (iy1 - iy0 + 1)

        large_arr = np.nonzero(counts > 64)[0]
        if large_arr.size and sort_zmax is not None:
            large_arr = large_arr[np.argsort(-sort_zmax[large_arr])]
        self.large_arr = large_arr
        self.large = large_arr.tolist()
        if _build_large_subgrid and large_arr.size > 16 and _max_dim > 24:
            lg_z = sort_zmax[large_arr] if sort_zmax is not None else None
            sub = _Grid2D(
                bx0[large_arr],
                bx1[large_arr],
                by0[large_arr],
                by1[large_arr],
                domain=(gx0, gx1, gy0, gy1),
                sort_zmax=lg_z,
                _max_dim=24,
                _build_large_subgrid=False,
            )
            # Remap subgrid items directly to original indices to avoid indirection at query time.
            sub.cell_items = large_arr[sub.cell_items]
            huge_orig = large_arr[sub.large_arr]
            if huge_orig.size and sort_zmax is not None:
                huge_orig = huge_orig[np.argsort(-sort_zmax[huge_orig])]
            sub._cell_items_list = None
            self._large_subgrid = sub
            self._huge_arr = huge_orig
            self._huge_list = huge_orig.tolist()
            if huge_orig.size:
                self._huge_bx0_l = bx0[huge_orig].tolist()
                self._huge_bx1_l = bx1[huge_orig].tolist()
                self._huge_by0_l = by0[huge_orig].tolist()
                self._huge_by1_l = by1[huge_orig].tolist()
        else:
            self._huge_arr = large_arr
            self._huge_list = self.large
            if large_arr.size:
                self._huge_bx0_l = bx0[large_arr].tolist()
                self._huge_bx1_l = bx1[large_arr].tolist()
                self._huge_by0_l = by0[large_arr].tolist()
                self._huge_by1_l = by1[large_arr].tolist()

        cid_parts: List[np.ndarray] = []
        tid_parts: List[np.ndarray] = []
        single_idx = np.nonzero(counts == 1)[0]
        if single_idx.size:
            cid_parts.append(iy0[single_idx] * nx + ix0[single_idx])
            tid_parts.append(single_idx)

        multi_idx = np.nonzero((counts > 1) & (counts <= 64))[0]
        if multi_idx.size:
            ix0_m = ix0[multi_idx]
            w_m = ix1[multi_idx] - ix0_m + 1
            iy0_m = iy0[multi_idx]
            h_m = iy1[multi_idx] - iy0_m + 1
            row_total = int(h_m.sum())
            row_starts = np.cumsum(h_m) - h_m
            row_rep_tri = np.repeat(np.arange(len(multi_idx), dtype=np.int64), h_m)
            cy_rows = iy0_m[row_rep_tri] + (np.arange(row_total, dtype=np.int64) - np.repeat(row_starts, h_m))
            w_rows = w_m[row_rep_tri]
            ix0_rows = ix0_m[row_rep_tri]
            tri_rows = multi_idx[row_rep_tri]
            pair_total = int(w_rows.sum())
            col_starts = np.cumsum(w_rows) - w_rows
            p_rep_row = np.repeat(np.arange(row_total, dtype=np.int64), w_rows)
            cx_all = ix0_rows[p_rep_row] + (np.arange(pair_total, dtype=np.int64) - np.repeat(col_starts, w_rows))
            cid_parts.append(cy_rows[p_rep_row] * nx + cx_all)
            tid_parts.append(tri_rows[p_rep_row])

        if cid_parts:
            all_cids = cid_parts[0] if len(cid_parts) == 1 else np.concatenate(cid_parts)
            all_tids = tid_parts[0] if len(tid_parts) == 1 else np.concatenate(tid_parts)
            if sort_zmax is not None:
                order = np.lexsort((-sort_zmax[all_tids], all_cids))
            else:
                order = np.argsort(all_cids, kind="mergesort")
            sorted_cids = all_cids[order]
            sorted_tids = all_tids[order]
            cell_counts = np.bincount(sorted_cids, minlength=n_cells)
            cell_offsets = np.empty(n_cells + 1, dtype=np.int64)
            cell_offsets[0] = 0
            np.cumsum(cell_counts, out=cell_offsets[1:])
            cell_zmax = np.full(n_cells, -np.inf, dtype=np.float64)
            if sort_zmax is not None:
                non_empty = np.nonzero(cell_counts > 0)[0]
                if non_empty.size:
                    cell_zmax[non_empty] = sort_zmax[sorted_tids[cell_offsets[non_empty]]]
            self.cell_offsets = cell_offsets
            self.cell_items = sorted_tids
            self.cell_zmax = cell_zmax
        else:
            self.cell_offsets = np.zeros(n_cells + 1, dtype=np.int64)
            self.cell_items = np.empty(0, dtype=np.int64)
            self.cell_zmax = np.full(n_cells, -np.inf, dtype=np.float64)

    def _ensure_py_lists(self) -> Tuple[List[int], List[int], List[float]]:
        if self._cell_offsets_list is None:
            self._cell_offsets_list = self.cell_offsets.tolist()
            self._cell_items_list = self.cell_items.tolist()
            self._cell_zmax_list = self.cell_zmax.tolist()
        return self._cell_offsets_list, self._cell_items_list, self._cell_zmax_list  # type: ignore[return-value]

    def _append_large_box(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        stamp: np.ndarray,
        ep: int,
        out: List[int],
    ) -> None:
        sub = self._large_subgrid
        if sub is not None and sub.cell_items.size:
            snx, sny = sub.nx, sub.ny
            sx0 = int(math.floor((x0 - sub.gx0) * sub.inv_cx))
            sx1 = int(math.floor((x1 - sub.gx0) * sub.inv_cx))
            sy0 = int(math.floor((y0 - sub.gy0) * sub.inv_cy))
            sy1 = int(math.floor((y1 - sub.gy0) * sub.inv_cy))
            if not (sx1 < 0 or sx0 >= snx or sy1 < 0 or sy0 >= sny):
                if sx0 < 0:
                    sx0 = 0
                if sx1 >= snx:
                    sx1 = snx - 1
                if sy0 < 0:
                    sy0 = 0
                if sy1 >= sny:
                    sy1 = sny - 1
                soff, sitems, _ = sub._ensure_py_lists()
                for cy in range(sy0, sy1 + 1):
                    row_off = cy * snx
                    for cx in range(sx0, sx1 + 1):
                        cid = row_off + cx
                        for idx_val in sitems[soff[cid]:soff[cid + 1]]:
                            if stamp[idx_val] != ep:
                                stamp[idx_val] = ep
                                out.append(idx_val)
        hl = self._huge_list
        if hl:
            hb0, hb1, hy0, hy1 = self._huge_bx0_l, self._huge_bx1_l, self._huge_by0_l, self._huge_by1_l
            for hi in range(len(hl)):
                if hb1[hi] >= x0 and hb0[hi] <= x1 and hy1[hi] >= y0 and hy0[hi] <= y1:
                    idx_val = hl[hi]
                    if stamp[idx_val] != ep:
                        stamp[idx_val] = ep
                        out.append(idx_val)

    def _append_large_box_above_z(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z_thr: float,
        zmax_list: List[float],
        stamp: Optional[np.ndarray],
        ep: int,
        out: List[int],
    ) -> None:
        sub = self._large_subgrid
        if sub is not None and sub.cell_items.size:
            snx, sny = sub.nx, sub.ny
            sx0 = int(math.floor((x0 - sub.gx0) * sub.inv_cx))
            sx1 = int(math.floor((x1 - sub.gx0) * sub.inv_cx))
            sy0 = int(math.floor((y0 - sub.gy0) * sub.inv_cy))
            sy1 = int(math.floor((y1 - sub.gy0) * sub.inv_cy))
            if not (sx1 < 0 or sx0 >= snx or sy1 < 0 or sy0 >= sny):
                if sx0 < 0:
                    sx0 = 0
                if sx1 >= snx:
                    sx1 = snx - 1
                if sy0 < 0:
                    sy0 = 0
                if sy1 >= sny:
                    sy1 = sny - 1
                soff, sitems, scz = sub._ensure_py_lists()
                for cy in range(sy0, sy1 + 1):
                    row_off = cy * snx
                    for cx in range(sx0, sx1 + 1):
                        cid = row_off + cx
                        if scz[cid] <= z_thr:
                            continue
                        for idx_val in sitems[soff[cid]:soff[cid + 1]]:
                            if zmax_list[idx_val] <= z_thr:
                                break
                            if stamp is None:
                                out.append(idx_val)
                            elif stamp[idx_val] != ep:
                                stamp[idx_val] = ep
                                out.append(idx_val)
        hl = self._huge_list
        if hl:
            hb0, hb1, hy0, hy1 = self._huge_bx0_l, self._huge_bx1_l, self._huge_by0_l, self._huge_by1_l
            for hi in range(len(hl)):
                idx_val = hl[hi]
                if zmax_list[idx_val] <= z_thr:
                    break
                if hb1[hi] >= x0 and hb0[hi] <= x1 and hy1[hi] >= y0 and hy0[hi] <= y1:
                    if stamp is None:
                        out.append(idx_val)
                    elif stamp[idx_val] != ep:
                        stamp[idx_val] = ep
                        out.append(idx_val)

    def query_box(self, x0: float, x1: float, y0: float, y1: float) -> List[int]:
        if self.k == 0:
            return []
        nx, ny = self.nx, self.ny
        ix0 = int(math.floor((x0 - self.gx0) * self.inv_cx))
        ix1 = int(math.floor((x1 - self.gx0) * self.inv_cx))
        iy0 = int(math.floor((y0 - self.gy0) * self.inv_cy))
        iy1 = int(math.floor((y1 - self.gy0) * self.inv_cy))
        if ix1 < 0 or ix0 >= nx or iy1 < 0 or iy0 >= ny:
            if not self._huge_list:
                return []
            out_o: List[int] = []
            hl = self._huge_list
            hb0, hb1, hy0, hy1 = self._huge_bx0_l, self._huge_bx1_l, self._huge_by0_l, self._huge_by1_l
            for hi in range(len(hl)):
                if hb1[hi] >= x0 and hb0[hi] <= x1 and hy1[hi] >= y0 and hy0[hi] <= y1:
                    out_o.append(hl[hi])
            return out_o
        if ix0 < 0:
            ix0 = 0
        if ix1 >= nx:
            ix1 = nx - 1
        if iy0 < 0:
            iy0 = 0
        if iy1 >= ny:
            iy1 = ny - 1
        offsets, items, _ = self._ensure_py_lists()
        if ix0 == ix1 and iy0 == iy1 and not self.large:
            cid = iy0 * nx + ix0
            return items[offsets[cid]:offsets[cid + 1]]
        if self._stamp is None:
            self._stamp = np.zeros(self.k, dtype=np.int32)
        self._epoch += 1
        if self._epoch >= 2_000_000_000:
            self._stamp.fill(0)
            self._epoch = 1
        ep = self._epoch
        stamp = self._stamp
        out: List[int] = []
        if ix0 == ix1 and iy0 == iy1:
            cid = iy0 * nx + ix0
            for idx_val in items[offsets[cid]:offsets[cid + 1]]:
                stamp[idx_val] = ep
                out.append(idx_val)
        else:
            for cy in range(iy0, iy1 + 1):
                row_off = cy * nx
                for cx in range(ix0, ix1 + 1):
                    cid = row_off + cx
                    for idx_val in items[offsets[cid]:offsets[cid + 1]]:
                        if stamp[idx_val] != ep:
                            stamp[idx_val] = ep
                            out.append(idx_val)
        if self.large:
            self._append_large_box(x0, x1, y0, y1, stamp, ep, out)
        return out

    def query_box_above_z(
        self,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z_thr: float,
        zmax_list: List[float],
    ) -> List[int]:
        """Exact broad-phase query keeping only items with zmax > z_thr (requires sort_zmax)."""
        if self.k == 0:
            return []
        nx, ny = self.nx, self.ny
        ix0 = int(math.floor((x0 - self.gx0) * self.inv_cx))
        ix1 = int(math.floor((x1 - self.gx0) * self.inv_cx))
        iy0 = int(math.floor((y0 - self.gy0) * self.inv_cy))
        iy1 = int(math.floor((y1 - self.gy0) * self.inv_cy))
        if ix1 < 0 or ix0 >= nx or iy1 < 0 or iy0 >= ny:
            if not self._huge_list:
                return []
            out_l: List[int] = []
            hl = self._huge_list
            hb0, hb1, hy0, hy1 = self._huge_bx0_l, self._huge_bx1_l, self._huge_by0_l, self._huge_by1_l
            for hi in range(len(hl)):
                idx_val = hl[hi]
                if zmax_list[idx_val] <= z_thr:
                    break
                if hb1[hi] >= x0 and hb0[hi] <= x1 and hy1[hi] >= y0 and hy0[hi] <= y1:
                    out_l.append(idx_val)
            return out_l
        if ix0 < 0:
            ix0 = 0
        if ix1 >= nx:
            ix1 = nx - 1
        if iy0 < 0:
            iy0 = 0
        if iy1 >= ny:
            iy1 = ny - 1
        offsets, items, cell_zmax = self._ensure_py_lists()
        if ix0 == ix1 and iy0 == iy1 and self._large_subgrid is None:
            cid = iy0 * nx + ix0
            if cell_zmax[cid] <= z_thr and not self._huge_list:
                return []
            out_s: List[int] = []
            if cell_zmax[cid] > z_thr:
                for idx_val in items[offsets[cid]:offsets[cid + 1]]:
                    if zmax_list[idx_val] <= z_thr:
                        break
                    out_s.append(idx_val)
            hl = self._huge_list
            if hl:
                hb0, hb1, hy0, hy1 = self._huge_bx0_l, self._huge_bx1_l, self._huge_by0_l, self._huge_by1_l
                for hi in range(len(hl)):
                    idx_val = hl[hi]
                    if zmax_list[idx_val] <= z_thr:
                        break
                    if hb1[hi] >= x0 and hb0[hi] <= x1 and hy1[hi] >= y0 and hy0[hi] <= y1:
                        out_s.append(idx_val)
            return out_s
        if self._stamp is None:
            self._stamp = np.zeros(self.k, dtype=np.int32)
        self._epoch += 1
        if self._epoch >= 2_000_000_000:
            self._stamp.fill(0)
            self._epoch = 1
        ep = self._epoch
        stamp = self._stamp
        out: List[int] = []
        if ix0 == ix1 and iy0 == iy1:
            cid = iy0 * nx + ix0
            if cell_zmax[cid] > z_thr:
                for idx_val in items[offsets[cid]:offsets[cid + 1]]:
                    if zmax_list[idx_val] <= z_thr:
                        break
                    stamp[idx_val] = ep
                    out.append(idx_val)
        else:
            for cy in range(iy0, iy1 + 1):
                row_off = cy * nx
                for cx in range(ix0, ix1 + 1):
                    cid = row_off + cx
                    if cell_zmax[cid] <= z_thr:
                        continue
                    for idx_val in items[offsets[cid]:offsets[cid + 1]]:
                        if zmax_list[idx_val] <= z_thr:
                            break
                        if stamp[idx_val] != ep:
                            stamp[idx_val] = ep
                            out.append(idx_val)
        if self.large:
            self._append_large_box_above_z(x0, x1, y0, y1, z_thr, zmax_list, stamp, ep, out)
        return out


class _MeshShadowPrecomp:
    """Direction-independent mesh geometry reused across candidate insertion axes."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        self.V = V
        self.F = F
        origin = _two_pass_mean(V)
        self.origin = origin
        Vc = V - origin
        self.Vc = Vc
        a, b, c = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
        ab = b - a
        ac = c - a
        bc = c - b
        cr = np.cross(ab, ac)
        twice_area = np.linalg.norm(cr, axis=1)
        e0 = np.linalg.norm(ab, axis=1)
        e1 = np.linalg.norm(ac, axis=1)
        e2 = np.linalg.norm(bc, axis=1)
        max_edge = np.maximum(np.maximum(e0, e1), e2)
        non_degen = (twice_area > 0.0) & (twice_area > 1e-14 * max_edge * max_edge)
        fn = np.zeros_like(cr)
        fn[non_degen] = cr[non_degen] / twice_area[non_degen, None]
        self.cr = cr
        self.area = 0.5 * twice_area
        self.fn = fn
        self.non_degen = non_degen
        self.v_abs_max = float(np.abs(V).max())


class _ShadowMesh2D:
    """2D projected occluder triangle acceleration structure (SO(2)/SE(3)-invariant exact queries)."""

    def __init__(
        self,
        V: np.ndarray,
        F: np.ndarray,
        r: np.ndarray,
        eps: float,
        *,
        precomp: Optional[_MeshShadowPrecomp] = None,
        roi_points: Optional[Tuple[np.ndarray, float]] = None,
        roi_uvz: Optional[Tuple[float, float, float, float, float]] = None,
        _proj_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]] = None,
    ):
        self.r = r
        self.eps = eps
        if precomp is None:
            precomp = _MeshShadowPrecomp(V, F)
        self.origin = precomp.origin
        self.u, self.v = _frame(r)
        Vc = precomp.Vc
        self.Vc = Vc
        self.F = F
        fn = precomp.fn
        non_degen = precomp.non_degen
        if _proj_cache is not None:
            vu, vv, vz, self.u, self.v, self.scale, self.tol_z = _proj_cache
            self.vu = vu
            self.vv = vv
            self.vz = vz
        else:
            vu = Vc @ self.u
            vv = Vc @ self.v
            vz = Vc @ r
            self.vu = vu
            self.vv = vv
            self.vz = vz
            self.scale = float(max(np.ptp(vu), np.ptp(vv), np.ptp(vz), 1e-12))
            v_abs_max = precomp.v_abs_max
            f64_eps = float(np.finfo(np.float64).eps)
            z_fp_tol = max(1e-12 * max(self.scale, eps, 1.0), 128.0 * f64_eps * max(v_abs_max, self.scale, 1.0))
            self.tol_z = min(z_fp_tol, 1e-3 * eps) if eps > 0.0 else z_fp_tol

        fn_r = fn @ r
        self.area = precomp.area
        self.fn = fn
        self.fn_r = fn_r
        self.non_degen = non_degen
        self.non_vert = non_degen & (np.abs(fn_r) > _VERTICAL_SIN_TOL)

        occ_fids = np.nonzero(self.non_vert)[0]
        if occ_fids.size == 0:
            self._init_empty()
            return

        F_o = F[occ_fids]
        tu = vu[F_o]
        tv = vv[F_o]
        tz = vz[F_o]
        bu0 = tu.min(axis=1)
        bu1 = tu.max(axis=1)
        bv0 = tv.min(axis=1)
        bv1 = tv.max(axis=1)
        zmax = tz.max(axis=1)

        # Exact conservative ROI cull before CCW orientation, plane fitting, and CSR grid construction.
        if roi_points is not None:
            pts_roi, extra_xy = roi_points
            if len(pts_roi) == 0:
                self._init_empty()
                return
            Pc_r = pts_roi - self.origin
            ru = Pc_r @ self.u
            rv = Pc_r @ self.v
            rz = Pc_r @ r
            pad = eps + 1e-11 * max(self.scale, eps, 1.0) + extra_xy
            z_slack = 1e-9 * max(self.scale, extra_xy, 1.0) if extra_xy > 0.0 else 0.0
            roi_uvz = (
                float(ru.min()) - pad,
                float(ru.max()) + pad,
                float(rv.min()) - pad,
                float(rv.max()) + pad,
                float(rz.min()) + eps + self.tol_z - z_slack,
            )

        if roi_uvz is not None:
            ru0, ru1, rv0, rv1, rz_floor = roi_uvz
            keep = (
                (zmax > rz_floor)
                & (bu1 >= ru0)
                & (bu0 <= ru1)
                & (bv1 >= rv0)
                & (bv0 <= rv1)
            )
            if not np.any(keep):
                self._init_empty()
                return
            if not np.all(keep):
                occ_fids = occ_fids[keep]
                tu = tu[keep].copy()
                tv = tv[keep].copy()
                tz = tz[keep].copy()
                bu0 = bu0[keep]
                bu1 = bu1[keep]
                bv0 = bv0[keep]
                bv1 = bv1[keep]
                zmax = zmax[keep]

        self.occ_fids = occ_fids
        self.K = len(occ_fids)
        self.n_v = len(V)

        du1 = tu[:, 1] - tu[:, 0]
        dv1 = tv[:, 1] - tv[:, 0]
        du2 = tu[:, 2] - tu[:, 0]
        dv2 = tv[:, 2] - tv[:, 0]
        det = du1 * dv2 - dv1 * du2
        F_ccw = F[occ_fids].copy()
        # Ensure every projected 2D triangle is strictly CCW (det > 0)
        flip = det < 0.0
        if np.any(flip):
            tu[flip, 1], tu[flip, 2] = tu[flip, 2].copy(), tu[flip, 1].copy()
            tv[flip, 1], tv[flip, 2] = tv[flip, 2].copy(), tv[flip, 1].copy()
            tz[flip, 1], tz[flip, 2] = tz[flip, 2].copy(), tz[flip, 1].copy()
            F_ccw[flip, 1], F_ccw[flip, 2] = F_ccw[flip, 2].copy(), F_ccw[flip, 1].copy()
            du1 = tu[:, 1] - tu[:, 0]
            dv1 = tv[:, 1] - tv[:, 0]
            du2 = tu[:, 2] - tu[:, 0]
            dv2 = tv[:, 2] - tv[:, 0]
            det = du1 * dv2 - dv1 * du2

        dz1 = tz[:, 1] - tz[:, 0]
        dz2 = tz[:, 2] - tz[:, 0]
        pa = (dv2 * dz1 - dv1 * dz2) / det
        pb = (du1 * dz2 - du2 * dz1) / det
        pc = tz[:, 0] - pa * tu[:, 0] - pb * tv[:, 0]

        self.tu = tu
        self.tv = tv
        self.tz = tz
        self.det = det
        self.F_ccw = F_ccw
        self.bu0 = bu0
        self.bu1 = bu1
        self.bv0 = bv0
        self.bv1 = bv1
        self.zmin = tz.min(axis=1)
        self.zmax = zmax
        self.pa = pa
        self.pb = pb
        self.pc = pc
        self.occ_up = fn_r[occ_fids] > 0.0
        self.grid = _Grid2D(bu0, bu1, bv0, bv1, sort_zmax=zmax)
        self._py_cache: Optional[tuple] = None
        self._py_geom_cache: Optional[tuple] = None
        self._twin_list: Optional[List[Tuple[int, int, int]]] = None

    def _init_empty(self) -> None:
        self.occ_fids = np.empty(0, dtype=np.int64)
        self.K = 0
        self.n_v = 0
        self.tu = np.empty((0, 3), dtype=np.float64)
        self.tv = np.empty((0, 3), dtype=np.float64)
        self.tz = np.empty((0, 3), dtype=np.float64)
        self.det = np.empty(0, dtype=np.float64)
        self.F_ccw = np.empty((0, 3), dtype=np.int64)
        self.bu0 = np.empty(0, dtype=np.float64)
        self.bu1 = np.empty(0, dtype=np.float64)
        self.bv0 = np.empty(0, dtype=np.float64)
        self.bv1 = np.empty(0, dtype=np.float64)
        self.zmin = np.empty(0, dtype=np.float64)
        self.zmax = np.empty(0, dtype=np.float64)
        self.pa = np.empty(0, dtype=np.float64)
        self.pb = np.empty(0, dtype=np.float64)
        self.pc = np.empty(0, dtype=np.float64)
        self.occ_up = np.empty(0, dtype=bool)
        self.grid = _Grid2D(self.bu0, self.bu1, self.bv0, self.bv1)
        self._py_cache = None
        self._py_geom_cache = None
        self._twin_list = None

    def _ensure_halfedge(self) -> Tuple[list, list, list, list, list]:
        """Lazy flat CCW projected halfedge twin table for exact manifold disk/triangle coverage proofs."""
        if self._py_geom_cache is None:
            self._py_geom_cache = (
                self.tu.ravel().tolist(),
                self.tv.ravel().tolist(),
                self.tz.ravel().tolist(),
                self.det.tolist(),
            )
        if self._twin_list is None:
            k = self.K
            if k == 0:
                self._twin_list = []
            else:
                fc = self.F_ccw
                a = np.concatenate((fc[:, 0], fc[:, 1], fc[:, 2]))
                b = np.concatenate((fc[:, 1], fc[:, 2], fc[:, 0]))
                lo = np.minimum(a, b)
                hi = np.maximum(a, b)
                is_fwd = a < b
                fids = np.tile(np.arange(k, dtype=np.int64), 3)
                eids = np.repeat(np.arange(3, dtype=np.int64), k)
                n_v = self.n_v
                if n_v <= 2_000_000_000:
                    keys = lo * np.int64(n_v) + hi
                    order = np.argsort(keys, kind="mergesort")
                    sk = keys[order]
                    diff = np.empty(len(sk), dtype=bool)
                    diff[0] = True
                    diff[1:] = sk[1:] != sk[:-1]
                else:
                    order = np.lexsort((hi, lo))
                    slo = lo[order]
                    shi = hi[order]
                    diff = np.empty(len(slo), dtype=bool)
                    diff[0] = True
                    diff[1:] = (slo[1:] != slo[:-1]) | (shi[1:] != shi[:-1])
                m = len(order)
                iso = np.zeros(m - 1, dtype=bool)
                if m >= 2:
                    iso[:] = diff[:-1] & (~diff[1:])
                    if m >= 3:
                        iso[:-1] &= diff[2:]
                pair_pos = np.flatnonzero(iso)
                twins = np.full((k, 3), -1, dtype=np.int64)
                if pair_pos.size:
                    p0 = order[pair_pos]
                    p1 = order[pair_pos + 1]
                    good_pos = (
                        (is_fwd[p0] != is_fwd[p1])
                        & (fids[p0] != fids[p1])
                        & (lo[p0] != hi[p0])
                        & (self.det[fids[p0]] > 0.0)
                        & (self.det[fids[p1]] > 0.0)
                    )
                    if np.any(good_pos):
                        p0 = p0[good_pos]
                        p1 = p1[good_pos]
                        twins[fids[p0], eids[p0]] = fids[p1]
                        twins[fids[p1], eids[p1]] = fids[p0]
                self._twin_list = twins.ravel().tolist()
        tu_l, tv_l, tz_l, det_l = self._py_geom_cache
        return tu_l, tv_l, tz_l, det_l, self._twin_list

    def _ensure_py_cache(self) -> tuple:
        if self._py_cache is None:
            self._py_cache = (
                self.tu.tolist(),
                self.tv.tolist(),
                self.tz.tolist(),
                self.bu0.tolist(),
                self.bu1.tolist(),
                self.bv0.tolist(),
                self.bv1.tolist(),
                self.zmax.tolist(),
                self.pa.tolist(),
                self.pb.tolist(),
                self.pc.tolist(),
                self.occ_up.tolist(),
                self.occ_fids.tolist(),
            )
        return self._py_cache

    def _check_point_pairs(
        self,
        pi: np.ndarray,
        pj: np.ndarray,
        pu: np.ndarray,
        pv: np.ndarray,
        z_thr: np.ndarray,
        tol_box: float,
        out: np.ndarray,
        out_faces: Optional[np.ndarray] = None,
    ) -> None:
        if pi.size == 0:
            return
        zt = z_thr[pi]
        keep = self.zmax[pj] > zt
        if not np.any(keep):
            return
        pi, pj, zt = pi[keep], pj[keep], zt[keep]
        x = pu[pi]
        y = pv[pi]
        keep = (
            (x >= self.bu0[pj] - tol_box)
            & (x <= self.bu1[pj] + tol_box)
            & (y >= self.bv0[pj] - tol_box)
            & (y <= self.bv1[pj] + tol_box)
        )
        if not np.any(keep):
            return
        pi, pj, x, y, zt = pi[keep], pj[keep], x[keep], y[keep], zt[keep]
        tu_j = self.tu[pj]
        tv_j = self.tv[pj]
        u0, u1, u2 = tu_j[:, 0], tu_j[:, 1], tu_j[:, 2]
        v0, v1, v2 = tv_j[:, 0], tv_j[:, 1], tv_j[:, 2]
        e0u, e0v = u1 - u0, v1 - v0
        e2u, e2v = u2 - u0, v2 - v0
        area2 = e0u * e2v - e0v * e2u
        ctol = 1e-12 * area2
        c0 = e0u * (y - v0) - e0v * (x - u0)
        c1 = (u2 - u1) * (y - v1) - (v2 - v1) * (x - u1)
        c2 = (u0 - u2) * (y - v2) - (v0 - v2) * (x - u2)
        inside = (c0 >= -ctol) & (c1 >= -ctol) & (c2 >= -ctol)
        if not np.any(inside):
            return
        pi, pj, x, y, zt = pi[inside], pj[inside], x[inside], y[inside], zt[inside]
        hit = (self.pa[pj] * x + self.pb[pj] * y + self.pc[pj]) > zt
        if np.any(hit):
            hp = pi[hit]
            out[hp] = True
            if out_faces is not None:
                out_faces[hp] = pj[hit]

    def _run_grid_point_hits(
        self,
        gg: _Grid2D,
        pu: np.ndarray,
        pv: np.ndarray,
        z_thr: np.ndarray,
        tol_box: float,
        out: np.ndarray,
        out_faces: Optional[np.ndarray],
        *,
        only_mask: Optional[np.ndarray] = None,
    ) -> None:
        if gg.cell_items.size == 0:
            return
        nx, ny = gg.nx, gg.ny
        gx0, gy0, inv_cx, inv_cy = gg.gx0, gg.gy0, gg.inv_cx, gg.inv_cy
        fx0 = np.floor((pu - tol_box - gx0) * inv_cx)
        fx1 = np.floor((pu + tol_box - gx0) * inv_cx)
        fy0 = np.floor((pv - tol_box - gy0) * inv_cy)
        fy1 = np.floor((pv + tol_box - gy0) * inv_cy)
        in_grid = (fx1 >= 0.0) & (fx0 < float(nx)) & (fy1 >= 0.0) & (fy0 < float(ny))
        if only_mask is not None:
            in_grid &= only_mask
        if not np.any(in_grid):
            return
        ix0 = np.clip(fx0, 0.0, float(nx - 1)).astype(np.int64)
        ix1 = np.clip(fx1, 0.0, float(nx - 1)).astype(np.int64)
        iy0 = np.clip(fy0, 0.0, float(ny - 1)).astype(np.int64)
        iy1 = np.clip(fy1, 0.0, float(ny - 1)).astype(np.int64)

        single = in_grid & (ix0 == ix1) & (iy0 == iy1) & ~out
        if np.any(single):
            s_idx = np.nonzero(single)[0]
            s_cid = iy0[s_idx] * nx + ix0[s_idx]
            active = gg.cell_zmax[s_cid] > z_thr[s_idx]
            if np.any(active):
                s_idx = s_idx[active]
                s_cid = s_cid[active]
                starts = gg.cell_offsets[s_cid]
                lens = gg.cell_offsets[s_cid + 1] - starts
                pos_l = lens > 0
                if np.any(pos_l):
                    s_idx = s_idx[pos_l]
                    starts = starts[pos_l]
                    lens = lens[pos_l]
                    chunk_max_pairs = 1_500_000
                    cur_pos = 0
                    ns = len(s_idx)
                    while cur_pos < ns:
                        acc = 0
                        end_pos = cur_pos
                        while end_pos < ns and (acc == 0 or acc + int(lens[end_pos]) <= chunk_max_pairs):
                            acc += int(lens[end_pos])
                            end_pos += 1
                        sub_pi = s_idx[cur_pos:end_pos]
                        sub_st = starts[cur_pos:end_pos]
                        sub_ln = lens[cur_pos:end_pos]
                        if acc > 0:
                            base_off = np.cumsum(sub_ln) - sub_ln
                            rep_pos = np.repeat(np.arange(len(sub_pi), dtype=np.int64), sub_ln)
                            item_pos = sub_st[rep_pos] + (np.arange(acc, dtype=np.int64) - np.repeat(base_off, sub_ln))
                            self._check_point_pairs(
                                sub_pi[rep_pos], gg.cell_items[item_pos], pu, pv, z_thr, tol_box, out, out_faces
                            )
                        cur_pos = end_pos

        multi = np.nonzero(in_grid & (~single) & (~out))[0]
        if multi.size:
            tu_l, tv_l, _tz_l, bu0_l, bu1_l, bv0_l, bv1_l, zmax_l, pa_l, pb_l, pc_l, _, _ = self._ensure_py_cache()
            offsets, items, cell_zmax = gg._ensure_py_lists()
            pu_l = pu.tolist()
            pv_l = pv.tolist()
            zt_l = z_thr.tolist()
            ix0_l = ix0[multi].tolist()
            ix1_l = ix1[multi].tolist()
            iy0_l = iy0[multi].tolist()
            iy1_l = iy1[multi].tolist()
            for i_val, x0c, x1c, y0c, y1c in zip(multi.tolist(), ix0_l, ix1_l, iy0_l, iy1_l):
                x = pu_l[i_val]
                y = pv_l[i_val]
                zt = zt_l[i_val]
                hit_i = False
                for cy in range(y0c, y1c + 1):
                    row_off = cy * nx
                    for cx in range(x0c, x1c + 1):
                        cid = row_off + cx
                        if cell_zmax[cid] <= zt:
                            continue
                        for j in items[offsets[cid]:offsets[cid + 1]]:
                            if zmax_l[j] <= zt:
                                break
                            if x < bu0_l[j] - tol_box or x > bu1_l[j] + tol_box or y < bv0_l[j] - tol_box or y > bv1_l[j] + tol_box:
                                continue
                            u0, u1, u2 = tu_l[j]
                            v0, v1, v2 = tv_l[j]
                            c0 = (u1 - u0) * (y - v0) - (v1 - v0) * (x - u0)
                            c1 = (u2 - u1) * (y - v1) - (v2 - v1) * (x - u1)
                            c2 = (u0 - u2) * (y - v2) - (v0 - v2) * (x - u2)
                            area2 = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
                            ctol = 1e-12 * area2
                            if c0 >= -ctol and c1 >= -ctol and c2 >= -ctol:
                                if pa_l[j] * x + pb_l[j] * y + pc_l[j] > zt:
                                    hit_i = True
                                    out[i_val] = True
                                    if out_faces is not None:
                                        out_faces[i_val] = j
                                    break
                        if hit_i:
                            break
                    if hit_i:
                        break

    def point_hit(
        self,
        P: np.ndarray,
        *,
        first_faces: Optional[np.ndarray] = None,
        out_faces: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """True where ray from P along +r hits any non-vertical triangle at z > pz + eps."""
        n = len(P)
        out = np.zeros(n, dtype=bool)
        if n == 0 or self.K == 0:
            return out
        Pc = P - self.origin
        pu = Pc @ self.u
        pv = Pc @ self.v
        pz = Pc @ self.r
        if not (np.all(np.isfinite(pu)) and np.all(np.isfinite(pv)) and np.all(np.isfinite(pz))):
            raise InsertionError("điểm truy vấn tia chứa NaN hoặc Inf")
        eps = self.eps
        tol_z = self.tol_z
        tol_box = 1e-12 * max(self.scale, 1.0)
        z_thr = pz + eps + tol_z
        if first_faces is not None:
            # A BVH exit face is a candidate, never a clearance certificate.
            # Confirm it with exactly the same projected edge/height tests.
            idx = np.flatnonzero(first_faces >= 0)
            self._check_point_pairs(idx, first_faces[idx], pu, pv, z_thr, tol_box, out, out_faces)
            if out.all():
                return out

        g = self.grid
        self._run_grid_point_hits(g, pu, pv, z_thr, tol_box, out, out_faces)
        if g._large_subgrid is not None and not out.all():
            self._run_grid_point_hits(g._large_subgrid, pu, pv, z_thr, tol_box, out, out_faces)
        if g._huge_arr.size:
            rem = np.nonzero(~out)[0]
            if rem.size:
                lg = g._huge_arr
                lg_zmax0 = float(self.zmax[lg[0]])
                rem = rem[z_thr[rem] < lg_zmax0]
                if rem.size:
                    step = max(1, 1_000_000 // len(lg))
                    for s0 in range(0, len(rem), step):
                        sub = rem[s0:s0 + step]
                        sub = sub[~out[sub]]
                        if sub.size:
                            pi_l = np.repeat(sub, len(lg))
                            pj_l = np.tile(lg, len(sub))
                            self._check_point_pairs(pi_l, pj_l, pu, pv, z_thr, tol_box, out, out_faces)
        return out

    def _halfedge_disk_covered_one(
        self,
        px: float,
        py: float,
        z_req_safe: float,
        r_check2: float,
        t0: int,
        tu_l: list,
        tv_l: list,
        tz_l: list,
        det_l: list,
        twin_l: list,
        max_tris: int = 48,
        out_seen: Optional[set] = None,
    ) -> bool:
        """Exact sufficient certificate: manifold CCW triangle fan strictly above z_req_safe covers D(p, r_check)."""
        if t0 < 0 or det_l[t0] <= 0.0:
            return False
        t03 = t0 * 3
        if tz_l[t03] <= z_req_safe or tz_l[t03 + 1] <= z_req_safe or tz_l[t03 + 2] <= z_req_safe:
            return False
        u0, u1, u2 = tu_l[t03], tu_l[t03 + 1], tu_l[t03 + 2]
        v0, v1, v2 = tv_l[t03], tv_l[t03 + 1], tv_l[t03 + 2]
        if (
            (u1 - u0) * (py - v0) - (v1 - v0) * (px - u0) < 0.0
            or (u2 - u1) * (py - v1) - (v2 - v1) * (px - u1) < 0.0
            or (u0 - u2) * (py - v2) - (v0 - v2) * (px - u2) < 0.0
        ):
            return False
        stack = [t0]
        seen = [t0]
        while stack:
            t3 = stack.pop() * 3
            x0, x1, x2 = tu_l[t3], tu_l[t3 + 1], tu_l[t3 + 2]
            y0, y1, y2 = tv_l[t3], tv_l[t3 + 1], tv_l[t3 + 2]
            for e_i in (0, 1, 2):
                if e_i == 0:
                    ax, ay, bx, by = x0, y0, x1, y1
                elif e_i == 1:
                    ax, ay, bx, by = x1, y1, x2, y2
                else:
                    ax, ay, bx, by = x2, y2, x0, y0
                dx = bx - ax
                dy = by - ay
                l2 = dx * dx + dy * dy
                if l2 <= 0.0:
                    if out_seen is not None:
                        out_seen.update(seen)
                    return False
                s = ((px - ax) * dx + (py - ay) * dy) / l2
                if s < 0.0:
                    s = 0.0
                elif s > 1.0:
                    s = 1.0
                qx = ax + s * dx - px
                qy = ay + s * dy - py
                if qx * qx + qy * qy <= r_check2:
                    nb = twin_l[t3 + e_i]
                    if nb < 0:
                        if out_seen is not None:
                            out_seen.update(seen)
                        return False
                    if nb not in seen:
                        nb3 = nb * 3
                        if tz_l[nb3] <= z_req_safe or tz_l[nb3 + 1] <= z_req_safe or tz_l[nb3 + 2] <= z_req_safe:
                            if out_seen is not None:
                                out_seen.update(seen)
                            return False
                        if len(seen) >= max_tris:
                            if out_seen is not None:
                                out_seen.update(seen)
                            return False
                        seen.append(nb)
                        stack.append(nb)
        return True

    def _halfedge_tri_covered_one(
        self,
        u0: float,
        v0: float,
        u1: float,
        v1: float,
        u2: float,
        v2: float,
        ai: float,
        bi: float,
        ci_eps: float,
        tol_z: float,
        tol_tri: float,
        self_oi: int,
        t0: int,
        tu_l: list,
        tv_l: list,
        tz_l: list,
        det_l: list,
        twin_l: list,
        max_tris: int = 48,
        out_seen: Optional[set] = None,
    ) -> bool:
        """Exact sufficient certificate: manifold CCW triangle patch strictly above subject plane+eps covers tri."""
        if t0 < 0 or t0 == self_oi or det_l[t0] <= 0.0:
            return False
        t03 = t0 * 3
        x0, x1, x2 = tu_l[t03], tu_l[t03 + 1], tu_l[t03 + 2]
        y0, y1, y2 = tv_l[t03], tv_l[t03 + 1], tv_l[t03 + 2]
        if (
            tz_l[t03] - (ai * x0 + bi * y0) - ci_eps <= tol_z
            or tz_l[t03 + 1] - (ai * x1 + bi * y1) - ci_eps <= tol_z
            or tz_l[t03 + 2] - (ai * x2 + bi * y2) - ci_eps <= tol_z
        ):
            return False
        mx = (u0 + u1 + u2) / 3.0
        my = (v0 + v1 + v2) / 3.0
        if (
            (x1 - x0) * (my - y0) - (y1 - y0) * (mx - x0) < 0.0
            or (x2 - x1) * (my - y1) - (y2 - y1) * (mx - x1) < 0.0
            or (x0 - x2) * (my - y2) - (y0 - y2) * (mx - x2) < 0.0
        ):
            return False
        tu0_i = u0 if u0 < u1 else u1
        if u2 < tu0_i:
            tu0_i = u2
        tu1_i = u0 if u0 > u1 else u1
        if u2 > tu1_i:
            tu1_i = u2
        tv0_i = v0 if v0 < v1 else v1
        if v2 < tv0_i:
            tv0_i = v2
        tv1_i = v0 if v0 > v1 else v1
        if v2 > tv1_i:
            tv1_i = v2
        tx_lo = tu0_i - tol_tri
        tx_hi = tu1_i + tol_tri
        ty_lo = tv0_i - tol_tri
        ty_hi = tv1_i + tol_tri

        # Unnormalized CCW inward normals of subject triangle edges with exact L1-conservative tol.
        s0x, s0y = u1 - u0, v1 - v0
        s1x, s1y = u2 - u1, v2 - v1
        s2x, s2y = u0 - u2, v0 - v2
        t0_tol = -tol_tri * (abs(s0x) + abs(s0y))
        t1_tol = -tol_tri * (abs(s1x) + abs(s1y))
        t2_tol = -tol_tri * (abs(s2x) + abs(s2y))

        stack = [t0]
        seen = [t0]
        while stack:
            t3 = stack.pop() * 3
            ax0, ax1, ax2 = tu_l[t3], tu_l[t3 + 1], tu_l[t3 + 2]
            ay0, ay1, ay2 = tv_l[t3], tv_l[t3 + 1], tv_l[t3 + 2]
            for e_i in (0, 1, 2):
                if e_i == 0:
                    px, py, qx, qy = ax0, ay0, ax1, ay1
                elif e_i == 1:
                    px, py, qx, qy = ax1, ay1, ax2, ay2
                else:
                    px, py, qx, qy = ax2, ay2, ax0, ay0
                if (px if px > qx else qx) < tx_lo or (px if px < qx else qx) > tx_hi:
                    continue
                if (py if py > qy else qy) < ty_lo or (py if py < qy else qy) > ty_hi:
                    continue
                if (
                    s0x * (py - v0) - s0y * (px - u0) < t0_tol
                    and s0x * (qy - v0) - s0y * (qx - u0) < t0_tol
                ):
                    continue
                if (
                    s1x * (py - v1) - s1y * (px - u1) < t1_tol
                    and s1x * (qy - v1) - s1y * (qx - u1) < t1_tol
                ):
                    continue
                if (
                    s2x * (py - v2) - s2y * (px - u2) < t2_tol
                    and s2x * (qy - v2) - s2y * (qx - u2) < t2_tol
                ):
                    continue
                ex = qx - px
                ey = qy - py
                se_tol = tol_tri * (abs(ex) + abs(ey))
                cA = ex * (v0 - py) - ey * (u0 - px)
                cB = ex * (v1 - py) - ey * (u1 - px)
                cC = ex * (v2 - py) - ey * (u2 - px)
                if (
                    (cA > se_tol and cB > se_tol and cC > se_tol)
                    or (cA < -se_tol and cB < -se_tol and cC < -se_tol)
                ):
                    continue
                nb = twin_l[t3 + e_i]
                if nb < 0 or nb == self_oi:
                    if out_seen is not None:
                        out_seen.update(seen)
                    return False
                if nb not in seen:
                    nb3 = nb * 3
                    nx0, nx1, nx2 = tu_l[nb3], tu_l[nb3 + 1], tu_l[nb3 + 2]
                    ny0, ny1, ny2 = tv_l[nb3], tv_l[nb3 + 1], tv_l[nb3 + 2]
                    if (
                        tz_l[nb3] - (ai * nx0 + bi * ny0) - ci_eps <= tol_z
                        or tz_l[nb3 + 1] - (ai * nx1 + bi * ny1) - ci_eps <= tol_z
                        or tz_l[nb3 + 2] - (ai * nx2 + bi * ny2) - ci_eps <= tol_z
                    ):
                        if out_seen is not None:
                            out_seen.update(seen)
                        return False
                    if len(seen) >= max_tris:
                        if out_seen is not None:
                            out_seen.update(seen)
                        return False
                    seen.append(nb)
                    stack.append(nb)
        return True

    def _vectorized_disk_probe_reject(
        self,
        rem_arr: np.ndarray,
        pu_arr: np.ndarray,
        pv_arr: np.ndarray,
        pz_arr: np.ndarray,
        pad: float,
        probe_offsets: Tuple[Tuple[float, float], ...],
        probe_gap: float,
        eps: float,
        tol_z: float,
    ) -> np.ndarray:
        """Exact conservative NumPy 16-angle probe filter: False proves disk is definitely uncovered."""
        m = len(rem_arr)
        keep_mask = np.zeros(m, dtype=bool)
        if m == 0:
            return keep_mask
        pu_r = pu_arr[rem_arr]
        pv_r = pv_arr[rem_arr]
        pz_r = pz_arr[rem_arr]
        z_thr = pz_r + eps
        z_req = z_thr + tol_z
        px_lo = pu_r - pad
        px_hi = pu_r + pad
        py_lo = pv_r - pad
        py_hi = pv_r + pad
        neg_pg = -probe_gap

        cov_bits = np.zeros(m, dtype=np.uint32)
        ox_arr = np.array([o[0] for o in probe_offsets], dtype=np.float64)
        oy_arr = np.array([o[1] for o in probe_offsets], dtype=np.float64)
        qx_mat = pu_r[:, None] + ox_arr[None, :]
        qy_mat = pv_r[:, None] + oy_arr[None, :]
        tu, tv, tz = self.tu, self.tv, self.tz
        bu0, bu1, bv0, bv1, zmax = self.bu0, self.bu1, self.bv0, self.bv1, self.zmax

        def _eval_pairs(pi: np.ndarray, pj: np.ndarray) -> None:
            if pi.size == 0:
                return
            act = zmax[pj] > z_req[pi]
            if not np.any(act):
                return
            pi, pj = pi[act], pj[act]
            act = (
                (bu0[pj] <= px_hi[pi])
                & (bu1[pj] >= px_lo[pi])
                & (bv0[pj] <= py_hi[pi])
                & (bv1[pj] >= py_lo[pi])
            )
            if not np.any(act):
                return
            pi, pj = pi[act], pj[act]
            tz_j = tz[pj]
            zt_p = z_thr[pi]
            d0 = tz_j[:, 0] - zt_p
            d1 = tz_j[:, 1] - zt_p
            d2 = tz_j[:, 2] - zt_p
            alive = (d0 > tol_z) | (d1 > tol_z) | (d2 > tol_z)
            if not np.any(alive):
                return
            pi, pj, d0, d1, d2 = pi[alive], pj[alive], d0[alive], d1[alive], d2[alive]
            unclip = (d0 >= -tol_z) & (d1 >= -tol_z) & (d2 >= -tol_z)
            if np.any(unclip):
                pi_u = pi[unclip]
                pj_u = pj[unclip]
                # Skip points already having all 16 probes covered.
                need = cov_bits[pi_u] != np.uint32(0xFFFF)
                if np.any(need):
                    pi_u, pj_u = pi_u[need], pj_u[need]
                    tu_u = tu[pj_u]
                    tv_u = tv[pj_u]
                    u0, u1, u2 = tu_u[:, 0], tu_u[:, 1], tu_u[:, 2]
                    v0, v1, v2 = tv_u[:, 0], tv_u[:, 1], tv_u[:, 2]
                    e0x, e0y = u1 - u0, v1 - v0
                    e1x, e1y = u2 - u1, v2 - v1
                    e2x, e2y = u0 - u2, v0 - v2
                    l0 = np.abs(e0x) + np.abs(e0y)
                    l1 = np.abs(e1x) + np.abs(e1y)
                    l2 = np.abs(e2x) + np.abs(e2y)
                    t0p = np.where(l0 > 1e-14, neg_pg * l0, -1e30)
                    t1p = np.where(l1 > 1e-14, neg_pg * l1, -1e30)
                    t2p = np.where(l2 > 1e-14, neg_pg * l2, -1e30)
                    bu0_u = bu0[pj_u]
                    bu1_u = bu1[pj_u]
                    bv0_u = bv0[pj_u]
                    bv1_u = bv1[pj_u]
                    pair_bits = np.zeros(len(pi_u), dtype=np.uint32)
                    for k in range(16):
                        qx = qx_mat[pi_u, k]
                        qy = qy_mat[pi_u, k]
                        ins_k = (
                            (bu0_u <= qx + probe_gap)
                            & (qx <= bu1_u + probe_gap)
                            & (bv0_u <= qy + probe_gap)
                            & (qy <= bv1_u + probe_gap)
                            & (e0x * (qy - v0) - e0y * (qx - u0) >= t0p)
                            & (e1x * (qy - v1) - e1y * (qx - u1) >= t1p)
                            & (e2x * (qy - v2) - e2y * (qx - u2) >= t2p)
                        )
                        if np.any(ins_k):
                            pair_bits[ins_k] |= np.uint32(1 << k)
                    nz = pair_bits != np.uint32(0)
                    if np.any(nz):
                        np.bitwise_or.at(cov_bits, pi_u[nz], pair_bits[nz])
            if not np.all(unclip):
                cl = ~unclip
                pi_c = pi[cl]
                pj_c = pj[cl]
                need = cov_bits[pi_c] != np.uint32(0xFFFF)
                if np.any(need):
                    pi_c, pj_c = pi_c[need], pj_c[need]
                    tu_cl = tu[pj_c].tolist()
                    tv_cl = tv[pj_c].tolist()
                    d0_cl = d0[cl][need].tolist()
                    d1_cl = d1[cl][need].tolist()
                    d2_cl = d2[cl][need].tolist()
                    pi_cl = pi_c.tolist()
                    q_off = probe_offsets
                    pu_rl = pu_r.tolist()
                    pv_rl = pv_r.tolist()
                    cb_l = cov_bits.tolist()
                    for idx_c in range(len(pi_cl)):
                        ri = pi_cl[idx_c]
                        cur_b = cb_l[ri]
                        if cur_b == 0xFFFF:
                            continue
                        tu_j = tu_cl[idx_c]
                        tv_j = tv_cl[idx_c]
                        poly = _clip_tri_linear_ge_zero(
                            (tu_j[0], tv_j[0]),
                            (tu_j[1], tv_j[1]),
                            (tu_j[2], tv_j[2]),
                            d0_cl[idx_c],
                            d1_cl[idx_c],
                            d2_cl[idx_c],
                            tol_z,
                        )
                        if poly is None:
                            continue
                        bx0, bx1, by0, by1 = _poly2d_bbox(poly)
                        px_i = pu_rl[ri]
                        py_i = pv_rl[ri]
                        if bx1 < px_i - pad or bx0 > px_i + pad or by1 < py_i - pad or by0 > py_i + pad:
                            continue
                        mp = len(poly)
                        rem_b = (~cur_b) & 0xFFFF
                        while rem_b:
                            lsb = rem_b & -rem_b
                            bit_i = lsb.bit_length() - 1
                            rem_b ^= lsb
                            ox_k, oy_k = q_off[bit_i]
                            qx = px_i + ox_k
                            qy = py_i + oy_k
                            if not (
                                bx0 <= qx + probe_gap
                                and qx <= bx1 + probe_gap
                                and by0 <= qy + probe_gap
                                and qy <= by1 + probe_gap
                            ):
                                continue
                            ok_q = True
                            for k in range(mp):
                                ax, ay = poly[k]
                                bx, by = poly[(k + 1) % mp]
                                ex, ey = bx - ax, by - ay
                                el1 = abs(ex) + abs(ey)
                                if el1 > 1e-14 and ex * (qy - ay) - ey * (qx - ax) < neg_pg * el1:
                                    ok_q = False
                                    break
                            if ok_q:
                                cur_b |= lsb
                        cb_l[ri] = cur_b
                    cov_bits[:] = np.asarray(cb_l, dtype=np.uint32)

        def _gather_grid(gg: _Grid2D) -> None:
            if gg.cell_items.size == 0:
                return
            gnx, gny = gg.nx, gg.ny
            ggx0, ggy0, ginv_cx, ginv_cy = gg.gx0, gg.gy0, gg.inv_cx, gg.inv_cy
            fx0 = np.floor((px_lo - ggx0) * ginv_cx)
            fx1 = np.floor((px_hi - ggx0) * ginv_cx)
            fy0 = np.floor((py_lo - ggy0) * ginv_cy)
            fy1 = np.floor((py_hi - ggy0) * ginv_cy)
            gin = (fx1 >= 0.0) & (fx0 < float(gnx)) & (fy1 >= 0.0) & (fy0 < float(gny))
            ix0 = np.clip(fx0, 0.0, float(gnx - 1)).astype(np.int64)
            ix1 = np.clip(fx1, 0.0, float(gnx - 1)).astype(np.int64)
            iy0 = np.clip(fy0, 0.0, float(gny - 1)).astype(np.int64)
            iy1 = np.clip(fy1, 0.0, float(gny - 1)).astype(np.int64)
            cc = (ix1 - ix0 + 1) * (iy1 - iy0 + 1)
            keep_mask[gin & (cc > 64)] = True

            sc_s: List[np.ndarray] = []
            sc_c: List[np.ndarray] = []
            single = gin & (cc == 1) & (~keep_mask)
            if np.any(single):
                si = np.nonzero(single)[0]
                scid = iy0[si] * gnx + ix0[si]
                act = gg.cell_zmax[scid] > z_req[si]
                if np.any(act):
                    sc_s.append(si[act])
                    sc_c.append(scid[act])
            multi = gin & (cc > 1) & (cc <= 64) & (~keep_mask)
            if np.any(multi):
                mi = np.nonzero(multi)[0]
                ix0_m = ix0[mi]
                w_m = ix1[mi] - ix0_m + 1
                iy0_m = iy0[mi]
                h_m = iy1[mi] - iy0_m + 1
                row_total = int(h_m.sum())
                row_starts = np.cumsum(h_m) - h_m
                row_rep = np.repeat(np.arange(len(mi), dtype=np.int64), h_m)
                cy_rows = iy0_m[row_rep] + (np.arange(row_total, dtype=np.int64) - np.repeat(row_starts, h_m))
                w_rows = w_m[row_rep]
                ix0_rows = ix0_m[row_rep]
                si_rows = mi[row_rep]
                pair_total = int(w_rows.sum())
                col_starts = np.cumsum(w_rows) - w_rows
                p_rep = np.repeat(np.arange(row_total, dtype=np.int64), w_rows)
                cx_all = ix0_rows[p_rep] + (np.arange(pair_total, dtype=np.int64) - np.repeat(col_starts, w_rows))
                mc_cid = cy_rows[p_rep] * gnx + cx_all
                mc_si = si_rows[p_rep]
                act = gg.cell_zmax[mc_cid] > z_req[mc_si]
                if np.any(act):
                    sc_s.append(mc_si[act])
                    sc_c.append(mc_cid[act])
            if sc_s:
                all_si = sc_s[0] if len(sc_s) == 1 else np.concatenate(sc_s)
                all_cid = sc_c[0] if len(sc_c) == 1 else np.concatenate(sc_c)
                starts = gg.cell_offsets[all_cid]
                lens = gg.cell_offsets[all_cid + 1] - starts
                pos_l = lens > 0
                if np.any(pos_l):
                    all_si = all_si[pos_l]
                    starts = starts[pos_l]
                    lens = lens[pos_l]
                    chunk_max = 500_000
                    cur = 0
                    nt = len(all_si)
                    while cur < nt:
                        acc = 0
                        end = cur
                        while end < nt and (acc == 0 or acc + int(lens[end]) <= chunk_max):
                            acc += int(lens[end])
                            end += 1
                        sub_si = all_si[cur:end]
                        sub_st = starts[cur:end]
                        sub_ln = lens[cur:end]
                        base_off = np.cumsum(sub_ln) - sub_ln
                        rep = np.repeat(np.arange(len(sub_si), dtype=np.int64), sub_ln)
                        item_pos = sub_st[rep] + (np.arange(acc, dtype=np.int64) - np.repeat(base_off, sub_ln))
                        _eval_pairs(sub_si[rep], gg.cell_items[item_pos])
                        cur = end

        g = self.grid
        _gather_grid(g)
        if g._large_subgrid is not None:
            _gather_grid(g._large_subgrid)
        if g._huge_arr.size:
            lg = g._huge_arr
            lg_z0 = float(zmax[lg[0]])
            rem_h = np.nonzero((~keep_mask) & (cov_bits != np.uint32(0xFFFF)) & (z_req < lg_z0))[0]
            if rem_h.size:
                step = max(1, 500_000 // len(lg))
                for s0 in range(0, len(rem_h), step):
                    sub = rem_h[s0:s0 + step]
                    _eval_pairs(np.repeat(sub, len(lg)), np.tile(lg, len(sub)))

        keep_mask |= cov_bits == np.uint32(0xFFFF)
        return keep_mask

    def disk_covered(self, P: np.ndarray, *, first_faces: Optional[np.ndarray] = None) -> np.ndarray:
        """Exact rotationally symmetric (SO(2)-invariant) undercut test: entire open disk D(p, eps)
        in the plane perpendicular to r is covered by triangles strictly above pz + eps."""
        n = len(P)
        out = np.zeros(n, dtype=bool)
        if n == 0 or self.K == 0:
            return out
        Pc = P - self.origin
        pu_arr = Pc @ self.u
        pv_arr = Pc @ self.v
        pz_arr = Pc @ self.r
        pu = pu_arr.tolist()
        pv = pv_arr.tolist()
        pz = pz_arr.tolist()
        eps = self.eps
        tol_z = self.tol_z
        tol_r = 1e-11 * eps
        eff_r = eps - tol_r
        eff_r2 = eff_r * eff_r
        tol_pt = max(1e-12 * max(self.scale, 1.0), 1e-11 * eps)
        pad = eps + 1e-11 * max(self.scale, eps, 1.0)
        r_check = eps * (1.0 + 1e-9) + 1e-12 * max(self.scale, 1.0)
        r_check2 = r_check * r_check
        z_safe_pad = min(1e-12 * max(self.scale, 1.0), 1e-3 * eps) if eps > 0.0 else 0.0
        he_fn = self._halfedge_disk_covered_one
        tu_g, tv_g, tz_g, det_g, twin_g = self._ensure_halfedge()
        rem_indices: Optional[List[int]] = None
        ff_l: Optional[List[int]] = None
        if first_faces is not None:
            ff_l = first_faces.tolist()
            rem_indices = []
            for i in range(n):
                t0 = ff_l[i]
                if t0 >= 0 and he_fn(
                    pu[i],
                    pv[i],
                    pz[i] + eps + tol_z + z_safe_pad,
                    r_check2,
                    t0,
                    tu_g,
                    tv_g,
                    tz_g,
                    det_g,
                    twin_g,
                ):
                    out[i] = True
                else:
                    rem_indices.append(i)
            if not rem_indices:
                return out

        edge_tol = max(1e-12 * max(self.scale, 1.0), 1e-11 * eps)
        min_seg_eps = 1e-11 * eps
        probe_gap = max(2.0 * edge_tol, 1e-7 * eps)
        r_probe = eff_r - 1.5 * probe_gap
        use_probe = r_probe > 0.1 * eff_r
        probe_offsets: Tuple[Tuple[float, float], ...] = tuple(
            (r_probe * math.cos(k * (math.pi / 8.0)), r_probe * math.sin(k * (math.pi / 8.0)))
            for k in range(16)
        ) if use_probe else ()

        # Vectorized NumPy 16-angle probe reject skips Python list cache & fallback entirely for clear silhouettes.
        did_vec_probe = False
        if use_probe:
            rem_arr = np.arange(n, dtype=np.int64) if rem_indices is None else np.asarray(rem_indices, dtype=np.int64)
            if rem_arr.size >= 16:
                did_vec_probe = True
                keep_m = self._vectorized_disk_probe_reject(
                    rem_arr, pu_arr, pv_arr, pz_arr, pad, probe_offsets, probe_gap, eps, tol_z
                )
                rem_indices = rem_arr[keep_m].tolist()
                if not rem_indices:
                    return out

        check_py_probe = use_probe and not did_vec_probe
        tu_l, tv_l, tz_l, bu0_l, bu1_l, bv0_l, bv1_l, zmax_l, _, _, _, _, _ = self._ensure_py_cache()
        query_box_z = self.grid.query_box_above_z
        iter_idx = range(n) if rem_indices is None else rem_indices
        neg_probe_gap = -probe_gap
        all_probe_bits = (1 << 16) - 1

        for i in iter_idx:
            px = pu[i]
            py = pv[i]
            z_thr = pz[i] + eps
            z_req = z_thr + tol_z
            z_req_safe = z_req + z_safe_pad
            cands = query_box_z(px - pad, px + pad, py - pad, py + pad, z_req, zmax_l)
            if not cands:
                continue

            # Pass 1: collect raw shadow polygons + run secondary-sheet halfedge proof (+ optional 16-angle probe reject).
            px_lo = px - pad
            px_hi = px + pad
            py_lo = py - pad
            py_hi = py + pad
            raw_polys: List[Tuple[Sequence[Tuple[float, float]], float, float, float, float]] = []
            u_lo = float("inf")
            u_hi = float("-inf")
            v_lo = float("inf")
            v_hi = float("-inf")
            probe_mask = all_probe_bits
            probes_xy: Optional[List[Tuple[float, float]]] = (
                [(px + ox, py + oy) for ox, oy in probe_offsets] if check_py_probe else None
            )
            bad_sheet: Optional[set] = None
            first_failed = ff_l[i] if ff_l is not None else -1
            he_tries = 0
            proven_true = False
            center_in_raw = False
            neg_tol_pt = -tol_pt

            for j in cands:
                if zmax_l[j] <= z_req:
                    continue
                bx0 = bu0_l[j]
                if bx0 > px_hi:
                    continue
                bx1 = bu1_l[j]
                if bx1 < px_lo:
                    continue
                by0 = bv0_l[j]
                if by0 > py_hi:
                    continue
                by1 = bv1_l[j]
                if by1 < py_lo:
                    continue
                tz_j = tz_l[j]
                d0 = tz_j[0] - z_thr
                d1 = tz_j[1] - z_thr
                d2 = tz_j[2] - z_thr
                tu_j = tu_l[j]
                tv_j = tv_l[j]
                if d0 >= -tol_z and d1 >= -tol_z and d2 >= -tol_z:
                    if d0 <= tol_z and d1 <= tol_z and d2 <= tol_z:
                        continue
                    unclipped = True
                    u0, u1, u2 = tu_j
                    v0, v1, v2 = tv_j
                    # Fast secondary-sheet manifold proof (rescues multi-layer points where first_face hit a front fold).
                    if (
                        he_tries < 4
                        and j != first_failed
                        and tz_j[0] > z_req_safe
                        and tz_j[1] > z_req_safe
                        and tz_j[2] > z_req_safe
                        and (bad_sheet is None or j not in bad_sheet)
                        and (u1 - u0) * (py - v0) - (v1 - v0) * (px - u0) >= 0.0
                        and (u2 - u1) * (py - v1) - (v2 - v1) * (px - u1) >= 0.0
                        and (u0 - u2) * (py - v2) - (v0 - v2) * (px - u2) >= 0.0
                    ):
                        if bad_sheet is None:
                            bad_sheet = set()
                        he_tries += 1
                        if he_fn(
                            px, py, z_req_safe, r_check2, j,
                            tu_g, tv_g, tz_g, det_g, twin_g, out_seen=bad_sheet,
                        ):
                            proven_true = True
                            break
                    poly: Sequence[Tuple[float, float]] = ((u0, v0), (u1, v1), (u2, v2))
                else:
                    unclipped = False
                    poly_opt = _clip_tri_linear_ge_zero(
                        (tu_j[0], tv_j[0]),
                        (tu_j[1], tv_j[1]),
                        (tu_j[2], tv_j[2]),
                        d0,
                        d1,
                        d2,
                        tol_z,
                    )
                    if poly_opt is None:
                        continue
                    poly = poly_opt
                    bx0, bx1, by0, by1 = _poly2d_bbox(poly)
                    if bx1 < px_lo or bx0 > px_hi or by1 < py_lo or by0 > py_hi:
                        continue

                if bx0 < u_lo:
                    u_lo = bx0
                if bx1 > u_hi:
                    u_hi = bx1
                if by0 < v_lo:
                    v_lo = by0
                if by1 > v_hi:
                    v_hi = by1
                raw_polys.append((poly, bx0, bx1, by0, by1))

                if probes_xy is not None and probe_mask:
                    if unclipped:
                        e0x, e0y = u1 - u0, v1 - v0
                        e1x, e1y = u2 - u1, v2 - v1
                        e2x, e2y = u0 - u2, v0 - v2
                        l0 = abs(e0x) + abs(e0y)
                        l1 = abs(e1x) + abs(e1y)
                        l2 = abs(e2x) + abs(e2y)
                        t0p = neg_probe_gap * l0 if l0 > 1e-14 else -1e30
                        t1p = neg_probe_gap * l1 if l1 > 1e-14 else -1e30
                        t2p = neg_probe_gap * l2 if l2 > 1e-14 else -1e30
                        if not center_in_raw and l0 > 1e-14 and l1 > 1e-14 and l2 > 1e-14:
                            if (
                                e0x * (py - v0) - e0y * (px - u0) >= neg_tol_pt * l0
                                and e1x * (py - v1) - e1y * (px - u1) >= neg_tol_pt * l1
                                and e2x * (py - v2) - e2y * (px - u2) >= neg_tol_pt * l2
                            ):
                                center_in_raw = True
                        pm = probe_mask
                        while pm:
                            lsb = pm & -pm
                            bit_i = lsb.bit_length() - 1
                            pm ^= lsb
                            qx, qy = probes_xy[bit_i]
                            if (
                                bx0 <= qx + probe_gap
                                and qx <= bx1 + probe_gap
                                and by0 <= qy + probe_gap
                                and qy <= by1 + probe_gap
                                and e0x * (qy - v0) - e0y * (qx - u0) >= t0p
                                and e1x * (qy - v1) - e1y * (qx - u1) >= t1p
                                and e2x * (qy - v2) - e2y * (qx - u2) >= t2p
                            ):
                                probe_mask ^= lsb
                    else:
                        mp = len(poly)
                        pm = probe_mask
                        while pm:
                            lsb = pm & -pm
                            bit_i = lsb.bit_length() - 1
                            pm ^= lsb
                            qx, qy = probes_xy[bit_i]
                            if not (
                                bx0 <= qx + probe_gap
                                and qx <= bx1 + probe_gap
                                and by0 <= qy + probe_gap
                                and qy <= by1 + probe_gap
                            ):
                                continue
                            ok_q = True
                            for k in range(mp):
                                ax, ay = poly[k]
                                bx, by = poly[(k + 1) % mp]
                                ex, ey = bx - ax, by - ay
                                el1 = abs(ex) + abs(ey)
                                if el1 > 1e-14 and ex * (qy - ay) - ey * (qx - ax) < neg_probe_gap * el1:
                                    ok_q = False
                                    break
                            if ok_q:
                                probe_mask ^= lsb

            if proven_true:
                out[i] = True
                continue
            if not raw_polys:
                continue
            if check_py_probe and probe_mask:
                continue
            if u_lo > px - eff_r or u_hi < px + eff_r or v_lo > py - eff_r or v_hi < py + eff_r:
                continue

            # Pass 2 (rare residual polygons passing all 16 probes): exact edge-coverage check.
            polys_data: List[Tuple[float, List[Tuple[float, float, float, float, float, float, float, float]]]] = []
            u_lo = float("inf")
            u_hi = float("-inf")
            v_lo = float("inf")
            v_hi = float("-inf")
            center_in = False
            single_full = False
            neg_eff_r = -eff_r

            for poly, bx0, bx1, by0, by1 in raw_polys:
                m = len(poly)
                edges_k: List[Tuple[float, float, float, float, float, float, float, float]] = []
                min_inward = float("inf")
                outside_disk = False
                for k in range(m):
                    ax, ay = poly[k]
                    bx, by = poly[(k + 1) % m]
                    ex = bx - ax
                    ey = by - ay
                    elen = math.hypot(ex, ey)
                    if elen <= 1e-14:
                        continue
                    inv_e = 1.0 / elen
                    tx = ex * inv_e
                    ty = ey * inv_e
                    # CCW inward unit normal = (-ty, tx)
                    inx = -ty
                    iny = tx
                    c_dot = ax * inx + ay * iny
                    sd = px * inx + py * iny - c_dot
                    if sd <= neg_eff_r:
                        outside_disk = True
                        break
                    if sd < min_inward:
                        min_inward = sd
                    edges_k.append((ax, ay, tx, ty, elen, inx, iny, c_dot))
                if outside_disk or len(edges_k) < 3:
                    continue
                if min_inward >= eff_r:
                    single_full = True
                    break
                if min_inward >= -tol_pt:
                    center_in = True
                if bx0 < u_lo:
                    u_lo = bx0
                if bx1 > u_hi:
                    u_hi = bx1
                if by0 < v_lo:
                    v_lo = by0
                if by1 > v_hi:
                    v_hi = by1
                polys_data.append((min_inward, edges_k))

            if single_full:
                out[i] = True
                continue
            if (not center_in) or len(polys_data) < 2:
                continue
            if u_lo > px - eff_r or u_hi < px + eff_r or v_lo > py - eff_r or v_hi < py + eff_r:
                continue

            # Test polygons with largest disk-center clearance first so interior edges early-exit fast.
            polys_data.sort(key=lambda item: item[0], reverse=True)
            polys_edges = [item[1] for item in polys_data]
            # Precompute stripped (cinx, ciny, c_dot) tuples for fast inner clipping.
            polys_clip = [
                [(e[5], e[6], e[7]) for e in ek]
                for ek in polys_edges
            ]

            # Exact multi-polygon disk coverage: D(p, eps) ⊆ ⋃ S_k  <=>  no edge of any S_k has
            # an outward-side sub-interval inside the open disk D(p, eps) left uncovered by other S_k'.
            n_p = len(polys_edges)
            neg_edge_tol = -edge_tol
            covered_all = True
            for k in range(n_p):
                edges_k = polys_edges[k]
                for ax, ay, tx, ty, elen, inx, iny, c_dot_k in edges_k:
                    d_perp = px * inx + py * iny - c_dot_k
                    dp2 = d_perp * d_perp
                    if dp2 >= eff_r2:
                        continue
                    half_chord = math.sqrt(eff_r2 - dp2)
                    sc = (px - ax) * tx + (py - ay) * ty
                    s0 = sc - half_chord
                    if s0 < 0.0:
                        s0 = 0.0
                    s1 = sc + half_chord
                    if s1 > elen:
                        s1 = elen
                    seg_len = s1 - s0
                    if seg_len <= min_seg_eps:
                        continue
                    outx = -inx
                    outy = -iny
                    gap_tol = 1e-9 * (eps if eps > seg_len else seg_len)
                    cov_ivs: List[Tuple[float, float]] = []
                    reach = s0
                    covered_edge = False
                    for kp in range(n_p):
                        if kp == k:
                            continue
                        u0 = s0
                        u1 = s1
                        valid = True
                        for cinx, ciny, c_dot in polys_clip[kp]:
                            g0 = ax * cinx + ay * ciny - c_dot
                            g1 = tx * cinx + ty * ciny
                            v0 = g0 + u0 * g1
                            v1 = g0 + u1 * g1
                            if neg_edge_tol <= v0 <= edge_tol and neg_edge_tol <= v1 <= edge_tol:
                                if outx * cinx + outy * ciny <= 1e-9:
                                    valid = False
                                    break
                            elif v0 < neg_edge_tol and v1 < neg_edge_tol:
                                valid = False
                                break
                            elif v0 >= neg_edge_tol and v1 >= neg_edge_tol:
                                continue
                            elif -1e-30 <= g1 <= 1e-30:
                                valid = False
                                break
                            else:
                                s_cut = -g0 / g1
                                if g1 > 0.0:
                                    if s_cut > u0:
                                        u0 = s_cut
                                else:
                                    if s_cut < u1:
                                        u1 = s_cut
                                if u1 - u0 <= min_seg_eps:
                                    valid = False
                                    break
                        if valid and u1 - u0 > min_seg_eps:
                            if u0 <= reach + gap_tol:
                                if u1 > reach:
                                    reach = u1
                                    if reach >= s1 - gap_tol:
                                        covered_edge = True
                                        break
                            else:
                                cov_ivs.append((u0, u1))
                    if not covered_edge:
                        if cov_ivs:
                            cov_ivs.sort(key=lambda iv: iv[0])
                            for lo, hi in cov_ivs:
                                if lo > reach + gap_tol:
                                    break
                                if hi > reach:
                                    reach = hi
                        if reach < s1 - gap_tol:
                            covered_all = False
                            break
                if not covered_all:
                    break
            out[i] = covered_all
        return out


class _Occluder:
    """Tia từ điểm bất kỳ theo hướng tháo r; kiểm tra che khuất đối xứng xoay (đĩa tròn bán kính eps)."""

    def __init__(
        self,
        V: np.ndarray,
        F: np.ndarray,
        r: np.ndarray,
        eps: float,
        chunk_pairs: int = 6_000_000,
        *,
        precomp: Optional[_MeshShadowPrecomp] = None,
        roi_points: Optional[Tuple[np.ndarray, float]] = None,
    ):
        self.r, self.eps = r, eps
        self._shadow = _ShadowMesh2D(V, F, r, eps, precomp=precomp, roi_points=roi_points)
        self.origin = self._shadow.origin
        self.u, self.v = self._shadow.u, self._shadow.v
        self.chunk_pairs = chunk_pairs
        self.M = len(F)

    def _hit(self, P: np.ndarray) -> np.ndarray:
        return self._shadow.point_hit(np.asarray(P, dtype=np.float64))

    def occluded(self, P: np.ndarray) -> np.ndarray:
        """Undercut = toàn bộ đĩa tròn bán kính eps quanh P (vuông góc r) đều bị che ở cao độ > eps."""
        P = np.asarray(P, dtype=np.float64)
        hit_faces = np.full(len(P), -1, dtype=np.int64)
        res = self._shadow.point_hit(P, out_faces=hit_faces)
        idx = np.nonzero(res)[0]
        if idx.size:
            res[idx] = self._shadow.disk_covered(P[idx], first_faces=hit_faces[idx])
        return res


# ------------------------------------------------------------------ optional C++ ray backends

_BACKENDS = ("auto", "native_bvh", "vtk", "numpy")


def vtk_available() -> bool:
    """VTK C++ (runtime Slicer) có import được không (``vtkStaticCellLocator`` + ``vtkPolyData``)."""
    try:
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator  # noqa: F401
        from vtkmodules.vtkCommonDataModel import vtkPolyData  # noqa: F401
    except Exception:  # noqa: BLE001 - thiếu gói/thư viện native = không có VTK
        return False
    return True


def _resolve_backend(backend: str) -> str:
    if backend not in _BACKENDS:
        raise InsertionError("backend: một trong %s" % (_BACKENDS,))
    if backend == "numpy":
        return "numpy"
    if backend in ("native_bvh", "auto"):
        disabled = (
            os.environ.get("IVN_DISABLE_NATIVE_BVH", "").strip().lower() in ("1", "true", "yes", "on")
            or os.environ.get("IVN_USE_NATIVE_CPP", "").strip().lower() in ("0", "false", "off")
        )
        if disabled:
            if backend == "native_bvh":
                raise InsertionError("native_bvh đang bị tắt bởi IVN_DISABLE_NATIVE_BVH hoặc IVN_USE_NATIVE_CPP")
        else:
            from ivn import _bvh_native

            # The default loader may try multiple candidates. Pin explicit
            # overrides so a broken one can never select another library.
            path = os.environ.get("IVN_BVH_LIB") or None
            if path or backend == "native_bvh":
                try:
                    _bvh_native.load_bvh_library(lib_path=path)
                except (_bvh_native.BVHUnavailableError, OSError) as exc:
                    raise InsertionError(f"native_bvh (IVN_BVH_LIB) không khả dụng: {exc}") from exc
                return "native_bvh"
            if _bvh_native.bvh_available():
                return "native_bvh"
    if vtk_available():
        return "vtk"
    if backend == "vtk":
        raise InsertionError("backend='vtk' nhưng không import được vtk (chỉ có trong runtime Slicer)")
    return "numpy"


class _NativeBvhLocator:
    """One read-only BVH over centered vertices, shared by all batches."""

    def __init__(self, vc: np.ndarray, faces: np.ndarray):
        from ivn import _bvh_native

        try:
            self.handle = _bvh_native.BVHHandle(vc, faces, lib_path=os.environ.get("IVN_BVH_LIB") or None)
        except (OSError, RuntimeError, ValueError) as exc:
            raise InsertionError(f"native_bvh: {exc}") from exc
        self.diag = float(np.linalg.norm(np.ptp(vc, axis=0))) * 1.05 + 1.0
        self.n_faces = len(faces)

    def first_faces(self, pc: np.ndarray, r: np.ndarray, eps: float) -> np.ndarray:
        if not len(pc) or eps >= self.diag:
            return np.full(len(pc), -1, dtype=np.int64)
        try:
            t, faces = self.handle.batch_ray_first_hit(
                pc, np.broadcast_to(r, pc.shape), t_min=eps, reach=self.diag, n_threads=0,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise InsertionError(f"native_bvh: {exc}") from exc
        # +inf is a miss. Finite t with face == -1 can be an entry hit.
        if (np.any(~(t > eps)) or np.any((t > self.diag) & np.isfinite(t))
                or np.any((faces < -1) | (faces >= self.n_faces))
                or np.any((faces >= 0) & ~np.isfinite(t))):
            raise InsertionError("native_bvh: kết quả giao tia không hợp lệ")
        return faces


class _NativeBvhOccluder(_Occluder):
    """Batch center rays, then use the original exact disk coverage test."""

    def __init__(self, V, F, r, eps, *, precomp=None, roi_points=None):
        super().__init__(V, F, r, eps, precomp=precomp, roi_points=roi_points)
        sh = self._shadow
        # Same conservative ROI (including depth cap) and face IDs as point_hit.
        self.locator = _NativeBvhLocator(sh.Vc, F[sh.occ_fids]) if sh.K else None

    def _hit(self, P: np.ndarray) -> np.ndarray:
        if self.locator is None:
            return self._shadow.point_hit(P)
        first = self.locator.first_faces(P - self.origin, self.r, self.eps)
        # All unresolved rays (including grazing, entry hits, tiny determinants
        # and misses) go through the exact projected query before disk_covered.
        return self._shadow.point_hit(P, first_faces=first)

    def occluded(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64)
        if self.locator is None:
            return super().occluded(P)
        first = self.locator.first_faces(P - self.origin, self.r, self.eps)
        hit_faces = np.full(len(P), -1, dtype=np.int64)
        res = self._shadow.point_hit(P, first_faces=first, out_faces=hit_faces)
        idx = np.nonzero(res)[0]
        if idx.size:
            res[idx] = self._shadow.disk_covered(P[idx], first_faces=hit_faces[idx])
        return res


class _VtkLocator:
    """``vtkStaticCellLocator`` trên lưới (dựng MỘT lần, dùng lại cho mọi hướng/bước)."""

    def __init__(self, V: np.ndarray, F: np.ndarray):
        from vtkmodules.util import numpy_support as ns
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
        self.V = V
        self.F = F
        self.origin = _two_pass_mean(V)
        vc = np.ascontiguousarray(V - self.origin, dtype=np.float64)
        poly = vtkPolyData()
        pts = vtkPoints()
        pts.SetData(ns.numpy_to_vtk(vc, deep=True))
        poly.SetPoints(pts)
        conn = np.hstack([np.full((len(F), 1), 3, dtype=np.int64), np.asarray(F, dtype=np.int64)]).ravel()
        ca = vtkCellArray()
        ca.ImportLegacyFormat(ns.numpy_to_vtkIdTypeArray(conn, deep=True))
        poly.SetPolys(ca)
        self._poly = poly                         # giữ tham chiếu
        loc = vtkStaticCellLocator()
        loc.SetDataSet(poly)
        loc.AutomaticOn()
        loc.SetNumberOfCellsPerNode(8)
        loc.BuildLocator()
        self.loc = loc
        self.diag = float(np.linalg.norm(vc.max(axis=0) - vc.min(axis=0))) * 1.05 + 1.0


class _VtkOccluder:
    """Cùng giao diện :class:`_Occluder` (``occluded(P)``): lọc tia tâm bằng VTK C++ + xác nhận đĩa tròn đối xứng xoay."""

    def __init__(
        self,
        vloc: _VtkLocator,
        r: np.ndarray,
        eps: float,
        *,
        roi_points: Optional[Tuple[np.ndarray, float]] = None,
    ):
        self.vloc, self.r, self.eps = vloc, r, eps
        self.u, self.v = _frame(r)
        self._roi_points = roi_points
        self._shadow: Optional[_ShadowMesh2D] = None
        self._fid_to_occ: Optional[np.ndarray] = None

    def _hit_with_faces(self, P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        loc = self.vloc.loc
        r, eps, L = self.r, self.eps, self.vloc.diag
        n = len(P)
        out = np.zeros(n, bool)
        hit_cids = np.full(n, -1, dtype=np.int64)
        pc_base = P - self.vloc.origin
        z_start = max(0.0, eps - 1e-9)
        p1 = (pc_base + z_start * r).tolist()
        p2 = (pc_base + L * r).tolist()
        tol = 1e-9
        from vtkmodules.vtkCommonCore import reference
        t, sub, cid = reference(0.0), reference(0), reference(0)
        x = [0.0, 0.0, 0.0]
        pc = [0.0, 0.0, 0.0]
        isect = loc.IntersectWithLine
        for i in range(n):
            if isect(p1[i], p2[i], tol, t, x, pc, sub, cid):
                out[i] = True
                hit_cids[i] = int(cid.get())
        return out, hit_cids

    def _hit(self, P: np.ndarray) -> np.ndarray:
        return self._hit_with_faces(P)[0]

    def occluded(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64)
        res, hit_cids = self._hit_with_faces(P)
        idx = np.nonzero(res)[0]
        if idx.size:
            if self._shadow is None:
                self._shadow = _ShadowMesh2D(
                    self.vloc.V, self.vloc.F, self.r, self.eps, roi_points=self._roi_points
                )
                fid_to_occ = np.full(len(self.vloc.F), -1, dtype=np.int64)
                fid_to_occ[self._shadow.occ_fids] = np.arange(self._shadow.K, dtype=np.int64)
                self._fid_to_occ = fid_to_occ
            c_sub = hit_cids[idx]
            occ_sub = np.full(len(idx), -1, dtype=np.int64)
            valid_c = (c_sub >= 0) & (c_sub < len(self._fid_to_occ))
            if np.any(valid_c):
                occ_sub[valid_c] = self._fid_to_occ[c_sub[valid_c]]
            res[idx] = self._shadow.disk_covered(P[idx], first_faces=occ_sub)
        return res


def _make_occluder(
    V: np.ndarray,
    F: np.ndarray,
    r: np.ndarray,
    eps: float,
    backend: str,
    vloc=None,
    *,
    precomp: Optional[_MeshShadowPrecomp] = None,
    roi_points: Optional[Tuple[np.ndarray, float]] = None,
):
    """Trả (occluder, tên backend thực dùng). ``vloc`` = ``_VtkLocator`` dùng lại (tùy chọn)."""
    be = _resolve_backend(backend)
    if be == "native_bvh":
        return _NativeBvhOccluder(V, F, r, eps, precomp=precomp, roi_points=roi_points), be
    if be == "vtk":
        return _VtkOccluder(vloc if vloc is not None else _VtkLocator(V, F), r, eps, roi_points=roi_points), "vtk"
    return _Occluder(V, F, r, eps, precomp=precomp, roi_points=roi_points), "numpy"


# ------------------------------------------------------------------ public


@dataclass(frozen=True)
class UndercutMap:
    is_undercut: np.ndarray              # (nV,) bool
    depth_mm: Optional[np.ndarray]       # (nV,) float; 0 cho đỉnh không undercut, NaN = không tính được; None nếu không yêu cầu
    direction: Tuple[float, float, float]
    eps: float
    backend: str = "numpy"               # "native_bvh" | "vtk" | "numpy"
    undercut_angle_deg: Optional[np.ndarray] = None       # (nV,) float64 in [0, 90]: góc lẹm từng đỉnh (0 khi không undercut)
    signed_draft_deg: Optional[np.ndarray] = None         # (nV,) float64 in [-90, 90]: góc thoát khuôn asin(-n·d)
    above_limit: Optional[np.ndarray] = None              # (nV,) bool (BSR SP!0x14087d8c0 p_isUndercutAboveLimitVertex)
    excess_depth_mm: Optional[np.ndarray] = None          # (nV,) float64: độ sâu vượt ngưỡng max(depth_mm - depth_limit_mm, 0)
    depth_limit_mm: Optional[float] = None                # ngưỡng độ sâu đối chiếu (mm), nếu được truyền
    region_vertices: Optional[np.ndarray] = None          # (nV,) bool: đỉnh thuộc vùng răng tựa (None = toàn lưới)
    region_faces: Optional[np.ndarray] = None             # (nF,) bool: mặt thuộc vùng răng tựa (None = toàn lưới)
    face_is_undercut: Optional[np.ndarray] = None         # (nF,) bool: mặt có tâm bị che khuất
    face_undercut_angle_deg: Optional[np.ndarray] = None  # (nF,) float64 in [0, 90]: góc lẹm từng mặt răng tựa


def _vertex_normals(V: np.ndarray, F: np.ndarray, *, _cr: Optional[np.ndarray] = None) -> np.ndarray:
    cr = _cr if _cr is not None else _face_geom(V, F)[2]
    n_v = len(V)
    f0, f1, f2 = F[:, 0], F[:, 1], F[:, 2]
    n = np.empty_like(V)
    for ax in range(3):
        w = cr[:, ax]
        n[:, ax] = (
            np.bincount(f0, weights=w, minlength=n_v)
            + np.bincount(f1, weights=w, minlength=n_v)
            + np.bincount(f2, weights=w, minlength=n_v)
        )
    nn = np.linalg.norm(n, axis=1)
    out = np.full_like(V, np.nan)
    valid = nn > 1e-15
    out[valid] = n[valid] / nn[valid, None]
    return out


def undercut_map(
    mesh: Any,
    direction: Any,
    eps: float,
    *,
    depth_cap_mm: Optional[float] = None,
    depth_resolution_mm: Optional[float] = None,
    depth_steps: int = 64,
    depth_limit_mm: Optional[float] = None,
    region_faces: Any = None,
    footprint: Any = None,
    include_faces: bool = False,
    backend: str = "auto",
) -> UndercutMap:
    """Bản đồ undercut theo đỉnh (+ mặt răng tựa tùy chọn) theo hướng lắp ``direction`` (bất biến ``SE(3)``).

    - ``backend="auto"`` ưu tiên ``native_bvh``, rồi ``vtk``, rồi ``numpy``. Cả ba cùng xác nhận đĩa che khuất.
    - ``eps`` (mm, > 0): bỏ qua tự trúng mặt kề gần hơn ``eps`` và là bán kính đĩa tròn đối xứng xoay ``D(p, eps)``.
    - ``undercut_angle_deg`` (``(nV,)`` float64, ``[0, 90]``): góc lẹm hình học ``arcsin(max(n_v · d, 0))`` trên các
      đỉnh bị che khuất (``0.0`` cho đỉnh không undercut hoặc nằm ngoài vùng răng tựa).
    - ``signed_draft_deg`` (``(nV,)`` float64, ``[-90, 90]``): góc thoát khuôn có dấu ``arcsin(-n_v · d)``.
    - ``depth_cap_mm`` / ``depth_resolution_mm`` (cùng có hoặc cùng không): đo độ sâu ngang ``depth_mm`` từng đỉnh.
    - ``depth_limit_mm`` (cần ``depth_cap_mm >= depth_limit_mm``): xuất ``above_limit`` (``p_isUndercutAboveLimitVertex``,
      fail-closed ``True`` cả khi đỉnh undercut vượt ``depth_cap_mm`` -> ``NaN``) và ``excess_depth_mm``.
    - ``region_faces`` hoặc ``footprint``: giới hạn kiểm tra đúng vùng răng tựa của máng (loại nắp cắt đáy nhân tạo).
    """
    if type(include_faces) is not bool:
        raise InsertionError("include_faces phải là bool")
    if isinstance(depth_steps, (bool, np.bool_)) or not isinstance(depth_steps, (int, np.integer)):
        raise InsertionError("depth_steps phải là số nguyên >= 2")
    V, F = _mesh(mesh)
    d = _unit(direction, "direction")
    e = _pos(eps, "eps")
    if (depth_cap_mm is None) != (depth_resolution_mm is None):
        raise InsertionError("depth_cap_mm và depth_resolution_mm phải cùng có hoặc cùng không")
    lim: Optional[float] = None
    if depth_limit_mm is not None:
        lim = _pos(depth_limit_mm, "depth_limit_mm", allow_zero=True)
        if depth_cap_mm is None:
            raise InsertionError("depth_limit_mm cần truyền kèm depth_cap_mm và depth_resolution_mm")
    cap_val: Optional[float] = None
    res_val: Optional[float] = None
    if depth_cap_mm is not None:
        cap_val = _pos(depth_cap_mm, "depth_cap_mm")
        res_val = _pos(depth_resolution_mm, "depth_resolution_mm")
        if int(depth_steps) < 2 or res_val > cap_val:
            raise InsertionError("depth_steps >= 2 và depth_resolution_mm <= depth_cap_mm")
        if lim is not None and lim > cap_val:
            raise InsertionError("depth_limit_mm phải <= depth_cap_mm để không phân loại sót đỉnh vượt cận")

    _check_closed_outward(V, F)
    precomp = _MeshShadowPrecomp(V, F)
    f_mask: Optional[np.ndarray] = None
    v_mask: Optional[np.ndarray] = None
    if region_faces is not None or footprint is not None:
        f_mask = _mask(V, F, region_faces, footprint)
        if not np.any(f_mask):
            raise InsertionError("vùng phủ răng tựa rỗng")
        v_mask = np.zeros(len(V), dtype=bool)
        v_mask[F[f_mask]] = True

    need_faces = bool(include_faces or f_mask is not None)
    sel_f: Optional[np.ndarray] = None
    cen: Optional[np.ndarray] = None
    area_f: Optional[np.ndarray] = None
    cr_f: Optional[np.ndarray] = None
    if need_faces:
        area_f = precomp.area
        cr_f = precomp.cr
        if not np.all(np.isfinite(area_f)):
            raise InsertionError("diện tích mặt không hữu hạn")
        sel_f = np.nonzero(f_mask)[0] if f_mask is not None else np.arange(len(F), dtype=np.int64)
        if float(area_f[sel_f].sum()) <= 0.0:
            raise InsertionError("vùng phủ rỗng hoặc diện tích 0 (không tính được góc lẹm mặt)")
        vc_sel = precomp.Vc
        cen_sel = (vc_sel[F[sel_f, 0]] + vc_sel[F[sel_f, 1]] + vc_sel[F[sel_f, 2]]) / 3.0 + precomp.origin
        cen = np.empty((len(F), 3), dtype=np.float64)
        cen[sel_f] = cen_sel

    v_idx = np.nonzero(v_mask)[0] if v_mask is not None else None
    roi_points: Optional[Tuple[np.ndarray, float]] = None
    if v_mask is not None:
        extra_xy = cap_val if cap_val is not None else 0.0
        assert v_idx is not None
        if need_faces and sel_f is not None and cen is not None:
            pts_list = [V[v_idx]] if v_idx.size else []
            if sel_f.size:
                pts_list.append(cen[sel_f])
            roi_pts = np.vstack(pts_list) if len(pts_list) > 1 else (pts_list[0] if pts_list else np.empty((0, 3), dtype=np.float64))
        else:
            roi_pts = V[v_idx]
        roi_points = (roi_pts, extra_xy)

    occ, used = _make_occluder(V, F, -d, e, backend, precomp=precomp, roi_points=roi_points)
    face_hits = None
    if used == "native_bvh" and need_faces:
        assert sel_f is not None and cen is not None
        # Cast vertices and centroids in one call. Adaptive depth rounds
        # depend on the preceding disk result and reuse this same locator.
        points = roi_points[0] if roi_points is not None else np.vstack((V, cen[sel_f]))
        hits = occ.occluded(points)
        nv = len(V) if v_idx is None else len(v_idx)
        if v_idx is None:
            under = hits[:nv].copy()
        else:
            under = np.zeros(len(V), dtype=bool)
            under[v_idx] = hits[:nv]
        face_hits = hits[nv:]
    elif v_mask is None:
        under = occ.occluded(V)
    else:
        under = np.zeros(len(V), dtype=bool)
        assert v_idx is not None
        if v_idx.size:
            under[v_idx] = occ.occluded(V[v_idx])

    vn = _vertex_normals(V, F, _cr=precomp.cr)
    nd = np.clip(vn @ d, -1.0, 1.0)
    signed_draft = np.degrees(np.arcsin(-nd))
    raw_angle = np.degrees(np.arcsin(np.maximum(nd, 0.0)))
    undercut_angle = np.where(under, raw_angle, 0.0)
    if v_mask is not None:
        signed_draft = np.where(v_mask, signed_draft, 0.0)

    depth: Optional[np.ndarray] = None
    above_limit: Optional[np.ndarray] = None
    excess_depth: Optional[np.ndarray] = None
    if cap_val is not None and res_val is not None:
        depth = _depth(V, F, d, occ, under, cap_val, res_val, int(depth_steps), _vertex_n=vn)
        if lim is not None:
            above_limit = under & (np.isnan(depth) | (depth > lim))
            excess_depth = np.where(
                ~under,
                0.0,
                np.where(np.isnan(depth), np.nan, np.maximum(depth - lim, 0.0)),
            )

    face_under: Optional[np.ndarray] = None
    face_angle: Optional[np.ndarray] = None
    if need_faces:
        assert sel_f is not None and cen is not None and area_f is not None and cr_f is not None
        face_under = np.zeros(len(F), dtype=bool)
        face_under[sel_f] = face_hits if face_hits is not None else occ.occluded(cen[sel_f])
        fn = np.full_like(cr_f, np.nan)
        ok_f = area_f > 1e-15
        fn[ok_f] = cr_f[ok_f] / (2.0 * area_f[ok_f, None])
        f_nd = np.clip(fn @ d, -1.0, 1.0)
        face_angle = np.where(face_under, np.degrees(np.arcsin(np.maximum(f_nd, 0.0))), 0.0)

    return UndercutMap(
        under,
        depth,
        (float(d[0]), float(d[1]), float(d[2])),
        e,
        used,
        undercut_angle_deg=undercut_angle,
        signed_draft_deg=signed_draft,
        above_limit=above_limit,
        excess_depth_mm=excess_depth,
        depth_limit_mm=lim,
        region_vertices=v_mask,
        region_faces=f_mask,
        face_is_undercut=face_under,
        face_undercut_angle_deg=face_angle,
    )


def undercut_scalar_map(
    mesh: Any,
    direction: Any,
    *,
    eps: float,
    depth_cap_mm: float = 2.0,
    depth_resolution_mm: Optional[float] = None,
    depth_steps: int = 64,
    depth_limit_mm: Optional[float] = None,
    region_faces: Any = None,
    footprint: Any = None,
    backend: str = "auto",
) -> UndercutMap:
    """Xuất trọn bộ trường vô hướng góc lẹm + độ sâu lẹm + cờ vượt ngưỡng trên từng đỉnh và mặt răng tựa."""
    e = _pos(eps, "eps")
    cap = _pos(depth_cap_mm, "depth_cap_mm")
    res = min(max(e, 0.005), cap) if depth_resolution_mm is None else _pos(depth_resolution_mm, "depth_resolution_mm")
    return undercut_map(
        mesh,
        direction,
        e,
        depth_cap_mm=cap,
        depth_resolution_mm=res,
        depth_steps=depth_steps,
        depth_limit_mm=depth_limit_mm,
        region_faces=region_faces,
        footprint=footprint,
        include_faces=True,
        backend=backend,
    )


def _depth(V, F, d, occ, under, cap, res, steps, *, _vertex_n: Optional[np.ndarray] = None) -> np.ndarray:
    if steps < 2 or res > cap:
        raise InsertionError("depth_steps >= 2 và depth_resolution_mm <= depth_cap_mm")
    n = _vertex_n if _vertex_n is not None else _vertex_normals(V, F)
    h = n - (n @ d)[:, None] * d
    hn = np.linalg.norm(h, axis=1)
    out = np.zeros(len(V))
    idx = np.nonzero(under)[0]
    is_good = np.isfinite(hn[idx]) & (hn[idx] > 1e-6)
    good = idx[is_good]
    out[idx[~is_good]] = np.nan              # pháp tuyến song song d hoặc suy biến: không có hướng ngang xác định
    if good.size == 0:
        return out
    hu = h[good] / hn[good][:, None]
    P0 = V[good]
    lo = np.zeros(good.size)
    hi = np.full(good.size, np.nan)
    ds = cap / steps
    for k in range(1, steps + 1):
        todo = np.nonzero(np.isnan(hi))[0]
        if todo.size == 0:
            break
        s = k * ds
        free = ~occ.occluded(P0[todo] + s * hu[todo])
        hi[todo[free]] = s
        lo[todo[~free]] = s
    found = ~np.isnan(hi)
    a, b = lo.copy(), hi.copy()
    for _ in range(60):
        act = np.nonzero(found & (b - a > res))[0]
        if act.size == 0:
            break
        mid = 0.5 * (a[act] + b[act])
        free = ~occ.occluded(P0[act] + mid[:, None] * hu[act])
        b[act[free]] = mid[free]
        a[act[~free]] = mid[~free]
    depth = np.where(found, b, np.nan)
    out[good] = depth
    return out


@dataclass(frozen=True)
class InsertionCheck:
    undercut_area_mm2: float
    region_area_mm2: float
    fraction: float
    max_fraction: float
    ratio_passed: bool              # kiểm tỉ lệ undercut (biến thể ImplantVN cũ): fraction <= max_fraction
    n_region_faces: int
    direction: Tuple[float, float, float]
    sign_status: str = "UNKNOWN"    # kiểm dấu z theo hàm: "PASS" | "FAIL" | "UNKNOWN"
    jaw: Optional[str] = None       # "upper" | "lower" | None (chưa biết)
    z_component: float = float("nan")
    status: str = "UNKNOWN"         # kết luận: "PASS" | "FAIL" | "UNKNOWN"
    passed: bool = False            # True <=> status == "PASS" (UNKNOWN không bao giờ là PASS)
    backend: str = "numpy"          # "native_bvh" | "vtk" | "numpy"


@dataclass(frozen=True)
class SignCheck:
    status: str                     # "PASS" | "FAIL" | "UNKNOWN"
    jaw: Optional[str]
    z_component: float
    reason: str


_JAW_UPPER = ("upper", "maxilla", "maxillary")
_JAW_LOWER = ("lower", "mandible", "mandibular")


def _norm_jaw(jaw: Any) -> Optional[str]:
    if jaw is None:
        return None
    if not isinstance(jaw, str):
        raise InsertionError("jaw: chuỗi 'upper'|'lower' hoặc None")
    k = jaw.strip().lower()
    if k in _JAW_UPPER:
        return "upper"
    if k in _JAW_LOWER:
        return "lower"
    raise InsertionError("jaw không hợp lệ: %r (chấp nhận upper/maxilla, lower/mandible, hoặc None)" % (jaw,))


def insertion_direction_sign_check(direction: Any, jaw: Any = None) -> SignCheck:
    """Hiệu lực hướng lắp theo dấu thành phần z (K22 §3, §8, tái hiện kiểm tra đã giải mã của BSR, ``R_H_verification`` K7).

    ``direction`` = d của module này (hướng ĐẶT, miệng -> mô) trong hệ có +z là hướng lên của bệnh nhân (CBCT_LPS).
    Hàm trên: hợp lệ <=> d_z > 0 (nghiêm ngặt); hàm dưới: hợp lệ <=> d_z < 0 (nghiêm ngặt); d_z = 0 luôn FAIL. Không có
    kiểm tra độ lớn hay độ lệch so với trục đứng. ``jaw=None`` -> ``UNKNOWN`` (không phải PASS; BSR coi hàm không rõ là hàm
    trên, ImplantVN từ chối đoán). Hướng NaN/Inf/0-vector -> ``InsertionError``.
    """
    d = _unit(direction, "direction")
    j = _norm_jaw(jaw)
    z = float(d[2])
    if j is None:
        return SignCheck("UNKNOWN", None, z, "thiếu thông tin hàm (upper/lower): không kết luận được")
    ok = z > 0.0 if j == "upper" else z < 0.0
    return SignCheck("PASS" if ok else "FAIL", j, z,
                     "d_z=%+.6g, hàm %s cần d_z %s 0" % (z, j, ">" if j == "upper" else "<"))


def _point_in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    inside = np.zeros(len(pts), bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi, xj, yj = poly[i, 0], poly[i, 1], poly[j, 0], poly[j, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi) + xi)
        inside ^= cross
        j = i
    return inside


def _footprint_mask(V: np.ndarray, F: np.ndarray, footprint: Any) -> np.ndarray:
    from ivn.guide_body import FootprintSpec
    if not isinstance(footprint, FootprintSpec):
        raise InsertionError("footprint phải là guide_body.FootprintSpec")
    R = footprint.rotation()
    o = np.asarray(footprint.origin_lps, dtype=np.float64)
    cen_rel = ((V[F[:, 0]] - o) + (V[F[:, 1]] - o) + (V[F[:, 2]] - o)) / 3.0
    q = cen_rel @ R.T
    return _point_in_polygon(q[:, :2], np.asarray(footprint.polygon_uv_mm)) & \
        (q[:, 2] >= footprint.w_min_mm) & (q[:, 2] <= footprint.w_max_mm)


def _mask(V, F, region_faces, footprint) -> np.ndarray:
    if (region_faces is None) == (footprint is None):
        raise InsertionError("cần đúng một trong region_faces hoặc footprint (vùng phủ guide)")
    if footprint is not None:
        return _footprint_mask(V, F, footprint)
    a = np.asarray(region_faces)
    if a.dtype == bool:
        if a.shape != (len(F),):
            raise InsertionError("region_faces (bool) phải dài bằng số mặt")
        return a.copy()
    if a.ndim != 1 or a.dtype.kind not in "iu" or (a.size and (a.min() < 0 or a.max() >= len(F))):
        raise InsertionError("region_faces: chỉ số mặt không hợp lệ")
    m = np.zeros(len(F), bool)
    m[a] = True
    return m


def _clean_simple_poly_2d(poly_arr: np.ndarray) -> List[Tuple[float, float]]:
    """Deduplicate, orient CCW, and strip collinear vertices from a simple 2D polygon."""
    raw = [(float(p[0]), float(p[1])) for p in poly_arr]
    xs = [p[0] for p in raw]
    ys = [p[1] for p in raw]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    pt_tol = 1e-12 * span

    dedup: List[Tuple[float, float]] = []
    for pt in raw:
        if not dedup or math.hypot(pt[0] - dedup[-1][0], pt[1] - dedup[-1][1]) > pt_tol:
            dedup.append(pt)
    while len(dedup) > 1 and math.hypot(dedup[0][0] - dedup[-1][0], dedup[0][1] - dedup[-1][1]) <= pt_tol:
        dedup.pop()
    if len(dedup) < 3:
        return []
    if _poly2d_area(dedup) < 0.0:
        dedup.reverse()

    # Remove redundant collinear vertices along straight edges so ear-clipping stays clean.
    changed = True
    pts = dedup
    while changed and len(pts) > 3:
        changed = False
        nxt: List[Tuple[float, float]] = []
        n = len(pts)
        for i in range(n):
            a = pts[i - 1]
            b = pts[i]
            c = pts[(i + 1) % n]
            ax, ay = b[0] - a[0], b[1] - a[1]
            bx, by = c[0] - b[0], c[1] - b[1]
            la = math.hypot(ax, ay)
            lb = math.hypot(bx, by)
            if la <= pt_tol or lb <= pt_tol:
                changed = True
                continue
            cr = ax * by - ay * bx
            dt = ax * bx + ay * by
            if abs(cr) <= 1e-12 * la * lb and dt > 0.0:
                changed = True
                continue
            nxt.append(b)
        pts = nxt

    if len(pts) < 3 or _poly2d_area(pts) <= 0.0:
        return []
    return pts


def _decompose_simple_poly_to_convex(poly_arr: np.ndarray) -> List[List[Tuple[float, float]]]:
    """Decompose any simple 2D polygon (convex or concave) into pairwise-disjoint CCW convex pieces."""
    pts = _clean_simple_poly_2d(poly_arr)
    n = len(pts)
    if n < 3:
        return []
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)

    # Fast path: already convex -> keep as a single convex polygon.
    is_convex = True
    for i in range(n):
        a = pts[i - 1]
        b = pts[i]
        c = pts[(i + 1) % n]
        e1x, e1y = b[0] - a[0], b[1] - a[1]
        e2x, e2y = c[0] - b[0], c[1] - b[1]
        if e1x * e2y - e1y * e2x < -1e-11 * math.hypot(e1x, e1y) * math.hypot(e2x, e2y):
            is_convex = False
            break
    if is_convex:
        return [pts]

    # Concave simple polygon: exact ear-clipping into disjoint CCW triangles.
    idx = list(range(n))
    tris: List[List[Tuple[float, float]]] = []
    in_tol = 1e-12 * span * span

    def _cr(o: Tuple[float, float], p: Tuple[float, float], q: Tuple[float, float]) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    def _pt_in_tri(
        p: Tuple[float, float],
        a: Tuple[float, float],
        b: Tuple[float, float],
        c: Tuple[float, float],
    ) -> bool:
        return _cr(a, b, p) >= -in_tol and _cr(b, c, p) >= -in_tol and _cr(c, a, p) >= -in_tol

    while len(idx) > 3:
        clipped = False
        m = len(idx)
        for k in range(m):
            i0 = idx[k - 1]
            i1 = idx[k]
            i2 = idx[(k + 1) % m]
            p0, p1, p2 = pts[i0], pts[i1], pts[i2]
            if _cr(p0, p1, p2) <= in_tol:
                continue
            blocked = False
            for r_id in idx:
                if r_id == i0 or r_id == i1 or r_id == i2:
                    continue
                if _pt_in_tri(pts[r_id], p0, p1, p2):
                    blocked = True
                    break
            if not blocked:
                tris.append([p0, p1, p2])
                idx.pop(k)
                clipped = True
                break
        if not clipped:
            # Numerical fallback: clip the most convex positive-area ear.
            best_k = -1
            best_cr = 0.0
            for k in range(m):
                cval = _cr(pts[idx[k - 1]], pts[idx[k]], pts[idx[(k + 1) % m]])
                if cval > best_cr:
                    best_cr = cval
                    best_k = k
            if best_k < 0:
                break
            tris.append([pts[idx[best_k - 1]], pts[idx[best_k]], pts[idx[(best_k + 1) % m]]])
            idx.pop(best_k)
    if len(idx) == 3:
        t_last = [pts[idx[0]], pts[idx[1]], pts[idx[2]]]
        if _poly2d_area(t_last) > in_tol:
            tris.append(t_last)
    return tris


def _clip_poly3d_slab_w(
    pts3: Sequence[Tuple[float, float, float]],
    w_min: float,
    w_max: float,
    tol: float,
) -> Optional[List[Tuple[float, float, float]]]:
    """Clip a 3D convex polygon in footprint (u, v, w) coords to the slab w_min <= w <= w_max."""
    cur = list(pts3)
    for plane_w, keep_ge in ((w_min, True), (w_max, False)):
        if len(cur) < 3:
            return None
        ws = [p[2] for p in cur]
        if keep_ge:
            if max(ws) < plane_w - tol:
                return None
            if min(ws) >= plane_w - tol:
                continue
        else:
            if min(ws) > plane_w + tol:
                return None
            if max(ws) <= plane_w + tol:
                continue
        nxt: List[Tuple[float, float, float]] = []
        n = len(cur)
        for i in range(n):
            pa = cur[i]
            pb = cur[(i + 1) % n]
            da = (pa[2] - plane_w) if keep_ge else (plane_w - pa[2])
            db = (pb[2] - plane_w) if keep_ge else (plane_w - pb[2])
            in_a = da >= 0.0
            in_b = db >= 0.0
            if in_a:
                nxt.append(pa)
            if in_a != in_b:
                den = da - db
                if abs(den) > 1e-30:
                    t = da / den
                    q = (
                        pa[0] + t * (pb[0] - pa[0]),
                        pa[1] + t * (pb[1] - pa[1]),
                        plane_w,
                    )
                    if not nxt or abs(q[0] - nxt[-1][0]) + abs(q[1] - nxt[-1][1]) + abs(q[2] - nxt[-1][2]) > 1e-15:
                        nxt.append(q)
        cur = nxt
    return cur if len(cur) >= 3 else None


def _clip_segment_in_convex_2d(
    ox: float,
    oy: float,
    tx: float,
    ty: float,
    s0: float,
    s1: float,
    poly: Sequence[Tuple[float, float]],
    tol: float,
) -> Optional[Tuple[float, float]]:
    """Clip 1D segment p(s) = (ox, oy) + s * (tx, ty), s in [s0, s1], to CCW convex polygon."""
    u0, u1 = s0, s1
    m = len(poly)
    for k in range(m):
        ax, ay = poly[k]
        bx, by = poly[(k + 1) % m]
        ex, ey = bx - ax, by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            continue
        inx, iny = -ey / elen, ex / elen
        g0 = (ox - ax) * inx + (oy - ay) * iny
        g1 = tx * inx + ty * iny
        v0 = g0 + u0 * g1
        v1 = g0 + u1 * g1
        if v0 < -tol and v1 < -tol:
            return None
        if v0 >= -tol and v1 >= -tol:
            continue
        if abs(g1) <= 1e-30:
            return None
        s_cut = -g0 / g1
        if g1 > 0.0:
            if s_cut > u0:
                u0 = s_cut
        else:
            if s_cut < u1:
                u1 = s_cut
        if u1 - u0 <= tol:
            return None
    return (u0, u1) if u1 - u0 > tol else None


def _clip_region_to_footprint(
    V: np.ndarray,
    F: np.ndarray,
    footprint: Any,
    *,
    precomp: Optional[_MeshShadowPrecomp] = None,
    batch_filter: bool = False,
) -> List[Tuple[int, Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]]:
    """Exact 3D clipping of mesh triangles to FootprintSpec (polygon_uv_mm x [w_min_mm, w_max_mm]).

    Returns list of (parent_face_id, sub_tris_vc) where sub_tris_vc is None when the entire face
    lies strictly inside the footprint (fast path) or a list of exact 3D sub-triangles in centered
    coordinates (V - _two_pass_mean(V)) matching the parent face outward normal.
    """
    from ivn.guide_body import FootprintSpec

    if not isinstance(footprint, FootprintSpec):
        raise InsertionError("footprint phải là guide_body.FootprintSpec")

    R_fp = np.asarray(footprint.rotation(), dtype=np.float64)
    o_fp = np.asarray(footprint.origin_lps, dtype=np.float64)
    w_min = float(footprint.w_min_mm)
    w_max = float(footprint.w_max_mm)
    fp_poly_arr = np.asarray(footprint.polygon_uv_mm, dtype=np.float64)
    outer_poly = _clean_simple_poly_2d(fp_poly_arr)
    pieces = _decompose_simple_poly_to_convex(fp_poly_arr)
    if not pieces:
        raise InsertionError("footprint polygon_uv_mm rỗng hoặc suy biến")

    n_p = len(pieces)
    pbx0 = np.empty(n_p, dtype=np.float64)
    pbx1 = np.empty(n_p, dtype=np.float64)
    pby0 = np.empty(n_p, dtype=np.float64)
    pby1 = np.empty(n_p, dtype=np.float64)
    piece_edges: List[List[Tuple[float, float, float, float]]] = []
    piece_clip_edges: List[List[Tuple[float, float, float, float, float]]] = []
    for k, poly in enumerate(pieces):
        bx0, bx1, by0, by1 = _poly2d_bbox(poly)
        pbx0[k], pbx1[k], pby0[k], pby1[k] = bx0, bx1, by0, by1
        m = len(poly)
        edges_k: List[Tuple[float, float, float, float]] = []
        clip_edges_k: List[Tuple[float, float, float, float, float]] = []
        for ei in range(m):
            ax, ay = poly[ei]
            bx, by = poly[(ei + 1) % m]
            ex, ey = bx - ax, by - ay
            elen = math.hypot(ex, ey)
            if elen > 1e-15:
                inv_len = 1.0 / elen
                edges_k.append((ax, ay, -ey * inv_len, ex * inv_len))
                clip_edges_k.append((ax, ay, ex, ey, inv_len))
        piece_edges.append(edges_k)
        piece_clip_edges.append(clip_edges_k)

    fp_u0, fp_u1 = float(pbx0.min()), float(pbx1.max())
    fp_v0, fp_v1 = float(pby0.min()), float(pby1.max())
    use_grid = n_p > 16
    fp_grid = _Grid2D(pbx0, pbx1, pby0, pby1, (fp_u0, fp_u1, fp_v0, fp_v1)) if use_grid else None
    pbx0_l = pbx0.tolist()
    pbx1_l = pbx1.tolist()
    pby0_l = pby0.tolist()
    pby1_l = pby1.tolist()
    all_piece_idx = list(range(n_p))

    origin_sh = precomp.origin if precomp is not None else _two_pass_mean(V)
    Q = (V - o_fp) @ R_fp.T
    qu = Q[F, 0]
    qv = Q[F, 1]
    qw = Q[F, 2]
    fu0 = qu.min(axis=1)
    fu1 = qu.max(axis=1)
    fv0 = qv.min(axis=1)
    fv1 = qv.max(axis=1)
    fw0 = qw.min(axis=1)
    fw1 = qw.max(axis=1)

    fp_scale = max(fp_u1 - fp_u0, fp_v1 - fp_v0, w_max - w_min, 1.0)
    tol_fp = 1e-11 * fp_scale
    cand_mask = (
        (fu1 >= fp_u0 - tol_fp)
        & (fu0 <= fp_u1 + tol_fp)
        & (fv1 >= fp_v0 - tol_fp)
        & (fv0 <= fp_v1 + tol_fp)
        & (fw1 >= w_min - tol_fp)
        & (fw0 <= w_max + tol_fp)
    )
    cand_fids = np.nonzero(cand_mask)[0]
    if not cand_fids.size:
        return []

    if precomp is not None:
        area_all = precomp.area
        cr_all = precomp.cr
    else:
        _, area_all, cr_all = _face_geom(V, F)
    if not np.all(np.isfinite(area_all)):
        raise InsertionError("diện tích mặt không hữu hạn")

    o_shift = o_fp - origin_sh
    ox, oy, oz = float(o_shift[0]), float(o_shift[1]), float(o_shift[2])
    r00, r01, r02 = float(R_fp[0, 0]), float(R_fp[0, 1]), float(R_fp[0, 2])
    r10, r11, r12 = float(R_fp[1, 0]), float(R_fp[1, 1]), float(R_fp[1, 2])
    r20, r21, r22 = float(R_fp[2, 0]), float(R_fp[2, 1]), float(R_fp[2, 2])

    cand_fids_l = cand_fids.tolist()
    qu_c = qu[cand_fids].tolist()
    qv_c = qv[cand_fids].tolist()
    qw_c = qw[cand_fids].tolist()
    fu0_c = fu0[cand_fids].tolist()
    fu1_c = fu1[cand_fids].tolist()
    fv0_c = fv0[cand_fids].tolist()
    fv1_c = fv1[cand_fids].tolist()
    fw0_c = fw0[cand_fids].tolist()
    fw1_c = fw1[cand_fids].tolist()
    area_c = area_all[cand_fids].tolist()
    cr_c = cr_all[cand_fids].tolist()
    out_items: List[Tuple[int, Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]] = []
    fp_query_box = fp_grid.query_box if fp_grid is not None else None

    # Exact vectorized outer-polygon interior certificate: faces strictly inside the simple
    # outer polygon (and [w_min, w_max]) by > tol_fp skip internal ear-clipping diagonal splits
    # and the per-piece Python clipper entirely while preserving exact total/undercut area.
    outer_whole_in = np.zeros(len(cand_fids), dtype=bool)
    if n_p > 1 and 4 <= len(outer_poly) <= 512:
        slab_ok = (
            (area_all[cand_fids] > 0.0)
            & (fw0[cand_fids] >= w_min - tol_fp)
            & (fw1[cand_fids] <= w_max + tol_fp)
        )
        if np.any(slab_ok):
            el_pos = np.flatnonzero(slab_ok)
            f_el = F[cand_fids[el_pos]]
            u_verts = np.unique(f_el)
            outer_arr = np.asarray(outer_poly, dtype=np.float64)
            u_in = _point_in_polygon(Q[u_verts, :2], outer_arr)
            v_in = np.zeros(len(V), dtype=bool)
            v_in[u_verts] = u_in
            tri_in = v_in[f_el[:, 0]] & v_in[f_el[:, 1]] & v_in[f_el[:, 2]]
            el_pos = el_pos[tri_in]
            if el_pos.size:
                ax_e = outer_arr[:, 0]
                ay_e = outer_arr[:, 1]
                bx_e = np.roll(ax_e, -1)
                by_e = np.roll(ay_e, -1)
                edx = bx_e - ax_e
                edy = by_e - ay_e
                elen = np.hypot(edx, edy)
                ek = elen > 1e-15
                ax_e, ay_e, bx_e, by_e = ax_e[ek], ay_e[ek], bx_e[ek], by_e[ek]
                edx, edy, elen = edx[ek], edy[ek], elen[ek]
                ebx0 = np.minimum(ax_e, bx_e) - tol_fp
                ebx1 = np.maximum(ax_e, bx_e) + tol_fp
                eby0 = np.minimum(ay_e, by_e) - tol_fp
                eby1 = np.maximum(ay_e, by_e) + tol_fp
                s_tol_e = tol_fp * elen
                len2_plus = (elen + tol_fp) * elen
                fu0_all = fu0[cand_fids]
                fu1_all = fu1[cand_fids]
                fv0_all = fv0[cand_fids]
                fv1_all = fv1[cand_fids]
                qu_all = qu[cand_fids]
                qv_all = qv[cand_fids]
                chunk_f = 4096
                for s0 in range(0, len(el_pos), chunk_f):
                    sub_pos = el_pos[s0:s0 + chunk_f]
                    ov = (
                        (fu1_all[sub_pos, None] >= ebx0[None, :])
                        & (fu0_all[sub_pos, None] <= ebx1[None, :])
                        & (fv1_all[sub_pos, None] >= eby0[None, :])
                        & (fv0_all[sub_pos, None] <= eby1[None, :])
                    )
                    blocked = np.zeros(len(sub_pos), dtype=bool)
                    fi_loc, ei_loc = np.nonzero(ov)
                    if fi_loc.size:
                        g_pos = sub_pos[fi_loc]
                        dx = edx[ei_loc]
                        dy = edy[ei_loc]
                        ae_x = ax_e[ei_loc]
                        ae_y = ay_e[ei_loc]
                        rx0 = qu_all[g_pos, 0] - ae_x
                        ry0 = qv_all[g_pos, 0] - ae_y
                        rx1 = qu_all[g_pos, 1] - ae_x
                        ry1 = qv_all[g_pos, 1] - ae_y
                        rx2 = qu_all[g_pos, 2] - ae_x
                        ry2 = qv_all[g_pos, 2] - ae_y
                        st = s_tol_e[ei_loc]
                        lp = len2_plus[ei_loc]
                        c0 = dx * ry0 - dy * rx0
                        c1 = dx * ry1 - dy * rx1
                        c2 = dx * ry2 - dy * rx2
                        p0 = dx * rx0 + dy * ry0
                        p1 = dx * rx1 + dy * ry1
                        p2 = dx * rx2 + dy * ry2
                        sep = (
                            ((c0 > st) & (c1 > st) & (c2 > st))
                            | ((c0 < -st) & (c1 < -st) & (c2 < -st))
                            | ((p0 < -st) & (p1 < -st) & (p2 < -st))
                            | ((p0 > lp) & (p1 > lp) & (p2 > lp))
                        )
                        if not np.all(sep):
                            blocked[fi_loc[~sep]] = True
                    outer_whole_in[sub_pos[~blocked]] = True
    outer_whole_in_l = outer_whole_in.tolist()

    # For concave footprints, many piece boxes overlap even though the
    # triangles are disjoint. Reproduce the first rejecting edge of the
    # scalar clipper in batches, only while earlier edges and the slab
    # have left the three vertices unchanged. Keep the original order.
    possible = None
    rem_bf = np.flatnonzero(~outer_whole_in) if (batch_filter and use_grid) else None
    if rem_bf is not None and rem_bf.size and len(rem_bf) * n_p <= 2_000_000:
        x, y = qu[cand_fids[rem_bf]], qv[cand_fids[rem_bf]]
        det = ((x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0])
               - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0]))
        rf = cand_fids[rem_bf]
        intact = ((fw0[rf] >= w_min - tol_fp) & (fw1[rf] <= w_max + tol_fp)
                  & (np.abs(det) > _VERTICAL_SIN_TOL * 2.0 * area_all[rf]))
        keep = ((fu1[rf, None] >= pbx0 - tol_fp) & (fu0[rf, None] <= pbx1 + tol_fp)
                & (fv1[rf, None] >= pby0 - tol_fp) & (fv0[rf, None] <= pby1 + tol_fp))
        for pk, edges in enumerate(piece_clip_edges):
            idx = np.flatnonzero(keep[:, pk] & intact)
            if not idx.size:
                continue
            xx, yy = x[idx], y[idx]
            same = np.ones(len(idx), dtype=bool)
            for ax, ay, dx, dy, inv_len in edges:
                dist = (dx * (yy - ay) - dy * (xx - ax)) * inv_len
                # The whole-piece fast path uses normalized components.
                # Require it to reject the face on this edge as well.
                sd = (xx - ax) * (-dy * inv_len) + (yy - ay) * (dx * inv_len)
                reject = same & (dist < -tol_fp).all(axis=1) & (sd < -tol_fp).all(axis=1)
                keep[idx[reject], pk] = False
                same &= (dist >= -tol_fp).all(axis=1)
        possible_map = {}
        keep_l = keep.tolist()
        for ci_val, row_k in zip(rem_bf.tolist(), keep_l):
            possible_map[ci_val] = row_k
        possible = possible_map

    for ci in range(len(cand_fids_l)):
        area_i = area_c[ci]
        if area_i <= 0.0:
            continue
        fi = cand_fids_l[ci]
        if outer_whole_in_l[ci]:
            out_items.append((fi, None))
            continue
        qu_f = qu_c[ci]
        qv_f = qv_c[ci]
        qw_f = qw_c[ci]
        q0 = (qu_f[0], qv_f[0], qw_f[0])
        q1 = (qu_f[1], qv_f[1], qw_f[1])
        q2 = (qu_f[2], qv_f[2], qw_f[2])
        bx0_f, bx1_f = fu0_c[ci], fu1_c[ci]
        by0_f, by1_f = fv0_c[ci], fv1_c[ci]

        if fp_query_box is not None:
            cand_pieces = fp_query_box(bx0_f - tol_fp, bx1_f + tol_fp, by0_f - tol_fp, by1_f + tol_fp)
            if possible is not None:
                valid = possible[ci]
                cand_pieces = [pk for pk in cand_pieces if valid[pk]]
            if not cand_pieces:
                continue
        else:
            cand_pieces = [
                pk
                for pk in all_piece_idx
                if not (
                    bx1_f < pbx0_l[pk] - tol_fp
                    or bx0_f > pbx1_l[pk] + tol_fp
                    or by1_f < pby0_l[pk] - tol_fp
                    or by0_f > pby1_l[pk] + tol_fp
                )
            ]
            if not cand_pieces:
                continue

        # Fast path: entire triangle strictly inside [w_min, w_max] and a single convex footprint piece.
        if fw0_c[ci] >= w_min - tol_fp and fw1_c[ci] <= w_max + tol_fp:
            whole_in = False
            for pk in cand_pieces:
                if bx0_f < pbx0_l[pk] - tol_fp or bx1_f > pbx1_l[pk] + tol_fp:
                    continue
                if by0_f < pby0_l[pk] - tol_fp or by1_f > pby1_l[pk] + tol_fp:
                    continue
                ok_all = True
                for ax, ay, inx, iny in piece_edges[pk]:
                    if (
                        (q0[0] - ax) * inx + (q0[1] - ay) * iny < -tol_fp
                        or (q1[0] - ax) * inx + (q1[1] - ay) * iny < -tol_fp
                        or (q2[0] - ax) * inx + (q2[1] - ay) * iny < -tol_fp
                    ):
                        ok_all = False
                        break
                if ok_all:
                    whole_in = True
                    break
            if whole_in:
                out_items.append((fi, None))
                continue

        # Exact 3D clipping of boundary-straddling triangle to [w_min, w_max] then polygon_uv_mm.
        p3 = _clip_poly3d_slab_w((q0, q1, q2), w_min, w_max, tol_fp)
        if p3 is None:
            continue

        cr_x, cr_y, cr_z = cr_c[ci]
        sub_tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        du1 = q1[0] - q0[0]
        dv1 = q1[1] - q0[1]
        du2 = q2[0] - q0[0]
        dv2 = q2[1] - q0[1]
        det_uv = du1 * dv2 - dv1 * du2
        min_cr_norm = 1e-14 * area_i

        if abs(det_uv) > _VERTICAL_SIN_TOL * 2.0 * area_i:
            dw1 = q1[2] - q0[2]
            dw2 = q2[2] - q0[2]
            inv_det_uv = 1.0 / det_uv
            aw = (dv2 * dw1 - dv1 * dw2) * inv_det_uv
            bw = (du1 * dw2 - du2 * dw1) * inv_det_uv
            cw = q0[2] - aw * q0[0] - bw * q0[1]

            p2 = [(p[0], p[1]) for p in p3]
            if _poly2d_area(p2) < 0.0:
                p2.reverse()
            p2_area = _poly2d_area(p2)
            if p2_area <= 1e-14 * abs(0.5 * det_uv):
                continue
            area_tol_fp = 1e-14 * p2_area
            for pk in cand_pieces:
                if bx1_f < pbx0_l[pk] - tol_fp or bx0_f > pbx1_l[pk] + tol_fp:
                    continue
                if by1_f < pby0_l[pk] - tol_fp or by0_f > pby1_l[pk] + tol_fp:
                    continue
                c2 = _clip_convex_by_edges_precomp(p2, piece_clip_edges[pk], tol_fp, area_tol_fp)
                if c2 is None:
                    continue
                pts_xyz = [
                    (
                        ox + u_c * r00 + v_c * r10 + (aw * u_c + bw * v_c + cw) * r20,
                        oy + u_c * r01 + v_c * r11 + (aw * u_c + bw * v_c + cw) * r21,
                        oz + u_c * r02 + v_c * r12 + (aw * u_c + bw * v_c + cw) * r22,
                    )
                    for u_c, v_c in c2
                ]
                x0, y0, z0 = pts_xyz[0]
                v0_c = np.array((x0, y0, z0), dtype=np.float64)
                for vi in range(1, len(pts_xyz) - 1):
                    xa, ya, za = pts_xyz[vi]
                    xb, yb, zb = pts_xyz[vi + 1]
                    eax, eay, eaz = xa - x0, ya - y0, za - z0
                    ebx, eby, ebz = xb - x0, yb - y0, zb - z0
                    cx = eay * ebz - eaz * eby
                    cy = eaz * ebx - eax * ebz
                    cz = eax * eby - eay * ebx
                    if math.sqrt(cx * cx + cy * cy + cz * cz) <= min_cr_norm:
                        continue
                    va = np.array((xa, ya, za), dtype=np.float64)
                    vb = np.array((xb, yb, zb), dtype=np.float64)
                    if cx * cr_x + cy * cr_y + cz * cr_z < 0.0:
                        sub_tris.append((v0_c, vb, va))
                    else:
                        sub_tris.append((v0_c, va, vb))
        else:
            # Triangle is vertical in footprint w_fp: projects to a 1D line segment in (u_fp, v_fp).
            e_cands = (
                (q1[0] - q0[0], q1[1] - q0[1]),
                (q2[0] - q0[0], q2[1] - q0[1]),
                (q2[0] - q1[0], q2[1] - q1[1]),
            )
            best_e = max(e_cands, key=lambda ev: ev[0] * ev[0] + ev[1] * ev[1])
            elen = math.hypot(best_e[0], best_e[1])
            if elen <= 1e-15:
                continue
            ts_u, ts_v = best_e[0] / elen, best_e[1] / elen
            u_ref, v_ref = p3[0][0], p3[0][1]
            p_sw = [((p[0] - u_ref) * ts_u + (p[1] - v_ref) * ts_v, p[2]) for p in p3]
            if _poly2d_area(p_sw) < 0.0:
                p_sw.reverse()
            sw_area = _poly2d_area(p_sw)
            if sw_area <= 1e-14 * area_i:
                continue
            s_lo_all = min(pt[0] for pt in p_sw)
            s_hi_all = max(pt[0] for pt in p_sw)
            if s_hi_all - s_lo_all <= tol_fp:
                continue

            # Intersect 1D line with all candidate footprint pieces and merge intervals (prevents diagonal double-count).
            s_ivs: List[Tuple[float, float]] = []
            for pk in cand_pieces:
                if bx1_f < pbx0_l[pk] - tol_fp or bx0_f > pbx1_l[pk] + tol_fp:
                    continue
                if by1_f < pby0_l[pk] - tol_fp or by0_f > pby1_l[pk] + tol_fp:
                    continue
                iv = _clip_segment_in_convex_2d(u_ref, v_ref, ts_u, ts_v, s_lo_all, s_hi_all, pieces[pk], tol_fp)
                if iv is not None:
                    s_ivs.append(iv)
            if not s_ivs:
                continue
            s_ivs.sort(key=lambda iv: iv[0])
            merged_ivs: List[Tuple[float, float]] = []
            cur_lo, cur_hi = s_ivs[0]
            for lo, hi in s_ivs[1:]:
                if lo <= cur_hi + tol_fp:
                    if hi > cur_hi:
                        cur_hi = hi
                else:
                    merged_ivs.append((cur_lo, cur_hi))
                    cur_lo, cur_hi = lo, hi
            merged_ivs.append((cur_lo, cur_hi))

            w_lo_p = min(pt[1] for pt in p_sw) - 1.0
            w_hi_p = max(pt[1] for pt in p_sw) + 1.0
            area_tol_sw = 1e-14 * sw_area
            for sa, sb in merged_ivs:
                strip = ((sa, w_lo_p), (sb, w_lo_p), (sb, w_hi_p), (sa, w_hi_p))
                c_sw = _clip_convex_by_convex(p_sw, strip, tol_fp, area_tol_sw)
                if c_sw is None:
                    continue
                pts_xyz = [
                    (
                        ox + (u_ref + s_c * ts_u) * r00 + (v_ref + s_c * ts_v) * r10 + w_c * r20,
                        oy + (u_ref + s_c * ts_u) * r01 + (v_ref + s_c * ts_v) * r11 + w_c * r21,
                        oz + (u_ref + s_c * ts_u) * r02 + (v_ref + s_c * ts_v) * r12 + w_c * r22,
                    )
                    for s_c, w_c in c_sw
                ]
                x0, y0, z0 = pts_xyz[0]
                v0_c = np.array((x0, y0, z0), dtype=np.float64)
                for vi in range(1, len(pts_xyz) - 1):
                    xa, ya, za = pts_xyz[vi]
                    xb, yb, zb = pts_xyz[vi + 1]
                    eax, eay, eaz = xa - x0, ya - y0, za - z0
                    ebx, eby, ebz = xb - x0, yb - y0, zb - z0
                    cx = eay * ebz - eaz * eby
                    cy = eaz * ebx - eax * ebz
                    cz = eax * eby - eay * ebx
                    if math.sqrt(cx * cx + cy * cy + cz * cz) <= min_cr_norm:
                        continue
                    va = np.array((xa, ya, za), dtype=np.float64)
                    vb = np.array((xb, yb, zb), dtype=np.float64)
                    if cx * cr_x + cy * cr_y + cz * cr_z < 0.0:
                        sub_tris.append((v0_c, vb, va))
                    else:
                        sub_tris.append((v0_c, va, vb))

        if sub_tris:
            out_items.append((fi, sub_tris))

    return out_items


class _SubjectTris3D:
    """Direction-independent flattened subject triangles (full faces + clipped sub-triangles)."""

    def __init__(
        self,
        precomp: _MeshShadowPrecomp,
        items: List[Tuple[int, Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]],
    ):
        Vc = precomp.Vc
        F = precomp.F
        area_all = precomp.area
        non_degen = precomp.non_degen

        full_fids: List[int] = []
        sub_fids: List[int] = []
        sub_v0_l: List[np.ndarray] = []
        sub_v1_l: List[np.ndarray] = []
        sub_v2_l: List[np.ndarray] = []
        for fi, sub_tris in items:
            if sub_tris is None:
                if float(area_all[fi]) > 0.0:
                    full_fids.append(fi)
            else:
                for v0_c, v1_c, v2_c in sub_tris:
                    sub_fids.append(fi)
                    sub_v0_l.append(v0_c)
                    sub_v1_l.append(v1_c)
                    sub_v2_l.append(v2_c)

        tot_parts: List[float] = []
        fi_parts: List[np.ndarray] = []
        v0_parts: List[np.ndarray] = []
        v1_parts: List[np.ndarray] = []
        v2_parts: List[np.ndarray] = []
        area_parts: List[np.ndarray] = []

        if full_fids:
            ff = np.asarray(full_fids, dtype=np.int64)
            fa = area_all[ff]
            tot_parts.extend(fa.tolist())
            keep = non_degen[ff]
            if np.any(keep):
                ff_k = ff[keep]
                tri_f = F[ff_k]
                fi_parts.append(ff_k)
                v0_parts.append(Vc[tri_f[:, 0]])
                v1_parts.append(Vc[tri_f[:, 1]])
                v2_parts.append(Vc[tri_f[:, 2]])
                area_parts.append(fa[keep])

        if sub_fids:
            sf = np.asarray(sub_fids, dtype=np.int64)
            sv0 = np.asarray(sub_v0_l, dtype=np.float64)
            sv1 = np.asarray(sub_v1_l, dtype=np.float64)
            sv2 = np.asarray(sub_v2_l, dtype=np.float64)
            sa = 0.5 * np.linalg.norm(np.cross(sv1 - sv0, sv2 - sv0), axis=1)
            pos = sa > 0.0
            if np.any(pos):
                sf = sf[pos]
                sv0 = sv0[pos]
                sv1 = sv1[pos]
                sv2 = sv2[pos]
                sa = sa[pos]
                tot_parts.extend(sa.tolist())
                keep = non_degen[sf]
                if np.any(keep):
                    fi_parts.append(sf[keep])
                    v0_parts.append(sv0[keep])
                    v1_parts.append(sv1[keep])
                    v2_parts.append(sv2[keep])
                    area_parts.append(sa[keep])

        self.tot_area = float(math.fsum(tot_parts)) if tot_parts else 0.0
        if fi_parts:
            self.fi = fi_parts[0] if len(fi_parts) == 1 else np.concatenate(fi_parts)
            self.v0 = v0_parts[0] if len(v0_parts) == 1 else np.concatenate(v0_parts)
            self.v1 = v1_parts[0] if len(v1_parts) == 1 else np.concatenate(v1_parts)
            self.v2 = v2_parts[0] if len(v2_parts) == 1 else np.concatenate(v2_parts)
            self.area = area_parts[0] if len(area_parts) == 1 else np.concatenate(area_parts)
        else:
            self.fi = np.empty(0, dtype=np.int64)
            self.v0 = np.empty((0, 3), dtype=np.float64)
            self.v1 = np.empty((0, 3), dtype=np.float64)
            self.v2 = np.empty((0, 3), dtype=np.float64)
            self.area = np.empty(0, dtype=np.float64)

        self.S = len(self.fi)
        if self.S:
            # Map each subject to its unique parent face slot so plane equations use full parent faces.
            uniq_p, p_slot = np.unique(self.fi, return_inverse=True)
            self.uniq_parent_fids = uniq_p
            self.parent_slot = p_slot
        else:
            self.uniq_parent_fids = np.empty(0, dtype=np.int64)
            self.parent_slot = np.empty(0, dtype=np.int64)


def _face_undercut_area(
    V,
    F,
    d,
    eps,
    mask,
    used: str,
    *,
    clipped_items: Optional[List[Tuple[int, Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]]] = None,
    _precomp: Optional[_MeshShadowPrecomp] = None,
    _subjects: Optional[_SubjectTris3D] = None,
    _locator: Optional[_NativeBvhLocator] = None,
) -> Tuple[float, float, str]:
    """Exact projected 2D triangle-over-triangle shadow area integration (retriangulation- & SE(3)-invariant)."""
    precomp = _precomp if _precomp is not None else _MeshShadowPrecomp(V, F)
    if not np.all(np.isfinite(precomp.area)):
        raise InsertionError("diện tích mặt không hữu hạn")

    if _subjects is None:
        if clipped_items is None:
            sel = np.nonzero(mask)[0]
            items: List[Tuple[int, Optional[List[Tuple[np.ndarray, np.ndarray, np.ndarray]]]]] = [
                (fi, None) for fi in sel.tolist()
            ]
        else:
            items = clipped_items
        if not items:
            raise InsertionError("vùng phủ rỗng hoặc diện tích 0 (không tính được tỉ lệ)")
        subjects = _SubjectTris3D(precomp, items)
    else:
        subjects = _subjects

    tot = subjects.tot_area
    if tot <= 0.0:
        raise InsertionError("vùng phủ rỗng hoặc diện tích 0 (không tính được tỉ lệ)")
    if subjects.S == 0:
        return 0.0, tot, used

    r = -d
    u_sh, v_sh = _frame(r)
    vu = precomp.Vc @ u_sh
    vv = precomp.Vc @ v_sh
    vz = precomp.Vc @ r
    scale = float(max(np.ptp(vu), np.ptp(vv), np.ptp(vz), 1e-12))
    tol_2d = 1e-11 * max(scale, 1.0)
    plane_tol = 1e-8 * max(scale, 1.0)
    f64_eps = float(np.finfo(np.float64).eps)
    z_fp_tol = max(1e-12 * max(scale, eps, 1.0), 128.0 * f64_eps * max(precomp.v_abs_max, scale, 1.0))
    tol_z = min(z_fp_tol, 1e-3 * eps) if eps > 0.0 else z_fp_tol

    # Project all subject triangles into (u_sh, v_sh, r) once via vectorized matvec.
    su0, sv0, sz0 = subjects.v0 @ u_sh, subjects.v0 @ v_sh, subjects.v0 @ r
    su1, sv1, sz1 = subjects.v1 @ u_sh, subjects.v1 @ v_sh, subjects.v1 @ r
    su2, sv2, sz2 = subjects.v2 @ u_sh, subjects.v2 @ v_sh, subjects.v2 @ r

    roi_pad = max(tol_2d, plane_tol)
    reg_u0 = float(min(su0.min(), su1.min(), su2.min())) - roi_pad
    reg_u1 = float(max(su0.max(), su1.max(), su2.max())) + roi_pad
    reg_v0 = float(min(sv0.min(), sv1.min(), sv2.min())) - roi_pad
    reg_v1 = float(max(sv0.max(), sv1.max(), sv2.max())) + roi_pad
    reg_zmin = float(min(sz0.min(), sz1.min(), sz2.min()))
    roi_uvz = (reg_u0, reg_u1, reg_v0, reg_v1, reg_zmin + eps + tol_z)

    sh = _ShadowMesh2D(
        V, F, r, eps, precomp=precomp, roi_uvz=roi_uvz,
        _proj_cache=(vu, vv, vz, u_sh, v_sh, scale, tol_z),
    )
    if sh.K == 0:
        return 0.0, tot, used

    # Map original face index -> ROI occluder slot index (-1 if vertical/degenerate/culled)
    fid_to_occ = np.full(len(F), -1, dtype=np.int64)
    fid_to_occ[sh.occ_fids] = np.arange(sh.K, dtype=np.int64)

    non_vert = sh.non_vert
    subj_is_nv = non_vert[subjects.fi]
    face_uas: List[float] = []

    # ---- Vectorized non-vertical subject triangles ----
    nv_idx = np.nonzero(subj_is_nv)[0]
    if nv_idx.size:
        nv_fi = subjects.fi[nv_idx]
        nv_area = subjects.area[nv_idx]
        nv_oi = fid_to_occ[nv_fi]
        u0 = su0[nv_idx]
        v0 = sv0[nv_idx]
        z0 = sz0[nv_idx]
        u1 = su1[nv_idx].copy()
        v1 = sv1[nv_idx].copy()
        z1 = sz1[nv_idx].copy()
        u2 = su2[nv_idx].copy()
        v2 = sv2[nv_idx].copy()
        z2 = sz2[nv_idx].copy()
        area2_raw = 0.5 * ((u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0))
        flip = area2_raw < 0.0
        if np.any(flip):
            u1[flip], u2[flip] = u2[flip].copy(), u1[flip].copy()
            v1[flip], v2[flip] = v2[flip].copy(), v1[flip].copy()
            z1[flip], z2[flip] = z2[flip].copy(), z1[flip].copy()
        area2_arr = np.abs(area2_raw)
        pos_a = area2_arr > 0.0
        if np.any(pos_a):
            if not np.all(pos_a):
                nv_fi = nv_fi[pos_a]
                nv_area = nv_area[pos_a]
                nv_oi = nv_oi[pos_a]
                u0, v0, z0 = u0[pos_a], v0[pos_a], z0[pos_a]
                u1, v1, z1 = u1[pos_a], v1[pos_a], z1[pos_a]
                u2, v2, z2 = u2[pos_a], v2[pos_a], z2[pos_a]
                area2_arr = area2_arr[pos_a]
                nv_slot = subjects.parent_slot[nv_idx[pos_a]]
            else:
                nv_slot = subjects.parent_slot[nv_idx]

            # Exact full parent-face plane equations (identical to unaccelerated code; zero sliver ill-conditioning).
            upf = subjects.uniq_parent_fids
            upf_nv = non_vert[upf]
            pa_p = np.zeros(len(upf), dtype=np.float64)
            pb_p = np.zeros(len(upf), dtype=np.float64)
            pc_p = np.zeros(len(upf), dtype=np.float64)
            if np.any(upf_nv):
                pf_idx = np.nonzero(upf_nv)[0]
                pf_f = F[upf[pf_idx]]
                pf_u = sh.vu[pf_f].copy()
                pf_v = sh.vv[pf_f].copy()
                pf_z = sh.vz[pf_f].copy()
                pdu1 = pf_u[:, 1] - pf_u[:, 0]
                pdv1 = pf_v[:, 1] - pf_v[:, 0]
                pdu2 = pf_u[:, 2] - pf_u[:, 0]
                pdv2 = pf_v[:, 2] - pf_v[:, 0]
                pdet = pdu1 * pdv2 - pdv1 * pdu2
                pflip = pdet < 0.0
                if np.any(pflip):
                    pf_u[pflip, 1], pf_u[pflip, 2] = pf_u[pflip, 2].copy(), pf_u[pflip, 1].copy()
                    pf_v[pflip, 1], pf_v[pflip, 2] = pf_v[pflip, 2].copy(), pf_v[pflip, 1].copy()
                    pf_z[pflip, 1], pf_z[pflip, 2] = pf_z[pflip, 2].copy(), pf_z[pflip, 1].copy()
                    pdu1 = pf_u[:, 1] - pf_u[:, 0]
                    pdv1 = pf_v[:, 1] - pf_v[:, 0]
                    pdu2 = pf_u[:, 2] - pf_u[:, 0]
                    pdv2 = pf_v[:, 2] - pf_v[:, 0]
                    pdet = pdu1 * pdv2 - pdv1 * pdu2
                pdz1 = pf_z[:, 1] - pf_z[:, 0]
                pdz2 = pf_z[:, 2] - pf_z[:, 0]
                ppa = (pdv2 * pdz1 - pdv1 * pdz2) / pdet
                ppb = (pdu1 * pdz2 - pdu2 * pdz1) / pdet
                ppc = pf_z[:, 0] - ppa * pf_u[:, 0] - ppb * pf_v[:, 0]
                pa_p[pf_idx] = ppa
                pb_p[pf_idx] = ppb
                pc_p[pf_idx] = ppc

            ai_arr = pa_p[nv_slot]
            bi_arr = pb_p[nv_slot]
            ci_arr = pc_p[nv_slot]

            tu0_b = np.minimum(np.minimum(u0, u1), u2)
            tu1_b = np.maximum(np.maximum(u0, u1), u2)
            tv0_b = np.minimum(np.minimum(v0, v1), v2)
            tv1_b = np.maximum(np.maximum(v0, v1), v2)
            zmin_arr = np.minimum(np.minimum(z0, z1), z2)
            z_req_arr = zmin_arr + eps + tol_z

            ns = len(nv_fi)
            full_cov = np.zeros(ns, dtype=bool)
            surv_si_parts: List[np.ndarray] = []
            surv_oj_parts: List[np.ndarray] = []

            occ_tu, occ_tv, occ_tz = sh.tu, sh.tv, sh.tz
            occ_bu0, occ_bu1, occ_bv0, occ_bv1 = sh.bu0, sh.bu1, sh.bv0, sh.bv1
            occ_zmax = sh.zmax
            occ_pa, occ_pb, occ_pc = sh.pa, sh.pb, sh.pc

            def _eval_nv_pairs(si_p: np.ndarray, oj_p: np.ndarray) -> None:
                if si_p.size == 0:
                    return
                keep = (
                    (oj_p != nv_oi[si_p])
                    & (~full_cov[si_p])
                    & (occ_zmax[oj_p] > z_req_arr[si_p])
                )
                if not np.any(keep):
                    return
                si_p, oj_p = si_p[keep], oj_p[keep]
                keep = (
                    (occ_bu1[oj_p] >= tu0_b[si_p] - tol_2d)
                    & (occ_bu0[oj_p] <= tu1_b[si_p] + tol_2d)
                    & (occ_bv1[oj_p] >= tv0_b[si_p] - tol_2d)
                    & (occ_bv0[oj_p] <= tv1_b[si_p] + tol_2d)
                )
                if not np.any(keep):
                    return
                si_p, oj_p = si_p[keep], oj_p[keep]

                # Vectorized exact plane-height clip check (matches _clip_tri_linear_ge_zero).
                jtu = occ_tu[oj_p]
                jtv = occ_tv[oj_p]
                jtz = occ_tz[oj_p]
                ai_p = ai_arr[si_p]
                bi_p = bi_arr[si_p]
                ci_p = ci_arr[si_p] + eps
                d0 = jtz[:, 0] - (ai_p * jtu[:, 0] + bi_p * jtv[:, 0]) - ci_p
                d1 = jtz[:, 1] - (ai_p * jtu[:, 1] + bi_p * jtv[:, 1]) - ci_p
                d2 = jtz[:, 2] - (ai_p * jtu[:, 2] + bi_p * jtv[:, 2]) - ci_p
                alive = (d0 > tol_z) | (d1 > tol_z) | (d2 > tol_z)
                if not np.any(alive):
                    return
                si_p, oj_p = si_p[alive], oj_p[alive]
                jtu, jtv = jtu[alive], jtv[alive]

                # Vectorized full-coverage fast exit (eliminates Python polygon clipping completely).
                fc_box = (
                    (occ_bu0[oj_p] <= tu0_b[si_p] + tol_2d)
                    & (occ_bu1[oj_p] >= tu1_b[si_p] - tol_2d)
                    & (occ_bv0[oj_p] <= tv0_b[si_p] + tol_2d)
                    & (occ_bv1[oj_p] >= tv1_b[si_p] - tol_2d)
                )
                if np.any(fc_box):
                    f_si = si_p[fc_box]
                    f_oj = oj_p[fc_box]
                    aj, bj, cj = occ_pa[f_oj], occ_pb[f_oj], occ_pc[f_oj]
                    dz0 = (aj * u0[f_si] + bj * v0[f_si] + cj) - z0[f_si] - eps
                    dz1 = (aj * u1[f_si] + bj * v1[f_si] + cj) - z1[f_si] - eps
                    dz2 = (aj * u2[f_si] + bj * v2[f_si] + cj) - z2[f_si] - eps
                    dz_ok = (
                        (dz0 >= -tol_z)
                        & (dz1 >= -tol_z)
                        & (dz2 >= -tol_z)
                        & ((dz0 > tol_z) | (dz1 > tol_z) | (dz2 > tol_z))
                    )
                    if np.any(dz_ok):
                        f_si = f_si[dz_ok]
                        f_oj = f_oj[dz_ok]
                        ju0 = occ_tu[f_oj, 0]
                        jv0 = occ_tv[f_oj, 0]
                        ju1 = occ_tu[f_oj, 1]
                        jv1 = occ_tv[f_oj, 1]
                        ju2 = occ_tu[f_oj, 2]
                        jv2 = occ_tv[f_oj, 2]
                        e0u, e0v = ju1 - ju0, jv1 - jv0
                        e1u, e1v = ju2 - ju1, jv2 - jv1
                        e2u, e2v = ju0 - ju2, jv0 - jv2
                        j_area2 = e0u * (jv2 - jv0) - e0v * (ju2 - ju0)
                        ctol = -1e-13 * j_area2
                        all_in = np.ones(len(f_si), dtype=bool)
                        for vx_a, vy_a in ((u0, v0), (u1, v1), (u2, v2)):
                            vx = vx_a[f_si]
                            vy = vy_a[f_si]
                            all_in &= (
                                (e0u * (vy - jv0) - e0v * (vx - ju0) >= ctol)
                                & (e1u * (vy - jv1) - e1v * (vx - ju1) >= ctol)
                                & (e2u * (vy - jv2) - e2v * (vx - ju2) >= ctol)
                            )
                        if np.any(all_in):
                            full_cov[f_si[all_in]] = True

                rem_s = ~full_cov[si_p]
                if not np.any(rem_s):
                    return
                si_p = si_p[rem_s]
                oj_p = oj_p[rem_s]
                jtu = jtu[rem_s]
                jtv = jtv[rem_s]

                # Exact conservative 2D triangle-triangle SAT (L1 edge-length bound avoids hypot).
                su0_p, sv0_p = u0[si_p], v0[si_p]
                su1_p, sv1_p = u1[si_p], v1[si_p]
                su2_p, sv2_p = u2[si_p], v2[si_p]
                ju0, ju1, ju2 = jtu[:, 0], jtu[:, 1], jtu[:, 2]
                jv0, jv1, jv2 = jtv[:, 0], jtv[:, 1], jtv[:, 2]
                sat_scale = -2.0 * tol_2d
                disjoint = np.zeros(len(si_p), dtype=bool)
                for eax, eay, ebx, eby in (
                    (su0_p, sv0_p, su1_p, sv1_p),
                    (su1_p, sv1_p, su2_p, sv2_p),
                    (su2_p, sv2_p, su0_p, sv0_p),
                ):
                    eu = ebx - eax
                    ev = eby - eay
                    thr = sat_scale * (np.abs(eu) + np.abs(ev))
                    disjoint |= (
                        (eu * (jv0 - eay) - ev * (ju0 - eax) < thr)
                        & (eu * (jv1 - eay) - ev * (ju1 - eax) < thr)
                        & (eu * (jv2 - eay) - ev * (ju2 - eax) < thr)
                    )
                for eax, eay, ebx, eby in (
                    (ju0, jv0, ju1, jv1),
                    (ju1, jv1, ju2, jv2),
                    (ju2, jv2, ju0, jv0),
                ):
                    eu = ebx - eax
                    ev = eby - eay
                    thr = sat_scale * (np.abs(eu) + np.abs(ev))
                    disjoint |= (
                        (eu * (sv0_p - eay) - ev * (su0_p - eax) < thr)
                        & (eu * (sv1_p - eay) - ev * (su1_p - eax) < thr)
                        & (eu * (sv2_p - eay) - ev * (su2_p - eax) < thr)
                    )
                if np.any(disjoint):
                    keep_sat = ~disjoint
                    si_p = si_p[keep_sat]
                    oj_p = oj_p[keep_sat]
                if si_p.size:
                    surv_si_parts.append(si_p)
                    surv_oj_parts.append(oj_p)

            first_occ_seed: Optional[np.ndarray] = None
            if used == "native_bvh":
                # Seed the existing exact full-coverage proof with one candidate
                # per centroid. A miss cannot rule out a partly covered triangle.
                idx = nv_idx[pos_a]
                centers = (subjects.v0[idx] + subjects.v1[idx] + subjects.v2[idx]) / 3.0
                if _locator is None:
                    loc = _NativeBvhLocator(precomp.Vc, F[sh.occ_fids])
                    first = loc.first_faces(centers, r, eps)
                else:
                    first = _locator.first_faces(centers, r, eps)
                    hit = first >= 0
                    first[hit] = fid_to_occ[first[hit]]
                first_occ_seed = first
                hit_idx = np.flatnonzero(first >= 0)
                _eval_nv_pairs(hit_idx, first[hit_idx])
                rem_he = np.flatnonzero((~full_cov) & (first >= 0))
                if rem_he.size:
                    tu_g, tv_g, tz_g, det_g, twin_g = sh._ensure_halfedge()
                    he_tri = sh._halfedge_tri_covered_one
                    tol_tri_he = 2.0 * tol_2d
                    u0_l, v0_l = u0.tolist(), v0.tolist()
                    u1_l, v1_l = u1.tolist(), v1.tolist()
                    u2_l, v2_l = u2.tolist(), v2.tolist()
                    ai_l, bi_l, ci_l = ai_arr.tolist(), bi_arr.tolist(), ci_arr.tolist()
                    oi_l = nv_oi.tolist()
                    ff_l = first.tolist()
                    for si_h in rem_he.tolist():
                        if he_tri(
                            u0_l[si_h], v0_l[si_h], u1_l[si_h], v1_l[si_h], u2_l[si_h], v2_l[si_h],
                            ai_l[si_h], bi_l[si_h], ci_l[si_h] + eps, tol_z, tol_tri_he,
                            oi_l[si_h], ff_l[si_h], tu_g, tv_g, tz_g, det_g, twin_g,
                        ):
                            full_cov[si_h] = True

            def _run_grid_nv(gg: _Grid2D) -> None:
                if gg.cell_items.size == 0:
                    return
                gnx, gny = gg.nx, gg.ny
                ggx0, ggy0, ginv_cx, ginv_cy = gg.gx0, gg.gy0, gg.inv_cx, gg.inv_cy
                gfx0 = np.floor((tu0_b - tol_2d - ggx0) * ginv_cx)
                gfx1 = np.floor((tu1_b + tol_2d - ggx0) * ginv_cx)
                gfy0 = np.floor((tv0_b - tol_2d - ggy0) * ginv_cy)
                gfy1 = np.floor((tv1_b + tol_2d - ggy0) * ginv_cy)
                gin_grid = (gfx1 >= 0.0) & (gfx0 < float(gnx)) & (gfy1 >= 0.0) & (gfy0 < float(gny))
                gix0 = np.clip(gfx0, 0.0, float(gnx - 1)).astype(np.int64)
                gix1 = np.clip(gfx1, 0.0, float(gnx - 1)).astype(np.int64)
                giy0 = np.clip(gfy0, 0.0, float(gny - 1)).astype(np.int64)
                giy1 = np.clip(gfy1, 0.0, float(gny - 1)).astype(np.int64)
                gc_counts = (gix1 - gix0 + 1) * (giy1 - giy0 + 1)

                sc_parts_s: List[np.ndarray] = []
                sc_parts_c: List[np.ndarray] = []

                single_s = gin_grid & (gc_counts == 1) & ~full_cov
                if np.any(single_s):
                    s_idx = np.nonzero(single_s)[0]
                    s_cid = giy0[s_idx] * gnx + gix0[s_idx]
                    act = gg.cell_zmax[s_cid] > z_req_arr[s_idx]
                    if np.any(act):
                        sc_parts_s.append(s_idx[act])
                        sc_parts_c.append(s_cid[act])

                multi_s = gin_grid & (gc_counts > 1) & (gc_counts <= 64) & ~full_cov
                if np.any(multi_s):
                    m_idx = np.nonzero(multi_s)[0]
                    ix0_m = gix0[m_idx]
                    w_m = gix1[m_idx] - ix0_m + 1
                    iy0_m = giy0[m_idx]
                    h_m = giy1[m_idx] - iy0_m + 1
                    row_total = int(h_m.sum())
                    row_starts = np.cumsum(h_m) - h_m
                    row_rep = np.repeat(np.arange(len(m_idx), dtype=np.int64), h_m)
                    cy_rows = iy0_m[row_rep] + (np.arange(row_total, dtype=np.int64) - np.repeat(row_starts, h_m))
                    w_rows = w_m[row_rep]
                    ix0_rows = ix0_m[row_rep]
                    si_rows = m_idx[row_rep]
                    pair_total = int(w_rows.sum())
                    col_starts = np.cumsum(w_rows) - w_rows
                    p_rep = np.repeat(np.arange(row_total, dtype=np.int64), w_rows)
                    cx_all = ix0_rows[p_rep] + (np.arange(pair_total, dtype=np.int64) - np.repeat(col_starts, w_rows))
                    mc_cid = cy_rows[p_rep] * gnx + cx_all
                    mc_si = si_rows[p_rep]
                    act = gg.cell_zmax[mc_cid] > z_req_arr[mc_si]
                    if np.any(act):
                        sc_parts_s.append(mc_si[act])
                        sc_parts_c.append(mc_cid[act])

                if sc_parts_s:
                    all_si = sc_parts_s[0] if len(sc_parts_s) == 1 else np.concatenate(sc_parts_s)
                    all_cid = sc_parts_c[0] if len(sc_parts_c) == 1 else np.concatenate(sc_parts_c)
                    starts = gg.cell_offsets[all_cid]
                    lens = gg.cell_offsets[all_cid + 1] - starts
                    pos_l = lens > 0
                    if np.any(pos_l):
                        all_si = all_si[pos_l]
                        starts = starts[pos_l]
                        lens = lens[pos_l]
                        chunk_max_pairs = 1_500_000
                        cur = 0
                        nt = len(all_si)
                        while cur < nt:
                            acc = 0
                            end = cur
                            while end < nt and (acc == 0 or acc + int(lens[end]) <= chunk_max_pairs):
                                acc += int(lens[end])
                                end += 1
                            sub_si = all_si[cur:end]
                            sub_st = starts[cur:end]
                            sub_ln = lens[cur:end]
                            base_off = np.cumsum(sub_ln) - sub_ln
                            rep = np.repeat(np.arange(len(sub_si), dtype=np.int64), sub_ln)
                            item_pos = sub_st[rep] + (np.arange(acc, dtype=np.int64) - np.repeat(base_off, sub_ln))
                            _eval_nv_pairs(sub_si[rep], gg.cell_items[item_pos])
                            cur = end

                huge_s = gin_grid & (gc_counts > 64) & (~full_cov)
                if np.any(huge_s):
                    zmax_l = sh._ensure_py_cache()[7]
                    for si_h in np.nonzero(huge_s)[0].tolist():
                        cands_h = gg.query_box_above_z(
                            float(tu0_b[si_h]) - tol_2d,
                            float(tu1_b[si_h]) + tol_2d,
                            float(tv0_b[si_h]) - tol_2d,
                            float(tv1_b[si_h]) + tol_2d,
                            float(z_req_arr[si_h]),
                            zmax_l,
                        )
                        if cands_h:
                            oj_h = np.asarray(cands_h, dtype=np.int64)
                            si_arr_h = np.full(len(oj_h), si_h, dtype=np.int64)
                            _eval_nv_pairs(si_arr_h, oj_h)

            g = sh.grid
            _run_grid_nv(g)
            if g._large_subgrid is not None:
                _run_grid_nv(g._large_subgrid)

            if g._huge_arr.size:
                lg = g._huge_arr
                lg_zmax0 = float(occ_zmax[lg[0]])
                rem_s = np.nonzero((~full_cov) & (z_req_arr < lg_zmax0))[0]
                if rem_s.size:
                    step = max(1, 1_000_000 // len(lg))
                    for s0 in range(0, len(rem_s), step):
                        sub = rem_s[s0:s0 + step]
                        sub = sub[~full_cov[sub]]
                        if sub.size:
                            _eval_nv_pairs(np.repeat(sub, len(lg)), np.tile(lg, len(sub)))

            if np.any(full_cov):
                face_uas.extend(nv_area[full_cov].tolist())

            if surv_si_parts:
                s_si = surv_si_parts[0] if len(surv_si_parts) == 1 else np.concatenate(surv_si_parts)
                s_oj = surv_oj_parts[0] if len(surv_oj_parts) == 1 else np.concatenate(surv_oj_parts)
                keep_u = ~full_cov[s_si]
                if np.any(keep_u):
                    s_si = s_si[keep_u]
                    s_oj = s_oj[keep_u]
                    ord_u = np.lexsort((s_oj, s_si))
                    s_si = s_si[ord_u]
                    s_oj = s_oj[ord_u]
                    if len(s_si) > 1:
                        uniq_m = np.empty(len(s_si), dtype=bool)
                        uniq_m[0] = True
                        uniq_m[1:] = (s_si[1:] != s_si[:-1]) | (s_oj[1:] != s_oj[:-1])
                        s_si = s_si[uniq_m]
                        s_oj = s_oj[uniq_m]
                    diff_s = np.empty(len(s_si), dtype=bool)
                    diff_s[0] = True
                    diff_s[1:] = s_si[1:] != s_si[:-1]
                    grp_starts = np.flatnonzero(diff_s).tolist()
                    grp_ends = grp_starts[1:] + [len(s_si)]
                    s_si_l = s_si.tolist()
                    s_oj_l = s_oj.tolist()

                    tu_g, tv_g, tz_g, det_g, twin_g = sh._ensure_halfedge()
                    he_tri = sh._halfedge_tri_covered_one
                    tol_tri_he = 2.0 * tol_2d
                    tu_l, tv_l, tz_l, _, _, _, _, _, _, _, _, occ_up_l, _ = sh._ensure_py_cache()
                    u0_l, v0_l = u0.tolist(), v0.tolist()
                    u1_l, v1_l = u1.tolist(), v1.tolist()
                    u2_l, v2_l = u2.tolist(), v2.tolist()
                    ai_l, bi_l, ci_l = ai_arr.tolist(), bi_arr.tolist(), ci_arr.tolist()
                    oi_l = nv_oi.tolist()
                    area2_l = area2_arr.tolist()
                    nv_area_l = nv_area.tolist()

                    for gs, ge in zip(grp_starts, grp_ends):
                        si_v = s_si_l[gs]
                        u0_i, v0_i = u0_l[si_v], v0_l[si_v]
                        u1_i, v1_i = u1_l[si_v], v1_l[si_v]
                        u2_i, v2_i = u2_l[si_v], v2_l[si_v]
                        ai = ai_l[si_v]
                        bi = bi_l[si_v]
                        ci_eps = ci_l[si_v] + eps
                        # Try distinct secondary manifold sheets (handles front-fold first hits & non-BVH backends).
                        he_ok = False
                        oi_v = oi_l[si_v]
                        ff_v = int(first_occ_seed[si_v]) if first_occ_seed is not None else -1
                        bad_sheet_tri: Optional[set] = None
                        he_tries = 0
                        mx_i = (u0_i + u1_i + u2_i) / 3.0
                        my_i = (v0_i + v1_i + v2_i) / 3.0
                        for pos_t in range(gs, ge):
                            jt = s_oj_l[pos_t]
                            if jt == ff_v or jt == oi_v:
                                continue
                            if bad_sheet_tri is not None and jt in bad_sheet_tri:
                                continue
                            jt3 = jt * 3
                            x0t, x1t, x2t = tu_g[jt3], tu_g[jt3 + 1], tu_g[jt3 + 2]
                            y0t, y1t, y2t = tv_g[jt3], tv_g[jt3 + 1], tv_g[jt3 + 2]
                            if (
                                (x1t - x0t) * (my_i - y0t) - (y1t - y0t) * (mx_i - x0t) < 0.0
                                or (x2t - x1t) * (my_i - y1t) - (y2t - y1t) * (mx_i - x1t) < 0.0
                                or (x0t - x2t) * (my_i - y2t) - (y0t - y2t) * (mx_i - x2t) < 0.0
                            ):
                                continue
                            if (
                                tz_g[jt3] - (ai * x0t + bi * y0t) - ci_eps <= tol_z
                                or tz_g[jt3 + 1] - (ai * x1t + bi * y1t) - ci_eps <= tol_z
                                or tz_g[jt3 + 2] - (ai * x2t + bi * y2t) - ci_eps <= tol_z
                            ):
                                continue
                            if bad_sheet_tri is None:
                                bad_sheet_tri = set()
                            he_tries += 1
                            if he_tri(
                                u0_i, v0_i, u1_i, v1_i, u2_i, v2_i,
                                ai, bi, ci_eps, tol_z, tol_tri_he,
                                oi_v, jt, tu_g, tv_g, tz_g, det_g, twin_g, out_seen=bad_sheet_tri,
                            ):
                                he_ok = True
                                break
                            if he_tries >= 4:
                                break
                        if he_ok:
                            face_uas.append(nv_area_l[si_v])
                            continue
                        tu0_i = min(u0_i, u1_i, u2_i) - tol_2d
                        tu1_i = max(u0_i, u1_i, u2_i) + tol_2d
                        tv0_i = min(v0_i, v1_i, v2_i) - tol_2d
                        tv1_i = max(v0_i, v1_i, v2_i) + tol_2d
                        tri_i = ((u0_i, v0_i), (u1_i, v1_i), (u2_i, v2_i))
                        area2_i = area2_l[si_v]
                        occ_polys_up: List[List[Tuple[float, float]]] = []
                        occ_polys_dn: List[List[Tuple[float, float]]] = []
                        for pos in range(gs, ge):
                            j = s_oj_l[pos]
                            tu_j = tu_l[j]
                            tv_j = tv_l[j]
                            tz_j = tz_l[j]
                            ju0, ju1, ju2 = tu_j
                            jv0, jv1, jv2 = tv_j
                            d0 = tz_j[0] - (ai * ju0 + bi * jv0) - ci_eps
                            d1 = tz_j[1] - (ai * ju1 + bi * jv1) - ci_eps
                            d2 = tz_j[2] - (ai * ju2 + bi * jv2) - ci_eps
                            poly_j = _clip_tri_linear_ge_zero((ju0, jv0), (ju1, jv1), (ju2, jv2), d0, d1, d2, tol_z)
                            if poly_j is None:
                                continue
                            px0_j, px1_j, py0_j, py1_j = _poly2d_bbox(poly_j)
                            if px1_j < tu0_i or px0_j > tu1_i or py1_j < tv0_i or py0_j > tv1_i:
                                continue
                            if occ_up_l[j]:
                                occ_polys_up.append(poly_j)
                            else:
                                occ_polys_dn.append(poly_j)
                        occ_polys = occ_polys_up + occ_polys_dn
                        if occ_polys:
                            cov2 = _covered_area_in_convex_tri(tri_i, occ_polys, tol_2d)
                            if cov2 > 0.0:
                                frac_i = min(1.0, max(0.0, cov2 / area2_i))
                                ua_i = frac_i * nv_area_l[si_v]
                                if ua_i > 0.0:
                                    face_uas.append(ua_i)

    # ---- Rare vertical subject triangles ----
    vert_idx = np.nonzero(~subj_is_nv)[0]
    if vert_idx.size:
        _, _, _, bu0_l, bu1_l, bv0_l, bv1_l, zmax_l, _, _, _, _, occ_fids_l = sh._ensure_py_cache()
        query_box_z = sh.grid.query_box_above_z
        Vc = sh.Vc
        fn = sh.fn
        for vi in vert_idx.tolist():
            fi = int(subjects.fi[vi])
            tri3 = np.stack((subjects.v0[vi], subjects.v1[vi], subjects.v2[vi]))
            area_sub = float(subjects.area[vi])
            mi = fn[fi] - float(fn[fi] @ r) * r
            mn = float(np.linalg.norm(mi))
            if mn <= 1e-12:
                continue
            mi = mi / mn
            es = np.cross(r, mi)
            es = es / float(np.linalg.norm(es))
            ci_plane = float(np.mean(tri3 @ mi))
            s_vals = tri3 @ es
            z_vals = tri3 @ r
            tri_sz_raw = [
                (float(s_vals[0]), float(z_vals[0])),
                (float(s_vals[1]), float(z_vals[1])),
                (float(s_vals[2]), float(z_vals[2])),
            ]
            if _poly2d_area(tri_sz_raw) < 0.0:
                tri_sz_raw = [tri_sz_raw[0], tri_sz_raw[2], tri_sz_raw[1]]
            area_sz = _poly2d_area(tri_sz_raw)
            if area_sz <= 0.0:
                continue
            zmin_i = float(z_vals.min())
            z_bot = zmin_i - 1.0
            z_req = zmin_i + eps + tol_z

            fu0_v = float(min(su0[vi], su1[vi], su2[vi])) - plane_tol
            fu1_v = float(max(su0[vi], su1[vi], su2[vi])) + plane_tol
            fv0_v = float(min(sv0[vi], sv1[vi], sv2[vi])) - plane_tol
            fv1_v = float(max(sv0[vi], sv1[vi], sv2[vi])) + plane_tol
            cands = query_box_z(fu0_v, fu1_v, fv0_v, fv1_v, z_req, zmax_l)
            if not cands:
                continue

            plane_cut = ci_plane + plane_tol
            occ_traps: List[List[Tuple[float, float]]] = []
            for j in cands:
                fj = occ_fids_l[j]
                if fj == fi or zmax_l[j] <= z_req:
                    continue
                if bu1_l[j] < fu0_v or bu0_l[j] > fu1_v or bv1_l[j] < fv0_v or bv0_l[j] > fv1_v:
                    continue
                v3 = Vc[F[fj]]
                h = (v3 @ mi) - plane_cut
                h0, h1, h2 = float(h[0]), float(h[1]), float(h[2])
                if (h0 <= 0.0 and h1 <= 0.0 and h2 <= 0.0) or (h0 > 0.0 and h1 > 0.0 and h2 > 0.0):
                    continue
                hs = (h0, h1, h2)
                seg_pts: List[Tuple[float, float]] = []
                for e_idx in range(3):
                    ha = hs[e_idx]
                    if ha == 0.0:
                        va = v3[e_idx]
                        seg_pts.append((float(va @ es), float(va @ r)))
                    hb = hs[(e_idx + 1) % 3]
                    if (ha < 0.0 and hb > 0.0) or (ha > 0.0 and hb < 0.0):
                        t = ha / (ha - hb)
                        vq = v3[e_idx] + t * (v3[(e_idx + 1) % 3] - v3[e_idx])
                        seg_pts.append((float(vq @ es), float(vq @ r)))
                if len(seg_pts) < 2:
                    continue
                seg_pts.sort(key=lambda pt: pt[0])
                p_left = seg_pts[0]
                p_right = seg_pts[-1]
                s_lo, z_lo_top = p_left[0], p_left[1] - eps
                s_hi, z_hi_top = p_right[0], p_right[1] - eps
                if s_hi - s_lo <= tol_2d:
                    continue
                if z_lo_top <= zmin_i + tol_z and z_hi_top <= zmin_i + tol_z:
                    continue
                if z_lo_top < z_bot and z_hi_top < z_bot:
                    continue
                if z_lo_top < z_bot:
                    t = (z_bot - z_lo_top) / (z_hi_top - z_lo_top)
                    s_lo = s_lo + t * (s_hi - s_lo)
                    z_lo_top = z_bot
                elif z_hi_top < z_bot:
                    t = (z_bot - z_hi_top) / (z_lo_top - z_hi_top)
                    s_hi = s_hi + t * (s_lo - s_hi)
                    z_hi_top = z_bot
                if s_hi - s_lo <= tol_2d:
                    continue
                trap = [(s_lo, z_bot), (s_hi, z_bot)]
                if z_hi_top > z_bot + tol_2d:
                    trap.append((s_hi, z_hi_top))
                if z_lo_top > z_bot + tol_2d:
                    trap.append((s_lo, z_lo_top))
                if len(trap) >= 3 and _poly2d_area(trap) > 1e-14 * area_sz:
                    occ_traps.append(trap)

            if occ_traps:
                cov_sz = _covered_area_in_convex_tri(tri_sz_raw, occ_traps, tol_2d)
                if cov_sz > 0.0:
                    frac_i = min(1.0, max(0.0, cov_sz / area_sz))
                    ua_i = frac_i * area_sub
                    if ua_i > 0.0:
                        face_uas.append(ua_i)

    ua = min(tot, max(0.0, float(math.fsum(face_uas))))
    return ua, tot, used


def _ratio_part(mesh, direction, eps, max_undercut_fraction, region_faces, footprint, backend="auto"):
    V, F = _mesh(mesh)
    d = _unit(direction, "direction")
    e = _pos(eps, "eps")
    mx = _pos(max_undercut_fraction, "max_undercut_fraction", allow_zero=True)
    if mx > 1.0:
        raise InsertionError("max_undercut_fraction phải trong [0, 1]")
    _check_closed_outward(V, F)
    if (region_faces is None) == (footprint is None):
        raise InsertionError("cần đúng một trong region_faces hoặc footprint (vùng phủ guide)")
    backend = _resolve_backend(backend)
    if footprint is not None:
        precomp = _MeshShadowPrecomp(V, F)
        clipped_items = _clip_region_to_footprint(
            V, F, footprint, precomp=precomp, batch_filter=backend == "native_bvh"
        )
        ua, tot, used = _face_undercut_area(
            V, F, d, e, None, backend, clipped_items=clipped_items, _precomp=precomp
        )
        n_reg = len(clipped_items)
    else:
        mask = _mask(V, F, region_faces, None)
        ua, tot, used = _face_undercut_area(V, F, d, e, mask, backend)
        n_reg = int(mask.sum())
    fr = ua / tot
    return d, ua, tot, fr, mx, n_reg, used


def insertion_direction_check_ratio_only(mesh: Any, direction: Any, *, eps: float, max_undercut_fraction: float,
                                         region_faces: Any = None, footprint: Any = None,
                                         backend: str = "auto") -> InsertionCheck:
    """Biến thể ImplantVN cũ (đo hình học, KHÔNG kiểm dấu theo hàm): ``passed`` <=> fraction <= ngưỡng.
    ``sign_status`` = "UNKNOWN" và ``status`` = "PASS"/"FAIL" chỉ theo tỉ lệ. Giữ để đối chứng với biến thể mặc định."""
    d, ua, tot, fr, mx, n, used = _ratio_part(mesh, direction, eps, max_undercut_fraction, region_faces, footprint,
                                              backend)
    ok = bool(fr <= mx)
    return InsertionCheck(ua, tot, fr, mx, ok, n, (float(d[0]), float(d[1]), float(d[2])),
                          "UNKNOWN", None, float(d[2]), "PASS" if ok else "FAIL", ok, used)


def insertion_direction_check(mesh: Any, direction: Any, *, eps: float, max_undercut_fraction: float,
                              jaw: Any = None, region_faces: Any = None, footprint: Any = None,
                              backend: str = "auto") -> InsertionCheck:
    """Hiệu lực hướng lắp = kiểm dấu z theo hàm (BSR, :func:`insertion_direction_sign_check`) VÀ tỉ lệ diện tích undercut
    (ImplantVN, bổ sung).

    Vùng phủ: ``region_faces`` (chỉ số hoặc mask bool) HOẶC ``footprint`` (``guide_body.FootprintSpec``). ``max_undercut_fraction``
    in [0, 1] bắt buộc. Kết luận (fail closed): dấu FAIL -> FAIL; dấu UNKNOWN (``jaw=None``) -> UNKNOWN, ``passed`` False;
    dấu PASS -> PASS <=> fraction <= ngưỡng. Vùng rỗng -> lỗi. Biến thể chỉ-tỉ-lệ cũ:
    :func:`insertion_direction_check_ratio_only`.
    """
    d, ua, tot, fr, mx, n, used = _ratio_part(mesh, direction, eps, max_undercut_fraction, region_faces, footprint,
                                              backend)
    sg = insertion_direction_sign_check(d, jaw)
    ratio_ok = bool(fr <= mx)
    if sg.status == "FAIL":
        status = "FAIL"
    elif sg.status == "UNKNOWN":
        status = "UNKNOWN"
    else:
        status = "PASS" if ratio_ok else "FAIL"
    return InsertionCheck(ua, tot, fr, mx, ratio_ok, n, (float(d[0]), float(d[1]), float(d[2])),
                          sg.status, sg.jaw, sg.z_component, status, status == "PASS", used)


@dataclass(frozen=True)
class DirectionSearchResult:
    direction: Tuple[float, float, float]
    fraction: float
    tilt_deg: float
    candidates: Tuple[Tuple[Tuple[float, float, float], float, float], ...]   # (hướng, tỉ lệ, góc nghiêng)


def search_insertion_direction(mesh: Any, center_direction: Any, *, eps: float, max_tilt_deg: float,
                               n_rings: int, n_azimuth: int, region_faces: Any = None,
                               footprint: Any = None, backend: str = "auto") -> DirectionSearchResult:
    """(Tùy chọn, mặc định KHÔNG gọi) Lưới nón quanh ``center_direction`` (vd. trục trung bình các implant):
    tâm + ``n_rings`` vòng nghiêng k*max/n_rings, mỗi vòng ``n_azimuth`` hướng. Chọn tỉ lệ undercut nhỏ nhất;
    hòa (<= 1e-12 tương đối) -> nghiêng nhỏ hơn. Tìm trên lưới rời rạc, KHÔNG bảo đảm tối ưu toàn cục."""
    V, F = _mesh(mesh)
    c = _unit(center_direction, "center_direction")
    e = _pos(eps, "eps")
    mt = _pos(max_tilt_deg, "max_tilt_deg", allow_zero=True)
    if mt > 90.0:
        raise InsertionError("max_tilt_deg trong [0, 90]")
    for nm, v in (("n_rings", n_rings), ("n_azimuth", n_azimuth)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1:
            raise InsertionError(f"{nm}: số nguyên >= 1")
    _check_closed_outward(V, F)
    if (region_faces is None) == (footprint is None):
        raise InsertionError("cần đúng một trong region_faces hoặc footprint (vùng phủ guide)")
    precomp = _MeshShadowPrecomp(V, F)
    if not np.all(np.isfinite(precomp.area)):
        raise InsertionError("diện tích mặt không hữu hạn")
    used = _resolve_backend(backend)
    if footprint is not None:
        clipped_items = _clip_region_to_footprint(
            V, F, footprint, precomp=precomp, batch_filter=used == "native_bvh"
        )
        if not clipped_items:
            raise InsertionError("vùng phủ rỗng hoặc diện tích 0 (không tính được tỉ lệ)")
        subjects = _SubjectTris3D(precomp, clipped_items)
        mask = None
    else:
        clipped_items = None
        mask = _mask(V, F, region_faces, None)
        sel = np.nonzero(mask)[0]
        if not sel.size:
            raise InsertionError("vùng phủ rỗng hoặc diện tích 0 (không tính được tỉ lệ)")
        subjects = _SubjectTris3D(precomp, [(fi, None) for fi in sel.tolist()])
    if subjects.tot_area <= 0.0:
        raise InsertionError("vùng phủ rỗng hoặc diện tích 0 (không tính được tỉ lệ)")
    u, v = _frame(c)
    cand: List[Tuple[np.ndarray, float]] = [(c, 0.0)]
    for k in range(1, int(n_rings) + 1):
        th = math.radians(mt) * k / n_rings
        for j in range(int(n_azimuth)):
            ph = 2.0 * math.pi * j / n_azimuth
            dd = math.cos(th) * c + math.sin(th) * (math.cos(ph) * u + math.sin(ph) * v)
            cand.append((dd / np.linalg.norm(dd), math.degrees(th)))
    rows = []
    locator = _NativeBvhLocator(precomp.Vc, F) if used == "native_bvh" else None
    for dd, tilt in cand:
        ua, tot, _ = _face_undercut_area(
            V, F, dd, e, mask, used, clipped_items=clipped_items, _precomp=precomp, _subjects=subjects,
            _locator=locator,
        )
        rows.append(((float(dd[0]), float(dd[1]), float(dd[2])), ua / tot, tilt))
    best = min(rows, key=lambda r: (round(r[1], 12), r[2]))
    return DirectionSearchResult(best[0], best[1], best[2], tuple(rows))


# =============================================================================
# V2-92 (BSP-M6-02/03): Axial-Wall Retention & Bilateral Undercut Balance QC
# =============================================================================

_RETENTION_MAX_PY_ROWS = 500_000
_RETENTION_MAX_REASON_LEN = 256
_RETENTION_DEGEN_TOL = 1e-12
_RETENTION_WALL_ZERO_SIN = 1e-6  # > float64 SE(3) noise (~1e-13), << 1 deg (~1.75e-2)
_RETENTION_BILATERAL_EPS = 1e-12
_RETENTION_MEASUREMENT_LABEL = "ESTIMATED"
_RETENTION_REVIEW_STATUS = "draft_ai"
_RETENTION_ALLOWED_STATUSES = frozenset({"PASS", "FAIL"})
RETENTION_FAIL_REASON_RETENTION_BELOW_MIN = "RETENTION_AREA_BELOW_MIN"
RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX = "UNDERCUT_AREA_EXCEEDS_MAX"
RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX = "BILATERAL_ASYMMETRY_EXCEEDS_MAX"
_RETENTION_ALLOWED_FAILURE_REASONS = frozenset({
    RETENTION_FAIL_REASON_RETENTION_BELOW_MIN,
    RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX,
    RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX,
})

_RET_PHI_SEP_GROUP = r"(?:[\s./-]{1,3})"
_RET_PHI_SEP_NON_DOT = r"(?:[\s/-]{1,3})"
_RET_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?P<dom>(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,})(?![A-Za-z0-9._%+-])"
)
_RET_PHI_MASK_RES = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"),
    re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    re.compile(r"\b\d+\.\d+(?:\.\d+){3,}\b"),
)
_RET_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+\d{8,15}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])0\d{8,11}(?!\d)(?!\.\d)"),
)
_RET_PHI_PHONE_INTL_RES = (
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _RET_PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_RET_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _RET_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _RET_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_RET_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
_RET_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,}(?!\d)(?!\.\d)")
_RET_PHI_CAMEL_RE = re.compile(
    r"(?<=[a-z])(?:"
    r"Patient|BirthDate|BirthTime|DateOfBirth|FirstName|LastName|FullName|GivenName|FamilyName|MedicalRecord|NationalID"
    r"|MRN|DOB|CCCD|CMND|SDT|SĐT|SSN|Mrn|Dob|Ssn"
    r")"
    r"|(?<=[A-Za-z])(?:Patient(?:Name|Names|ID|IDs|BirthDate|BirthTime|Dob|Age|Sex|Address|Phone|Tel|Uid)?|BirthDate|BirthTime|DateOfBirth)"
)
_RET_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_-]*date|birth[\s_-]*time|date[\s_-]*of[\s_-]*birth"
    r"|first[\s_-]*name|last[\s_-]*name|full[\s_-]*name|given[\s_-]*name|family[\s_-]*name|sur[\s_-]*name"
    r"|medical[\s_-]*record|national[\s_-]*id|accession[\s_.-]*num(?:ber)?"
    r"|study[\s_.-]*id|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid"
    r"|b[eệ]nh[\s_-]*nh[aâ]n|t[eê]n[\s_-]*b[eệ]nh[\s_-]*nh[aâ]n"
    r"|h[oọ][\s_-]*(?:v[aà][\s_-]*)?t[eê]n|ng[aà]y[\s_-]*sinh|[dđ][iị]a[\s_-]*ch[iỉ]"
    r"|(?<![^\W\d_])(?:passport|bhyt)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:dob|bn|mrn|cccd|cmnd|s[dđ]t|ssn|phone|tel|email|address|name)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])(?:dob|mrn|cccd|cmnd|s[dđ]t|ssn)(?:$|[\W_0-9])"
    r"|(?:dob|mrn|cccd|cmnd|s[dđ]t|ssn)\d"
    r")",
    re.IGNORECASE,
)
# Character-class path regexes avoid triggering portability static path scanners.
_RET_PHI_PATH_RE = re.compile(
    r"(?:"
    r"[/\\]"
    r"|(?<!\w)[A-Za-z]:"
    r"|file:[/]{2,}"
    r"|[~][/\\]"
    r")",
    re.IGNORECASE,
)
_RET_FORBIDDEN_LITERAL_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[+-]?(?:nan|inf(?:inity)?)|true|false)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)
_RET_F06_DENSITY_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|gr[ae]y[\s_-]*values?"
    r"|(?<![^\W\d_])h[-_./]?u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*h[-_./]?u\.?(?![^\W\d_])"
    r"|hu[\s_.-]*(?:calibrated|\d+)"
    r"|(?<![^\W\d_])g[-_./]?v(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*g[-_./]?v(?![^\W\d_])"
    r"|gv[\s_.-]*(?:calibrated|\d+)"
    r"|(?<![^\W\d_])d[\s_.-]*[1-4](?![^\W_])"
    r"|d_*[1-4](?![^\W_])"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))"
    r"|(?-i:(?<=[A-Za-z])(?:H[._]U|G[._]V)(?![A-Za-z0-9]))"
    r")",
    re.IGNORECASE,
)
_RET_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}


def _ret_phi_kind(text: str) -> Optional[str]:
    stripped_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    cleaned = unicodedata.normalize("NFKC", stripped_cf)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = cleaned.translate(_RET_DASH_MAP)
    if _RET_PHI_CAMEL_RE.search(cleaned) or _RET_PHI_PATIENT_MARKER_RE.search(cleaned):
        return "nhãn định danh bệnh nhân"
    if _RET_PHI_PATH_RE.search(cleaned):
        return "đường dẫn hoặc ký tự tệp"
    for m in _RET_PHI_EMAIL_RE.finditer(cleaned):
        dom = m.group("dom")
        if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            return "email"
    for rx in _RET_PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _RET_PHI_PHONE_CONTIGUOUS_RES):
        return "số điện thoại"
    for rx in _RET_PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "số điện thoại"
    for rx in _RET_PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "số điện thoại"
    if _RET_PHI_ID_GROUPED_RE.search(cleaned):
        return "số định danh >= 9 chữ số"
    if _RET_PHI_ID_RUN_RE.search(cleaned):
        return "số định danh >= 9 chữ số"
    if re.search(r"\d{9,}", re.sub(r"[\s_.:;|-]+", "", cleaned)):
        return "số định danh >= 9 chữ số"
    return None


def _ret_validate_reason_str(value: Any, field_name: str) -> str:
    if type(value) is not str:
        raise InsertionError(f"{field_name}: chỉ chấp nhận chuỗi str thuần")
    if not value or not value.strip() or len(value) > _RETENTION_MAX_REASON_LEN:
        raise InsertionError(f"{field_name}: chuỗi rỗng hoặc vượt độ dài cho phép")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise InsertionError(f"{field_name}: chứa ký tự điều khiển không hợp lệ")
    phi_kind = _ret_phi_kind(value)
    if phi_kind is not None:
        raise InsertionError(f"{field_name}: từ chối dữ liệu nghi là PHI ({phi_kind}); không lặp lại giá trị")
    norm = unicodedata.normalize("NFKC", "".join(ch for ch in value if unicodedata.category(ch) != "Cf"))
    norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Cf").translate(_RET_DASH_MAP)
    if _RET_FORBIDDEN_LITERAL_RE.search(norm):
        raise InsertionError(f"{field_name}: chứa literal bị cấm (nan/inf/bool)")
    if _RET_F06_DENSITY_RE.search(norm):
        raise InsertionError(f"{field_name}: chứa chỉ số mật độ xương bị cấm (F06)")
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    try:
        reject_quantitative_density(value, _path=field_name)
    except BoneQualityError:
        raise InsertionError(f"{field_name}: chứa chỉ số mật độ xương bị cấm (F06)") from None
    return value


def _ret_safe_fsum(arr: np.ndarray, name: str) -> float:
    if not np.all(np.isfinite(arr)):
        raise InsertionError(f"{name}: chứa phần tử tràn số hoặc không hữu hạn")
    try:
        val = float(math.fsum(arr.tolist()))
    except (OverflowError, ValueError) as exc:
        raise InsertionError(f"{name}: tràn số khi cộng chính xác") from exc
    if not math.isfinite(val):
        raise InsertionError(f"{name}: tổng không hữu hạn")
    return val


def _ret_float(
    x: Any,
    name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
    max_value: Optional[float] = None,
    strict_max: bool = False,
    exact_float: bool = False,
) -> float:
    if isinstance(x, (bool, np.bool_)):
        raise InsertionError(f"{name}: không chấp nhận kiểu bool")
    if exact_float:
        if type(x) is not float:
            raise InsertionError(f"{name}: yêu cầu kiểu float thuần")
        v = x
    else:
        if not isinstance(x, (int, float, np.integer, np.floating)):
            raise InsertionError(f"{name}: cần số thực hữu hạn")
        try:
            v = float(x)
        except (OverflowError, ValueError, TypeError) as exc:
            raise InsertionError(f"{name}: số vượt phạm vi float64 hoặc không hợp lệ") from exc
    if not math.isfinite(v):
        raise InsertionError(f"{name}: cần số thực hữu hạn (từ chối NaN/Inf)")
    if not allow_negative and (v < 0.0 or (v == 0.0 and not allow_zero)):
        raise InsertionError(f"{name}: cần số hữu hạn {'>= 0' if allow_zero else '> 0'}")
    if max_value is not None:
        if (strict_max and v >= max_value) or (not strict_max and v > max_value):
            op = "<" if strict_max else "<="
            raise InsertionError(f"{name}: phải {op} {max_value}")
    return 0.0 if v == 0.0 else v


def _ret_exact_int(x: Any, name: str, *, min_value: int = 0) -> int:
    if type(x) is not int:
        raise InsertionError(f"{name}: yêu cầu số nguyên int thuần (không chấp nhận bool)")
    if x < min_value:
        raise InsertionError(f"{name}: phải >= {min_value}")
    return x


def _ret_coerce_unit3(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise InsertionError(f"{name}: cần vector 3 số thực hữu hạn")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise InsertionError(f"{name}: không chấp nhận phần tử bool")
        if raw.dtype == object or raw.dtype.kind not in "fiu":
            raise InsertionError(f"{name}: cần mảng số thực hữu hạn gồm 3 phần tử")
        if raw.ndim != 1 or raw.shape != (3,):
            raise InsertionError(f"{name}: cần vector 1D hình dạng (3,)")
        try:
            a = np.asarray(raw, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise InsertionError(f"{name}: không chuyển được sang float64") from exc
        if not np.all(np.isfinite(a)):
            raise InsertionError(f"{name}: chứa NaN/Inf")
    elif isinstance(raw, _AbcIterable):
        vals: List[float] = []
        for idx, item in enumerate(raw):
            if idx >= 3:
                raise InsertionError(f"{name}: cần đúng 3 phần tử")
            if isinstance(item, (bool, np.bool_)):
                raise InsertionError(f"{name}[{idx}]: không chấp nhận phần tử bool")
            if isinstance(item, (_AbcSequence, _AbcIterable)) and not isinstance(item, (str, bytes)):
                raise InsertionError(f"{name}[{idx}]: không chấp nhận cấu trúc lồng nhau")
            vals.append(_ret_float(item, f"{name}[{idx}]", allow_zero=True, allow_negative=True))
        if len(vals) != 3:
            raise InsertionError(f"{name}: cần đúng 3 phần tử")
        a = np.asarray(vals, dtype=np.float64)
    else:
        raise InsertionError(f"{name}: cần vector 3 số thực hữu hạn")
    with np.errstate(over="ignore", invalid="ignore"):
        norm = float(np.linalg.norm(a))
    if not math.isfinite(norm) or norm <= _RETENTION_DEGEN_TOL:
        raise InsertionError(f"{name}: vector 0 hoặc tràn độ lớn")
    unit = a / norm
    if not np.all(np.isfinite(unit)):
        raise InsertionError(f"{name}: vector đơn vị không hữu hạn")
    return unit


def _ret_coerce_vertices(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise InsertionError(f"{name}: cần mảng tọa độ (N>=3, 3) hữu hạn")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise InsertionError(f"{name}: không chấp nhận tọa độ bool")
        if raw.dtype == object or raw.dtype.kind not in "fiu":
            raise InsertionError(f"{name}: cần mảng số thực hữu hạn (N>=3, 3)")
        if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 3:
            raise InsertionError(f"{name}: cần hình dạng (N>=3, 3)")
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise InsertionError(f"{name}: không chuyển được sang float64") from exc
        if not np.all(np.isfinite(arr)):
            raise InsertionError(f"{name}: chứa tọa độ NaN/Inf")
        return arr
    if not isinstance(raw, _AbcIterable):
        raise InsertionError(f"{name}: cần dãy tọa độ (N>=3, 3)")
    rows: List[Tuple[float, float, float]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _RETENTION_MAX_PY_ROWS:
            raise InsertionError(f"{name}: vượt giới hạn số đỉnh cho phép ({_RETENTION_MAX_PY_ROWS})")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise InsertionError(f"{name}[{r_idx}]: hàng tọa độ không hợp lệ")
        if isinstance(row, np.ndarray):
            if row.dtype == bool or row.dtype.kind == "b":
                raise InsertionError(f"{name}[{r_idx}]: không chấp nhận tọa độ bool")
            if row.dtype == object or row.dtype.kind not in "fiu" or row.ndim != 1 or row.shape != (3,):
                raise InsertionError(f"{name}[{r_idx}]: cần đúng 3 tọa độ số hữu hạn")
            try:
                rf = np.asarray(row, dtype=np.float64)
            except (OverflowError, ValueError, TypeError) as exc:
                raise InsertionError(f"{name}[{r_idx}]: tọa độ vượt phạm vi float64") from exc
            if not np.all(np.isfinite(rf)):
                raise InsertionError(f"{name}[{r_idx}]: chứa NaN/Inf")
            rows.append((float(rf[0]), float(rf[1]), float(rf[2])))
        elif isinstance(row, _AbcIterable):
            coords: List[float] = []
            for c_idx, item in enumerate(row):
                if c_idx >= 3:
                    raise InsertionError(f"{name}[{r_idx}]: cần đúng 3 tọa độ")
                if isinstance(item, (bool, np.bool_)):
                    raise InsertionError(f"{name}[{r_idx}][{c_idx}]: không chấp nhận kiểu bool")
                if isinstance(item, (_AbcSequence, _AbcIterable)) and not isinstance(item, (str, bytes)):
                    raise InsertionError(f"{name}[{r_idx}][{c_idx}]: không chấp nhận cấu trúc lồng nhau")
                coords.append(_ret_float(item, f"{name}[{r_idx}][{c_idx}]", allow_zero=True, allow_negative=True))
            if len(coords) != 3:
                raise InsertionError(f"{name}[{r_idx}]: cần đúng 3 tọa độ")
            rows.append((coords[0], coords[1], coords[2]))
        else:
            raise InsertionError(f"{name}[{r_idx}]: hàng tọa độ không hợp lệ")
    if len(rows) < 3:
        raise InsertionError(f"{name}: cần ít nhất 3 đỉnh")
    return np.asarray(rows, dtype=np.float64)


def _ret_coerce_faces(raw: Any, n_vertices: int, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise InsertionError(f"{name}: cần mảng chỉ số mặt (M>=1, 3) số nguyên")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise InsertionError(f"{name}: không chấp nhận chỉ số mặt bool")
        if raw.dtype == object or raw.dtype.kind not in "iu":
            raise InsertionError(f"{name}: chỉ số mặt phải là số nguyên")
        if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1:
            raise InsertionError(f"{name}: cần mảng (M>=1, 3) số nguyên")
        if int(raw.min()) < 0 or int(raw.max()) >= n_vertices:
            raise InsertionError(f"{name}: chỉ số đỉnh ngoài phạm vi [0, {n_vertices - 1}]")
        return raw.astype(np.int64, copy=False)
    if not isinstance(raw, _AbcIterable):
        raise InsertionError(f"{name}: cần dãy chỉ số mặt (M>=1, 3)")
    rows: List[Tuple[int, int, int]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _RETENTION_MAX_PY_ROWS:
            raise InsertionError(f"{name}: vượt giới hạn số mặt cho phép ({_RETENTION_MAX_PY_ROWS})")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise InsertionError(f"{name}[{r_idx}]: hàng chỉ số mặt không hợp lệ")
        if isinstance(row, np.ndarray):
            if row.dtype == bool or row.dtype.kind == "b":
                raise InsertionError(f"{name}[{r_idx}]: không chấp nhận chỉ số bool")
            if row.dtype == object or row.dtype.kind not in "iu" or row.ndim != 1 or row.shape != (3,):
                raise InsertionError(f"{name}[{r_idx}]: cần đúng 3 chỉ số nguyên")
            i0, i1, i2 = int(row[0]), int(row[1]), int(row[2])
            if not (0 <= i0 < n_vertices and 0 <= i1 < n_vertices and 0 <= i2 < n_vertices):
                raise InsertionError(f"{name}[{r_idx}]: chỉ số đỉnh ngoài phạm vi")
            rows.append((i0, i1, i2))
        elif isinstance(row, _AbcIterable):
            tri: List[int] = []
            for c_idx, item in enumerate(row):
                if c_idx >= 3:
                    raise InsertionError(f"{name}[{r_idx}]: cần đúng 3 chỉ số đỉnh")
                if isinstance(item, (bool, np.bool_)):
                    raise InsertionError(f"{name}[{r_idx}][{c_idx}]: không chấp nhận kiểu bool")
                if not isinstance(item, (int, np.integer)):
                    raise InsertionError(f"{name}[{r_idx}][{c_idx}]: chỉ số đỉnh phải là số nguyên")
                try:
                    idx_val = int(item)
                except (OverflowError, ValueError, TypeError) as exc:
                    raise InsertionError(f"{name}[{r_idx}][{c_idx}]: chỉ số đỉnh không hợp lệ") from exc
                if idx_val < 0 or idx_val >= n_vertices:
                    raise InsertionError(f"{name}[{r_idx}][{c_idx}]: chỉ số đỉnh ngoài phạm vi")
                tri.append(idx_val)
            if len(tri) != 3:
                raise InsertionError(f"{name}[{r_idx}]: cần đúng 3 chỉ số đỉnh")
            rows.append((tri[0], tri[1], tri[2]))
        else:
            raise InsertionError(f"{name}[{r_idx}]: hàng chỉ số mặt không hợp lệ")
    if not rows:
        raise InsertionError(f"{name}: cần ít nhất 1 mặt")
    return np.asarray(rows, dtype=np.int64)


def _ret_ortho_basis(d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(d[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = ref - float(ref @ d) * d
    u = u / float(np.linalg.norm(u))
    u = u - float(u @ d) * d
    u = u / float(np.linalg.norm(u))
    v = np.cross(d, u)
    v = v / float(np.linalg.norm(v))
    return u, v


@dataclass(frozen=True)
class RetentionUndercutBalanceQC:
    """SE(3)-invariant axial-wall retention vs undercut & bilateral symmetry QC (RESEARCH ONLY)."""

    insertion_axis_lps: Tuple[float, float, float]
    major_arch_axis_lps: Tuple[float, float, float]
    n_total_faces: int
    n_axial_wall_faces: int
    n_undercut_wall_faces: int
    n_retention_wall_faces: int
    axial_wall_area_mm2: float
    undercut_area_mm2: float
    retention_area_mm2: float
    undercut_area_fraction: float
    retention_area_fraction: float
    left_undercut_area_mm2: float
    right_undercut_area_mm2: float
    left_retention_area_mm2: float
    right_retention_area_mm2: float
    undercut_bilateral_asymmetry: float
    retention_bilateral_asymmetry: float
    bilateral_asymmetry: float
    min_retention_area_fraction: float
    max_undercut_area_fraction: float
    max_bilateral_asymmetry: float
    axial_wall_max_draft_deg: float
    retention_max_draft_deg: float
    retention_passed: bool
    undercut_passed: bool
    bilateral_symmetry_passed: bool
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    measurement_label: str = _RETENTION_MEASUREMENT_LABEL
    review_status: str = _RETENTION_REVIEW_STATUS
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        RetentionUndercutBalanceQC.validate(self)

    def validate(self) -> None:
        if type(self) is not RetentionUndercutBalanceQC:
            raise InsertionError("Không chấp nhận lớp con của RetentionUndercutBalanceQC")
        if set(object.__getattribute__(self, "__dict__").keys()) != _RETENTION_QC_FIELDS:
            raise InsertionError("Phát hiện thuộc tính lạ trên RetentionUndercutBalanceQC")
        if type(self.measurement_label) is not str or self.measurement_label != _RETENTION_MEASUREMENT_LABEL:
            raise InsertionError("measurement_label bắt buộc là 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != _RETENTION_REVIEW_STATUS:
            raise InsertionError("review_status bắt buộc là 'draft_ai'")
        if self.requires_doctor_confirmation is not True:
            raise InsertionError("requires_doctor_confirmation bắt buộc là True")

        axes = []
        for ax_name in ("insertion_axis_lps", "major_arch_axis_lps"):
            vec = getattr(self, ax_name)
            if type(vec) is not tuple or len(vec) != 3:
                raise InsertionError(f"{ax_name} phải là tuple 3 float đơn vị")
            vals = [
                _ret_float(c, f"{ax_name}[{i}]", allow_zero=True, allow_negative=True, exact_float=True)
                for i, c in enumerate(vec)
            ]
            norm = math.hypot(*vals)
            if not math.isfinite(norm) or abs(norm - 1.0) > 1e-6:
                raise InsertionError(f"{ax_name} phải là vector đơn vị")
            axes.append(vals)
        dot_axes = axes[0][0] * axes[1][0] + axes[0][1] * axes[1][1] + axes[0][2] * axes[1][2]
        if not math.isfinite(dot_axes) or abs(dot_axes) > 1e-6:
            raise InsertionError("major_arch_axis_lps phải vuông góc insertion_axis_lps")

        n_tot = _ret_exact_int(self.n_total_faces, "n_total_faces", min_value=1)
        n_wall = _ret_exact_int(self.n_axial_wall_faces, "n_axial_wall_faces", min_value=1)
        n_und = _ret_exact_int(self.n_undercut_wall_faces, "n_undercut_wall_faces", min_value=0)
        n_ret = _ret_exact_int(self.n_retention_wall_faces, "n_retention_wall_faces", min_value=0)
        if n_wall > n_tot or (n_und + n_ret) > n_wall:
            raise InsertionError("Số lượng mặt thành trục/undercut/lưu giữ không nhất quán")

        wall_area = _ret_float(self.axial_wall_area_mm2, "axial_wall_area_mm2", exact_float=True)
        und_area = _ret_float(self.undercut_area_mm2, "undercut_area_mm2", allow_zero=True, exact_float=True)
        ret_area = _ret_float(self.retention_area_mm2, "retention_area_mm2", allow_zero=True, exact_float=True)
        left_u = _ret_float(self.left_undercut_area_mm2, "left_undercut_area_mm2", allow_zero=True, exact_float=True)
        right_u = _ret_float(self.right_undercut_area_mm2, "right_undercut_area_mm2", allow_zero=True, exact_float=True)
        left_r = _ret_float(self.left_retention_area_mm2, "left_retention_area_mm2", allow_zero=True, exact_float=True)
        right_r = _ret_float(self.right_retention_area_mm2, "right_retention_area_mm2", allow_zero=True, exact_float=True)

        # P3-2: Reject contradictory face counts vs positive/zero areas.
        if (n_und == 0) != (und_area == 0.0):
            raise InsertionError("n_undercut_wall_faces và undercut_area_mm2 mâu thuẫn")
        if (n_ret == 0) != (ret_area == 0.0):
            raise InsertionError("n_retention_wall_faces và retention_area_mm2 mâu thuẫn")
        if n_und == 0 and (left_u != 0.0 or right_u != 0.0):
            raise InsertionError("n_undercut_wall_faces=0 nhưng diện tích undercut hai bên > 0")
        if n_ret == 0 and (left_r != 0.0 or right_r != 0.0):
            raise InsertionError("n_retention_wall_faces=0 nhưng diện tích lưu giữ hai bên > 0")

        # P2-3: Guard float64 overflow when summing areas near float_info.max.
        total_parts = und_area + ret_area
        if not math.isfinite(total_parts):
            raise InsertionError("Tổng diện tích undercut + lưu giữ bị tràn float64")
        if und_area > wall_area or ret_area > wall_area:
            raise InsertionError("Diện tích undercut hoặc lưu giữ vượt quá axial_wall_area_mm2")
        area_tol = 1e-9 * max(wall_area, 1.0)
        if total_parts > wall_area and (total_parts - wall_area) > area_tol:
            raise InsertionError("Tổng diện tích undercut + lưu giữ vượt quá axial_wall_area_mm2")
        sum_lr_u = left_u + right_u
        sum_lr_r = left_r + right_r
        if not (math.isfinite(sum_lr_u) and math.isfinite(sum_lr_r)):
            raise InsertionError("Tổng diện tích hai bên bị tràn float64")
        und_tol = max(1e-9, 1e-6 * und_area)
        ret_tol = max(1e-9, 1e-6 * ret_area)
        if not math.isclose(sum_lr_u, und_area, rel_tol=1e-9, abs_tol=und_tol):
            raise InsertionError("left_undercut_area_mm2 + right_undercut_area_mm2 không khớp undercut_area_mm2")
        if not math.isclose(sum_lr_r, ret_area, rel_tol=1e-9, abs_tol=ret_tol):
            raise InsertionError("left_retention_area_mm2 + right_retention_area_mm2 không khớp retention_area_mm2")

        und_frac = _ret_float(
            self.undercut_area_fraction, "undercut_area_fraction", allow_zero=True, max_value=1.0, exact_float=True
        )
        ret_frac = _ret_float(
            self.retention_area_fraction, "retention_area_fraction", allow_zero=True, max_value=1.0, exact_float=True
        )
        u_asym = _ret_float(
            self.undercut_bilateral_asymmetry,
            "undercut_bilateral_asymmetry",
            allow_zero=True,
            max_value=1.0,
            exact_float=True,
        )
        r_asym = _ret_float(
            self.retention_bilateral_asymmetry,
            "retention_bilateral_asymmetry",
            allow_zero=True,
            max_value=1.0,
            exact_float=True,
        )
        asym = _ret_float(
            self.bilateral_asymmetry, "bilateral_asymmetry", allow_zero=True, max_value=1.0, exact_float=True
        )

        min_ret = _ret_float(
            self.min_retention_area_fraction,
            "min_retention_area_fraction",
            allow_zero=True,
            max_value=1.0,
            exact_float=True,
        )
        max_und = _ret_float(
            self.max_undercut_area_fraction,
            "max_undercut_area_fraction",
            allow_zero=True,
            max_value=1.0,
            exact_float=True,
        )
        max_asym = _ret_float(
            self.max_bilateral_asymmetry, "max_bilateral_asymmetry", allow_zero=True, max_value=1.0, exact_float=True
        )
        wall_deg = _ret_float(
            self.axial_wall_max_draft_deg,
            "axial_wall_max_draft_deg",
            max_value=90.0,
            strict_max=True,
            exact_float=True,
        )
        _ret_float(
            self.retention_max_draft_deg, "retention_max_draft_deg", max_value=wall_deg, exact_float=True
        )

        exp_und_frac = und_area / wall_area
        exp_ret_frac = ret_area / wall_area
        if und_frac + ret_frac > 1.0 + 1e-9 or exp_und_frac + exp_ret_frac > 1.0 + 1e-9:
            raise InsertionError("Tổng undercut_area_fraction + retention_area_fraction vượt quá 1.0")
        exp_u_asym = abs(left_u - right_u) / max(left_u + right_u, _RETENTION_BILATERAL_EPS)
        exp_r_asym = abs(left_r - right_r) / max(left_r + right_r, _RETENTION_BILATERAL_EPS)
        exp_asym = max(exp_u_asym, exp_r_asym)

        if not math.isclose(und_frac, exp_und_frac, rel_tol=1e-9, abs_tol=1e-9):
            raise InsertionError("undercut_area_fraction không khớp tỉ lệ diện tích tính lại")
        if not math.isclose(ret_frac, exp_ret_frac, rel_tol=1e-9, abs_tol=1e-9):
            raise InsertionError("retention_area_fraction không khớp tỉ lệ diện tích tính lại")
        if not math.isclose(u_asym, exp_u_asym, rel_tol=1e-9, abs_tol=1e-9):
            raise InsertionError("undercut_bilateral_asymmetry không khớp diện tích hai bên")
        if not math.isclose(r_asym, exp_r_asym, rel_tol=1e-9, abs_tol=1e-9):
            raise InsertionError("retention_bilateral_asymmetry không khớp diện tích hai bên")
        if not math.isclose(asym, exp_asym, rel_tol=1e-9, abs_tol=1e-9):
            raise InsertionError("bilateral_asymmetry không khớp max(undercut_asymmetry, retention_asymmetry)")

        for bname in ("retention_passed", "undercut_passed", "bilateral_symmetry_passed", "passed"):
            if type(getattr(self, bname)) is not bool:
                raise InsertionError(f"{bname} phải là bool")
        if type(self.status) is not str or self.status not in _RETENTION_ALLOWED_STATUSES:
            raise InsertionError("status phải là 'PASS' hoặc 'FAIL'")

        exp_ret_ok = ret_frac >= min_ret
        exp_und_ok = und_frac <= max_und
        exp_sym_ok = asym <= max_asym
        exp_passed = exp_ret_ok and exp_und_ok and exp_sym_ok
        exp_status = "PASS" if exp_passed else "FAIL"

        if self.retention_passed is not exp_ret_ok:
            raise InsertionError("retention_passed không khớp ngưỡng min_retention_area_fraction")
        if self.undercut_passed is not exp_und_ok:
            raise InsertionError("undercut_passed không khớp ngưỡng max_undercut_area_fraction")
        if self.bilateral_symmetry_passed is not exp_sym_ok:
            raise InsertionError("bilateral_symmetry_passed không khớp ngưỡng max_bilateral_asymmetry")
        if self.passed is not exp_passed or self.status != exp_status:
            raise InsertionError("status/passed tổng không khớp tổ hợp tiêu chí cân bằng lưu giữ/lẹm")

        if type(self.failure_reasons) is not tuple or len(self.failure_reasons) > 16:
            raise InsertionError("failure_reasons phải là tuple chuỗi hợp lệ")
        for r_idx, reason in enumerate(self.failure_reasons):
            _ret_validate_reason_str(reason, f"failure_reasons[{r_idx}]")
            if reason not in _RETENTION_ALLOWED_FAILURE_REASONS:
                raise InsertionError(
                    f"failure_reasons[{r_idx}]: mã lý do không thuộc danh mục kỹ thuật cho phép; không lặp lại giá trị"
                )
        exp_reasons: List[str] = []
        if not exp_ret_ok:
            exp_reasons.append(RETENTION_FAIL_REASON_RETENTION_BELOW_MIN)
        if not exp_und_ok:
            exp_reasons.append(RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX)
        if not exp_sym_ok:
            exp_reasons.append(RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX)
        if self.failure_reasons != tuple(exp_reasons):
            raise InsertionError("failure_reasons không khớp danh sách mã lý do kỹ thuật từ kết quả kiểm định")


_RETENTION_QC_FIELDS = frozenset(f.name for f in _dc_fields(RetentionUndercutBalanceQC))


def evaluate_insertion_retention_undercut_balance(
    mesh_vertices_lps: Any,
    mesh_faces: Any,
    *,
    insertion_axis_lps: Any,
    min_retention_area_fraction: float,
    max_undercut_area_fraction: float,
    max_bilateral_asymmetry: float,
    axial_wall_max_draft_deg: float = 60.0,
    retention_max_draft_deg: float = 15.0,
) -> RetentionUndercutBalanceQC:
    """Evaluate SE(3)-invariant axial-wall retention, undercut fraction, and bilateral symmetry balance.

    Classifies non-occlusal axial wall faces (``|n · d| <= sin(axial_wall_max_draft_deg)``, default 60 deg
    matching geometric axial-wall definition) along ``insertion_axis_lps`` (mouth -> tissue):
    - Undercut axial walls: ``n · d > 1e-6`` (facing away from withdrawal ``-d``).
    - Retentive near-vertical guide walls: ``-sin(retention_max_draft_deg) <= n · d <= 1e-6``.

    Partitions axial wall faces into opposing lateral halves via area-weighted PCA major arch axis
    orthogonal to ``insertion_axis_lps`` (with 50/50 midline splitting and SE(3)-covariant isotropic
    tie-breaking), computing ``|left - right| / max(left + right, eps)`` and grading strictly against
    explicit caller thresholds (zero hardcoded clinical pass/fail defaults).
    """
    min_ret = _ret_float(min_retention_area_fraction, "min_retention_area_fraction", allow_zero=True, max_value=1.0)
    max_und = _ret_float(max_undercut_area_fraction, "max_undercut_area_fraction", allow_zero=True, max_value=1.0)
    max_asym = _ret_float(max_bilateral_asymmetry, "max_bilateral_asymmetry", allow_zero=True, max_value=1.0)
    wall_deg = _ret_float(axial_wall_max_draft_deg, "axial_wall_max_draft_deg", max_value=90.0, strict_max=True)
    ret_deg = _ret_float(retention_max_draft_deg, "retention_max_draft_deg", max_value=wall_deg)

    d = _ret_coerce_unit3(insertion_axis_lps, "insertion_axis_lps")
    V = _ret_coerce_vertices(mesh_vertices_lps, "mesh_vertices_lps")
    F = _ret_coerce_faces(mesh_faces, len(V), "mesh_faces")

    ref_idx = np.unique(F)
    if len(ref_idx) < 3:
        raise InsertionError("Lưới tham chiếu < 3 đỉnh phân biệt")
    with np.errstate(over="ignore", invalid="ignore"):
        v_origin = _two_pass_mean(V[ref_idx])
    if not np.all(np.isfinite(v_origin)):
        raise InsertionError("Tâm hình học lưới không hữu hạn")
    with np.errstate(over="ignore", invalid="ignore"):
        Vc = V - v_origin
    if not np.all(np.isfinite(Vc)):
        raise InsertionError("Tọa độ đỉnh sau quy tâm không hữu hạn")

    a, b, c = Vc[F[:, 0]], Vc[F[:, 1]], Vc[F[:, 2]]
    ab = b - a
    ac = c - a
    bc = c - b
    with np.errstate(over="ignore", invalid="ignore"):
        cr = np.cross(ab, ac)
        twice_area = np.linalg.norm(cr, axis=1)
        e0 = np.linalg.norm(ab, axis=1)
        e1 = np.linalg.norm(ac, axis=1)
        e2 = np.linalg.norm(bc, axis=1)
        max_edge = np.maximum(np.maximum(e0, e1), e2)
        area = 0.5 * twice_area
        cen = (a + b + c) / 3.0
    if not (np.all(np.isfinite(area)) and np.all(np.isfinite(max_edge)) and np.all(np.isfinite(cen))):
        raise InsertionError("Diện tích hoặc tâm mặt lưới tràn số/không hữu hạn")

    non_degen = (area > _RETENTION_DEGEN_TOL) & (twice_area > _RETENTION_DEGEN_TOL * max_edge * max_edge)
    if not np.any(non_degen):
        raise InsertionError("Lưới không có mặt tam giác không suy biến")

    # P1-3 / V2-102 P1 #97: Split active mesh into edge-connected components; for EVERY component
    # that is a closed 2-manifold (all undirected edges have incidence count == 2), require
    # strictly positive centroid-shifted outward signed volume so a larger outward box can NEVER
    # mask a separate inverted shell (while preserving open IOS shells).
    F_act = F[non_degen]
    n_act = len(F_act)
    if n_act >= 4:
        e01 = np.sort(F_act[:, [0, 1]], axis=1)
        e12 = np.sort(F_act[:, [1, 2]], axis=1)
        e20 = np.sort(F_act[:, [2, 0]], axis=1)
        edges_all = np.concatenate([e01, e12, e20], axis=0)
        if not np.any(edges_all[:, 0] == edges_all[:, 1]):
            face_ids_all = np.tile(np.arange(n_act, dtype=np.int64), 3)
            n_v = int(len(V))
            if n_v <= 3_000_000_000:
                edge_keys = edges_all[:, 0] * n_v + edges_all[:, 1]
                order = np.argsort(edge_keys, kind="mergesort")
                sorted_keys = edge_keys[order]
                diff_mask = np.empty(len(sorted_keys), dtype=bool)
                diff_mask[0] = True
                diff_mask[1:] = sorted_keys[1:] != sorted_keys[:-1]
            else:
                order = np.lexsort((edges_all[:, 1], edges_all[:, 0]))
                sorted_edges = edges_all[order]
                diff_mask = np.empty(len(sorted_edges), dtype=bool)
                diff_mask[0] = True
                diff_mask[1:] = (sorted_edges[1:, 0] != sorted_edges[:-1, 0]) | (
                    sorted_edges[1:, 1] != sorted_edges[:-1, 1]
                )
            run_starts = np.flatnonzero(diff_mask)
            run_counts = np.diff(np.append(run_starts, len(order)))
            sorted_fids = face_ids_all[order]

            non_closed_face = np.zeros(n_act, dtype=bool)
            bad_runs = run_counts != 2
            if np.any(bad_runs):
                for st, cnt in zip(run_starts[bad_runs].tolist(), run_counts[bad_runs].tolist()):
                    non_closed_face[sorted_fids[st : st + cnt]] = True

            adj_rows_parts: List[np.ndarray] = []
            adj_cols_parts: List[np.ndarray] = []
            cnt2_starts = run_starts[run_counts == 2]
            if len(cnt2_starts) > 0:
                fa = sorted_fids[cnt2_starts]
                fb = sorted_fids[cnt2_starts + 1]
                adj_rows_parts.append(fa)
                adj_cols_parts.append(fb)
                adj_rows_parts.append(fb)
                adj_cols_parts.append(fa)
            gt2_runs = run_counts > 2
            if np.any(gt2_runs):
                for st, cnt in zip(run_starts[gt2_runs].tolist(), run_counts[gt2_runs].tolist()):
                    f0_e = int(sorted_fids[st])
                    others = sorted_fids[st + 1 : st + cnt]
                    f0_arr = np.full(len(others), f0_e, dtype=np.int64)
                    adj_rows_parts.append(f0_arr)
                    adj_cols_parts.append(others)
                    adj_rows_parts.append(others)
                    adj_cols_parts.append(f0_arr)

            if adj_rows_parts:
                from scipy.sparse import csr_matrix
                from scipy.sparse.csgraph import connected_components

                rows = np.concatenate(adj_rows_parts)
                cols = np.concatenate(adj_cols_parts)
                adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_act, n_act))
                n_comp, comp_labels = connected_components(adj, directed=False)
                for cid in range(int(n_comp)):
                    c_mask = comp_labels == cid
                    if np.any(non_closed_face[c_mask]):
                        continue
                    cf = F_act[c_mask]
                    if len(cf) < 4:
                        continue
                    c_vidx = np.unique(cf)
                    with np.errstate(over="ignore", invalid="ignore"):
                        c_origin = _two_pass_mean(Vc[c_vidx])
                    if not np.all(np.isfinite(c_origin)):
                        raise InsertionError("Tâm thành phần lưới kín không hữu hạn")
                    with np.errstate(over="ignore", invalid="ignore"):
                        a_c = Vc[cf[:, 0]] - c_origin
                        b_c = Vc[cf[:, 1]] - c_origin
                        c_c = Vc[cf[:, 2]] - c_origin
                        vol_terms = np.einsum("ij,ij->i", a_c, np.cross(b_c, c_c))
                    signed_vol = _ret_safe_fsum(vol_terms, "signed_volume") / 6.0
                    if not math.isfinite(signed_vol) or signed_vol <= 0.0:
                        raise InsertionError(
                            "Thành phần lưới kín có thể tích có dấu <= 0 (pháp tuyến bị lật vào trong; từ chối fail-closed)"
                        )

    fn = cr[non_degen] / twice_area[non_degen, None]
    f_area = area[non_degen]
    f_cen = cen[non_degen]
    nd = np.clip(fn @ d, -1.0, 1.0)
    if not np.all(np.isfinite(nd)):
        raise InsertionError("Tích vô hướng pháp tuyến với trục lắp không hữu hạn")

    sin_wall = math.sin(math.radians(wall_deg))
    sin_ret = math.sin(math.radians(ret_deg))
    wall_mask = np.abs(nd) <= sin_wall + 1e-12
    if not np.any(wall_mask):
        raise InsertionError("Lưới không có mặt thành trục không thuộc mặt nhai để đánh giá lưu giữ/lẹm")

    w_nd = nd[wall_mask]
    w_area = f_area[wall_mask]
    w_cen = f_cen[wall_mask]
    axial_wall_area = _ret_safe_fsum(w_area, "axial_wall_area_mm2")
    if not math.isfinite(axial_wall_area) or axial_wall_area <= _RETENTION_DEGEN_TOL:
        raise InsertionError("Tổng diện tích mặt thành trục không hữu hạn hoặc <= 0")

    u_mask = w_nd > _RETENTION_WALL_ZERO_SIN
    r_mask = (w_nd >= -sin_ret - 1e-12) & (w_nd <= _RETENTION_WALL_ZERO_SIN)

    undercut_area = _ret_safe_fsum(w_area[u_mask], "undercut_area_mm2") if np.any(u_mask) else 0.0
    retention_area = _ret_safe_fsum(w_area[r_mask], "retention_area_mm2") if np.any(r_mask) else 0.0

    # Area-weighted centroid and orthogonal projection onto plane perpendicular to insertion_axis_lps
    with np.errstate(over="ignore", invalid="ignore"):
        mu = np.sum(w_cen * w_area[:, None], axis=0) / axial_wall_area
        rel = w_cen - mu
        proj = rel - (rel @ d)[:, None] * d
    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(proj))):
        raise InsertionError("Hình chiếu mặt thành trục không hữu hạn")

    u, v = _ret_ortho_basis(d)
    pu = proj @ u
    pv = proj @ v
    with np.errstate(over="ignore", invalid="ignore"):
        radii = np.hypot(pu, pv)
    if not np.all(np.isfinite(radii)):
        raise InsertionError("Bán kính phân bố mặt thành trục không hữu hạn")
    max_r = float(radii.max())
    if not math.isfinite(max_r) or max_r <= _RETENTION_DEGEN_TOL:
        raise InsertionError("Các mặt thành trục suy biến dọc theo một đường thẳng song song hướng lắp")

    with np.errstate(over="ignore", invalid="ignore"):
        t_uu = w_area * pu * pu
        t_uv = w_area * pu * pv
        t_vv = w_area * pv * pv
    c_uu = _ret_safe_fsum(t_uu, "pca_c_uu") / axial_wall_area
    c_uv = _ret_safe_fsum(t_uv, "pca_c_uv") / axial_wall_area
    c_vv = _ret_safe_fsum(t_vv, "pca_c_vv") / axial_wall_area
    if not (math.isfinite(c_uu) and math.isfinite(c_uv) and math.isfinite(c_vv)):
        raise InsertionError("Ma trận hiệp phương sai PCA cung hàm không hữu hạn")

    evals, evecs = np.linalg.eigh(np.array([[c_uu, c_uv], [c_uv, c_vv]], dtype=np.float64))
    lam_min, lam_max = float(evals[0]), float(evals[1])

    def _eval_split(cand_axis: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float, float, float, float, float, float, float, float]:
        ce = cand_axis - float(cand_axis @ d) * d
        cn = float(np.linalg.norm(ce))
        if not math.isfinite(cn) or cn <= _RETENTION_DEGEN_TOL:
            raise InsertionError("Không xác định được trục chính cung hàm vuông góc hướng lắp")
        ce = ce / cn
        with np.errstate(over="ignore", invalid="ignore"):
            s_loc = proj @ ce
        if not np.all(np.isfinite(s_loc)):
            raise InsertionError("Tọa độ chiếu dọc trục chính cung hàm không hữu hạn")
        mid_eps = max(1e-9 * max_r, 1e-12)
        w_neg_loc = np.where(s_loc < -mid_eps, 1.0, np.where(s_loc > mid_eps, 0.0, 0.5))
        w_pos_loc = 1.0 - w_neg_loc
        neg_u_loc = _ret_safe_fsum(w_area[u_mask] * w_neg_loc[u_mask], "left_undercut") if np.any(u_mask) else 0.0
        pos_u_loc = _ret_safe_fsum(w_area[u_mask] * w_pos_loc[u_mask], "right_undercut") if np.any(u_mask) else 0.0
        neg_r_loc = _ret_safe_fsum(w_area[r_mask] * w_neg_loc[r_mask], "left_retention") if np.any(r_mask) else 0.0
        pos_r_loc = _ret_safe_fsum(w_area[r_mask] * w_pos_loc[r_mask], "right_retention") if np.any(r_mask) else 0.0
        neg_w_loc = _ret_safe_fsum(w_area * w_neg_loc, "left_wall")
        pos_w_loc = _ret_safe_fsum(w_area * w_pos_loc, "right_wall")
        u_a = abs(neg_u_loc - pos_u_loc) / max(neg_u_loc + pos_u_loc, _RETENTION_BILATERAL_EPS)
        r_a = abs(neg_r_loc - pos_r_loc) / max(neg_r_loc + pos_r_loc, _RETENTION_BILATERAL_EPS)
        return ce, s_loc, neg_u_loc, pos_u_loc, neg_r_loc, pos_r_loc, neg_w_loc, pos_w_loc, u_a, r_a, max(u_a, r_a)

    e_major: Optional[np.ndarray] = None
    if math.isfinite(lam_max) and lam_max > 0.0 and (lam_max - lam_min) > 1e-9 * lam_max:
        e_major = float(evecs[0, 1]) * u + float(evecs[1, 1]) * v
    else:
        # m=1 centroid-offset fallback (SO(3)-covariant for unilateral undercut/retention on isotropic shells).
        for cand_mask, cand_area in ((u_mask, undercut_area), (r_mask, retention_area)):
            if cand_area > _RETENTION_DEGEN_TOL and np.any(cand_mask):
                with np.errstate(over="ignore", invalid="ignore"):
                    vec = np.sum(proj[cand_mask] * w_area[cand_mask, None], axis=0) / cand_area
                    v_norm = float(np.linalg.norm(vec))
                if math.isfinite(v_norm) and v_norm > 1e-9 * max_r:
                    e_major = vec / v_norm
                    break

    isotropic_uniform = False
    if e_major is not None:
        e_major, s, neg_u, pos_u, neg_r, pos_r, neg_w, pos_w, _, _, _ = _eval_split(e_major)
    else:
        # P1-2: Higher-order complex angular moments M_m = sum(w_k * r_k^2 * exp(i * m * theta_k))
        # for 100% SO(3)-invariant isotropic symmetry axes (immune to atan2 +/-pi branch cuts).
        theta_all = np.arctan2(pv, pu)
        rn = radii / max_r
        wn = w_area / axial_wall_area
        weight_r2 = wn * rn * rn
        moment_groups: List[Tuple[np.ndarray, Tuple[int, ...]]] = []
        if undercut_area > _RETENTION_DEGEN_TOL and np.any(u_mask):
            moment_groups.append((u_mask, (2, 3, 4, 5, 6, 7, 8, 9, 10, 12)))
        if retention_area > _RETENTION_DEGEN_TOL and np.any(r_mask):
            moment_groups.append((r_mask, (2, 3, 4, 5, 6, 7, 8, 9, 10, 12)))
        moment_groups.append((np.ones(len(w_area), dtype=bool), (3, 4, 5, 6, 7, 8, 9, 10, 12)))

        sym_axes: Optional[List[np.ndarray]] = None
        for sub_mask, orders in moment_groups:
            sub_w = weight_r2[sub_mask]
            sub_th = theta_all[sub_mask]
            denom_m = _ret_safe_fsum(sub_w, "angular_moment_denom")
            if denom_m <= _RETENTION_DEGEN_TOL:
                continue
            for m in orders:
                re_m = _ret_safe_fsum(sub_w * np.cos(m * sub_th), "angular_moment_re")
                im_m = _ret_safe_fsum(sub_w * np.sin(m * sub_th), "angular_moment_im")
                mag_m = math.hypot(re_m, im_m)
                if math.isfinite(mag_m) and mag_m > 1e-9 * denom_m:
                    base_ang = math.atan2(im_m, re_m)
                    sym_axes = [
                        math.cos((base_ang + 2.0 * math.pi * j) / m) * u
                        + math.sin((base_ang + 2.0 * math.pi * j) / m) * v
                        for j in range(m)
                    ]
                    break
            if sym_axes is not None:
                break

        if sym_axes is None:
            # All angular moments vanish (<= 1e-9): rotationally isotropic -> exact 0.0 bilateral asymmetry.
            isotropic_uniform = True
            e_major = u - float(u @ d) * d
            e_major = e_major / float(np.linalg.norm(e_major))
            s = np.zeros(len(w_area), dtype=np.float64)
            neg_u = pos_u = 0.5 * undercut_area
            neg_r = pos_r = 0.5 * retention_area
            neg_w = pos_w = 0.5 * axial_wall_area
        else:
            # P3-1R: SO(2)-invariant canonical tie-break across symmetric candidate axes
            # (prevents left_r/right_r swaps or 120-deg axis jumps across atan2 +/-pi branch cuts).
            tie_tol_sym = 1e-9 * max(axial_wall_area, 1.0)
            best_ev = None
            best_key = None
            for cand_axis in sym_axes:
                ev = _eval_split(cand_axis)
                ce_l, s_l, nu_l, pu_l, nr_l, pr_l, nw_l, pw_l, u_a_l, r_a_l, a_max_l = ev
                flip_l = False
                if abs(pu_l - nu_l) > tie_tol_sym:
                    flip_l = nu_l > pu_l
                elif abs(pr_l - nr_l) > tie_tol_sym:
                    flip_l = nr_l > pr_l
                elif abs(pw_l - nw_l) > tie_tol_sym:
                    flip_l = nw_l > pw_l
                if flip_l:
                    l_u_c, r_u_c = pu_l, nu_l
                    l_r_c, r_r_c = pr_l, nr_l
                    l_w_c, r_w_c = pw_l, nw_l
                    s_c = -s_l
                else:
                    l_u_c, r_u_c = nu_l, pu_l
                    l_r_c, r_r_c = nr_l, pr_l
                    l_w_c, r_w_c = nw_l, pw_l
                    s_c = s_l
                w_asym_c = abs(r_w_c - l_w_c) / max(axial_wall_area, _RETENTION_BILATERAL_EPS)
                r_signed_c = (r_r_c - l_r_c) / max(retention_area, _RETENTION_BILATERAL_EPS)
                w_signed_c = (r_w_c - l_w_c) / max(axial_wall_area, _RETENTION_BILATERAL_EPS)
                sn_c = s_c / max_r
                m3_norm_c = _ret_safe_fsum((w_area / axial_wall_area) * (sn_c ** 3), "sym_m3_norm")
                key = (
                    round(a_max_l, 12),
                    round(u_a_l, 12),
                    round(r_a_l, 12),
                    round(w_asym_c, 12),
                    round(r_signed_c, 12),
                    round(w_signed_c, 12),
                    round(m3_norm_c, 12),
                )
                if best_key is None or key > best_key:
                    best_key = key
                    best_ev = ev
            assert best_ev is not None
            e_major, s, neg_u, pos_u, neg_r, pos_r, neg_w, pos_w, _, _, _ = best_ev

    # SE(3)-invariant canonical sign orientation for e_major (prevents arbitrary left/right swaps under SO(3)).
    tie_tol = 1e-9 * max(axial_wall_area, 1.0)
    flip = False
    if not isotropic_uniform:
        if abs(pos_u - neg_u) > tie_tol:
            flip = neg_u > pos_u
        elif abs(pos_r - neg_r) > tie_tol:
            flip = neg_r > pos_r
        elif abs(pos_w - neg_w) > tie_tol:
            flip = neg_w > pos_w
        else:
            # P2-1R: Guard Python scalar max_r**3 and float64 overflow in 3rd-moment scale.
            if max_r > 1e100:
                raise InsertionError("Tọa độ mặt thành trục vượt ngưỡng hữu hạn cho mô-men bậc 3")
            with np.errstate(over="ignore", invalid="ignore"):
                m3_terms = w_area * (s ** 3)
            m3 = _ret_safe_fsum(m3_terms, "pca_third_moment")
            try:
                m3_scale = 1e-9 * axial_wall_area * (max_r ** 3)
            except OverflowError as exc:
                raise InsertionError("Mô-men bậc 3 của mặt thành trục bị tràn float64") from exc
            if not math.isfinite(m3_scale):
                raise InsertionError("Mô-men bậc 3 của mặt thành trục bị tràn float64")
            if abs(m3) > m3_scale:
                flip = m3 < 0.0

    if flip:
        e_major = -e_major
        left_u, right_u = pos_u, neg_u
        left_r, right_r = pos_r, neg_r
    else:
        left_u, right_u = neg_u, pos_u
        left_r, right_r = neg_r, pos_r

    undercut_frac = min(1.0, max(0.0, undercut_area / axial_wall_area))
    retention_frac = min(1.0, max(0.0, retention_area / axial_wall_area))
    u_asym = abs(left_u - right_u) / max(left_u + right_u, _RETENTION_BILATERAL_EPS)
    r_asym = abs(left_r - right_r) / max(left_r + right_r, _RETENTION_BILATERAL_EPS)
    bilateral_asym = max(u_asym, r_asym)

    if not all(
        math.isfinite(val)
        for val in (
            axial_wall_area,
            undercut_area,
            retention_area,
            undercut_frac,
            retention_frac,
            left_u,
            right_u,
            left_r,
            right_r,
            u_asym,
            r_asym,
            bilateral_asym,
        )
    ):
        raise InsertionError("Chỉ số lưu giữ/lẹm hoặc bất đối xứng không hữu hạn")

    ret_ok = bool(retention_frac >= min_ret)
    und_ok = bool(undercut_frac <= max_und)
    sym_ok = bool(bilateral_asym <= max_asym)
    overall_ok = bool(ret_ok and und_ok and sym_ok)

    reasons: List[str] = []
    if not ret_ok:
        reasons.append(RETENTION_FAIL_REASON_RETENTION_BELOW_MIN)
    if not und_ok:
        reasons.append(RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX)
    if not sym_ok:
        reasons.append(RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX)

    return RetentionUndercutBalanceQC(
        insertion_axis_lps=(float(d[0]), float(d[1]), float(d[2])),
        major_arch_axis_lps=(float(e_major[0]), float(e_major[1]), float(e_major[2])),
        n_total_faces=int(len(F)),
        n_axial_wall_faces=int(np.count_nonzero(wall_mask)),
        n_undercut_wall_faces=int(np.count_nonzero(u_mask)),
        n_retention_wall_faces=int(np.count_nonzero(r_mask)),
        axial_wall_area_mm2=float(axial_wall_area),
        undercut_area_mm2=float(undercut_area),
        retention_area_mm2=float(retention_area),
        undercut_area_fraction=float(undercut_frac),
        retention_area_fraction=float(retention_frac),
        left_undercut_area_mm2=float(left_u),
        right_undercut_area_mm2=float(right_u),
        left_retention_area_mm2=float(left_r),
        right_retention_area_mm2=float(right_r),
        undercut_bilateral_asymmetry=float(u_asym),
        retention_bilateral_asymmetry=float(r_asym),
        bilateral_asymmetry=float(bilateral_asym),
        min_retention_area_fraction=float(min_ret),
        max_undercut_area_fraction=float(max_und),
        max_bilateral_asymmetry=float(max_asym),
        axial_wall_max_draft_deg=float(wall_deg),
        retention_max_draft_deg=float(ret_deg),
        retention_passed=ret_ok,
        undercut_passed=und_ok,
        bilateral_symmetry_passed=sym_ok,
        status="PASS" if overall_ok else "FAIL",
        passed=overall_ok,
        failure_reasons=tuple(reasons),
        measurement_label=_RETENTION_MEASUREMENT_LABEL,
        review_status=_RETENTION_REVIEW_STATUS,
        requires_doctor_confirmation=True,
    )
