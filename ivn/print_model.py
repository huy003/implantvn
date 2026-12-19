"""Research print models in CBCT_LPS (mm).

Block out undercuts along the rim normal, extrude to a plane, then offset
the closed envelope by Euclidean distance. A single drain connects the
inner and outer sheets (one closed genus-zero boundary). This projection
is an estimate of the visible occlusal surface, unsuitable for fitting.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import heapq
import math
from numbers import Real
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import (
    connected_components as _csgraph_connected_components,
    dijkstra as _csgraph_dijkstra,
)
from scipy.spatial import cKDTree

from . import _bvh_native, frames, ios_close, mesh_offset, mesh_selfint as _mesh_selfint
from .mesh_decimate import decimate_quadric
from .mesh_ops import (
    MeshOpsError, TopologyReport, _check_mesh, fill_small_holes,
    mesh_topology_report, remove_small_components, taubin_smooth,
)
from .mesh_qc import MeshError
from .mesh_selfint import self_intersections

_DEFAULT_SELF_INTERSECTIONS = self_intersections


class PrintModelError(MeshError, ValueError):
    """Fail-closed validation or geometric error for print-model readiness QC."""


@dataclass(frozen=True)
class CleanMesh:
    vertices_lps: np.ndarray
    faces: np.ndarray
    topology: TopologyReport
    self_intersections: int
    status: str = field(default="ESTIMATED", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)


@dataclass(frozen=True)
class PrintModel(CleanMesh):
    wall_mm: float
    min_wall_mm: float
    spacing_mm: float
    drain_radius_mm: float
    removed_scan_faces: int = 0
    build_plate_normal_lps: Optional[Tuple[float, float, float]] = None
    base_plane_point_lps: Optional[Tuple[float, float, float]] = None
    drain_center_lps: Optional[Tuple[float, float, float]] = None
    readiness_qc: Optional["HollowPrintReadinessQC"] = None
    readiness_preset_source: Optional[str] = None


def _number(value, label, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value))
            or value < 0 or (not allow_zero and value == 0)):
        raise MeshError(f"{label} không hợp lệ")
    return float(value)


def _options(smooth_iterations, decimate_fraction):
    if (isinstance(smooth_iterations, bool) or not isinstance(smooth_iterations, (int, np.integer))
            or smooth_iterations < 0):
        raise MeshError("smooth_iterations phải là số nguyên không âm")
    if _number(decimate_fraction, "decimate_fraction", allow_zero=True) >= 1.:
        raise MeshError("decimate_fraction phải thuộc [0, 1)")


def _audit(v, f, hits):
    report = mesh_topology_report(v, f)
    if (not report.is_closed_manifold or report.n_zero_area_faces or report.n_duplicate_vertices
            or report.n_index_degenerate_faces or not np.isfinite(report.surface_area)
            or not np.isfinite(report.signed_volume) or report.signed_volume <= 0):
        raise MeshError("Lưới không kín đa tạp hoặc sai hướng")
    if hits:
        raise MeshError(f"Lưới tự giao ({hits} cặp)")
    return CleanMesh(v, f, report, hits)


def _clean_iso_field(phi):
    """Quantize dimensionless SDF above tri-tri coplanar roundoff and weld tolerance."""
    clean = np.round(np.asarray(phi, dtype=float), 4)
    near = np.abs(clean) < 5e-4
    if np.any(near):
        clean[near] = np.where(clean[near] < 0., -5e-4, 5e-4)
    return clean


def _finish(v, f, iterations, fraction, error, *, fixed=None, frame=None):
    before = mesh_topology_report(v, f)
    if not before.is_closed_manifold:
        raise MeshError("Cần lưới kín đa tạp sau khi vá lỗ")
    lps_checked = None
    if fraction:
        from scipy.spatial import cKDTree

        v0, f0 = v, f
        prot = np.zeros(len(v0), dtype=bool)
        if fixed is not None:
            prot[fixed] = True
        tree0 = None
        for _ in range(4):
            reduced = decimate_quadric(v0, f0, keep_fraction=1. - fraction, max_error_mm=error,
                                       protected_vertices=np.flatnonzero(prot), preserve_stl=True,
                                       pre_boolean_min_cosine=0.2)
            vc = frames.apply(frame, reduced.vertices) if frame is not None else reduced.vertices
            hits_c, _, pairs_c = _self_intersections_fast(vc, reduced.faces, check_patch=True, return_pairs=True)
            if not hits_c:
                v, f = reduced.vertices, reduced.faces
                lps_checked = vc
                break
            if tree0 is None:
                tree0 = cKDTree(v0)
            bad_pts = reduced.vertices[np.unique(reduced.faces[pairs_c])]
            _, nearest = tree0.query(bad_pts, k=min(8, len(v0)))
            nearest = np.unique(np.asarray(nearest).ravel())
            add = np.unique(f0[np.isin(f0, nearest).any(axis=1)])
            if prot[add].all():
                break
            prot[add] = True
        if fixed is not None:
            fixed = np.flatnonzero(v[:, 2] <= v[:, 2].min() + 1e-6)
    # Run Taubin smoothing in canonical local coordinates for SO(3)/SE(3)
    # equivariance, then audit and guard check_patch in final CBCT_LPS.
    source_local = v
    if iterations:
        from .guide_body import bsr_observed_taubin

        schedule = bsr_observed_taubin(2.)
        v = _taubin_smooth_foldover_safe(
            v, f, iterations=iterations, lam=schedule.lam,
            mu=schedule.mu, fixed_vertices=fixed,
        )
        for _ in range(4):
            hits, _, pairs = _self_intersections_fast(v, f, check_patch=True, return_pairs=True)
            if not hits:
                break
            ids = np.unique(f[pairs])
            if np.array_equal(v[ids], source_local[ids]):
                break
            v[ids] = source_local[ids]
        lps_checked = None
    if lps_checked is not None:
        v = lps_checked
        hits = 0
    else:
        source_lps = frames.apply(frame, source_local) if frame is not None else source_local
        if frame is not None:
            v = frames.apply(frame, v)
        if iterations:
            for _ in range(4):
                hits, _, pairs = _self_intersections_fast(v, f, check_patch=True, return_pairs=True)
                if not hits:
                    break
                ids = np.unique(f[pairs])
                if np.array_equal(v[ids], source_lps[ids]):
                    break
                v[ids] = source_lps[ids]
            else:
                hits = _self_intersections_fast(v, f, check_patch=True)[0]
        else:
            hits = _self_intersections_fast(v, f, check_patch=True)[0]
    mesh = _audit(v, f, hits)
    after = mesh.topology
    if (before.n_components, before.euler_characteristic) != (after.n_components, after.euler_characteristic):
        raise MeshError("Làm mịn hoặc giảm mặt đã đổi topology")
    return mesh


def _unit_face_normals_local(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cross = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lens = np.linalg.norm(cross, axis=1)
    nondeg = lens > 1e-12
    nrm = np.zeros_like(cross)
    if np.any(nondeg):
        nrm[nondeg] = cross[nondeg] / lens[nondeg, None]
    return nrm, nondeg


def _taubin_smooth_foldover_safe(
    v: np.ndarray,
    f: np.ndarray,
    *,
    iterations: int,
    lam: float,
    mu: float,
    fixed_vertices: Optional[np.ndarray],
) -> np.ndarray:
    """Apply strict ``ivn.mesh_ops.taubin_smooth`` while pinning sharp marching-tets
    corner vertices that would otherwise flip a face normal (preserving V2-173's
    zero-foldover gate in ``mesh_ops.py`` without weakening it)."""
    try:
        return taubin_smooth(
            v, f, iterations=iterations, lam=lam, mu=mu, fixed_vertices=fixed_vertices
        ).vertices
    except MeshOpsError:
        pass

    from scipy.sparse import coo_matrix

    nv = len(v)
    e_u = np.concatenate((f[:, 0], f[:, 1], f[:, 2])).astype(np.int64, copy=False)
    e_w = np.concatenate((f[:, 1], f[:, 2], f[:, 0])).astype(np.int64, copy=False)
    e_lo = np.minimum(e_u, e_w)
    e_hi = np.maximum(e_u, e_w)
    if nv < 1_000_000_000 and nv * nv < (1 << 62):
        nv64 = np.int64(nv)
        ukeys = np.unique(e_lo * nv64 + e_hi)
        uu = ukeys // nv64
        uw = ukeys - uu * nv64
    else:
        undir = np.unique(np.column_stack((e_lo, e_hi)), axis=0)
        uu, uw = undir[:, 0], undir[:, 1]
    rows = np.concatenate((uu, uw))
    cols = np.concatenate((uw, uu))
    w = coo_matrix((np.ones(len(rows), dtype=float), (rows, cols)), shape=(nv, nv)).tocsr()
    deg = np.asarray(w.sum(axis=1)).ravel()
    has = deg > 0.0
    inv = np.zeros(nv, dtype=float)
    inv[has] = 1.0 / deg[has]

    fixed_mask = np.zeros(nv, dtype=bool)
    if fixed_vertices is not None and len(fixed_vertices):
        fixed_mask[np.asarray(fixed_vertices, dtype=np.int64)] = True

    cur = np.asarray(v, dtype=np.float64).copy()
    nrm_init, nondeg_init = _unit_face_normals_local(cur, f)

    for _ in range(int(iterations)):
        nrm_prev, nondeg_prev = _unit_face_normals_local(cur, f)
        accepted = False
        # Pre-screen foldovers with the reused adjacency matrix before calling taubin_smooth
        # (avoids rebuilding CSR adjacency and face normals inside taubin_smooth on each retry).
        for _attempt in range(8):
            free = (~fixed_mask) & has
            if not np.any(free):
                break
            probe = cur.copy()
            for step in (lam, mu):
                d = inv[:, None] * (w @ probe) - has[:, None] * probe
                probe[free] += step * d[free]
            if not np.all(np.isfinite(probe)):
                break
            nrm_p, nondeg_p = _unit_face_normals_local(probe, f)
            bad_faces = (
                (nondeg_prev & (~nondeg_p))
                | (nondeg_prev & (np.einsum("ij,ij->i", nrm_prev, nrm_p) <= 0.0))
                | (nondeg_init & (np.einsum("ij,ij->i", nrm_init, nrm_p) <= 0.0))
            )
            if np.any(bad_faces):
                bad_verts = np.unique(f[bad_faces])
                if fixed_mask[bad_verts].all():
                    break
                fixed_mask[bad_verts] = True
                continue
            fixed_idx = np.flatnonzero(fixed_mask)
            try:
                cur = taubin_smooth(
                    cur, f, iterations=1, lam=lam, mu=mu,
                    fixed_vertices=fixed_idx if fixed_idx.size else None,
                ).vertices
                accepted = True
                break
            except MeshOpsError:
                break
        if not accepted:
            break
    return cur


def _native_min_distance(
    vertices: np.ndarray, faces: np.ndarray, points: np.ndarray, bound: Optional[float]
) -> Optional[float]:
    """Return the native minimum, or None for the exact NumPy fallback."""
    explicit = os.environ.get("IVN_BVH_LIB")
    if explicit:
        # bvh_available() suppresses load errors. Validate overrides even if
        # the mesh has an extreme span or the minimum is exactly zero.
        _bvh_native.load_bvh_library(lib_path=explicit)
    elif not _bvh_native.bvh_available():
        return None
    md = mesh_offset._safe_bvh_max_dist(vertices, points)
    if md is None:
        return None
    # _hollow and readiness already use local coordinates. Translate distant
    # axes only. Subtraction is exact by Sterbenz's lemma because md is twice
    # the largest span of vertices and queries.
    anchor = points[0]
    shift = np.where(np.abs(anchor) > md, anchor, 0.0)
    if bound is not None and math.isfinite(bound) and bound > 0.0:
        md = min(md, float(bound))
    try:
        dists = _bvh_native.batch_unsigned_distance(
            vertices - shift, faces, points - shift, max_dist=md, lib_path=explicit or None
        )
    except (_bvh_native.BVHUnavailableError, OSError):
        if explicit:
            raise
        return None
    if dists.shape != (len(points),) or not np.all(np.isfinite(dists)) or np.any(dists < 0):
        if explicit:
            raise MeshError("Invalid native BVH distances")
        return None
    return min(float(dists.min()), md)


def _min_unsigned_distance_fast(
    vertices: Any,
    faces: Any,
    points: Any,
    *,
    knn: int = 8,
    max_bound_mm: Optional[float] = None,
) -> float:
    """Exact Euclidean minimum unsigned point-to-mesh distance (optional C++17 BVH + exact NumPy fallback)."""
    if (
        isinstance(knn, (bool, np.bool_))
        or not isinstance(knn, (int, np.integer))
        or int(knn) <= 0
    ):
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))
    pts_arr = np.asarray(points)
    if (
        pts_arr.ndim == 2
        and pts_arr.shape[1] == 3
        and pts_arr.shape[0] == 0
    ):
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))
    v_raw = np.asarray(vertices)
    f_raw = np.asarray(faces)
    if (
        v_raw.ndim != 2
        or v_raw.shape[1] != 3
        or v_raw.shape[0] == 0
        or v_raw.dtype == object
        or v_raw.dtype.kind not in "fiu"
        or f_raw.ndim != 2
        or f_raw.shape[1] != 3
        or f_raw.shape[0] == 0
        or f_raw.dtype == bool
        or f_raw.dtype.kind not in "iu"
        or pts_arr.ndim != 2
        or pts_arr.shape[1] != 3
        or pts_arr.dtype == object
        or pts_arr.dtype.kind not in "fiu"
    ):
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))

    v_f = np.asarray(v_raw, dtype=np.float64)
    f_i = np.asarray(f_raw, dtype=np.int64)
    pts = np.asarray(pts_arr, dtype=np.float64)
    if (
        not np.all(np.isfinite(v_f))
        or not np.all(np.isfinite(pts))
        or int(f_i.min()) < 0
        or int(f_i.max()) >= len(v_f)
    ):
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))

    # Compact the two sheets in linear time. As with unique(return_inverse=True),
    # indices remain in ascending order and unused vertices cannot affect bounds.
    used = np.zeros(len(v_f), dtype=bool)
    used[f_i] = True
    vc = v_f[used]
    fc = (np.cumsum(used, dtype=np.int64) - 1)[f_i]
    pts_c = np.ascontiguousarray(pts, dtype=np.float64)

    # The native tree bounds its own traversal. Avoid a second vertex tree and
    # nearest-neighbour pass solely to seed the NumPy branch's upper bound.
    if not mesh_offset._native_bvh_sdf_disabled():
        native_min = _native_min_distance(vc, fc, pts_c, max_bound_mm)
        if native_min is not None:
            return native_min

    # Every vertex in vc lies on a triangle of fc, so min vertex distance is a strict exact upper bound.
    v_tree = cKDTree(vc)
    d_v, _ = v_tree.query(pts_c, k=1)
    ub = float(np.min(d_v))
    if not math.isfinite(ub):
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))
    if max_bound_mm is not None and math.isfinite(max_bound_mm) and max_bound_mm > 0.0:
        ub = min(ub, float(max_bound_mm))
    if ub <= 0.0:
        return 0.0

    # Exact NumPy fallback: single bisect + single cKDTree + global-best_sq progressive pruning.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        a, b, c = mesh_offset._bisect_big_triangles(vc[fc[:, 0]], vc[fc[:, 1]], vc[fc[:, 2]])
        cent = (a + b + c) * (1.0 / 3.0)
        rad = np.sqrt(
            np.maximum(
                np.maximum(
                    np.sum((a - cent) ** 2, axis=1),
                    np.sum((b - cent) ** 2, axis=1),
                ),
                np.sum((c - cent) ** 2, axis=1),
            )
        )
    if not (np.all(np.isfinite(cent)) and np.all(np.isfinite(rad))):
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))
    rmax = float(rad.max())
    if not math.isfinite(rmax):
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))
    eps64 = float(np.finfo(np.float64).eps)
    coord_scale = max(float(np.abs(vc).max()), float(np.abs(pts_c).max()), 1.0)
    coord_pad = 64.0 * eps64 * coord_scale
    if not (math.isfinite(coord_scale) and math.isfinite(coord_pad)):
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))
    tree = cKDTree(cent)
    d1, nn1 = tree.query(pts_c, k=1)
    d1 = np.asarray(d1, dtype=np.float64).ravel()
    nn1 = np.asarray(nn1, dtype=np.int64).ravel()

    # Tighten ub from each point's nearest triangle centroid before filtering candidates.
    near_v_ord = np.argsort(np.asarray(d_v, dtype=np.float64).ravel())
    seed_pts = pts_c[near_v_ord[: min(len(pts_c), 2048)]]
    seed_nn = nn1[near_v_ord[: min(len(pts_c), 2048)]]
    d2_seed = mesh_offset._point_tri_dist2(seed_pts, a[seed_nn], b[seed_nn], c[seed_nn])
    ub = min(ub, float(math.sqrt(max(float(d2_seed.min()), 0.0))))
    if ub <= 0.0:
        return 0.0
    if ub < 1e-150 or ub > 1e150:
        return float(mesh_offset.min_unsigned_distance_to_mesh(vertices, faces, points, knn=knn))

    eps = max(1e-12, 1e-12 * ub) + coord_pad
    cand = np.flatnonzero(d1 - rmax <= ub + eps)
    if cand.size == 0:
        return ub
    cand = cand[np.argsort(d1[cand])]
    best_sq = ub * ub
    # Progressive chunks shrink best_sq early without inflating ball-query neighborhoods.
    pos = 0
    chunk_sz = 2048
    n_cand = cand.size
    while pos < n_cand:
        p_chunk = pts_c[cand[pos : pos + chunk_sz]]
        pos += chunk_sz
        chunk_sz = min(16384, chunk_sz * 2)
        cur_ub = math.sqrt(best_sq)
        c_eps = max(1e-12, 1e-12 * cur_ub) + coord_pad
        ball = tree.query_ball_point(p_chunk, r=cur_ub + rmax + c_eps, return_sorted=False)
        lens = np.fromiter((len(x) for x in ball), dtype=np.int64, count=len(ball))
        total = int(lens.sum())
        if total == 0:
            continue
        qi = np.repeat(np.arange(len(p_chunk), dtype=np.int64), lens)
        ti = np.concatenate([np.asarray(x, dtype=np.int64) for x in ball])
        diff = p_chunk[qi] - cent[ti]
        cd = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        keep = (cd - rad[ti]) <= cur_ub + c_eps
        if not np.any(keep):
            continue
        qi = qi[keep]
        ti = ti[keep]
        d2 = mesh_offset._point_tri_dist2(p_chunk[qi], a[ti], b[ti], c[ti])
        d2_min = float(d2.min())
        if d2_min < best_sq:
            best_sq = d2_min
    return float(math.sqrt(max(best_sq, 0.0)))


def _self_intersections_broadphase_ckdtree(
    tri: np.ndarray,
    eps: float,
) -> Optional[np.ndarray]:
    """Guaranteed-superset (a < b) circumsphere-overlapping pairs via cKDTree + outlier split.

    Retains every pair with intersecting or (u,v)-overlapping AABB-padded triangles (padding
    2*eps covers sqrt(3)*eps diagonal AABB separation). Non-overlapping coplanar triangles with
    disjoint circumspheres may be skipped, so ``n_coplanar_overlaps_candidate`` is a lower bound.
    """
    n = len(tri)
    if n < 512 or not np.all(np.isfinite(tri)):
        return None
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        cent = (tri[:, 0] + tri[:, 1] + tri[:, 2]) * (1.0 / 3.0)
        dx0 = tri[:, 0] - cent
        dx1 = tri[:, 1] - cent
        dx2 = tri[:, 2] - cent
        rad = np.sqrt(
            np.maximum(
                np.maximum(
                    dx0[:, 0] * dx0[:, 0] + dx0[:, 1] * dx0[:, 1] + dx0[:, 2] * dx0[:, 2],
                    dx1[:, 0] * dx1[:, 0] + dx1[:, 1] * dx1[:, 1] + dx1[:, 2] * dx1[:, 2],
                ),
                dx2[:, 0] * dx2[:, 0] + dx2[:, 1] * dx2[:, 1] + dx2[:, 2] * dx2[:, 2],
            )
        )
    if not (np.all(np.isfinite(cent)) and np.all(np.isfinite(rad))):
        return None
    r_med = float(np.median(rad))
    r_cut = max(1.65 * r_med, 1e-6)
    small_mask = rad <= r_cut
    big_idx = np.flatnonzero(~small_mask)
    if len(big_idx) > max(4096, int(0.03 * n)):
        return None
    small_idx = np.flatnonzero(small_mask)
    coord_scale = float(max(np.abs(tri).max(), 1.0))
    eps64 = float(np.finfo(np.float64).eps)
    safe_pad = 2.0 * eps + 64.0 * eps64 * coord_scale
    if not math.isfinite(safe_pad):
        return None
    tlo = tri.min(axis=1)
    thi = tri.max(axis=1)

    parts_a: List[np.ndarray] = []
    parts_b: List[np.ndarray] = []
    tree: Optional[cKDTree] = None
    if len(small_idx) > 0:
        tree = cKDTree(cent[small_idx])
        if len(small_idx) > 1:
            with np.errstate(over="ignore", invalid="ignore"):
                r_ss = 2.0 * r_cut * (1.0 + 1e-12) + safe_pad
            if not math.isfinite(r_ss):
                return None
            pairs_ss = tree.query_pairs(r=r_ss, output_type="ndarray")
            if len(pairs_ss) > 0:
                sa = small_idx[pairs_ss[:, 0]]
                sb = small_idx[pairs_ss[:, 1]]
                for st in range(0, len(sa), 2_000_000):
                    pa = sa[st : st + 2_000_000]
                    pb = sb[st : st + 2_000_000]
                    keep = (
                        (tlo[pa, 0] <= thi[pb, 0] + eps)
                        & (tlo[pb, 0] <= thi[pa, 0] + eps)
                        & (tlo[pa, 1] <= thi[pb, 1] + eps)
                        & (tlo[pb, 1] <= thi[pa, 1] + eps)
                        & (tlo[pa, 2] <= thi[pb, 2] + eps)
                        & (tlo[pb, 2] <= thi[pa, 2] + eps)
                    )
                    if np.any(keep):
                        pa_k = pa[keep]
                        pb_k = pb[keep]
                        lo_k = np.minimum(pa_k, pb_k)
                        hi_k = np.maximum(pa_k, pb_k)
                        parts_a.append(lo_k)
                        parts_b.append(hi_k)

    if len(big_idx) > 0 and tree is not None:
        with np.errstate(over="ignore", invalid="ignore"):
            r_bs = (rad[big_idx] + r_cut) * (1.0 + 1e-12) + safe_pad
        if not np.all(np.isfinite(r_bs)):
            return None
        ball_bs = tree.query_ball_point(cent[big_idx], r=r_bs, return_sorted=False)
        lens = np.fromiter((len(x) for x in ball_bs), dtype=np.int64, count=len(big_idx))
        total_bs = int(lens.sum())
        if total_bs > 0:
            bi_rep = np.repeat(big_idx, lens)
            si_cat = small_idx[np.concatenate([np.asarray(x, dtype=np.int64) for x in ball_bs])]
            keep = (
                (tlo[bi_rep, 0] <= thi[si_cat, 0] + eps)
                & (tlo[si_cat, 0] <= thi[bi_rep, 0] + eps)
                & (tlo[bi_rep, 1] <= thi[si_cat, 1] + eps)
                & (tlo[si_cat, 1] <= thi[bi_rep, 1] + eps)
                & (tlo[bi_rep, 2] <= thi[si_cat, 2] + eps)
                & (tlo[si_cat, 2] <= thi[bi_rep, 2] + eps)
            )
            if np.any(keep):
                bk = bi_rep[keep]
                sk = si_cat[keep]
                parts_a.append(np.minimum(bk, sk))
                parts_b.append(np.maximum(bk, sk))

    if len(big_idx) > 1:
        b_lo = tlo[big_idx]
        b_hi = thi[big_idx]
        nb = len(big_idx)
        for i0 in range(0, nb, 256):
            i1 = min(i0 + 256, nb)
            # Test block [i0:i1] against [i0:nb] and keep strictly upper triangle.
            lo_i = b_lo[i0:i1]
            hi_i = b_hi[i0:i1]
            lo_j = b_lo[i0:nb]
            hi_j = b_hi[i0:nb]
            ov = (
                (lo_i[:, None, 0] <= hi_j[None, :, 0] + eps)
                & (lo_j[None, :, 0] <= hi_i[:, None, 0] + eps)
                & (lo_i[:, None, 1] <= hi_j[None, :, 1] + eps)
                & (lo_j[None, :, 1] <= hi_i[:, None, 1] + eps)
                & (lo_i[:, None, 2] <= hi_j[None, :, 2] + eps)
                & (lo_j[None, :, 2] <= hi_i[:, None, 2] + eps)
            )
            ri, rj = np.nonzero(ov)
            upper = rj > ri
            if np.any(upper):
                pa_b = big_idx[i0 + ri[upper]]
                pb_b = big_idx[i0 + rj[upper]]
                parts_a.append(np.minimum(pa_b, pb_b))
                parts_b.append(np.maximum(pa_b, pb_b))

    if not parts_a:
        return np.zeros((0, 2), dtype=np.int64)
    return np.column_stack((np.concatenate(parts_a), np.concatenate(parts_b)))


def _tip_plane_clearance_flags(
    t0: np.ndarray,
    fn: np.ndarray,
    fn_l1: np.ndarray,
    fn_bnd: np.ndarray,
    e1m: np.ndarray,
    e2m: np.ndarray,
    tip: np.ndarray,
    pair_ulp: np.ndarray,
    eps64: float,
    tiny64: float,
    nc_ulps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conservative Stage-A float64 plane clearance matching mesh_selfint._tri_tri & _near_coplanar_shared.

    Returns ``(clear_pos, clear_neg, clear_nc)`` where ``clear_nc`` guarantees
    ``_near_coplanar_shared`` rejects this tip (strictly beyond its Stage-A error bound).
    """
    rx = tip[:, 0] - t0[:, 0]
    ry = tip[:, 1] - t0[:, 1]
    rz = tip[:, 2] - t0[:, 2]
    det = fn[:, 0] * rx + fn[:, 1] * ry + fn[:, 2] * rz
    wm = np.maximum(np.maximum(np.abs(rx), np.abs(ry)), np.abs(rz))
    e_sum = e1m + e2m
    ob = 64.0 * eps64 * (e1m * e2m) * wm + 16.0 * tiny64 * np.maximum(wm, 1.0)
    sens_ub = (fn_l1 + 6.0 * wm * e_sum) * pair_ulp
    sens_err_ub = (
        (3.0 * (fn_bnd + 32.0 * eps64 * wm * e_sum + 32.0 * tiny64)) * pair_ulp
        + 8.0 * eps64 * sens_ub
        + 16.0 * tiny64
    )
    lim_hi_ub = nc_ulps * (sens_ub + sens_err_ub)
    fin = np.isfinite(det) & np.isfinite(ob) & np.isfinite(lim_hi_ub)
    clear_pos = fin & (det > ob)
    clear_neg = fin & (det < -ob)
    clear_nc = fin & ((np.abs(det) - ob) > lim_hi_ub)
    return clear_pos, clear_neg, clear_nc


def _self_intersections_fast(
    v: np.ndarray,
    f: np.ndarray,
    *,
    return_pairs: bool = False,
    check_patch: bool = True,
):
    """Exact-hit certified acceleration wrapper around ``ivn.mesh_selfint.self_intersections``.

    Prefer the exact native BVH when available. The fallback preserves
    ``n_hits`` and canonical intersecting ``pairs`` parity with
    ``ivn.mesh_selfint.self_intersections(..., check_patch=True)`` via a circumsphere-superset
    ``cKDTree`` broadphase (with outlier split) and precomputed-normal Stage-A plane-clearance
    prefilter matching ``_tri_tri`` and ``_near_coplanar_shared`` conservative bounds; every
    surviving, uncertain, degenerate, or near-coplanar pair delegates verbatim to ``ivn.mesh_selfint``.
    Note: ``n_coplanar_overlaps_candidate`` (the second tuple element) is exact under the
    native C++ backend and a lower bound under the fallback (unused by QC gates).
    """
    if self_intersections is not _DEFAULT_SELF_INTERSECTIONS:
        return self_intersections(v, f, check_patch=check_patch, return_pairs=return_pairs)
    # Probe through the dispatcher so an invalid explicit library always raises.
    # Force NumPy on every fallback when opted out, including small meshes and
    # outlier-heavy inputs which delegate back to the shared auto dispatcher.
    disabled = os.environ.get("IVN_DISABLE_NATIVE_SELFINT", "").strip().lower() in ("1", "true", "yes", "on")
    if not disabled and _mesh_selfint._probe_selfint_backend()[0]:
        return self_intersections(v, f, check_patch=check_patch, return_pairs=return_pairs)
    if not check_patch:
        return self_intersections(v, f, check_patch=False, return_pairs=return_pairs, backend="numpy")
    v_arr, f_arr, tri = _mesh_selfint._triangles(v, f, allow_degenerate=True)
    n_faces = len(f_arr)
    if n_faces < 512:
        return self_intersections(v_arr, f_arr, check_patch=True, return_pairs=return_pairs, backend="numpy")

    eps = 1e-9 * float(max((v_arr.max(axis=0) - v_arr.min(axis=0)).max(), 1.0))
    pairs = _self_intersections_broadphase_ckdtree(tri, eps)
    if pairs is None:
        return self_intersections(v_arr, f_arr, check_patch=True, return_pairs=return_pairs, backend="numpy")
    if not len(pairs):
        return (0, 0, np.empty((0, 2), dtype=np.int64)) if return_pairs else (0, 0)

    eps64 = float(np.finfo(np.float64).eps)
    tiny64 = float(np.finfo(np.float64).tiny)
    nc_ulps = float(_mesh_selfint._SHARED_COPLANAR_ULPS)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        t0_all = tri[:, 0]
        e1_all = tri[:, 1] - t0_all
        e2_all = tri[:, 2] - t0_all
        fn_all = np.cross(e1_all, e2_all)
        fn_l1_all = np.abs(fn_all).sum(axis=1)
        fn_max_all = np.abs(fn_all).max(axis=1)
        e1m_all = np.abs(e1_all).max(axis=1)
        e2m_all = np.abs(e2_all).max(axis=1)
        fn_bnd_all = 16.0 * eps64 * e1m_all * e2m_all + 16.0 * tiny64
        degen = (e1m_all == 0.0) | (e2m_all == 0.0)
        dup_idx = (f_arr[:, 0] == f_arr[:, 1]) | (f_arr[:, 0] == f_arr[:, 2]) | (f_arr[:, 1] == f_arr[:, 2])
        n_unc = (~degen) & ((fn_max_all <= fn_bnd_all) | ~np.isfinite(fn_max_all) | ~np.isfinite(fn_bnd_all))
        n_unc_nc = (~(fn_l1_all > 3.0 * fn_bnd_all)) | ~np.isfinite(fn_l1_all) | ~np.isfinite(fn_bnd_all)
        n_ok_all = (~degen) & (~dup_idx) & (~n_unc) & (~n_unc_nc) & np.all(np.isfinite(tri), axis=(1, 2))
        an_all = np.abs(fn_all)
        drop_all = an_all.argmax(axis=1)
        u_ax_all = (drop_all + 1) % 3
        v_ax_all = (drop_all + 2) % 3
        an_sorted = np.sort(an_all, axis=1)
        drop_cert_all = (
            n_ok_all
            & np.isfinite(an_all).all(axis=1)
            & ((an_sorted[:, 2] - an_sorted[:, 1]) > 2.0 * fn_bnd_all)
        )
        t_scale_all = np.abs(tri).max(axis=(1, 2))

        def _cross2d_signs(ex, ey, fx, fy):
            c = ex * fy - ey * fx
            err = 16.0 * eps64 * np.maximum(np.abs(ex), np.abs(ey)) * np.maximum(np.abs(fx), np.abs(fy)) + 16.0 * tiny64
            fin = np.isfinite(c) & np.isfinite(err)
            return fin & (c > err), fin & (c < -err)

        def _wedge_sep(dx, dy, ox, oy, p1x, p1y, p2x, p2y):
            op, on = _cross2d_signs(dx, dy, ox, oy)
            c1p, c1n = _cross2d_signs(dx, dy, p1x, p1y)
            c2p, c2n = _cross2d_signs(dx, dy, p2x, p2y)
            return (op & c1n & c2n) | (on & c1p & c2p)

        hits_parts: List[np.ndarray] = []
        cops = 0
        for s in range(0, len(pairs), 500_000):
            pp = pairs[s : s + 500_000]
            ia = pp[:, 0]
            ib = pp[:, 1]
            fa0, fa1, fa2 = f_arr[ia, 0], f_arr[ia, 1], f_arr[ia, 2]
            fb0, fb1, fb2 = f_arr[ib, 0], f_arr[ib, 1], f_arr[ib, 2]
            m00 = fa0 == fb0
            m01 = fa0 == fb1
            m02 = fa0 == fb2
            m10 = fa1 == fb0
            m11 = fa1 == fb1
            m12 = fa1 == fb2
            m20 = fa2 == fb0
            m21 = fa2 == fb1
            m22 = fa2 == fb2
            sh_a0 = m00 | m01 | m02
            sh_a1 = m10 | m11 | m12
            sh_a2 = m20 | m21 | m22
            sh_b0 = m00 | m10 | m20
            sh_b1 = m01 | m11 | m21
            sh_b2 = m02 | m12 | m22
            shared = sh_a0.astype(np.int8) + sh_a1.astype(np.int8) + sh_a2.astype(np.int8)

            need = np.ones(len(pp), dtype=bool)
            both_ok = n_ok_all[ia] & n_ok_all[ib]
            pair_ulp = np.spacing(np.maximum(t_scale_all[ia], t_scale_all[ib]))

            # Shared == 2 (edge-sharing): check_patch ignores transverse hits; safe iff either unshared tip clears plane
            # OR (for flat/near-coplanar neighbors) the two unshared tips lie strictly on opposite sides of the shared edge
            # in the exact argmax(|n(ia)|) projection plane used by _coplanar_overlap.
            idx2 = np.flatnonzero(both_ok & (shared == 2))
            if idx2.size:
                ia2 = ia[idx2]
                ib2 = ib[idx2]
                ulp2 = pair_ulp[idx2]
                tip_b = np.where(~sh_b0[idx2], fb0[idx2], np.where(~sh_b1[idx2], fb1[idx2], fb2[idx2]))
                tip_a = np.where(~sh_a0[idx2], fa0[idx2], np.where(~sh_a1[idx2], fa1[idx2], fa2[idx2]))
                _, _, nc_b = _tip_plane_clearance_flags(
                    t0_all[ia2], fn_all[ia2], fn_l1_all[ia2], fn_bnd_all[ia2],
                    e1m_all[ia2], e2m_all[ia2], v_arr[tip_b], ulp2, eps64, tiny64, nc_ulps,
                )
                _, _, nc_a = _tip_plane_clearance_flags(
                    t0_all[ib2], fn_all[ib2], fn_l1_all[ib2], fn_bnd_all[ib2],
                    e1m_all[ib2], e2m_all[ib2], v_arr[tip_a], ulp2, eps64, tiny64, nc_ulps,
                )
                safe2 = nc_b | nc_a
                rem2 = (~safe2) & drop_cert_all[ia2]
                if np.any(rem2):
                    r2_loc = np.flatnonzero(rem2)
                    idx2r = idx2[r2_loc]
                    ia2r = ia2[r2_loc]
                    ux = u_ax_all[ia2r]
                    vx = v_ax_all[ia2r]
                    q0 = np.where(sh_b0[idx2r], fb0[idx2r], fb1[idx2r])
                    q1 = np.where(sh_b2[idx2r], fb2[idx2r], fb1[idx2r])
                    pq0u, pq0v = v_arr[q0, ux], v_arr[q0, vx]
                    eu = v_arr[q1, ux] - pq0u
                    ev = v_arr[q1, vx] - pq0v
                    dau = v_arr[tip_a[r2_loc], ux] - pq0u
                    dav = v_arr[tip_a[r2_loc], vx] - pq0v
                    dbu = v_arr[tip_b[r2_loc], ux] - pq0u
                    dbv = v_arr[tip_b[r2_loc], vx] - pq0v
                    ca_p, ca_n = _cross2d_signs(eu, ev, dau, dav)
                    cb_p, cb_n = _cross2d_signs(eu, ev, dbu, dbv)
                    safe2[r2_loc[(ca_p & cb_n) | (ca_n & cb_p)]] = True
                need[idx2[safe2]] = False

            # Shared == 1 (vertex-sharing): safe iff both unshared tips of one tri lie strictly on same side of other plane
            # (with >=1 clearing _near_coplanar_shared), OR strictly separated angular wedges in exact argmax(|n(ia)|) plane.
            idx1 = np.flatnonzero(both_ok & (shared == 1))
            if idx1.size:
                ia1 = ia[idx1]
                ib1 = ib[idx1]
                ulp1 = pair_ulp[idx1]
                b1 = np.where(sh_b0[idx1], fb1[idx1], fb0[idx1])
                b2 = np.where(sh_b2[idx1], fb1[idx1], fb2[idx1])
                pb1, nb1, ncb1 = _tip_plane_clearance_flags(
                    t0_all[ia1], fn_all[ia1], fn_l1_all[ia1], fn_bnd_all[ia1],
                    e1m_all[ia1], e2m_all[ia1], v_arr[b1], ulp1, eps64, tiny64, nc_ulps,
                )
                pb2, nb2, ncb2 = _tip_plane_clearance_flags(
                    t0_all[ia1], fn_all[ia1], fn_l1_all[ia1], fn_bnd_all[ia1],
                    e1m_all[ia1], e2m_all[ia1], v_arr[b2], ulp1, eps64, tiny64, nc_ulps,
                )
                safe1 = ((pb1 & pb2) | (nb1 & nb2)) & (ncb1 | ncb2)

                rem1 = ~safe1
                if np.any(rem1):
                    r1_loc = np.flatnonzero(rem1)
                    idx1r = idx1[r1_loc]
                    ia1r = ia1[r1_loc]
                    ib1r = ib1[r1_loc]
                    ulp1r = ulp1[r1_loc]
                    a1 = np.where(sh_a0[idx1r], fa1[idx1r], fa0[idx1r])
                    a2 = np.where(sh_a2[idx1r], fa1[idx1r], fa2[idx1r])
                    pa1, na1, nca1 = _tip_plane_clearance_flags(
                        t0_all[ib1r], fn_all[ib1r], fn_l1_all[ib1r], fn_bnd_all[ib1r],
                        e1m_all[ib1r], e2m_all[ib1r], v_arr[a1], ulp1r, eps64, tiny64, nc_ulps,
                    )
                    pa2, na2, nca2 = _tip_plane_clearance_flags(
                        t0_all[ib1r], fn_all[ib1r], fn_l1_all[ib1r], fn_bnd_all[ib1r],
                        e1m_all[ib1r], e2m_all[ib1r], v_arr[a2], ulp1r, eps64, tiny64, nc_ulps,
                    )
                    safe_a = ((pa1 & pa2) | (na1 & na2)) & (nca1 | nca2)
                    safe1[r1_loc[safe_a]] = True

                    rem1w = (~safe_a) & drop_cert_all[ia1r]
                    if np.any(rem1w):
                        rw = np.flatnonzero(rem1w)
                        idx1w = idx1r[rw]
                        ia1w = ia1r[rw]
                        ux = u_ax_all[ia1w]
                        vx = v_ax_all[ia1w]
                        sv = np.where(sh_b0[idx1w], fb0[idx1w], np.where(sh_b1[idx1w], fb1[idx1w], fb2[idx1w]))
                        su, sv_c = v_arr[sv, ux], v_arr[sv, vx]
                        a1w, a2w = a1[rw], a2[rw]
                        b1w, b2w = b1[r1_loc[rw]], b2[r1_loc[rw]]
                        u1x, u1y = v_arr[a1w, ux] - su, v_arr[a1w, vx] - sv_c
                        u2x, u2y = v_arr[a2w, ux] - su, v_arr[a2w, vx] - sv_c
                        w1x, w1y = v_arr[b1w, ux] - su, v_arr[b1w, vx] - sv_c
                        w2x, w2y = v_arr[b2w, ux] - su, v_arr[b2w, vx] - sv_c
                        sep = (
                            _wedge_sep(u1x, u1y, u2x, u2y, w1x, w1y, w2x, w2y)
                            | _wedge_sep(u2x, u2y, u1x, u1y, w1x, w1y, w2x, w2y)
                            | _wedge_sep(w1x, w1y, w2x, w2y, u1x, u1y, u2x, u2y)
                            | _wedge_sep(w2x, w2y, w1x, w1y, u1x, u1y, u2x, u2y)
                        )
                        safe1[r1_loc[rw[sep]]] = True
                need[idx1[safe1]] = False

            # Shared == 0 (disjoint): safe iff all 3 vertices of one tri lie strictly on same side of other plane
            # and at least one clears _near_coplanar_shared's Stage-A bound.
            idx0 = np.flatnonzero(both_ok & (shared == 0))
            if idx0.size:
                ia0 = ia[idx0]
                ib0 = ib[idx0]
                ulp0 = pair_ulp[idx0]
                pb0, nb0, ncb0 = _tip_plane_clearance_flags(
                    t0_all[ia0], fn_all[ia0], fn_l1_all[ia0], fn_bnd_all[ia0],
                    e1m_all[ia0], e2m_all[ia0], v_arr[fb0[idx0]], ulp0, eps64, tiny64, nc_ulps,
                )
                pb1, nb1, ncb1 = _tip_plane_clearance_flags(
                    t0_all[ia0], fn_all[ia0], fn_l1_all[ia0], fn_bnd_all[ia0],
                    e1m_all[ia0], e2m_all[ia0], v_arr[fb1[idx0]], ulp0, eps64, tiny64, nc_ulps,
                )
                pb2, nb2, ncb2 = _tip_plane_clearance_flags(
                    t0_all[ia0], fn_all[ia0], fn_l1_all[ia0], fn_bnd_all[ia0],
                    e1m_all[ia0], e2m_all[ia0], v_arr[fb2[idx0]], ulp0, eps64, tiny64, nc_ulps,
                )
                safe_0b = ((pb0 & pb1 & pb2) | (nb0 & nb1 & nb2)) & (ncb0 | ncb1 | ncb2)
                rem0 = ~safe_0b
                if np.any(rem0):
                    idx0r = idx0[rem0]
                    ib0r = ib0[rem0]
                    ulp0r = ulp0[rem0]
                    pa0, na0, nca0 = _tip_plane_clearance_flags(
                        t0_all[ib0r], fn_all[ib0r], fn_l1_all[ib0r], fn_bnd_all[ib0r],
                        e1m_all[ib0r], e2m_all[ib0r], v_arr[fa0[idx0r]], ulp0r, eps64, tiny64, nc_ulps,
                    )
                    pa1, na1, nca1 = _tip_plane_clearance_flags(
                        t0_all[ib0r], fn_all[ib0r], fn_l1_all[ib0r], fn_bnd_all[ib0r],
                        e1m_all[ib0r], e2m_all[ib0r], v_arr[fa1[idx0r]], ulp0r, eps64, tiny64, nc_ulps,
                    )
                    pa2, na2, nca2 = _tip_plane_clearance_flags(
                        t0_all[ib0r], fn_all[ib0r], fn_l1_all[ib0r], fn_bnd_all[ib0r],
                        e1m_all[ib0r], e2m_all[ib0r], v_arr[fa2[idx0r]], ulp0r, eps64, tiny64, nc_ulps,
                    )
                    safe_0a = ((pa0 & pa1 & pa2) | (na0 & na1 & na2)) & (nca0 | nca1 | nca2)
                    need[idx0r[safe_0a]] = False
                need[idx0[safe_0b]] = False

            pp_rem = pp[need]
            if not len(pp_rem):
                continue
            h, c = _mesh_selfint._tri_tri(tri[pp_rem[:, 0]], tri[pp_rem[:, 1]], eps)
            fa_r = f_arr[pp_rem[:, 0]]
            fb_r = f_arr[pp_rem[:, 1]]
            shared_r = (fa_r[:, :, None] == fb_r[:, None, :]).sum(axis=(1, 2))
            h &= shared_r < 2
            if c.any():
                h[c] = _mesh_selfint._coplanar_overlap(
                    tri[pp_rem[c, 0]], tri[pp_rem[c, 1]], exact_coplanar_rows=True
                )
            cand = np.flatnonzero((shared_r < 3) & ~h & ~c)
            if cand.size:
                near = _mesh_selfint._near_coplanar_shared(
                    tri[pp_rem[cand, 0]], tri[pp_rem[cand, 1]], fa_r[cand], fb_r[cand]
                )
                sel = cand[near]
                if sel.size:
                    h[sel] = _mesh_selfint._coplanar_overlap(tri[pp_rem[sel, 0]], tri[pp_rem[sel, 1]])
            if h.any():
                hits_parts.append(pp_rem[h])
            cops += int(c.sum())

    hp = np.concatenate(hits_parts) if hits_parts else np.zeros((0, 2), dtype=np.int64)
    if return_pairs:
        return int(len(hp)), cops, hp
    return int(len(hp)), cops


def clean_print_mesh(vertices_lps, faces, *, min_component_faces=1, max_boundary_edges=8,
                     smooth_iterations=0, decimate_fraction=0., max_error_mm=0.1):
    """Repair small holes and components. Fraction is the requested share of faces removed."""
    _options(smooth_iterations, decimate_fraction)
    error = _number(max_error_mm, "max_error_mm")
    parts = remove_small_components(vertices_lps, faces, min_faces=min_component_faces)
    patch = fill_small_holes(parts.vertices, parts.faces, max_boundary_edges=max_boundary_edges)
    if _self_intersections_fast(patch.vertices, patch.faces, check_patch=True)[0]:
        raise MeshError("Lưới tự giao trước khi làm mịn")
    return _finish(patch.vertices, patch.faces, smooth_iterations, decimate_fraction, error)


_MOMENT_TOL = 1e-9
_CANONICAL_LPS_BASIS = np.array([
    [0.3819660112501051, 1.0, 0.6180339887498949],
    [1.0, -0.6180339887498949, 0.3819660112501051],
    [0.7639320225002102, 0.4721359549995794, -1.2360679774997898],
])


def _pick_canonical_direction(cands):
    """Select a deterministic direction from a geometric candidate set without array-index bias."""
    cands = np.asarray(cands, dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        cands = cands / np.maximum(np.linalg.norm(cands, axis=1, keepdims=True), 1e-12)
        for ref in _CANONICAL_LPS_BASIS:
            scores = cands @ ref
            s_max = float(scores.max())
            top = cands[scores >= s_max - 1e-12]
            if len(top) == 1:
                return top[0]
            cands = top
        mean = cands.mean(axis=0)
        return mean / np.linalg.norm(mean)


def _boundary_edges(f, nv):
    """Directed boundary half-edges (u, w) whose reverse (w, u) is absent; fail closed on open dead-ends."""
    if len(f) == 0:
        return np.empty((0, 2), dtype=np.int64)
    nv64 = np.int64(nv)
    u = np.concatenate((f[:, 0], f[:, 1], f[:, 2])).astype(np.int64, copy=False)
    w = np.concatenate((f[:, 1], f[:, 2], f[:, 0])).astype(np.int64, copy=False)
    # One stable integer sort groups both directions. A group contributes
    # all its half-edges iff only one direction is present. Self-loops are
    # their own reverse and must never be reported.
    key = np.minimum(u, w) * nv64 + np.maximum(u, w)
    order = np.argsort(key, kind="stable")
    keys = key[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    forward = (u < w)[order]
    one_way = np.logical_and.reduceat(forward, starts) | ~np.logical_or.reduceat(forward, starts)
    bmask = np.empty(len(key), dtype=bool)
    bmask[order] = np.repeat(one_way, np.diff(np.append(starts, len(key))))
    bmask &= u != w
    if not np.any(bmask):
        return np.empty((0, 2), dtype=np.int64)
    bu = u[bmask]
    bw = w[bmask]
    if not np.array_equal(np.bincount(bu, minlength=nv), np.bincount(bw, minlength=nv)):
        raise MeshError("Biên lưới không khép kín")
    return np.column_stack((bu, bw))


def _skewness_3rd(u, alpha, f):
    """Exact area-weighted degree-3 surface moment E[u^3] over triangles."""
    u0, u1, u2 = u[f[:, 0]], u[f[:, 1]], u[f[:, 2]]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        tri_m3 = ((u0 + u1 + u2) * (u0 * u0 + u1 * u1 + u2 * u2) + u0 * u1 * u2) * 0.1
        return float(alpha @ tri_m3)


def _inplane_basis(z):
    k = int(np.argmin(np.abs(z)))
    ek = np.zeros(3)
    ek[k] = 1.0
    u1 = ek - (ek @ z) * z
    u1 = u1 / np.linalg.norm(u1)
    u2 = np.cross(z, u1)
    return u1, u2 / np.linalg.norm(u2)


def _harmonic_axes(pa, pb, pc, sh, alpha, z):
    """Extract Cn (n=3, 4) in-plane symmetry axes from exact area-weighted simplex harmonics."""
    u1, u2 = _inplane_basis(z)
    za = (pa @ u1) + 1j * (pa @ u2)
    zb = (pb @ u1) + 1j * (pb @ u2)
    zc = (pc @ u1) + 1j * (pc @ u2)
    za2, zb2, zc2 = za * za, zb * zb, zc * zc
    p1 = za + zb + zc
    p2 = za2 + zb2 + zc2
    p3 = za2 * za + zb2 * zb + zc2 * zc
    p4 = za2 * za2 + zb2 * zb2 + zc2 * zc2
    h1 = p1
    h2 = 0.5 * (h1 * p1 + p2)
    h3 = (h2 * p1 + h1 * p2 + p3) / 3.0
    h4 = 0.25 * (h3 * p1 + h2 * p2 + h1 * p3 + p4)
    hbar = sh / 3.0
    for m, tri_hm in (
        (3, h3 * 0.1),
        (3, hbar * h3 * 0.1),
        (4, h4 / 15.0),
        (4, hbar * h4 / 15.0),
    ):
        hm = complex(alpha @ tri_hm)
        if abs(hm) > _MOMENT_TOL:
            ang0 = float(np.angle(hm)) / m
            angles = ang0 + (2.0 * np.pi / m) * np.arange(m, dtype=float)
            cands = np.cos(angles)[:, None] * u1[None, :] + np.sin(angles)[:, None] * u2[None, :]
            return _pick_canonical_direction(cands)
    return None


def _inplane_x_axis(v, f, z, c_area, alpha, bedges):
    """Permutation-invariant, SO(3)-equivariant X-axis in the plane perp to z."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rel = v - c_area
        h = rel @ z
        p = rel - np.outer(h, z)
        radii = np.linalg.norm(p, axis=1)
        r_max = float(radii.max())
        if r_max == 0. or not np.isfinite(r_max):
            raise MeshError("Thiếu bề mặt IOS")
        p_n = p / r_max
        h_n = h / r_max
        r_n = radii / r_max
        proj = np.eye(3) - np.outer(z, z)

        pa, pb, pc = p_n[f[:, 0]], p_n[f[:, 1]], p_n[f[:, 2]]
        st = pa + pb + pc
        c2 = (
            (alpha[:, None] * st).T @ st
            + (alpha[:, None] * pa).T @ pa
            + (alpha[:, None] * pb).T @ pb
            + (alpha[:, None] * pc).T @ pc
        ) / 12.0
        c2 = proj @ c2 @ proj
        c2 = 0.5 * (c2 + c2.T)

        # Exact degree-3 simplex quadrature for E[||p_n||^2 p_n] and degree-2 E[h_n p_n].
        pm = st / 3.0
        q0 = 0.2 * (st + 2.0 * pa)
        q1 = 0.2 * (st + 2.0 * pb)
        q2 = 0.2 * (st + 2.0 * pc)
        tri_q3 = (-9.0 / 16.0) * (np.sum(pm * pm, axis=1, keepdims=True) * pm) + (25.0 / 48.0) * (
            np.sum(q0 * q0, axis=1, keepdims=True) * q0
            + np.sum(q1 * q1, axis=1, keepdims=True) * q1
            + np.sum(q2 * q2, axis=1, keepdims=True) * q2
        )
        q3 = proj @ (alpha @ tri_q3)

        ha, hb, hc = h_n[f[:, 0]], h_n[f[:, 1]], h_n[f[:, 2]]
        sh = ha + hb + hc
        qz = proj @ (
            alpha @ (sh[:, None] * st + ha[:, None] * pa + hb[:, None] * pb + hc[:, None] * pc)
        ) / 12.0

        q_rim = np.zeros(3)
        if isinstance(bedges, np.ndarray):
            if len(bedges):
                pa_b = p_n[bedges[:, 0]]
                pb_b = p_n[bedges[:, 1]]
                elen = np.linalg.norm(pa_b - pb_b, axis=1)
                rim_len = float(elen.sum())
                if rim_len > 0.:
                    q_rim = proj @ ((elen @ (0.5 * (pa_b + pb_b))) / rim_len)
        elif bedges:
            rim_num = np.zeros(3)
            rim_len = 0.0
            for loop in bedges:
                pts = p_n[np.asarray(loop, dtype=np.int64)]
                nxt = np.roll(pts, -1, axis=0)
                elen = np.linalg.norm(nxt - pts, axis=1)
                rim_num += (elen[:, None] * 0.5 * (pts + nxt)).sum(axis=0)
                rim_len += float(elen.sum())
            if rim_len > 0.:
                q_rim = proj @ (rim_num / rim_len)

        a3 = alpha * (1.0 / 3.0)
        vw = (
            np.bincount(f[:, 0], weights=a3, minlength=len(v))
            + np.bincount(f[:, 1], weights=a3, minlength=len(v))
            + np.bincount(f[:, 2], weights=a3, minlength=len(v))
        )
        far = r_n >= 1.0 - 1e-7
        far_w = float(vw[far].sum())
        q_far = proj @ ((vw[far] @ p_n[far]) / far_w) if far_w > 0. else np.zeros(3)

    vals, vecs = np.linalg.eigh(c2)
    z_idx = int(np.argmax(np.abs(vecs.T @ z)))
    plane_idx = [idx for idx in range(3) if idx != z_idx]
    if vals[plane_idx[0]] >= vals[plane_idx[1]]:
        i1, i2 = plane_idx[0], plane_idx[1]
    else:
        i1, i2 = plane_idx[1], plane_idx[0]
    lam1, lam2 = float(max(vals[i1], 0.0)), float(max(vals[i2], 0.0))

    e1 = None
    if lam1 - lam2 > _MOMENT_TOL * max(lam1 + lam2, 1e-12):
        e1 = proj @ vecs[:, i1]
    else:
        for odd_vec in (q3, qz, q_rim, q_far):
            norm_v = float(np.linalg.norm(odd_vec))
            if norm_v > _MOMENT_TOL:
                return odd_vec / norm_v
        ah = alpha * (sh / 3.0)
        c2z = (
            (ah[:, None] * st).T @ st
            + (ah[:, None] * pa).T @ pa
            + (ah[:, None] * pb).T @ pb
            + (ah[:, None] * pc).T @ pc
        ) / 12.0
        c2z = proj @ c2z @ proj
        c2z = 0.5 * (c2z + c2z.T)
        vals_z, vecs_z = np.linalg.eigh(c2z)
        zz_idx = int(np.argmax(np.abs(vecs_z.T @ z)))
        pz_idx = [idx for idx in range(3) if idx != zz_idx]
        if vals_z[pz_idx[0]] >= vals_z[pz_idx[1]]:
            j1, j2 = pz_idx[0], pz_idx[1]
        else:
            j1, j2 = pz_idx[1], pz_idx[0]
        if float(vals_z[j1] - vals_z[j2]) > _MOMENT_TOL:
            e1 = proj @ vecs_z[:, j1]
        else:
            harm = _harmonic_axes(pa, pb, pc, sh, alpha, z)
            if harm is not None:
                return harm
            far_pts = p_n[r_n >= 1.0 - 1e-6] @ proj.T
            return _pick_canonical_direction(far_pts)

    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(z, e1)
    e2 = e2 / np.linalg.norm(e2)
    for m1, m2 in (
        (_skewness_3rd(p_n @ e1, alpha, f), _skewness_3rd(p_n @ e2, alpha, f)),
        (float(q3 @ e1), float(q3 @ e2)),
        (float(qz @ e1), float(qz @ e2)),
        (float(q_rim @ e1), float(q_rim @ e2)),
        (float(q_far @ e1), float(q_far @ e2)),
    ):
        if abs(m1) >= abs(m2) * (1.0 - 1e-6):
            if abs(m1) > _MOMENT_TOL:
                return e1 if m1 > 0. else -e1
        elif abs(m2) > _MOMENT_TOL:
            return e1 if m2 > 0. else -e1

    return _pick_canonical_direction(np.vstack([e1, -e1]))


def _zero_stokes_up(v, f, center, alpha, support, top_areas2):
    """Permutation-invariant normal fallback when net Stokes normal vanishes."""
    n_sup = support / top_areas2[:, None]
    w_sup = top_areas2 / float(top_areas2.sum())
    n2 = (w_sup[:, None] * n_sup).T @ n_sup
    n2 = 0.5 * (n2 + n2.T)
    vals, vecs = np.linalg.eigh(n2)
    axis = None
    if float(vals[2] - vals[1]) > 1e-6:
        axis = vecs[:, 2]
    elif float(vals[1] - vals[0]) > 1e-6:
        axis = vecs[:, 0]
    if axis is not None:
        axis = axis / np.linalg.norm(axis)
        rel = v - center
        scale = float(np.linalg.norm(rel, axis=1).max())
        if scale > 0.:
            m3 = _skewness_3rd((rel / scale) @ axis, alpha, f)
            if abs(m3) > _MOMENT_TOL:
                return axis if m3 > 0. else -axis
        return _pick_canonical_direction(np.vstack([axis, -axis]))
    return _pick_canonical_direction(n_sup)


def _frame(v, f, up, *, _bedges=None):
    """Use the open surface normal or a supporting face, equivariantly under SO(3)/SE(3)."""
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        v0 = v[f[:, 0]]
        v1 = v[f[:, 1]]
        v2 = v[f[:, 2]]
        e1 = v1 - v0
        e2 = v2 - v0
        face_normals = np.cross(e1, e2)
        areas2 = np.linalg.norm(face_normals, axis=1)
        total_area2 = float(areas2.sum())
        if total_area2 <= 0. or not np.isfinite(total_area2):
            raise MeshError("Hướng nhai không hợp lệ")
        alpha = areas2 / total_area2
        # Two-stage centered centroid cancels ||t|| = 1000 mm translation drift.
        c0 = alpha @ (v0 + (e1 + e2) * (1.0 / 3.0))
        center = c0 + alpha @ (((v0 - c0) + (v1 - c0) + (v2 - c0)) * (1.0 / 3.0))
        bedges = _boundary_edges(f, len(v)) if _bedges is None else _bedges
        if up is None:
            if len(bedges):
                mean_normal = face_normals.sum(axis=0)
                if np.linalg.norm(mean_normal) > 1e-6 * total_area2:
                    up = mean_normal
            if up is None:
                top = areas2 >= areas2.max() * (1. - 1e-7)
                support = -face_normals[top]
                top_areas2 = areas2[top]
                net = support.sum(axis=0)
                up = (net if np.linalg.norm(net) > 1e-6 * float(top_areas2.sum())
                      else _zero_stokes_up(v, f, center, alpha, support, top_areas2))
        z = np.asarray(up, dtype=float)
        if z.shape != (3,) or not np.isfinite(z).all() or np.linalg.norm(z) == 0:
            raise MeshError("Hướng nhai không hợp lệ")
        z = z / np.linalg.norm(z)
        x = _inplane_x_axis(v, f, z, center, alpha, bedges)
        x = x - (x @ z) * z
        if np.linalg.norm(x) == 0:
            raise MeshError("Thiếu bề mặt IOS")
        x = x / np.linalg.norm(x)
        y = np.cross(z, x)
        y = y / np.linalg.norm(y)
        frame = np.eye(4)
        frame[:3, :3] = np.column_stack((np.cross(y, z), y, z))
        frame[:3, 3] = center
    frames.assert_rigid(frame)
    return frame


def _roof(v, f, shape):
    """Uppermost triangle intersection at each grid column, in grid units."""
    top = np.full(shape, -np.inf)
    for start in range(0, len(f), 65536):
        fc = f[start:start + 65536]
        a = v[fc[:, 0]]
        b = v[fc[:, 1]]
        c = v[fc[:, 2]]
        lo_x = np.ceil(np.minimum(np.minimum(a[:, 0], b[:, 0]), c[:, 0])).astype(np.int64)
        lo_y = np.ceil(np.minimum(np.minimum(a[:, 1], b[:, 1]), c[:, 1])).astype(np.int64)
        sx = np.floor(np.maximum(np.maximum(a[:, 0], b[:, 0]), c[:, 0])).astype(np.int64) - lo_x + 1
        sy = np.floor(np.maximum(np.maximum(a[:, 1], b[:, 1]), c[:, 1])).astype(np.int64) - lo_y + 1
        raw_count = sx * sy
        if int(raw_count.sum()) > mesh_offset.MAX_VOXELS_DEFAULT:
            raise MeshError("Quá nhiều giao điểm chiếu IOS")
        active = raw_count > 0
        if not np.any(active):
            continue
        a, b, c = a[active], b[active], c[active]
        lo_x, lo_y, sx, sy = lo_x[active], lo_y[active], sx[active], sy[active]
        u = b - a
        w = c - a
        det = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
        non_deg = np.abs(det) > 0.0
        if not np.any(non_deg):
            continue
        a, u, w, det = a[non_deg], u[non_deg], w[non_deg], det[non_deg]
        lo_x, lo_y, sx, sy = lo_x[non_deg], lo_y[non_deg], sx[non_deg], sy[non_deg]
        count = sx * sy
        total = int(count.sum())
        ids = np.repeat(np.arange(len(count), dtype=np.int64), count)
        offset = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(count) - count, count)
        sy_ids = sy[ids]
        di = offset // sy_ids
        dj = offset - di * sy_ids
        ii = lo_x[ids] + di
        jj = lo_y[ids] + dj
        dx = ii - a[ids, 0]
        dy = jj - a[ids, 1]
        det_ids = det[ids]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            p = (dx * w[ids, 1] - dy * w[ids, 0]) / det_ids
            q = (u[ids, 0] * dy - u[ids, 1] * dx) / det_ids
            valid = (p >= -1e-9) & (q >= -1e-9) & (p + q <= 1. + 1e-9)
        if np.any(valid):
            iv = ids[valid]
            height = a[iv, 2] + u[iv, 2] * p[valid] + w[iv, 2] * q[valid]
            np.maximum.at(top, (ii[valid], jj[valid]), height)
    return top


def _envelope(v, f, base, s):
    high = v.max(axis=0)
    low = v.min(axis=0) - [0., 0., base]
    span = (high - low) / s
    if not np.isfinite(span).all() or np.prod(span + 9) > mesh_offset.MAX_VOXELS_DEFAULT:
        raise MeshError("Lưới mẫu in vượt giới hạn bộ nhớ")
    raw_shape = np.ceil(np.maximum(span - 1e-9, 0.)).astype(int) + 8
    raw_shape[:2] += 1 - (raw_shape[:2] % 2)
    shape = tuple(int(n) for n in raw_shape)
    origin = low - 3.5 * s
    origin[:2] = 0.5 * (low[:2] + high[:2]) - 0.5 * (np.asarray(shape[:2], dtype=float) - 1.) * s
    # Round only dimensionless grid coordinates to remove rotation roundoff
    # on integer scan lines. Never merge vertices or relax intersection QC.
    top = _roof(np.round((v - origin) / s, 10), f, shape[:2])
    seen = np.isfinite(top)
    if not seen.any():
        raise MeshError("Không có bề mặt nhai để chiếu")
    # Close one-cell raster gaps. Interpolate missing roof samples from the
    # nearest visible column and antialias the silhouette at grid resolution.
    footprint = ndi.binary_fill_holes(ndi.binary_closing(seen))
    side = ndi.gaussian_filter(0.5 - footprint.astype(float), 0.75)
    idx = ndi.distance_transform_edt(~seen, return_distances=False, return_indices=True)
    top = ndi.gaussian_filter(top[tuple(idx)], 0.6)
    z = np.arange(shape[2])
    phi = _clean_iso_field(np.maximum(np.maximum(z - top[..., None], 3.5 - z), 2 * side[..., None]))
    outer = mesh_offset.iso_surface(phi * s, s, np.zeros(3))
    if outer.euler != 2:
        raise MeshError("Hình chiếu IOS không tạo thành một đế đơn")
    return outer, origin, shape


def _hollow(v, f, wall, base, iterations, fraction, up, removed, *, _bedges=None):
    frame = _frame(v, f, up, _bedges=_bedges)
    rot_inv = np.eye(4)
    rot_inv[:3, :3] = frame[:3, :3].T
    frames.assert_rigid(rot_inv)
    # Subtract frame origin before pure rotation to cancel ||t|| = 1000 mm drift.
    local = frames.apply(rot_inv, v - frame[:3, 3])
    s = min(wall / 3., max(base, wall / 6.), 0.5)
    extents = np.ptp(local, axis=0) + [0., 0., base]
    # Scale-aware slack: a flat slab must be rejected here with the same
    # message at identity and after an SE(3) transform of ~1000 mm.
    tol = 1e-9 * max(1.0, float(np.linalg.norm(frame[:3, 3])), float(np.max(extents)))
    if min(extents) <= 2.0 * wall + tol:
        raise MeshError("Không đủ chỗ cho hai thành và khoang rỗng")
    outer, origin, shape = _envelope(local, f, base, s)
    grid = mesh_offset.signed_distance_grid(
        outer.vertices, outer.faces, origin=np.zeros(3), shape=shape, spacing_mm=s, band_mm=wall + 2*s)
    phi_outer = grid.phi.astype(float)
    inner = phi_outer + wall
    # Open the widest part of the cavity floor. End the drill *inside*
    # the cavity, so it cannot perforate the occlusal surface.
    level = int(np.ceil(3.5 + wall/s)) + 1
    if level >= shape[2] or not np.any(inner[:, :, level] < 0):
        raise MeshError("Thành quá dày hoặc đế không đủ sâu để thoát nhựa")
    clearance = ndi.distance_transform_edt(inner[:, :, level] < 0)
    c_max = float(clearance.max())
    pts = np.argwhere(clearance >= c_max - 1e-6)
    ic, jc = pts.mean(axis=0)
    c_center = float(ndi.map_coordinates(clearance, [[ic], [jc]], order=1)[0])
    if (c_center >= c_max - 0.5
            and float(ndi.map_coordinates(inner[:, :, level], [[ic], [jc]], order=1)[0]) < 0.):
        c_eff = min(c_max, c_center)
    else:
        d2 = (pts[:, 0] - ic) ** 2 + (pts[:, 1] - jc) ** 2
        near = pts[d2 <= float(d2.min()) + 1e-6]
        if len(near) == 1:
            ic, jc = float(near[0, 0]), float(near[0, 1])
        else:
            near_local = origin + np.column_stack([near, np.full(len(near), level, dtype=float)]) * s
            near_rel = near_local - near_local.mean(axis=0)
            picked = _pick_canonical_direction(near_rel)
            norms = np.linalg.norm(near_rel, axis=1, keepdims=True)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                best = int(np.argmax((near_rel / np.maximum(norms, 1e-12)) @ picked))
            ic, jc = float(near[best, 0]), float(near[best, 1])
        c_eff = c_max
    radius = min(wall, (c_eff - 1) * s / 2.)
    if radius < 1.5 * s:
        raise MeshError("Khoang quá nhỏ cho lỗ thoát nhựa")
    x, y = np.ogrid[:shape[0], :shape[1]]
    drill = np.maximum((np.hypot(x - ic, y - jc) * s - radius)[..., None],
                       (np.arange(shape[2]) - level) * s)
    shell_phi = _clean_iso_field(np.maximum(phi_outer, -np.minimum(inner, drill)) / s) * s
    shell = mesh_offset.iso_surface(shell_phi, s, np.zeros(3))
    if shell.euler != 2:
        raise MeshError("Khoang rỗng không thông duy nhất với đế")
    z_base_local = float(shell.vertices[:, 2].min())
    fixed = np.flatnonzero(shell.vertices[:, 2] <= z_base_local + 1e-6 * s)
    local_to_lps = frame.copy()
    local_to_lps[:3, 3] = frames.apply(frame, origin)[0]
    frames.assert_rigid(local_to_lps)
    n_plate = (float(frame[0, 2]), float(frame[1, 2]), float(frame[2, 2]))
    drain_pt = tuple(
        float(c)
        for c in frames.apply(
            local_to_lps,
            np.array([[float(ic) * s, float(jc) * s, z_base_local]], dtype=np.float64),
        )[0]
    )
    mesh = _finish(shell.vertices, shell.faces, iterations, fraction, s/4, fixed=fixed, frame=local_to_lps)
    if mesh.topology.n_components != 1:
        raise MeshError("Mẫu in còn mảnh rời")
    # Sample FINAL inner vertices against FINAL exterior triangles, excluding
    # the drain transition and drain bore wall on both sheets.
    v_metric = mesh.vertices_lps - local_to_lps[:3, 3]
    coords = (frames.apply(rot_inv, v_metric) / s).T
    depth = -ndi.map_coordinates(phi_outer, coords, order=1)
    bore = ndi.map_coordinates(drill, coords, order=1)
    inside = (depth > wall - s) & (bore > s)
    ext_vert = (depth < s) & (bore > s)
    outside = mesh.faces[ext_vert[mesh.faces].all(axis=1)]
    if not inside.any() or not len(outside):
        raise MeshError("Thiếu mẫu đo bề dày")
    minimum = _min_unsigned_distance_fast(v_metric, outside, v_metric[inside])
    if not np.isfinite(minimum) or minimum <= 0:
        raise MeshError("Không đo được bề dày")
    return PrintModel(
        mesh.vertices_lps,
        mesh.faces,
        mesh.topology,
        mesh.self_intersections,
        wall_mm=wall,
        min_wall_mm=minimum,
        spacing_mm=s,
        drain_radius_mm=radius,
        removed_scan_faces=removed,
        build_plate_normal_lps=n_plate,
        base_plane_point_lps=drain_pt,
        drain_center_lps=drain_pt,
    )


def hollow_print_model(vertices_lps, faces, *, wall_mm=None, base_offset_mm=4., smooth_iterations=0,
                       decimate_fraction=0., up_lps=None, prepare_open_ios=False):
    """Single-drain hollow model. Open IOS repair is explicit and counted.

    On raw open scans discard exact duplicates, small detached pieces and
    both incident faces of each intersection before projecting the roof.
    No such repair on closed meshes or by default. Never edit the source.
    """
    if not isinstance(prepare_open_ios, bool):
        raise MeshError("prepare_open_ios phải là bool")
    wall = _number(wall_mm, "wall_mm")
    base = _number(base_offset_mm, "base_offset_mm")
    _options(smooth_iterations, decimate_fraction)
    try:
        v, f = _check_mesh(vertices_lps, faces)
        original = len(f)
        if prepare_open_ios:
            v, f, _ = ios_close._weld_exact(v, f)
            if not len(_boundary_edges(f, len(v))):
                raise MeshError("Chỉ chuẩn bị IOS hở")
            preset = ios_close.load_preset(ios_close.default_preset_path())
            parts = remove_small_components(v, f, min_faces=preset.min_component_faces)
            v, f = parts.vertices, parts.faces
            v_si = v - np.median(v, axis=0)
            count, _, pairs = _self_intersections_fast(v_si, f, check_patch=True, return_pairs=True)
            if count:
                parts = remove_small_components(v, np.delete(f, np.unique(pairs), axis=0),
                                                min_faces=preset.min_component_faces)
                v, f = parts.vertices, parts.faces
        else:
            v_si = v - np.median(v, axis=0)
            if (_self_intersections_fast(v_si, f, check_patch=True)[0]
                    or _self_intersections_fast(v, f, check_patch=True)[0]):
                raise MeshError("Đầu vào tự giao")
        report = mesh_topology_report(v, f)
        if (report.n_components != 1 or report.n_nonmanifold_edges or report.n_unreferenced_vertices
                or not report.is_oriented
                or report.n_zero_area_faces or report.n_index_degenerate_faces or len(f) < 2):
            raise MeshError("Thiếu hoặc sai dữ liệu IOS")
        bedges = _boundary_edges(f, len(v))
        return _hollow(v, f, wall, base, smooth_iterations, decimate_fraction, up_lps,
                       original - len(f), _bedges=bedges)
    except (frames.FrameError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
        raise MeshError(f"Không dựng được mẫu in: {exc}") from exc


build_hollow_model = hollow_print_model


# =============================================================================
# V2-90 (BSP-M8): Hollow Print Readiness, Drain-Vent Connectivity & Articulator Mounts
# =============================================================================

_MAX_PRINT_QC_ITEMS: int = 1024
_MAX_MESH_LIST_ROWS: int = 500_000
_MAX_FINITE_MAGNITUDE: float = 1e50
_STRICT_ID_RE = re.compile(r"\A[A-Z0-9_-]{1,16}\Z", re.ASCII)
_PHI_ID_DIGIT_RUN_RE = re.compile(r"\d{9,}", re.ASCII)
_PHI_ID_UNANCHORED_RE = re.compile(
    r"(?:PATIENT|MRN|HOUNSFIELD|MISCH|LEKHOLM|ZARB|CCCD|CMND|BENH[_-]?NHAN|HO[_-]?(?:VA[_-]?)?TEN|NGAY[_-]?SINH|BIRTH[_-]?DATE|ACCESSION|STUDY[_-]?ID|EMAIL|PHONE|GRAY[_-]?VAL|GRAYVALUE)",
    re.ASCII,
)
_PHI_ID_DELIMITED_RE = re.compile(
    r"(?:^|[\W_0-9])(?:HU|BN|DOB|SDT|SSN|MRN|CCCD|CMND|GV)(?:$|[\W_0-9])|(?:^|[\W_0-9])D[_-]*[1-4](?:$|[\W_0-9])",
    re.ASCII,
)
_FORBIDDEN_ID_LITERALS = frozenset({"NAN", "INF", "INFINITY", "TRUE", "FALSE", "NONE", "NULL"})

_BASE_CONTACT_COS_MIN: float = 0.995
_BASE_PATCH_COS_MIN: float = 0.75
_OPPOSING_WALL_DOT_MAX: float = -0.55
_CAVITY_OPPOSING_DOT_MAX: float = -0.5
_RAY_HIT_EPS_MM: float = 1e-6
_AREA_EPS_MM2: float = 1e-12
_BARY_EPS: float = 1e-9

_ARTICULATOR_MOUNT_FIELDS = frozenset({"mount_id", "center_lps", "radius_mm"})
_DRAIN_HOLE_FIELDS = frozenset({"hole_id", "center_lps", "radius_mm", "axis_lps", "depth_mm"})
_HOLLOW_PRINT_QC_FIELDS = frozenset(
    {
        "is_hollow",
        "min_wall_thickness_mm",
        "min_base_contact_area_mm2",
        "max_base_planarity_tol_mm",
        "min_drain_radius_mm",
        "min_mount_edge_margin_mm",
        "build_plate_normal_lps",
        "base_face_count",
        "base_contact_area_mm2",
        "base_planarity_error_mm",
        "measured_min_wall_thickness_mm",
        "drain_hole_count",
        "valid_drain_hole_count",
        "cavity_count",
        "vented_cavity_count",
        "drain_mount_overlap_count",
        "articulator_mount_count",
        "mount_overlap_pair_count",
        "min_mount_pair_clearance_mm",
        "min_mount_edge_margin_measured_mm",
        "mount_all_on_base",
        "drain_hole_ids",
        "drain_holes",
        "articulator_mount_ids",
        "articulator_mounts",
        "base_planarity_ok",
        "base_contact_area_ok",
        "wall_thickness_ok",
        "suction_cup_relief_ok",
        "mount_pairwise_non_overlap_ok",
        "mount_edge_margin_ok",
        "overall_status",
        "failed_checks",
        "status",
        "review_status",
        "requires_doctor_confirmation",
    }
)


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, (bool, np.bool_))


def _validate_strict_ascii_id(value: Any, label: str) -> str:
    """Validate plain str IDs strictly against ^[A-Z0-9_-]{1,16}$ with 0 PHI/F06 echo."""
    from .bone_quality import BoneQualityError, reject_quantitative_density

    if type(value) is not str:
        raise PrintModelError(f"{label} must be a plain str")
    if _STRICT_ID_RE.fullmatch(value) is None:
        raise PrintModelError(f"{label} must strictly match ^[A-Z0-9_-]{{1,16}}$ without PHI or paths")
    stripped_digits = re.sub(r"[_-]", "", value)
    if (
        value in _FORBIDDEN_ID_LITERALS
        or _PHI_ID_DIGIT_RUN_RE.search(stripped_digits) is not None
        or _PHI_ID_UNANCHORED_RE.search(value) is not None
        or _PHI_ID_DELIMITED_RE.search(value) is not None
    ):
        raise PrintModelError(f"{label} rejected by PHI/F06/literal safety policy")
    try:
        reject_quantitative_density(value, _path=label)
    except BoneQualityError:
        raise PrintModelError(f"{label} rejected by F06 quantitative density policy") from None
    return value


def _strict_real(
    value: Any,
    label: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> float:
    if _is_bool_scalar(value) or not isinstance(value, Real):
        raise PrintModelError(f"{label} must be a finite real number")
    try:
        out = float(value)
    except (OverflowError, ValueError, TypeError) as exc:
        raise PrintModelError(f"{label} cannot be converted to finite float") from exc
    if not math.isfinite(out) or abs(out) > _MAX_FINITE_MAGNITUDE:
        raise PrintModelError(f"{label} must be finite and within safe numeric bounds")
    if not allow_negative and out < 0.0:
        raise PrintModelError(f"{label} must be non-negative")
    if not allow_zero and not allow_negative and out == 0.0:
        raise PrintModelError(f"{label} must be strictly positive")
    return 0.0 if out == 0.0 else out


def _reject_nested_bools(obj: Any, label: str, *, depth: int = 0, max_depth: int = 8) -> None:
    if depth > max_depth:
        raise PrintModelError(f"{label} nested too deeply")
    if _is_bool_scalar(obj):
        raise PrintModelError(f"{label} must not contain bool values")
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind == "b":
            raise PrintModelError(f"{label} must not have bool dtype")
        if obj.dtype == object:
            if obj.size > _MAX_MESH_LIST_ROWS * 3:
                raise PrintModelError(f"{label} exceeds safe element bound")
            for item in obj.flat:
                _reject_nested_bools(item, label, depth=depth + 1, max_depth=max_depth)
        return
    if isinstance(obj, (str, bytes, bytearray, Mapping)):
        raise PrintModelError(f"{label} must be a numeric sequence")
    if isinstance(obj, Iterable):
        count = 0
        for item in obj:
            count += 1
            if count > _MAX_MESH_LIST_ROWS:
                raise PrintModelError(f"{label} exceeds safe iteration bound")
            _reject_nested_bools(item, label, depth=depth + 1, max_depth=max_depth)


def _strict_vec3_tuple(value: Any, label: str) -> Tuple[float, float, float]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Iterable):
        raise PrintModelError(f"{label} must be a 3-element numeric vector")
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "b":
            raise PrintModelError(f"{label} must not contain bool values")
        if value.ndim != 1 or value.shape[0] != 3:
            raise PrintModelError(f"{label} must have shape (3,)")
        items = list(value)
    else:
        items = []
        for idx, item in enumerate(value):
            if idx >= 3:
                raise PrintModelError(f"{label} must have exactly 3 elements")
            items.append(item)
        if len(items) != 3:
            raise PrintModelError(f"{label} must have exactly 3 elements")
    coords: List[float] = []
    for item in items:
        if isinstance(item, (Iterable, np.ndarray)) and not isinstance(item, (str, bytes, bytearray)):
            raise PrintModelError(f"{label} must be a flat 3-element vector")
        coords.append(_strict_real(item, label, allow_zero=True, allow_negative=True))
    return (coords[0], coords[1], coords[2])


def _strict_unit_vec3(value: Any, label: str) -> np.ndarray:
    vec = np.asarray(_strict_vec3_tuple(value, label), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        norm = float(np.linalg.norm(vec))
        if not math.isfinite(norm) or norm <= 0.0:
            raise PrintModelError(f"{label} must be a non-zero finite vector")
        unit = vec / norm
    if not np.all(np.isfinite(unit)):
        raise PrintModelError(f"{label} normalization produced non-finite values")
    return unit


def _validate_qc_mesh(vertices_lps: Any, faces: Any) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(vertices_lps, (str, bytes, bytearray, Mapping)) or not isinstance(vertices_lps, Iterable):
        raise PrintModelError("mesh_vertices_lps must be a (N, 3) numeric array")
    if isinstance(faces, (str, bytes, bytearray, Mapping)) or not isinstance(faces, Iterable):
        raise PrintModelError("mesh_faces must be a (M, 3) integer array")

    if isinstance(vertices_lps, np.ndarray):
        if vertices_lps.dtype.kind == "b":
            raise PrintModelError("mesh_vertices_lps must not have bool dtype")
        if vertices_lps.dtype == object:
            _reject_nested_bools(vertices_lps, "mesh_vertices_lps")
        elif vertices_lps.dtype.kind not in ("i", "u", "f"):
            raise PrintModelError("mesh_vertices_lps must have real numeric dtype")
        if vertices_lps.ndim != 2 or vertices_lps.shape[1] != 3:
            raise PrintModelError("mesh_vertices_lps must have shape (N, 3)")
        try:
            v = np.asarray(vertices_lps, dtype=np.float64)
        except (OverflowError, ValueError, TypeError) as exc:
            raise PrintModelError("mesh_vertices_lps cannot be converted to float64") from exc
    else:
        rows_v: List[Tuple[float, float, float]] = []
        for idx, row in enumerate(vertices_lps):
            if idx >= _MAX_MESH_LIST_ROWS:
                raise PrintModelError("mesh_vertices_lps exceeds safe row bound")
            rows_v.append(_strict_vec3_tuple(row, "mesh_vertices_lps"))
        v = np.asarray(rows_v, dtype=np.float64).reshape(-1, 3)

    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 4:
        raise PrintModelError("mesh_vertices_lps must contain at least 4 vertices of shape (N, 3)")
    if not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > _MAX_FINITE_MAGNITUDE:
        raise PrintModelError("mesh_vertices_lps contains non-finite or out-of-range coordinates")

    nv = len(v)
    if isinstance(faces, np.ndarray):
        if faces.dtype.kind == "b":
            raise PrintModelError("mesh_faces must not have bool dtype")
        if faces.dtype == object:
            _reject_nested_bools(faces, "mesh_faces")
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise PrintModelError("mesh_faces must have shape (M, 3)")
            rows_f: List[Tuple[int, int, int]] = []
            for row in faces:
                tri: List[int] = []
                for elem in row:
                    if _is_bool_scalar(elem) or not isinstance(elem, (int, np.integer)):
                        raise PrintModelError("mesh_faces indices must be strict integers")
                    ival = int(elem)
                    if ival < 0 or ival >= nv:
                        raise PrintModelError("mesh_faces index out of range")
                    tri.append(ival)
                rows_f.append((tri[0], tri[1], tri[2]))
            f = np.asarray(rows_f, dtype=np.int64).reshape(-1, 3)
        else:
            if not np.issubdtype(faces.dtype, np.integer):
                raise PrintModelError("mesh_faces must have integer dtype")
            if faces.ndim != 2 or faces.shape[1] != 3:
                raise PrintModelError("mesh_faces must have shape (M, 3)")
            try:
                f = np.asarray(faces, dtype=np.int64)
            except (OverflowError, ValueError, TypeError) as exc:
                raise PrintModelError("mesh_faces cannot be converted to int64") from exc
    else:
        rows_f = []
        for idx, row in enumerate(faces):
            if idx >= _MAX_MESH_LIST_ROWS:
                raise PrintModelError("mesh_faces exceeds safe row bound")
            if isinstance(row, (str, bytes, bytearray, Mapping)) or not isinstance(row, Iterable):
                raise PrintModelError("mesh_faces rows must be 3-element integer sequences")
            tri = []
            for j, elem in enumerate(row):
                if j >= 3:
                    raise PrintModelError("mesh_faces rows must have exactly 3 indices")
                if _is_bool_scalar(elem) or not isinstance(elem, (int, np.integer)):
                    raise PrintModelError("mesh_faces indices must be strict integers")
                try:
                    ival = int(elem)
                except (OverflowError, ValueError, TypeError) as exc:
                    raise PrintModelError("mesh_faces index overflow") from exc
                if ival < 0 or ival >= nv:
                    raise PrintModelError("mesh_faces index out of range")
                tri.append(ival)
            if len(tri) != 3:
                raise PrintModelError("mesh_faces rows must have exactly 3 indices")
            rows_f.append((tri[0], tri[1], tri[2]))
        f = np.asarray(rows_f, dtype=np.int64).reshape(-1, 3)

    if f.ndim != 2 or f.shape[1] != 3 or len(f) < 4:
        raise PrintModelError("mesh_faces must contain at least 4 triangles of shape (M, 3)")
    if int(f.min()) < 0 or int(f.max()) >= nv:
        raise PrintModelError("mesh_faces contains out-of-bounds vertex indices")
    return v, f


@dataclass(frozen=True)
class ArticulatorMountSpec:
    """Articulator mount socket footprint on the model base in CBCT_LPS (mm)."""

    mount_id: str
    center_lps: Tuple[float, float, float]
    radius_mm: float

    def __post_init__(self) -> None:
        if type(self) is not ArticulatorMountSpec:
            raise PrintModelError("ArticulatorMountSpec subclasses are forbidden")
        clean_id = _validate_strict_ascii_id(self.mount_id, "mount_id")
        clean_center = _strict_vec3_tuple(self.center_lps, "center_lps")
        clean_radius = _strict_real(self.radius_mm, "radius_mm", allow_zero=False)
        object.__setattr__(self, "mount_id", clean_id)
        object.__setattr__(self, "center_lps", clean_center)
        object.__setattr__(self, "radius_mm", clean_radius)
        ArticulatorMountSpec.validate(self)

    def validate(self) -> None:
        if type(self) is not ArticulatorMountSpec:
            raise PrintModelError("ArticulatorMountSpec subclasses are forbidden")
        if set(self.__dict__.keys()) != _ARTICULATOR_MOUNT_FIELDS:
            raise PrintModelError("ArticulatorMountSpec contains unexpected or missing attributes")
        _validate_strict_ascii_id(self.mount_id, "mount_id")
        if (
            type(self.center_lps) is not tuple
            or len(self.center_lps) != 3
            or any(type(c) is not float or not math.isfinite(c) or abs(c) > _MAX_FINITE_MAGNITUDE for c in self.center_lps)
        ):
            raise PrintModelError("ArticulatorMountSpec.center_lps must be a 3-tuple of finite floats")
        if (
            type(self.radius_mm) is not float
            or not math.isfinite(self.radius_mm)
            or self.radius_mm <= 0.0
            or abs(self.radius_mm) > _MAX_FINITE_MAGNITUDE
        ):
            raise PrintModelError("ArticulatorMountSpec.radius_mm must be a positive finite float")


@dataclass(frozen=True)
class DrainHoleSpec:
    """Resin drain / suction-cup relief vent specification in CBCT_LPS (mm)."""

    hole_id: str
    center_lps: Tuple[float, float, float]
    radius_mm: float
    axis_lps: Optional[Tuple[float, float, float]] = None
    depth_mm: Optional[float] = None

    def __post_init__(self) -> None:
        if type(self) is not DrainHoleSpec:
            raise PrintModelError("DrainHoleSpec subclasses are forbidden")
        clean_id = _validate_strict_ascii_id(self.hole_id, "hole_id")
        clean_center = _strict_vec3_tuple(self.center_lps, "center_lps")
        clean_radius = _strict_real(self.radius_mm, "radius_mm", allow_zero=False)
        clean_axis: Optional[Tuple[float, float, float]] = None
        if self.axis_lps is not None:
            u = _strict_unit_vec3(self.axis_lps, "axis_lps")
            clean_axis = (float(u[0]), float(u[1]), float(u[2]))
        clean_depth: Optional[float] = None
        if self.depth_mm is not None:
            clean_depth = _strict_real(self.depth_mm, "depth_mm", allow_zero=False)
        object.__setattr__(self, "hole_id", clean_id)
        object.__setattr__(self, "center_lps", clean_center)
        object.__setattr__(self, "radius_mm", clean_radius)
        object.__setattr__(self, "axis_lps", clean_axis)
        object.__setattr__(self, "depth_mm", clean_depth)
        DrainHoleSpec.validate(self)

    def validate(self) -> None:
        if type(self) is not DrainHoleSpec:
            raise PrintModelError("DrainHoleSpec subclasses are forbidden")
        if set(self.__dict__.keys()) != _DRAIN_HOLE_FIELDS:
            raise PrintModelError("DrainHoleSpec contains unexpected or missing attributes")
        _validate_strict_ascii_id(self.hole_id, "hole_id")
        if (
            type(self.center_lps) is not tuple
            or len(self.center_lps) != 3
            or any(type(c) is not float or not math.isfinite(c) or abs(c) > _MAX_FINITE_MAGNITUDE for c in self.center_lps)
        ):
            raise PrintModelError("DrainHoleSpec.center_lps must be a 3-tuple of finite floats")
        if (
            type(self.radius_mm) is not float
            or not math.isfinite(self.radius_mm)
            or self.radius_mm <= 0.0
            or abs(self.radius_mm) > _MAX_FINITE_MAGNITUDE
        ):
            raise PrintModelError("DrainHoleSpec.radius_mm must be a positive finite float")
        if self.axis_lps is not None:
            if (
                type(self.axis_lps) is not tuple
                or len(self.axis_lps) != 3
                or any(type(c) is not float or not math.isfinite(c) for c in self.axis_lps)
            ):
                raise PrintModelError("DrainHoleSpec.axis_lps must be None or a finite unit 3-tuple")
            anorm = float(np.linalg.norm(np.asarray(self.axis_lps, dtype=np.float64)))
            if not math.isfinite(anorm) or abs(anorm - 1.0) > 1e-6:
                raise PrintModelError("DrainHoleSpec.axis_lps must have unit norm")
        if self.depth_mm is not None:
            if (
                type(self.depth_mm) is not float
                or not math.isfinite(self.depth_mm)
                or self.depth_mm <= 0.0
                or abs(self.depth_mm) > _MAX_FINITE_MAGNITUDE
            ):
                raise PrintModelError("DrainHoleSpec.depth_mm must be None or a positive finite float")


def _base_planar_dist_3d(a_lps: Tuple[float, float, float], b_lps: Tuple[float, float, float], n_hat: np.ndarray) -> float:
    diff = np.asarray(a_lps, dtype=np.float64) - np.asarray(b_lps, dtype=np.float64)
    proj = diff - float(diff @ n_hat) * n_hat
    d = float(np.linalg.norm(proj))
    if not math.isfinite(d):
        raise PrintModelError("Non-finite planar distance")
    return d


@dataclass(frozen=True)
class HollowPrintReadinessQC:
    """Tamper-proof SE(3)-invariant QC report for hollow print models and articulator mounts."""

    is_hollow: bool
    min_wall_thickness_mm: float
    min_base_contact_area_mm2: float
    max_base_planarity_tol_mm: float
    min_drain_radius_mm: float
    min_mount_edge_margin_mm: float
    build_plate_normal_lps: Tuple[float, float, float]
    base_face_count: int
    base_contact_area_mm2: float
    base_planarity_error_mm: float
    measured_min_wall_thickness_mm: float
    drain_hole_count: int
    valid_drain_hole_count: int
    cavity_count: int
    vented_cavity_count: int
    drain_mount_overlap_count: int
    articulator_mount_count: int
    mount_overlap_pair_count: int
    min_mount_pair_clearance_mm: Optional[float]
    min_mount_edge_margin_measured_mm: Optional[float]
    mount_all_on_base: bool
    drain_hole_ids: Tuple[str, ...]
    drain_holes: Tuple[DrainHoleSpec, ...]
    articulator_mount_ids: Tuple[str, ...]
    articulator_mounts: Tuple[ArticulatorMountSpec, ...]
    base_planarity_ok: bool
    base_contact_area_ok: bool
    wall_thickness_ok: bool
    suction_cup_relief_ok: bool
    mount_pairwise_non_overlap_ok: bool
    mount_edge_margin_ok: bool
    overall_status: str
    failed_checks: Tuple[str, ...]
    status: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        HollowPrintReadinessQC.validate(self)

    def validate(self) -> None:
        if type(self) is not HollowPrintReadinessQC:
            raise PrintModelError("HollowPrintReadinessQC subclasses are forbidden")
        if set(self.__dict__.keys()) != _HOLLOW_PRINT_QC_FIELDS:
            raise PrintModelError("HollowPrintReadinessQC contains unexpected or missing attributes")

        if type(self.status) is not str or self.status != "ESTIMATED":
            raise PrintModelError("HollowPrintReadinessQC.status must be 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise PrintModelError("HollowPrintReadinessQC.review_status must be 'draft_ai'")
        if self.requires_doctor_confirmation is not True:
            raise PrintModelError("HollowPrintReadinessQC.requires_doctor_confirmation must be True")

        for bfield in (
            "is_hollow",
            "mount_all_on_base",
            "base_planarity_ok",
            "base_contact_area_ok",
            "wall_thickness_ok",
            "suction_cup_relief_ok",
            "mount_pairwise_non_overlap_ok",
            "mount_edge_margin_ok",
        ):
            if type(getattr(self, bfield)) is not bool:
                raise PrintModelError(f"HollowPrintReadinessQC.{bfield} must be a strict bool")

        for ifield in (
            "base_face_count",
            "drain_hole_count",
            "valid_drain_hole_count",
            "cavity_count",
            "vented_cavity_count",
            "drain_mount_overlap_count",
            "articulator_mount_count",
            "mount_overlap_pair_count",
        ):
            val = getattr(self, ifield)
            if type(val) is not int or val < 0:
                raise PrintModelError(f"HollowPrintReadinessQC.{ifield} must be a non-negative int")

        for ffield, strict_pos in (
            ("min_wall_thickness_mm", True),
            ("min_base_contact_area_mm2", True),
            ("max_base_planarity_tol_mm", False),
            ("min_drain_radius_mm", True),
            ("min_mount_edge_margin_mm", False),
            ("base_contact_area_mm2", False),
            ("base_planarity_error_mm", False),
            ("measured_min_wall_thickness_mm", True),
        ):
            val = getattr(self, ffield)
            if type(val) is not float or not math.isfinite(val) or abs(val) > _MAX_FINITE_MAGNITUDE:
                raise PrintModelError(f"HollowPrintReadinessQC.{ffield} must be a finite float")
            if val < 0.0 or (strict_pos and val <= 0.0):
                raise PrintModelError(f"HollowPrintReadinessQC.{ffield} out of domain")

        if (
            type(self.build_plate_normal_lps) is not tuple
            or len(self.build_plate_normal_lps) != 3
            or any(type(c) is not float or not math.isfinite(c) for c in self.build_plate_normal_lps)
        ):
            raise PrintModelError("HollowPrintReadinessQC.build_plate_normal_lps must be a finite unit 3-tuple")
        n_hat = np.asarray(self.build_plate_normal_lps, dtype=np.float64)
        n_norm = float(np.linalg.norm(n_hat))
        if not math.isfinite(n_norm) or abs(n_norm - 1.0) > 1e-6:
            raise PrintModelError("HollowPrintReadinessQC.build_plate_normal_lps must have unit norm")

        if type(self.drain_holes) is not tuple or len(self.drain_holes) != self.drain_hole_count:
            raise PrintModelError("HollowPrintReadinessQC.drain_holes length mismatch")
        if len(self.drain_holes) > _MAX_PRINT_QC_ITEMS:
            raise PrintModelError("HollowPrintReadinessQC.drain_holes exceeds cap")
        if type(self.drain_hole_ids) is not tuple or len(self.drain_hole_ids) != self.drain_hole_count:
            raise PrintModelError("HollowPrintReadinessQC.drain_hole_ids length mismatch")
        seen_dids = set()
        for dh, did in zip(self.drain_holes, self.drain_hole_ids):
            if type(dh) is not DrainHoleSpec:
                raise PrintModelError("HollowPrintReadinessQC.drain_holes element must be exact DrainHoleSpec")
            DrainHoleSpec.validate(dh)
            _validate_strict_ascii_id(did, "drain_hole_id")
            if dh.hole_id != did or did in seen_dids:
                raise PrintModelError("HollowPrintReadinessQC.drain_hole_ids inconsistent or duplicate")
            seen_dids.add(did)

        if type(self.articulator_mounts) is not tuple or len(self.articulator_mounts) != self.articulator_mount_count:
            raise PrintModelError("HollowPrintReadinessQC.articulator_mounts length mismatch")
        if len(self.articulator_mounts) > _MAX_PRINT_QC_ITEMS:
            raise PrintModelError("HollowPrintReadinessQC.articulator_mounts exceeds cap")
        if type(self.articulator_mount_ids) is not tuple or len(self.articulator_mount_ids) != self.articulator_mount_count:
            raise PrintModelError("HollowPrintReadinessQC.articulator_mount_ids length mismatch")
        seen_mids = set()
        for ms, mid in zip(self.articulator_mounts, self.articulator_mount_ids):
            if type(ms) is not ArticulatorMountSpec:
                raise PrintModelError("HollowPrintReadinessQC.articulator_mounts element must be exact ArticulatorMountSpec")
            ArticulatorMountSpec.validate(ms)
            _validate_strict_ascii_id(mid, "articulator_mount_id")
            if ms.mount_id != mid or mid in seen_mids:
                raise PrintModelError("HollowPrintReadinessQC.articulator_mount_ids inconsistent or duplicate")
            seen_mids.add(mid)

        # Independently cross-verify pairwise mount clearances & drain-mount overlaps
        exp_mount_overlaps = 0
        exp_min_pair_clear: Optional[float] = None
        for i in range(len(self.articulator_mounts)):
            ma = self.articulator_mounts[i]
            for j in range(i + 1, len(self.articulator_mounts)):
                mb = self.articulator_mounts[j]
                clear = _base_planar_dist_3d(ma.center_lps, mb.center_lps, n_hat) - (ma.radius_mm + mb.radius_mm)
                if clear <= 0.0:
                    exp_mount_overlaps += 1
                if exp_min_pair_clear is None or clear < exp_min_pair_clear:
                    exp_min_pair_clear = clear
        if self.mount_overlap_pair_count != exp_mount_overlaps:
            raise PrintModelError("HollowPrintReadinessQC.mount_overlap_pair_count disagrees with articulator_mounts")
        if exp_min_pair_clear is None:
            if self.min_mount_pair_clearance_mm is not None:
                raise PrintModelError("min_mount_pair_clearance_mm must be None when < 2 mounts")
        else:
            if (
                type(self.min_mount_pair_clearance_mm) is not float
                or not math.isfinite(self.min_mount_pair_clearance_mm)
                or abs(self.min_mount_pair_clearance_mm - exp_min_pair_clear) > 1e-9 * max(1.0, abs(exp_min_pair_clear))
            ):
                raise PrintModelError("min_mount_pair_clearance_mm disagrees with articulator_mounts")

        exp_dm_overlaps = 0
        eligible_drains = 0
        for dh in self.drain_holes:
            has_conflict = False
            for ms in self.articulator_mounts:
                if _base_planar_dist_3d(dh.center_lps, ms.center_lps, n_hat) <= (dh.radius_mm + ms.radius_mm):
                    exp_dm_overlaps += 1
                    has_conflict = True
            if (not has_conflict) and (dh.radius_mm >= self.min_drain_radius_mm):
                eligible_drains += 1
        if self.drain_mount_overlap_count != exp_dm_overlaps:
            raise PrintModelError("drain_mount_overlap_count disagrees with drain_holes/articulator_mounts")
        if self.valid_drain_hole_count > eligible_drains:
            raise PrintModelError("valid_drain_hole_count exceeds geometrically eligible drains")
        if self.vented_cavity_count > self.cavity_count:
            raise PrintModelError("vented_cavity_count exceeds cavity_count")
        if self.is_hollow and self.cavity_count < 1:
            raise PrintModelError("cavity_count must be >= 1 when is_hollow is True")
        if self.vented_cavity_count > self.valid_drain_hole_count:
            raise PrintModelError("vented_cavity_count exceeds valid_drain_hole_count")
        if self.valid_drain_hole_count > 0 and self.vented_cavity_count < 1:
            raise PrintModelError("vented_cavity_count must be >= 1 when valid_drain_hole_count > 0")
        if (not self.is_hollow) and (self.valid_drain_hole_count != 0 or self.vented_cavity_count != 0):
            raise PrintModelError("Non-hollow model cannot report valid_drain_hole_count or vented_cavity_count > 0")

        if self.articulator_mount_count == 0:
            if self.min_mount_edge_margin_measured_mm is not None or self.mount_all_on_base is not True:
                raise PrintModelError("Empty articulator_mounts must have None edge margin and mount_all_on_base=True")
        else:
            if (
                type(self.min_mount_edge_margin_measured_mm) is not float
                or not math.isfinite(self.min_mount_edge_margin_measured_mm)
                or abs(self.min_mount_edge_margin_measured_mm) > _MAX_FINITE_MAGNITUDE
            ):
                raise PrintModelError("min_mount_edge_margin_measured_mm must be a finite float when mounts exist")
            if self.base_face_count == 0 and self.mount_all_on_base is True:
                raise PrintModelError("mount_all_on_base cannot be True when base_face_count is 0")
            if self.min_mount_edge_margin_measured_mm < 0.0 and self.mount_all_on_base is True:
                raise PrintModelError("mount_all_on_base cannot be True when min_mount_edge_margin_measured_mm < 0")

        if (self.base_face_count == 0) != (self.base_contact_area_mm2 == 0.0):
            raise PrintModelError("base_face_count and base_contact_area_mm2 zero-consistency mismatch")
        if self.base_face_count == 0 and self.base_planarity_error_mm == 0.0:
            raise PrintModelError("base_planarity_error_mm cannot be 0 when base_face_count is 0")

        # Independently cross-verify all 6 sub-check booleans and top-level status
        exp_base_planarity_ok = (self.base_face_count > 0) and (
            self.base_planarity_error_mm <= self.max_base_planarity_tol_mm
        )
        exp_base_contact_ok = (self.base_face_count > 0) and (
            self.base_contact_area_mm2 >= self.min_base_contact_area_mm2
        )
        exp_wall_ok = self.measured_min_wall_thickness_mm >= self.min_wall_thickness_mm
        exp_suction_ok = (
            (
                self.valid_drain_hole_count >= 1
                and self.vented_cavity_count == self.cavity_count
                and self.drain_mount_overlap_count == 0
            )
            if self.is_hollow
            else (self.drain_mount_overlap_count == 0)
        )
        exp_pair_ok = self.mount_overlap_pair_count == 0
        exp_margin_ok = (
            True
            if self.articulator_mount_count == 0
            else (
                self.mount_all_on_base
                and self.min_mount_edge_margin_measured_mm is not None
                and self.min_mount_edge_margin_measured_mm >= self.min_mount_edge_margin_mm
            )
        )

        if self.base_planarity_ok != exp_base_planarity_ok:
            raise PrintModelError("base_planarity_ok disagrees with measured planarity metrics")
        if self.base_contact_area_ok != exp_base_contact_ok:
            raise PrintModelError("base_contact_area_ok disagrees with measured contact area")
        if self.wall_thickness_ok != exp_wall_ok:
            raise PrintModelError("wall_thickness_ok disagrees with measured wall thickness")
        if self.suction_cup_relief_ok != exp_suction_ok:
            raise PrintModelError("suction_cup_relief_ok disagrees with drain/mount metrics")
        if self.mount_pairwise_non_overlap_ok != exp_pair_ok:
            raise PrintModelError("mount_pairwise_non_overlap_ok disagrees with mount overlaps")
        if self.mount_edge_margin_ok != exp_margin_ok:
            raise PrintModelError("mount_edge_margin_ok disagrees with mount edge margin")

        expected_failed: List[str] = []
        if not exp_base_planarity_ok:
            expected_failed.append("base_planarity")
        if not exp_base_contact_ok:
            expected_failed.append("base_contact_area")
        if not exp_wall_ok:
            expected_failed.append("wall_thickness")
        if not exp_suction_ok:
            expected_failed.append("suction_cup_relief")
        if not exp_pair_ok:
            expected_failed.append("mount_pairwise_non_overlap")
        if not exp_margin_ok:
            expected_failed.append("mount_edge_margin")

        if (
            type(self.failed_checks) is not tuple
            or not all(type(x) is str for x in self.failed_checks)
            or self.failed_checks != tuple(expected_failed)
        ):
            raise PrintModelError("failed_checks disagrees with sub-check verdicts")
        exp_overall = "PASS" if not expected_failed else "FAIL"
        if type(self.overall_status) is not str or self.overall_status != exp_overall:
            raise PrintModelError("overall_status disagrees with failed_checks")


def _coerce_drain_holes(drain_holes: Any) -> Tuple[DrainHoleSpec, ...]:
    if isinstance(drain_holes, (str, bytes, bytearray, Mapping)) or not isinstance(drain_holes, Iterable):
        raise PrintModelError("drain_holes must be an iterable of DrainHoleSpec or strict dicts")
    out: List[DrainHoleSpec] = []
    seen_ids = set()
    for idx, item in enumerate(drain_holes):
        if idx >= _MAX_PRINT_QC_ITEMS:
            raise PrintModelError(f"drain_holes exceeds maximum cap ({_MAX_PRINT_QC_ITEMS})")
        if type(item) is DrainHoleSpec:
            DrainHoleSpec.validate(item)
            spec = item
        elif isinstance(item, DrainHoleSpec):
            raise PrintModelError("DrainHoleSpec subclasses are forbidden")
        elif type(item) is dict:
            for k in item.keys():
                if type(k) is not str:
                    raise PrintModelError("drain_hole dict keys must be plain str")
            keys = set(item.keys())
            if not keys.issubset(_DRAIN_HOLE_FIELDS) or not {"center_lps", "radius_mm"}.issubset(keys):
                raise PrintModelError("drain_hole dict must contain center_lps and radius_mm (and optional hole_id/axis_lps/depth_mm)")
            hid = item["hole_id"] if "hole_id" in item else f"DRAIN_{idx + 1}"
            spec = DrainHoleSpec(
                hole_id=hid,
                center_lps=item["center_lps"],
                radius_mm=item["radius_mm"],
                axis_lps=item.get("axis_lps"),
                depth_mm=item.get("depth_mm"),
            )
        else:
            raise PrintModelError("Each drain_hole must be a DrainHoleSpec or plain dict")
        if spec.hole_id in seen_ids:
            raise PrintModelError("Duplicate drain hole ID detected")
        seen_ids.add(spec.hole_id)
        out.append(spec)
    return tuple(out)


def _coerce_articulator_mounts(articulator_mounts: Any) -> Tuple[ArticulatorMountSpec, ...]:
    if isinstance(articulator_mounts, (str, bytes, bytearray, Mapping)) or not isinstance(articulator_mounts, Iterable):
        raise PrintModelError("articulator_mounts must be an iterable of ArticulatorMountSpec")
    out: List[ArticulatorMountSpec] = []
    seen_ids = set()
    for idx, item in enumerate(articulator_mounts):
        if idx >= _MAX_PRINT_QC_ITEMS:
            raise PrintModelError(f"articulator_mounts exceeds maximum cap ({_MAX_PRINT_QC_ITEMS})")
        if type(item) is not ArticulatorMountSpec:
            raise PrintModelError("Each articulator mount must be an exact ArticulatorMountSpec")
        ArticulatorMountSpec.validate(item)
        if item.mount_id in seen_ids:
            raise PrintModelError("Duplicate articulator mount ID detected")
        seen_ids.add(item.mount_id)
        out.append(item)
    return tuple(out)


def _face_components_for_subset(sub_faces: np.ndarray) -> List[np.ndarray]:
    """Connected components (sharing vertices) of a subset of faces via CSR connected_components."""
    n_sub = len(sub_faces)
    if n_sub == 0:
        return []
    if n_sub == 1:
        return [np.array([0], dtype=np.int64)]
    uniq_v, inv = np.unique(sub_faces.ravel(), return_inverse=True)
    n_v = len(uniq_v)
    f_ids = np.repeat(np.arange(n_sub, dtype=np.int64), 3)
    v_ids = inv.astype(np.int64, copy=False) + n_sub
    rows = np.concatenate((f_ids, v_ids))
    cols = np.concatenate((v_ids, f_ids))
    data = np.ones(len(rows), dtype=np.int8)
    n_nodes = n_sub + n_v
    graph = csr_matrix((data, (rows, cols)), shape=(n_nodes, n_nodes))
    _, labels = _csgraph_connected_components(graph, directed=False, return_labels=True)
    f_labels = labels[:n_sub]
    order = np.argsort(f_labels, kind="mergesort")
    sorted_lbl = f_labels[order]
    breaks = np.flatnonzero(np.r_[True, sorted_lbl[1:] != sorted_lbl[:-1], True])
    return [order[breaks[i] : breaks[i + 1]] for i in range(len(breaks) - 1)]


def _subset_boundary_half_edges(sub_faces: np.ndarray, nv: int) -> np.ndarray:
    """Directed boundary half-edges (u, w) of a face subset whose reverse is absent."""
    if len(sub_faces) == 0:
        return np.empty((0, 2), dtype=np.int64)
    nv64 = np.int64(nv)
    u = np.concatenate((sub_faces[:, 0], sub_faces[:, 1], sub_faces[:, 2])).astype(np.int64, copy=False)
    w = np.concatenate((sub_faces[:, 1], sub_faces[:, 2], sub_faces[:, 0])).astype(np.int64, copy=False)
    k = u * nv64 + w
    rk_sorted = np.sort(w * nv64 + u)
    idx = np.searchsorted(rk_sorted, k)
    bmask = (idx == len(rk_sorted)) | (rk_sorted[np.minimum(idx, len(rk_sorted) - 1)] != k)
    if not np.any(bmask):
        return np.empty((0, 2), dtype=np.int64)
    return np.column_stack((u[bmask], w[bmask]))


def _trace_2d_boundary_loops(bedges: np.ndarray, pts_2d: np.ndarray) -> List[np.ndarray]:
    """Trace directed 2D boundary half-edges into closed vertex-index loops."""
    n_edges = len(bedges)
    if n_edges == 0:
        return []
    out_map: dict[int, List[int]] = {}
    for ei in range(n_edges):
        out_map.setdefault(int(bedges[ei, 0]), []).append(ei)
    used = np.zeros(n_edges, dtype=bool)
    loops: List[np.ndarray] = []
    for start_ei in range(n_edges):
        if used[start_ei]:
            continue
        loop_verts: List[int] = []
        cur_ei = start_ei
        prev_dir: Optional[np.ndarray] = None
        for _ in range(n_edges + 1):
            if used[cur_ei]:
                break
            used[cur_ei] = True
            u = int(bedges[cur_ei, 0])
            w = int(bedges[cur_ei, 1])
            loop_verts.append(u)
            edge_vec = pts_2d[w] - pts_2d[u]
            elen = float(np.hypot(edge_vec[0], edge_vec[1]))
            prev_dir = edge_vec / elen if elen > 0.0 else None
            cands = [cand for cand in out_map.get(w, ()) if not used[cand]]
            if not cands:
                break
            if len(cands) == 1 or prev_dir is None:
                cur_ei = cands[0]
            else:
                # Choose sharpest right turn deterministically in 2D (rotation-invariant, separates CW pinch loops)
                best_ei = cands[0]
                best_ang = math.inf
                for cand in cands:
                    nw = int(bedges[cand, 1])
                    dvec = pts_2d[nw] - pts_2d[w]
                    dlen = float(np.hypot(dvec[0], dvec[1]))
                    if dlen <= 0.0:
                        continue
                    dunit = dvec / dlen
                    ang = math.atan2(
                        float(prev_dir[0] * dunit[1] - prev_dir[1] * dunit[0]),
                        float(prev_dir[0] * dunit[0] + prev_dir[1] * dunit[1]),
                    )
                    if ang < best_ang:
                        best_ang = ang
                        best_ei = cand
                cur_ei = best_ei
        if len(loop_verts) >= 3:
            loops.append(np.asarray(loop_verts, dtype=np.int64))
    return loops


def _signed_area_2d(poly_2d: np.ndarray) -> float:
    if len(poly_2d) < 3:
        return 0.0
    c = poly_2d.mean(axis=0)
    p = poly_2d - c
    nxt = np.roll(p, -1, axis=0)
    return float(0.5 * np.sum(p[:, 0] * nxt[:, 1] - p[:, 1] * nxt[:, 0]))


def _point_to_segments_2d(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0:
        return math.inf
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    aq = q[None, :] - a
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t = np.where(ab2 > 0.0, np.sum(aq * ab, axis=1) / np.where(ab2 > 0.0, ab2, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[:, None] * ab
    d = np.linalg.norm(q[None, :] - closest, axis=1)
    return float(d.min())


def _point_in_triangles_2d(q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    if len(a) == 0:
        return False
    v0 = c - a
    v1 = b - a
    v2 = q[None, :] - a
    area2 = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    scale = np.sqrt(np.sum(v0 * v0, axis=1) * np.sum(v1 * v1, axis=1))
    valid = (scale > 1e-12) & (np.abs(area2) > 1e-10 * scale)
    if not np.any(valid):
        return False
    inv = np.where(valid, 1.0 / np.where(valid, area2, 1.0), 0.0)
    u = (v2[:, 0] * v1[:, 1] - v2[:, 1] * v1[:, 0]) * inv
    v = (v0[:, 0] * v2[:, 1] - v0[:, 1] * v2[:, 0]) * inv
    inside = valid & (u >= -_BARY_EPS) & (v >= -_BARY_EPS) & (u + v <= 1.0 + _BARY_EPS)
    return bool(np.any(inside))


def _point_in_loop_winding_2d(q: np.ndarray, poly_2d: np.ndarray) -> bool:
    """Rotationally invariant 2D point-in-polygon via exact signed winding angle."""
    if len(poly_2d) < 3:
        return False
    a = poly_2d - q[None, :]
    b = np.roll(a, -1, axis=0)
    # Point directly on a vertex or edge counts as inside
    ab = b - a
    ab2 = np.sum(ab * ab, axis=1)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        t = np.where(ab2 > 0.0, np.sum(-a * ab, axis=1) / np.where(ab2 > 0.0, ab2, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t[:, None] * ab
    if float(np.linalg.norm(closest, axis=1).min()) <= 1e-9:
        return True
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1]
    winding = float(np.sum(np.arctan2(cross, dot)))
    return abs(winding) > math.pi


def _build_leaf_clusters(
    tri_min: np.ndarray,
    tri_max: np.ndarray,
    centroids: np.ndarray,
    leaf_size: int = 32,
    *,
    pad: float = 1e-9,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition triangles into spatially coherent AABB leaf clusters via median split."""
    m = len(centroids)
    order = np.arange(m, dtype=np.int64)
    ranges: List[Tuple[int, int]] = []
    stack: List[Tuple[int, int]] = [(0, m)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= leaf_size:
            ranges.append((lo, hi))
            continue
        sub_idx = order[lo:hi]
        sub_c = centroids[sub_idx]
        spans = sub_c.max(axis=0) - sub_c.min(axis=0)
        axis = int(np.argmax(spans))
        mid = (lo + hi) // 2
        part = np.argpartition(sub_c[:, axis], mid - lo)
        order[lo:hi] = sub_idx[part]
        stack.append((lo, mid))
        stack.append((mid, hi))
    # DFS visits the right child first. Reduce in increasing offset order,
    # then restore the original leaf order for the next BVH level.
    bounds = np.asarray(ranges, dtype=np.int64)
    starts = bounds[::-1, 0]
    if starts.size > 1 and not bool(np.all(starts[1:] > starts[:-1])):
        raise PrintModelError("BVH leaf cluster starts must be strictly monotonic before reduceat")
    leaf_min = np.minimum.reduceat(tri_min[order], starts, axis=0)[::-1] - pad
    leaf_max = np.maximum.reduceat(tri_max[order], starts, axis=0)[::-1] + pad
    return order, bounds, leaf_min, leaf_max


def _build_super_boxes(
    leaf_min: np.ndarray,
    leaf_max: np.ndarray,
    group_size: int = 32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group consecutive padded leaf AABBs in DFS order into exact enclosing super-boxes."""
    k = len(leaf_min)
    if k == 0:
        return (
            np.empty((0, 2), dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty((0, 3), dtype=np.float64),
            np.empty((0, 3), dtype=np.float64),
        )
    starts = np.arange(0, k, group_size, dtype=np.int64)
    super_bounds = np.column_stack((starts, np.minimum(starts + group_size, k)))
    super_min = np.minimum.reduceat(leaf_min, starts, axis=0)
    super_max = np.maximum.reduceat(leaf_max, starts, axis=0)
    super_sizes = super_bounds[:, 1] - super_bounds[:, 0]
    return super_bounds, super_sizes, super_min, super_max


def _rays_hit_mesh_any_bvh(
    origins: np.ndarray,
    direction: np.ndarray,
    v_rel: np.ndarray,
    sub_faces: np.ndarray,
    *,
    t_min: float = _RAY_HIT_EPS_MM,
    leaf_pad: float = 1e-6,
) -> np.ndarray:
    """Exact batched boolean mask matching bool(_ray_hits_mesh_all(origins[i], direction, ...))."""
    n_rays = len(origins)
    hits = np.zeros(n_rays, dtype=bool)
    m = len(sub_faces)
    if n_rays == 0 or m == 0:
        return hits

    v0 = v_rel[sub_faces[:, 0]]
    v1 = v_rel[sub_faces[:, 1]]
    v2 = v_rel[sub_faces[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    d = np.asarray(direction, dtype=np.float64)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pvec_all = np.cross(d[None, :], e2)
        det_all = np.einsum("ij,ij->i", e1, pvec_all)
        non_par = np.abs(det_all) > 1e-15
        if not np.any(non_par):
            return hits
        np_idx = np.flatnonzero(non_par)
        v0_np = v0[np_idx]
        v1_np = v1[np_idx]
        v2_np = v2[np_idx]
        e1_np = e1[np_idx]
        e2_np = e2[np_idx]
        pvec_np = pvec_all[np_idx]
        inv_det_np = 1.0 / det_all[np_idx]

        m_np = len(np_idx)
        use_bvh = m_np > 128
        if use_bvh:
            tri_min = np.minimum(np.minimum(v0_np, v1_np), v2_np)
            tri_max = np.maximum(np.maximum(v0_np, v1_np), v2_np)
            centroids_np = (v0_np + v1_np + v2_np) * (1.0 / 3.0)
            max_span = float(np.max(tri_max - tri_min)) if m_np > 0 else 0.0
            eff_pad = max(float(leaf_pad), 4.0 * _BARY_EPS * max_span) if math.isfinite(max_span) else float(leaf_pad)
            order, leaf_bounds, leaf_min, leaf_max = _build_leaf_clusters(
                tri_min, tri_max, centroids_np, leaf_size=64, pad=eff_pad
            )
            v0_o = v0_np[order]
            e1_o = e1_np[order]
            e2_o = e2_np[order]
            pvec_o = pvec_np[order]
            inv_det_o = inv_det_np[order]
            leaf_sizes = leaf_bounds[:, 1] - leaf_bounds[:, 0]
            super_bounds, super_sizes, super_min, super_max = _build_super_boxes(leaf_min, leaf_max, group_size=32)
            n_super = len(super_sizes)
        else:
            v0_o = v0_np
            e1_o = e1_np
            e2_o = e2_np
            pvec_o = pvec_np
            inv_det_o = inv_det_np
            leaf_bounds = np.empty((0, 2), dtype=np.int64)
            leaf_min = np.empty((0, 3), dtype=np.float64)
            leaf_max = np.empty((0, 3), dtype=np.float64)
            leaf_sizes = np.empty(0, dtype=np.int64)
            super_bounds = np.empty((0, 2), dtype=np.int64)
            super_sizes = np.empty(0, dtype=np.int64)
            super_min = np.empty((0, 3), dtype=np.float64)
            super_max = np.empty((0, 3), dtype=np.float64)
            n_super = 0

        inv_d = np.where(np.abs(d) > 1e-15, 1.0 / np.where(np.abs(d) > 1e-15, d, 1.0), np.inf)
        par_d = np.abs(d) <= 1e-15
        batch_size = 256 if use_bvh else min(n_rays, 256)

        for r_start in range(0, n_rays, batch_size):
            r_end = min(r_start + batch_size, n_rays)
            n_b = r_end - r_start
            ro = origins[r_start:r_end]

            if use_bvh:
                if n_super > 1:
                    st1 = (super_min[None, :, :] - ro[:, None, :]) * inv_d[None, None, :]
                    st2 = (super_max[None, :, :] - ro[:, None, :]) * inv_d[None, None, :]
                    in_par_s = (ro[:, None, :] >= super_min[None, :, :]) & (ro[:, None, :] <= super_max[None, :, :])
                    stmin = np.where(par_d[None, None, :], np.where(in_par_s, -np.inf, np.inf), np.minimum(st1, st2))
                    stmax = np.where(par_d[None, None, :], np.where(in_par_s, np.inf, -np.inf), np.maximum(st1, st2))
                    s_enter = np.max(stmin, axis=2)
                    s_exit = np.min(stmax, axis=2)
                    hit_super = s_exit >= np.maximum(s_enter, 0.0)
                    hs_r, hs_s = np.nonzero(hit_super)
                    if len(hs_r) == 0:
                        continue
                    s_counts = super_sizes[hs_s]
                    total_rl = int(s_counts.sum())
                    if total_rl == 0:
                        continue
                    cand_r = np.repeat(hs_r, s_counts)
                    s_starts_rep = np.repeat(super_bounds[hs_s, 0], s_counts)
                    s_offsets = np.arange(total_rl, dtype=np.int64) - np.repeat(
                        np.cumsum(s_counts) - s_counts, s_counts
                    )
                    cand_l = s_starts_rep + s_offsets

                    ro_c = ro[cand_r]
                    lmin_c = leaf_min[cand_l]
                    lmax_c = leaf_max[cand_l]
                    lt1 = (lmin_c - ro_c) * inv_d[None, :]
                    lt2 = (lmax_c - ro_c) * inv_d[None, :]
                    in_par_l = (ro_c >= lmin_c) & (ro_c <= lmax_c)
                    ltmin = np.where(par_d[None, :], np.where(in_par_l, -np.inf, np.inf), np.minimum(lt1, lt2))
                    ltmax = np.where(par_d[None, :], np.where(in_par_l, np.inf, -np.inf), np.maximum(lt1, lt2))
                    t_enter = np.max(ltmin, axis=1)
                    t_exit = np.min(ltmax, axis=1)
                    ok_leaf = t_exit >= np.maximum(t_enter, 0.0)
                    if not np.any(ok_leaf):
                        continue
                    hit_r = cand_r[ok_leaf]
                    hit_l = cand_l[ok_leaf]
                else:
                    lt1 = (leaf_min[None, :, :] - ro[:, None, :]) * inv_d[None, None, :]
                    lt2 = (leaf_max[None, :, :] - ro[:, None, :]) * inv_d[None, None, :]
                    in_par_l = (ro[:, None, :] >= leaf_min[None, :, :]) & (ro[:, None, :] <= leaf_max[None, :, :])
                    ltmin = np.where(par_d[None, None, :], np.where(in_par_l, -np.inf, np.inf), np.minimum(lt1, lt2))
                    ltmax = np.where(par_d[None, None, :], np.where(in_par_l, np.inf, -np.inf), np.maximum(lt1, lt2))
                    t_enter = np.max(ltmin, axis=2)
                    t_exit = np.min(ltmax, axis=2)
                    hit_r, hit_l = np.nonzero(t_exit >= np.maximum(t_enter, 0.0))
                    if len(hit_r) == 0:
                        continue
                counts = leaf_sizes[hit_l]
                total_pairs = int(counts.sum())
                if total_pairs == 0:
                    continue
                ray_local = np.repeat(hit_r, counts)
                starts_rep = np.repeat(leaf_bounds[hit_l, 0], counts)
                offsets = np.arange(total_pairs, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
                tri_ord = starts_rep + offsets
            else:
                ray_local = np.repeat(np.arange(n_b, dtype=np.int64), m_np)
                tri_ord = np.tile(np.arange(m_np, dtype=np.int64), n_b)

            tvec = ro[ray_local] - v0_o[tri_ord]
            inv_det_p = inv_det_o[tri_ord]
            u = np.einsum("ij,ij->i", tvec, pvec_o[tri_ord]) * inv_det_p
            in_u = (u >= -_BARY_EPS) & (u <= 1.0 + _BARY_EPS)
            if not np.any(in_u):
                continue
            ray_local = ray_local[in_u]
            tri_ord = tri_ord[in_u]
            tvec = tvec[in_u]
            inv_det_p = inv_det_p[in_u]
            u = u[in_u]

            qvec = np.cross(tvec, e1_o[tri_ord])
            v_b = np.einsum("ij,ij->i", np.broadcast_to(d[None, :], qvec.shape), qvec) * inv_det_p
            in_v = (v_b >= -_BARY_EPS) & (u + v_b <= 1.0 + _BARY_EPS)
            if not np.any(in_v):
                continue
            ray_local = ray_local[in_v]
            tri_ord = tri_ord[in_v]
            qvec = qvec[in_v]
            inv_det_p = inv_det_p[in_v]

            t_hit = np.einsum("ij,ij->i", e2_o[tri_ord], qvec) * inv_det_p
            valid = np.isfinite(t_hit) & (t_hit > t_min)
            if np.any(valid):
                hits[r_start + ray_local[valid]] = True

    return hits


def _signed_volume_faces(v_rel: np.ndarray, sub_faces: np.ndarray) -> float:
    v0 = v_rel[sub_faces[:, 0]]
    v1 = v_rel[sub_faces[:, 1]]
    v2 = v_rel[sub_faces[:, 2]]
    return float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum() / 6.0)


def _winding_number_point(pt: np.ndarray, v_rel: np.ndarray, sub_faces: np.ndarray) -> float:
    """Exact SE(3)-invariant van Oosterom-Strackee solid-angle winding number at 1 point."""
    a = v_rel[sub_faces[:, 0]] - pt[None, :]
    b = v_rel[sub_faces[:, 1]] - pt[None, :]
    c = v_rel[sub_faces[:, 2]] - pt[None, :]
    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    lc = np.linalg.norm(c, axis=1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        num = np.einsum("ij,ij->i", a, np.cross(b, c))
        den = (
            la * lb * lc
            + np.einsum("ij,ij->i", a, b) * lc
            + np.einsum("ij,ij->i", b, c) * la
            + np.einsum("ij,ij->i", c, a) * lb
        )
        omega = 2.0 * np.arctan2(num, den)
    return float(np.sum(omega) / (4.0 * math.pi))


def _ray_hits_mesh_all(
    origin: np.ndarray,
    direction: np.ndarray,
    v_rel: np.ndarray,
    sub_faces: np.ndarray,
    sub_normals: np.ndarray,
    *,
    t_min: float = _RAY_HIT_EPS_MM,
) -> List[Tuple[float, int, float]]:
    """All exact Moller-Trumbore hits (t, local_face_idx, dot(dir, n_face)) sorted by t, deduplicated."""
    if len(sub_faces) == 0:
        return []
    v0 = v_rel[sub_faces[:, 0]]
    e1 = v_rel[sub_faces[:, 1]] - v0
    e2 = v_rel[sub_faces[:, 2]] - v0
    d = direction
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        pvec = np.cross(d[None, :], e2)
        det = np.einsum("ij,ij->i", e1, pvec)
        non_par = np.abs(det) > 1e-15
        if not np.any(non_par):
            return []
        idx = np.flatnonzero(non_par)
        inv_det = 1.0 / det[idx]
        tvec = origin[None, :] - v0[idx]
        u = np.einsum("ij,ij->i", tvec, pvec[idx]) * inv_det
        in_u = (u >= -_BARY_EPS) & (u <= 1.0 + _BARY_EPS)
        if not np.any(in_u):
            return []
        idx = idx[in_u]
        inv_det = inv_det[in_u]
        tvec = tvec[in_u]
        u = u[in_u]
        qvec = np.cross(tvec, e1[idx])
        v_b = np.einsum("ij,ij->i", np.broadcast_to(d[None, :], qvec.shape), qvec) * inv_det
        in_v = (v_b >= -_BARY_EPS) & (u + v_b <= 1.0 + _BARY_EPS)
        if not np.any(in_v):
            return []
        idx = idx[in_v]
        inv_det = inv_det[in_v]
        qvec = qvec[in_v]
        t_hit = np.einsum("ij,ij->i", e2[idx], qvec) * inv_det
        valid = np.isfinite(t_hit) & (t_hit > t_min)
        if not np.any(valid):
            return []
        idx = idx[valid]
        t_hit = t_hit[valid]
        dots = sub_normals[idx] @ d
    order = np.argsort(t_hit)
    dedup: List[Tuple[float, int, float]] = []
    for pos in order:
        t_val = float(t_hit[pos])
        fi = int(idx[pos])
        dv = float(dots[pos])
        # Deduplicate shared-edge hits with same crossing sign at identical t
        if dedup and abs(t_val - dedup[-1][0]) <= 1e-7 and (dv * dedup[-1][2] > 0.0):
            continue
        dedup.append((t_val, fi, dv))
    return dedup


def _closest_surface_point(
    pt: np.ndarray,
    v_rel: np.ndarray,
    sub_faces: np.ndarray,
    sub_normals: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact closest point on sub_faces to pt, returning (dist, closest_pt, face_normal)."""
    a = v_rel[sub_faces[:, 0]]
    b = v_rel[sub_faces[:, 1]]
    c = v_rel[sub_faces[:, 2]]
    p_rep = np.broadcast_to(pt[None, :], a.shape)
    closest = mesh_offset.closest_point_on_triangles(p_rep, a, b, c)
    d2 = np.sum((closest - pt[None, :]) ** 2, axis=1)
    best = int(np.argmin(d2))
    return float(math.sqrt(max(float(d2[best]), 0.0))), closest[best], sub_normals[best]


def _surface_sample_points(v_rel: np.ndarray, sub_faces: np.ndarray) -> np.ndarray:
    """Vertices + face centroids + edge midpoints of sub_faces for exact dimple/ridge distance."""
    v0 = v_rel[sub_faces[:, 0]]
    v1 = v_rel[sub_faces[:, 1]]
    v2 = v_rel[sub_faces[:, 2]]
    uniq_v = v_rel[np.unique(sub_faces)]
    cents = (v0 + v1 + v2) * (1.0 / 3.0)
    m01 = 0.5 * (v0 + v1)
    m12 = 0.5 * (v1 + v2)
    m20 = 0.5 * (v2 + v0)
    return np.vstack([uniq_v, cents, m01, m12, m20])


def _vertex_area_normals(v_rel: np.ndarray, faces: np.ndarray, cross_2a: np.ndarray) -> np.ndarray:
    """Area-weighted outward unit vertex normals."""
    vn = np.zeros_like(v_rel, dtype=np.float64)
    np.add.at(vn, faces[:, 0], cross_2a)
    np.add.at(vn, faces[:, 1], cross_2a)
    np.add.at(vn, faces[:, 2], cross_2a)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(norms > 1e-15, vn / np.where(norms > 1e-15, norms, 1.0), 0.0)
    return out


def _build_2d_leaf_clusters(
    xmin: np.ndarray,
    xmax: np.ndarray,
    ymin: np.ndarray,
    ymax: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    leaf_size: int = 32,
    *,
    pad: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Partition 2D projected triangles into padded XY AABB leaf clusters via median split."""
    m = len(cx)
    order = np.arange(m, dtype=np.int64)
    ranges: List[Tuple[int, int]] = []
    stack: List[Tuple[int, int]] = [(0, m)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= leaf_size:
            ranges.append((lo, hi))
            continue
        sub_idx = order[lo:hi]
        sx = float(cx[sub_idx].max() - cx[sub_idx].min())
        sy = float(cy[sub_idx].max() - cy[sub_idx].min())
        coord = cx[sub_idx] if sx >= sy else cy[sub_idx]
        mid = (lo + hi) // 2
        part = np.argpartition(coord, mid - lo)
        order[lo:hi] = sub_idx[part]
        stack.append((lo, mid))
        stack.append((mid, hi))
    leaf_bounds = np.asarray(ranges, dtype=np.int64)
    starts = leaf_bounds[::-1, 0]
    if starts.size > 1 and not bool(np.all(starts[1:] > starts[:-1])):
        raise PrintModelError("2D BVH leaf cluster starts must be strictly monotonic before reduceat")
    lxmin = np.minimum.reduceat(xmin[order], starts)[::-1] - pad
    lxmax = np.maximum.reduceat(xmax[order], starts)[::-1] + pad
    lymin = np.minimum.reduceat(ymin[order], starts)[::-1] - pad
    lymax = np.maximum.reduceat(ymax[order], starts)[::-1] + pad
    return order, leaf_bounds, lxmin, lxmax, lymin, lymax


class _RayAndSliceIndex:
    """Per-call exact 2D-XY BVH + Z-bucket accelerator for axis ``n_hat`` on a verified closed shell.

    Provides exact parity for ``±n_hat`` ray queries, certified non-grazing ray-parity winding numbers
    (with automatic fallback to exact van Oosterom-Strackee solid angle), and height-bucketed 2D
    closed-loop cavity enclosure checks. Built strictly inside one ``evaluate_hollow_print_readiness``
    invocation (zero cross-call mutable caching).
    """

    def __init__(
        self,
        v_rel: np.ndarray,
        sub_faces: np.ndarray,
        sub_normals: np.ndarray,
        n_hat: np.ndarray,
        *,
        is_closed_manifold: bool = False,
    ) -> None:
        self.v_rel = v_rel
        self.sub_faces = sub_faces
        self.sub_normals = sub_normals
        self.n_hat = np.asarray(n_hat, dtype=np.float64)
        self.is_closed_manifold = bool(is_closed_manifold)
        self.u_hat, self.w_hat = _inplane_basis(self.n_hat)
        self.px = v_rel @ self.u_hat
        self.py = v_rel @ self.w_hat
        self.pz = v_rel @ self.n_hat
        self.m = len(sub_faces)

        self.use_xy_bvh = False
        self.use_z_buckets = False
        self._order = np.empty(0, dtype=np.int64)
        self._leaf_bounds = np.empty((0, 2), dtype=np.int64)
        self._lxmin = np.empty(0, dtype=np.float64)
        self._lxmax = np.empty(0, dtype=np.float64)
        self._lymin = np.empty(0, dtype=np.float64)
        self._lymax = np.empty(0, dtype=np.float64)
        self._s_bounds = np.empty((0, 2), dtype=np.int64)
        self._sxmin = np.empty(0, dtype=np.float64)
        self._sxmax = np.empty(0, dtype=np.float64)
        self._symin = np.empty(0, dtype=np.float64)
        self._symax = np.empty(0, dtype=np.float64)
        self._n_super = 0
        self._z_lo = 0.0
        self._z_inv_dz = 0.0
        self._z_nbins = 0
        self._z_indptr = np.empty(0, dtype=np.int64)
        self._z_indices = np.empty(0, dtype=np.int64)
        self._z_overflow = np.empty(0, dtype=np.int64)
        self._z_pad = 0.0
        self._near_plane_tol = 0.0

        if self.m <= 256:
            return
        if not (np.all(np.isfinite(self.px)) and np.all(np.isfinite(self.py)) and np.all(np.isfinite(self.pz))):
            return

        f0 = sub_faces[:, 0]
        f1 = sub_faces[:, 1]
        f2 = sub_faces[:, 2]
        x0, x1, x2 = self.px[f0], self.px[f1], self.px[f2]
        y0, y1, y2 = self.py[f0], self.py[f1], self.py[f2]
        z0, z1, z2 = self.pz[f0], self.pz[f1], self.pz[f2]

        xmin = np.minimum(np.minimum(x0, x1), x2)
        xmax = np.maximum(np.maximum(x0, x1), x2)
        ymin = np.minimum(np.minimum(y0, y1), y2)
        ymax = np.maximum(np.maximum(y0, y1), y2)
        zmin = np.minimum(np.minimum(z0, z1), z2)
        zmax = np.maximum(np.maximum(z0, z1), z2)
        cx = (x0 + x1 + x2) * (1.0 / 3.0)
        cy = (y0 + y1 + y2) * (1.0 / 3.0)

        coord_scale = max(float(np.max(np.abs(v_rel))), 1.0)
        eps64 = float(np.finfo(np.float64).eps)
        max_span = float(max(np.max(xmax - xmin), np.max(ymax - ymin), np.max(zmax - zmin)))
        if not (math.isfinite(coord_scale) and math.isfinite(max_span)):
            return
        # Pad by 4*1e-6*max_span so winding_number_point's 1e-6 near-edge guard never drops a large triangle.
        xy_pad = max(1e-6, 4.0 * 1e-6 * max_span) + 64.0 * eps64 * coord_scale
        self._near_plane_tol = 64.0 * eps64 * coord_scale
        self._order, self._leaf_bounds, self._lxmin, self._lxmax, self._lymin, self._lymax = _build_2d_leaf_clusters(
            xmin, xmax, ymin, ymax, cx, cy, leaf_size=32, pad=xy_pad
        )
        k = len(self._leaf_bounds)
        g = 32
        n_super = (k + g - 1) // g
        self._s_bounds = np.empty((n_super, 2), dtype=np.int64)
        self._sxmin = np.empty(n_super, dtype=np.float64)
        self._sxmax = np.empty(n_super, dtype=np.float64)
        self._symin = np.empty(n_super, dtype=np.float64)
        self._symax = np.empty(n_super, dtype=np.float64)
        for si in range(n_super):
            lo = si * g
            hi = min(lo + g, k)
            self._s_bounds[si, 0] = lo
            self._s_bounds[si, 1] = hi
            self._sxmin[si] = float(self._lxmin[lo:hi].min())
            self._sxmax[si] = float(self._lxmax[lo:hi].max())
            self._symin[si] = float(self._lymin[lo:hi].min())
            self._symax[si] = float(self._lymax[lo:hi].max())
        self._n_super = n_super
        self.use_xy_bvh = True

        # Height-interval buckets for exact plane slicing perpendicular to n_hat.
        z_lo = float(zmin.min())
        z_hi = float(zmax.max())
        z_span = z_hi - z_lo
        if math.isfinite(z_span) and z_span > 1e-9:
            n_bins = min(512, max(16, self.m // 256))
            z_pad = 1e-6 + 64.0 * eps64 * coord_scale
            inv_dz = float(n_bins) / z_span
            b0 = np.clip(np.floor((zmin - z_pad - z_lo) * inv_dz).astype(np.int64), 0, n_bins - 1)
            b1 = np.clip(np.floor((zmax + z_pad - z_lo) * inv_dz).astype(np.int64), 0, n_bins - 1)
            span_bins = b1 - b0 + 1
            small_t = span_bins <= 32
            self._z_overflow = np.flatnonzero(~small_t)
            st_idx = np.flatnonzero(small_t)
            if st_idx.size:
                cnt_s = span_bins[st_idx]
                tot = int(cnt_s.sum())
                tri_rep = np.repeat(st_idx, cnt_s)
                b0_rep = np.repeat(b0[st_idx], cnt_s)
                offs = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(cnt_s) - cnt_s, cnt_s)
                bin_ids = b0_rep + offs
                ord_b = np.argsort(bin_ids, kind="mergesort")
                self._z_indices = tri_rep[ord_b]
                bin_counts = np.bincount(bin_ids[ord_b], minlength=n_bins)
                indptr = np.empty(n_bins + 1, dtype=np.int64)
                indptr[0] = 0
                indptr[1:] = np.cumsum(bin_counts, dtype=np.int64)
                self._z_indptr = indptr
            else:
                self._z_indptr = np.zeros(n_bins + 1, dtype=np.int64)
                self._z_indices = np.empty(0, dtype=np.int64)
            self._z_lo = z_lo
            self._z_inv_dz = inv_dz
            self._z_nbins = n_bins
            self._z_pad = z_pad
            self.use_z_buckets = True

    def _xy_candidates(self, qx: float, qy: float) -> np.ndarray:
        if not self.use_xy_bvh:
            return np.arange(self.m, dtype=np.int64)
        if self._n_super > 1:
            hs = np.flatnonzero(
                (qx >= self._sxmin) & (qx <= self._sxmax) & (qy >= self._symin) & (qy <= self._symax)
            )
            if not hs.size:
                return np.empty(0, dtype=np.int64)
            parts: List[np.ndarray] = []
            for si in hs:
                lo_l = int(self._s_bounds[si, 0])
                hi_l = int(self._s_bounds[si, 1])
                hl = np.flatnonzero(
                    (qx >= self._lxmin[lo_l:hi_l])
                    & (qx <= self._lxmax[lo_l:hi_l])
                    & (qy >= self._lymin[lo_l:hi_l])
                    & (qy <= self._lymax[lo_l:hi_l])
                )
                for off in hl:
                    li = lo_l + int(off)
                    parts.append(self._order[int(self._leaf_bounds[li, 0]) : int(self._leaf_bounds[li, 1])])
            return np.concatenate(parts) if parts else np.empty(0, dtype=np.int64)
        hl = np.flatnonzero(
            (qx >= self._lxmin) & (qx <= self._lxmax) & (qy >= self._lymin) & (qy <= self._lymax)
        )
        if not hl.size:
            return np.empty(0, dtype=np.int64)
        parts = [self._order[int(self._leaf_bounds[li, 0]) : int(self._leaf_bounds[li, 1])] for li in hl]
        return np.concatenate(parts)

    def ray_hits_axis(
        self,
        origin: np.ndarray,
        sign: float,
        *,
        t_min: float = _RAY_HIT_EPS_MM,
    ) -> List[Tuple[float, int, float]]:
        d_vec = self.n_hat if sign >= 0.0 else -self.n_hat
        if not self.use_xy_bvh:
            return _ray_hits_mesh_all(origin, d_vec, self.v_rel, self.sub_faces, self.sub_normals, t_min=t_min)
        qx = float(origin @ self.u_hat)
        qy = float(origin @ self.w_hat)
        cand = self._xy_candidates(qx, qy)
        if not cand.size:
            return []
        cand.sort()
        hits_sub = _ray_hits_mesh_all(
            origin, d_vec, self.v_rel, self.sub_faces[cand], self.sub_normals[cand], t_min=t_min
        )
        return [(t_val, int(cand[fi]), dv) for t_val, fi, dv in hits_sub]

    def rays_hit_any_neg_n(self, origins: np.ndarray, *, t_min: float = _RAY_HIT_EPS_MM) -> np.ndarray:
        n_rays = len(origins)
        if not self.use_xy_bvh or n_rays == 0:
            return _rays_hit_mesh_any_bvh(
                origins, -self.n_hat, self.v_rel, self.sub_faces, t_min=t_min, leaf_pad=1e-6
            )
        hits = np.zeros(n_rays, dtype=bool)
        d = -self.n_hat
        dx, dy, dz = float(d[0]), float(d[1]), float(d[2])
        qxs = origins @ self.u_hat
        qys = origins @ self.w_hat
        leaf_sizes = self._leaf_bounds[:, 1] - self._leaf_bounds[:, 0]
        super_sizes = self._s_bounds[:, 1] - self._s_bounds[:, 0]
        v0_o = self.v_rel[self.sub_faces[self._order, 0]]
        v1_o = self.v_rel[self.sub_faces[self._order, 1]]
        v2_o = self.v_rel[self.sub_faces[self._order, 2]]
        e1_o = v1_o - v0_o
        e2_o = v2_o - v0_o
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pvec_x = dy * e2_o[:, 2] - dz * e2_o[:, 1]
            pvec_y = dz * e2_o[:, 0] - dx * e2_o[:, 2]
            pvec_z = dx * e2_o[:, 1] - dy * e2_o[:, 0]
            det_o = e1_o[:, 0] * pvec_x + e1_o[:, 1] * pvec_y + e1_o[:, 2] * pvec_z
            batch_size = 512
            for r0 in range(0, n_rays, batch_size):
                r1 = min(r0 + batch_size, n_rays)
                bx = qxs[r0:r1]
                by = qys[r0:r1]
                if self._n_super > 1:
                    hs_m = (
                        (bx[:, None] >= self._sxmin[None, :])
                        & (bx[:, None] <= self._sxmax[None, :])
                        & (by[:, None] >= self._symin[None, :])
                        & (by[:, None] <= self._symax[None, :])
                    )
                    hs_r, hs_s = np.nonzero(hs_m)
                    if not hs_r.size:
                        continue
                    sc = super_sizes[hs_s]
                    tot_rl = int(sc.sum())
                    cand_r = np.repeat(hs_r, sc)
                    cand_l = np.repeat(self._s_bounds[hs_s, 0], sc) + (
                        np.arange(tot_rl, dtype=np.int64) - np.repeat(np.cumsum(sc) - sc, sc)
                    )
                    cx_r = bx[cand_r]
                    cy_r = by[cand_r]
                    ok_l = (
                        (cx_r >= self._lxmin[cand_l])
                        & (cx_r <= self._lxmax[cand_l])
                        & (cy_r >= self._lymin[cand_l])
                        & (cy_r <= self._lymax[cand_l])
                    )
                    if not np.any(ok_l):
                        continue
                    hr = cand_r[ok_l]
                    hl = cand_l[ok_l]
                else:
                    hl_m = (
                        (bx[:, None] >= self._lxmin[None, :])
                        & (bx[:, None] <= self._lxmax[None, :])
                        & (by[:, None] >= self._lymin[None, :])
                        & (by[:, None] <= self._lymax[None, :])
                    )
                    hr, hl = np.nonzero(hl_m)
                    if not hr.size:
                        continue
                lc = leaf_sizes[hl]
                tot_p = int(lc.sum())
                if tot_p == 0:
                    continue
                ray_local = np.repeat(hr, lc)
                tri_ord = np.repeat(self._leaf_bounds[hl, 0], lc) + (
                    np.arange(tot_p, dtype=np.int64) - np.repeat(np.cumsum(lc) - lc, lc)
                )
                det_p = det_o[tri_ord]
                ok_d = np.abs(det_p) > 1e-15
                if not np.any(ok_d):
                    continue
                ray_local = ray_local[ok_d]
                tri_ord = tri_ord[ok_d]
                inv_det = 1.0 / det_p[ok_d]
                ro = origins[r0 + ray_local]
                v0_p = v0_o[tri_ord]
                tx = ro[:, 0] - v0_p[:, 0]
                ty = ro[:, 1] - v0_p[:, 1]
                tz = ro[:, 2] - v0_p[:, 2]
                u = (tx * pvec_x[tri_ord] + ty * pvec_y[tri_ord] + tz * pvec_z[tri_ord]) * inv_det
                ok_u = (u >= -_BARY_EPS) & (u <= 1.0 + _BARY_EPS)
                if not np.any(ok_u):
                    continue
                ray_local = ray_local[ok_u]
                tri_ord = tri_ord[ok_u]
                tx, ty, tz = tx[ok_u], ty[ok_u], tz[ok_u]
                inv_det = inv_det[ok_u]
                u = u[ok_u]
                e1_p = e1_o[tri_ord]
                qx_v = ty * e1_p[:, 2] - tz * e1_p[:, 1]
                qy_v = tz * e1_p[:, 0] - tx * e1_p[:, 2]
                qz_v = tx * e1_p[:, 1] - ty * e1_p[:, 0]
                vb = (dx * qx_v + dy * qy_v + dz * qz_v) * inv_det
                ok_v = (vb >= -_BARY_EPS) & (u + vb <= 1.0 + _BARY_EPS)
                if not np.any(ok_v):
                    continue
                ray_local = ray_local[ok_v]
                tri_ord = tri_ord[ok_v]
                qx_v, qy_v, qz_v = qx_v[ok_v], qy_v[ok_v], qz_v[ok_v]
                inv_det = inv_det[ok_v]
                e2_p = e2_o[tri_ord]
                t_hit = (e2_p[:, 0] * qx_v + e2_p[:, 1] * qy_v + e2_p[:, 2] * qz_v) * inv_det
                valid = np.isfinite(t_hit) & (t_hit > t_min)
                if np.any(valid):
                    hits[r0 + ray_local[valid]] = True
        return hits

    def winding_number_point(self, pt: np.ndarray) -> float:
        """Exact closed-manifold winding number via certified non-grazing +n_hat ray parity."""
        if not (self.is_closed_manifold and self.use_xy_bvh):
            return _winding_number_point(pt, self.v_rel, self.sub_faces)
        qx = float(pt @ self.u_hat)
        qy = float(pt @ self.w_hat)
        if not (math.isfinite(qx) and math.isfinite(qy)):
            return _winding_number_point(pt, self.v_rel, self.sub_faces)
        cand = self._xy_candidates(qx, qy)
        if not cand.size:
            return 0.0
        sf = self.sub_faces[cand]
        v0 = self.v_rel[sf[:, 0]]
        e1 = self.v_rel[sf[:, 1]] - v0
        e2 = self.v_rel[sf[:, 2]] - v0
        d = self.n_hat
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            pvec = np.cross(d[None, :], e2)
            det = np.einsum("ij,ij->i", e1, pvec)
            e1_len = np.linalg.norm(e1, axis=1)
            e2_len = np.linalg.norm(e2, axis=1)
            if not (np.all(np.isfinite(det)) and np.all(np.isfinite(e1_len)) and np.all(np.isfinite(e2_len))):
                return _winding_number_point(pt, self.v_rel, self.sub_faces)
            if np.any(np.abs(det) <= 1e-10 * e1_len * e2_len + 1e-18):
                return _winding_number_point(pt, self.v_rel, self.sub_faces)
            inv_det = 1.0 / det
            tvec = pt[None, :] - v0
            u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
            qvec = np.cross(tvec, e1)
            vb = np.einsum("ij,ij->i", np.broadcast_to(d[None, :], qvec.shape), qvec) * inv_det
            near_tri = (u >= -1e-6) & (vb >= -1e-6) & (u + vb <= 1.0 + 1e-6)
            if not np.any(near_tri):
                return 0.0
            nt_idx = np.flatnonzero(near_tri)
            t_hit = np.einsum("ij,ij->i", e2[nt_idx], qvec[nt_idx]) * inv_det[nt_idx]
            if not np.all(np.isfinite(t_hit)):
                return _winding_number_point(pt, self.v_rel, self.sub_faces)
            # Fall back to exact solid angle if query lies near any triangle plane.
            if np.any(np.abs(t_hit) <= 1e-5):
                return _winding_number_point(pt, self.v_rel, self.sub_faces)
            fwd = t_hit > 1e-5
            if not np.any(fwd):
                return 0.0
            fi = nt_idx[fwd]
            u_f = u[fi]
            v_f = vb[fi]
            if np.any((u_f <= 1e-6) | (v_f <= 1e-6) | (u_f + v_f >= 1.0 - 1e-6)):
                return _winding_number_point(pt, self.v_rel, self.sub_faces)
            t_f = t_hit[fwd]
            dots = self.sub_normals[cand[fi]] @ d
            if not np.all(np.isfinite(dots)) or np.any(np.abs(dots) <= 1e-9):
                return _winding_number_point(pt, self.v_rel, self.sub_faces)
            if len(t_f) > 1:
                t_sort = np.sort(t_f)
                if np.any(np.diff(t_sort) <= 1e-6):
                    return _winding_number_point(pt, self.v_rel, self.sub_faces)
        return float(np.sum(np.where(dots > 0.0, 1.0, -1.0)))

    def point_in_closed_2d_cavity_loop(self, pt: np.ndarray) -> bool:
        """Exact height-bucketed 2D closed-loop cavity enclosure check using precomputed (px, py, pz)."""
        if not self.use_z_buckets:
            return _point_in_closed_2d_cavity_loop(pt, self.n_hat, self.v_rel, self.sub_faces)
        hq = float(pt @ self.n_hat)
        qx = float(pt @ self.u_hat)
        qy = float(pt @ self.w_hat)
        if not (math.isfinite(hq) and math.isfinite(qx) and math.isfinite(qy)):
            return False
        bi = int(math.floor((hq - self._z_lo) * self._z_inv_dz))
        if bi < 0:
            bi = 0
        elif bi >= self._z_nbins:
            bi = self._z_nbins - 1
        s0 = int(self._z_indptr[bi])
        s1 = int(self._z_indptr[bi + 1])
        if self._z_overflow.size and s1 > s0:
            cand = np.concatenate((self._z_indices[s0:s1], self._z_overflow))
        elif s1 > s0:
            cand = self._z_indices[s0:s1]
        elif self._z_overflow.size:
            cand = self._z_overflow
        else:
            return False
        cf_all = self.sub_faces[cand]
        pz = self.pz
        pz_cf = pz[cf_all]
        # Fall back to exact (v_rel - pt) @ n_hat sign when any candidate vertex lies within float64
        # dot-product roundoff of the slice plane (exact vertex/ceiling/floor parity at 1500 mm SE(3)).
        if float(np.min(np.abs(pz_cf - hq))) <= self._near_plane_tol:
            return _point_in_closed_2d_cavity_loop(pt, self.n_hat, self.v_rel, self.sub_faces)
        sf = pz_cf >= hq
        s_sum = sf.sum(axis=1)
        cross_mask = (s_sum == 1) | (s_sum == 2)
        if not np.any(cross_mask):
            return False
        cf = cf_all[cross_mask]
        cs = sf[cross_mask]
        lone_is_true = s_sum[cross_mask] == 1
        is_lone = cs == lone_is_true[:, None]
        lone_col = np.argmax(is_lone, axis=1)
        col_a = (lone_col + 1) % 3
        col_b = (lone_col + 2) % 3
        rows = np.arange(len(cf), dtype=np.int64)
        i_lone = cf[rows, lone_col]
        i_a = cf[rows, col_a]
        i_b = cf[rows, col_b]
        d_lone = pz[i_lone] - hq
        d_a = pz[i_a] - hq
        d_b = pz[i_b] - hq
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ta = np.clip(d_lone / (d_lone - d_a), 0.0, 1.0)
            tb = np.clip(d_lone / (d_lone - d_b), 0.0, 1.0)
            px, py = self.px, self.py
            xl, yl = px[i_lone] - qx, py[i_lone] - qy
            pax = xl + ta * (px[i_a] - px[i_lone])
            pay = yl + ta * (py[i_a] - py[i_lone])
            pbx = xl + tb * (px[i_b] - px[i_lone])
            pby = yl + tb * (py[i_b] - py[i_lone])
        ax_arr = np.where(lone_is_true, pax, pbx)
        ay_arr = np.where(lone_is_true, pay, pby)
        bx_arr = np.where(lone_is_true, pbx, pax)
        by_arr = np.where(lone_is_true, pby, pay)
        if not (
            np.all(np.isfinite(ax_arr))
            and np.all(np.isfinite(ay_arr))
            and np.all(np.isfinite(bx_arr))
            and np.all(np.isfinite(by_arr))
        ):
            return False
        abx = bx_arr - ax_arr
        aby = by_arr - ay_arr
        ab2 = abx * abx + aby * aby
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            t_seg = np.where(ab2 > 0.0, -(ax_arr * abx + ay_arr * aby) / np.where(ab2 > 0.0, ab2, 1.0), 0.0)
        t_seg = np.clip(t_seg, 0.0, 1.0)
        cx_seg = ax_arr + t_seg * abx
        cy_seg = ay_arr + t_seg * aby
        if float(np.min(cx_seg * cx_seg + cy_seg * cy_seg)) <= 1e-18:
            return False

        nv64 = np.int64(len(self.v_rel))
        key_a = np.minimum(i_lone, i_a) * nv64 + np.maximum(i_lone, i_a)
        key_b = np.minimum(i_lone, i_b) * nv64 + np.maximum(i_lone, i_b)
        k_start = np.where(lone_is_true, key_a, key_b).tolist()
        k_end = np.where(lone_is_true, key_b, key_a).tolist()
        cross2 = ax_arr * by_arr - ay_arr * bx_arr
        dot2 = ax_arr * bx_arr + ay_arr * by_arr
        nonzero_ang = (cross2 != 0.0) | (dot2 != 0.0)
        dth_arr = np.where(nonzero_ang, np.arctan2(cross2, dot2), 0.0).tolist()
        nz_list = nonzero_ang.tolist()

        n_seg = len(k_start)
        out_map: Dict[int, List[int]] = {}
        for si in range(n_seg):
            out_map.setdefault(k_start[si], []).append(si)

        used = [False] * n_seg
        has_inner_cavity = False
        has_outer_solid = False
        total_w = 0.0
        inv_two_pi = 1.0 / (2.0 * math.pi)
        for start_si in range(n_seg):
            if used[start_si]:
                continue
            first_key = k_start[start_si]
            cur_si = start_si
            dth_list: List[float] = []
            closed_cycle = False
            for _ in range(n_seg + 1):
                if used[cur_si]:
                    break
                used[cur_si] = True
                if nz_list[cur_si]:
                    dth_list.append(dth_arr[cur_si])
                nxt_key = k_end[cur_si]
                if nxt_key == first_key:
                    closed_cycle = True
                    break
                cands = out_map.get(nxt_key)
                if not cands:
                    break
                next_si = -1
                for cand_i in cands:
                    if not used[cand_i]:
                        next_si = cand_i
                        break
                if next_si < 0:
                    break
                cur_si = next_si
            if not closed_cycle:
                continue
            w_loop = math.fsum(dth_list) * inv_two_pi
            total_w += w_loop
            if w_loop <= -0.5:
                has_inner_cavity = True
            elif w_loop >= 0.5:
                has_outer_solid = True
        return has_inner_cavity and has_outer_solid and abs(total_w) < 0.25


def _single_component_min_wall_thickness(
    v_rel: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    cross_2a: np.ndarray,
    *,
    accel: Optional[_RayAndSliceIndex] = None,
) -> float:
    """SE(3)-invariant inward ray-cast thickness from both face centroids and vertices (no 120-deg blind spot)."""
    v0 = v_rel[faces[:, 0]]
    v1 = v_rel[faces[:, 1]]
    v2 = v_rel[faces[:, 2]]
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    m = len(faces)
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    e1 = v1 - v0
    e2 = v2 - v0

    use_bvh = m > 128
    if use_bvh:
        max_span = float(np.max(tri_max - tri_min))
        eff_pad = max(1e-6, 4.0 * _BARY_EPS * max_span) if math.isfinite(max_span) else 1e-6
        order, leaf_bounds, leaf_min, leaf_max = _build_leaf_clusters(
            tri_min, tri_max, centroids, leaf_size=32, pad=eff_pad
        )
        v0_o = v0[order]
        e1_o = e1[order]
        e2_o = e2[order]
        n_o = face_normals[order]
        f_o = faces[order]
        leaf_sizes = leaf_bounds[:, 1] - leaf_bounds[:, 0]
        super_bounds, super_sizes, super_min, super_max = _build_super_boxes(leaf_min, leaf_max, group_size=16)
        n_super = len(super_sizes)
        if n_super > 64:
            super2_bounds, super2_sizes, super2_min, super2_max = _build_super_boxes(
                super_min, super_max, group_size=16
            )
            n_super2 = len(super2_sizes)
        else:
            super2_bounds = np.empty((0, 2), dtype=np.int64)
            super2_sizes = np.empty(0, dtype=np.int64)
            super2_min = np.empty((0, 3), dtype=np.float64)
            super2_max = np.empty((0, 3), dtype=np.float64)
            n_super2 = 0
    else:
        v0_o = v0
        e1_o = e1
        e2_o = e2
        n_o = face_normals
        f_o = faces
        leaf_bounds = np.empty((0, 2), dtype=np.int64)
        leaf_min = np.empty((0, 3), dtype=np.float64)
        leaf_max = np.empty((0, 3), dtype=np.float64)
        leaf_sizes = np.empty(0, dtype=np.int64)
        super_bounds = np.empty((0, 2), dtype=np.int64)
        super_sizes = np.empty(0, dtype=np.int64)
        super_min = np.empty((0, 3), dtype=np.float64)
        super_max = np.empty((0, 3), dtype=np.float64)
        super2_bounds = np.empty((0, 2), dtype=np.int64)
        super2_sizes = np.empty(0, dtype=np.int64)
        super2_min = np.empty((0, 3), dtype=np.float64)
        super2_max = np.empty((0, 3), dtype=np.float64)
        n_super = 0
        n_super2 = 0

    v0x_o, v0y_o, v0z_o = v0_o[:, 0], v0_o[:, 1], v0_o[:, 2]
    e1x_o, e1y_o, e1z_o = e1_o[:, 0], e1_o[:, 1], e1_o[:, 2]
    e2x_o, e2y_o, e2z_o = e2_o[:, 0], e2_o[:, 1], e2_o[:, 2]
    nx_o, ny_o, nz_o = n_o[:, 0], n_o[:, 1], n_o[:, 2]
    ft0_o, ft1_o, ft2_o = f_o[:, 0], f_o[:, 1], f_o[:, 2]
    fs0_all, fs1_all, fs2_all = faces[:, 0], faces[:, 1], faces[:, 2]

    # Combine face-centroid inward rays + vertex-normal inward rays (eliminating angled-dimple blind spot)
    v_norms = _vertex_area_normals(v_rel, faces, cross_2a)
    valid_v = np.flatnonzero(np.linalg.norm(v_norms, axis=1) > 0.5)
    global_min_t = math.inf

    def _run_ray_batch(
        ro: np.ndarray,
        rn: np.ndarray,
        rskip: np.ndarray,
        *,
        is_face_batch: bool,
    ) -> None:
        nonlocal global_min_t
        n_rays = len(ro)
        if n_rays == 0:
            return
        rd = -rn
        t_cut = global_min_t * (1.0 + 1e-12) + 1e-6 if math.isfinite(global_min_t) else math.inf

        if use_bvh:
            # The guide first-hit kernel has different shared-vertex, determinant
            # and tie rules. Keep print's exact slabs and narrowphase. Process one
            # axis at a time so we never materialize (rays, boxes, 3) arrays.
            parallel = np.abs(rd) <= 1e-15
            inv_d = 1.0 / np.where(parallel, 1.0, rd)
            has_parallel = parallel.any(axis=0)

            def _hit_boxes(bmin, bmax, rays=None, boxes=None):
                entry = None
                exit_t = None
                for axis in range(3):
                    if rays is None:
                        origin = ro[:, axis, None]
                        inv = inv_d[:, axis, None]
                        lo, hi = bmin[:, axis], bmax[:, axis]
                    else:
                        origin = ro[rays, axis]
                        inv = inv_d[rays, axis]
                        lo, hi = bmin[boxes, axis], bmax[boxes, axis]
                    a, b = (lo - origin) * inv, (hi - origin) * inv
                    near, far = np.minimum(a, b), np.maximum(a, b)
                    if has_parallel[axis]:
                        par = parallel[:, axis, None] if rays is None else parallel[rays, axis]
                        inside = (lo <= origin) & (origin <= hi)
                        near = np.where(par, np.where(inside, -np.inf, np.inf), near)
                        far = np.where(par, np.where(inside, np.inf, -np.inf), far)
                    if entry is None:
                        entry, exit_t = near, far
                    else:
                        entry = np.maximum(entry, near)
                        exit_t = np.minimum(exit_t, far)
                    ok = (exit_t >= np.maximum(entry, _RAY_HIT_EPS_MM)) & (entry < t_cut)
                    if rays is None:
                        rays, boxes = np.nonzero(ok)
                        if not rays.size:
                            return rays, boxes
                        entry = entry[rays, boxes]
                        exit_t = exit_t[rays, boxes]
                    else:
                        rays = rays[ok]
                        if not rays.size:
                            return rays, rays
                        boxes = boxes[ok]
                        entry = entry[ok]
                        exit_t = exit_t[ok]
                return rays, boxes

            def _children(rays, parents, bounds, sizes, bmin, bmax):
                counts = sizes[parents]
                starts = bounds[parents, 0] - (np.cumsum(counts) - counts)
                child = np.repeat(starts, counts)
                child += np.arange(len(child), dtype=np.int64)
                return _hit_boxes(bmin, bmax, np.repeat(rays, counts), child)

            if n_super > 1:
                if n_super2 > 1:
                    r2, s2 = _hit_boxes(super2_min, super2_max)
                    if not r2.size:
                        return
                    rs, ss = _children(r2, s2, super2_bounds, super2_sizes, super_min, super_max)
                else:
                    rs, ss = _hit_boxes(super_min, super_max)
                if not rs.size:
                    return
                hit_r, hit_l = _children(rs, ss, super_bounds, super_sizes, leaf_min, leaf_max)
            else:
                hit_r, hit_l = _hit_boxes(leaf_min, leaf_max)
            if not hit_r.size:
                return

            counts = leaf_sizes[hit_l]
            total_pairs = int(counts.sum())
            if total_pairs == 0:
                return
            ray_local = np.repeat(hit_r, counts)
            tri_ord = np.repeat(leaf_bounds[hit_l, 0], counts) + (
                np.arange(total_pairs, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
            )
        else:
            ray_local = np.repeat(np.arange(n_rays, dtype=np.int64), m)
            tri_ord = np.tile(np.arange(m, dtype=np.int64), n_rays)

        t0 = ft0_o[tri_ord]
        t1 = ft1_o[tri_ord]
        t2 = ft2_o[tri_ord]
        skip_r = rskip[ray_local]
        if is_face_batch:
            s0 = fs0_all[skip_r]
            s1 = fs1_all[skip_r]
            s2 = fs2_all[skip_r]
            not_self = ~(
                (t0 == s0) | (t0 == s1) | (t0 == s2)
                | (t1 == s0) | (t1 == s1) | (t1 == s2)
                | (t2 == s0) | (t2 == s1) | (t2 == s2)
            )
        else:
            not_self = (t0 != skip_r) & (t1 != skip_r) & (t2 != skip_r)
        if not np.any(not_self):
            return
        ray_local = ray_local[not_self]
        tri_ord = tri_ord[not_self]

        dx = rd[ray_local, 0]
        dy = rd[ray_local, 1]
        dz = rd[ray_local, 2]
        e2x = e2x_o[tri_ord]
        e2y = e2y_o[tri_ord]
        e2z = e2z_o[tri_ord]
        pvx = dy * e2z - dz * e2y
        pvy = dz * e2x - dx * e2z
        pvz = dx * e2y - dy * e2x
        e1x = e1x_o[tri_ord]
        e1y = e1y_o[tri_ord]
        e1z = e1z_o[tri_ord]
        det = e1x * pvx + e1y * pvy + e1z * pvz
        non_par = np.abs(det) > 1e-15
        if not np.any(non_par):
            return
        ray_local = ray_local[non_par]
        tri_ord = tri_ord[non_par]
        inv_det = 1.0 / det[non_par]
        pvx, pvy, pvz = pvx[non_par], pvy[non_par], pvz[non_par]
        tx = ro[ray_local, 0] - v0x_o[tri_ord]
        ty = ro[ray_local, 1] - v0y_o[tri_ord]
        tz = ro[ray_local, 2] - v0z_o[tri_ord]
        u = (tx * pvx + ty * pvy + tz * pvz) * inv_det
        in_u = (u >= -_BARY_EPS) & (u <= 1.0 + _BARY_EPS)
        if not np.any(in_u):
            return
        ray_local = ray_local[in_u]
        tri_ord = tri_ord[in_u]
        tx, ty, tz = tx[in_u], ty[in_u], tz[in_u]
        inv_det = inv_det[in_u]
        u = u[in_u]
        e1x = e1x_o[tri_ord]
        e1y = e1y_o[tri_ord]
        e1z = e1z_o[tri_ord]
        qvx = ty * e1z - tz * e1y
        qvy = tz * e1x - tx * e1z
        qvz = tx * e1y - ty * e1x
        vb = (rd[ray_local, 0] * qvx + rd[ray_local, 1] * qvy + rd[ray_local, 2] * qvz) * inv_det
        in_v = (vb >= -_BARY_EPS) & (u + vb <= 1.0 + _BARY_EPS)
        if not np.any(in_v):
            return
        ray_local = ray_local[in_v]
        tri_ord = tri_ord[in_v]
        qvx, qvy, qvz = qvx[in_v], qvy[in_v], qvz[in_v]
        inv_det = inv_det[in_v]
        t_hit = (e2x_o[tri_ord] * qvx + e2y_o[tri_ord] * qvy + e2z_o[tri_ord] * qvz) * inv_det
        valid_t = np.isfinite(t_hit) & (t_hit > _RAY_HIT_EPS_MM)
        if not np.any(valid_t):
            return
        ray_local = ray_local[valid_t]
        tri_ord = tri_ord[valid_t]
        t_hit = t_hit[valid_t]

        best_t = np.full(n_rays, np.inf, dtype=np.float64)
        np.minimum.at(best_t, ray_local, t_hit)
        is_first = t_hit <= best_t[ray_local] * (1.0 + 1e-12) + 1e-12
        if not np.any(is_first):
            return
        first_rl = ray_local[is_first]
        first_tri = tri_ord[is_first]
        first_t = t_hit[is_first]
        ndot = (
            rn[first_rl, 0] * nx_o[first_tri]
            + rn[first_rl, 1] * ny_o[first_tri]
            + rn[first_rl, 2] * nz_o[first_tri]
        )
        opp = ndot < _OPPOSING_WALL_DOT_MAX
        if np.any(opp):
            cand_min = float(first_t[opp].min())
            if cand_min < global_min_t:
                global_min_t = cand_min

    face_ids = np.arange(m, dtype=np.int64)
    v_origins = v_rel[valid_v]
    v_normals = v_norms[valid_v]

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if use_bvh and (m + len(valid_v)) > 1024:
            # Seed global_min_t deterministically on a strided subset so main batches prune immediately.
            f_step = max(1, m // 256)
            f_seed = face_ids[::f_step]
            _run_ray_batch(centroids[f_seed], face_normals[f_seed], f_seed, is_face_batch=True)
            if len(valid_v):
                v_step = max(1, len(valid_v) // 256)
                v_seed = np.arange(0, len(valid_v), v_step, dtype=np.int64)
                _run_ray_batch(v_origins[v_seed], v_normals[v_seed], valid_v[v_seed], is_face_batch=False)
            f_keep = np.ones(m, dtype=bool)
            f_keep[f_seed] = False
            f_rem = face_ids[f_keep]
            v_keep = np.ones(len(valid_v), dtype=bool)
            if len(valid_v):
                v_keep[:: max(1, len(valid_v) // 256)] = False
            v_rem = np.flatnonzero(v_keep)
            batch_sz = 2048
            for rs in range(0, len(f_rem), batch_sz):
                idx = f_rem[rs : rs + batch_sz]
                _run_ray_batch(centroids[idx], face_normals[idx], idx, is_face_batch=True)
            for rs in range(0, len(v_rem), batch_sz):
                idx = v_rem[rs : rs + batch_sz]
                _run_ray_batch(v_origins[idx], v_normals[idx], valid_v[idx], is_face_batch=False)
        else:
            batch_sz = 256 if use_bvh else max(m, 1)
            for rs in range(0, m, batch_sz):
                re_ = min(rs + batch_sz, m)
                _run_ray_batch(centroids[rs:re_], face_normals[rs:re_], face_ids[rs:re_], is_face_batch=True)
            batch_v = 256 if use_bvh else max(len(valid_v), 1)
            for rs in range(0, len(valid_v), batch_v):
                re_ = min(rs + batch_v, len(valid_v))
                _run_ray_batch(v_origins[rs:re_], v_normals[rs:re_], valid_v[rs:re_], is_face_batch=False)

    if not math.isfinite(global_min_t) or global_min_t <= 0.0:
        raise PrintModelError("Unable to measure valid opposing-wall thickness on mesh")

    # P1-4R2(a): Close the 56.6-deg V-notch blind cone via non-1-ring opposing-sheet surface distance
    # with exact A*-pruned surface-detour filtering (rejecting convex-ridge chords while catching thin V-notches).
    sheet_min_t = _opposing_sheet_min_distance(v_rel, faces, face_normals, global_min_t, accel=accel)
    if math.isfinite(sheet_min_t) and 0.0 < sheet_min_t < global_min_t:
        global_min_t = sheet_min_t
    return global_min_t


def _surface_within_detour_cutoff(
    src_verts: Tuple[int, ...],
    tgt_verts: Tuple[int, int, int],
    v_rel: np.ndarray,
    adj: Dict[int, List[Tuple[int, float]]],
    cutoff: float,
) -> bool:
    """Exact A*-pruned shortest mesh-edge path test: True iff min surface distance <= cutoff."""
    t0, t1, t2 = tgt_verts
    if t0 in src_verts or t1 in src_verts or t2 in src_verts:
        return True
    tx0, ty0, tz0 = float(v_rel[t0, 0]), float(v_rel[t0, 1]), float(v_rel[t0, 2])
    tx1, ty1, tz1 = float(v_rel[t1, 0]), float(v_rel[t1, 1]), float(v_rel[t1, 2])
    tx2, ty2, tz2 = float(v_rel[t2, 0]), float(v_rel[t2, 1]), float(v_rel[t2, 2])
    cutoff_eps = cutoff + 1e-12

    def _lb(vid: int) -> float:
        vx = float(v_rel[vid, 0])
        vy = float(v_rel[vid, 1])
        vz = float(v_rel[vid, 2])
        d0 = (vx - tx0) * (vx - tx0) + (vy - ty0) * (vy - ty0) + (vz - tz0) * (vz - tz0)
        d1 = (vx - tx1) * (vx - tx1) + (vy - ty1) * (vy - ty1) + (vz - tz1) * (vz - tz1)
        d2 = (vx - tx2) * (vx - tx2) + (vy - ty2) * (vy - ty2) + (vz - tz2) * (vz - tz2)
        dm = d0 if d0 <= d1 else d1
        if d2 < dm:
            dm = d2
        return math.sqrt(dm)

    dist: Dict[int, float] = {}
    heap: List[Tuple[float, float, int]] = []
    for sv in src_verts:
        lb0 = _lb(sv)
        if lb0 <= cutoff_eps:
            dist[sv] = 0.0
            heapq.heappush(heap, (lb0, 0.0, sv))
    while heap:
        f_est, g_cur, u = heapq.heappop(heap)
        if f_est > cutoff_eps:
            return False
        if g_cur > dist.get(u, math.inf) + 1e-12:
            continue
        if u == t0 or u == t1 or u == t2:
            return True
        for nb, w_len in adj.get(u, ()):
            ng = g_cur + w_len
            if ng > cutoff_eps:
                continue
            if ng < dist.get(nb, math.inf) - 1e-12:
                nf = ng + _lb(nb)
                if nf <= cutoff_eps:
                    dist[nb] = ng
                    heapq.heappush(heap, (nf, ng, nb))
    return False


def _opposing_sheet_min_distance(
    v_rel: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    upper_bound_mm: float,
    *,
    accel: Optional[_RayAndSliceIndex] = None,
) -> float:
    """Exact SE(3)-invariant non-local opposing-sheet solid thickness strictly below upper_bound_mm."""
    m = len(faces)
    if m < 4 or not math.isfinite(upper_bound_mm) or upper_bound_mm <= 1e-6:
        return upper_bound_mm

    v0 = v_rel[faces[:, 0]]
    v1 = v_rel[faces[:, 1]]
    v2 = v_rel[faces[:, 2]]
    centroids = (v0 + v1 + v2) * (1.0 / 3.0)
    tri_min = np.minimum(np.minimum(v0, v1), v2)
    tri_max = np.maximum(np.maximum(v0, v1), v2)
    cross_2a = np.cross(v1 - v0, v2 - v0)
    v_norms = _vertex_area_normals(v_rel, faces, cross_2a)

    # Vectorized unique vertices & unique edges with incident face indices
    nv64 = np.int64(len(v_rel))
    uniq_v = np.flatnonzero(np.bincount(faces.ravel()))
    e_u = np.concatenate((faces[:, 0], faces[:, 1], faces[:, 2])).astype(np.int64, copy=False)
    e_w = np.concatenate((faces[:, 1], faces[:, 2], faces[:, 0])).astype(np.int64, copy=False)
    e_f = np.tile(np.arange(m, dtype=np.int64), 3)
    e_lo = np.minimum(e_u, e_w)
    e_hi = np.maximum(e_u, e_w)
    e_key = e_lo * nv64 + e_hi
    e_ord = np.argsort(e_key, kind="mergesort")
    ek_s = e_key[e_ord]
    ef_s = e_f[e_ord]
    eu_s = e_lo[e_ord]
    ew_s = e_hi[e_ord]
    first_mask = np.empty(len(ek_s), dtype=bool)
    first_mask[0] = True
    first_mask[1:] = ek_s[1:] != ek_s[:-1]
    first_idx = np.flatnonzero(first_mask)
    next_idx = np.minimum(first_idx + 1, len(ek_s) - 1)
    has_second = (first_idx + 1 < len(ek_s)) & (ek_s[next_idx] == ek_s[first_idx])
    ue_u = eu_s[first_idx]
    ue_w = ew_s[first_idx]
    ue_fa = ef_s[first_idx]
    ue_fb = np.where(has_second, ef_s[next_idx], ue_fa)
    ue_diff = v_rel[ue_w] - v_rel[ue_u]
    ue_len = np.linalg.norm(ue_diff, axis=1)

    # Build SE(3)-invariant sample points vectorized: vertices + edge midpoints (+ long-edge subdivs) + centroids
    n_v = len(uniq_v)
    n_e = len(ue_u)
    subdiv_thresh = max(0.5 * upper_bound_mm, 1.0)
    long_e_idx = np.flatnonzero(ue_len > subdiv_thresh)
    pts_parts = [v_rel[uniq_v], 0.5 * (v_rel[ue_u] + v_rel[ue_w]), centroids]
    v_parts = [
        np.column_stack((uniq_v, np.full(n_v, -1, dtype=np.int64), np.full(n_v, -1, dtype=np.int64))),
        np.column_stack((ue_u, ue_w, np.full(n_e, -1, dtype=np.int64))),
        faces.astype(np.int64, copy=False),
    ]
    na_parts = [v_norms[uniq_v], face_normals[ue_fa], face_normals]
    nb_parts = [v_norms[uniq_v], face_normals[ue_fb], face_normals]
    isv_parts = [
        np.ones(n_v, dtype=bool),
        np.zeros(n_e, dtype=bool),
        np.zeros(m, dtype=bool),
    ]
    if len(long_e_idx):
        # Preserve edge-major sample order (including midpoint exclusion)
        # because the wall cutoff is tightened after each batch.
        steps = np.clip(np.ceil(ue_len[long_e_idx] / subdiv_thresh), 2, 8).astype(np.int64)
        edge = np.repeat(long_e_idx, steps)
        ordinal = np.arange(1, len(edge) + 1) - np.repeat(np.cumsum(steps) - steps, steps)
        frac = ordinal / np.repeat(steps + 1, steps)
        keep = np.abs(frac - 0.5) > 1e-12
        edge = edge[keep]
        pts_parts.append(v_rel[ue_u[edge]] + frac[keep, None] * ue_diff[edge])
        v_parts.append(np.column_stack((ue_u[edge], ue_w[edge], np.full(len(edge), -1, dtype=np.int64))))
        na_parts.append(face_normals[ue_fa[edge]])
        nb_parts.append(face_normals[ue_fb[edge]])
        isv_parts.append(np.zeros(len(edge), dtype=bool))

    sample_pts = np.vstack(pts_parts)
    sample_v = np.vstack(v_parts)
    sample_na = np.vstack(na_parts)
    sample_nb = np.vstack(nb_parts)
    sample_is_vert = np.concatenate(isv_parts)

    # Lazy graph structures built only if at least one candidate pair survives Steps 1-4
    graph_csr: Optional[csr_matrix] = None
    vert_tree: Optional[cKDTree] = None
    adj: Optional[Dict[int, List[Tuple[int, float]]]] = None
    vert_to_faces_cache: Dict[int, np.ndarray] = {}

    use_bvh = m > 128
    n_samples = len(sample_pts)
    use_tri_tree = False
    tri_tree: Optional[cKDTree] = None
    tri_small_idx: Optional[np.ndarray] = None
    tri_big_idx: Optional[np.ndarray] = None
    tri_r_cut = 0.0
    tri_rad: Optional[np.ndarray] = None
    big_s_indptr: Optional[np.ndarray] = None
    big_s_indices: Optional[np.ndarray] = None
    if use_bvh:
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            dx0 = v0 - centroids
            dx1 = v1 - centroids
            dx2 = v2 - centroids
            tri_rad = np.sqrt(
                np.maximum(
                    np.maximum(
                        dx0[:, 0] * dx0[:, 0] + dx0[:, 1] * dx0[:, 1] + dx0[:, 2] * dx0[:, 2],
                        dx1[:, 0] * dx1[:, 0] + dx1[:, 1] * dx1[:, 1] + dx1[:, 2] * dx1[:, 2],
                    ),
                    dx2[:, 0] * dx2[:, 0] + dx2[:, 1] * dx2[:, 1] + dx2[:, 2] * dx2[:, 2],
                )
            )
        eps64_os = float(np.finfo(np.float64).eps)
        coord_scale_os = max(float(np.abs(v_rel).max()), 1.0)
        q_pad_os = max(1e-6, 64.0 * eps64_os * coord_scale_os)
        r_med = float(np.median(tri_rad)) if np.all(np.isfinite(tri_rad)) else math.inf
        r_p96 = float(np.percentile(tri_rad, 96.0)) if np.all(np.isfinite(tri_rad)) else math.inf
        tri_r_cut = max(1.65 * r_med, r_p96, 1e-6)
        small_mask_t = tri_rad <= tri_r_cut
        tri_small_idx = np.flatnonzero(small_mask_t)
        tri_big_idx = np.flatnonzero(~small_mask_t)
        if (
            np.all(np.isfinite(tri_rad))
            and math.isfinite(q_pad_os)
            and len(tri_small_idx) > 0
            and len(tri_big_idx) <= max(4096, int(0.05 * m))
        ):
            tri_tree = cKDTree(centroids[tri_small_idx])
            use_tri_tree = True
            if len(tri_big_idx) > 0:
                sample_tree_big = cKDTree(sample_pts)
                big_r = (upper_bound_mm + tri_rad[tri_big_idx]) * (1.0 + 1e-12) + q_pad_os
                ball_big = sample_tree_big.query_ball_point(centroids[tri_big_idx], r=big_r, return_sorted=False)
                blens = np.fromiter((len(x) for x in ball_big), dtype=np.int64, count=len(tri_big_idx))
                if int(blens.sum()) > 0:
                    all_bt = np.repeat(tri_big_idx, blens)
                    all_bs = np.concatenate([np.asarray(x, dtype=np.int64) for x in ball_big])
                    ord_bs = np.argsort(all_bs)
                    all_bs = all_bs[ord_bs]
                    big_s_indices = all_bt[ord_bs]
                    b_counts = np.bincount(all_bs, minlength=n_samples)
                    big_s_indptr = np.empty(n_samples + 1, dtype=np.int64)
                    big_s_indptr[0] = 0
                    big_s_indptr[1:] = np.cumsum(b_counts, dtype=np.int64)
        v0_o = v0
        v1_o = v1
        v2_o = v2
        tmin_o = tri_min
        tmax_o = tri_max
        n_o = face_normals
        f_o = faces
    else:
        v0_o = v0
        v1_o = v1
        v2_o = v2
        tmin_o = tri_min
        tmax_o = tri_max
        n_o = face_normals
        f_o = faces

    sl_indptr: Optional[np.ndarray] = None
    sl_indices: Optional[np.ndarray] = None
    leaf_bounds = np.empty((0, 2), dtype=np.int64)
    leaf_min = np.empty((0, 3), dtype=np.float64)
    leaf_max = np.empty((0, 3), dtype=np.float64)
    leaf_sizes = np.empty(0, dtype=np.int64)
    if use_bvh and not use_tri_tree:
        order, leaf_bounds, leaf_min, leaf_max = _build_leaf_clusters(tri_min, tri_max, centroids, leaf_size=32)
        v0_o = v0[order]
        v1_o = v1[order]
        v2_o = v2[order]
        tmin_o = tri_min[order]
        tmax_o = tri_max[order]
        n_o = face_normals[order]
        f_o = faces[order]
        leaf_sizes = leaf_bounds[:, 1] - leaf_bounds[:, 0]
        leaf_centers = 0.5 * (leaf_min + leaf_max)
        leaf_radii = 0.5 * np.linalg.norm(leaf_max - leaf_min, axis=1)
        sample_tree = cKDTree(sample_pts)
        ub2 = upper_bound_mm * upper_bound_mm
        pair_s_parts: List[np.ndarray] = []
        pair_l_parts: List[np.ndarray] = []
        for li in range(len(leaf_centers)):
            cand_s = sample_tree.query_ball_point(
                leaf_centers[li],
                float(upper_bound_mm + leaf_radii[li] + 1e-6),
                return_sorted=False,
            )
            if not cand_s:
                continue
            s_idx = np.asarray(cand_s, dtype=np.int64)
            p_sel = sample_pts[s_idx]
            dx_l = np.maximum(np.maximum(leaf_min[li] - p_sel, 0.0), p_sel - leaf_max[li])
            d2_l = np.sum(dx_l * dx_l, axis=1)
            ok_ub = d2_l < ub2
            if np.any(ok_ub):
                s_ok = s_idx[ok_ub]
                pair_s_parts.append(s_ok)
                pair_l_parts.append(np.full(len(s_ok), li, dtype=np.int64))
        if pair_s_parts:
            all_s = np.concatenate(pair_s_parts)
            all_l = np.concatenate(pair_l_parts)
            ord_s = np.argsort(all_s, kind="mergesort")
            all_s = all_s[ord_s]
            sl_indices = all_l[ord_s]
            sl_counts = np.bincount(all_s, minlength=n_samples)
            sl_indptr = np.empty(n_samples + 1, dtype=np.int64)
            sl_indptr[0] = 0
            sl_indptr[1:] = np.cumsum(sl_counts, dtype=np.int64)
        else:
            sl_indptr = np.zeros(n_samples + 1, dtype=np.int64)
            sl_indices = np.empty(0, dtype=np.int64)

    best_d = upper_bound_mm
    batch_size = 65536 if use_tri_tree else (512 if use_bvh else n_samples)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for s_start in range(0, n_samples, batch_size):
            s_end = min(s_start + batch_size, n_samples)
            nb_pts = s_end - s_start
            p_b = sample_pts[s_start:s_end]
            sv_b = sample_v[s_start:s_end]
            na_b = sample_na[s_start:s_end]
            nb_b = sample_nb[s_start:s_end]
            isv_b = sample_is_vert[s_start:s_end]
            r2 = best_d * best_d

            if use_tri_tree and tri_tree is not None and tri_small_idx is not None:
                p_parts: List[np.ndarray] = []
                t_parts: List[np.ndarray] = []
                q_rad = (best_d + tri_r_cut) * (1.0 + 1e-12) + q_pad_os
                # Same padded radius, emitted directly as sparse index pairs
                # instead of a Python list and an ndarray per sample.
                near = cKDTree(p_b).sparse_distance_matrix(tri_tree, q_rad, output_type="ndarray")
                if near.size:
                    p_parts.append(near["i"])
                    t_parts.append(tri_small_idx[near["j"]])
                if big_s_indptr is not None and big_s_indices is not None:
                    b0_pos = int(big_s_indptr[s_start])
                    b1_pos = int(big_s_indptr[s_end])
                    if b1_pos > b0_pos:
                        blens_b = big_s_indptr[s_start + 1 : s_end + 1] - big_s_indptr[s_start:s_end]
                        p_parts.append(np.repeat(np.arange(nb_pts, dtype=np.int64), blens_b))
                        t_parts.append(big_s_indices[b0_pos:b1_pos])
                if not p_parts:
                    continue
                p_local = p_parts[0] if len(p_parts) == 1 else np.concatenate(p_parts)
                tri_ord = t_parts[0] if len(t_parts) == 1 else np.concatenate(t_parts)
            elif use_bvh and sl_indptr is not None and sl_indices is not None:
                row_start_pos = int(sl_indptr[s_start])
                row_end_pos = int(sl_indptr[s_end])
                total_pl = row_end_pos - row_start_pos
                if total_pl == 0:
                    continue
                lens = sl_indptr[s_start + 1 : s_end + 1] - sl_indptr[s_start:s_end]
                hit_p_raw = np.repeat(np.arange(nb_pts, dtype=np.int64), lens)
                hit_l_raw = sl_indices[row_start_pos:row_end_pos]
                p_sel = p_b[hit_p_raw]
                dx_l = np.maximum(np.maximum(leaf_min[hit_l_raw] - p_sel, 0.0), p_sel - leaf_max[hit_l_raw])
                d2_l = np.sum(dx_l * dx_l, axis=1)
                ok_l = d2_l < r2
                if not np.any(ok_l):
                    continue
                hit_p = hit_p_raw[ok_l]
                hit_l = hit_l_raw[ok_l]
                counts = leaf_sizes[hit_l]
                total_pairs = int(counts.sum())
                if total_pairs == 0:
                    continue
                p_local = np.repeat(hit_p, counts)
                starts_rep = np.repeat(leaf_bounds[hit_l, 0], counts)
                offsets = np.arange(total_pairs, dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)
                tri_ord = starts_rep + offsets
            else:
                p_local = np.repeat(np.arange(nb_pts, dtype=np.int64), m)
                tri_ord = np.tile(np.arange(m, dtype=np.int64), nb_pts)

            # 1. Axis-by-axis 1D triangle AABB prefilter (exact nearby subtraction, zero 3D temps)
            px_b = p_b[p_local, 0]
            keep_x = ((tmin_o[tri_ord, 0] - px_b) <= best_d) & ((px_b - tmax_o[tri_ord, 0]) <= best_d)
            if not np.any(keep_x):
                continue
            p_local = p_local[keep_x]
            tri_ord = tri_ord[keep_x]
            py_b = p_b[p_local, 1]
            keep_y = ((tmin_o[tri_ord, 1] - py_b) <= best_d) & ((py_b - tmax_o[tri_ord, 1]) <= best_d)
            if not np.any(keep_y):
                continue
            p_local = p_local[keep_y]
            tri_ord = tri_ord[keep_y]
            pz_b = p_b[p_local, 2]
            keep_z = ((tmin_o[tri_ord, 2] - pz_b) <= best_d) & ((pz_b - tmax_o[tri_ord, 2]) <= best_d)
            if not np.any(keep_z):
                continue
            p_local = p_local[keep_z]
            tri_ord = tri_ord[keep_z]

            # 2. Exclude 1-ring vertex-adjacent target triangles
            t0 = f_o[tri_ord, 0]
            t1 = f_o[tri_ord, 1]
            t2 = f_o[tri_ord, 2]
            sv0 = sv_b[p_local, 0]
            sv1 = sv_b[p_local, 1]
            sv2 = sv_b[p_local, 2]
            non_adj = ~(
                (t0 == sv0) | (t0 == sv1) | (t0 == sv2)
                | (t1 == sv0) | (t1 == sv1) | (t1 == sv2)
                | (t2 == sv0) | (t2 == sv1) | (t2 == sv2)
            )
            if not np.any(non_adj):
                continue
            p_local = p_local[non_adj]
            tri_ord = tri_ord[non_adj]

            # 3. Vectorized opposing-normal prefilter (eliminates same-sheet pairs before triangle distance)
            nt_pair = n_o[tri_ord]
            nd_a = np.einsum("ij,ij->i", na_b[p_local], nt_pair)
            nd_b = np.einsum("ij,ij->i", nb_b[p_local], nt_pair)
            opp_n = np.where(isv_b[p_local], nd_a < 0.5, np.minimum(nd_a, nd_b) < -1e-3)
            if not np.any(opp_n):
                continue
            p_local = p_local[opp_n]
            tri_ord = tri_ord[opp_n]

            # 4. Exact triangle AABB distance < best_d and inward half-space filter (v0_tgt - P) . n_tgt > 0
            p_pair = p_b[p_local]
            dx_t = np.maximum(np.maximum(tmin_o[tri_ord] - p_pair, 0.0), p_pair - tmax_o[tri_ord])
            d2_t = np.sum(dx_t * dx_t, axis=1)
            signed_tgt = np.einsum("ij,ij->i", v0_o[tri_ord] - p_pair, n_o[tri_ord])
            cand_mask = (d2_t < r2) & (signed_tgt > 1e-6)
            if not np.any(cand_mask):
                continue
            p_local = p_local[cand_mask]
            tri_ord = tri_ord[cand_mask]
            p_pair = p_pair[cand_mask]

            # 4. Exact closest point on target triangle
            q_pair = mesh_offset.closest_point_on_triangles(p_pair, v0_o[tri_ord], v1_o[tri_ord], v2_o[tri_ord])
            vec = q_pair - p_pair
            d_arr = np.linalg.norm(vec, axis=1)
            ok_d = np.isfinite(d_arr) & (d_arr > _RAY_HIT_EPS_MM) & (d_arr < best_d - 1e-9)
            if not np.any(ok_d):
                continue
            p_local = p_local[ok_d]
            tri_ord = tri_ord[ok_d]
            p_pair = p_pair[ok_d]
            q_pair = q_pair[ok_d]
            vec = vec[ok_d]
            d_arr = d_arr[ok_d]

            u_pq = vec / d_arr[:, None]
            dot_tgt = np.einsum("ij,ij->i", u_pq, n_o[tri_ord])
            isv_pair = isv_b[p_local]
            dot_na = np.einsum("ij,ij->i", u_pq, na_b[p_local])
            dot_nb = np.einsum("ij,ij->i", u_pq, nb_b[p_local])
            inward_ok = isv_pair | (np.minimum(dot_na, dot_nb) < -1e-3)
            ok_dir = (dot_tgt > 1e-3) & inward_ok
            if not np.any(ok_dir):
                continue
            p_local = p_local[ok_dir]
            tri_ord = tri_ord[ok_dir]
            p_pair = p_pair[ok_dir]
            q_pair = q_pair[ok_dir]
            u_pq = u_pq[ok_dir]
            d_arr = d_arr[ok_dir]

            if graph_csr is None:
                non_self = ue_u != ue_w
                gu = ue_u[non_self]
                gw = ue_w[non_self]
                gl = np.maximum(ue_len[non_self], np.finfo(np.float64).tiny)
                n_v_total = len(v_rel)
                g_rows = np.concatenate((gu, gw))
                g_cols = np.concatenate((gw, gu))
                g_data = np.concatenate((gl, gl))
                graph_csr = csr_matrix((g_data, (g_rows, g_cols)), shape=(n_v_total, n_v_total), dtype=np.float64)
                if n_v_total > 4096:
                    vert_tree = cKDTree(v_rel)

            # In-batch compiled-C csgraph.dijkstra exact detour prefilter (0-ULP equivalent via ±1e-9 tie fallback)
            n_cand = len(p_local)
            src_mat = sv_b[p_local]
            tgt_mat = f_o[tri_ord]
            valid_src = src_mat >= 0
            u_srcs = np.unique(src_mat[valid_src])
            src_local = np.where(
                valid_src,
                np.searchsorted(u_srcs, np.where(valid_src, src_mat, u_srcs[0])),
                -1,
            )
            dmax = float(d_arr.max())
            d_limit = 3.0 * dmax + 2e-9
            n_u = len(u_srcs)
            n_v_total = len(v_rel)
            d_pair = np.full(n_cand, np.inf, dtype=np.float64)
            chunk_rows = max(1, min(256, 16_000_000 // max(1, n_v_total)))

            for c0 in range(0, n_u, chunk_rows):
                c1 = min(c0 + chunk_rows, n_u)
                chunk_u = u_srcs[c0:c1]
                use_sub = False
                vr = np.empty(0, dtype=np.int64)
                if vert_tree is not None:
                    vr_lists = vert_tree.query_ball_point(
                        v_rel[chunk_u],
                        3.0 * dmax + 1e-6,
                        return_sorted=False,
                    )
                    vr_cand = np.unique(np.fromiter((vi for lst in vr_lists for vi in lst), dtype=np.int64))
                    if len(vr_cand) > 0 and len(vr_cand) < (n_v_total // 2):
                        vr = vr_cand
                        use_sub = True
                if use_sub:
                    g_sub = graph_csr[vr][:, vr]
                    sub_srcs = np.searchsorted(vr, chunk_u)
                    dist_chunk = _csgraph_dijkstra(g_sub, directed=False, indices=sub_srcs, limit=d_limit)
                else:
                    dist_chunk = _csgraph_dijkstra(graph_csr, directed=False, indices=chunk_u, limit=d_limit)
                if dist_chunk.ndim == 1:
                    dist_chunk = dist_chunk[None, :]
                for slot in range(3):
                    sl = src_local[:, slot]
                    in_chunk = (sl >= c0) & (sl < c1)
                    if not np.any(in_chunk):
                        continue
                    ci = np.flatnonzero(in_chunk)
                    r_idx = sl[ci] - c0
                    if use_sub:
                        t0_c = tgt_mat[ci, 0]
                        t1_c = tgt_mat[ci, 1]
                        t2_c = tgt_mat[ci, 2]
                        n_vr = len(vr)
                        p0 = np.searchsorted(vr, t0_c)
                        p0c = np.minimum(p0, n_vr - 1)
                        in0 = (p0 < n_vr) & (vr[p0c] == t0_c)
                        d0 = np.where(in0, dist_chunk[r_idx, np.where(in0, p0c, 0)], np.inf)
                        p1 = np.searchsorted(vr, t1_c)
                        p1c = np.minimum(p1, n_vr - 1)
                        in1 = (p1 < n_vr) & (vr[p1c] == t1_c)
                        d1 = np.where(in1, dist_chunk[r_idx, np.where(in1, p1c, 0)], np.inf)
                        p2 = np.searchsorted(vr, t2_c)
                        p2c = np.minimum(p2, n_vr - 1)
                        in2 = (p2 < n_vr) & (vr[p2c] == t2_c)
                        d2 = np.where(in2, dist_chunk[r_idx, np.where(in2, p2c, 0)], np.inf)
                    else:
                        d0 = dist_chunk[r_idx, tgt_mat[ci, 0]]
                        d1 = dist_chunk[r_idx, tgt_mat[ci, 1]]
                        d2 = dist_chunk[r_idx, tgt_mat[ci, 2]]
                    d_slot = np.minimum(np.minimum(d0, d1), d2)
                    d_pair[ci] = np.minimum(d_pair[ci], d_slot)

            cutoff_arr = 3.0 * d_arr
            detour_reject = d_pair <= cutoff_arr - 1e-9
            detour_keep = d_pair > cutoff_arr + 1e-9
            detour_tie = ~(detour_reject | detour_keep)

            # 5. Sort surviving pairs ascending by d and stop immediately at the first confirmed opposing sheet
            order_c = np.argsort(d_arr)
            for idx_c in order_c:
                d_val = float(d_arr[idx_c])
                if d_val >= best_d - 1e-9:
                    break
                pl = int(p_local[idx_c])
                to = int(tri_ord[idx_c])
                u_dir = u_pq[idx_c]
                if bool(isv_b[pl]):
                    vid = int(sv_b[pl, 0])
                    nt_vec = n_o[to]
                    inc_f = vert_to_faces_cache.get(vid)
                    if inc_f is None:
                        inc_f = np.flatnonzero(
                            (faces[:, 0] == vid) | (faces[:, 1] == vid) | (faces[:, 2] == vid)
                        )
                        vert_to_faces_cache[vid] = inc_f
                    inc_n = face_normals[inc_f]
                    if not bool(np.any((inc_n @ nt_vec < -1e-3) & (inc_n @ u_dir < -1e-3))):
                        continue
                # Reject local convex ridges / same-sheet creases where shortest surface path <= 3.0 * d
                if detour_reject[idx_c]:
                    continue
                if detour_tie[idx_c]:
                    if adj is None:
                        adj = {}
                        for ei in range(n_e):
                            u_i = int(ue_u[ei])
                            w_i = int(ue_w[ei])
                            el = float(ue_len[ei])
                            adj.setdefault(u_i, []).append((w_i, el))
                            adj.setdefault(w_i, []).append((u_i, el))
                    src_v_tuple = tuple(int(v_i) for v_i in sv_b[pl] if int(v_i) >= 0)
                    tgt_v_tuple = (int(f_o[to, 0]), int(f_o[to, 1]), int(f_o[to, 2]))
                    if _surface_within_detour_cutoff(src_v_tuple, tgt_v_tuple, v_rel, adj, 3.0 * d_val):
                        continue
                p_pt = p_pair[idx_c]
                q_pt = q_pair[idx_c]
                mid_pt = 0.5 * (p_pt + q_pt)
                wn = accel.winding_number_point if accel is not None else (lambda pt_: _winding_number_point(pt_, v_rel, faces))
                if wn(mid_pt) <= 0.5:
                    continue
                if wn(p_pt + 0.25 * (q_pt - p_pt)) <= 0.5:
                    continue
                if wn(p_pt + 0.75 * (q_pt - p_pt)) <= 0.5:
                    continue
                seg_hits = _ray_hits_mesh_all(p_pt + 1e-5 * u_dir, u_dir, v_rel, faces, face_normals, t_min=1e-5)
                if seg_hits and seg_hits[0][0] < d_val - 1e-4:
                    continue
                best_d = d_val
                break

    return best_d


def _slice_segments_2d(
    pt: np.ndarray,
    axis_hat: np.ndarray,
    v_rel: np.ndarray,
    sub_faces: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact marching-squares plane slice (X - pt) . axis_hat == 0 projected to orthonormal 2D plane."""
    if len(sub_faces) == 0:
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty
    d = (v_rel - pt[None, :]) @ axis_hat
    s = d >= 0.0
    sf = s[sub_faces]
    s_sum = sf.sum(axis=1)
    cross_mask = (s_sum == 1) | (s_sum == 2)
    if not np.any(cross_mask):
        empty = np.empty((0, 2), dtype=np.float64)
        return empty, empty
    cf = sub_faces[cross_mask]
    cs = sf[cross_mask]
    lone_is_true = s_sum[cross_mask] == 1
    is_lone = cs == lone_is_true[:, None]
    lone_col = np.argmax(is_lone, axis=1)
    col_a = (lone_col + 1) % 3
    col_b = (lone_col + 2) % 3
    rows = np.arange(len(cf), dtype=np.int64)
    i_lone = cf[rows, lone_col]
    i_a = cf[rows, col_a]
    i_b = cf[rows, col_b]
    d_lone = d[i_lone]
    d_a = d[i_a]
    d_b = d[i_b]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ta = d_lone / (d_lone - d_a)
        tb = d_lone / (d_lone - d_b)
        p1 = v_rel[i_lone] + ta[:, None] * (v_rel[i_a] - v_rel[i_lone]) - pt[None, :]
        p2 = v_rel[i_lone] + tb[:, None] * (v_rel[i_b] - v_rel[i_lone]) - pt[None, :]
    u, w = _inplane_basis(axis_hat)
    a2 = np.column_stack((p1 @ u, p1 @ w))
    b2 = np.column_stack((p2 @ u, p2 @ w))
    valid = np.all(np.isfinite(a2), axis=1) & np.all(np.isfinite(b2), axis=1)
    return a2[valid], b2[valid]


def _angular_enclosure_rad(
    pt: np.ndarray,
    axis_hat: np.ndarray,
    v_rel: np.ndarray,
    sub_faces: np.ndarray,
    *,
    max_radius: Optional[float] = None,
) -> float:
    """Exact SO(2)/SE(3)-invariant azimuthal angular enclosure (in [0, 2*pi]) around pt in plane perp to axis_hat."""
    a2, b2 = _slice_segments_2d(pt, axis_hat, v_rel, sub_faces)
    if len(a2) == 0:
        return 0.0
    if max_radius is not None:
        r2 = float(max_radius) * float(max_radius)
        d2 = b2 - a2
        qa = np.sum(d2 * d2, axis=1)
        qb = np.sum(a2 * d2, axis=1)
        qc = np.sum(a2 * a2, axis=1) - r2
        disc = qb * qb - qa * qc
        keep = (qa > 1e-24) & (disc > 0.0)
        if not np.any(keep):
            return 0.0
        a2 = a2[keep]
        d2 = d2[keep]
        qa = qa[keep]
        qb = qb[keep]
        sqrt_d = np.sqrt(disc[keep])
        t0 = np.maximum(0.0, (-qb - sqrt_d) / qa)
        t1 = np.minimum(1.0, (-qb + sqrt_d) / qa)
        seg_ok = t1 > t0 + 1e-12
        if not np.any(seg_ok):
            return 0.0
        a_clip = a2[seg_ok] + t0[seg_ok, None] * d2[seg_ok]
        b_clip = a2[seg_ok] + t1[seg_ok, None] * d2[seg_ok]
        a2, b2 = a_clip, b_clip

    ra = np.hypot(a2[:, 0], a2[:, 1])
    rb = np.hypot(b2[:, 0], b2[:, 1])
    cross2 = a2[:, 0] * b2[:, 1] - a2[:, 1] * b2[:, 0]
    dot2 = a2[:, 0] * b2[:, 0] + a2[:, 1] * b2[:, 1]
    dth = np.arctan2(cross2, dot2)
    valid = (ra > 1e-12) & (rb > 1e-12) & (np.abs(dth) > 1e-12)
    if not np.any(valid):
        return 0.0
    a2 = a2[valid]
    dth = dth[valid]
    th_a = np.arctan2(a2[:, 1], a2[:, 0])
    two_pi = 2.0 * math.pi
    intervals: List[Tuple[float, float]] = []
    for i in range(len(th_a)):
        t_start = float(th_a[i])
        t_end = t_start + float(dth[i])
        lo = t_start if t_start <= t_end else t_end
        hi = t_end if t_start <= t_end else t_start
        shift = math.floor(lo / two_pi) * two_pi
        lo -= shift
        hi -= shift
        if hi <= two_pi:
            intervals.append((lo, hi))
        else:
            intervals.append((lo, two_pi))
            intervals.append((0.0, min(two_pi, hi - two_pi)))
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    cur_lo, cur_hi = intervals[0]
    for lo, hi in intervals[1:]:
        if lo <= cur_hi + 1e-7:
            if hi > cur_hi:
                cur_hi = hi
        else:
            total += cur_hi - cur_lo
            cur_lo, cur_hi = lo, hi
    total += cur_hi - cur_lo
    return min(two_pi, total)


def _min_slice_radial_clearance(
    pt: np.ndarray,
    axis_hat: np.ndarray,
    v_rel: np.ndarray,
    sub_faces: np.ndarray,
) -> Optional[float]:
    """Exact minimum 2D radial clearance from pt to mesh cross-section in plane perp to axis_hat."""
    a2, b2 = _slice_segments_2d(pt, axis_hat, v_rel, sub_faces)
    if len(a2) == 0:
        return None
    return _point_to_segments_2d(np.zeros(2, dtype=np.float64), a2, b2)


def _point_in_closed_2d_cavity_loop(
    pt: np.ndarray,
    axis_hat: np.ndarray,
    v_rel: np.ndarray,
    sub_faces: np.ndarray,
) -> bool:
    """Exact topological 2D closed-loop cavity enclosure test on plane (X - pt) . axis_hat == 0.

    Uses exact closed-manifold edge-key cycle tracing (zero floating-point welding) and signed 2D
    winding numbers. Returns True iff pt lies strictly in air enclosed inside an inner CW cavity
    boundary loop (w <= -0.5) nested inside an outer CCW solid loop (w >= +0.5), rejecting open
    corridors and solid genus-0 overhanging baffle-labyrinths.
    """
    if len(sub_faces) == 0:
        return False
    d = (v_rel - pt[None, :]) @ axis_hat
    s = d >= 0.0
    sf = s[sub_faces]
    s_sum = sf.sum(axis=1)
    cross_mask = (s_sum == 1) | (s_sum == 2)
    if not np.any(cross_mask):
        return False
    cf = sub_faces[cross_mask]
    cs = sf[cross_mask]
    lone_is_true = s_sum[cross_mask] == 1
    is_lone = cs == lone_is_true[:, None]
    lone_col = np.argmax(is_lone, axis=1)
    col_a = (lone_col + 1) % 3
    col_b = (lone_col + 2) % 3
    rows = np.arange(len(cf), dtype=np.int64)
    i_lone = cf[rows, lone_col]
    i_a = cf[rows, col_a]
    i_b = cf[rows, col_b]
    d_lone = d[i_lone]
    d_a = d[i_a]
    d_b = d[i_b]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ta = np.clip(d_lone / (d_lone - d_a), 0.0, 1.0)
        tb = np.clip(d_lone / (d_lone - d_b), 0.0, 1.0)
        pa = v_rel[i_lone] + ta[:, None] * (v_rel[i_a] - v_rel[i_lone]) - pt[None, :]
        pb = v_rel[i_lone] + tb[:, None] * (v_rel[i_b] - v_rel[i_lone]) - pt[None, :]

    # Orient every slice segment consistently along axis_hat x n_face (CCW around solid, CW around cavity)
    p_start = np.where(lone_is_true[:, None], pa, pb)
    p_end = np.where(lone_is_true[:, None], pb, pa)
    u, w = _inplane_basis(axis_hat)
    a2 = np.column_stack((p_start @ u, p_start @ w))
    b2 = np.column_stack((p_end @ u, p_end @ w))
    if not (np.all(np.isfinite(a2)) and np.all(np.isfinite(b2))):
        return False
    if _point_to_segments_2d(np.zeros(2, dtype=np.float64), a2, b2) <= 1e-9:
        return False

    nv64 = np.int64(len(v_rel))
    key_a = np.minimum(i_lone, i_a) * nv64 + np.maximum(i_lone, i_a)
    key_b = np.minimum(i_lone, i_b) * nv64 + np.maximum(i_lone, i_b)
    k_start = np.where(lone_is_true, key_a, key_b)
    k_end = np.where(lone_is_true, key_b, key_a)

    n_seg = len(k_start)
    out_map: Dict[int, List[int]] = {}
    for si in range(n_seg):
        out_map.setdefault(int(k_start[si]), []).append(si)

    used = np.zeros(n_seg, dtype=bool)
    has_inner_cavity = False
    has_outer_solid = False
    total_w = 0.0
    inv_two_pi = 1.0 / (2.0 * math.pi)
    for start_si in range(n_seg):
        if used[start_si]:
            continue
        first_key = int(k_start[start_si])
        cur_si = start_si
        dth_list: List[float] = []
        closed_cycle = False
        for _ in range(n_seg + 1):
            if used[cur_si]:
                break
            used[cur_si] = True
            ax = float(a2[cur_si, 0])
            ay = float(a2[cur_si, 1])
            bx = float(b2[cur_si, 0])
            by = float(b2[cur_si, 1])
            cross2 = ax * by - ay * bx
            dot2 = ax * bx + ay * by
            if cross2 != 0.0 or dot2 != 0.0:
                dth_list.append(math.atan2(cross2, dot2))
            nxt_key = int(k_end[cur_si])
            if nxt_key == first_key:
                closed_cycle = True
                break
            cands = [cand for cand in out_map.get(nxt_key, ()) if not used[cand]]
            if not cands:
                break
            cur_si = cands[0]
        if not closed_cycle:
            continue
        w_loop = math.fsum(dth_list) * inv_two_pi
        total_w += w_loop
        if w_loop <= -0.5:
            has_inner_cavity = True
        elif w_loop >= 0.5:
            has_outer_solid = True

    return has_inner_cavity and has_outer_solid and abs(total_w) < 0.25


def _clip_poly_axial_slab(
    tri_3d: np.ndarray,
    s_lo: float,
    s_hi: float,
) -> List[Tuple[float, float, float]]:
    """Exact Sutherland-Hodgman clip of a 3D triangle in (x, y, s) frame against s_lo <= s <= s_hi."""
    poly: List[Tuple[float, float, float]] = [
        (float(tri_3d[0, 0]), float(tri_3d[0, 1]), float(tri_3d[0, 2])),
        (float(tri_3d[1, 0]), float(tri_3d[1, 1]), float(tri_3d[1, 2])),
        (float(tri_3d[2, 0]), float(tri_3d[2, 1]), float(tri_3d[2, 2])),
    ]
    # Clip s >= s_lo
    out_lo: List[Tuple[float, float, float]] = []
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        in_a = a[2] >= s_lo
        in_b = b[2] >= s_lo
        if in_a:
            out_lo.append(a)
        if in_a != in_b:
            denom = b[2] - a[2]
            t = 0.0 if abs(denom) <= 1e-18 else min(max((s_lo - a[2]) / denom, 0.0), 1.0)
            out_lo.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), s_lo))
    if not out_lo:
        return []
    # Clip s <= s_hi
    out_hi: List[Tuple[float, float, float]] = []
    n = len(out_lo)
    for i in range(n):
        a = out_lo[i]
        b = out_lo[(i + 1) % n]
        in_a = a[2] <= s_hi
        in_b = b[2] <= s_hi
        if in_a:
            out_hi.append(a)
        if in_a != in_b:
            denom = b[2] - a[2]
            t = 0.0 if abs(denom) <= 1e-18 else min(max((s_hi - a[2]) / denom, 0.0), 1.0)
            out_hi.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), s_hi))
    return out_hi


def _min_axial_slab_radial_clearance(
    pt: np.ndarray,
    axis_hat: np.ndarray,
    s_lo: float,
    s_hi: float,
    v_rel: np.ndarray,
    sub_faces: np.ndarray,
) -> Optional[float]:
    """Exact continuous minimum perpendicular distance from axial segment [s_lo, s_hi] to all mesh triangles."""
    if len(sub_faces) == 0 or s_hi < s_lo - 1e-12:
        return None
    u, w = _inplane_basis(axis_hat)
    rel = v_rel - pt[None, :]
    p3 = np.column_stack((rel @ u, rel @ w, rel @ axis_hat))
    s_v = p3[:, 2]
    s0 = s_v[sub_faces[:, 0]]
    s1 = s_v[sub_faces[:, 1]]
    s2 = s_v[sub_faces[:, 2]]
    t_smin = np.minimum(np.minimum(s0, s1), s2)
    t_smax = np.maximum(np.maximum(s0, s1), s2)
    in_slab = (t_smax >= s_lo - 1e-12) & (t_smin <= s_hi + 1e-12)
    if not np.any(in_slab):
        return None

    best_r = math.inf
    zero2 = np.zeros(2, dtype=np.float64)
    full_mask = in_slab & (t_smin >= s_lo - 1e-12) & (t_smax <= s_hi + 1e-12)
    if np.any(full_mask):
        ff = sub_faces[full_mask]
        a2 = p3[ff[:, 0], :2]
        b2 = p3[ff[:, 1], :2]
        c2 = p3[ff[:, 2], :2]
        if _point_in_triangles_2d(zero2, a2, b2, c2):
            return 0.0
        ea = np.vstack([a2, b2, c2])
        eb = np.vstack([b2, c2, a2])
        d_full = _point_to_segments_2d(zero2, ea, eb)
        if d_full < best_r:
            best_r = d_full

    straddle_idx = np.flatnonzero(in_slab & ~full_mask)
    # Clip in the original order, then evaluate equal-size polygon fans and
    # edges in batches. Each fan still starts at its own vertex zero.
    for start in range(0, len(straddle_idx), 8192):
        by_size: Dict[int, list] = {}
        for fi in straddle_idx[start:start + 8192]:
            poly = _clip_poly_axial_slab(p3[sub_faces[fi]], s_lo, s_hi)
            if len(poly) == 1:
                best_r = min(best_r, math.hypot(poly[0][0], poly[0][1]))
            elif poly:
                by_size.setdefault(len(poly), []).append(poly)
        for size, polys in by_size.items():
            xy = np.asarray(polys, dtype=np.float64)[:, :, :2]
            if size == 2:
                ea, eb = xy[:, 0], xy[:, 1]
            else:
                ta = np.repeat(xy[:, 0], size - 2, axis=0)
                tb = xy[:, 1:-1].reshape(-1, 2)
                tc = xy[:, 2:].reshape(-1, 2)
                if _point_in_triangles_2d(zero2, ta, tb, tc):
                    return 0.0
                ea = xy.reshape(-1, 2)
                eb = np.roll(xy, -1, axis=1).reshape(-1, 2)
            best_r = min(best_r, _point_to_segments_2d(zero2, ea, eb))

    return best_r if math.isfinite(best_r) else None


def _single_component_has_hollow_cavity(
    v_rel: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    h_vert: np.ndarray,
    n_hat: np.ndarray,
    h_min_model: float,
    model_height: float,
    planarity_tol: float,
    *,
    accel: Optional[_RayAndSliceIndex] = None,
) -> bool:
    """Verify a closed shell actually encloses a topologically closed 2D interior hollow cavity."""
    del h_vert
    centroids = (v_rel[faces[:, 0]] + v_rel[faces[:, 1]] + v_rel[faces[:, 2]]) * (1.0 / 3.0)
    h_cent = centroids @ n_hat
    down_align = -(face_normals @ n_hat)
    # Candidate interior cavity ceiling faces: downward-facing strictly above the base zone
    cand_idx = np.flatnonzero(
        (down_align >= 0.5) & (h_cent > h_min_model + max(planarity_tol, 0.05 * model_height, 0.25))
    )
    if len(cand_idx) == 0:
        return False
    # Check deterministic subset (or all if small) for outward rays hitting an opposing cavity floor across air
    step = max(1, len(cand_idx) // 128)
    slice_fracs = (0.50, 0.25, 0.75, 0.12, 0.88)
    for fi in cand_idx[::step]:
        c_pt = centroids[fi]
        nf = face_normals[fi]
        # Outward ray (+nf) across cavity air should hit an opposing cavity floor face (dot(nf, n_hit) <= -0.5)
        out_hits = _ray_hits_mesh_all(c_pt, nf, v_rel, faces, face_normals)
        if not out_hits:
            continue
        t_floor, hit_fi, hit_dot = out_hits[0]
        if hit_fi != int(fi) and hit_dot <= _CAVITY_OPPOSING_DOT_MAX:
            # Verify there is solid roof above this ceiling face (inward ray -nf exits outer roof)
            in_hits = _ray_hits_mesh_all(c_pt, -nf, v_rel, faces, face_normals)
            if in_hits and in_hits[0][2] > 0.0:
                # P1-3R2: Test topological 2D closed-loop cavity enclosure across multiple vertical heights
                # (handles valid side-wall drains intersecting mid-cavity AND rejects genus-0 baffle labyrinths).
                for frac in slice_fracs:
                    q_cav = c_pt + frac * t_floor * nf
                    w_q = accel.winding_number_point(q_cav) if accel is not None else _winding_number_point(q_cav, v_rel, faces)
                    if w_q < 0.5 and (
                        accel.point_in_closed_2d_cavity_loop(q_cav)
                        if accel is not None
                        else _point_in_closed_2d_cavity_loop(q_cav, n_hat, v_rel, faces)
                    ):
                        return True
    return False


def _is_blind_pocket_recess(
    p_out: np.ndarray,
    n_out: np.ndarray,
    radius_mm: float,
    v_rel: np.ndarray,
    outer_faces: np.ndarray,
    n_hat: np.ndarray,
    h_min_model: float,
    planarity_tol: float,
) -> bool:
    """SE(3)-invariant distance-capped angular check detecting blind-pocket/slot recesses without U-arch false fails."""
    probe = p_out + 0.05 * n_out
    if _angular_enclosure_rad(probe, n_out, v_rel, outer_faces, max_radius=2.0 * radius_mm) > math.pi:
        return True
    # Recessed downward-facing base slot strictly above the build-plate plane traps resin against build plate
    if (
        float(n_out @ (-n_hat)) >= _BASE_PATCH_COS_MIN
        and float(p_out @ n_hat) > h_min_model + 0.05
    ):
        base_r_cap = max(3.0 * radius_mm, radius_mm + 4.0)
        if _angular_enclosure_rad(probe, n_out, v_rel, outer_faces, max_radius=base_r_cap) > math.pi:
            return True
    return False


def _drain_connects_to_cavity(
    dh: DrainHoleSpec,
    d_rel: np.ndarray,
    v_rel: np.ndarray,
    f_all: np.ndarray,
    n_all: np.ndarray,
    f_outer: np.ndarray,
    n_outer: np.ndarray,
    inner_cavities: List[Tuple[np.ndarray, np.ndarray]],
    n_hat: np.ndarray,
    h_min_model: float,
    planarity_tol: float,
    min_drain_r: float,
    min_wall: float,
    measured_min_wall_mm: float,
    *,
    outer_has_self_cavity: bool = False,
    outer_accel: Optional[_RayAndSliceIndex] = None,
) -> Optional[int]:
    """Verify exact 3D geometric drain connectivity bridging exterior <-> hollow cavity; return connected cavity id."""
    anchor_tol = max(planarity_tol, 0.25)

    if len(inner_cavities) >= 1:
        # Topology A: nested multi-component hollow shell (outer shell + one or more enclosed inverted inner cavities)
        dist_out, p_out, n_out = _closest_surface_point(d_rel, v_rel, f_outer, n_outer)
        topo_a_ok = dist_out <= anchor_tol
        if topo_a_ok and dist_out > 1e-4:
            for f_c, _ in inner_cavities:
                if abs(_winding_number_point(d_rel, v_rel, f_c)) > 0.5:
                    topo_a_ok = False
                    break
        if topo_a_ok:
            out_obs = _ray_hits_mesh_all(p_out + 0.05 * n_out, n_out, v_rel, f_outer, n_outer)
            if out_obs and out_obs[0][0] <= 2.0 * dh.radius_mm:
                topo_a_ok = False
            elif _is_blind_pocket_recess(p_out, n_out, dh.radius_mm, v_rel, f_outer, n_hat, h_min_model, planarity_tol):
                topo_a_ok = False
        if topo_a_ok:
            if dh.axis_lps is not None:
                d_bore = np.asarray(dh.axis_lps, dtype=np.float64)
                align = float(d_bore @ (-n_out))
                if abs(align) < 0.1:
                    topo_a_ok = False
                elif align < 0.0:
                    d_bore = -d_bore
            else:
                d_bore = -n_out
        if topo_a_ok:
            # Trace inward from p_out through solid wall -> find nearest pierced inner cavity before hitting f_outer again
            start = p_out + 1e-5 * d_bore
            best_cid: Optional[int] = None
            best_t_in = math.inf
            for cid, (f_c, n_c) in enumerate(inner_cavities):
                c_hits = _ray_hits_mesh_all(start, d_bore, v_rel, f_c, n_c)
                if c_hits and c_hits[0][0] < best_t_in:
                    best_t_in = c_hits[0][0]
                    best_cid = cid
            if best_cid is not None and math.isfinite(best_t_in):
                outer_hits = _ray_hits_mesh_all(start, d_bore, v_rel, f_outer, n_outer)
                if (not outer_hits or outer_hits[0][0] > best_t_in + 1e-6) and (
                    dh.depth_mm is None or dh.depth_mm >= best_t_in - 1e-6
                ):
                    mid_pt = start + 0.5 * best_t_in * d_bore
                    past_pt = start + (best_t_in + min(0.05, 0.25 * best_t_in)) * d_bore
                    if _winding_number_point(mid_pt, v_rel, f_outer) > 0.5:
                        mid_in_any_cav = any(
                            abs(_winding_number_point(mid_pt, v_rel, f_c)) > 0.5 for f_c, _ in inner_cavities
                        )
                        if (not mid_in_any_cav) and abs(
                            _winding_number_point(past_pt, v_rel, inner_cavities[best_cid][0])
                        ) > 0.5:
                            return best_cid
        if not outer_has_self_cavity:
            return None

    # Topology B: physical-drain or planned-wall cavity inside the outer shell (1-comp hollow or mixed 2-comp f_outer)
    f_b = f_outer if len(inner_cavities) >= 1 else f_all
    n_b = n_outer if len(inner_cavities) >= 1 else n_all
    self_cid = len(inner_cavities)
    in_solid = _winding_number_point(d_rel, v_rel, f_b) > 0.5
    dist_mesh, p_surf, n_surf = _closest_surface_point(d_rel, v_rel, f_b, n_b)

    # Sub-case B1: Physical through-bore opening already cut in the mesh wall
    if not in_solid and dist_mesh <= dh.radius_mm + max(planarity_tol, 0.75):
        cand_dirs: List[np.ndarray] = []
        if dh.axis_lps is not None:
            ax = np.asarray(dh.axis_lps, dtype=np.float64)
            cand_dirs.append(ax)
            cand_dirs.append(-ax)
        else:
            cand_dirs.append(n_hat)
            # SE(3)-invariant bore-axis inference from nearby bore-wall faces pointing toward d_rel
            a_b = v_rel[f_b[:, 0]]
            b_b = v_rel[f_b[:, 1]]
            c_b = v_rel[f_b[:, 2]]
            q_b = mesh_offset.closest_point_on_triangles(np.broadcast_to(d_rel[None, :], a_b.shape), a_b, b_b, c_b)
            vec_to_d = d_rel[None, :] - q_b
            dist_b = np.linalg.norm(vec_to_d, axis=1)
            dot_inward = np.einsum("ij,ij->i", vec_to_d, n_b)
            bore_wall_mask = (dist_b > 1e-6) & (dist_b <= dh.radius_mm + max(planarity_tol, 1.0)) & (dot_inward > 0.5 * dist_b)
            if int(np.count_nonzero(bore_wall_mask)) >= 2:
                nb_sel = n_b[bore_wall_mask]
                cov_n = nb_sel.T @ nb_sel
                evals, evecs = np.linalg.eigh(cov_n)
                # P1-1R3(a): Require rank-2 bore-wall ring (evals[1] >> 0) so flat cavity floors never infer fake axes.
                if (
                    math.isfinite(float(evals[0]))
                    and math.isfinite(float(evals[1]))
                    and float(evals[1]) > 0.05 * max(float(evals[2]), 1e-12)
                    and float(evals[0]) < 0.25 * float(evals[1])
                ):
                    ax_inf = evecs[:, 0]
                    ax_norm = float(np.linalg.norm(ax_inf))
                    if ax_norm > 1e-9:
                        ax_inf = ax_inf / ax_norm
                        cand_dirs.append(ax_inf)
                        cand_dirs.append(-ax_inf)
            mesh_cent = v_rel[np.unique(f_b)].mean(axis=0)
            vec_c = mesh_cent - d_rel
            nc = float(np.linalg.norm(vec_c))
            if nc > 1e-9:
                cand_dirs.append(vec_c / nc)

        saw_physical_through_opening = False
        b_vidx = np.unique(f_b)
        b_verts = v_rel[b_vidx]
        b_rel = b_verts - d_rel[None, :]
        for d_bore in cand_dirs:
            back_hits = _ray_hits_mesh_all(d_rel, -d_bore, v_rel, f_b, n_b)
            fwd_hits = _ray_hits_mesh_all(d_rel, d_bore, v_rel, f_b, n_b)
            # P1-1R2(b): Cap backward obstruction at <= 2*r (allows hollow U-arch lingual drains across tongue void)
            # and accept len(fwd_hits) >= 2 with first hit entering solid & second exiting (allows buccal U-arch drains).
            back_clear = (not back_hits) or (back_hits[0][0] > 2.0 * dh.radius_mm)
            if not (back_clear and len(fwd_hits) >= 2 and fwd_hits[0][2] < 0.0 and fwd_hits[1][2] > 0.0):
                continue
            t_ceil = fwd_hits[0][0]
            if t_ceil <= min_drain_r:
                saw_physical_through_opening = True
                continue
            # P1-1R3: Reject oblique rays that crash through a funnel/bore wall into the interior cavity
            # (len(fwd_hits) >= 4 where the air gap between fwd_hits[1] and fwd_hits[2] is still enclosed cavity,
            # unlike a valid buccal U-arch drain whose gap after fwd_hits[1] is open exterior tongue bay).
            if len(fwd_hits) >= 4:
                q_after = d_rel + 0.5 * (fwd_hits[1][0] + fwd_hits[2][0]) * d_bore
                if _winding_number_point(q_after, v_rel, f_b) < 0.5 and (
                    _point_in_closed_2d_cavity_loop(q_after, n_hat, v_rel, f_b)
                    or _point_in_closed_2d_cavity_loop(q_after, d_bore, v_rel, f_b)
                ):
                    saw_physical_through_opening = True
                    continue
            s_bverts = b_rel @ d_bore
            s_mesh_min = float(s_bverts.min())
            # P1-1R3(a): Verify -d_bore actually reaches true exterior air (not trapped inside a closed cavity wall-to-wall).
            s_ext: Optional[float] = None
            if not back_hits:
                s_ext = min(0.0, s_mesh_min) - 0.1
            else:
                t_back = back_hits[0][0]
                for frac_b in (0.15, 0.30, 0.50, 0.75, 0.90):
                    t_cand = frac_b * t_back
                    if t_cand >= t_back - 1e-4:
                        continue
                    q_ext = d_rel - t_cand * d_bore
                    if _winding_number_point(q_ext, v_rel, f_b) >= 0.5:
                        continue
                    if _point_in_closed_2d_cavity_loop(q_ext, d_bore, v_rel, f_b):
                        continue
                    if _point_in_closed_2d_cavity_loop(q_ext, n_hat, v_rel, f_b):
                        continue
                    if _angular_enclosure_rad(q_ext, d_bore, v_rel, f_b, max_radius=None) > 1.75 * math.pi:
                        continue
                    s_ext = -t_cand
                    break
            if s_ext is None:
                continue
            # Verify point along cavity segment lies in a topologically closed 2D cavity loop (rejects exterior air & labyrinths)
            s_cav: Optional[float] = None
            for frac in (0.50, 0.30, 0.70):
                s_try = frac * t_ceil
                q_cav = d_rel + s_try * d_bore
                if _winding_number_point(q_cav, v_rel, f_b) >= 0.5:
                    continue
                if len(inner_cavities) >= 1 and any(
                    abs(_winding_number_point(q_cav, v_rel, f_c)) > 0.5 for f_c, _ in inner_cavities
                ):
                    continue
                if _point_in_closed_2d_cavity_loop(q_cav, d_bore, v_rel, f_b) or _point_in_closed_2d_cavity_loop(
                    q_cav, n_hat, v_rel, f_b
                ):
                    s_cav = s_try
                    break
            if s_cav is None:
                continue
            saw_physical_through_opening = True
            # P1-1R3(c): Locate exact physical exterior mouth s_lo along [s_ext, s_cav] (first entry into closed 2D
            # bore/cavity loop) so curved U-arch lingual drains do NOT sweep across exterior tongue air into opposite walls,
            # while shifted pinholes & mouth diaphragms remain 100% covered back to the exterior mouth.
            u_b, w_b = _inplane_basis(d_bore)
            r_tube = max(2.5 * dh.radius_mm, 4.0 * min_drain_r, 8.0)
            r_bverts = np.hypot(b_rel @ u_b, b_rel @ w_b)
            tube_mask = (s_bverts >= s_ext - 1e-6) & (s_bverts <= s_cav + 1e-6) & (r_bverts <= r_tube)
            raw_levels: List[float] = [s_ext, s_cav]
            if s_ext < 0.0 < s_cav:
                raw_levels.append(0.0)
            if np.any(tube_mask):
                raw_levels.extend(float(x) for x in s_bverts[tube_mask])
            raw_levels.sort()
            levels: List[float] = []
            for lv in raw_levels:
                if not levels or lv - levels[-1] > 1e-4:
                    levels.append(lv)
            s_first_closed: Optional[float] = None
            for li in range(len(levels) - 1):
                s_mid = 0.5 * (levels[li] + levels[li + 1])
                if _point_in_closed_2d_cavity_loop(d_rel + s_mid * d_bore, d_bore, v_rel, f_b):
                    s_first_closed = levels[li]
                    break
            if s_first_closed is not None:
                s_lo = min(0.0, s_first_closed)
            elif not back_hits:
                s_lo = min(0.0, s_mesh_min)
            else:
                s_lo = max(s_ext, -min(dh.radius_mm, 0.5 * back_hits[0][0]))

            # P1-1R3(b): Locate exact cavity-interior upper bound s_hi top-down from t_ceil so thick-plinth pinches
            # (e.g. 20 mm plinth tapering to 0.1 mm at z=[17.5,20.0]) are NEVER skipped, while curved/sloped cavity
            # roofs (e.g. VTK saddle arch) naturally stop where the ceiling clears >= min_drain_r.
            s_top_cands: List[float] = []
            for delta in (0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0):
                sc = t_ceil - delta
                if sc > s_lo + 1e-4:
                    s_top_cands.append(sc)
            below_ceil_s = s_bverts[(s_bverts > s_lo + 1e-4) & (s_bverts < t_ceil - 1e-6)]
            if len(below_ceil_s) > 0:
                s_top_cands.append(0.5 * (float(below_ceil_s.max()) + t_ceil))
            span_sc = t_ceil - s_lo
            if span_sc > 2e-4:
                for k_sc in range(1, 16):
                    s_top_cands.append(s_lo + (k_sc / 16.0) * span_sc)
            s_top_cands.sort(reverse=True)
            s_top_uniq: List[float] = []
            for sc in s_top_cands:
                if not s_top_uniq or s_top_uniq[-1] - sc > 1e-4:
                    s_top_uniq.append(sc)
            s_hi: Optional[float] = None
            above_r_vals: List[float] = []
            for sc in s_top_uniq:
                q_hi = d_rel + sc * d_bore
                if _winding_number_point(q_hi, v_rel, f_b) >= 0.5:
                    continue
                r_sc = _min_slice_radial_clearance(q_hi, d_bore, v_rel, f_b)
                if r_sc is None or not math.isfinite(r_sc):
                    continue
                if r_sc >= min_drain_r - 1e-6:
                    s_hi = sc
                    break
                above_r_vals.append(r_sc)
            if s_hi is None or s_hi <= s_lo + 1e-6:
                continue
            # Reject if a pinched neck strictly above s_hi re-expands into a narrow upper cavity (no bypass via false chamber).
            if len(above_r_vals) >= 2 and (t_ceil - s_hi) > 2.0 * min_drain_r:
                # above_r_vals is ordered top-down (near t_ceil -> near s_hi); re-expansion means a higher value > 2x a lower pinch
                pinch_reexpand = False
                running_top_max = 0.0
                for rv in above_r_vals:
                    if running_top_max > 2.0 * max(rv, 1e-6) and rv < 0.5 * min_drain_r:
                        pinch_reexpand = True
                        break
                    if rv > running_top_max:
                        running_top_max = rv
                if pinch_reexpand:
                    continue
            r_min = _min_axial_slab_radial_clearance(d_rel, d_bore, s_lo, s_hi, v_rel, f_b)
            if r_min is not None and math.isfinite(r_min) and r_min >= min_drain_r - 1e-6:
                return self_cid
        if saw_physical_through_opening:
            # Physical through-opening at d_rel failed depth, closed-loop enclosure, or continuous bore clearance:
            # fail closed immediately (do NOT fall through to planned-wall Sub-case B2 by snapping to the pinhole rim).
            return None

    # Sub-case B2: Planned drain anchored directly on an uncut exterior wall of a hollow shell
    if dist_mesh <= anchor_tol:
        # Ensure d_rel actually lies over solid uncut wall (not centered inside a narrow physical pinhole)
        wall_check = _ray_hits_mesh_all(d_rel + 0.15 * n_surf, -n_surf, v_rel, f_b, n_b)
        if (not wall_check) or wall_check[0][0] > anchor_tol + 0.15 + 1e-6 or wall_check[0][2] >= 0.0:
            return None
        out_obs = _ray_hits_mesh_all(p_surf + 0.05 * n_surf, n_surf, v_rel, f_b, n_b)
        if out_obs and out_obs[0][0] <= 2.0 * dh.radius_mm:
            return None
        if _is_blind_pocket_recess(p_surf, n_surf, dh.radius_mm, v_rel, f_b, n_hat, h_min_model, planarity_tol):
            return None
        if dh.axis_lps is not None:
            d_bore = np.asarray(dh.axis_lps, dtype=np.float64)
            align = float(d_bore @ (-n_surf))
            if abs(align) < 0.1:
                return None
            if align < 0.0:
                d_bore = -d_bore
        else:
            d_bore = -n_surf
        start = p_surf + 1e-5 * d_bore
        fwd_hits = _ray_hits_mesh_all(start, d_bore, v_rel, f_b, n_b)
        # Must exit wall into cavity (t_0, dot > 0), then cross cavity to far wall (t_1, dot < 0), then exit exterior (t_2)
        if len(fwd_hits) >= 3 and fwd_hits[0][2] > 0.0 and fwd_hits[1][2] < 0.0:
            t_wall = fwd_hits[0][0]
            t_far = fwd_hits[1][0]
            if dh.depth_mm is not None and dh.depth_mm < t_wall - 1e-6:
                return None
            for frac in (0.50, 0.25, 0.75):
                q_cav = start + (t_wall + frac * (t_far - t_wall)) * d_bore
                if _winding_number_point(q_cav, v_rel, f_b) >= 0.5:
                    continue
                if len(inner_cavities) >= 1 and any(
                    abs(_winding_number_point(q_cav, v_rel, f_c)) > 0.5 for f_c, _ in inner_cavities
                ):
                    continue
                if _point_in_closed_2d_cavity_loop(q_cav, n_hat, v_rel, f_b) or _point_in_closed_2d_cavity_loop(
                    q_cav, d_bore, v_rel, f_b
                ):
                    return self_cid

    return None


def evaluate_hollow_print_readiness(
    mesh_vertices_lps: Any,
    mesh_faces: Any,
    *,
    build_plate_normal_lps: Any,
    base_plane_point_lps: Any,
    min_wall_thickness_mm: float,
    min_base_contact_area_mm2: float,
    max_base_planarity_tol_mm: float,
    drain_holes: Any = (),
    min_drain_radius_mm: float,
    articulator_mounts: Any = (),
    min_mount_edge_margin_mm: float,
    is_hollow: bool = True,
) -> HollowPrintReadinessQC:
    """Evaluate SE(3)-1000mm invariant hollow print readiness, suction-cup relief & articulator mounts.

    All clinical/manufacturing thresholds are mandatory caller-supplied parameters (zero hardcoded defaults).
    Fails closed with ``PrintModelError`` on malformed, degenerate, non-manifold, bool, NaN/Inf, or
    duplicate-ID inputs.
    """
    if type(is_hollow) is not bool:
        raise PrintModelError("is_hollow must be a strict bool")

    min_wall = _strict_real(min_wall_thickness_mm, "min_wall_thickness_mm", allow_zero=False)
    min_area = _strict_real(min_base_contact_area_mm2, "min_base_contact_area_mm2", allow_zero=False)
    planarity_tol = _strict_real(max_base_planarity_tol_mm, "max_base_planarity_tol_mm", allow_zero=True)
    min_drain_r = _strict_real(min_drain_radius_mm, "min_drain_radius_mm", allow_zero=False)
    min_edge_margin = _strict_real(min_mount_edge_margin_mm, "min_mount_edge_margin_mm", allow_zero=True)

    n_hat = _strict_unit_vec3(build_plate_normal_lps, "build_plate_normal_lps")
    p0 = np.asarray(_strict_vec3_tuple(base_plane_point_lps, "base_plane_point_lps"), dtype=np.float64)

    v_lps, f = _validate_qc_mesh(mesh_vertices_lps, mesh_faces)
    drains = _coerce_drain_holes(drain_holes)
    mounts = _coerce_articulator_mounts(articulator_mounts)

    # Shift all mesh coordinates relative to base_plane_point_lps immediately to cancel SE(3) 1000 mm drift.
    v_rel = v_lps - p0[None, :]
    if not np.all(np.isfinite(v_rel)) or float(np.max(np.abs(v_rel))) > _MAX_FINITE_MAGNITUDE:
        raise PrintModelError("Shifted mesh coordinates overflowed safe bounds")

    try:
        topo = mesh_topology_report(v_rel, f)
    except Exception as exc:
        raise PrintModelError("Mesh topology check failed") from exc
    if (
        not topo.is_closed_manifold
        or topo.n_zero_area_faces > 0
        or topo.n_index_degenerate_faces > 0
        or topo.n_nonmanifold_edges > 0
        or not math.isfinite(float(topo.signed_volume))
        or float(topo.signed_volume) <= 0.0
    ):
        raise PrintModelError("Print readiness QC requires a closed outward-oriented manifold mesh without degenerate faces")

    # P1-1(b): Reject self-intersecting / punctured shells fail-closed (SE(3)-invariant in shifted v_rel)
    si_hits = _self_intersections_fast(v_rel, f, check_patch=True)[0]
    if si_hits > 0:
        raise PrintModelError("Print mesh contains self-intersecting faces or a punctured hollow shell")

    # Face geometry in shifted coordinates
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        v0 = v_rel[f[:, 0]]
        v1 = v_rel[f[:, 1]]
        v2 = v_rel[f[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area2 = np.linalg.norm(cross, axis=1)
        if not np.all(np.isfinite(area2)) or float(area2.min()) <= 2.0 * _AREA_EPS_MM2:
            raise PrintModelError("Mesh contains zero-area or non-finite faces")
        areas = 0.5 * area2
        face_normals = cross / area2[:, None]
        centroids = (v0 + v1 + v2) * (1.0 / 3.0)
        if not np.all(np.isfinite(face_normals)):
            raise PrintModelError("Face normal computation produced non-finite values")

    # P1-1(c,d): Component topology & cavity enclosure verification
    mesh_comps = _face_components_for_subset(f)
    outer_comp_faces: List[np.ndarray] = []
    inner_comp_faces: List[np.ndarray] = []
    outer_comp_idx: List[np.ndarray] = []
    inner_comp_idx: List[np.ndarray] = []
    for comp_fi in mesh_comps:
        sub_f = f[comp_fi]
        vol_c = _signed_volume_faces(v_rel, sub_f)
        if not math.isfinite(vol_c) or abs(vol_c) <= 1e-12:
            raise PrintModelError("Mesh component has degenerate or zero signed volume")
        if vol_c > 0.0:
            outer_comp_faces.append(sub_f)
            outer_comp_idx.append(comp_fi)
        else:
            inner_comp_faces.append(sub_f)
            inner_comp_idx.append(comp_fi)

    if len(outer_comp_faces) != 1:
        raise PrintModelError(
            "Print mesh must have exactly one outward-oriented outer shell (rejected non-inverted cavities or disconnected solids)"
        )
    outer_idx = outer_comp_idx[0]
    f_outer = outer_comp_faces[0]
    n_outer = face_normals[outer_idx]

    f_inner: Optional[np.ndarray] = None
    inner_cavities: List[Tuple[np.ndarray, np.ndarray]] = []
    if len(inner_comp_faces) >= 1:
        for sub_in, comp_fi in zip(inner_comp_faces, inner_comp_idx):
            rep_pt = v_rel[int(sub_in[0, 0])]
            if _winding_number_point(rep_pt, v_rel, f_outer) <= 0.5:
                raise PrintModelError("Inner cavity component is not strictly enclosed inside the outer shell")
            inner_cavities.append((sub_in, face_normals[comp_fi]))
        inner_idx = np.concatenate(inner_comp_idx)
        f_inner = f[inner_idx]

    # 1. Flat base planarity & build-plate contact area (mm^2)
    h_vert = v_rel @ n_hat
    if not np.all(np.isfinite(h_vert)):
        raise PrintModelError("Vertex height projection produced non-finite values")
    h_min_model = float(h_vert.min())
    h_max_model = float(h_vert.max())
    model_height = h_max_model - h_min_model
    if not math.isfinite(model_height) or model_height <= 0.0:
        raise PrintModelError("Degenerate zero-height model along build_plate_normal_lps")

    outer_accel = _RayAndSliceIndex(
        v_rel,
        f_outer,
        n_outer,
        n_hat,
        is_closed_manifold=True,
    )

    outer_has_self_cavity = False
    if is_hollow:
        if f_inner is None:
            if not _single_component_has_hollow_cavity(
                v_rel, f, face_normals, h_vert, n_hat, h_min_model, model_height, planarity_tol,
                accel=outer_accel,
            ):
                raise PrintModelError(
                    "Single-component solid block cannot satisfy is_hollow=True without an enclosed interior cavity"
                )
        else:
            # P1-4R2(b): Audit f_outer itself for physical-drain internal cavities even on mixed multi-component meshes
            outer_has_self_cavity = _single_component_has_hollow_cavity(
                v_rel, f_outer, n_outer, h_vert, n_hat, h_min_model, model_height, planarity_tol,
                accel=outer_accel,
            )

    face_h = h_vert[f]  # (M, 3)
    face_cent_h = centroids @ n_hat
    down_align = -(face_normals @ n_hat)

    # P2-1 + P1-2R2: Identify ALL exterior base faces in the lower zone.
    # Never exclude elevated downward patches when is_hollow=False (catches skirted/recessed exterior bases).
    # When is_hollow=True and f_outer can enclose a physical-drain cavity, exclude an elevated connected downward
    # patch ONLY if it is a true interior cavity ceiling sitting above an upward-facing cavity floor + closed cavity.
    outer_mask = np.zeros(len(f), dtype=bool)
    outer_mask[outer_idx] = True
    raw_cand = np.flatnonzero(
        outer_mask & (down_align >= _BASE_PATCH_COS_MIN) & (face_cent_h <= h_min_model + 0.5 * model_height + 1e-9)
    )
    down_hit_by_face = np.zeros(len(f), dtype=bool)
    if len(raw_cand) > 0:
        elev_cand_idx = raw_cand[face_cent_h[raw_cand] > h_min_model + 1e-3]
        if len(elev_cand_idx) > 0:
            down_hit_by_face[elev_cand_idx] = outer_accel.rays_hit_any_neg_n(
                centroids[elev_cand_idx], t_min=_RAY_HIT_EPS_MM
            )
    check_interior_ceilings = is_hollow and (f_inner is None or outer_has_self_cavity)
    # down_hit_by_face is only populated above h_min_model + 1e-3.
    # An entirely occluded component contributes no base faces regardless
    # of the ceiling vote. For partial occlusion the vote still uses ALL faces.
    if not check_interior_ceilings:
        base_cand = raw_cand[~down_hit_by_face[raw_cand]]
    else:
        kept: List[int] = []
        if len(raw_cand) > 0:
            cand_faces = f[raw_cand]
            base_elev_guard = max(planarity_tol, 0.25)
            ceil_slice_fracs = (0.50, 0.25, 0.75, 0.12, 0.88)
            for comp_local_arr in _face_components_for_subset(cand_faces):
                comp_global = raw_cand[comp_local_arr]
                visible = comp_global[~down_hit_by_face[comp_global]]
                if not len(visible):
                    continue
                comp_h_min = float(face_h[comp_global].min())
                is_elevated_comp = comp_h_min > h_min_model + base_elev_guard
                is_interior_cavity_ceiling = False
                if is_elevated_comp:
                    # P1-2R3: Area-weighted majority check (>= 50% of component area must sit over a true
                    # cavity floor + closed cavity AND exit directly through a single exterior roof above),
                    # so a small inward skirt lip on a recessed exterior base never erases the whole base.
                    step_c = max(1, len(comp_global) // 128)
                    sampled_area = 0.0
                    ceiling_area = 0.0
                    for fi_raw in comp_global[::step_c]:
                        fi = int(fi_raw)
                        fa = float(areas[fi])
                        sampled_area += fa
                        down_hits = outer_accel.ray_hits_axis(centroids[fi], -1.0)
                        if len(down_hits) >= 2 and down_hits[0][2] <= -0.5 and down_hits[1][2] > 0.0:
                            up_hits = outer_accel.ray_hits_axis(centroids[fi], 1.0)
                            if len(up_hits) == 1 and up_hits[0][2] > 0.0:
                                t_fl = down_hits[0][0]
                                for frac in ceil_slice_fracs:
                                    q_cav = centroids[fi] - frac * t_fl * n_hat
                                    if (
                                        outer_accel.winding_number_point(q_cav) < 0.5
                                        and outer_accel.point_in_closed_2d_cavity_loop(q_cav)
                                    ):
                                        ceiling_area += fa
                                        break
                    if sampled_area > 0.0 and ceiling_area >= 0.5 * sampled_area:
                        is_interior_cavity_ceiling = True
                if is_interior_cavity_ceiling:
                    continue
                kept.extend(visible.tolist())
        base_cand = np.asarray(kept, dtype=np.int64)
    base_patch_idx = base_cand

    # Contact faces strictly aligned with -build_plate_normal within max_base_planarity_tol_mm (exterior base only)
    exterior_base_mask = np.zeros(len(f), dtype=bool)
    if len(base_patch_idx) > 0:
        exterior_base_mask[base_patch_idx] = True
    contact_mask = (
        exterior_base_mask
        & (down_align >= _BASE_CONTACT_COS_MIN)
        & (np.max(np.abs(face_h), axis=1) <= planarity_tol + 1e-12)
    )
    base_face_count = int(np.count_nonzero(contact_mask))
    base_contact_area_mm2 = float(areas[contact_mask].sum()) if base_face_count > 0 else 0.0

    if len(base_patch_idx) > 0:
        patch_dev = float(np.max(np.abs(face_h[base_patch_idx])))
        below_dev = max(0.0, -h_min_model)
        base_planarity_error_mm = max(patch_dev, below_dev)
    else:
        base_planarity_error_mm = float(np.max(np.abs(h_vert)))

    if not (math.isfinite(base_contact_area_mm2) and math.isfinite(base_planarity_error_mm)):
        raise PrintModelError("Base planarity/contact measurement produced non-finite values")

    base_planarity_ok = (base_face_count > 0) and (base_planarity_error_mm <= planarity_tol)
    base_contact_area_ok = (base_face_count > 0) and (base_contact_area_mm2 >= min_area)

    # 2. P1-1(c) + P1-1R(a) + P1-4R2: Exact non-blind-spot wall thickness (including inter-cavity septa & f_outer self-wall)
    if f_inner is not None:
        out_pts = _surface_sample_points(v_rel, f_outer)
        in_pts = _surface_sample_points(v_rel, f_inner)
        d_out_in = float(_min_unsigned_distance_fast(v_rel, f_inner, out_pts))
        d_in_out = float(_min_unsigned_distance_fast(v_rel, f_outer, in_pts, max_bound_mm=d_out_in))
        outer_self_wall = _single_component_min_wall_thickness(
            v_rel, f_outer, n_outer, cross[outer_idx], accel=outer_accel
        )
        measured_min_wall_mm = min(d_out_in, d_in_out, outer_self_wall)
        if len(inner_cavities) >= 2:
            cav_pts = [_surface_sample_points(v_rel, fc) for fc, _ in inner_cavities]
            for ca in range(len(inner_cavities)):
                for cb in range(ca + 1, len(inner_cavities)):
                    d_ab = float(
                        _min_unsigned_distance_fast(v_rel, inner_cavities[cb][0], cav_pts[ca], max_bound_mm=measured_min_wall_mm)
                    )
                    measured_min_wall_mm = min(measured_min_wall_mm, d_ab)
                    d_ba = float(
                        _min_unsigned_distance_fast(v_rel, inner_cavities[ca][0], cav_pts[cb], max_bound_mm=measured_min_wall_mm)
                    )
                    measured_min_wall_mm = min(measured_min_wall_mm, d_ba)
    else:
        measured_min_wall_mm = _single_component_min_wall_thickness(
            v_rel, f, face_normals, cross, accel=outer_accel
        )
    if not math.isfinite(measured_min_wall_mm) or measured_min_wall_mm <= 0.0:
        raise PrintModelError("Measured wall thickness is invalid or non-finite")
    wall_thickness_ok = measured_min_wall_mm >= min_wall

    # Build 2D base footprint representation from build-plate contact/base faces (SO(2) invariant)
    u_base, v_base = _inplane_basis(n_hat)
    pts_2d = np.column_stack((v_rel @ u_base, v_rel @ v_base))
    contact_idx = np.flatnonzero(contact_mask)
    footprint_idx = contact_idx if len(contact_idx) > 0 else base_patch_idx
    base_faces_arr = f[footprint_idx] if len(footprint_idx) > 0 else np.empty((0, 3), dtype=np.int64)
    bedges = _subset_boundary_half_edges(base_faces_arr, len(v_rel))
    bedge_a = pts_2d[bedges[:, 0]] if len(bedges) > 0 else np.empty((0, 2), dtype=np.float64)
    bedge_b = pts_2d[bedges[:, 1]] if len(bedges) > 0 else np.empty((0, 2), dtype=np.float64)
    tri_a = pts_2d[base_faces_arr[:, 0]] if len(base_faces_arr) > 0 else np.empty((0, 2), dtype=np.float64)
    tri_b = pts_2d[base_faces_arr[:, 1]] if len(base_faces_arr) > 0 else np.empty((0, 2), dtype=np.float64)
    tri_c = pts_2d[base_faces_arr[:, 2]] if len(base_faces_arr) > 0 else np.empty((0, 2), dtype=np.float64)

    # 3. Articulator mount socket pairwise non-overlap & base-footprint edge margin check (P2-3 hardened)
    mount_overlap_pairs = 0
    min_mount_pair_clearance: Optional[float] = None
    for i in range(len(mounts)):
        ma = mounts[i]
        for j in range(i + 1, len(mounts)):
            mb = mounts[j]
            clear = _base_planar_dist_3d(ma.center_lps, mb.center_lps, n_hat) - (ma.radius_mm + mb.radius_mm)
            if not math.isfinite(clear):
                raise PrintModelError("Non-finite articulator mount pair clearance")
            if clear <= 0.0:
                mount_overlap_pairs += 1
            if min_mount_pair_clearance is None or clear < min_mount_pair_clearance:
                min_mount_pair_clearance = clear

    mount_all_on_base = True
    min_mount_edge_margin_meas: Optional[float] = None
    for ms in mounts:
        m_rel = np.asarray(ms.center_lps, dtype=np.float64) - p0
        h_m = float(m_rel @ n_hat)
        q_m = np.array([float(m_rel @ u_base), float(m_rel @ v_base)], dtype=np.float64)
        if not (math.isfinite(h_m) and np.all(np.isfinite(q_m))):
            raise PrintModelError("Non-finite articulator mount projection")
        if len(base_faces_arr) > 0 and len(bedges) > 0 and base_face_count > 0:
            in_base = _point_in_triangles_2d(q_m, tri_a, tri_b, tri_c)
            d_edge = _point_to_segments_2d(q_m, bedge_a, bedge_b)
            signed_d = d_edge if in_base else -d_edge
            edge_margin = signed_d - ms.radius_mm
        else:
            in_base = False
            edge_margin = -ms.radius_mm
        if abs(h_m) > planarity_tol + 1e-9 or base_face_count == 0 or (not in_base) or (edge_margin < 0.0):
            mount_all_on_base = False
        if not math.isfinite(edge_margin):
            raise PrintModelError("Non-finite articulator mount edge margin")
        if min_mount_edge_margin_meas is None or edge_margin < min_mount_edge_margin_meas:
            min_mount_edge_margin_meas = edge_margin

    mount_pairwise_non_overlap_ok = mount_overlap_pairs == 0
    mount_edge_margin_ok = (
        True
        if len(mounts) == 0
        else (
            mount_all_on_base
            and min_mount_edge_margin_meas is not None
            and min_mount_edge_margin_meas >= min_edge_margin
        )
    )

    # 4. P1-2 + P1-3R + P2-1R + P1-4R2(b): True geometric per-cavity suction-cup relief / drain-vent connectivity check
    cavity_count = (
        (len(inner_cavities) + (1 if outer_has_self_cavity else 0) if len(inner_cavities) >= 1 else 1)
        if is_hollow
        else len(inner_cavities)
    )
    valid_drains = 0
    vented_cavity_ids: set[int] = set()
    drain_mount_overlaps = 0
    for dh in drains:
        d_rel = np.asarray(dh.center_lps, dtype=np.float64) - p0
        h_d = float(d_rel @ n_hat)
        if not math.isfinite(h_d):
            raise PrintModelError("Non-finite drain hole projection")
        intersects_mount = False
        for ms in mounts:
            if _base_planar_dist_3d(dh.center_lps, ms.center_lps, n_hat) <= (dh.radius_mm + ms.radius_mm):
                drain_mount_overlaps += 1
                intersects_mount = True
        max_vent_h = min(h_max_model + 1e-9, max(min_wall + 2.0 * dh.radius_mm, 0.5 * model_height))
        near_base_height = (h_d >= -planarity_tol - 1e-9) and (h_d <= max_vent_h)
        connected_cid = (
            _drain_connects_to_cavity(
                dh,
                d_rel,
                v_rel,
                f,
                face_normals,
                f_outer,
                n_outer,
                inner_cavities,
                n_hat,
                h_min_model,
                planarity_tol,
                min_drain_r,
                min_wall,
                measured_min_wall_mm,
                outer_has_self_cavity=outer_has_self_cavity,
                outer_accel=outer_accel,
            )
            if is_hollow
            else None
        )
        if (
            (not intersects_mount)
            and (dh.radius_mm >= min_drain_r)
            and near_base_height
            and (connected_cid is not None)
        ):
            valid_drains += 1
            vented_cavity_ids.add(connected_cid)

    vented_cavity_count = len(vented_cavity_ids)
    suction_cup_relief_ok = (
        (valid_drains >= 1 and vented_cavity_count == cavity_count and drain_mount_overlaps == 0)
        if is_hollow
        else (drain_mount_overlaps == 0)
    )

    failed_checks: List[str] = []
    if not base_planarity_ok:
        failed_checks.append("base_planarity")
    if not base_contact_area_ok:
        failed_checks.append("base_contact_area")
    if not wall_thickness_ok:
        failed_checks.append("wall_thickness")
    if not suction_cup_relief_ok:
        failed_checks.append("suction_cup_relief")
    if not mount_pairwise_non_overlap_ok:
        failed_checks.append("mount_pairwise_non_overlap")
    if not mount_edge_margin_ok:
        failed_checks.append("mount_edge_margin")

    overall_status = "PASS" if not failed_checks else "FAIL"
    return HollowPrintReadinessQC(
        is_hollow=is_hollow,
        min_wall_thickness_mm=min_wall,
        min_base_contact_area_mm2=min_area,
        max_base_planarity_tol_mm=planarity_tol,
        min_drain_radius_mm=min_drain_r,
        min_mount_edge_margin_mm=min_edge_margin,
        build_plate_normal_lps=(float(n_hat[0]), float(n_hat[1]), float(n_hat[2])),
        base_face_count=base_face_count,
        base_contact_area_mm2=base_contact_area_mm2,
        base_planarity_error_mm=base_planarity_error_mm,
        measured_min_wall_thickness_mm=measured_min_wall_mm,
        drain_hole_count=len(drains),
        valid_drain_hole_count=valid_drains,
        cavity_count=cavity_count,
        vented_cavity_count=vented_cavity_count,
        drain_mount_overlap_count=drain_mount_overlaps,
        articulator_mount_count=len(mounts),
        mount_overlap_pair_count=mount_overlap_pairs,
        min_mount_pair_clearance_mm=min_mount_pair_clearance,
        min_mount_edge_margin_measured_mm=min_mount_edge_margin_meas,
        mount_all_on_base=mount_all_on_base,
        drain_hole_ids=tuple(d.hole_id for d in drains),
        drain_holes=drains,
        articulator_mount_ids=tuple(m.mount_id for m in mounts),
        articulator_mounts=mounts,
        base_planarity_ok=base_planarity_ok,
        base_contact_area_ok=base_contact_area_ok,
        wall_thickness_ok=wall_thickness_ok,
        suction_cup_relief_ok=suction_cup_relief_ok,
        mount_pairwise_non_overlap_ok=mount_pairwise_non_overlap_ok,
        mount_edge_margin_ok=mount_edge_margin_ok,
        overall_status=overall_status,
        failed_checks=tuple(failed_checks),
    )


__all__ = [
    "ArticulatorMountSpec",
    "CleanMesh",
    "DrainHoleSpec",
    "HollowPrintReadinessQC",
    "PrintModel",
    "PrintModelError",
    "build_hollow_model",
    "clean_print_mesh",
    "evaluate_hollow_print_readiness",
    "hollow_print_model",
]
