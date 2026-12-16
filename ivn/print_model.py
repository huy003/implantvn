"""Research print models in CBCT_LPS (mm).

Block out undercuts along the rim normal, extrude to a plane, then offset
the closed envelope by Euclidean distance. A single drain connects the
inner and outer sheets (one closed genus-zero boundary). This projection
is an estimate of the visible occlusal surface, unsuitable for fitting.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Real

import numpy as np
from scipy import ndimage as ndi

from . import frames, ios_close, mesh_offset
from .mesh_decimate import decimate_quadric
from .mesh_ops import (
    TopologyReport, _check_mesh, fill_small_holes, mesh_topology_report,
    remove_small_components, taubin_smooth,
)
from .mesh_qc import MeshError
from .mesh_selfint import self_intersections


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
            hits_c, _, pairs_c = self_intersections(vc, reduced.faces, check_patch=True, return_pairs=True)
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
        v = taubin_smooth(v, f, iterations=iterations, lam=schedule.lam,
                          mu=schedule.mu, fixed_vertices=fixed).vertices
        for _ in range(4):
            hits, _, pairs = self_intersections(v, f, check_patch=True, return_pairs=True)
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
                hits, _, pairs = self_intersections(v, f, check_patch=True, return_pairs=True)
                if not hits:
                    break
                ids = np.unique(f[pairs])
                if np.array_equal(v[ids], source_lps[ids]):
                    break
                v[ids] = source_lps[ids]
            else:
                hits = self_intersections(v, f, check_patch=True)[0]
        else:
            hits = self_intersections(v, f, check_patch=True)[0]
    mesh = _audit(v, f, hits)
    after = mesh.topology
    if (before.n_components, before.euler_characteristic) != (after.n_components, after.euler_characteristic):
        raise MeshError("Làm mịn hoặc giảm mặt đã đổi topology")
    return mesh


def clean_print_mesh(vertices_lps, faces, *, min_component_faces=1, max_boundary_edges=8,
                     smooth_iterations=0, decimate_fraction=0., max_error_mm=0.1):
    """Repair small holes and components. Fraction is the requested share of faces removed."""
    _options(smooth_iterations, decimate_fraction)
    error = _number(max_error_mm, "max_error_mm")
    parts = remove_small_components(vertices_lps, faces, min_faces=min_component_faces)
    patch = fill_small_holes(parts.vertices, parts.faces, max_boundary_edges=max_boundary_edges)
    if self_intersections(patch.vertices, patch.faces, check_patch=True)[0]:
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


def _skewness_3rd(u, alpha, f):
    """Exact area-weighted degree-3 surface moment E[u^3] over triangles."""
    u0, u1, u2 = u[f[:, 0]], u[f[:, 1]], u[f[:, 2]]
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


def _inplane_x_axis(v, f, z, c_area, alpha, loops):
    """Permutation-invariant, SO(3)-equivariant X-axis in the plane perp to z."""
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
    if loops:
        rim_num = np.zeros(3)
        rim_len = 0.0
        for loop in loops:
            pts = p_n[np.asarray(loop, dtype=np.int64)]
            nxt = np.roll(pts, -1, axis=0)
            elen = np.linalg.norm(nxt - pts, axis=1)
            rim_num += (elen[:, None] * 0.5 * (pts + nxt)).sum(axis=0)
            rim_len += float(elen.sum())
        if rim_len > 0.:
            q_rim = proj @ (rim_num / rim_len)

    vw = np.bincount(f.ravel(), weights=np.repeat(alpha / 3.0, 3), minlength=len(v))
    far = r_n >= 1.0 - 1e-7
    far_w = float(vw[far].sum())
    q_far = proj @ ((vw[far, None] * p_n[far]).sum(axis=0) / far_w) if far_w > 0. else np.zeros(3)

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


def _frame(v, f, up):
    """Use the open surface normal or a supporting face, equivariantly under SO(3)."""
    face_normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    areas2 = np.linalg.norm(face_normals, axis=1)
    total_area2 = float(areas2.sum())
    if total_area2 <= 0. or not np.isfinite(total_area2):
        raise MeshError("Hướng nhai không hợp lệ")
    alpha = areas2 / total_area2
    center = (alpha[:, None] * v[f].mean(axis=1)).sum(axis=0)
    loops = ios_close.boundary_loops(f, len(v))
    if up is None:
        if loops:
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
    x = _inplane_x_axis(v, f, z, center, alpha, loops)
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
    for start in range(0, len(f), 16384):
        tri = v[f[start:start + 16384]]
        lo = np.ceil(tri[:, :, :2].min(axis=1)).astype(int)
        size = np.floor(tri[:, :, :2].max(axis=1)).astype(int) - lo + 1
        count = size.prod(axis=1)
        if count.sum() > mesh_offset.MAX_VOXELS_DEFAULT:
            raise MeshError("Quá nhiều giao điểm chiếu IOS")
        ids = np.repeat(np.arange(len(tri)), count)
        offset = np.arange(len(ids)) - np.repeat(np.cumsum(count) - count, count)
        i, j = (lo[ids] + np.column_stack(divmod(offset, size[ids, 1]))).T
        a, b, c = tri[ids].transpose(1, 2, 0)
        u, w = b - a, c - a
        det = u[0] * w[1] - u[1] * w[0]
        dx, dy = i - a[0], j - a[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            p = (dx * w[1] - dy * w[0]) / det
            q = (u[0] * dy - u[1] * dx) / det
            valid = (p >= -1e-9) & (q >= -1e-9) & (p + q <= 1. + 1e-9)
            height = a[2] + u[2] * p + w[2] * q
        np.maximum.at(top, (i[valid], j[valid]), height[valid])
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


def _hollow(v, f, wall, base, iterations, fraction, up, removed):
    frame = _frame(v, f, up)
    local = frames.apply(frames.inverse_rigid(frame), v)
    s = min(wall / 3., max(base, wall / 6.), 0.5)
    extents = np.ptp(local, axis=0) + [0., 0., base]
    if min(extents) <= 2 * wall:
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
    fixed = np.flatnonzero(shell.vertices[:, 2] <= shell.vertices[:, 2].min() + 1e-6 * s)
    local_to_lps = frame.copy()
    local_to_lps[:3, 3] = frames.apply(frame, origin)[0]
    frames.assert_rigid(local_to_lps)
    mesh = _finish(shell.vertices, shell.faces, iterations, fraction, s/4, fixed=fixed, frame=local_to_lps)
    if mesh.topology.n_components != 1:
        raise MeshError("Mẫu in còn mảnh rời")
    # Sample FINAL inner vertices against FINAL exterior triangles, excluding
    # the drain transition and drain bore wall on both sheets.
    coords = (frames.apply(frames.inverse_rigid(local_to_lps), mesh.vertices_lps) / s).T
    depth = -ndi.map_coordinates(phi_outer, coords, order=1)
    bore = ndi.map_coordinates(drill, coords, order=1)
    inside = (depth > wall - s) & (bore > s)
    outside = mesh.faces[((depth[mesh.faces] < s) & (bore[mesh.faces] > s)).all(axis=1)]
    if not inside.any() or not len(outside):
        raise MeshError("Thiếu mẫu đo bề dày")
    minimum = mesh_offset.min_unsigned_distance_to_mesh(mesh.vertices_lps, outside, mesh.vertices_lps[inside])
    if not np.isfinite(minimum) or minimum <= 0:
        raise MeshError("Không đo được bề dày")
    return PrintModel(mesh.vertices_lps, mesh.faces, mesh.topology, mesh.self_intersections,
                      wall_mm=wall, min_wall_mm=minimum, spacing_mm=s,
                      drain_radius_mm=radius, removed_scan_faces=removed)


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
            if not ios_close.boundary_loops(f, len(v)):
                raise MeshError("Chỉ chuẩn bị IOS hở")
            preset = ios_close.load_preset(ios_close.default_preset_path())
            parts = remove_small_components(v, f, min_faces=preset.min_component_faces)
            v, f = parts.vertices, parts.faces
        count, _, pairs = self_intersections(v, f, check_patch=True, return_pairs=True)
        if count:
            if not prepare_open_ios:
                raise MeshError("Đầu vào tự giao")
            parts = remove_small_components(v, np.delete(f, np.unique(pairs), axis=0),
                                            min_faces=preset.min_component_faces)
            v, f = parts.vertices, parts.faces
        report = mesh_topology_report(v, f)
        if (report.n_components != 1 or report.n_nonmanifold_edges or report.n_unreferenced_vertices
                or not report.is_oriented
                or report.n_zero_area_faces or report.n_index_degenerate_faces or len(f) < 2):
            raise MeshError("Thiếu hoặc sai dữ liệu IOS")
        return _hollow(v, f, wall, base, smooth_iterations, decimate_fraction, up_lps, original - len(f))
    except (frames.FrameError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as exc:
        raise MeshError(f"Không dựng được mẫu in: {exc}") from exc
