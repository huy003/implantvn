"""S3-PERF-11: Differential parity, SE(3) 1500 mm invariance, and edge-case tests
for multi-implant bridge QC & self-intersection speedups.

Verifies exact / <=1e-12 numerical parity for:
1. ``ivn.mesh_selfint._limbs_abs`` and ``_limbs_cmp_abs`` vs exact Python integers.
2. ``ivn.mesh_selfint._unique_sorted_int64`` vs ``np.unique``.
3. ``ivn.mesh_selfint._coplanar_overlap`` Stage-C first-index ``argmax(|n(a)|)`` tie
   resolution (45-degree voxel-normal ties & near-coplanar shifted wedges) vs exact
   ``Fraction`` oracle ``_exact_coplanar_overlap_pair``.
4. ``ivn.mesh_selfint._tri_tri`` unrolled ops vs reference / edge cases.
5. ``ivn.bridge._v291_build_x_interval_index`` and ``_v291_query_x_intervals`` bit-exact
   parity vs brute-force interval masks across block boundaries & giant spanning faces.
6. ``ivn.bridge._v291_slice_bridge_plane`` hole-free fast path, enclosed-hole ring path,
   and ``x_index`` vs ``x_index=None`` parity.
7. ``ivn.bridge.evaluate_bridge_connector_and_pontic_qc`` exact analytical parity,
   dense >256-plane vectorized sweep path, SE(3) 1500 mm invariance, and zero fail-open
   loosening of area/modulus/height/pontic-compression rules.
8. ``ivn.bridge.build_bridge`` validated-mesh token reuse preserves array writability
   and eliminates one redundant ``self_intersections`` pass on the bridge mesh.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_REPO_ROOT), str(_EXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn import frames  # noqa: E402
from ivn import bridge as bridge_mod  # noqa: E402
from ivn import mesh_selfint as ms  # noqa: E402
from ivn.bridge import (  # noqa: E402
    BridgeError,
    _v291_build_x_interval_index,
    _v291_query_x_intervals,
    _v291_slice_bridge_plane,
    evaluate_bridge_connector_and_pontic_qc,
)


def _apply_se3(
    pts: np.ndarray,
    rot: np.ndarray,
    trans: np.ndarray,
) -> np.ndarray:
    return pts @ rot.T + trans[None, :]


def _box_mesh(
    lo: Tuple[float, float, float],
    hi: Tuple[float, float, float],
) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    verts = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
            [4, 5, 6], [4, 6, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _extrude_polygon_along_x(
    poly_zy: Sequence[Tuple[float, float]],
    x_stations: Sequence[float],
    scales: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a closed outward-oriented prism/loft along +X from a CCW polygon in (z, y)."""
    n_p = len(poly_zy)
    n_x = len(x_stations)
    assert n_p >= 3 and n_x >= 2
    if scales is None:
        scales = [(1.0, 1.0)] * n_x
    verts_list: List[List[float]] = []
    for x_val, (sz, sy) in zip(x_stations, scales):
        for z_val, y_val in poly_zy:
            verts_list.append([float(x_val), float(y_val * sy), float(z_val * sz)])
    faces_list: List[List[int]] = []
    for r in range(n_x - 1):
        b0 = r * n_p
        b1 = (r + 1) * n_p
        for i in range(n_p):
            j = (i + 1) % n_p
            faces_list.append([b0 + i, b1 + i, b1 + j])
            faces_list.append([b0 + i, b1 + j, b0 + j])
    # End caps with outward normals (-X at x_stations[0], +X at x_stations[-1]).
    # Compute signed area in (z, y); for cross((0,dy,dz)) verify orientation by signed volume below.
    c0 = len(verts_list)
    verts_list.append([float(x_stations[0]), 0.0, 0.0])
    c1 = len(verts_list)
    verts_list.append([float(x_stations[-1]), 0.0, 0.0])
    b_end = (n_x - 1) * n_p
    for i in range(n_p):
        j = (i + 1) % n_p
        faces_list.append([c0, i, j])
        faces_list.append([c1, b_end + j, b_end + i])
    v = np.asarray(verts_list, dtype=np.float64)
    f = np.asarray(faces_list, dtype=np.int64)
    # Ensure strictly positive signed volume (outward normals).
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    vol6 = float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2))))
    if vol6 < 0.0:
        f = f[:, [0, 2, 1]].copy()
    return v, f


def _make_hollow_tube_along_x(
    x0: float,
    x1: float,
    r_out: float,
    r_in: float,
    n_seg: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward genus-1 hollow tube along +X for testing enclosed-hole slice path."""
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cy = np.sin(ang)
    cz = np.cos(ang)
    verts = []
    for x in (x0, x1):
        for r in (r_out, r_in):
            for s, c in zip(cy, cz):
                verts.append([x, r * s, r * c])
    # Rings: 0=(x0,out), 1=(x0,in), 2=(x1,out), 3=(x1,in)
    def vid(ring: int, k: int) -> int:
        return ring * n_seg + (k % n_seg)

    faces = []
    for k in range(n_seg):
        kn = k + 1
        # Outer wall
        faces.append([vid(0, k), vid(2, k), vid(2, kn)])
        faces.append([vid(0, k), vid(2, kn), vid(0, kn)])
        # Inner wall (reversed)
        faces.append([vid(1, k), vid(3, kn), vid(3, k)])
        faces.append([vid(1, k), vid(1, kn), vid(3, kn)])
        # x0 cap
        faces.append([vid(0, k), vid(0, kn), vid(1, kn)])
        faces.append([vid(0, k), vid(1, kn), vid(1, k)])
        # x1 cap
        faces.append([vid(2, k), vid(3, kn), vid(2, kn)])
        faces.append([vid(2, k), vid(3, k), vid(3, kn)])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    if float(np.sum(np.einsum("ij,ij->i", p0, np.cross(p1, p2)))) < 0.0:
        f = f[:, [0, 2, 1]].copy()
    return v, f


def test_limbs_abs_and_cmp_abs_exact_parity() -> None:
    rng = np.random.default_rng(11)
    n = 512
    a = rng.integers(-(1 << 60), 1 << 60, size=n, dtype=np.int64)
    b = rng.integers(-(1 << 60), 1 << 60, size=n, dtype=np.int64)
    c = rng.integers(-(1 << 60), 1 << 60, size=n, dtype=np.int64)
    d = rng.integers(-(1 << 60), 1 << 60, size=n, dtype=np.int64)
    # Include exact ties, zeros, and negated pairs
    c[:64] = a[:64]
    d[:64] = b[:64]
    a[64:96] = 0
    b[64:96] = 0
    c[96:128] = -a[96:128]
    d[96:128] = b[96:128]

    l1 = ms._minor2_limbs(a, b, c, d)
    l2 = ms._minor2_limbs(c, d, b, a)
    # Force exact magnitude tie (opposite signs) on slice 128:160
    for k in range(7):
        l2[k][128:160] = -l1[k][128:160]

    abs1, s1 = ms._limbs_abs(l1)
    abs2, s2 = ms._limbs_abs(l2)
    cmp12 = ms._limbs_cmp_abs(abs1, abs2)

    for i in range(n):
        v1 = sum(int(l1[k][i]) * (1 << (16 * k)) for k in range(7))
        v2 = sum(int(l2[k][i]) * (1 << (16 * k)) for k in range(7))
        exp_s1 = 0 if v1 == 0 else (1 if v1 > 0 else -1)
        exp_s2 = 0 if v2 == 0 else (1 if v2 > 0 else -1)
        av1, av2 = abs(v1), abs(v2)
        exp_cmp = 0 if av1 == av2 else (1 if av1 > av2 else -1)
        assert int(s1[i]) == exp_s1
        assert int(s2[i]) == exp_s2
        assert int(cmp12[i]) == exp_cmp


def test_unique_sorted_int64_parity() -> None:
    rng = np.random.default_rng(42)
    cases = [
        np.empty(0, dtype=np.int64),
        np.array([7], dtype=np.int64),
        np.array([5, 5, 5, 5], dtype=np.int64),
        np.array([-(1 << 62), 0, 1 << 62, 0, -(1 << 62), 1], dtype=np.int64),
        rng.integers(-50, 50, size=10_000, dtype=np.int64),
        rng.integers(0, 10_000_000, size=25_000, dtype=np.int64),
    ]
    for arr in cases:
        got = ms._unique_sorted_int64(arr)
        exp = np.unique(arr)
        assert got.dtype == np.int64
        assert np.array_equal(got, exp)


def test_coplanar_overlap_45deg_normal_ties_exact_fraction_parity() -> None:
    """Exercise Stage-C exact first-index argmax(|n|) on exact 45-deg & 3-way normal ties."""
    a_list: List[np.ndarray] = []
    b_list: List[np.ndarray] = []

    def add(t1: Sequence[Sequence[float]], t2: Sequence[Sequence[float]]) -> None:
        a_list.append(np.asarray(t1, dtype=np.float64))
        b_list.append(np.asarray(t2, dtype=np.float64))

    # |n_y| == |n_z| == 1.0, n_x == 0 (classic marching-tets 45-deg plane: y + z = 1)
    add([[0, 0, 1], [1, 0, 1], [0, 1, 0]], [[0.2, 0.2, 0.8], [0.9, 0.2, 0.8], [0.2, 0.8, 0.2]])  # overlap
    add([[0, 0, 1], [1, 0, 1], [0, 1, 0]], [[1, 0, 1], [2, 0, 1], [1, 1, 0]])  # shared vertex only
    add([[0, 0, 1], [1, 0, 1], [0, 1, 0]], [[1, 0, 1], [0, 1, 0], [1, 1, 0]])  # shared edge only
    add([[0, 0, 1], [1, 0, 1], [0, 1, 0]], [[2, 0, 1], [3, 0, 1], [2, 1, 0]])  # separated

    # |n_x| == |n_y| == 1.0, n_z == 0
    add([[0, 1, 0], [0, 1, 1], [1, 0, 0]], [[0.2, 0.8, 0.1], [0.2, 0.8, 0.9], [0.8, 0.2, 0.1]])
    add([[0, 1, 0], [0, 1, 1], [1, 0, 0]], [[2.0, 0.0, 0.0], [2.0, 0.0, 1.0], [3.0, -1.0, 0.0]])

    # |n_x| == |n_z| == 1.0, n_y == 0
    add([[0, 0, 1], [0, 1, 1], [1, 0, 0]], [[0.1, 0.2, 0.9], [0.1, 0.9, 0.9], [0.9, 0.2, 0.1]])

    # Exact 3-way tie |n_x| == |n_y| == |n_z| == 1.0 (x + y + z = 1)
    add([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])
    add([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[1, 0, 0], [2, -1, 0], [2, 0, -1]])

    # Near-coplanar (1-ulp lifted) 45-deg ties with both overlap and separation
    eps = math.ldexp(1.0, -52)
    add(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        [[0.2, 0.2, 0.8 + eps], [0.8, 0.2, 0.8], [0.2, 0.7, 0.3]],
    )
    add(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0 + eps]],
    )

    # Zero-normal degenerate triangles
    add([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    add([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    # Random near-tie rotated & 1500mm-translated pairs
    a_arr = np.stack(a_list, axis=0)
    b_arr = np.stack(b_list, axis=0)
    rot = Rotation.from_euler("xyz", [27.3, -41.7, 63.1], degrees=True).as_matrix()
    trans = np.array([1500.0, -1500.0, 1500.0], dtype=np.float64)
    a_se3 = a_arr @ rot.T + trans[None, None, :]
    b_se3 = b_arr @ rot.T + trans[None, None, :]
    a_all = np.concatenate([a_arr, a_se3], axis=0)
    b_all = np.concatenate([b_arr, b_se3], axis=0)

    got = ms._coplanar_overlap(a_all, b_all, exact_coplanar_rows=False)
    exp = np.array([ms._exact_coplanar_overlap_pair(a_all[i], b_all[i]) for i in range(len(a_all))], dtype=bool)
    assert np.array_equal(got, exp)

    # Verify exact_coplanar_rows=True agrees on genuinely coplanar subset (rows 0..8 and 11..12).
    exact_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12]
    got_ex = ms._coplanar_overlap(a_arr[exact_idx], b_arr[exact_idx], exact_coplanar_rows=True)
    assert np.array_equal(got_ex, exp[exact_idx])


def test_self_intersections_matches_bvh_and_handles_edge_cases() -> None:
    v_box, f_box = _box_mesh((0.0, 0.0, 0.0), (4.0, 5.0, 6.0))
    res_np = ms.self_intersections(v_box, f_box, backend="numpy", check_patch=True, return_pairs=True)
    res_bvh = ms.self_intersections(v_box, f_box, backend="bvh", check_patch=True, return_pairs=True)
    assert res_np[0] == res_bvh[0] == 0
    assert res_np[1] == res_bvh[1]
    assert np.array_equal(res_np[2], res_bvh[2])

    # Translate to 1500 mm and rotate
    rot = Rotation.from_euler("zyx", [19.0, -37.0, 52.0], degrees=True).as_matrix()
    t = np.array([1500.0, -1400.0, 1550.0], dtype=np.float64)
    v_se3 = _apply_se3(v_box, rot, t)
    assert ms.self_intersections(v_se3, f_box, backend="numpy", check_patch=True)[0] == 0

    # Folded overlapping coplanar pair (45-deg plane): MUST report hit == 1
    v_fold = np.array(
        [[0.0, 0.0, 1.0], [2.0, 0.0, 1.0], [0.0, 2.0, -1.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    f_fold = np.array([[0, 1, 2], [0, 3, 2]], dtype=np.int64)
    # Vertex 3 lies on the interior of edge (1,2), so tri 1 is inside tri 0 (area > 0)
    assert ms.self_intersections(v_fold, f_fold, backend="numpy", check_patch=True)[0] == 1

    # Non-finite input still fails closed
    v_nan = v_box.copy()
    v_nan[0, 0] = math.nan
    with pytest.raises(ValueError):
        ms.self_intersections(v_nan, f_box, backend="numpy", check_patch=True)


def test_x_interval_index_bit_exact_parity() -> None:
    rng = np.random.default_rng(123)
    for n in (0, 1, 255, 256, 257, 512, 513, 1200):
        a = rng.uniform(-1500.0, 1500.0, size=n)
        span = rng.uniform(0.0, 5.0, size=n)
        if n >= 10:
            # Mix giant spanning intervals across the entire range
            a[:3] = -1600.0
            span[:3] = 3200.0
        lo = a
        hi = a + span
        idx_obj = _v291_build_x_interval_index(lo, hi, block_size=256)
        queries = list(rng.uniform(-1600.0, 1600.0, size=25))
        if n > 0:
            # Exact boundary equality checks (lo == x and hi == x)
            queries.extend([float(lo[0]), float(hi[0]), float(lo[-1]), float(hi[-1])])
        for xq in queries:
            got = _v291_query_x_intervals(idx_obj, xq, xq, strict_lo=True, inclusive_hi=True)
            exp = np.flatnonzero((lo < xq) & (hi >= xq))
            assert np.array_equal(got, exp)
            got2 = _v291_query_x_intervals(idx_obj, xq, xq + 0.5, strict_lo=False, inclusive_hi=True)
            exp2 = np.flatnonzero((lo <= xq) & (hi >= xq + 0.5))
            assert np.array_equal(got2, exp2)


def test_slice_bridge_plane_hole_and_solid_parity() -> None:
    # Solid prism
    poly = [(-1.5, -2.0), (1.5, -2.0), (1.5, 2.0), (-1.5, 2.0)]
    vs, fs = _extrude_polygon_along_x(poly, np.linspace(0.0, 12.0, 40))
    bx = vs[fs, 0]
    idx = _v291_build_x_interval_index(bx.min(axis=1), bx.max(axis=1))
    for xs in (1.7, 6.0, 10.3):
        s_ref = _v291_slice_bridge_plane(vs, fs, xs, x_index=None)
        s_opt = _v291_slice_bridge_plane(vs, fs, xs, x_index=idx)
        for key in ("area_mm2", "second_moment_mm4", "section_modulus_mm3", "height_mm", "width_mm", "centroid_y", "centroid_z"):
            assert math.isclose(s_opt[key], s_ref[key], rel_tol=0.0, abs_tol=1e-13), f"{key}: {s_opt[key]} vs {s_ref[key]}"

    # Hollow genus-1 tube (enclosed hole ring path!)
    vh, fh = _make_hollow_tube_along_x(0.0, 10.0, r_out=3.0, r_in=1.5, n_seg=24)
    bhx = vh[fh, 0]
    idx_h = _v291_build_x_interval_index(bhx.min(axis=1), bhx.max(axis=1))
    s_href = _v291_slice_bridge_plane(vh, fh, 5.0, x_index=None)
    s_hopt = _v291_slice_bridge_plane(vh, fh, 5.0, x_index=idx_h)
    for key in ("area_mm2", "second_moment_mm4", "section_modulus_mm3", "height_mm", "width_mm", "centroid_y", "centroid_z"):
        assert math.isclose(s_hopt[key], s_href[key], rel_tol=0.0, abs_tol=1e-13)
    # Cross-check annulus area against analytical polygon ring area (outer - inner)
    assert s_hopt["area_mm2"] < math.pi * 3.0 * 3.0
    assert s_hopt["area_mm2"] > math.pi * (3.0 * 3.0 - 1.5 * 1.5) * 0.90


def test_bridge_qc_dense_vectorized_sweep_analytical_and_se3_1500mm() -> None:
    """Exercise >256 unique interior vertex planes (vectorized _eval_at) + SE(3) 1500 mm invariance."""
    w, h = 3.0, 4.0
    poly = [(-w / 2.0, -h / 2.0), (w / 2.0, -h / 2.0), (w / 2.0, h / 2.0), (-w / 2.0, h / 2.0)]
    xs = np.linspace(0.0, 20.0, 300)  # 298 interior planes > 256 threshold -> triggers sweep!
    # Smooth taper down to 0.75 in height at midpoint (x=10.0), width constant w=3.0
    scales = [(1.0, 1.0 - 0.25 * math.exp(-((x - 10.0) / 2.5) ** 2)) for x in xs]
    vb, fb = _extrude_polygon_along_x(poly, xs, scales=scales)
    # Gingiva box strictly below bridge minimum y (-2.0) -> clearance > 0
    vg, fg = _box_mesh((-1.0, -4.0, -5.0), (21.0, -2.5, 5.0))

    h_min_exp = h * (1.0 - 0.25 * math.exp(-((xs[149] - 10.0) / 2.5) ** 2))
    # Mid-span minimum height occurs at x = 10.0 (between xs[149] and xs[150])
    h_min_mid = h * 0.75
    a_min_exp = w * h_min_mid
    i_min_exp = w * (h_min_mid ** 3) / 12.0
    z_min_exp = w * (h_min_mid ** 2) / 6.0

    res = evaluate_bridge_connector_and_pontic_qc(
        vb, fb,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(20.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=8.0,
        min_section_modulus_mm3=4.0,
        min_occluso_gingival_height_mm=2.5,
        gingiva_vertices_lps=vg,
        gingiva_faces=fg,
        max_pontic_compression_mm=0.0,
        n_stations=21,
        bridge_id="s3-perf-11-dense",
    )
    assert res.overall_status == "PASS"
    assert res.violations == ()
    assert abs(res.min_occluso_gingival_height_mm - h_min_mid) < 1e-3
    assert abs(res.min_area_mm2 - a_min_exp) < 5e-3
    assert abs(res.min_second_moment_mm4 - i_min_exp) < 5e-3
    assert abs(res.min_section_modulus_mm3 - z_min_exp) < 5e-3
    assert res.min_occluso_gingival_height_mm <= h_min_exp + 1e-12
    assert abs(res.pontic_min_basal_clearance_mm - 0.5) < 1e-3

    # SE(3) invariance: arbitrary 3D rotation + 1500 mm offset on every axis
    rot = Rotation.from_euler("xyz", [34.5, -58.2, 112.7], degrees=True).as_matrix()
    trans = np.array([1500.0, -1500.0, 1500.0], dtype=np.float64)
    vb_t = _apply_se3(vb, rot, trans)
    vg_t = _apply_se3(vg, rot, trans)
    s0_t = tuple((rot @ np.array([0.0, 0.0, 0.0]) + trans).tolist())
    s1_t = tuple((rot @ np.array([20.0, 0.0, 0.0]) + trans).tolist())
    occ_t = tuple((rot @ np.array([0.0, 1.0, 0.0])).tolist())
    res_t = evaluate_bridge_connector_and_pontic_qc(
        vb_t, fb,
        span_start_lps=s0_t,
        span_end_lps=s1_t,
        occlusal_axis_lps=occ_t,
        min_connector_area_mm2=8.0,
        min_section_modulus_mm3=4.0,
        min_occluso_gingival_height_mm=2.5,
        gingiva_vertices_lps=vg_t,
        gingiva_faces=fg,
        max_pontic_compression_mm=0.0,
        n_stations=21,
        bridge_id="s3-perf-11-dense",
    )
    assert res_t.overall_status == res.overall_status
    assert res_t.violations == res.violations
    for attr in (
        "min_area_mm2",
        "min_second_moment_mm4",
        "min_section_modulus_mm3",
        "min_occluso_gingival_height_mm",
        "min_bucco_lingual_width_mm",
        "pontic_min_basal_clearance_mm",
        "pontic_max_compression_mm",
    ):
        assert math.isclose(getattr(res_t, attr), getattr(res, attr), rel_tol=1e-10, abs_tol=1e-10), (
            f"SE(3) drift on {attr}: {getattr(res_t, attr)} vs {getattr(res, attr)}"
        )

    # Zero fail-open loosening: raising min_occluso_gingival_height_mm by 0.01 mm above h_min_mid MUST FAIL
    res_fail = evaluate_bridge_connector_and_pontic_qc(
        vb, fb,
        span_start_lps=(0.0, 0.0, 0.0),
        span_end_lps=(20.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 1.0, 0.0),
        min_connector_area_mm2=8.0,
        min_section_modulus_mm3=4.0,
        min_occluso_gingival_height_mm=res.min_occluso_gingival_height_mm + 0.01,
        n_stations=21,
    )
    assert res_fail.overall_status == "FAIL"
    assert "occluso_gingival_height_below_min" in res_fail.violations


def test_build_bridge_reuses_validated_token_and_keeps_arrays_writable(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm build_bridge avoids one redundant self_intersections call on the bridge mesh."""
    from ivn.crown import CollisionSettings, VirtualCrownSpec
    from ivn.crown_eval import CrownEvalConfig
    from ivn.crown_tibase import CrownTiBaseParams

    # Minimal synthetic bridge using exact V2-21 helper setup
    cfg = CrownEvalConfig(
        occlusal_band_mm=(0.0, 0.5),
        proximal_band_mm=(0.0, 0.5),
        occlusal_region_max_gap_mm=2.0,
        cluster_radius_mm=1.0,
        cluster_min_samples=2,
        max_penetration_mm=0.05,
        max_margin_gap_mm=2.0,
        min_wall_mm=1.5,
        surface_sample_count=64,
    )
    tibase = CrownTiBaseParams(
        gap_mm=0.05,
        min_thickness_mm=1.5,
        tibase_margin_mm=0.2,
        chimney_cut_below_top_mm=0.5,
        chimney_extension_mm=1.0,
        chimney_reach="crown_top",
        local_tolerance_mm=0.05,
        screw_channel_enabled=False,
        spacing_mm=0.5,
        backend="sdf",
        min_thickness_shell_clip=False,
        iso_method="marching_tets",
        max_voxels=2_000_000,
        max_pair_evals=50_000_000,
        sdf_backend="numpy",
    )
    # Build two small closed support cubes separated along X, spanning Y=[-3, 3], Z=[-3, 3]
    v1, f1 = _box_mesh((-8.0, -3.0, -3.0), (-3.0, 3.0, 3.0))
    v2, f2 = _box_mesh((3.0, -3.0, -3.0), (8.0, 3.0, 3.0))
    # Gingiva below bridge and opposing above bridge
    vg, fg = _box_mesh((-10.0, -8.0, -5.0), (10.0, -4.5, 5.0))
    vo, fo = _box_mesh((-10.0, 4.5, -5.0), (10.0, 8.0, 5.0))
    # Place margin samples cleanly on the support bottom face (y=-3.0) inside the envelope.
    ang = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    margin1 = np.column_stack([np.full(16, -5.5) + np.cos(ang), np.full(16, -3.0), np.sin(ang)])
    margin2 = np.column_stack([np.full(16, 5.5) + np.cos(ang), np.full(16, -3.0), np.sin(ang)])
    s1 = bridge_mod.BridgeSupport(45, (-5.5, 0.0, 0.0), (v1, f1), margin1, True)
    s2 = bridge_mod.BridgeSupport(46, (5.5, 0.0, 0.0), (v2, f2), margin2, True)
    # Insertion axis = -Y so occlusal (+Y) opposes insertion.
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    frames.assert_rigid(pose)
    inner = np.array([[-5.5, 0.0, 0.0], [5.5, 0.0, 0.0]], dtype=np.float64)
    crown_settings = CollisionSettings(
        direction_lps=(0.0, 1.0, 0.0),
        inner_wall_lps=inner,
        config=cfg,
        profile=None,
        mesiodistal_lps=(1.0, 0.0, 0.0),
        max_iterations=5,
        max_move_mm=1.0,
        max_shrink_fraction=0.2,
    )
    bcs = bridge_mod.BridgeCollisionSettings(
        crown=crown_settings,
        tibase=tibase,
        min_gingival_gap_mm=0.2,
        min_occlusal_gap_mm=0.0,
        min_proximal_gap_mm=0.0,
    )
    design = bridge_mod.BridgeDesign(
        units=(s1, s2),
        connector_width_mm=3.0,
        connector_height_mm=3.0,
        gingival_mesh=(vg, fg),
        opposing_mesh=(vo, fo),
        adjacent_meshes=(),
    )

    large_si_calls = [0]
    orig_si = ms.self_intersections

    def counting_si(v, f, *args, **kwargs):
        if len(f) > 100:
            large_si_calls[0] += 1
        return orig_si(v, f, *args, **kwargs)

    monkeypatch.setattr(ms, "self_intersections", counting_si)
    monkeypatch.setattr(bridge_mod, "self_intersections", counting_si)

    res = bridge_mod.build_bridge(design, insertion_pose_lps=pose, collision_settings=bcs)
    assert res.vertices_lps.flags.writeable
    assert res.faces.flags.writeable
    assert res.n_components == 1
    assert res.euler_characteristic == 2
    assert res.self_intersections == 0
    # Exactly 4 large self-intersection checks:
    # 2 in check_prepared_surface (float64 + float32 STL), 1 in _mesh_query("bridge"),
    # 1 in _resolve_collisions_bsr_impl's post-check (_brush_intersection_count) — NOT 5!
    assert large_si_calls[0] == 4


def test_x_interval_index_nan_inf_degenerate_and_validation() -> None:
    def _brute(
        lo: np.ndarray,
        hi: np.ndarray,
        lo_u: float,
        hi_l: float,
        strict_lo: bool,
        incl_hi: bool,
    ) -> np.ndarray:
        m1 = (lo < lo_u) if strict_lo else (lo <= lo_u)
        m2 = (hi >= hi_l) if incl_hi else (hi > hi_l)
        return np.flatnonzero(m1 & m2)

    # Single NaN hi must NOT poison valid intervals in the same block (fmax vs max).
    lo = np.linspace(0.0, 10.0, 300)
    hi = lo + 2.0
    hi[5] = math.nan
    idx = _v291_build_x_interval_index(lo, hi, block_size=256)
    for strict_lo in (True, False):
        for incl_hi in (True, False):
            got = _v291_query_x_intervals(idx, 5.0, 5.0, strict_lo=strict_lo, inclusive_hi=incl_hi)
            exp = _brute(lo, hi, 5.0, 5.0, strict_lo, incl_hi)
            assert np.array_equal(got, exp)

    # NaN lo_upper or hi_lower must return empty (never searchsorted -> len).
    lo_c = np.linspace(0.0, 10.0, 300)
    hi_c = lo_c + 2.0
    idx_c = _v291_build_x_interval_index(lo_c, hi_c, block_size=256)
    for lu, hl in ((math.nan, 5.0), (5.0, math.nan), (math.nan, math.nan)):
        for strict_lo in (True, False):
            for incl_hi in (True, False):
                got = _v291_query_x_intervals(idx_c, lu, hl, strict_lo=strict_lo, inclusive_hi=incl_hi)
                exp = _brute(lo_c, hi_c, lu, hl, strict_lo, incl_hi)
                assert np.array_equal(got, exp) and got.size == 0

    # NaN in lo, +-inf, -0.0/+0.0, vertical (lo == hi), and inverted (lo > hi) segments.
    lo_m = np.array([-math.inf, -math.inf, math.nan, -1.0, -0.0, 0.0, 2.0, 5.0, math.inf], dtype=np.float64)
    hi_m = np.array([-math.inf, math.inf, 10.0, 0.0, -0.0, 0.0, 2.0, 2.0, math.inf], dtype=np.float64)
    for bs in (1, 2, 4, 256):
        idx_m = _v291_build_x_interval_index(lo_m, hi_m, block_size=bs)
        for lu in (-math.inf, -1.0, -0.0, 0.0, 2.0, 5.0, math.inf, math.nan):
            for hl in (-math.inf, -1.0, -0.0, 0.0, 2.0, 5.0, math.inf, math.nan):
                for strict_lo in (True, False):
                    for incl_hi in (True, False):
                        got = _v291_query_x_intervals(idx_m, lu, hl, strict_lo=strict_lo, inclusive_hi=incl_hi)
                        exp = _brute(lo_m, hi_m, lu, hl, strict_lo, incl_hi)
                        assert np.array_equal(got, exp)

    # Validation: invalid block_size or shape mismatch fails closed.
    for bad_bs in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError):
            _v291_build_x_interval_index(lo_c, hi_c, block_size=bad_bs)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _v291_build_x_interval_index(lo_c[:10], hi_c[:9])
    with pytest.raises(ValueError):
        _v291_build_x_interval_index(lo_c.reshape(10, 30), hi_c.reshape(10, 30))

    # _v291_slice_bridge_plane with an unused NaN face in the same block matches x_index=None.
    poly = [(-1.5, -2.0), (1.5, -2.0), (1.5, 2.0), (-1.5, 2.0)]
    vs, fs = _extrude_polygon_along_x(poly, [0.0, 10.0])
    vs_nan = np.vstack([vs, np.array([[math.nan, 0.0, 0.0]], dtype=np.float64)])
    fs_nan = np.vstack([fs, np.array([[len(vs), 0, 1]], dtype=np.int64)])
    bx = vs_nan[fs_nan, 0]
    idx_nan = _v291_build_x_interval_index(bx.min(axis=1), bx.max(axis=1), block_size=256)
    s_ref = _v291_slice_bridge_plane(vs_nan, fs_nan, 5.0, x_index=None)
    s_opt = _v291_slice_bridge_plane(vs_nan, fs_nan, 5.0, x_index=idx_nan)
    assert math.isclose(s_opt["area_mm2"], s_ref["area_mm2"], rel_tol=0.0, abs_tol=1e-13)


def test_limbs_extreme_and_tier_c_scales_and_unique_dtype(monkeypatch: pytest.MonkeyPatch) -> None:
    # 7-limb _limbs_abs / _limbs_cmp_abs at |x| = 2^62 - 1 and 1-LSB limb-0 tie-breaks.
    m_val = (1 << 62) - 1
    a = np.array([m_val, m_val, -m_val, -m_val, m_val, 0, m_val, m_val], dtype=np.int64)
    b = np.array([m_val, -m_val, m_val, -m_val, m_val, 0, m_val, 1], dtype=np.int64)
    c = np.array([-m_val, m_val, m_val, m_val, m_val, 0, m_val - 1, -m_val], dtype=np.int64)
    d = np.array([m_val, m_val, -m_val, -m_val, -m_val, 0, m_val, 1], dtype=np.int64)
    l1 = ms._minor2_limbs(a, b, c, d)
    l2 = ms._minor2_limbs(c, d, a, b)
    l2_lsb = [arr.copy() for arr in l2]
    l2_lsb[0][0] += 1
    l2_lsb[0][4] -= 1
    abs1, s1 = ms._limbs_abs(l1)
    abs2, s2 = ms._limbs_abs(l2_lsb)
    cmp12 = ms._limbs_cmp_abs(abs1, abs2)
    for i in range(len(a)):
        v1 = int(a[i]) * int(b[i]) - int(c[i]) * int(d[i])
        v2 = int(c[i]) * int(d[i]) - int(a[i]) * int(b[i]) + int(l2_lsb[0][i] - l2[0][i])
        assert int(s1[i]) == (0 if v1 == 0 else (1 if v1 > 0 else -1))
        assert int(s2[i]) == (0 if v2 == 0 else (1 if v2 > 0 else -1))
        assert int(cmp12[i]) == (0 if abs(v1) == abs(v2) else (1 if abs(v1) > abs(v2) else -1))

    # _unique_sorted_int64 preserves int64 dtype across INT64_MIN/MAX and int32 inputs.
    i64_min = np.iinfo(np.int64).min
    i64_max = np.iinfo(np.int64).max
    for arr in (
        np.array([i64_max, i64_min, 0, i64_min, -1, 1, i64_max], dtype=np.int64),
        np.array([5, 3, 5, 1, 3], dtype=np.int32),
        np.arange(50, dtype=np.int64)[::-2],
    ):
        got = ms._unique_sorted_int64(arr)
        assert got.dtype == np.int64
        assert np.array_equal(got, np.unique(arr).astype(np.int64))

    # Extreme scales (1e150, 1e-308, 2^500, 2^-1022, 5e-324) mixed with scale-1.0 row (forces Tier C).
    ref_a = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    ref_b = np.array([[0.2, 0.2, 0.8], [0.8, 0.2, 0.8], [0.2, 0.8, 0.2]], dtype=np.float64)
    rows_a = [ref_a]
    rows_b = [ref_b]
    tiny_sub = np.nextafter(0.0, 1.0)
    for sc in (1e150, -1e150, 1e-308, 2.0 ** 500, 2.0 ** -1022, 4.0 * tiny_sub):
        rows_a.append(np.array([[0.0, 0.0, sc], [sc, 0.0, sc], [0.0, sc, 0.0]], dtype=np.float64))
        rows_b.append(np.array([[0.25 * sc, 0.25 * sc, 0.75 * sc], [0.75 * sc, 0.25 * sc, 0.75 * sc], [0.25 * sc, 0.75 * sc, 0.25 * sc]], dtype=np.float64))
    ax_e = np.stack(rows_a, axis=0)
    bx_e = np.stack(rows_b, axis=0)
    got_e = ms._coplanar_overlap(ax_e, bx_e, exact_coplanar_rows=False)
    exp_e = np.array([ms._exact_coplanar_overlap_pair(ax_e[i], bx_e[i]) for i in range(len(ax_e))], dtype=bool)
    assert np.array_equal(got_e, exp_e)

    # Confirm 45-deg & 3-way ties resolve inside Tier C with 0 Fraction fallbacks and preserve first-index tie-break.
    orig_ex = ms._exact_coplanar_overlap_pair
    ex_calls = [0]

    def _spy(t1: np.ndarray, t2: np.ndarray) -> bool:
        ex_calls[0] += 1
        return orig_ex(t1, t2)

    monkeypatch.setattr(ms, "_exact_coplanar_overlap_pair", _spy)
    a_tie = np.array([
        [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]],
    ], dtype=np.float64)
    b_tie = np.array([
        [[2.0, 0.2, 0.6], [2.5, 0.2, 0.8], [2.2, 0.5, 0.8]],  # True only under drop=0
        [[0.2, 0.8, 0.2], [0.5, 0.9, 0.3], [0.3, 0.85, 0.4]],  # False only under drop=0
    ], dtype=np.float64)
    got_tie = ms._coplanar_overlap(a_tie, b_tie, exact_coplanar_rows=False)
    assert ex_calls[0] == 0
    assert got_tie.tolist() == [True, False]


def test_real_lower_and_upper_optional_smoke() -> None:
    if not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"):
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not set")
    from threading import Event
    import ImplantVNLib.logic.multi_implant_step as multi
    import ImplantVNLib.logic.papilla_platform_step as papilla_step
    import ImplantVNLib.logic.real_sample as real_sample
    from ImplantVNLib.logic.implant_edit import EditContext
    from slicer_multi_implant_check import _inputs

    for key in ("real_lower", "real_upper"):
        bundle = real_sample.get_real_bundle(key)
        ctx = EditContext.from_bundle(bundle, preview_only=True)
        rows, points, surfaces, values = _inputs(bundle)
        masks = multi.anatomy(bundle, ctx)
        sites = tuple((int(r.fdi), r.pose) for r in rows)
        pap = papilla_step.evaluate_multi_implant_papilla_platform_qc(
            sites, bone_labelmap=masks.bone, include_diagnostics=False, case_tag="s3_perf_11"
        )
        assert pap is not None and pap["status"] in ("PASS", "FAIL", "UNKNOWN")
        frame = multi.insertion_frame(points["axis"])
        wax = multi.WaxUp(
            points["centers"], points["samples"], surfaces["gingiva"], surfaces["opposing"],
            tuple(surfaces[k] for k in ("left", "right") if k in surfaces), True,
        )
        req = multi.AssessmentRequest(
            bundle.pathway, rows, multi.simulation_catalog(), frame, ctx.volume, masks, values, wax
        )
        res = req.evaluate(Event())
        assert res.bridge is not None and res.bridge.n_components == 1 and res.bridge.euler_characteristic == 2
        assert res.bridge.self_intersections == 0
