"""AUDIT-V207: independent counterexample probes for V2-07 (7cc3d1f) in CBCT_LPS (mm).

RESEARCH ONLY. ``@pytest.mark.xfail(strict=True)`` marks verified defects
documented in ``docs/audit/AUDIT_V207.md``.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn import crown_bottom as cb
from ivn import margin_line as ml
from ivn.frames import apply, assert_rigid
from tests.margin_line_meshes import stump_with_shoulder
from tests.test_crown_bottom import params
from tests.test_margin_line import bsr_params, ring_points, trace

Z = np.array([0.0, 0.0, 1.0])


def _pose(seed: int) -> np.ndarray:
    mat = np.eye(4)
    mat[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    mat[:3, 3] = (12.0, -17.5, 4.25)
    assert_rigid(mat)
    return mat


def _grid(slit: bool = False):
    y, x = np.mgrid[:9, :9]
    v = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    f = []
    for j in range(8):
        for i in range(8):
            if slit and i == 3 and 2 <= j < 5:
                continue
            a = 9 * j + i
            f.extend(((a, a + 1, a + 10), (a, a + 10, a + 9)))
    return v, np.asarray(f, dtype=np.int64)


def _edges(ids):
    return np.column_stack((ids, np.roll(ids, -1)))


# --------------------------------------------------------------------------------------------------
# R-12-01: two close sheets 1e-7 mm, concave/zigzag loops, duplicate anchors, greedy backtrack
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["greedy", "gaussian"])
@pytest.mark.parametrize("connected_fold", [False, True])
def test_r12_01_two_sheets_1e7_no_jump_disconnected_or_folded(mode, connected_fold):
    v, f = _grid()
    anchors = [10, 16, 34, 31, 67, 64]
    expected = np.array([
        10, 11, 12, 13, 14, 15, 16, 25, 34, 33, 32, 31,
        40, 49, 58, 67, 66, 65, 64, 55, 46, 37, 28, 19,
    ])
    vv = np.vstack((v, v + [0.0, 0.0, 1e-7]))
    if connected_fold:
        stitch = []
        for j in range(8):
            a0, b0 = 9 * j + 8, 9 * (j + 1) + 8
            a1, b1 = a0 + len(v), b0 + len(v)
            stitch.extend(([a0, a1, b1], [a0, b1, b0]))
        ff = np.vstack((f, f[:, ::-1] + len(v), np.asarray(stitch, dtype=np.int64)))
    else:
        ff = np.vstack((f, f + len(v)))
    ids, retry = ml.project_selection_loop(vv, ff, anchors, axis=Z, mode=mode)
    assert not retry
    np.testing.assert_array_equal(ids, expected)
    assert float(vv[ids, 2].max()) == 0.0
    assert cKDTree(v[expected]).query(vv[ids])[0].max() == 0.0
    assert cKDTree(vv[ids]).query(v[expected])[0].max() == 0.0


def test_r12_01_concave_u_bend_duplicate_anchors_and_greedy_restart():
    v, f = _grid()
    anchors_u = [10, 15, 33, 30, 48, 51, 69, 64]
    for mode in ("greedy", "gaussian"):
        ids, _ = ml.project_selection_loop(v, f, anchors_u, axis=Z, mode=mode)
        assert len(ids) == 28 and len(np.unique(ids)) == 28
    # Duplicate anchors rejected in both project_selection_loop and trace_margin_line
    for bad in ([10, 15, 33, 10], [10, 10, 33, 30]):
        with pytest.raises(ml.MarginLineError):
            ml.project_selection_loop(v, f, bad, axis=Z, mode="greedy")
    # Greedy dead-end on slit restarts at original source, not dead end
    vs, fs = _grid(slit=True)
    ids, retry = ml.project_selection_loop(vs, fs, [28, 33, 69, 64], axis=Z, mode="greedy")
    assert retry == [0]
    leg = ids[:list(ids).index(33) + 1]
    assert np.linalg.norm(np.diff(vs[leg], axis=0), axis=1).sum() == pytest.approx(5.0 + np.sqrt(2.0))


def test_r12_01_bsr_third_waypoint_triggers_gaussian_retry():
    v, f = stump_with_shoulder(0.2, 144)
    # Cluster 3 waypoints close on one side + 1 opposite so shortest ridge detours through a 3rd anchor
    pts = ring_points(5.0, 3.0, 8)
    ctrl = np.asarray([pts[0], pts[2], pts[1], pts[5]])
    with pytest.raises(ml.MarginLineError):
        trace(v, f, ctrl, bsr_params())  # self-crossing order rejected
    # Non-crossing order on tilted shoulder forcing third-anchor visit on a leg
    p = replace(bsr_params(), used_edge_penalty=1.0, c_chain=0.001)
    res = trace(v, f, ring_points(5.0, 3.0, 6), p)
    assert res.closed and len(res.vertex_ids) >= 6


# --------------------------------------------------------------------------------------------------
# R-12-02: obtuse triangle cutoff/ULP, scalar<=0, and concave geodesic shortcuts
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("height", [0.25, 1e-6, 1e-9])
@pytest.mark.parametrize("seed", [3, 19])
def test_r12_02_obtuse_triangle_cutoff_and_below_1ulp_rotated(height, seed):
    v = apply(_pose(seed), np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.0, height, 0.0]]))
    f = [[0, 1, 2]]
    height_true = float(np.linalg.norm(np.cross(v[2] - v[0], v[1] - v[0])) / np.linalg.norm(v[1] - v[0]))
    d_exact = cb.geodesic_from_margin(v, f, [0, 1], cutoff_mm=height_true * (1.0 + 1e-12), method="dijkstra_ks")
    assert d_exact[2] == pytest.approx(height_true, rel=1e-12, abs=0.0)
    assert d_exact[2] == pytest.approx(height, rel=1e-5, abs=0.0)
    d_cut = cb.geodesic_from_margin(
        v, f, selection_scalars=[-1.0, 0.0, 1.0], cutoff_mm=np.nextafter(float(d_exact[2]), 0.0), method="dijkstra_ks"
    )
    assert np.isinf(d_cut[2])


def test_r12_02_nonuniform_margin_edge_not_blocked_by_selection_distance2():
    v2d = np.array([
        [0.0, 0.0],
        [0.8, 0.0],
        [0.8, 0.35],
        [0.4, 0.30],
        [0.0, 0.35],
        [0.4, 0.04],
    ])
    v_top = np.c_[v2d, np.zeros(6)]
    v_prism = np.vstack([v_top, [[0.4, 0.18, -0.5]]])
    f_top = np.array([[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 4, 5], [4, 0, 5]], dtype=np.int64)
    f_closed = np.vstack([f_top, [[1, 0, 6], [2, 1, 6], [3, 2, 6], [4, 3, 6], [0, 4, 6]]])

    d_ks = cb.geodesic_from_margin(v_top, f_top, [0, 1, 2, 3, 4], cutoff_mm=2.0, method="dijkstra_ks")
    assert d_ks[5] == pytest.approx(0.04, abs=1e-12)

    p = cb.CrownBottomParams(
        cement_spacer_mm=0.1,
        no_cement_gap_mm=0.0,
        transition_len_mm=1.0,
        profile="bsr_rational",
        bias_c=-0.28,
        spacing_mm=0.025,
        geodesic_method="dijkstra_ks",
        gap_tol_mm=0.02,
        max_grid_to_gap_ratio=0.5,
        n_monotone_bins=3,
        max_penetration_mm=0.02,
        max_edge_to_transition_ratio=1.0,
        max_concave_dihedral_deg=90.0,
        min_margin_vertices=3,
        min_margin_perimeter_mm=0.5,
    )
    res = cb.build_crown_bottom(v_prism, f_closed, [0, 1, 2, 3, 4], p)
    assert res.w_vertex[5] == pytest.approx(0.04, abs=1e-12)


def test_r12_02_concave_corner_chord_blocked_even_under_3d_fold():
    v, f = _grid()
    v[54:63, 1] = 6.0
    v[54:63, 2] = 1.0
    v[63:72, 1] = 5.0
    v[63:72, 2] = 0.8
    v[72:81, 1] = 4.0
    v[72:81, 2] = 0.5
    loop_3d = [30, 31, 40, 49, 58, 67, 76, 75, 74, 65, 56, 47, 38, 29, 20, 21]
    d_3d = cb.geodesic_from_margin(v, f, loop_3d, cutoff_mm=2.0, method="dijkstra_ks")
    assert d_3d[39] == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------------------------------
# R-17-07: waxup phase pi, odd/even, antiparallel, and height ties
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [5, 7, 8, 11, 12, 32])
def test_r17_07_waxup_odd_even_antiparallel_and_rotated_tie(n):
    pts = ring_points(2.2, 3.1, n)
    opp, idx = ml.waxup_opposites(pts, axis=Z)
    assert idx == 0 and len(opp) == n
    mat = _pose(n)
    _, idx_r = ml.waxup_opposites(apply(mat, pts), axis=mat[:3, 2])
    assert idx_r == 0
    _, idx_anti = ml.waxup_opposites(pts, axis=-Z)
    assert idx_anti == 0


@pytest.mark.parametrize("n", [7, 11])
def test_r17_07_waxup_tie_preserved_on_coordinate_axis_after_rigid_roundtrip(n):
    th = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    pts = np.c_[2.0 * np.cos(th), 3.0 * np.sin(th), np.zeros(n)] + [100.0, -200.0, 50.0]
    m_rot = np.eye(4)
    m_rot[:3, :3] = Rotation.random(random_state=n).as_matrix()
    m_inv = np.linalg.inv(m_rot)
    pts_rt = apply(m_inv, apply(m_rot, pts))
    _, low_rt = ml.waxup_opposites(pts_rt, axis=Z)
    assert low_rt == 0


# --------------------------------------------------------------------------------------------------
# R-17-08: nearest tie, negative ID with finite distance, and vtkCleanPolyData topology change
# --------------------------------------------------------------------------------------------------
def test_r17_08_nearest_tie_across_faces_and_negative_id_rejected(monkeypatch):
    vt = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
                   [0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, -2.0, 0.0]])
    ft = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    vid, d = ml._closest_face_vertex(vt, ft, cKDTree(vt), ml._vertex_face_lists(ft, 6), np.array([1.0, 0.0, 0.0]))
    assert vid == 4 and d == 0.0
    monkeypatch.setattr(ml, "_closest_face_vertex", lambda *_: (-1, 0.0))
    with pytest.raises(ml.MarginLineError, match="nearest vertex"):
        trace(vt, ft, [vt[0]], bsr_params())


def test_r17_08_vtk_clean_topology_change_blocked_by_k23():
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy
    from ivn.sdf_vtk import build_polydata

    v, f = stump_with_shoulder(0.2, 144)
    margin = trace(v, f, ring_points(5.0, 3.0), bsr_params())
    # Clean with non-zero tolerance altering vertex count/topology
    poly = build_polydata(margin.V, margin.F)
    clean = vtk.vtkCleanPolyData()
    clean.SetInputData(poly)
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(0.05)
    clean.Update()
    out = clean.GetOutput()
    v_clean = vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    f_clean = vtk_to_numpy(out.GetPolys().GetData()).reshape(-1, 4)[:, 1:].astype(np.int64)
    assert len(v_clean) < len(margin.V)
    stale = replace(margin, V=v_clean, F=f_clean)
    with pytest.raises(cb.CrownBottomError, match="changed, trace again"):
        cb.crown_bottom_from_margin(stale, params())


# --------------------------------------------------------------------------------------------------
# R-17-10 & R-25-02: GW seed budget vs exhaustive, cell<=0 at bit 31/32, and intersection topology
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n", [9, 10, 10001])
def test_r17_10_gw_misses_last_seed_while_k23_uses_all(n):
    eligible = np.zeros(n, dtype=bool)
    eligible[-1] = True
    draws = np.arange(n // 10, dtype=np.int64)
    audit = ml.compare_gw_seeds(eligible, draws)
    assert audit["budget"] == n // 10
    assert audit["sampled_id"] is None
    np.testing.assert_array_equal(audit["missed_ids"], [n - 1])
    # Production K23 geodesic_from_margin never drops the last seed
    v = np.column_stack((np.arange(n, dtype=float), np.zeros(n), np.zeros(n)))
    v_extra = np.vstack((v, np.column_stack((np.arange(n, dtype=float), np.ones(n), np.zeros(n)))))
    f = np.asarray(
        [[i, i + 1, i + n] for i in range(n - 1)] + [[i + 1, i + 1 + n, i + n] for i in range(n - 1)],
        dtype=np.int64,
    )
    d = cb.geodesic_from_margin(v_extra, f, np.flatnonzero(eligible), cutoff_mm=2.5, method="dijkstra_ks")
    assert d[n - 1] == 0.0
    assert d[2 * n - 1] == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(cb.CrownBottomError):
        cb.geodesic_from_margin(v_extra, f, [], cutoff_mm=2.5, method="dijkstra_ks")


def test_r25_02_inside_cells_word_boundary_signed_zero_and_subnormal():
    f = np.array([[0, 31, 32], [0, 32, 63], [0, 63, 64], [0, 31, 64]], dtype=np.int64)
    s = np.zeros(65, dtype=np.float64)
    s[0] = -1.0
    s[31] = -0.0
    s[32] = +0.0
    s[63] = np.nextafter(0.0, 1.0)
    s[64] = -0.0
    np.testing.assert_array_equal(ml.inside_cell_ids(f, s), [0, 3])
    for bad in (np.nan, np.inf, -np.inf):
        s_bad = s.copy()
        s_bad[63] = bad
        with pytest.raises(ml.MarginLineError):
            ml.inside_cell_ids(f, s_bad)


def test_r25_02_intersection_loop_rejects_degenerate_and_nested_self_cross():
    v = np.array([
        [0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [0.0, 3.0, 0.0],
        [0.5, 0.5, 0.0], [2.0, 0.5, 0.0], [2.0, 2.0, 0.0], [0.5, 2.0, 0.0],
        [1.5, -0.5, 1.0],
    ])
    outer = _edges([0, 1, 2, 3])
    inner = _edges([4, 5, 6, 7])
    assert list(ml.intersection_loop(v, outer, axis=Z)) == [0, 1, 2, 3]
    for bad in (
        np.empty((0, 2), dtype=np.int64),            # empty
        outer[:-1],                                   # open
        np.vstack((outer, [0, 4])),                   # branched
        np.vstack((outer, inner)),                    # multi-component
        _edges([0, 1, 2, 8, 3]),                      # self-crossing in 2D projection
    ):
        with pytest.raises(ml.MarginLineError):
            ml.intersection_loop(v, bad, axis=Z)
