"""S3-GEOM-1: clean-room 3D minimum-area DP hole triangulation for non-planar loops in ivn.ios_close.

Covers analytic/synthetic non-planar folded overhang loops, SE(3) +1000 mm translation/rotation
and scale invariance, existing-chord avoidance, exact rim opposition, fail-closed rejection of
true planar self-intersections/collapsed/unpatchable/oversized loops, and read-only real_lower /
real_upper verification when IMPLANTVN_DEMO_BUNDLE_DIR is set.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames, ios_close as ic, mesh_ops as mo
from ivn.mesh_selfint import self_intersections

REPO = Path(__file__).resolve().parents[1]


def _params(**kw) -> ic.IOSCloseParams:
    base = dict(
        max_hole_diameter_mm=30.0,
        base_extrusion_depth_mm=8.0,
        max_base_loops=1,
        max_filled_area_fraction=5.0,
        min_component_faces=0,
        backend="numpy",
        preset_source="test_only",
        check_self_intersections=True,
    )
    base.update(kw)
    return ic.IOSCloseParams(**base)


def _folded_overhang_cup() -> Tuple[np.ndarray, np.ndarray]:
    """Open 3D cup whose single non-planar rim curls over an edge so mean-area projection crosses."""
    rim = np.array(
        [
            [0.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [4.0, 4.0, 0.0],
            [3.0, 4.2, 0.6],
            [4.8, 2.8, 1.4],
            [4.8, 1.2, 1.4],
            [2.2, 0.8, 1.2],
            [0.0, 4.0, 0.0],
        ],
        dtype=np.float64,
    )
    apex = np.array([[2.0, 2.0, -3.0]], dtype=np.float64)
    v = np.vstack([rim, apex])
    m = len(rim)
    ap = m
    # Mesh directed edge (i+1) -> i so boundary_loops returns patch order 0, 1, ..., m-1.
    f = np.array([[i, ap, (i + 1) % m] for i in range(m)], dtype=np.int64)
    return v, f


def _projected_crossings(v: np.ndarray, loop: np.ndarray) -> int:
    pts = v[loop]
    p = pts - pts.mean(axis=0)
    area = np.cross(p, np.roll(p, -1, axis=0)).sum(axis=0)
    normal = area / np.linalg.norm(area)
    xy = p @ np.column_stack(ic._plane_axes(normal))
    return ic._polygon_crossings(xy)


def test_nonplanar_overhang_loop_closes_clean_manifold_and_exact_winding(monkeypatch):
    v, f = _folded_overhang_cup()
    loops = ic.boundary_loops(f, len(v))
    assert len(loops) == 1
    assert _projected_crossings(v, loops[0]) == 2
    assert self_intersections(v, f, check_patch=True)[0] == 0

    calls = []
    orig_dp = ic._min_area_dp_triangulation

    def spy_dp(pts, forb):
        calls.append(len(pts))
        return orig_dp(pts, forb)

    monkeypatch.setattr(ic, "_min_area_dp_triangulation", spy_dp)
    vo, fo, rep = ic.close_open_scan(v, f, params=_params())
    assert calls == [len(loops[0])]
    assert rep.is_closed and rep.n_small_loops_filled == 1 and rep.n_self_intersections_added == 0
    assert len(fo) == len(f) + (len(loops[0]) - 2)
    topo = mo.mesh_topology_report(vo, fo)
    assert topo.is_closed_manifold and topo.is_watertight
    assert topo.n_boundary_edges == 0 and topo.n_nonmanifold_edges == 0
    assert topo.n_pinch_vertices == 0 and topo.n_inconsistent_edges == 0
    assert topo.n_zero_area_faces == 0 and topo.euler_characteristic == 2
    assert topo.signed_volume is not None and topo.signed_volume > 0.0
    assert self_intersections(vo, fo, check_patch=True)[0] == 0


@pytest.mark.parametrize("seed", [0, 7, 42])
def test_nonplanar_dp_se3_translation_rotation_and_scale_invariance(seed: int):
    v0, f0 = _folded_overhang_cup()
    vo_ref, fo_ref, rep_ref = ic.close_open_scan(v0, f0, params=_params())
    ref_area = mo.mesh_topology_report(vo_ref, fo_ref).surface_area

    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = [1000.0, -1000.0, 1000.0]
    frames.assert_rigid(pose)
    vt = v0 @ pose[:3, :3].T + pose[:3, 3]
    vo, fo, rep = ic.close_open_scan(vt, f0, params=_params())
    topo = mo.mesh_topology_report(vo, fo)
    assert topo.is_closed_manifold and topo.n_inconsistent_edges == 0 and topo.n_zero_area_faces == 0
    assert self_intersections(vo, fo, check_patch=True)[0] == 0
    assert rep.signed_volume_mm3 == pytest.approx(rep_ref.signed_volume_mm3, rel=1e-9, abs=1e-9)
    assert topo.surface_area == pytest.approx(ref_area, rel=1e-9, abs=1e-9)
    np.testing.assert_array_equal(fo, fo_ref)

    for scale in (1e-3, 1e2):
        vs = v0 * scale
        vos, fos, _ = ic.close_open_scan(vs, f0, params=_params(max_hole_diameter_mm=30.0 * scale))
        topos = mo.mesh_topology_report(vos, fos)
        assert topos.is_closed_manifold and topos.n_zero_area_faces == 0
        np.testing.assert_array_equal(fos, fo_ref)
        assert topos.surface_area == pytest.approx(ref_area * scale * scale, rel=1e-9)


def test_nonplanar_dp_avoids_existing_forbidden_chord():
    v, f = _folded_overhang_cup()
    loop = ic.boundary_loops(f, len(v))[0]
    # Find the diagonal chosen without extra forbidden edges, then add an exterior flap using that chord.
    forb0 = ic._loop_forbidden_matrix(f, loop, len(v), set())
    tris0 = ic._min_area_dp_triangulation(v[loop], forb0)
    # Pick any interior diagonal (a, b) emitted by tris0.
    diag = None
    for t in tris0.tolist():
        for i0, i1 in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            d = abs(i0 - i1)
            if 1 < d < len(loop) - 1:
                diag = (int(loop[i0]), int(loop[i1]))
                break
        if diag is not None:
            break
    assert diag is not None
    u, w = diag
    forb1 = ic._loop_forbidden_matrix(f, loop, len(v), {(min(u, w), max(u, w))})
    tris1 = ic._min_area_dp_triangulation(v[loop], forb1)
    patch1 = loop[tris1]
    for a, b, c in patch1.tolist():
        for p0, p1 in ((a, b), (b, c), (c, a)):
            assert (min(p0, p1), max(p0, p1)) != (min(u, w), max(u, w))
    combined = np.vstack([f, patch1])
    assert not ic._has_duplicate_directed_edges(combined, len(v))
    topo = mo.mesh_topology_report(v, combined)
    assert topo.is_closed_manifold and topo.n_inconsistent_edges == 0


def test_planar_self_intersecting_and_collapsed_loops_still_fail_closed():
    # Asymmetric planar bowtie: nonzero summed area normal, coplanar crossings.
    bow = np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 0.0], [3.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    apex = np.array([[1.5, 1.0, -2.0]], dtype=np.float64)
    v = np.vstack([bow, apex])
    f = np.array([[i, 4, (i + 1) % 4] for i in range(4)], dtype=np.int64)
    loop = np.array([0, 1, 2, 3], dtype=np.int64)
    for shift in (np.zeros(3), np.array([1000.0, -1000.0, 1000.0])):
        rot = Rotation.random(random_state=11).as_matrix()
        vt = v @ rot.T + shift
        with pytest.raises(ic.IOSCloseError, match="vòng vá tự cắt khi chiếu"):
            ic._fill_small_loops(vt, f, [loop])

    # Symmetric planar bowtie: zero summed area normal.
    sym = np.array([[0.0, 0.0, 0.0], [2.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    vs = np.vstack([sym, np.array([[1.0, 1.0, -2.0]], dtype=np.float64)])
    with pytest.raises(ic.IOSCloseError, match="vòng vá suy biến hoặc tự cắt"):
        ic._fill_small_loops(vs, f, [loop])


def test_forbidden_matrix_orientation_pinch_and_unpatchable_fail_closed():
    v, f = _folded_overhang_cup()
    loop = ic.boundary_loops(f, len(v))[0]

    # Reversed loop direction matches mesh boundary direction -> must fail closed.
    with pytest.raises(ic.IOSCloseError, match="không ngược chiều"):
        ic._loop_forbidden_matrix(f, loop[::-1], len(v), set())

    # Duplicate vertex in loop -> must fail closed.
    dup_loop = loop.copy()
    dup_loop[-1] = dup_loop[0]
    with pytest.raises(ic.IOSCloseError, match="đỉnh lặp"):
        ic._loop_forbidden_matrix(f, dup_loop, len(v), set())

    # Missing opposite edge on mesh -> must fail closed.
    with pytest.raises(ic.IOSCloseError, match="thiếu cạnh biên đối hướng"):
        ic._loop_forbidden_matrix(f[:-1], loop, len(v), set())

    # Forbid every interior chord -> no valid triangulation exists -> must fail closed.
    m = len(loop)
    all_chords = np.ones((m, m), dtype=bool)
    with pytest.raises(ic.IOSCloseError, match="không tìm được tam giác hóa 3D"):
        ic._min_area_dp_triangulation(v[loop], all_chords)


def test_oversized_nonplanar_loop_fails_closed(monkeypatch):
    v, f = _folded_overhang_cup()
    loop = ic.boundary_loops(f, len(v))[0]
    monkeypatch.setattr(ic, "_NONPLANAR_DP_MAX_EDGES", len(loop) - 1)
    with pytest.raises(ic.IOSCloseError, match=r">"):
        ic._fill_small_loops(v, f, [loop])


def test_nonplanar_self_intersecting_patch_still_rejected_when_check_si_enabled():
    # Folded loop with an interior spike piercing directly through the minimal patch.
    v, f = _folded_overhang_cup()
    # Detached sharp tetrahedron piercing straight through patch triangle (0, 6, 7).
    spike = np.array(
        [
            [0.8, 0.8, -1.0],
            [1.3, 0.8, -1.0],
            [0.8, 1.3, -1.0],
            [0.9, 0.9, 2.5],
        ],
        dtype=np.float64,
    )
    v2 = np.vstack([v, spike])
    b = len(v)
    tet = np.array([[b, b + 2, b + 1], [b, b + 1, b + 3], [b, b + 3, b + 2], [b + 1, b + 2, b + 3]], dtype=np.int64)
    f2 = np.vstack([f, tet])
    with pytest.raises(ic.IOSCloseError, match="tự cắt|chồng đồng phẳng"):
        ic.close_open_scan(v2, f2, params=_params(check_self_intersections=True))


def test_fast_planar_path_does_not_invoke_dp(monkeypatch):
    from tests.test_ios_close import c_tube, hemisphere

    def boom(*args, **kwargs):
        raise AssertionError("DP fallback must not run for simple planar loops")

    monkeypatch.setattr(ic, "_min_area_dp_triangulation", boom)
    v_h, f_h = hemisphere()
    _, _, rep_h = ic.close_open_scan(v_h, f_h, params=_params())
    assert rep_h.is_closed and rep_h.n_small_loops_filled == 1

    v_c, f_c = c_tube()
    _, _, rep_c = ic.close_open_scan(v_c, f_c, params=_params(max_hole_diameter_mm=5.0, max_base_loops=2))
    assert rep_c.is_closed and rep_c.n_base_loops_extruded == 2


def test_two_nonplanar_loops_share_vertex_without_duplicate_edges():
    v1, f1 = _folded_overhang_cup()
    # Second identical cup rotated 180 deg around Z so it shares only vertex 0 at origin.
    v2 = v1.copy()
    v2[:, :2] = -v1[:, :2]
    v = np.vstack([v1, v2[1:]])
    f2 = np.where(f1 == 0, 0, f1 + (len(v1) - 1))
    f = np.vstack([f1, f2])
    loops = ic.boundary_loops(f, len(v))
    assert len(loops) == 2
    assert all(_projected_crossings(v, lp) == 2 for lp in loops)
    vf, ff = ic._fill_small_loops(v, f, loops)
    assert not ic._has_duplicate_directed_edges(ff, len(vf))
    assert len(ff) == len(f) + sum(len(lp) - 2 for lp in loops)
    assert self_intersections(vf, ff, check_patch=True)[0] == 0


def _real_bundle_ready() -> bool:
    root = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if not root:
        return False
    return all((Path(root) / k / "manifest.json").is_file() for k in ("real_lower", "real_upper"))


@pytest.mark.skipif(not _real_bundle_ready(), reason="IMPLANTVN_DEMO_BUNDLE_DIR missing real_lower/real_upper")
def test_real_lower_and_real_upper_ios_close_manifold_and_fail_closed_si():
    import time

    spec = importlib.util.spec_from_file_location("bench_a11_18", REPO / "scripts" / "bench_a11_18_real_guide.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)

    class _Args:
        crop_depth = 10.0
        polygon_half_width = 10.0
        big = 0.0
        undercut = "block"
        full_upper = False

    base = ic.load_preset(ic.default_preset_path())
    for key in ("real_lower", "real_upper"):
        c = b.prepare(key, _Args)
        t0 = time.perf_counter()
        v, f, rep = ic.close_open_scan(
            c["V"],
            c["F"],
            params=dataclasses.replace(base, backend="numpy", check_self_intersections=False),
            crop_roi=c["roi"],
        )
        dt = time.perf_counter() - t0
        topo = mo.mesh_topology_report(v, f)
        assert rep.is_closed
        assert topo.is_closed_manifold and topo.is_watertight
        assert topo.n_boundary_edges == 0 and topo.n_nonmanifold_edges == 0
        assert topo.n_pinch_vertices == 0 and topo.n_inconsistent_edges == 0
        assert topo.n_zero_area_faces == 0
        assert topo.signed_volume is not None and topo.signed_volume > 0.0
        print(
            "[S3-GEOM-1] %s close=%.2fs faces=%d small=%d base=%d vol=%.2f chi=%d"
            % (key, dt, len(f), rep.n_small_loops_filled, rep.n_base_loops_extruded, topo.signed_volume, topo.euler_characteristic)
        )
        if key == "real_lower":
            with pytest.raises(ic.IOSCloseError, match="tự cắt|chồng đồng phẳng"):
                ic.close_open_scan(
                    c["V"],
                    c["F"],
                    params=dataclasses.replace(base, backend="numpy", check_self_intersections=True),
                    crop_roi=c["roi"],
                )
