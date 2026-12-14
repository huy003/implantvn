"""AUDIT-V211: independent cross-vendor counterexample probes for team/V2-11 (cc006ac).

Probes all 8 CAD benchmark items in V2-11 plus tracker/default-preservation invariants:
1. R-13-06 (ivn/seg_post.py): brute-force d^2 tie-breaking, empty masks, 1x65537/65537x1,
   ID > uint16 (90000), transpose/rotation/flip non-contiguous views, parabola occlusion,
   and preservation of 3D signed SDF.
2. R14-GUIDE-OPEN-TUBE (ivn/guide_body.py, ivn/guide.py): multi-axis C-tube wall probes,
   disconnected fragments despite connected lips, fail-closed write_guide_body_stl block.
3. R-20-03 (ivn/guide_body.py, ivn/sdf_vtk.py): 0.49h layering vs +w block-out across
   0/1/9/10/20 columns, float32 span <1/==1/>1, tilted axes, and non-equivalence to SDF.
4. R-21-01 (ivn/margin_line.py): HC anti-shrinkage R'=R(1-(1-k)^2) vs Jacobi/Gaussian,
   uncalibrated n=40 counterexample, surface projection, order/roll invariance, no defaults.
5. R-22-01 & R-22-02 (ivn/bite.py, ivn/guide_body.py, ivn/mesh_offset.py, ivn/sdf_vtk.py):
   antagonist cut with gaps/overlaps/cavity/cut-through fail-closed probes; dexel 0.50/0.51
   vs SDF error/memory/support differences across resolutions; Splint defaults kept isolated.
6. R-25-07 (ivn/mesh_decimate.py, ivn/crown_tibase.py): exact pre-Boolean angular bounds
   (cos 0.1/0.2, |dot|<=0.999), cost=T, P>0/K=E copy rule, Euler=2, locked boundary, 0 SI.
7. R31-01 (ivn/canal.py): slot 12/13, 0<t<1, endpoint clipping, 157x64 (4.644e-6 mm),
   batch accumulation drift, Viewer arch endpoint repeat, and unchanged CanalPath defaults.
8. BSR_OSS_EXHAUSTION_TRACKER.json: exact 8 V2-11 IDs, R31-01 source_status == "OPEN".
"""
from __future__ import annotations

import dataclasses
import inspect
import json
import math
from pathlib import Path
import tracemalloc

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.canal import CanalPath
from ivn.crown import _MeshQueryAccel
from ivn.crown_tibase import cylinder_mesh
from ivn.geom.phantom_crown import _build_subdivided_box_mesh
from ivn.geom.phantom_ios import _build_icosphere
from ivn.guide_body import GuideBodyError, write_guide_body_stl
from ivn.margin_line import MarginParams
from ivn.mesh_decimate import MeshDecimateError, _pre_boolean_angles, decimate_quadric
from ivn.mesh_offset import signed_distance_grid, unsigned_distance_to_mesh
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.seg_post import SegPostError, nearest_seed_labels_2d
from scripts.bench_v2_11_cad import boolean_target, cost_passes
from scripts.v2_11_curves import CollapsedLoop, batch_parameters, canal_reference, smooth_loop
from scripts.v2_11_fields import (
    antagonist_cut,
    block_comparison,
    dexel_top,
    insertion_pose,
    layer_schedule,
    top_surface,
    tube_classes,
    tube_probe,
)


def _brute_nearest_2d(mask: np.ndarray, ids: np.ndarray):
    """Independent scalar-loop oracle: min d^2, tie -> min col, then max row."""
    h, w = mask.shape
    seeds = [(r, c, int(ids[r, c])) for r in range(h) for c in range(w) if mask[r, c]]
    if not seeds:
        return None
    out = np.zeros_like(ids)
    d2 = np.zeros((h, w), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            best_key = None
            best_id = 0
            best_d2 = 0
            for r, c, label in seeds:
                dist2 = (y - r) * (y - r) + (x - c) * (x - c)
                # Prefer smaller d2, then smaller column c, then greater row r.
                key = (dist2, c, -r)
                if best_key is None or key < best_key:
                    best_key = key
                    best_id = label
                    best_d2 = dist2
            out[y, x] = best_id
            d2[y, x] = best_d2
    return out, d2


# ---------------------------------------------------------------------------
# 1. R-13-06: nearest_seed_labels_2d vs brute force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (1, 1), (5, 7)])
def test_audit_r13_06_empty_masks_return_none(shape):
    mask = np.zeros(shape, dtype=bool)
    ids = np.arange(mask.size, dtype=np.uint32).reshape(shape) + 90000
    assert nearest_seed_labels_2d(mask, ids) is None


def test_audit_r13_06_tie_breaking_rules_and_parabola_occlusion():
    # 4-corner square tie at (2, 2): all corners have d^2=8.
    # Tie-breaker must choose smallest col (0), then greatest row (4) -> id 30.
    mask = np.zeros((5, 5), dtype=bool)
    ids = np.zeros((5, 5), dtype=np.int64)
    mask[0, 0], ids[0, 0] = True, 10
    mask[0, 4], ids[0, 4] = True, 20
    mask[4, 0], ids[4, 0] = True, 30
    mask[4, 4], ids[4, 4] = True, 40
    got_lbl, got_d2 = nearest_seed_labels_2d(mask, ids)
    exp_lbl, exp_d2 = _brute_nearest_2d(mask, ids)
    np.testing.assert_array_equal(got_lbl, exp_lbl)
    np.testing.assert_array_equal(got_d2, exp_d2)
    assert got_lbl[2, 2] == 30
    assert got_lbl[2, 4] == 40  # vertical tie at col 4 -> greater row 4
    assert got_lbl[0, 2] == 10  # horizontal tie at row 0 -> smaller col 0

    # 3-column occlusion where middle column (col 2, at row 0) is dominated on row 4
    # by col 1 (at row 4) and col 3 (at row 4), AND col 1 beats col 0 at x=0 (delta < 0).
    occ_mask = np.zeros((5, 6), dtype=bool)
    occ_ids = np.arange(100000, 100030, dtype=np.uint32).reshape(5, 6)
    occ_mask[0, 0] = True
    occ_mask[4, 1] = True
    occ_mask[0, 2] = True
    occ_mask[4, 3] = True
    occ_mask[2, 5] = True
    gl, gd = nearest_seed_labels_2d(occ_mask, occ_ids)
    el, ed = _brute_nearest_2d(occ_mask, occ_ids)
    np.testing.assert_array_equal(gl, el)
    np.testing.assert_array_equal(gd, ed)


def test_audit_r13_06_transpose_rotate_flip_and_non_contiguous_views():
    rng = np.random.default_rng(21106)
    base_mask = rng.random((9, 13)) < 0.22
    base_mask[0, 0] = True
    base_ids = rng.integers(70000, 200000, size=(9, 13), dtype=np.uint32)

    transforms = (
        (base_mask, base_ids),
        (base_mask.T, base_ids.T),
        (np.rot90(base_mask, 1), np.rot90(base_ids, 1)),
        (np.rot90(base_mask, 2), np.rot90(base_ids, 2)),
        (np.rot90(base_mask, 3), np.rot90(base_ids, 3)),
        (base_mask[::-1, :], base_ids[::-1, :]),
        (base_mask[:, ::-1], base_ids[:, ::-1]),
        (base_mask[::-1, ::-1].T, base_ids[::-1, ::-1].T),
    )
    for m, i in transforms:
        gl, gd = nearest_seed_labels_2d(m, i)
        el, ed = _brute_nearest_2d(m, i)
        np.testing.assert_array_equal(gl, el)
        np.testing.assert_array_equal(gd, ed)
        assert gl.dtype == i.dtype


def test_audit_r13_06_1x65537_both_ends_and_uint16_overflow():
    for shape in ((1, 65537), (65537, 1)):
        for end_idx in (0, 65536):
            mask = np.zeros(shape, dtype=bool)
            mask.flat[end_idx] = True
            ids = np.full(shape, 90000, dtype=np.uint32)
            labels, d2 = nearest_seed_labels_2d(mask, ids)
            far_idx = 65536 - end_idx
            assert d2.dtype == np.int64
            assert d2.flat[end_idx] == 0
            assert d2.flat[far_idx] == 2**32
            assert labels.flat[far_idx] == 90000

    # Invalid inputs fail closed
    with pytest.raises(SegPostError):
        nearest_seed_labels_2d(np.ones((2, 2), dtype=int), np.ones((2, 2), dtype=np.int32))
    with pytest.raises(SegPostError):
        nearest_seed_labels_2d(np.ones((2, 2), dtype=bool), -np.ones((2, 2), dtype=np.int32))
    with pytest.raises(SegPostError):
        nearest_seed_labels_2d(np.ones((2, 2), dtype=bool), np.ones((2, 3), dtype=np.int32))


# ---------------------------------------------------------------------------
# 2. R14-GUIDE-OPEN-TUBE: C-tube multi-pose, fragment detection, fail-closed
# ---------------------------------------------------------------------------


def test_audit_r14_open_tube_multi_pose_and_fragment_never_certified(tmp_path):
    rng = np.random.default_rng(1401)
    poses_to_check = []
    for idx in range(16):
        rot = Rotation.random(random_state=rng).as_matrix()
        pose = np.eye(4)
        pose[:3, :3] = rot
        pose[:3, 3] = rng.uniform(-50.0, 50.0, 3)
        poses_to_check.append((pose, float(rng.uniform(0.35, 1.4)), 0.25 if idx % 2 == 0 else 0.125))
    # Known tilted SO(3) counterexample where both lips share a 6-connected component
    # while an isolated voxel fragment remains elsewhere on the tube (components=2).
    frag_pose = np.array([
        [-0.22961982996479519, 0.5156195035216388, 0.8254763844441813, 94.58988374152324],
        [0.4144274657025103, 0.8192060976463575, -0.39642306346934675, 63.1166629912081],
        [-0.8806387507703335, 0.25107348957451847, -0.40179284895893935, -52.06440955698599],
        [0.0, 0.0, 0.0, 1.0],
    ])
    poses_to_check.append((frag_pose, 0.8484798345198774, 0.125))

    saw_fragmented = False
    for idx, (pose, half_open, spacing) in enumerate(poses_to_check):
        obs = tube_probe(pose, inner=2.0, outer=3.0, length=4.0, half_open=half_open, spacing=spacing)
        assert obs.rims_connected is True
        assert all(w >= 1.0 - (math.sqrt(3.0) + 0.1) * spacing for w in obs.wall_mm)
        if obs.components > 1:
            saw_fragmented = True
            # Even when both lips are in the same component, whole-volume fragments
            # exist and export MUST still fail closed.
            out_stl = tmp_path / f"frag_{idx}.stl"
            with pytest.raises(GuideBodyError):
                write_guide_body_stl(out_stl, obs)
            assert not out_stl.exists()
    assert saw_fragmented, "Expected fragmented open-tube probe"

    # Exact aperture boundary semantics: |angle| >= half_open -> 1, |angle| < half_open -> 2
    pts = np.array([
        [2.5 * math.cos(0.6), 2.5 * math.sin(0.6), 0.0],
        [2.5 * math.cos(0.599), 2.5 * math.sin(0.599), 0.0],
        [2.5 * math.cos(-0.6), 2.5 * math.sin(-0.6), 0.0],
        [2.0, 0.0, 0.0],
        [3.1, 0.0, 0.0],
    ])
    np.testing.assert_array_equal(tube_classes(pts, np.eye(4), 2.0, 3.0, 4.0, 0.6), [1, 2, 1, 2, 0])


# ---------------------------------------------------------------------------
# 3. R-20-03: 0.49h layering vs +w SDF block-out
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,expected_limit", [(0, None), (1, 1), (9, 1), (10, 1), (20, 2)])
def test_audit_r20_03_columns_and_double_interval_blockout(n, expected_limit):
    h = 0.25
    phi = np.full((20, 1, 12), h)
    phi[:n, :, 2:4] = -h
    phi[:n, :, 7:9] = -h
    res = block_comparison(phi, h, area=4.0)
    if expected_limit is None:
        assert res is None
        return
    schedule, diff, added = res
    assert schedule.columns == n
    assert schedule.count_limit == expected_limit
    assert schedule.step_mm == np.float32(0.49 * h)
    # Gap (k=4,5,6) + trailing shadow (k=9,10,11) = 6 nodes per occupied column.
    assert added == 6 * n
    assert diff == 6 * n


def test_audit_r20_03_span_float32_and_tilted_axis_not_sdf():
    one = np.float32(1.0)
    for span, exp_levels in (
        (np.nextafter(one, np.float32(0.0)), 33),
        (one, 17),
        (np.nextafter(one, np.float32(2.0)), 17),
    ):
        sched = layer_schedule([[0.0, span]] * 15, h=0.25, spacing=0.125, area=0.0)
        assert sched.levels == exp_levels
        assert sched.count_limit == 1

    # Tilted insertion direction: layer count/sampling is NOT equivalent to 3D SDF block-out.
    rot = Rotation.from_euler("xyz", [27.0, -41.0, 15.0], degrees=True).as_matrix()
    pose = np.eye(4)
    pose[:3, :3] = rot
    pose[:3, 3] = (4.0, -7.0, 2.0)
    x, y, z = np.mgrid[-1:1:0.25, -1:1:0.25, -2:2:0.25]
    world = frames.apply(pose, np.column_stack((x.ravel(), y.ravel(), z.ravel())))
    phi = np.linalg.norm(world - (pose[:3, 3] + [0.15, -0.1, 0.05]), axis=1).reshape(x.shape) - 0.65
    sched, diff, added = block_comparison(phi, 0.25, area=1.0)
    assert sched.columns == np.count_nonzero((phi < 0).any(axis=2))
    assert diff > 0 and added > 0


# ---------------------------------------------------------------------------
# 4. R-21-01: HC anti-shrinkage vs Jacobi & Gaussian, MarginParams no defaults
# ---------------------------------------------------------------------------


def test_audit_r21_01_hc_formula_and_uncalibrated_n40_counterexample():
    # Exact analytical transfer R' = R * (1 - (1 - k)^2) for HC vs Jacobi cos^2(pi/n).
    r = 5.0
    for n in (40, 80, 200):
        theta = 2.0 * np.pi * np.arange(n) / n
        ring = r * np.column_stack((np.cos(theta), np.sin(theta), np.zeros(n)))
        delta = np.arange(-5, 6)
        k = float(np.average(np.cos(2.0 * np.pi * delta / n), weights=np.exp(-(delta**2) / 72.0)))
        hc_10 = smooth_loop(ring, method="hc", rounds=10, radius=5, sigma=6.0)
        jac_10 = smooth_loop(ring, method="jacobi", rounds=10)
        gau_10 = smooth_loop(ring, method="gaussian", rounds=10, radius=5, sigma=6.0)
        np.testing.assert_allclose(np.linalg.norm(hc_10, axis=1), r * (1.0 - (1.0 - k) ** 2) ** 10, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(jac_10, axis=1), r * (math.cos(math.pi / n) ** 2) ** 10, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm(gau_10, axis=1), r * (k**10), atol=1e-12)

        # At n=40 with uncalibrated r=5, sigma=6, HC shrinks MORE than Jacobi 1:2:1;
        # at n=80/200 HC shrinks LESS than Jacobi. Proves 10/5/6.0 cannot be a blind default.
        r_hc = float(np.linalg.norm(hc_10[0]))
        r_jac = float(np.linalg.norm(jac_10[0]))
        if n == 40:
            assert r_hc < r_jac
        else:
            assert r_hc > r_jac

    # MarginParams in ivn/margin_line.py must still have zero field defaults.
    for fld in dataclasses.fields(MarginParams):
        assert fld.default is dataclasses.MISSING
        assert fld.default_factory is dataclasses.MISSING


def test_audit_r21_01_surface_projection_symmetry_and_collapse():
    v, f = cylinder_mesh(3.0, 8.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), sides=48)
    p = (v[:48] + v[48:96]) * 0.5
    query = _MeshQueryAccel(v, f)
    kwargs = dict(method="hc", rounds=4, radius=4, sigma=3.0)
    free = smooth_loop(p, **kwargs)
    rolled = smooth_loop(np.roll(p, 7, axis=0), **kwargs)
    np.testing.assert_allclose(rolled, np.roll(free, 7, axis=0), atol=1e-13)
    projected = smooth_loop(p, project=lambda x: query.closest_points_with_tri(x)[1], **kwargs)
    assert unsigned_distance_to_mesh(v, f, free).min() > 0.0
    assert unsigned_distance_to_mesh(v, f, projected).max() < 1e-12
    with pytest.raises(CollapsedLoop):
        smooth_loop(p, **kwargs, project=lambda x: np.vstack([x[0], x[0], x[2:]]))


# ---------------------------------------------------------------------------
# 5. R-22-01 & R-22-02: Antagonist SDF cut & Dexel 0.50/0.51 vs SDF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("h", [0.25, 0.125])
@pytest.mark.parametrize("gap,d,exp_wall,exp_gap", [
    (0.75, 0.35, 2.0, 0.75),
    (0.10, 0.55, 1.55, 0.55),
    (-0.20, 0.40, 1.40, 0.40),
])
def test_audit_r22_01_antagonist_cut_and_fail_closed_counterexamples(h, gap, d, exp_wall, exp_gap):
    def slab(z_range):
        v, f = _build_subdivided_box_mesh((-3.0, 3.0), (-3.0, 3.0), z_range, nx=2, ny=2, nz=2)
        return signed_distance_grid(
            v, f, origin=(-h, -h, -1.1), shape=(3, 3, int(7.0 / h)),
            spacing_mm=h, band_mm=2.0, backend="numpy",
        ).phi

    body = slab((0.0, 2.0))
    opp = slab((2.0 + gap, 4.0 + gap))
    obs = antagonist_cut(body, opp, h, d)
    assert obs.min_wall_mm == pytest.approx(exp_wall, abs=1e-6)
    assert obs.min_gap_mm == pytest.approx(exp_gap, abs=1e-6)
    assert obs.penetrated is False

    # Counterexample 1: complete cut-through (wall <= 0) must fail closed.
    deep_opp = slab((0.2, 3.0))
    with pytest.raises(ValueError):
        antagonist_cut(body, deep_opp, h, 0.5)

    # Counterexample 2: body with an internal gap along ray (split slab) must fail closed.
    split_body = np.minimum(slab((0.0, 0.7)), slab((1.3, 2.0)))
    with pytest.raises(ValueError):
        antagonist_cut(split_body, opp, h, 0.2)


def test_audit_r22_02_dexel_vs_sdf_across_resolutions_and_biases():
    d = 0.43
    sdf_errors = []
    dexel_51_errors = []
    for res, sub in ((3, 1), (5, 2), (9, 3)):
        h = 1.0 / res
        v, f = _build_icosphere(sub)
        v *= 2.0
        grid = signed_distance_grid(
            v, f, origin=(-3.0,) * 3, shape=(6 * res + 1,) * 3,
            spacing_mm=h, band_mm=d + 2.0 * h, backend="numpy",
        )
        phi = grid.phi
        src = top_surface(phi, h)
        sdf_top = top_surface(phi, h, d)
        dex_00 = dexel_top(src, distance=d, res=res, correction=0.0)
        dex_50 = dexel_top(src, distance=d, res=res, correction=0.50)
        dex_51 = dexel_top(src, distance=d, res=res, correction=0.51)

        x, y = np.indices(sdf_top.shape) * h - 3.0
        err_sdf = float(np.ma.abs(np.sqrt(x * x + y * y + (sdf_top - 3.0) ** 2) - (2.0 + d)).max())
        err_51 = float(np.ma.abs(np.sqrt(x * x + y * y + (dex_51 - 3.0) ** 2) - (2.0 + d)).max())
        sdf_errors.append(err_sdf)
        dexel_51_errors.append(err_51)

        # Dexel input is smaller in bytes, but loses accuracy & differs in XY support.
        assert src.data.nbytes + src.mask.nbytes < phi.nbytes
        assert np.count_nonzero(dex_00.mask ^ sdf_top.mask) > 0
        assert np.count_nonzero(dex_51.mask ^ sdf_top.mask) > 0
        if res >= 5:
            assert err_sdf < err_51
            assert float(np.ma.abs(dex_50 - dex_51).max()) > 0.0

    # SDF converges monotonically while dexel plateaus.
    assert sdf_errors[0] > sdf_errors[1] > sdf_errors[2]
    assert dexel_51_errors[2] > 4.0 * sdf_errors[2]

    # Verify height < 0.5 vs >= 0.5 and 0.50 vs 0.51 kernel footprint boundary.
    pt = np.ma.masked_all((7, 7))
    pt[3, 3] = 0.0
    assert dexel_top(pt, distance=0.495, res=1.0, correction=0.51).count() == 1
    assert dexel_top(pt, distance=0.50, res=1.0, correction=0.50).count() == 1
    assert dexel_top(pt, distance=0.50, res=1.0, correction=0.51).count() == 5

    # Memory profile stays bounded and functional under tracemalloc.
    tracemalloc.start()
    try:
        _ = dexel_top(pt, distance=0.50, res=1.0, correction=0.51)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak > 0


# ---------------------------------------------------------------------------
# 6. R-25-07: pre-Boolean decimation bounds & V2-02/V2-08 default preservation
# ---------------------------------------------------------------------------


def test_audit_r25_07_exact_boundaries_cost_target_and_defaults():
    # Default signature of decimate_quadric preserves pre_boolean_min_cosine=None
    sig = inspect.signature(decimate_quadric)
    assert sig.parameters["pre_boolean_min_cosine"].default is None

    for minimum in (0.1, 0.2):
        assert _pre_boolean_angles(minimum, 0.999, minimum) is True
        assert _pre_boolean_angles(minimum, -0.999, minimum) is True
        assert _pre_boolean_angles(math.nextafter(minimum, 0.0), 0.0, minimum) is False
        assert _pre_boolean_angles(1.0, math.nextafter(0.999, 1.0), minimum) is False
        assert _pre_boolean_angles(1.0, -math.nextafter(0.999, 1.0), minimum) is False

    # Cost threshold T_i = 1e-9 * (i + 3)^5: face_cost <= T, edge_cost < T
    for it in (0, 5, 99):
        t = 1e-9 * (it + 3) ** 5
        assert cost_passes(t, math.nextafter(t, 0.0), it) == (True, True)
        assert cost_passes(t, t, it) == (True, False)
        assert cost_passes(math.nextafter(t, math.inf), 0.0, it) == (False, True)

    # P > 0 and K = E triggers copy (True)
    flags = np.zeros((10, 3), dtype=bool)
    flags[:3, 0] = True  # P=3, E=7
    # K = 3 + trunc((1 - 0.43) * 7 + 0.5) = 3 + 4 = 7 == E -> copy=True
    assert boolean_target(flags, 0.43) == (7, True)
    assert boolean_target(flags, 0.5) == (7, True)
    assert boolean_target(flags, 0.8) == (4, False)


@pytest.mark.parametrize("n", [24, 64, 128])
def test_audit_r25_07_collar_decimation_topology_locks_and_zero_selfint(n):
    v, f = cylinder_mesh(3.0, 5.0, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), sides=n)
    lock = np.arange(n)
    base = decimate_quadric(v, f, keep_fraction=0.5, max_error_mm=0.5, preserve_stl=True, protected_vertices=lock)
    for cos_min in (0.1, 0.2):
        out = decimate_quadric(
            v, f, keep_fraction=0.5, max_error_mm=0.5, preserve_stl=True,
            protected_vertices=lock, pre_boolean_min_cosine=cos_min,
        )
        rep = mesh_topology_report(out.vertices, out.faces)
        assert rep.is_closed_manifold
        assert rep.euler_characteristic == 2
        assert rep.n_zero_area_faces == 0
        assert self_intersections(out.vertices, out.faces)[0] == 0
        assert unsigned_distance_to_mesh(out.vertices, out.faces, v[lock]).max() < 1e-12
        if n == 128:
            assert out.n_collapses == 0 and base.n_collapses > 0


# ---------------------------------------------------------------------------
# 7. R31-01: slot 12/13, 0<t<1, 157x64, batch drift, untouched CanalPath
# ---------------------------------------------------------------------------


def test_audit_r31_01_slot12_13_157x64_and_canal_defaults():
    # Main CanalPath defaults remain unchanged: alpha=0.5, end_ghost="linear"
    p_simple = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 5.0, 0.0]])
    cp = CanalPath(points=p_simple, radii_mm=1.5)
    assert cp.alpha == 0.5 and cp.end_ghost == "linear"

    # Analytic 157-segment x 64-step verification
    m = 157
    p = np.zeros((m + 1, 3))
    p[:, 0] = np.arange(m + 1, dtype=float)
    clip = CanalPath.bsr_reproduction(p, np.ones(m + 1)).bsr_sampled_points(64)
    t = np.linspace(0.0, 1.0, m * 64 + 1)
    slot12 = canal_reference(p, t, "slot12")
    delta_157 = float(np.linalg.norm(slot12 - clip, axis=1).max())
    # Exact analytic delta at sample 1: x(157e-4) - x(1/64) where x(u)=2u^2-u^3
    u_clip = 157.0 * 1e-4
    u_slot = 1.0 / 64.0
    expected_delta = (2 * u_clip**2 - u_clip**3) - (2 * u_slot**2 - u_slot**3)
    assert delta_157 == pytest.approx(expected_delta, abs=1e-13)
    assert delta_157 == pytest.approx(4.643554e-6, abs=1e-11)

    # Interior 0 < t < 1 is NOT clipped by slot12/slot13, while t <= 0 and t >= 1 are clipped.
    probe_t = np.array([-0.5, 0.0, 1e-6, 1e-4, 0.5, 0.9999, 1.0 - 1e-6, 1.0, 1.5])
    s12 = canal_reference(p_simple, probe_t, "slot12")
    s13 = canal_reference(p_simple, probe_t, "slot13")
    np.testing.assert_array_equal(s12[0], s12[1])
    np.testing.assert_array_equal(s12[1], s12[3])
    assert not np.array_equal(s12[2], s12[3])  # t=1e-6 != 1e-4
    assert not np.array_equal(s12[5], s12[6])  # t=1-1e-6 != 0.9999
    np.testing.assert_allclose(np.linalg.norm(s13, axis=1), 1.0, atol=1e-12)

    # Batch parameter accumulation starts at 0 and drifts vs exact i/(N-1)
    bt = batch_parameters(m * 64 + 1)
    assert bt[0] == 0.0
    assert abs(bt[-1] - 1.0) > 0.0


# ---------------------------------------------------------------------------
# 8. BSR_OSS_EXHAUSTION_TRACKER.json integrity check
# ---------------------------------------------------------------------------


def test_audit_v211_tracker_records_and_r31_01_open():
    tracker_path = Path(__file__).resolve().parents[1] / "docs" / "research" / "BSR_OSS_EXHAUSTION_TRACKER.json"
    data = json.loads(tracker_path.read_text(encoding="utf-8"))
    gaps = {g["id"]: g for g in data["exhaust_gap_backlog"]["gaps"]}
    expected_ids = {
        "R-13-06",
        "R14-GUIDE-OPEN-TUBE",
        "R-20-03",
        "R-21-01",
        "R-22-01",
        "R-22-02",
        "R-25-07",
        "R31-01",
    }
    assert expected_ids <= set(gaps)
    for gid in expected_ids:
        assert gaps[gid]["evidence_doc"] == "outputs/agent_mailbox/to_claude/V2-11_DONE.md"
        assert gaps[gid]["tests"] == "tests/test_v2_11_cad_algorithms.py"
        assert gaps[gid]["implementation"]
    assert gaps["R31-01"].get("source_status") == "OPEN"
