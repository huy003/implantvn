"""Exact print-model dispatch, geometry, and fail-closed regression probes."""
from __future__ import annotations

import os
from pathlib import Path
import shutil

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import _bvh_native, _selfint_native, frames, print_model as pm
from native.ivn_bvh.build_bvh import build_bvh
from native.ivn_selfint.build_selfint import build_selfint


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    out = tmp_path_factory.mktemp("print_native")
    paths = {}
    for name, build in (("IVN_BVH_LIB", build_bvh), ("IVN_SELFINT_LIB", build_selfint)):
        path = os.environ.get(name)
        if path:
            paths[name] = Path(path)
        else:
            if not any(shutil.which(c) for c in ("clang++", "g++", "cl")):
                pytest.skip("Need the C++17 toolchain or prebuilt IVN libraries")
            paths[name] = build(out_dir=out)
    return paths


@pytest.fixture
def native(libraries, monkeypatch):
    for name, path in libraries.items():
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    for name in ("IVN_DISABLE_NATIVE_BVH", "IVN_DISABLE_NATIVE_SELFINT"):
        monkeypatch.delenv(name, raising=False)


def _pose(seed):
    t = np.eye(4)
    if seed:
        t[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        t[:3, 3] = [1000., -1000., 1000.]
    frames.assert_rigid(t)
    return t


def _defects(n):
    # Isolated copies keep the triangle sizes comparable on the cKDTree path.
    tri = np.array([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    v = np.tile(tri, (n, 1))
    v[:, 0] += np.repeat(np.arange(n) * 4., 3)
    f = np.arange(3 * n).reshape(n, 3)
    # Piercing, exact coincident copy, shared-edge coplanar fold, and a
    # shared-edge neighbour without overlap. Each has its own source triangle.
    v[3:6] = [[.5, .5, -1.], [.5, .5, 1.], [1., .5, 1.]]
    v[9:12] = v[6:9]
    f[5, :2] = [13, 12]
    v[17] = v[12] + [.5, .5, 0.]
    f[7, :2] = [19, 18]
    v[23] = v[18] + [0., -1., 0.]
    return v, f


def _hits(v, f):
    count, _, pairs = pm._self_intersections_fast(v, f, check_patch=True, return_pairs=True)
    assert pairs.shape == (count, 2)
    return count, sorted(map(tuple, pairs.tolist()))


@pytest.mark.parametrize("seed", [0, 19, 211])
@pytest.mark.parametrize("n", [8, 600])
def test_patch_parity_and_dispatch(native, monkeypatch, seed, n):
    v, f = _defects(n)
    v = frames.apply(_pose(seed), v)
    calls = []
    detect = _selfint_native.detect_self_intersections

    def record(*args, **kwargs):
        calls.append(kwargs["check_patch"])
        return detect(*args, **kwargs)

    monkeypatch.setattr(_selfint_native, "detect_self_intersections", record)
    ref = _hits(v, f)
    assert calls == [True]
    assert (0, 1) in ref[1] and (2, 3) in ref[1] and (6, 7) not in ref[1]
    if not seed:
        assert ref == (3, [(0, 1), (2, 3), (4, 5)])
    monkeypatch.setenv("IVN_DISABLE_NATIVE_SELFINT", "1")
    assert _hits(v, f) == ref
    if n >= 512:
        monkeypatch.setattr(pm, "_self_intersections_broadphase_ckdtree", lambda *_: None)
        assert _hits(v, f) == ref
    assert calls == [True]


def test_monkeypatch_guard_precedes_native_probe(monkeypatch):
    v, f = _defects(600)
    monkeypatch.setenv("IVN_SELFINT_LIB", "missing")
    witness = np.array([[4, 5]])

    def injected(vertices, faces, *, check_patch, return_pairs):
        assert vertices is v and faces is f
        assert check_patch and return_pairs
        return 1, 0, witness

    monkeypatch.setattr(pm, "self_intersections", injected)
    assert pm._self_intersections_fast(v, f, return_pairs=True)[2] is witness


@pytest.mark.parametrize("seed", [0, 7, 86])
def test_unsigned_distance_analytic_and_centered(native, monkeypatch, seed):
    t = _pose(seed)
    v = frames.apply(t, np.array([[0., 0., 0.], [6., 0., 0.], [0., 6., 0.], [1e6, 0., 0.]]))
    f = np.array([[0, 1, 2]])
    batch = _bvh_native.batch_unsigned_distance
    calls = []

    def record(vertices, faces, queries, **kwargs):
        assert np.max(np.abs(vertices)) < 20 and np.max(np.abs(queries)) < 20
        calls.append(len(queries))
        return batch(vertices, faces, queries, **kwargs)

    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", record)
    for q, exact in (([1., 2., 1.25], 1.25), ([3., -3., 4.], 5.), ([-1., -2., 2.], 3.)):
        pts = frames.apply(t, np.array([q, [0., 0., 9.]]))
        d = pm._min_unsigned_distance_fast(v, f, pts)
        assert abs(d - exact) <= 1e-12
        assert pm._min_unsigned_distance_fast(v, f, pts, max_bound_mm=.25) == .25
        with monkeypatch.context() as off:
            off.setenv("IVN_DISABLE_NATIVE_BVH", "1")
            assert abs(pm._min_unsigned_distance_fast(v, f, pts) - d) <= 1e-12
    assert calls == [2] * 6


@pytest.mark.parametrize("kind", ["missing", "corrupt", "symlink"])
def test_explicit_overrides_fail_closed(tmp_path, monkeypatch, kind):
    v, f = _defects(600)
    path = tmp_path / "invalid"
    if kind == "corrupt":
        path.write_bytes(b"invalid")
    if kind == "symlink":
        target = tmp_path / "target"
        target.write_bytes(b"invalid")
        try:
            path.symlink_to(target)
        except OSError:
            pytest.skip("Symlink creation unavailable")
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    monkeypatch.setenv("IVN_BVH_LIB", str(path))
    monkeypatch.setenv("IVN_SELFINT_LIB", str(path))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_SELFINT", raising=False)
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    with pytest.raises(_selfint_native.SelfIntUnavailableError):
        _hits(v, f)
    with pytest.raises(_bvh_native.BVHUnavailableError):
        pm._min_unsigned_distance_fast(v, f, v[:1])
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "off")
    assert _hits(v, f)[0] == 3
    assert pm._min_unsigned_distance_fast(v, f, v[:1]) == 0.


def test_native_runtime_errors_propagate(native, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("kernel failure")

    v, f = _defects(600)
    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", fail)
    monkeypatch.setattr(_selfint_native, "detect_self_intersections", fail)
    with pytest.raises(RuntimeError, match="kernel failure"):
        _hits(v, f)
    with pytest.raises(RuntimeError, match="kernel failure"):
        pm._min_unsigned_distance_fast(v, f, v[:1])


def _model_and_qc(v, f, planarity=.35):
    model = pm.hollow_print_model(v, f, wall_mm=1.5, base_offset_mm=5.)
    drain = pm.DrainHoleSpec("DRAIN_1", model.drain_center_lps, model.drain_radius_mm,
                             axis_lps=model.build_plate_normal_lps)
    qc = pm.evaluate_hollow_print_readiness(
        model.vertices_lps, model.faces, build_plate_normal_lps=model.build_plate_normal_lps,
        base_plane_point_lps=model.base_plane_point_lps, min_wall_thickness_mm=2.,
        min_base_contact_area_mm2=10., max_base_planarity_tol_mm=planarity,
        drain_holes=(drain,), min_drain_radius_mm=.5, min_mount_edge_margin_mm=.5,
    )
    return model, qc


def test_hollow_readiness_and_failed_wall_preserved(native, monkeypatch):
    v = np.array([[0., 0., 0.], [9., 0., 0.], [9., 8., 0.], [0., 8., 0.]])
    f = np.array([[0, 1, 2], [0, 2, 3]])
    model, qc = _model_and_qc(v, f)
    assert model.topology.is_closed_manifold
    assert (model.topology.euler_characteristic, model.topology.n_components, model.self_intersections) == (2, 1, 0)
    assert model.drain_radius_mm > 0 and abs(model.min_wall_mm - 1.5) < model.spacing_mm
    assert qc.overall_status == "FAIL" and "wall_thickness" in qc.failed_checks
    assert qc.valid_drain_hole_count == 1
    with monkeypatch.context() as off:
        off.setenv("IVN_DISABLE_NATIVE_SELFINT", "1")
        off.setenv("IVN_DISABLE_NATIVE_BVH", "1")
        other, other_qc = _model_and_qc(v, f)
    np.testing.assert_array_equal(model.faces, other.faces)
    np.testing.assert_array_equal(model.vertices_lps, other.vertices_lps)
    assert model.topology == other.topology and model.drain_radius_mm == other.drain_radius_mm
    assert abs(model.min_wall_mm - other.min_wall_mm) <= 1e-12
    assert qc == other_qc
    t = _pose(82)
    moved, moved_qc = _model_and_qc(frames.apply(t, v), f)
    np.testing.assert_array_equal(model.faces, moved.faces)
    np.testing.assert_allclose(frames.apply(t, model.vertices_lps), moved.vertices_lps, atol=1e-10, rtol=0.)
    assert moved_qc.failed_checks == qc.failed_checks
    assert abs(moved.min_wall_mm - model.min_wall_mm) <= 1e-12
    assert abs(moved_qc.measured_min_wall_thickness_mm - qc.measured_min_wall_thickness_mm) <= 1e-12
    assert abs(moved_qc.base_planarity_error_mm - qc.base_planarity_error_mm) <= 1e-12

    # At the exact 0.25 mm slab boundary, SE(3) rounding may change the
    # strict <= result. Do not introduce a tolerance into the decision.
    _, edge = _model_and_qc(frames.apply(t, v), f, planarity=.25)
    assert edge.base_planarity_ok == (edge.base_planarity_error_mm <= .25)
    monkeypatch.setenv("IVN_DISABLE_NATIVE_SELFINT", "1")
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    _, edge_off = _model_and_qc(frames.apply(t, v), f, planarity=.25)
    assert edge_off == edge


def test_directed_boundary_with_repeated_faces_and_unmatched_edges():
    f = np.array([[0, 1, 2], [0, 1, 2], [1, 0, 3], [1, 0, 3]])
    assert np.array_equal(pm._boundary_edges(f, 4), pm._subset_boundary_half_edges(f, 4))
    with pytest.raises(pm.MeshError):
        pm._boundary_edges(f[:3], 4)


def test_axial_slab_multiple_polygon_sizes():
    # Plane x=3, triangles spanning one or both slab endpoints.
    v = np.array([[3., -2., -2.], [3., 2., 0.], [3., -2., 2.], [4., 1., 1.], [4., 0., 2.]])
    f = np.array([[0, 1, 2], [1, 2, 3], [2, 3, 4]])
    n = np.array([0., 0., 1.])
    assert pm._min_axial_slab_radial_clearance(np.zeros(3), n, -.5, .5, v, f) == 3.
    assert pm._min_axial_slab_radial_clearance(np.zeros(3), n, 3., 4., v, f) is None
