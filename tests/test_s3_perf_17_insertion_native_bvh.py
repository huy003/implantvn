"""S3-PERF-17. Synthetic unit and differential tests for insertion ray batches."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import gc
import os
from pathlib import Path
import shutil
import types

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import _bvh_native as bvh, frames, insertion as ins
from ivn.guide_body import FootprintSpec
from tests.test_insertion import revolve
from tests.test_mesh_offset import box, icosphere

DOWN = np.array([0., 0., -1.])


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    path = os.environ.get("IVN_BVH_LIB")
    if path:
        bvh.load_bvh_library(lib_path=path)
        return Path(path)
    if not any(shutil.which(name) for name in ("clang++", "g++", "cl")):
        pytest.skip("No C++17 compiler or IVN_BVH_LIB")
    from native.ivn_bvh.build_bvh import build_bvh
    return build_bvh(out_dir=tmp_path_factory.mktemp("insertion_bvh"))


@pytest.fixture
def native(library, monkeypatch):
    monkeypatch.setenv("IVN_BVH_LIB", str(library))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    monkeypatch.delenv("IVN_USE_NATIVE_CPP", raising=False)
    return library


def _same_map(a, b):
    for name in vars(a):
        if name != "backend":
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


def _bulb():
    return revolve([(0, 0), (1, 0), (1, 1), (1, 2), (2, 3), (2, 4), (0, 4)], nseg=16)


def test_batch_build_once_and_exact_center_disk(native, monkeypatch):
    v, f = box((1., 1., 1.))
    builds, batches = [], []
    init = bvh.BVHHandle.__init__
    query = bvh.BVHHandle.batch_ray_first_hit

    def build(self, vc, faces, **kwargs):
        builds.append(vc)
        init(self, vc, faces, **kwargs)

    def trace(self, points, directions, **kwargs):
        batches.append(len(points))
        assert kwargs["n_threads"] == 0
        return query(self, points, directions, **kwargs)

    monkeypatch.setattr(bvh.BVHHandle, "__init__", build)
    monkeypatch.setattr(bvh.BVHHandle, "batch_ray_first_hit", trace)
    m = ins.undercut_scalar_map((v + 1000., f), DOWN, eps=.05)
    assert m.backend == "native_bvh"
    assert len(builds) == 1 and batches == [len(v) + len(f)]
    np.testing.assert_array_equal(builds[0], v)
    assert not m.is_undercut.any()  # eight silhouette vertices
    np.testing.assert_array_equal(m.face_is_undercut, (v[f, 2] == -1.).all(axis=1))
    builds.clear()
    batches.clear()
    um = ins.undercut_scalar_map(_bulb(), DOWN, eps=.01, depth_steps=8, depth_limit_mm=.2)
    assert len(builds) == 1 and len(batches) > 2
    assert um.is_undercut[0] and np.isnan(um.depth_mm[0]) and um.above_limit[0]
    assert np.any((um.depth_mm > 0.) & np.isfinite(um.depth_mm))


@pytest.mark.parametrize("seed", [0, 17, 81])
def test_tilted_se3_scalar_and_area(native, seed):
    v, f = _bulb()
    d = np.array([.23, -.17, -1.])
    pose = np.eye(4)
    pose[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = [1000., -1000., 1000.]
    frames.assert_rigid(pose)
    mesh = (v @ pose[:3, :3].T + pose[:3, 3], f)
    axis = pose[:3, :3] @ d
    region = np.arange(len(f) - 16)
    kw = dict(eps=.018, region_faces=region)
    depth = dict(depth_cap_mm=1.8, depth_steps=9, depth_resolution_mm=.009, depth_limit_mm=.3)
    base = ins.undercut_scalar_map((v, f), d, backend="numpy", **kw, **depth)
    ref = ins.undercut_scalar_map(mesh, axis, backend="numpy", **kw, **depth)
    np.testing.assert_array_equal(ref.is_undercut, base.is_undercut)
    np.testing.assert_array_equal(ref.depth_mm, base.depth_mm)
    assert ref.is_undercut.any() and ref.above_limit.any()
    gate = ins.insertion_direction_check(mesh, axis, jaw="lower", max_undercut_fraction=.2, backend="numpy", **kw)
    for be in (["native_bvh", "vtk"] if ins.vtk_available() else ["native_bvh"]):
        m = ins.undercut_scalar_map(mesh, axis, backend=be, **kw, **depth)
        assert m.backend == be
        _same_map(m, ref)
        c = ins.insertion_direction_check(mesh, axis, jaw="lower", max_undercut_fraction=.2, backend=be, **kw)
        assert c == replace(gate, backend=be)


def test_exact_area_partial_coverage_and_sign(native):
    v, f = box((1., 1., 1.))
    fp = FootprintSpec([(-2., -2.), (2., -2.), (2., 2.), (-2., 2.)], (0., 0., 0.), DOWN, -2., 2.)
    kw = dict(eps=.05, footprint=fp, max_undercut_fraction=.16)
    c = ins.insertion_direction_check((v, f), DOWN, jaw="lower", **kw)
    assert c.backend == "native_bvh" and not c.passed
    assert c.undercut_area_mm2 == pytest.approx(4.)
    assert c.fraction == pytest.approx(1. / 6.)
    assert c == replace(ins.insertion_direction_check((v, f), DOWN, jaw="lower", backend="numpy", **kw),
                        backend="native_bvh")
    kw["max_undercut_fraction"] = 1.
    for jaw in (None, "upper"):
        assert not ins.insertion_direction_check((v, f), DOWN, jaw=jaw, **kw).passed
    tilt = np.array([.37, .15, -1.])
    a = ins.insertion_direction_check((v, f), tilt, jaw="lower", **kw)
    b = ins.insertion_direction_check((v, f), tilt, jaw="lower", backend="numpy", **kw)
    assert a == replace(b, backend="native_bvh")


def test_grazing_epsilon_and_shared_edge_fallback(native, monkeypatch):
    v, f = box((1., 1., 1.))
    occ, _ = ins._make_occluder(v, f, -DOWN, .125, "native_bvh")
    p = np.array([[0., 0., 0.], [.875, 0., 0.], [.87500001, 0., 0.], [1., 0., 0.],
                  [0., 0., .875], [0., 0., .875 - 1.e-8], [0., 0., .875 + 1.e-8]])
    expected = [True, True, False, False, False, True, False]
    np.testing.assert_array_equal(occ.occluded(p), expected)

    def unresolved(points, directions, **kw):
        # Includes an entry with no positive-cosine exit, and misses.
        hits = np.full(len(points), np.inf)
        hits[0] = 1.
        return hits, np.full(len(points), -1, dtype=np.int64)

    monkeypatch.setattr(occ.locator.handle, "batch_ray_first_hit", unresolved)
    np.testing.assert_array_equal(occ.occluded(p), expected)


def test_tiny_triangles_below_native_det_threshold(native):
    v, f = box((1.e-8, 1.e-8, 1.))
    occ, _ = ins._make_occluder(v, f, -DOWN, 1.e-9, "native_bvh")
    p = np.zeros((1, 3))
    assert occ.locator.first_faces(p, -DOWN, 1.e-9)[0] == -1
    assert occ.occluded(p)[0]


@pytest.mark.parametrize("kind", ["missing", "directory", "corrupt", "symlink"])
def test_explicit_bad_library_fails_closed_even_with_default(native, tmp_path, monkeypatch, kind):
    bad = tmp_path / bvh.default_library_filename()
    if kind == "directory":
        bad.mkdir()
    elif kind == "corrupt":
        bad.write_bytes(b"invalid native library")
    elif kind == "symlink":
        try:
            bad.symlink_to(native)
        except OSError:
            pytest.skip("No symlink privilege")
    monkeypatch.setenv("IVN_BVH_LIB", str(bad))
    monkeypatch.setattr(bvh, "candidate_library_paths", lambda: [bad, native])
    mesh = box((1., 1., 1.))
    for be in ("auto", "native_bvh"):
        with pytest.raises(ins.InsertionError, match="IVN_BVH_LIB"):
            ins.undercut_map(mesh, DOWN, .05, backend=be)
        with pytest.raises(ins.InsertionError, match="IVN_BVH_LIB"):
            ins.insertion_direction_check(mesh, DOWN, eps=.05, max_undercut_fraction=.3,
                                          region_faces=np.arange(12), backend=be)
    assert ins.undercut_map(mesh, DOWN, .05, backend="numpy").backend == "numpy"
    if ins.vtk_available():
        assert ins.undercut_map(mesh, DOWN, .05, backend="vtk").backend == "vtk"


@pytest.mark.parametrize("key,val", [("IVN_DISABLE_NATIVE_BVH", "1"), ("IVN_DISABLE_NATIVE_BVH", " ON "),
                                     ("IVN_USE_NATIVE_CPP", "0"), ("IVN_USE_NATIVE_CPP", "False")])
def test_disabled_never_probes_library(monkeypatch, key, val):
    monkeypatch.setenv(key, val)
    monkeypatch.setattr(bvh, "load_bvh_library", lambda **kw: pytest.fail("native probe"))
    assert ins._resolve_backend("auto") == ("vtk" if ins.vtk_available() else "numpy")
    with pytest.raises(ins.InsertionError, match="IVN_DISABLE_NATIVE_BVH"):
        ins._resolve_backend("native_bvh")


def test_unbuilt_and_backend_precedence(native, monkeypatch):
    monkeypatch.setattr(ins, "vtk_available", lambda: True)
    assert ins._resolve_backend("auto") == "native_bvh"
    assert ins._resolve_backend("vtk") == "vtk"
    monkeypatch.delenv("IVN_BVH_LIB")
    monkeypatch.setattr(bvh, "candidate_library_paths", lambda: [])
    assert ins._resolve_backend("auto") == "vtk"
    monkeypatch.setattr(ins, "vtk_available", lambda: False)
    assert ins._resolve_backend("auto") == "numpy"
    for be in ("native_bvh", "vtk"):
        with pytest.raises(ins.InsertionError):
            ins._resolve_backend(be)


def test_query_errors_and_bad_mesh_fail_closed(native, monkeypatch):
    v, f = box((1., 1., 1.))
    for bad in (f[:-1], f[:, ::-1]):
        with pytest.raises(ins.InsertionError):
            ins.undercut_map((v, bad), DOWN, .05)

    def broken(*args, **kwargs):
        raise RuntimeError("native query failed")

    monkeypatch.setattr(bvh.BVHHandle, "batch_ray_first_hit", broken)
    with pytest.raises(ins.InsertionError, match="native query failed"):
        ins.undercut_map((v, f), DOWN, .05)
    with pytest.raises(ins.InsertionError, match="native query failed"):
        ins.insertion_direction_check((v, f), DOWN, eps=.05, max_undercut_fraction=.5,
                                      jaw="lower", region_faces=np.arange(len(f)))


def test_handle_snapshot_concurrent_batches_and_thread_counts(native):
    v, f = icosphere(2., 2)
    rng = np.random.default_rng(904)
    p = rng.uniform(-3., 3., (513, 3))
    d = rng.normal(size=p.shape)
    opts = dict(t_min=.01, reach=10., own_vertex=np.arange(len(p)) % len(v),
                own_face=np.arange(len(p)) % len(f))
    ref = bvh.batch_ray_first_hit(v, f, p, d, n_threads=1, **opts)
    handle = bvh.BVHHandle(v, f, lib_path=native)
    v[:] = 0.
    f[:] = 0

    def run(n):
        return handle.batch_ray_first_hit(p, d, n_threads=n, **opts)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for t, face in pool.map(run, [1, 2, 3, 0] * 3):
            np.testing.assert_array_equal(t, ref[0])
            np.testing.assert_array_equal(face, ref[1])
    with pytest.raises(ValueError):
        handle.batch_ray_first_hit(p, d, t_min=.01, reach=10., own_face=np.full(len(p), 999999))
    with pytest.raises(ValueError):
        handle.batch_ray_first_hit(p, d, t_min=.01, reach=.01)


def test_concave_footprint_clipping_and_search_equivalence(native):
    v, f = icosphere(2., 2)
    angles = np.arange(28) * (2. * np.pi / 28)
    radii = np.tile([2.2, 1.1], 14)
    polygon = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    fp = FootprintSpec(polygon.tolist(), (0., 0., 0.), DOWN, -1.8, 1.95)
    a = ins._clip_region_to_footprint(v, f, fp)
    b = ins._clip_region_to_footprint(v, f, fp, batch_filter=True)
    assert len(a) > 10 and len(a) == len(b)
    for (i, sub_a), (j, sub_b) in zip(a, b):
        assert i == j
        np.testing.assert_array_equal(sub_a, sub_b)
    args = dict(eps=.05, footprint=fp, max_tilt_deg=25., n_rings=1, n_azimuth=3)
    assert ins.search_insertion_direction((v, f), DOWN, backend="native_bvh", **args) == (
        ins.search_insertion_direction((v, f), DOWN, backend="numpy", **args)
    )


def test_concurrent_independent_maps(native):
    mesh = _bulb()
    directions = [np.array([x, .1, -1.]) for x in (-.25, .03, .12, .31)]
    kw = dict(eps=.05, depth_cap_mm=1.4, depth_steps=6, depth_limit_mm=.3)
    refs = [ins.undercut_scalar_map(mesh, d, backend="numpy", **kw) for d in directions]

    def run(i):
        return ins.undercut_scalar_map(mesh, directions[i], **kw)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, m in enumerate(pool.map(run, list(range(4)) * 2)):
            assert m.backend == "native_bvh"
            _same_map(m, refs[i % 4])


@pytest.mark.parametrize("value,face", [(np.nan, -1), (np.inf, 0), (.5, 99), (-1., -1)])
def test_invalid_native_result_raises(native, monkeypatch, value, face):
    def bad_result(self, points, directions, **kwargs):
        return np.full(len(points), value), np.full(len(points), face, dtype=np.int64)

    monkeypatch.setattr(bvh.BVHHandle, "batch_ray_first_hit", bad_result)
    with pytest.raises(ins.InsertionError, match="native_bvh"):
        ins.undercut_scalar_map(_bulb(), DOWN, eps=.01)


def test_bvh_handle_falls_back_to_single_batch_abi_without_ray_create(native, monkeypatch):
    """Older S3-PERF-16 libraries lacking ivn_bvh_ray_create must work identically and tear down cleanly."""
    real_lib = bvh.load_bvh_library(lib_path=native)
    legacy = types.SimpleNamespace(
        ivn_bvh_batch_unsigned_distance=real_lib.ivn_bvh_batch_unsigned_distance,
        ivn_bvh_winding_numbers=real_lib.ivn_bvh_winding_numbers,
        ivn_bvh_batch_ray_first_hit=real_lib.ivn_bvh_batch_ray_first_hit,
    )
    assert not hasattr(legacy, "ivn_bvh_ray_create")
    configured = bvh._configure_library(legacy)
    assert configured is legacy and not hasattr(configured, "ivn_bvh_ray_create")

    incomplete = types.SimpleNamespace(
        ivn_bvh_batch_unsigned_distance=real_lib.ivn_bvh_batch_unsigned_distance,
        ivn_bvh_winding_numbers=real_lib.ivn_bvh_winding_numbers,
        ivn_bvh_batch_ray_first_hit=real_lib.ivn_bvh_batch_ray_first_hit,
        ivn_bvh_ray_create=real_lib.ivn_bvh_ray_create,
    )
    with pytest.raises(bvh.BVHUnavailableError, match="Incomplete reusable ray BVH API"):
        bvh._configure_library(incomplete)

    v, f = icosphere(2., 2)
    rng = np.random.default_rng(12032)
    p = rng.uniform(-3., 3., (257, 3))
    d = rng.normal(size=p.shape)
    opts = dict(
        t_min=.01,
        reach=10.,
        own_vertex=np.arange(len(p)) % len(v),
        own_face=np.arange(len(p)) % len(f),
    )
    ref_t, ref_f = bvh.batch_ray_first_hit(v, f, p, d, n_threads=1, lib_path=native, **opts)

    monkeypatch.setattr(bvh, "load_bvh_library", lambda lib_path=None: configured)
    handle = bvh.BVHHandle(v, f, lib_path=native)
    assert handle._query is real_lib.ivn_bvh_batch_ray_first_hit
    # Mutate caller buffers and collect garbage to confirm private snapshot ownership.
    v[:] = 0.
    f[:] = 0
    gc.collect()

    empty_t, empty_f = handle.batch_ray_first_hit(
        np.empty((0, 3)), np.empty((0, 3)), t_min=.01, reach=10., n_threads=1
    )
    assert empty_t.shape == (0,) and empty_f.shape == (0,)

    def run(nt):
        return handle.batch_ray_first_hit(p, d, n_threads=nt, **opts)

    with ThreadPoolExecutor(max_workers=4) as pool:
        for t, face in pool.map(run, [1, 2, 0] * 3):
            np.testing.assert_array_equal(t, ref_t)
            np.testing.assert_array_equal(face, ref_f)

    with pytest.raises(ValueError):
        handle.batch_ray_first_hit(p, d, t_min=.01, reach=.01)
    with pytest.raises(ValueError):
        handle.batch_ray_first_hit(p, d, t_min=.01, reach=10., own_face=np.full(len(p), 999999))

    del handle
    gc.collect()
