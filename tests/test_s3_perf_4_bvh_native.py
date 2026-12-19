"""Tests, exact equivalence proof, determinism check, and real-case microbenchmark
for S3-PERF-4: zero-dependency C++17 ctypes exact AABB-BVH unsigned distance kernel.
"""
from __future__ import annotations

import ast
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Optional, Tuple

from unittest import mock

import numpy as np
import pytest

from ivn import _bvh_native
from ivn.mesh_offset import closest_point_on_triangles, unsigned_distance_to_mesh

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "native" / "ivn_bvh" / "build_bvh.py"
BVH_SOURCE = REPO_ROOT / "native" / "ivn_bvh" / "ivn_bvh.cpp"
WRAPPER_PATH = REPO_ROOT / "ivn" / "_bvh_native.py"


def _load_build_module():
    spec = importlib.util.spec_from_file_location("ivn_build_bvh", str(BUILD_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


@pytest.fixture(scope="module")
def bvh_lib_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not _has_cxx_compiler():
        pytest.skip("No C++17 compiler available on host")
    build_mod = _load_build_module()
    out_dir = tmp_path_factory.mktemp("ivn_bvh_native")
    lib_path = build_mod.build_bvh(out_dir=out_dir, arch="native")
    assert lib_path.is_file() and lib_path.stat().st_size > 0
    return lib_path


def _random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    d = np.diag(np.sign(np.diag(r)))
    q = q @ d
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    return np.ascontiguousarray(q, dtype=np.float64)


def _closed_box_mesh(half_extents: Tuple[float, float, float] = (3.0, 2.0, 1.5)):
    hx, hy, hz = half_extents
    verts = np.array(
        [
            [-hx, -hy, -hz],
            [+hx, -hy, -hz],
            [+hx, +hy, -hz],
            [-hx, +hy, -hz],
            [-hx, -hy, +hz],
            [+hx, -hy, +hz],
            [+hx, +hy, +hz],
            [-hx, +hy, +hz],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [1, 2, 6], [1, 6, 5],  # +x
            [3, 0, 4], [3, 4, 7],  # -x
        ],
        dtype=np.int64,
    )
    return verts, faces


def _uv_sphere_mesh(radius: float = 4.0, n_lat: int = 24, n_lon: int = 48):
    verts = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        theta = math.pi * i / n_lat
        st, ct = math.sin(theta), math.cos(theta)
        for j in range(n_lon):
            phi = 2.0 * math.pi * j / n_lon
            verts.append([radius * st * math.cos(phi), radius * st * math.sin(phi), radius * ct])
    verts.append([0.0, 0.0, -radius])
    v = np.asarray(verts, dtype=np.float64)
    south = len(v) - 1

    faces = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + jn])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([last + j, south, last + jn])
    return v, np.asarray(faces, dtype=np.int64)


def _brute_unsigned_distance(
    verts: np.ndarray,
    faces: np.ndarray,
    queries: np.ndarray,
    max_dist: float,
) -> np.ndarray:
    a = verts[faces[:, 0]]
    b = verts[faces[:, 1]]
    c = verts[faces[:, 2]]
    out = np.empty(queries.shape[0], dtype=np.float64)
    for i, p in enumerate(queries):
        pp = np.broadcast_to(p, a.shape)
        cp = closest_point_on_triangles(pp, a, b, c)
        d = np.sqrt(np.min(np.sum((pp - cp) ** 2, axis=1)))
        out[i] = min(float(d), max_dist)
    return out


def _find_real_upper_npz() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir) / "real_upper" / "arrays.npz")
    candidates.append(REPO_ROOT / "outputs" / "demo_bundles" / "real_upper" / "arrays.npz")
    candidates.append(
        REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles" / "real_upper" / "arrays.npz"
    )
    for path in candidates:
        if path.is_file():
            return path
    return None


def _crop_mesh_to_target_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    target_faces: int = 90_234,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select a contiguous spatial region of real_upper IOS with ~target_faces triangles."""
    centroids = verts[faces].mean(axis=1)
    # Sort along the primary arch axis (X) to extract a realistic dense multi-tooth patch.
    order = np.argsort(centroids[:, 0], kind="mergesort")
    sel_faces = faces[order[: min(target_faces, faces.shape[0])]]
    used, inv = np.unique(sel_faces, return_inverse=True)
    return (
        np.ascontiguousarray(verts[used], dtype=np.float64),
        np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64),
    )


def test_python39_ast_and_no_bare_except_or_gui_imports() -> None:
    forbidden_roots = {"qt", "PyQt5", "PyQt6", "PySide2", "PySide6", "slicer", "vtk", "scipy"}
    for path in (BUILD_SCRIPT, WRAPPER_PATH, Path(__file__).resolve()):
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {path}:{node.lineno}"
                assert not (
                    len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
                ), f"except: pass found in {path}:{node.lineno}"
            if path == WRAPPER_PATH:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        assert root not in forbidden_roots, f"Forbidden import {alias.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    assert root not in forbidden_roots, f"Forbidden import from {node.module}"


@pytest.mark.skipif(sys.platform != "darwin", reason="Universal lipo build is macOS-specific")
def test_macos_universal_lipo_build(tmp_path: Path) -> None:
    if not (_has_cxx_compiler() and shutil.which("lipo")):
        pytest.skip("clang++ or lipo unavailable")
    build_mod = _load_build_module()
    out_lib = build_mod.build_bvh(out_dir=tmp_path, arch="universal")
    assert out_lib.is_file() and out_lib.stat().st_size > 0
    proc = subprocess.run(
        ["lipo", "-archs", str(out_lib)],
        capture_output=True,
        text=True,
        check=True,
    )
    archs = set(proc.stdout.strip().split())
    assert {"arm64", "x86_64"}.issubset(archs), f"Expected arm64+x86_64, got {archs}"


def test_all_seven_voronoi_regions_exact(bvh_lib_path: Path) -> None:
    verts = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    queries = np.array(
        [
            [-1.0, -1.0, 2.0],  # Vertex A
            [3.0, -1.0, 2.0],   # Vertex B
            [-1.0, 3.0, 2.0],   # Vertex C
            [1.0, -1.5, 2.0],   # Edge AB
            [-1.5, 1.0, 2.0],   # Edge AC
            [2.0, 2.0, 2.0],    # Edge BC
            [0.5, 0.5, 2.0],    # Interior +z
            [0.5, 0.5, -3.5],   # Interior -z
            [0.0, 0.0, 0.0],    # Exactly on vertex A
            [1.0, 0.0, 0.0],    # Exactly on edge AB
            [0.4, 0.4, 0.0],    # Exactly on face
        ],
        dtype=np.float64,
    )
    got = _bvh_native.batch_unsigned_distance(
        verts, faces, queries, max_dist=100.0, lib_path=bvh_lib_path
    )
    ref = unsigned_distance_to_mesh(verts, faces, queries)
    max_err = float(np.max(np.abs(got - ref)))
    assert max_err <= 1e-12, f"Voronoi max_abs_err={max_err}"


def test_equivalence_random_box_sphere_se3_and_clamping(bvh_lib_path: Path) -> None:
    rng = np.random.default_rng(20261219)
    max_errs = {}

    # 1. Random unconnected triangle soup (various scales)
    n_tris = 400
    v_rand = rng.uniform(-15.0, 15.0, size=(n_tris * 3, 3))
    f_rand = np.arange(n_tris * 3, dtype=np.int64).reshape(n_tris, 3)
    q_rand = rng.uniform(-22.0, 22.0, size=(2500, 3))
    for md in (1.5, 5.0, 100.0):
        got = _bvh_native.batch_unsigned_distance(
            v_rand, f_rand, q_rand, max_dist=md, lib_path=bvh_lib_path
        )
        ref = np.minimum(unsigned_distance_to_mesh(v_rand, f_rand, q_rand), md)
        err = float(np.max(np.abs(got - ref)))
        max_errs[f"random_soup_md{md}"] = err
        assert err <= 1e-12, f"random_soup_md{md} max_abs_err={err}"
        assert np.all(got <= md) and np.all(got >= 0.0)

    # 2. Closed box (inside, outside, on-face, on-edge, on-vertex, boundary clamping)
    v_box, f_box = _closed_box_mesh((3.0, 2.0, 1.5))
    q_box = np.vstack(
        [
            rng.uniform(-8.0, 8.0, size=(2000, 3)),
            np.array(
                [
                    [0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0],
                    [3.0, 2.0, 1.5],
                    [3.0, 2.0, 0.0],
                    [5.0, 0.0, 0.0],   # exact distance = 2.0
                    [0.0, 0.0, 3.5],   # exact distance = 2.0
                ],
                dtype=np.float64,
            ),
        ]
    )
    got_box = _bvh_native.batch_unsigned_distance(
        v_box, f_box, q_box, max_dist=2.0, lib_path=bvh_lib_path
    )
    ref_box = np.minimum(unsigned_distance_to_mesh(v_box, f_box, q_box), 2.0)
    err_box = float(np.max(np.abs(got_box - ref_box)))
    max_errs["box_md2"] = err_box
    assert err_box <= 1e-12
    assert got_box[-2] == 2.0 and got_box[-1] == 2.0

    # 3. Sphere + float32 cast check
    v_sph, f_sph = _uv_sphere_mesh(radius=5.0, n_lat=24, n_lon=48)
    q_sph = rng.uniform(-9.0, 9.0, size=(3000, 3))
    got_sph = _bvh_native.batch_unsigned_distance(
        v_sph, f_sph, q_sph, max_dist=4.0, lib_path=bvh_lib_path
    )
    ref_sph = np.minimum(unsigned_distance_to_mesh(v_sph, f_sph, q_sph), 4.0)
    err_sph = float(np.max(np.abs(got_sph - ref_sph)))
    err_sph_f32 = float(np.max(np.abs(got_sph.astype(np.float32) - ref_sph.astype(np.float32))))
    max_errs["sphere_f64"] = err_sph
    max_errs["sphere_f32"] = err_sph_f32
    assert err_sph <= 1e-12
    assert err_sph_f32 <= 3e-7

    # 4. Multiple random SE(3) rigid transforms (rotation + translation)
    for idx in range(4):
        rot = _random_rotation_matrix(rng)
        trans = rng.uniform(-500.0, 500.0, size=(3,))
        v_t = v_sph @ rot.T + trans
        q_t = q_sph @ rot.T + trans
        got_t = _bvh_native.batch_unsigned_distance(
            v_t, f_sph, q_t, max_dist=4.0, lib_path=bvh_lib_path
        )
        ref_t = np.minimum(unsigned_distance_to_mesh(v_t, f_sph, q_t), 4.0)
        err_t = float(np.max(np.abs(got_t - ref_t)))
        err_inv = float(np.max(np.abs(got_t - got_sph)))
        max_errs[f"se3_{idx}"] = err_t
        assert err_t <= 1e-12, f"se3_{idx} vs ref err={err_t}"
        assert err_inv <= 1e-12, f"se3_{idx} invariance err={err_inv}"

    # 5. Extreme max_dist values (tiny underflow & huge overflow safety)
    v_z0 = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f_z0 = np.array([[0, 1, 2]], dtype=np.int64)
    got_sub = _bvh_native.batch_unsigned_distance(
        v_z0, f_z0,
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 5e-101], [0.0, 0.0, 2.0e-100]]),
        max_dist=1e-100,
        lib_path=bvh_lib_path,
    )
    assert np.all(np.isfinite(got_sub))
    assert got_sub[0] == 0.0
    assert abs(got_sub[1] - 5e-101) <= 1e-112
    assert got_sub[2] == 1e-100

    # Underflowing max_dist^2 (< 1e-150): must stay finite, preserve exact tiny distances,
    # and clamp far queries to max_dist
    got_tiny = _bvh_native.batch_unsigned_distance(
        v_z0, f_z0,
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5e-200], [0.0, 0.0, 1e-140], [0.0, 0.0, 2.5]]),
        max_dist=1e-200,
        lib_path=bvh_lib_path,
    )
    assert np.all(np.isfinite(got_tiny))
    assert got_tiny[0] == 0.0
    assert abs(got_tiny[1] - 0.5e-200) <= 1e-212
    assert got_tiny[2] == 1e-200
    assert got_tiny[3] == 1e-200

    got_huge = _bvh_native.batch_unsigned_distance(
        v_box, f_box, q_box[:64], max_dist=1e200, lib_path=bvh_lib_path
    )
    ref_huge = unsigned_distance_to_mesh(v_box, f_box, q_box[:64])
    assert float(np.max(np.abs(got_huge - ref_huge))) <= 1e-12

    # Print exact max_abs_err per case so test output carries the full proof table.
    assert max(v for k, v in max_errs.items() if k != "sphere_f32") <= 1e-12
    print(f"\n[S3-PERF-4] Equivalence max_abs_err summary: {max_errs}")


def test_degenerate_collinear_sliver_and_coincident_triangles(bvh_lib_path: Path) -> None:
    rng = np.random.default_rng(77)
    rot = _random_rotation_matrix(rng)
    shift = np.array([12.3, -7.8, 4.5], dtype=np.float64)

    base_tris = [
        # All three vertices identical (collapsed point)
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        # Two vertices identical (collapsed edge -> line segment)
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
        [[0.0, 2.0, 0.0], [0.0, 5.0, 0.0], [0.0, 5.0, 0.0]],
        [[0.0, 0.0, 3.0], [0.0, 0.0, 6.0], [0.0, 0.0, 3.0]],
        # Strictly collinear
        [[-2.0, 1.0, 0.0], [0.0, 1.0, 0.0], [3.0, 1.0, 0.0]],
        # Near-collinear sliver
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 1e-15, 0.0]],
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [5.0, 1e-12, 0.0]],
        # Normal triangle
        [[0.0, 0.0, 0.0], [2.0, 0.5, 0.0], [0.5, 2.5, 0.2]],
    ]
    # Add 10 coincident identical-centroid triangles (> LEAF_SIZE=4) to exercise forced split.
    for _ in range(10):
        base_tris.append([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0]])

    tri_arr = np.asarray(base_tris, dtype=np.float64)
    tri_rot = tri_arr @ rot.T + shift
    all_tris = np.concatenate([tri_arr, tri_rot], axis=0)
    verts = all_tris.reshape(-1, 3)
    faces = np.arange(verts.shape[0], dtype=np.int64).reshape(-1, 3)

    queries = np.vstack(
        [
            rng.uniform(-5.0, 15.0, size=(600, 3)),
            (rng.uniform(-5.0, 15.0, size=(600, 3)) @ rot.T) + shift,
            verts[::2],
        ]
    )
    for md in (2.5, 100.0):
        d1 = _bvh_native.batch_unsigned_distance(
            verts, faces, queries, max_dist=md, n_threads=1, lib_path=bvh_lib_path
        )
        d4 = _bvh_native.batch_unsigned_distance(
            verts, faces, queries, max_dist=md, n_threads=4, lib_path=bvh_lib_path
        )
        ref = np.minimum(unsigned_distance_to_mesh(verts, faces, queries), md)
        brute = _brute_unsigned_distance(verts, faces, queries[:250], md)

        assert np.all(np.isfinite(d1)) and np.all(np.isfinite(d4))
        assert np.array_equal(d1.view(np.uint64), d4.view(np.uint64))
        err_ref = float(np.max(np.abs(d1 - ref)))
        err_brute = float(np.max(np.abs(d1[:250] - brute)))
        assert err_ref <= 1e-12, f"degenerate vs unsigned_distance_to_mesh err={err_ref}"
        assert err_brute <= 1e-12, f"degenerate vs brute err={err_brute}"


def test_multithread_bitwise_determinism_and_noncontiguous(bvh_lib_path: Path) -> None:
    rng = np.random.default_rng(1234)
    v, f = _uv_sphere_mesh(radius=6.0, n_lat=32, n_lon=64)
    q = rng.uniform(-10.0, 10.0, size=(20_000, 3))

    d1 = _bvh_native.batch_unsigned_distance(v, f, q, max_dist=5.0, n_threads=1, lib_path=bvh_lib_path)
    d2 = _bvh_native.batch_unsigned_distance(v, f, q, max_dist=5.0, n_threads=2, lib_path=bvh_lib_path)
    d4 = _bvh_native.batch_unsigned_distance(v, f, q, max_dist=5.0, n_threads=4, lib_path=bvh_lib_path)
    d0 = _bvh_native.batch_unsigned_distance(v, f, q, max_dist=5.0, n_threads=0, lib_path=bvh_lib_path)

    assert np.array_equal(d1, d2) and np.array_equal(d1.view(np.uint64), d2.view(np.uint64))
    assert np.array_equal(d1, d4) and np.array_equal(d1.view(np.uint64), d4.view(np.uint64))
    assert np.array_equal(d1, d0) and np.array_equal(d1.view(np.uint64), d0.view(np.uint64))

    # Non-contiguous Fortran-order arrays and empty queries
    vf = np.asfortranarray(v, dtype=np.float32)
    ff = np.asfortranarray(f, dtype=np.int32)
    qf = np.asfortranarray(q[::4], dtype=np.float64)
    df = _bvh_native.batch_unsigned_distance(vf, ff, qf, max_dist=5.0, n_threads=2, lib_path=bvh_lib_path)
    ref_f = np.minimum(unsigned_distance_to_mesh(vf, ff, qf), 5.0)
    assert float(np.max(np.abs(df - ref_f))) <= 1e-12

    empty = _bvh_native.batch_unsigned_distance(
        v, f, np.empty((0, 3), dtype=np.float64), max_dist=5.0, lib_path=bvh_lib_path
    )
    assert empty.shape == (0,) and empty.dtype == np.float64


def test_adversarial_fail_closed_python_and_c_abi(bvh_lib_path: Path, tmp_path: Path) -> None:
    v, f = _closed_box_mesh()
    q = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)

    # Missing library fails closed with BVHUnavailableError
    missing = tmp_path / "does_not_exist.dylib"
    assert not _bvh_native.bvh_available(lib_path=missing)
    with pytest.raises(_bvh_native.BVHUnavailableError):
        _bvh_native.load_bvh_library(lib_path=missing)
    assert _bvh_native.bvh_available(lib_path=bvh_lib_path)

    # Non-finite vertices / queries / max_dist
    for bad in (np.nan, np.inf, -np.inf):
        vb = v.copy()
        vb[0, 0] = bad
        with pytest.raises(ValueError):
            _bvh_native.batch_unsigned_distance(vb, f, q, max_dist=5.0, lib_path=bvh_lib_path)
        qb = q.copy()
        qb[1, 2] = bad
        with pytest.raises(ValueError):
            _bvh_native.batch_unsigned_distance(v, f, qb, max_dist=5.0, lib_path=bvh_lib_path)
        with pytest.raises(ValueError):
            _bvh_native.batch_unsigned_distance(v, f, q, max_dist=bad, lib_path=bvh_lib_path)

    # Invalid max_dist / n_threads / shapes / dtypes / face indices
    for bad_md in (0.0, -1.0, True, "5.0"):
        with pytest.raises(ValueError):
            _bvh_native.batch_unsigned_distance(v, f, q, max_dist=bad_md, lib_path=bvh_lib_path)
    for bad_nt in (-1, True, 1.5):
        with pytest.raises(ValueError):
            _bvh_native.batch_unsigned_distance(v, f, q, max_dist=5.0, n_threads=bad_nt, lib_path=bvh_lib_path)

    for bad_f in (
        np.array([[-1, 0, 1]], dtype=np.int64),
        np.array([[0, 1, len(v)]], dtype=np.int64),
        np.array([[0, 1, (1 << 63)]], dtype=np.uint64),
        np.array([[0.0, 1.0, 2.0]], dtype=np.float64),
        np.array([[True, False, True]], dtype=bool),
        np.empty((0, 3), dtype=np.int64),
        np.array([[0, 1]], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            _bvh_native.batch_unsigned_distance(v, bad_f, q, max_dist=5.0, lib_path=bvh_lib_path)

    with pytest.raises(ValueError):
        _bvh_native.batch_unsigned_distance(np.empty((0, 3)), f, q, max_dist=5.0, lib_path=bvh_lib_path)
    with pytest.raises(ValueError):
        _bvh_native.batch_unsigned_distance(v[:, :2], f, q, max_dist=5.0, lib_path=bvh_lib_path)
    with pytest.raises(ValueError):
        _bvh_native.batch_unsigned_distance(v, f, q[:, :2], max_dist=5.0, lib_path=bvh_lib_path)

    # Direct C ABI fail-closed verification (bypassing Python validation)
    lib = _bvh_native.load_bvh_library(lib_path=bvh_lib_path)
    fn = lib.ivn_bvh_batch_unsigned_distance
    dbl_ptr = ctypes.POINTER(ctypes.c_double)
    i64_ptr = ctypes.POINTER(ctypes.c_int64)
    sentinel = -999.0
    out = np.full(q.shape[0], sentinel, dtype=np.float64)

    vb = v.copy()
    vb[0, 1] = np.nan
    assert fn(vb.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), 1) != 0
    assert np.all(out == sentinel)

    qb = q.copy()
    qb[0, 0] = np.inf
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f),
              qb.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), 1) != 0
    assert np.all(out == sentinel)

    fb = f.copy()
    fb[0, 2] = len(v)
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), fb.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), 1) != 0
    assert np.all(out == sentinel)

    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), -1.0, out.ctypes.data_as(dbl_ptr), 1) != 0
    assert fn(None, len(v), f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), 1) != 0
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), -2) != 0
    assert fn(v.ctypes.data_as(dbl_ptr), 0, f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), 1) == 2
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), 0,
              q.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), 1) == 2
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), -1, 5.0, out.ctypes.data_as(dbl_ptr), 1) == 2
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f),
              None, 0, 5.0, None, 1) == 0
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), 0.0, out.ctypes.data_as(dbl_ptr), 1) == 3
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), float("nan"), out.ctypes.data_as(dbl_ptr), 1) == 3
    assert fn(v.ctypes.data_as(dbl_ptr), len(v), f.ctypes.data_as(i64_ptr), (1 << 30) + 1,
              q.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), 1) == 7
    assert fn(v.ctypes.data_as(dbl_ptr), (1 << 63) - 1, f.ctypes.data_as(i64_ptr), len(f),
              q.ctypes.data_as(dbl_ptr), len(q), 5.0, out.ctypes.data_as(dbl_ptr), 1) == 7

    # Huge Python integer max_dist must fail closed with ValueError (not OverflowError)
    with pytest.raises(ValueError):
        _bvh_native.batch_unsigned_distance(v, f, q, max_dist=10**400, lib_path=bvh_lib_path)

    # Empty/whitespace/NUL paths must fail closed with BVHUnavailableError
    for bad_path in ("", "   ", f"{bvh_lib_path}\x00evil"):
        with pytest.raises(_bvh_native.BVHUnavailableError):
            _bvh_native.load_bvh_library(lib_path=bad_path)


def test_symlink_rejection_and_env_loading(
    bvh_lib_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = tmp_path / "symlink_bvh.dylib"
    link.symlink_to(bvh_lib_path)
    dangling = tmp_path / "dangling_bvh.dylib"
    dangling.symlink_to(tmp_path / "missing_target.dylib")

    # Explicit lib_path rejects live and dangling symlinks
    for target in (link, dangling):
        assert not _bvh_native.bvh_available(lib_path=target)
        with pytest.raises(_bvh_native.BVHUnavailableError, match="symlink"):
            _bvh_native.load_bvh_library(lib_path=target)

    # IVN_BVH_LIB rejects symlinks fail-closed even without explicit lib_path
    monkeypatch.setenv("IVN_BVH_LIB", str(link))
    with pytest.raises(_bvh_native.BVHUnavailableError, match="symlink"):
        _bvh_native.load_bvh_library()

    # Non-symlink IVN_BVH_LIB loads cleanly
    monkeypatch.setenv("IVN_BVH_LIB", str(bvh_lib_path))
    lib = _bvh_native.load_bvh_library()
    assert lib is not None

    # build_bvh refuses to overwrite through a symlink out_path
    build_mod = _load_build_module()
    with pytest.raises(build_mod.BVHBuildError, match="symlink"):
        build_mod.build_bvh(out_path=link)


def test_extreme_scales_sliver_cancellation_and_unaligned(bvh_lib_path: Path) -> None:
    f1 = np.array([[0, 1, 2]], dtype=np.int64)
    dbl_max = float(np.finfo(np.float64).max)
    dbl_denorm = float(np.nextafter(0.0, 1.0))

    # Huge triangle (quartic normal overflow in unscaled arithmetic)
    v_huge = np.array([[0.0, 0.0, 0.0], [1e100, 0.0, 0.0], [0.0, 1e100, 0.0]], dtype=np.float64)
    got_huge_tri = _bvh_native.batch_unsigned_distance(
        v_huge, f1, np.array([[1e99, 1e99, 5.0]]), max_dist=10.0, lib_path=bvh_lib_path
    )
    assert abs(got_huge_tri[0] - 5.0) <= 1e-12

    # Opposite-sign near-DBL_MAX vertices (subtraction overflow risk)
    v_opp = np.array([[-1e307, 0.0, 0.0], [1e307, 0.0, 0.0], [0.0, 1e307, 0.0]], dtype=np.float64)
    got_opp = _bvh_native.batch_unsigned_distance(
        v_opp, f1, np.array([[0.0, 0.0, 5.0], [0.0, 0.5e307, 1e306]]),
        max_dist=1e308, lib_path=bvh_lib_path,
    )
    assert abs(got_opp[0] - 5.0) <= 1e-12
    assert abs(got_opp[1] - 1e306) <= 1e294

    # DBL_MAX centroid overflow with 20 identical faces (must terminate cleanly)
    v_hi = np.array([[dbl_max, 0.0, 0.0], [dbl_max, 1.0, 0.0], [dbl_max, 0.0, 1.0]], dtype=np.float64)
    f20 = np.tile([[0, 1, 2]], (20, 1)).astype(np.int64)
    got_hi = _bvh_native.batch_unsigned_distance(
        v_hi, f20, np.array([[dbl_max, 0.2, 0.2]]), max_dist=10.0, lib_path=bvh_lib_path
    )
    assert got_hi[0] == 0.0

    # Degenerate segment at edge=1e155
    v_seg = np.array([[0.0, 0.0, 0.0], [1e155, 0.0, 0.0], [1e155, 0.0, 0.0]], dtype=np.float64)
    got_seg = _bvh_native.batch_unsigned_distance(
        v_seg, f1, np.array([[0.5e155, 0.0, 1.0]]), max_dist=10.0, lib_path=bvh_lib_path
    )
    assert abs(got_seg[0] - 1.0) <= 1e-12

    # Tiny (1e-100), subnormal (1e-310), and denorm_min triangles
    for scale in (1e-100, 1e-310):
        v_tiny = np.array([[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0]], dtype=np.float64)
        q_tiny = np.array([[0.25 * scale, 0.25 * scale, 0.5 * scale]], dtype=np.float64)
        got_t = _bvh_native.batch_unsigned_distance(
            v_tiny, f1, q_tiny, max_dist=10.0 * scale, lib_path=bvh_lib_path
        )
        assert abs(got_t[0] - 0.5 * scale) <= 1e-12 * scale

    v_den = np.array(
        [[0.0, 0.0, 0.0], [100.0 * dbl_denorm, 0.0, 0.0], [0.0, 100.0 * dbl_denorm, 0.0]],
        dtype=np.float64,
    )
    q_den = np.array([[20.0 * dbl_denorm, 20.0 * dbl_denorm, 50.0 * dbl_denorm]], dtype=np.float64)
    got_den = _bvh_native.batch_unsigned_distance(
        v_den, f1, q_den, max_dist=1000.0 * dbl_denorm, lib_path=bvh_lib_path
    )
    assert abs(got_den[0] - 50.0 * dbl_denorm) <= 2.0 * dbl_denorm

    # Mixed scale (tiny triangle at origin + normal triangle at 10 mm)
    v_mix = np.array(
        [
            [0.0, 0.0, 0.0], [1e-100, 0.0, 0.0], [0.0, 1e-100, 0.0],
            [10.0, 10.0, 10.0], [11.0, 10.0, 10.0], [10.0, 11.0, 10.0],
        ],
        dtype=np.float64,
    )
    f_mix = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    got_mix = _bvh_native.batch_unsigned_distance(
        v_mix, f_mix, np.array([[0.25e-100, 0.25e-100, 0.5e-100]]),
        max_dist=1.0, lib_path=bvh_lib_path,
    )
    assert abs(got_mix[0] - 0.5e-100) <= 1e-112

    # Safe-path multi-threaded bitwise determinism (tiny and huge max_dist)
    v_u = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    q_u_tiny = np.column_stack([
        np.zeros(4500, dtype=np.float64),
        np.zeros(4500, dtype=np.float64),
        np.linspace(0.0, 2e-180, 4500),
    ])
    t1 = _bvh_native.batch_unsigned_distance(v_u, f1, q_u_tiny, max_dist=1e-180, n_threads=1, lib_path=bvh_lib_path)
    t4 = _bvh_native.batch_unsigned_distance(v_u, f1, q_u_tiny, max_dist=1e-180, n_threads=4, lib_path=bvh_lib_path)
    assert np.array_equal(t1.view(np.uint64), t4.view(np.uint64))
    assert float(np.max(np.abs(t1 - np.minimum(q_u_tiny[:, 2], 1e-180)))) <= 1e-192

    got_hmd = _bvh_native.batch_unsigned_distance(
        v_u, f1, np.array([[0.0, 0.0, 1e180]]), max_dist=1e200, lib_path=bvh_lib_path
    )
    assert abs(got_hmd[0] - 1e180) <= 1e168

    # Rotated near-collinear sliver exterior cancellation check (200 SE(3) poses)
    rng = np.random.default_rng(999)
    tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1e-13, 0.0]], dtype=np.float64)
    pts = np.array(
        [[0.5, -1e-6, 0.0], [0.5, -1e-7, 0.0], [0.5, -1e-8, 0.0],
         [0.5, -1e-5, 0.0], [0.5, -1e-4, 0.0], [0.25, 1e-4, 0.0]],
        dtype=np.float64,
    )
    true_d = np.array([1e-6, 1e-7, 1e-8, 1e-5, 1e-4, 1e-4], dtype=np.float64)
    worst = 0.0
    for _ in range(200):
        rot = _random_rotation_matrix(rng)
        shift = rng.uniform(-10.0, 10.0, size=(3,))
        got_s = _bvh_native.batch_unsigned_distance(
            tri @ rot.T + shift, f1, pts @ rot.T + shift, max_dist=10.0, lib_path=bvh_lib_path
        )
        worst = max(worst, float(np.max(np.abs(got_s - true_d))))
    assert worst <= 1e-12, f"Rotated sliver cancellation worst_err={worst}"

    # 1000 identical centroids + extreme n_threads clamped safely
    f1000 = np.tile([[0, 1, 2]], (1000, 1)).astype(np.int64)
    q_many = np.column_stack([
        np.full(5000, 0.2), np.full(5000, 0.2), np.linspace(0.0, 5.0, 5000)
    ])
    d_one = _bvh_native.batch_unsigned_distance(v_u, f1000, q_many, max_dist=10.0, n_threads=1, lib_path=bvh_lib_path)
    d_hi = _bvh_native.batch_unsigned_distance(v_u, f1000, q_many, max_dist=10.0, n_threads=100000, lib_path=bvh_lib_path)
    assert np.array_equal(d_one.view(np.uint64), d_hi.view(np.uint64))

    # Unaligned C-contiguous buffers must be copied safely before C++ dereference
    def _unaligned(arr: np.ndarray) -> np.ndarray:
        raw = np.zeros(arr.nbytes + 1, dtype=np.uint8)
        view = np.frombuffer(raw[1:], dtype=arr.dtype).reshape(arr.shape)
        view[...] = arr
        assert not view.flags.aligned and view.flags.c_contiguous
        return view

    got_un = _bvh_native.batch_unsigned_distance(
        _unaligned(v_u), _unaligned(f1), _unaligned(np.array([[0.0, 0.0, 2.0]], dtype=np.float64)),
        max_dist=10.0, lib_path=bvh_lib_path,
    )
    assert abs(got_un[0] - 2.0) <= 1e-12


def test_windows_build_command_flags_and_strict_compile(tmp_path: Path) -> None:
    build_mod = _load_build_module()
    src = BVH_SOURCE
    out = tmp_path / "ivn_bvh.dll"

    # MSVC cl.exe command flags
    captured = []
    with mock.patch.object(build_mod.shutil, "which", side_effect=lambda c: "cl.exe" if c == "cl" else None), \
         mock.patch.object(build_mod, "_run_cmd", side_effect=lambda cmd, cwd=None: captured.append(list(cmd))):
        build_mod._build_windows(src, out, "x86_64")
    msvc_cmd = captured[0]
    for flag in ("/std:c++17", "/permissive-", "/MT", "/W4", "/LD", "/link"):
        assert flag in msvc_cmd, f"Missing MSVC flag {flag} in {msvc_cmd}"
    assert any(a.startswith("/IMPLIB:") for a in msvc_cmd)

    # MinGW g++ command flags
    captured.clear()
    with mock.patch.object(build_mod.shutil, "which", side_effect=lambda c: "g++" if c == "g++" else None), \
         mock.patch.object(build_mod, "_probe_target_machine", return_value="x86_64-w64-mingw32"), \
         mock.patch.object(build_mod, "_run_cmd", side_effect=lambda cmd, cwd=None: captured.append(list(cmd))):
        build_mod._build_windows(src, out, "native")
    mingw_cmd = captured[0]
    for flag in ("-std=c++17", "-pthread", "-static", "-static-libgcc", "-static-libstdc++", "-Wpedantic"):
        assert flag in mingw_cmd, f"Missing MinGW flag {flag} in {mingw_cmd}"

    # Windows clang++ targeting MSVC must NOT pass GCC-only static-libgcc flags
    captured.clear()
    with mock.patch.object(build_mod.shutil, "which", side_effect=lambda c: "clang++" if c == "clang++" else None), \
         mock.patch.object(build_mod, "_probe_target_machine", return_value="x86_64-pc-windows-msvc"), \
         mock.patch.object(build_mod, "_run_cmd", side_effect=lambda cmd, cwd=None: captured.append(list(cmd))):
        build_mod._build_windows(src, out, "x86_64")
    cm_cmd = captured[0]
    assert "-static-libgcc" not in cm_cmd and "-static-libstdc++" not in cm_cmd
    assert any(a.startswith("-Wl,/IMPLIB:") for a in cm_cmd)

    # Strict warning-free C++17 compile on host (POSIX)
    if sys.platform != "win32" and _has_cxx_compiler():
        cxx = shutil.which("clang++") or shutil.which("g++")
        assert cxx is not None
        strict_out = tmp_path / _bvh_native.default_library_filename()
        cmd = [
            cxx, "-std=c++17", "-O3", "-DNDEBUG", "-fPIC",
            "-dynamiclib" if sys.platform == "darwin" else "-shared",
            "-fvisibility=hidden",
            "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Wsign-conversion",
            "-Wshadow", "-Wundef", "-Wcast-align", "-Wfloat-equal", "-Werror",
            str(src), "-o", str(strict_out),
        ]
        if sys.platform != "darwin":
            cmd.append("-pthread")
        subprocess.run(cmd, check=True, capture_output=True, text=True, encoding="utf-8", errors="replace")
        assert strict_out.is_file() and strict_out.stat().st_size > 0


def test_real_upper_500k_query_microbenchmark(bvh_lib_path: Path) -> None:
    npz_path = _find_real_upper_npz()
    if npz_path is None:
        pytest.skip("real_upper demo bundle not available on host")
    data = np.load(str(npz_path))
    v_full = np.ascontiguousarray(data["mesh1_vertices"], dtype=np.float64)
    f_full = np.ascontiguousarray(data["mesh1_faces"], dtype=np.int64)
    v_90k, f_90k = _crop_mesh_to_target_faces(v_full, f_full, target_faces=90_234)

    # 500,000 deterministic grid-like queries spanning the mesh bbox + 4 mm margin
    lo = v_90k.min(axis=0) - 4.0
    hi = v_90k.max(axis=0) + 4.0
    nx, ny, nz = 100, 100, 50
    gx = np.linspace(lo[0], hi[0], nx)
    gy = np.linspace(lo[1], hi[1], ny)
    gz = np.linspace(lo[2], hi[2], nz)
    queries = np.ascontiguousarray(
        np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3),
        dtype=np.float64,
    )
    assert queries.shape == (500_000, 3)

    # Warmup
    _ = _bvh_native.batch_unsigned_distance(
        v_90k, f_90k, queries[:1024], max_dist=5.0, n_threads=0, lib_path=bvh_lib_path
    )

    t0 = time.perf_counter()
    d_1t = _bvh_native.batch_unsigned_distance(
        v_90k, f_90k, queries, max_dist=5.0, n_threads=1, lib_path=bvh_lib_path
    )
    ms_1t = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    d_mt = _bvh_native.batch_unsigned_distance(
        v_90k, f_90k, queries, max_dist=5.0, n_threads=0, lib_path=bvh_lib_path
    )
    ms_mt = (time.perf_counter() - t1) * 1000.0

    assert np.array_equal(d_1t.view(np.uint64), d_mt.view(np.uint64))

    # Spot-check 500 deterministic queries vs Python/NumPy exact reference
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(queries.shape[0], size=500, replace=False)
    ref = np.minimum(unsigned_distance_to_mesh(v_90k, f_90k, queries[sample_idx]), 5.0)
    spot_err = float(np.max(np.abs(d_mt[sample_idx] - ref)))
    assert spot_err <= 1e-12, f"real_upper spot_err={spot_err}"

    us_1t = ms_1t * 1000.0 / queries.shape[0]
    us_mt = ms_mt * 1000.0 / queries.shape[0]
    vtk_baseline_ms = 5131.3
    print(
        f"\n[S3-PERF-4 BENCH] real_upper ROI (V={len(v_90k)}, F={len(f_90k)}) x 500,000 queries (max_dist=5.0):\n"
        f"  1-thread : {ms_1t:7.1f} ms ({us_1t:.3f} us/query) | vs VTK 5131.3 ms = {vtk_baseline_ms / ms_1t:.1f}x\n"
        f"  auto-MT  : {ms_mt:7.1f} ms ({us_mt:.3f} us/query) | vs VTK 5131.3 ms = {vtk_baseline_ms / ms_mt:.1f}x\n"
        f"  spot_err : {spot_err:.3e} mm (500 queries vs unsigned_distance_to_mesh)"
    )


def _exact_fraction_point_tri_distance(
    p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> float:
    """Exact rational Euclidean distance from point p to closed triangle (a, b, c)."""
    from fractions import Fraction

    def to_frac(vec: np.ndarray) -> Tuple[Fraction, Fraction, Fraction]:
        return (Fraction(float(vec[0])), Fraction(float(vec[1])), Fraction(float(vec[2])))

    def sub(
        u: Tuple[Fraction, Fraction, Fraction],
        v: Tuple[Fraction, Fraction, Fraction],
    ) -> Tuple[Fraction, Fraction, Fraction]:
        return (u[0] - v[0], u[1] - v[1], u[2] - v[2])

    def dot(
        u: Tuple[Fraction, Fraction, Fraction],
        v: Tuple[Fraction, Fraction, Fraction],
    ) -> Fraction:
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def cross(
        u: Tuple[Fraction, Fraction, Fraction],
        v: Tuple[Fraction, Fraction, Fraction],
    ) -> Tuple[Fraction, Fraction, Fraction]:
        return (
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        )

    pf, af, bf, cf = to_frac(p), to_frac(a), to_frac(b), to_frac(c)
    ab, ac, bc = sub(bf, af), sub(cf, af), sub(cf, bf)
    ap, bp, cp = sub(pf, af), sub(pf, bf), sub(pf, cf)
    n = cross(ab, ac)
    n2 = dot(n, n)
    if n2 > 0:
        c0 = dot(cross(ab, ap), n)
        c1 = dot(cross(bc, bp), n)
        c2 = dot(cross(sub(af, cf), cp), n)
        if c0 >= 0 and c1 >= 0 and c2 >= 0:
            dp = dot(ap, n)
            d2 = (dp * dp) / n2
            return 0.0 if d2 == 0 else math.sqrt(float(d2))

    best: Optional[Fraction] = None
    for s, e in ((af, bf), (bf, cf), (cf, af)):
        se = sub(e, s)
        sp = sub(pf, s)
        l2 = dot(se, se)
        if l2 == 0:
            d2 = dot(sp, sp)
        else:
            t = dot(sp, se) / l2
            if t < 0:
                t = Fraction(0)
            elif t > 1:
                t = Fraction(1)
            r = (sp[0] - se[0] * t, sp[1] - se[1] * t, sp[2] - se[2] * t)
            d2 = dot(r, r)
        if best is None or d2 < best:
            best = d2
    assert best is not None
    return 0.0 if best == 0 else math.sqrt(float(best))


def test_codex_sliver_counterexample_and_extreme_aspect_se3(bvh_lib_path: Path) -> None:
    # 1. Exact Codex arm64 counterexample with 63 distant faces & 63 distant points
    #    (hits the native BVH dispatch threshold).
    a = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    b = np.array([17, 11, 12], dtype=np.float64) * 0.1
    c = b / 2.0 + np.array([1.0, -2.0, 1.0], dtype=np.float64) * (2.0 ** -44)
    p = (b + c) / 4.0

    dist_base = np.column_stack(
        [1000.0 + np.arange(63, dtype=np.float64), np.full(63, 1000.0), np.full(63, 1000.0)]
    )
    v_all = np.vstack([a, b, c, dist_base, dist_base + [0.1, 0.0, 0.0], dist_base + [0.0, 0.1, 0.0]])
    f_all = np.vstack(
        [[0, 1, 2], np.column_stack([3 + np.arange(63), 66 + np.arange(63), 129 + np.arange(63)])]
    ).astype(np.int64)
    q_all = np.vstack(
        [p, np.column_stack([np.full(63, -500.0), np.linspace(0.0, 10.0, 63), np.full(63, -500.0)])]
    )

    d_exact = _exact_fraction_point_tri_distance(p, a, b, c)
    d_py = float(unsigned_distance_to_mesh(v_all, f_all, q_all)[0])
    d_cpp = float(
        _bvh_native.batch_unsigned_distance(v_all, f_all, q_all, max_dist=1e6, n_threads=0, lib_path=bvh_lib_path)[0]
    )
    assert d_exact == 0.0
    assert d_cpp <= d_exact + 1e-13, f"Codex sliver fail-open: cpp={d_cpp!r} exact={d_exact!r}"
    assert abs(d_cpp - d_py) <= 1e-12, f"Codex sliver Python mismatch: cpp={d_cpp!r} py={d_py!r}"

    # Sweep eps = 2^-k across cancellation regime (k = 10..60).
    f1 = np.array([[0, 1, 2]], dtype=np.int64)
    for k in range(10, 61):
        ek = math.ldexp(1.0, -k)
        ck = b / 2.0 + np.array([1.0, -2.0, 1.0], dtype=np.float64) * ek
        pk = (b + ck) / 4.0
        tri_k = np.vstack([a, b, ck])
        ex_k = _exact_fraction_point_tri_distance(pk, a, b, ck)
        cpp_k = float(_bvh_native.batch_unsigned_distance(tri_k, f1, pk[None], max_dist=100.0, lib_path=bvh_lib_path)[0])
        assert cpp_k <= ex_k + 1e-13 and abs(cpp_k - ex_k) <= 1e-13, (
            f"Codex sweep k={k}: cpp={cpp_k!r} exact={ex_k!r}"
        )

    # 2. Extreme-scale slivers, tiny edges, and interior halfspaces (1e60..1e307).
    extreme_cases = [
        ("huge_sliver_inplane", [[0.0, 0.0, 0.0], [1e300, 0.0, 0.0], [0.5e300, 1.0, 0.0]], [0.25e300, 0.25, 0.0], 1e308),
        ("huge_sliver_offplane", [[0.0, 0.0, 0.0], [1e300, 0.0, 0.0], [0.5e300, 1.0, 0.0]], [0.25e300, 0.25, 5.0], 1e308),
        ("huge_L1500_aspect_1e15", [[0.0, 0.0, 0.0], [1500.0, 0.0, 0.0], [750.0, 1.5e-12, 0.0]], [375.0, 3.75e-13, 0.0], 100.0),
        ("tiny_BC_L1000", [[0.0, 0.0, 0.0], [1000.0, 0.0, 0.0], [1000.0, 1e-14, 0.0]], [500.0, 0.25e-14, 0.0], 100.0),
        ("mixed_1e-295_off", [[1e-295, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]], [0.25, 0.25, 1.0], 10.0),
        # Regression: exact_segment_dist_two local rescaling (previously +50 mm fail-open).
        ("edge_BC_1e200_on", [[0.0, 0.0, 0.0], [1e200, 0.0, 0.0], [1e200, 100.0, 0.0]], [1e200, 50.0, 0.0], 1e205),
        ("edge_BC_1e200_off1", [[0.0, 0.0, 0.0], [1e200, 0.0, 0.0], [1e200, 100.0, 0.0]], [1e200, 50.0, 1.0], 1e205),
        ("edge_BC_1e150_tiny", [[0.0, 0.0, 0.0], [1e150, 0.0, 0.0], [1e150, 1e-10, 0.0]], [1e150, 0.5e-10, 0.0], 1e155),
        ("edge_BC_1e60_safe", [[0.0, 0.0, 0.0], [1e60, 0.0, 0.0], [1e60, 1e-90, 0.0]], [1e60, 0.5e-90, 0.0], 100.0),
        ("edge_BC_1e307_tiny", [[-1e307, 0.0, 0.0], [1e307, 0.0, 0.0], [1e307, 1e-10, 0.0]], [1e307, 0.5e-10, 0.0], 1e308),
        # Regression: exact_edge_halfspace_positive + normal independent rescaling (previously +50 mm fail-open).
        ("interior_1e200_BC_z0", [[1e200, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 100.0, 0.0]], [1.0, 50.0, 0.0], 1e205),
        ("interior_1e200_BC_z5", [[1e200, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 100.0, 0.0]], [1.0, 50.0, 5.0], 1e205),
        ("interior_1e300_smallC_z0", [[0.0, 0.0, 0.0], [1e300, 0.0, 0.0], [0.0, 1.0, 0.0]], [1.0, 0.5, 0.0], 1e308),
        ("interior_1e300_smallC_z5", [[0.0, 0.0, 0.0], [1e300, 0.0, 0.0], [0.0, 1.0, 0.0]], [1.0, 0.5, 5.0], 1e308),
        ("interior_1e308_AC_z0", [[0.0, 0.0, 0.0], [1e308, 0.0, 0.0], [0.0, 100.0, 0.0]], [1.0, 50.0, 0.0], 1e308),
        ("interior_1e308_AC_z5", [[0.0, 0.0, 0.0], [1e308, 0.0, 0.0], [0.0, 100.0, 0.0]], [1.0, 50.0, 5.0], 1e308),
        # Regression: Codex literal float64 coordinates [1.7, 1.1, 1.2].
        ("codex_literal", [
            [0.0, 0.0, 0.0],
            [1.7, 1.1, 1.2],
            [1.7 / 2.0 + math.ldexp(1.0, -44), 1.1 / 2.0 - 2.0 * math.ldexp(1.0, -44), 1.2 / 2.0 + math.ldexp(1.0, -44)],
        ], [
            (1.7 + 1.7 / 2.0 + math.ldexp(1.0, -44)) / 4.0,
            (1.1 + 1.1 / 2.0 - 2.0 * math.ldexp(1.0, -44)) / 4.0,
            (1.2 + 1.2 / 2.0 + math.ldexp(1.0, -44)) / 4.0,
        ], 1e6),
    ]
    for name, tri_list, pt_list, md in extreme_cases:
        tri_e = np.asarray(tri_list, dtype=np.float64)
        pt_e = np.asarray(pt_list, dtype=np.float64)
        ex_e = _exact_fraction_point_tri_distance(pt_e, tri_e[0], tri_e[1], tri_e[2])
        cpp_e = float(_bvh_native.batch_unsigned_distance(tri_e, f1, pt_e[None], max_dist=md, lib_path=bvh_lib_path)[0])
        assert cpp_e <= ex_e + 1e-13 and abs(cpp_e - ex_e) <= 1e-13, (
            f"Extreme sliver {name}: cpp={cpp_e!r} exact={ex_e!r}"
        )

    # 3. 1,000 randomized adversarial triangles (aspect 1e4..1e15, needle, obtuse,
    #    collinear, collapsed, boundary, interior, exterior) at +/-1500 mm SE(3) offsets.
    rng = np.random.default_rng(20261219)
    worst_abs = 0.0
    worst_over = 0.0
    worst_cpp_vs_py_valid = 0.0
    py_bad_count = 0
    for i in range(1000):
        rot = _random_rotation_matrix(rng)
        shift = rng.uniform(-1500.0, 1500.0, size=(3,))
        length = 10.0 ** float(rng.uniform(-1.0, 2.0))
        aspect = 10.0 ** float(rng.uniform(4.0, 15.0))
        height = length / aspect
        kind = i % 6
        a0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        if kind in (0, 1):  # acute/obtuse sliver
            skew = float(rng.uniform(-0.8, 1.8))
            b0 = np.array([length, 0.0, 0.0], dtype=np.float64)
            c0 = np.array([skew * length, height, 0.0], dtype=np.float64)
        elif kind == 2:  # needle triangle (long edges, tiny BC)
            ang = 1.0 / aspect
            b0 = np.array([length, 0.0, 0.0], dtype=np.float64)
            c0 = np.array([length * math.cos(ang), length * math.sin(ang), 0.0], dtype=np.float64)
        elif kind == 3:  # extreme obtuse (~180 deg)
            b0 = np.array([0.49 * length, 0.0, 0.0], dtype=np.float64)
            c0 = np.array([length, height, 0.0], dtype=np.float64)
        elif kind == 4:  # strictly collinear
            b0 = np.array([length, 0.0, 0.0], dtype=np.float64)
            c0 = np.array([float(rng.uniform(-0.5, 1.5)) * length, 0.0, 0.0], dtype=np.float64)
        else:  # collapsed edge or collapsed point
            b0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            c0 = np.array([0.0, 0.0, 0.0], dtype=np.float64) if (i % 12 == 5) else np.array([length, 0.0, 0.0], dtype=np.float64)

        mode = i % 5
        if mode == 0:  # interior
            u = float(rng.uniform(0.1, 0.7))
            v = float(rng.uniform(0.1, 0.9 - u))
            p0 = (1.0 - u - v) * a0 + u * b0 + v * c0
        elif mode == 1:  # off-plane above interior
            u = float(rng.uniform(0.1, 0.7))
            v = float(rng.uniform(0.1, 0.9 - u))
            p0 = (1.0 - u - v) * a0 + u * b0 + v * c0 + np.array([0.0, 0.0, 10.0 ** float(rng.uniform(-14.0, 1.0))])
        elif mode == 2:  # slightly exterior perpendicular to AB
            p0 = np.array([float(rng.uniform(0.1, 0.9)) * length, -(10.0 ** float(rng.uniform(-14.0, 0.0))), 0.0])
        elif mode == 3:  # exact edge boundary
            t = float(rng.uniform(0.0, 1.0))
            p0 = (1.0 - t) * a0 + t * b0
        else:  # exact vertex or exterior offset
            p0 = c0.copy() if (i % 10 == 4) else (b0 + np.array([0.0, 10.0 ** float(rng.uniform(-10.0, 1.0)), 0.0]))

        tri_s = np.vstack([a0, b0, c0]) @ rot.T + shift
        pt_s = p0 @ rot.T + shift
        ex_s = _exact_fraction_point_tri_distance(pt_s, tri_s[0], tri_s[1], tri_s[2])
        cpp_s = float(_bvh_native.batch_unsigned_distance(tri_s, f1, pt_s[None], max_dist=1000.0, lib_path=bvh_lib_path)[0])
        py_s = float(unsigned_distance_to_mesh(tri_s, f1, pt_s[None])[0])

        err_ex = abs(cpp_s - ex_s)
        over_ex = cpp_s - ex_s
        worst_abs = max(worst_abs, err_ex)
        worst_over = max(worst_over, over_ex)
        assert cpp_s <= ex_s + 1e-13 and err_ex <= 1e-13, (
            f"sliver[{i}] kind={kind} mode={mode} L={length:.3f} aspect={aspect:.2e}: "
            f"cpp={cpp_s!r} exact={ex_s!r} diff={over_ex:+.3e}"
        )
        # Note: pure-Python ivn/mesh_offset.py uses uncompensated np.cross and itself
        # overestimates on rotated 1500 mm slivers (aspect ~1e13); assert exact Python
        # agreement everywhere Python matches the exact rational reference within 1e-13.
        if abs(py_s - ex_s) <= 1e-13:
            diff_py = abs(cpp_s - py_s)
            worst_cpp_vs_py_valid = max(worst_cpp_vs_py_valid, diff_py)
            assert diff_py <= 1e-12, (
                f"sliver[{i}] Python mismatch: cpp={cpp_s!r} py={py_s!r} exact={ex_s!r}"
            )
        else:
            py_bad_count += 1

    print(
        f"\n[HOTFIX-CPP-BVH-SLIVER] 1000 adversarial SE(3) triangles: "
        f"worst_abs={worst_abs:.3e}, worst_over={worst_over:.3e}, "
        f"worst_cpp_vs_py_accurate={worst_cpp_vs_py_valid:.3e}, "
        f"python_cross_cancel_cases={py_bad_count}"
    )
