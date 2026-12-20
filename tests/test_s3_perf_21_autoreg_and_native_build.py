"""Synthetic equivalence probes and isolated native build checks for S3-PERF-21."""
from __future__ import annotations

import ast
from itertools import product
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn import reg, reg_auto as auto, reg_init_triplet as triplet
from scripts import build_native_kernels as builder

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_native_kernels.py"


def _dense_sample(bone, structure, coords):
    dense = ndimage.binary_dilation(bone, structure=structure)
    return ndimage.map_coordinates(dense.astype(np.float32), coords.T, order=1, mode="nearest")


@pytest.mark.parametrize("truncate", [False, True])
@pytest.mark.parametrize("linear", [
    np.eye(3),
    np.diag([0.45, 0.7, 1.25]),
    np.array([[0.55, 0.18, -0.13], [0., 0.7, 0.11], [0., 0., 0.9]]),
])
def test_crown_filter_dense_parity_and_rigid_grid(monkeypatch, linear, truncate):
    rng = np.random.default_rng(21)
    shape = (37, 31, 53)
    bone = np.zeros(shape, dtype=bool)
    bone[:4] = truncate
    bone[9:26, 12:16, 21:23] = True
    bone[-1, -1, -1] = bone[18, 0, -1] = True
    coords = rng.uniform(-0.49, np.asarray(shape) - 0.51, (4500, 3))
    coords[:8] = np.array(list(product(*[(0, s - 1) for s in shape])))
    coords[8:13] = [[18, 0, 52], [19, 0, 52], [20, 0, 52], [20.9, 0, 52], [21, 0, 52]]
    monkeypatch.setenv("IVN_REG_WORKERS", "4")
    fast_sample = auto._sample_dilated_mask
    keep0 = None
    for rot in (np.eye(3), Rotation.from_rotvec([0.31, -0.9, 1.2]).as_matrix()):
        a = rot @ linear
        gram = a.T @ a
        intrinsic = coords[:, ::-1] @ np.linalg.cholesky(gram)
        args = (coords, intrinsic, bone, gram, 2.0)
        calls = []

        def checked_sample(sub, structure, local):
            calls.append(1)
            # Check all eight corners individually, even those with zero weight.
            corners = np.floor(local[:, None, :]) + np.array(list(product((0, 1), repeat=3)))
            corners = np.unique(np.clip(corners.reshape(-1, 3), 0, np.array(sub.shape) - 1), axis=0)
            np.testing.assert_array_equal(fast_sample(sub, structure, corners), _dense_sample(sub, structure, corners))
            actual = fast_sample(sub, structure, local)
            np.testing.assert_array_equal(actual, _dense_sample(sub, structure, local))
            return actual

        monkeypatch.setattr(auto, "_sample_dilated_mask", checked_sample)
        keep, info = auto._filter_exposed_crown_mask(*args)
        assert calls == [1]
        monkeypatch.setattr(auto, "_sample_dilated_mask", _dense_sample)
        reference, expected_info = auto._filter_exposed_crown_mask(*args)
        assert np.array_equal(keep, reference) and info == expected_info
        if truncate:
            assert keep is None and info["exposed_crown_reason"] == "arch_perimeter_truncated"
        else:
            assert keep is not None and keep.any() and not keep.all()
        if keep0 is not None:
            np.testing.assert_array_equal(keep, keep0)
        keep0 = keep


def test_dilation_boundary_and_fail_closed(monkeypatch):
    bone = np.zeros((24, 30, 32), dtype=bool)
    coords = np.tile([[12., 14., 15.], [12., 14., 16.]], (75, 1))
    args = (coords, coords[:, ::-1], bone, np.eye(3))
    keep, info = auto._filter_exposed_crown_mask(*args, 2.)
    assert keep is None and info["exposed_crown_reason"] == "empty_bone_mask"
    bone[12, 14, 13] = True
    for radius, expected in [(2. / (1 + 1e-6), 75), (2. / (1 + 2e-6), 150)]:
        keep, info = auto._filter_exposed_crown_mask(*args, radius)
        assert keep is None
        assert info.get("n_exposed_candidate", info["n_full_points"]) == expected
        with monkeypatch.context() as m:
            m.setattr(auto, "_sample_dilated_mask", _dense_sample)
            assert auto._filter_exposed_crown_mask(*args, radius) == (keep, info)


def _cloud(n):
    rng = np.random.default_rng(121)
    p = rng.normal(size=(n, 3)) * [10., 6., 3.]
    normals = rng.normal(size=p.shape)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return p, normals


@pytest.mark.parametrize("extent", [4, 2**32])
def test_scalar_cell_keys_match_row_order_and_first_occurrences(extent):
    # Large, sparse grids can exceed the extent of a flat machine integer.
    cells = np.array([[1, 0, 3], [0, extent, 0], [1, 0, 3], [extent, 1, 0], [0, 1, 0]], dtype=np.int64)
    options = dict(return_index=True, return_inverse=True, return_counts=True)
    reference = np.unique(cells, axis=0, **options)
    actual = auto._unique_cells(cells, **options)
    for left, right in zip(reference[1:], actual[1:]):
        np.testing.assert_array_equal(left.ravel(), right.ravel())


def test_kd_budget_legacy_and_strict_radius(monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    for value, expected in [("0", 1), ("3", 3), ("200", 8), ("oops", 8)]:
        monkeypatch.setenv("IVN_REG_WORKERS", value)
        assert reg._reg_workers() == expected
    assert reg._ordered_map(lambda _: reg._reg_workers(), range(4)) == [1] * 4

    class Legacy:
        def query(self, points, k, n_jobs):
            return points, k, n_jobs

    assert reg._kd_query(Legacy(), 11, workers=3) == (11, 1, 3)
    # Include equidistant neighbors, a strict boundary and a completely missed query.
    tree = cKDTree([[-1., 0., 0.], [1., 0., 0.]])
    pts = np.array([[0., 0., 0.], [1.999999999, 0., 0.], [7., 0., 0.]])
    d, ix = reg._nearest_within(tree, pts, 1., workers=2)
    assert (d < 1.).tolist() == [False, True, False]
    assert np.isinf(d[2]) and ix[2] < tree.n
    np.testing.assert_array_equal(ix[:2], tree.query(pts)[1][:2])


def test_bounded_query_preserves_unbounded_normal_choice_on_lattice():
    # Equal distances can straddle separate tree leaves with different normals.
    rng = np.random.default_rng(14)
    tree = cKDTree(rng.integers(-16, 17, (500, 3)))
    points = rng.integers(-16, 17, (5000, 3)).astype(float).reshape(50, 100, 3)
    expected, choice = tree.query(points, k=1)
    for radius in (2., 3., 4.):
        d, ix = reg._nearest_within(tree, points, radius, workers=2)
        hit = expected < radius
        np.testing.assert_array_equal(d < radius, hit)
        np.testing.assert_array_equal(d[hit], expected[hit])
        np.testing.assert_array_equal(ix[hit], choice[hit])


@pytest.mark.parametrize("sign", (1., -1.))
def test_trimmed_short_and_full_icp_serial_parallel(monkeypatch, sign):
    dst, normals = _cloud(2100)
    shift = np.array([0.04, -0.02, 0.03])
    src, n = dst - shift, normals * sign
    tree = cKDTree(dst)
    stages = ((4., 8), (1., 8))

    def run(workers):
        monkeypatch.setenv("IVN_REG_WORKERS", str(workers))
        score = auto._trimmed_score(src, n, tree, normals, .4, sign)
        short = auto._short_icp(src, n, np.eye(4), tree, dst, normals, sign, stages, .8)
        full = reg._icp_single_sign(src, n, dst, normals, tree, sign, stages=stages)
        return score, short, full

    with monkeypatch.context() as m:
        m.setattr(reg, "_nearest_within", lambda tree, points, *a, **kw: tree.query(points))
        original_score, original_short, original_full = run(1)
    score, short, full = run(1)
    other, short_parallel, full_parallel = run(4)
    assert score == other == original_score
    assert score == pytest.approx(np.linalg.norm(shift), abs=1e-12, rel=0)
    np.testing.assert_array_equal(short, original_short)
    np.testing.assert_array_equal(full[0], original_full[0])
    np.testing.assert_array_equal(short, short_parallel)
    np.testing.assert_array_equal(full[0], full_parallel[0])
    assert full[1:] == full_parallel[1:] == original_full[1:] and full[1]
    for pose in (short, full[0]):
        np.testing.assert_allclose(pose[:3, 3], shift, atol=1e-12, rtol=0)
        np.testing.assert_allclose(pose[:3, :3], np.eye(3), atol=1e-12, rtol=0)


def test_yaw_order_scores_and_shared_signs(monkeypatch):
    p, n = _cloud(125)
    dst = p + [3., -2., 1.]
    args = (p, n, dst, n, cKDTree(dst), SimpleNamespace(yaw_step_deg=45., n_stage_b=6, coarse_trim_fraction=.6))
    signs = (1., -1.)
    monkeypatch.setenv("IVN_REG_WORKERS", "1")
    ref = auto._yaw_scores(*args, signs)
    expected = [auto._pca_yaw_candidates(*args, sign) for sign in signs]
    assert expected[0] and expected[0][0][0] < 1e-12
    monkeypatch.setenv("IVN_REG_WORKERS", "4")
    shared = auto._yaw_scores(*args, signs)
    for sign, serial in zip(signs, expected):
        assert len(shared[sign]) == len(ref[sign]) == 18 * 8
        for (score, pose), (score0, pose0) in zip(shared[sign], ref[sign]):
            np.testing.assert_array_equal(pose, pose0)
            assert score == score0 == auto._trimmed_score(
                auto._apply(pose, p), n @ pose[:3, :3].T, args[4], n, .6, sign)
        parallel = auto._pca_yaw_candidates(*args, sign, coarse=shared[sign])
        assert len(parallel) == len(serial)
        for (score, pose), (score0, pose0) in zip(parallel, serial):
            assert score == score0
            np.testing.assert_array_equal(pose, pose0)


@pytest.mark.parametrize("method", triplet.METHODS)
def test_triplet_rank_serial_parallel(monkeypatch, method):
    p, n = _cloud(110)
    r = Rotation.from_rotvec([.2, -.4, .3]).as_matrix()
    t = np.array([3., -2., 1.])

    def rank(workers):
        monkeypatch.setenv("IVN_REG_WORKERS", str(workers))
        diag = {}
        result = triplet._rank_one_sign(
            p, n, p @ r.T + t, n @ r.T, edge_tol=2., in_tol=.5, min_e=4., max_e=80.,
            n_keypoints=28, n_score_points=88, ang_tol=45., max_candidates=1500,
            normals_sign=1., seed=7, d_ang=10., d_shift=5., method=method, match_tol_mm=4., diag=diag)
        return result, diag

    with monkeypatch.context() as m:
        m.setattr(triplet, "_nearest_within", lambda tree, points, *a, **kw: tree.query(points))
        unbounded, original = rank(1)
    serial, diag = rank(1)
    parallel, other = rank(4)
    assert diag == other == original and serial[5:] == parallel[5:] == unbounded[5:]
    for a, b, c in zip(serial[:5], parallel[:5], unbounded[:5]):
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, c)
    best = serial[4][0]
    assert serial[2][best] == 88
    np.testing.assert_allclose(serial[0][best], r, atol=1e-12, rtol=0)
    np.testing.assert_allclose(serial[1][best], t, atol=1e-12, rtol=0)


def _cli(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], cwd=ROOT, capture_output=True,
                          text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"}, check=False)


def test_cli_help_and_ignored_outputs():
    proc = _cli("--help")
    assert proc.returncode == 0
    assert all(flag in proc.stdout for flag in ("--arch", "--check", "--verify", "--out-dir", "--json"))
    rules = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for tail in ("libivn_*.dylib", "libivn_*.so", "ivn_*.dll", "build/"):
        assert "native/ivn_*/" + tail in rules


def test_isolated_build_and_verify(tmp_path):
    if not any(shutil.which(c) for c in ("clang++", "g++", "cl.exe")):
        pytest.skip("C++17 compiler unavailable")
    out = tmp_path.resolve() / "isolated build"
    proc = _cli("--out-dir", out, "--verify", "--json")
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    report = json.loads(proc.stdout)
    assert report["ok"] and report["built"] and report["verified"]
    assert report["arch"] == ("universal" if sys.platform == "darwin" else "native")
    assert set(report["libraries"]) == {"ivn_bvh", "ivn_selfint", "ivn_guide_vox"}
    assert {f.name for f in out.iterdir()} == set(report["libraries"].values())
    assert str(tmp_path) not in proc.stdout and str(ROOT) not in proc.stdout
    checked = _cli("--out-dir", out, "--check", "--json")
    assert checked.returncode == 0 and json.loads(checked.stdout)["verified"]
    assert not json.loads(checked.stdout)["built"]
    (out / report["libraries"]["ivn_guide_vox"]).rename(out / "unavailable")
    missing = _cli("--out-dir", out, "--check", "--json")
    assert missing.returncode and not json.loads(missing.stdout)["ok"]
    assert str(tmp_path) not in missing.stdout + missing.stderr


def test_reject_symlinks_before_build_or_load(tmp_path):
    base = tmp_path.resolve()
    real = base / "real"
    real.mkdir()
    link = base / "link"
    try:
        link.symlink_to(real, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    target = real / builder.KERNELS["ivn_guide_vox"][1]
    target.symlink_to(base / "dangling")
    for out in (link / "subdir", link, real):
        for mode in ("--verify", "--check"):
            proc = _cli("--out-dir", out, mode)
            assert proc.returncode and "symlink" in proc.stderr.lower()
    assert list(real.iterdir()) == [target] and not (base / "dangling").exists()


def test_modified_python_sources_parse_as_39():
    for path in (SCRIPT, Path(__file__), *(ROOT / "ivn" / f"{name}.py" for name in ("reg", "reg_auto", "reg_init_triplet"))):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 9))
