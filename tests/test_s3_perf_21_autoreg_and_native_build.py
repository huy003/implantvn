"""Synthetic equivalence probes and isolated native build checks for S3-PERF-21."""
from __future__ import annotations

import ast
from itertools import product
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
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


def test_kd_budget_legacy_and_strict_radius(monkeypatch, caplog):
    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    caplog.set_level(logging.WARNING, logger=reg._LOGGER.name)
    for value, expected in [("", 8), ("   ", 8), ("0", 1), ("-3", 1), ("3", 3), (" 4 ", 4), ("200", 8)]:
        monkeypatch.setenv("IVN_REG_WORKERS", value)
        assert reg._reg_workers() == expected
    monkeypatch.delenv("IVN_REG_WORKERS", raising=False)
    assert reg._reg_workers() == 8
    assert not caplog.records
    for bad in ("oops", "abc", "2.5"):
        caplog.clear()
        monkeypatch.setenv("IVN_REG_WORKERS", bad)
        assert reg._reg_workers() == 1
        assert any("IVN_REG_WORKERS" in rec.message for rec in caplog.records)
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
    d_zero, _ = reg._nearest_within(tree, pts, 0.0)
    assert not (d_zero < 0.0).any()
    d_inf, ix_inf = reg._nearest_within(tree, pts, float("inf"))
    exp_d, exp_ix = tree.query(pts, k=1)
    np.testing.assert_array_equal(d_inf, exp_d)
    np.testing.assert_array_equal(ix_inf, exp_ix)
    for invalid_radius in (float("nan"), np.nan, -1.0, float("-inf"), True):
        with pytest.raises(ValueError, match="radius phải là số hữu hạn không âm"):
            reg._nearest_within(tree, pts, invalid_radius)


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


_BUILD_ERRORS = frozenset({"BVHBuildError", "SelfIntBuildError", "GuideVoxBuildError"})


def _is_macos_rosetta() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "sysctl.proc_translated"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
    except OSError:
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "1"


def _is_rosetta_compiler_failure() -> bool:
    if sys.platform != "darwin":
        return False
    cxx = shutil.which("clang++") or shutil.which("g++")
    if cxx is None:
        return False
    try:
        proc = subprocess.run(
            [cxx, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return False
    detail = ((proc.stderr or "") + (proc.stdout or "")).lower()
    return proc.returncode != 0 and any(tok in detail for tok in ("libxcrun", "rosetta", "bad cpu type"))


def _check_prebuilt_if_present() -> bool:
    if all((ROOT / "native" / name / filename).is_file() for name, (_, filename) in builder.KERNELS.items()):
        checked = _cli("--check", "--json")
        assert checked.returncode == 0, (checked.stdout, checked.stderr)
        report = json.loads(checked.stdout)
        assert report["verified"] and not report["built"]
        return True
    env_vars = {
        "ivn_bvh": "IVN_BVH_LIB",
        "ivn_selfint": "IVN_SELFINT_LIB",
        "ivn_guide_vox": "IVN_GUIDE_VOX_LIB",
    }
    env_paths = [Path(os.environ[env_vars[name]]) for name in builder.KERNELS if os.environ.get(env_vars[name])]
    if len(env_paths) == len(builder.KERNELS):
        dirs = {p.parent for p in env_paths}
        if len(dirs) == 1 and all((next(iter(dirs)) / filename).is_file() for _, filename in builder.KERNELS.values()):
            checked = _cli("--out-dir", next(iter(dirs)), "--check", "--json")
            assert checked.returncode == 0, (checked.stdout, checked.stderr)
            report = json.loads(checked.stdout)
            assert report["verified"] and not report["built"]
            return True
    return False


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
    out = tmp_path / "isolated build"
    proc = _cli("--out-dir", out, "--verify", "--json")
    if proc.returncode != 0:
        try:
            err_name = json.loads(proc.stdout).get("error")
        except (ValueError, AttributeError):
            err_name = None
        if _is_macos_rosetta() and err_name in _BUILD_ERRORS and _is_rosetta_compiler_failure():
            verified_prebuilt = _check_prebuilt_if_present()
            msg = "clang++ unavailable under macOS Rosetta (libxcrun)"
            pytest.skip(f"{msg}; prebuilt --check passed" if verified_prebuilt else msg)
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


def test_isolated_build_and_verify_rosetta_skip_logic(monkeypatch, tmp_path):
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/clang++" if cmd == "clang++" else None)
    checked_calls = []
    monkeypatch.setattr(sys.modules[__name__], "_check_prebuilt_if_present",
                        lambda: checked_calls.append(True) or True)

    def fail_cli(error_name):
        return lambda *args: subprocess.CompletedProcess(
            args, 1, json.dumps({"ok": False, "error": error_name}), ""
        )

    # Native (non-Rosetta) build failures must still fail strictly.
    monkeypatch.setattr(sys.modules[__name__], "_is_macos_rosetta", lambda: False)
    monkeypatch.setattr(sys.modules[__name__], "_is_rosetta_compiler_failure", lambda: True)
    monkeypatch.setattr(sys.modules[__name__], "_cli", fail_cli("BVHBuildError"))
    with pytest.raises(AssertionError):
        test_isolated_build_and_verify(tmp_path)
    assert not checked_calls

    # Under Rosetta, non-compiler errors (e.g. symlink ValueError) must still fail strictly.
    monkeypatch.setattr(sys.modules[__name__], "_is_macos_rosetta", lambda: True)
    monkeypatch.setattr(sys.modules[__name__], "_cli", fail_cli("ValueError"))
    with pytest.raises(AssertionError):
        test_isolated_build_and_verify(tmp_path)
    assert not checked_calls

    # Under Rosetta + libxcrun compiler failure, verify prebuilt libs and skip cleanly.
    monkeypatch.setattr(sys.modules[__name__], "_cli", fail_cli("BVHBuildError"))
    with pytest.raises(pytest.skip.Exception, match="prebuilt --check passed"):
        test_isolated_build_and_verify(tmp_path)
    assert checked_calls == [True]


def test_validate_target_allows_darwin_system_symlinks_only(monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("macOS root system symlinks only apply on darwin")
    lib_name = builder.KERNELS["ivn_bvh"][1]
    for prefix in ("/tmp", "/var", "/etc"):
        builder._validate_target(Path(prefix) / "s3_perf_21b_probe" / lib_name)
    with pytest.raises(ValueError, match="symlink"):
        builder._validate_target(Path("/tmp"))
    with TemporaryDirectory(prefix="s3p21b_", dir="/tmp") as tmp_dir:
        base = Path(tmp_dir)
        real = base / "real"
        real.mkdir()
        link = base / "link"
        link.symlink_to(real, target_is_directory=True)
        for bad in (
            link / lib_name,
            link / "sub" / lib_name,
            base.resolve() / "link" / lib_name,
            base.resolve() / "link" / "sub" / lib_name,
        ):
            with pytest.raises(ValueError, match="symlink"):
                builder._validate_target(bad)
    real_readlink = os.readlink
    with monkeypatch.context() as m:
        m.setattr(os, "readlink", lambda p: "somewhere/else" if Path(p) == Path("/tmp") else real_readlink(p))
        with pytest.raises(ValueError, match="symlink"):
            builder._validate_target(Path("/tmp/s3_perf_21b_probe") / lib_name)
    with monkeypatch.context() as m:
        m.setattr(sys, "platform", "linux")
        with pytest.raises(ValueError, match="symlink"):
            builder._validate_target(Path("/tmp/s3_perf_21b_probe") / lib_name)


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
