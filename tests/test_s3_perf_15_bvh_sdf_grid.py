"""S3-PERF-15: Native C++17 ivn_bvh narrow-band & full-grid SDF acceleration tests.

Verifies exact parity against the NumPy baseline (and VTK ``vtk_band`` when available),
zero sign mismatches, conservative pure-NumPy AABB narrow-band masking (zero false
negatives), fail-closed ``max_pair_evals`` and explicit backend error handling,
``IVN_DISABLE_NATIVE_BVH`` / ``IVN_USE_NATIVE_CPP`` opt-out fallback, far-origin SE(3)
invariance, non-cubic/thin/open/tiny grids, and Python 3.9 AST cleanliness.
"""
from __future__ import annotations

import ast
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Tuple

import numpy as np
import pytest

from ivn import _bvh_native, frames, mesh_offset as mo, sdf_vtk
from tests.test_mesh_offset import box, icosphere, sdf_box

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_BVH = REPO_ROOT / "native" / "ivn_bvh" / "build_bvh.py"
needs_vtk = pytest.mark.skipif(not sdf_vtk.available(), reason="vtk unavailable (run in PythonSlicer)")


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


def _load_build_bvh():
    spec = importlib.util.spec_from_file_location("ivn_build_bvh_perf15", str(BUILD_BVH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def native_bvh_lib(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_bvh = os.environ.get("IVN_BVH_LIB")
    if env_bvh:
        _bvh_native.load_bvh_library(lib_path=env_bvh)
        return Path(env_bvh)
    if not _has_cxx_compiler():
        pytest.skip("No C++17 compiler available on host")
    out_dir = tmp_path_factory.mktemp("ivn_bvh_perf15")
    mod = _load_build_bvh()
    lib = mod.build_bvh(out_dir=out_dir, arch="native")
    assert lib.is_file() and lib.stat().st_size > 0
    return lib


def _reset_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mo, "_BVH_PROBE_CACHE", {})
    monkeypatch.setattr(mo, "_WARNED_BVH_DEFAULT_ERRORS", set())
    monkeypatch.setattr(mo, "_WARNED_BVH_SDF_ERRORS", set())
    monkeypatch.setattr(mo, "_WARNED_NO_VTK_SDF", False)


def _enable_bvh(monkeypatch: pytest.MonkeyPatch, lib_path: Path) -> None:
    _reset_caches(monkeypatch)
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    monkeypatch.delenv("IVN_USE_NATIVE_CPP", raising=False)
    monkeypatch.setenv("IVN_BVH_LIB", str(lib_path))


def _grid(lo, hi, s: float) -> Tuple[np.ndarray, Tuple[int, int, int], np.ndarray]:
    lo_arr = np.asarray(lo, dtype=np.float64)
    hi_arr = np.asarray(hi, dtype=np.float64)
    shape = tuple(int(x) for x in np.ceil((hi_arr - lo_arr) / s) + 1)
    ax = [lo_arr[i] + s * np.arange(shape[i], dtype=np.float64) for i in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    return lo_arr, shape, np.stack([X, Y, Z], axis=-1)


def _random_se3(seed: int, translation: Tuple[float, float, float]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = q
    T[:3, 3] = np.asarray(translation, dtype=np.float64)
    return T


def _torus(R: float, r: float, n_major: int, n_minor: int) -> Tuple[np.ndarray, np.ndarray]:
    u = np.linspace(0.0, 2.0 * np.pi, n_major, endpoint=False)
    v = np.linspace(0.0, 2.0 * np.pi, n_minor, endpoint=False)
    U, W = np.meshgrid(u, v, indexing="ij")
    X = (R + r * np.cos(W)) * np.cos(U)
    Y = (R + r * np.cos(W)) * np.sin(U)
    Z = r * np.sin(W)
    V = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    idx = np.arange(n_major * n_minor).reshape(n_major, n_minor)
    a, b = idx, np.roll(idx, -1, axis=0)
    c, d = np.roll(idx, -1, axis=1), np.roll(np.roll(idx, -1, axis=0), -1, axis=1)
    F = np.concatenate([
        np.stack([a, b, d], axis=-1).reshape(-1, 3),
        np.stack([a, d, c], axis=-1).reshape(-1, 3),
    ])
    if np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])) < 0.0:
        F = F[:, ::-1].copy()
    return V, F


def test_sdf_backends_contains_native_bvh() -> None:
    assert "native_bvh" in mo.SDF_BACKENDS
    for legacy in ("numpy", "vtk_band", "vtk_full"):
        assert legacy in mo.SDF_BACKENDS


def test_closed_mesh_parity_vs_numpy_and_analytic(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_bvh(monkeypatch, native_bvh_lib)
    assert mo.resolve_sdf_backend("auto", 1000) == "native_bvh"
    assert mo.resolve_sdf_backend(None, 10_000_000) == "native_bvh"
    assert mo.resolve_sdf_backend("native_bvh") == "native_bvh"

    # 1) Box: analytic exactness <= 1e-6 mm, zero sign mismatches, exact band clamp.
    half = (2.0, 3.0, 4.0)
    Vb, Fb = box(half)
    s, w = 0.25, 1.0
    lo, shape, P = _grid((-4.0, -5.0, -6.0), (4.0, 5.0, 6.0), s)
    gn = mo.signed_distance_grid(Vb, Fb, origin=lo, shape=shape, spacing_mm=s, band_mm=w, backend="numpy")
    gb = mo.signed_distance_grid(Vb, Fb, origin=lo, shape=shape, spacing_mm=s, band_mm=w, backend=None)
    assert gb.backend == "native_bvh"
    assert np.array_equal(gb.phi < 0.0, gn.phi < 0.0)
    max_diff = float(np.max(np.abs(gb.phi.astype(np.float64) - gn.phi.astype(np.float64))))
    assert max_diff <= 2e-6, f"box max |dphi|={max_diff}"
    exact = sdf_box(P.reshape(-1, 3), half).reshape(shape)
    m_in = np.abs(exact) < w - 1e-3
    assert float(np.max(np.abs(gb.phi[m_in].astype(np.float64) - exact[m_in]))) <= 1e-6
    m_far = np.abs(exact) > w + 1e-3
    assert np.all(np.abs(gb.phi[m_far]) == np.float32(w))
    assert gb.n_band_voxels == gn.n_band_voxels

    # 2) Icosphere (320F) + torus (non-convex, non-cubic grid).
    for V, F, lo_c, hi_c, sc, wc in (
        (*icosphere(4.5, 2), (-6.2, -5.9, -6.1), (6.0, 6.3, 5.8), 0.3, 1.1),
        (*_torus(4.0, 1.2, 48, 24), (-6.0, -6.0, -2.4), (6.0, 6.0, 2.4), 0.3, 0.9),
    ):
        lo_g, sh_g, _ = _grid(lo_c, hi_c, sc)
        ref = mo.signed_distance_grid(V, F, origin=lo_g, shape=sh_g, spacing_mm=sc, band_mm=wc, backend="numpy")
        got = mo.signed_distance_grid(V, F, origin=lo_g, shape=sh_g, spacing_mm=sc, band_mm=wc, backend="native_bvh")
        assert got.backend == "native_bvh"
        assert got.phi.dtype == np.float32
        assert np.array_equal(got.phi < 0.0, ref.phi < 0.0)
        assert float(np.max(np.abs(got.phi.astype(np.float64) - ref.phi.astype(np.float64)))) <= 2e-6
        assert float(np.max(np.abs(got.phi))) <= float(np.float32(wc))
        assert got.n_band_voxels == ref.n_band_voxels


def test_thin_features_open_shell_non_cubic_and_tiny_grids(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_bvh(monkeypatch, native_bvh_lib)

    # Thin plate (0.25 mm thick, spacing 0.2 mm) + non-cubic shape.
    half = (4.0, 3.0, 0.125)
    Vt, Ft = box(half)
    lo, shape, P = _grid((-5.0, -4.0, -1.2), (5.0, 4.0, 1.2), 0.2)
    ref = mo.signed_distance_grid(Vt, Ft, origin=lo, shape=shape, spacing_mm=0.2, band_mm=0.6, backend="numpy")
    got = mo.signed_distance_grid(Vt, Ft, origin=lo, shape=shape, spacing_mm=0.2, band_mm=0.6, backend="auto")
    assert got.backend == "native_bvh"
    assert np.array_equal(got.phi < 0.0, ref.phi < 0.0)
    assert float(np.max(np.abs(got.phi.astype(np.float64) - ref.phi.astype(np.float64)))) <= 2e-6
    exact = sdf_box(P.reshape(-1, 3), half).reshape(shape)
    ok = np.abs(exact) > 1e-6
    assert np.array_equal((got.phi < 0.0)[ok], (exact < 0.0)[ok])

    # Open shell (unsigned_distance_grid) with non-cubic grid and non-float32-exact band (0.3 mm).
    Vb, Fb = box((2.5, 1.5, 3.0))
    Fo = Fb[:-3]
    lo_o, sh_o, _ = _grid((-3.5, -2.5, -4.0), (3.5, 2.5, 4.0), 0.35)
    dn, nbn, bn = mo.unsigned_distance_grid(Vb, Fo, origin=lo_o, shape=sh_o, spacing_mm=0.35, band_mm=0.3, backend="numpy")
    db, nbb, bb = mo.unsigned_distance_grid(Vb, Fo, origin=lo_o, shape=sh_o, spacing_mm=0.35, band_mm=0.3, backend="auto")
    assert bn == "numpy" and bb == "native_bvh"
    assert db.dtype == np.float32
    assert float(np.max(np.abs(db.astype(np.float64) - dn.astype(np.float64)))) <= 2e-6
    assert nbb == nbn
    assert float(db.max()) <= float(np.float32(0.3))

    # Tiny grids (3, 3, 3) & (1, 5, 2) for unsigned_distance_grid.
    g_tiny_n = mo.signed_distance_grid(Vb, Fb, origin=(-0.4, -0.4, -0.4), shape=(3, 3, 3), spacing_mm=0.4, band_mm=2.0, backend="numpy")
    g_tiny_b = mo.signed_distance_grid(Vb, Fb, origin=(-0.4, -0.4, -0.4), shape=(3, 3, 3), spacing_mm=0.4, band_mm=2.0, backend="native_bvh")
    assert np.array_equal(g_tiny_b.phi < 0.0, g_tiny_n.phi < 0.0)
    assert float(np.max(np.abs(g_tiny_b.phi.astype(np.float64) - g_tiny_n.phi.astype(np.float64)))) <= 2e-6

    du_n, nbu_n, _ = mo.unsigned_distance_grid(Vb, Fo, origin=(0.0, -0.2, 0.1), shape=(1, 5, 2), spacing_mm=0.5, band_mm=3.0, backend="numpy")
    du_b, nbu_b, _ = mo.unsigned_distance_grid(Vb, Fo, origin=(0.0, -0.2, 0.1), shape=(1, 5, 2), spacing_mm=0.5, band_mm=3.0, backend="native_bvh")
    assert nbu_b == nbu_n
    assert float(np.max(np.abs(du_b.astype(np.float64) - du_n.astype(np.float64)))) <= 2e-6

    # Disjoint grid (mesh far outside band -> n_mask == 0 -> all exact w).
    d_far, nb_far, b_far = mo.unsigned_distance_grid(
        Vb, Fb, origin=(50.0, 50.0, 50.0), shape=(5, 4, 6), spacing_mm=0.5, band_mm=1.0, backend="native_bvh"
    )
    assert b_far == "native_bvh" and nb_far == 0 and np.all(d_far == np.float32(1.0))

    # Zero band_mm & empty faces on unsigned_distance_grid.
    d_zero, nb_zero, b_zero = mo.unsigned_distance_grid(
        Vb, Fb, origin=(-1.0, -1.0, -1.0), shape=(3, 3, 3), spacing_mm=0.5, band_mm=0.0, backend="native_bvh"
    )
    assert b_zero == "native_bvh" and nb_zero == 0 and np.all(d_zero == np.float32(0.0))
    d_empty, nb_empty, b_empty = mo.unsigned_distance_grid(
        Vb, np.empty((0, 3), dtype=np.int64), origin=(-1.0, -1.0, -1.0), shape=(3, 3, 3),
        spacing_mm=0.5, band_mm=1.25, backend="native_bvh",
    )
    assert b_empty == "native_bvh" and nb_empty == 0 and np.all(d_empty == np.float32(1.25))


def test_far_origin_se3_and_long_triangle_mask_zero_false_negatives(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_bvh(monkeypatch, native_bvh_lib)
    # Far-origin SE(3) (+1000 mm translation + rotation) on an elongated box (long diagonal cap faces).
    Vb, Fb = box((8.0, 1.5, 1.2))
    T = _random_se3(2026, (1000.0, -1250.0, 1500.0))
    Vt = frames.apply(T, Vb)
    lo = Vt.min(axis=0) - 1.5
    hi = Vt.max(axis=0) + 1.5
    s, w = 0.4, 1.1
    lo_g, sh_g, P = _grid(lo, hi, s)

    # Check pure-NumPy AABB narrow-band mask has ZERO false negatives.
    mask = mo._bvh_aabb_band_mask(Vt[Fb], lo_g, s, sh_g, w)
    T_inv = np.linalg.inv(T)
    P_local = frames.apply(T_inv, P.reshape(-1, 3))
    d_exact = np.abs(sdf_box(P_local, (8.0, 1.5, 1.2))).reshape(sh_g)
    assert not bool(np.any((d_exact <= w) & ~mask))
    assert int(np.count_nonzero(mask)) < int(mask.size)

    ref = mo.signed_distance_grid(Vt, Fb, origin=lo_g, shape=sh_g, spacing_mm=s, band_mm=w, backend="numpy")
    got = mo.signed_distance_grid(Vt, Fb, origin=lo_g, shape=sh_g, spacing_mm=s, band_mm=w, backend="native_bvh")
    assert got.backend == "native_bvh"
    assert np.array_equal(got.phi < 0.0, ref.phi < 0.0)
    assert float(np.max(np.abs(got.phi.astype(np.float64) - ref.phi.astype(np.float64)))) <= 2e-6
    assert got.n_band_voxels == ref.n_band_voxels


def test_max_dist_clamping_near_boundary_rounds_to_exact_w(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_bvh(monkeypatch, native_bvh_lib)
    # Single horizontal triangle at z = 0; query points straddle w = 1.0 within 1e-12 .. 1e-7.
    v = np.array([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [0.0, 2.0, 0.0]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int64)
    w = 1.0
    w32 = np.float32(w)
    # z = 1.0 - 1e-12 -> float64 < w, casts to float32(1.0); z = 1.0 + 1e-5 -> clamped to float32(1.0).
    for z0 in (w - 1e-12, w, w + 1e-5):
        d, nb, used = mo.unsigned_distance_grid(
            v, f, origin=(0.0, 0.0, z0), shape=(3, 3, 2), spacing_mm=0.2, band_mm=w, backend="native_bvh"
        )
        assert used == "native_bvh"
        assert nb == 0
        assert np.all(d == w32)
        assert not np.any(d < w32)


def test_max_pair_evals_fails_closed_before_bvh_call(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_bvh(monkeypatch, native_bvh_lib)
    V, F = box((2.0, 2.0, 2.0))
    lo, sh, _ = _grid((-3.0, -3.0, -3.0), (3.0, 3.0, 3.0), 0.5)

    def _forbid_bvh(*_args, **_kwargs):
        raise AssertionError("batch_unsigned_distance must NOT be called when n_mask > max_pair_evals")

    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", _forbid_bvh)
    for req in ("native_bvh", "auto", None):
        with pytest.raises(mo.MeshOffsetError, match="max_pair_evals"):
            mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, max_pair_evals=10, backend=req)
        with pytest.raises(mo.MeshOffsetError, match="max_pair_evals"):
            mo.unsigned_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, max_pair_evals=10, backend=req)


def test_explicit_native_bvh_fails_closed_and_auto_falls_back(
    native_bvh_lib: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    V, F = icosphere(3.0, 2)
    lo, sh, _ = _grid((-4.0, -4.0, -4.0), (4.0, 4.0, 4.0), 0.5)
    expected_fallback = ("vtk_full" if int(math.prod(sh)) <= mo.VTK_FULL_MAX_NODES else "vtk_band") if sdf_vtk.available() else "numpy"

    missing = tmp_path / "missing_bvh.dylib"
    corrupt = tmp_path / "corrupt_bvh.dylib"
    corrupt.write_bytes(b"corrupt native binary")

    # 1) Explicit missing or corrupt IVN_BVH_LIB: BOTH explicit native_bvh AND auto fail closed (ENVIRONMENT.md).
    for bad in (missing, corrupt):
        _reset_caches(monkeypatch)
        monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
        monkeypatch.delenv("IVN_USE_NATIVE_CPP", raising=False)
        monkeypatch.setenv("IVN_BVH_LIB", str(bad))
        with pytest.raises(mo.MeshOffsetError, match="native_bvh"):
            mo.resolve_sdf_backend("native_bvh")
        with pytest.raises(mo.MeshOffsetError, match="native_bvh"):
            mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, backend="native_bvh")
        with pytest.raises(mo.MeshOffsetError, match="native_bvh"):
            mo.resolve_sdf_backend("auto", int(math.prod(sh)))
        with pytest.raises(mo.MeshOffsetError, match="native_bvh"):
            mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, backend=None)

    # 2) Unset IVN_BVH_LIB with no default binary: explicit raises MeshOffsetError.
    _reset_caches(monkeypatch)
    monkeypatch.delenv("IVN_BVH_LIB", raising=False)
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    monkeypatch.delenv("IVN_USE_NATIVE_CPP", raising=False)
    if not _bvh_native.bvh_available():
        with pytest.raises(mo.MeshOffsetError, match="native_bvh"):
            mo.resolve_sdf_backend("native_bvh")
        assert mo.resolve_sdf_backend("auto", int(math.prod(sh))) == expected_fallback

    # 3) IVN_DISABLE_NATIVE_BVH opt-out values & IVN_USE_NATIVE_CPP=0.
    for val in ("1", "true", "yes", "on", " TRUE "):
        _enable_bvh(monkeypatch, native_bvh_lib)
        monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", val)
        assert mo.resolve_sdf_backend("auto", int(math.prod(sh))) == expected_fallback
        assert mo.resolve_sdf_backend(None, int(math.prod(sh))) == expected_fallback
        g = mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, backend="auto")
        assert g.backend == expected_fallback
        with pytest.raises(mo.MeshOffsetError, match="IVN_DISABLE_NATIVE_BVH"):
            mo.resolve_sdf_backend("native_bvh")
    _enable_bvh(monkeypatch, native_bvh_lib)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
    assert mo.resolve_sdf_backend("auto", int(math.prod(sh))) == expected_fallback
    with pytest.raises(mo.MeshOffsetError, match="native_bvh"):
        mo.resolve_sdf_backend("native_bvh")

    # 4) Runtime BVHUnavailableError from batch_unsigned_distance:
    #    - with explicit IVN_BVH_LIB set: BOTH explicit and auto fail closed (ENVIRONMENT.md)
    #    - with auto-discovered default binary (IVN_BVH_LIB unset): auto falls back, explicit fails closed
    _enable_bvh(monkeypatch, native_bvh_lib)

    def _boom(*_args, **_kwargs):
        raise _bvh_native.BVHUnavailableError("simulated runtime load failure")

    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", _boom)
    with pytest.raises(mo.MeshOffsetError, match="native_bvh"):
        mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, backend="native_bvh")
    with pytest.raises(mo.MeshOffsetError, match="native_bvh"):
        mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, backend="auto")
    monkeypatch.delenv("IVN_BVH_LIB", raising=False)
    monkeypatch.setattr(mo, "_probe_bvh_backend", lambda: (True, None))
    g_fb = mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, backend="auto")
    assert g_fb.backend == expected_fallback


def test_legacy_explicit_backends_remain_isolated(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_bvh(monkeypatch, native_bvh_lib)

    def _forbid_bvh(*_args, **_kwargs):
        raise AssertionError("batch_unsigned_distance must not be called for legacy explicit backends")

    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", _forbid_bvh)
    V, F = box((2.0, 2.0, 2.0))
    lo, sh, _ = _grid((-3.0, -3.0, -3.0), (3.0, 3.0, 3.0), 0.5)
    gn = mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, backend="numpy")
    assert gn.backend == "numpy"
    du, _, bu = mo.unsigned_distance_grid(V, F[:-1], origin=lo, shape=sh, spacing_mm=0.5, band_mm=1.0, backend="numpy")
    assert bu == "numpy" and du.dtype == np.float32

    monkeypatch.setattr(sdf_vtk, "available", lambda: False)
    for b in ("vtk_band", "vtk_full"):
        with pytest.raises(mo.MeshOffsetError, match="vtk"):
            mo.resolve_sdf_backend(b)


def test_offset_mesh_native_bvh_provenance_and_parity(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_bvh(monkeypatch, native_bvh_lib)
    V, F = icosphere(4.5, 3)
    a = mo.offset_mesh(V, F, offset_mm=0.8, spacing_mm=0.4, sdf_backend="numpy", iso_method="marching_tets")
    b = mo.offset_mesh(V, F, offset_mm=0.8, spacing_mm=0.4, sdf_backend=None, iso_method="marching_tets")
    c = mo.offset_mesh(V, F, offset_mm=0.8, spacing_mm=0.4, sdf_backend="native_bvh", iso_method="marching_tets")
    assert a.sdf_backend == "numpy"
    assert b.sdf_backend == "native_bvh"
    assert c.sdf_backend == "native_bvh"
    assert b.signed_volume_mm3 == pytest.approx(a.signed_volume_mm3, rel=1e-6)
    assert c.signed_volume_mm3 == pytest.approx(a.signed_volume_mm3, rel=1e-6)
    assert b.faces.shape == a.faces.shape == c.faces.shape


@needs_vtk
def test_native_bvh_matches_vtk_band_in_slicer(
    native_bvh_lib: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable_bvh(monkeypatch, native_bvh_lib)
    V, F = _torus(4.0, 1.2, 64, 32)
    s, w = 0.25, 0.9
    lo, sh, _ = _grid((-6.0, -6.0, -2.5), (6.0, 6.0, 2.5), s)
    gv = mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=s, band_mm=w, backend="vtk_band")
    gb = mo.signed_distance_grid(V, F, origin=lo, shape=sh, spacing_mm=s, band_mm=w, backend="native_bvh")
    assert gv.backend == "vtk_band" and gb.backend == "native_bvh"
    assert np.array_equal(gb.phi < 0.0, gv.phi < 0.0)
    assert float(np.max(np.abs(gb.phi.astype(np.float64) - gv.phi.astype(np.float64)))) <= 2e-6
    assert gb.n_band_voxels == gv.n_band_voxels


def test_interleave_chunk_order_is_bijection() -> None:
    assert mo._interleave_chunk_order(10) is None
    assert mo._interleave_chunk_order(64 * 64 - 1) is None
    for n in (64 * 64, 64 * 64 + 17, 64 * 64 * 3 + 129):
        order = mo._interleave_chunk_order(n)
        assert order is not None and order.shape == (n,) and order.dtype == np.int64
        assert np.array_equal(np.sort(order), np.arange(n, dtype=np.int64))


def test_python39_ast_and_no_bare_except_pass() -> None:
    for rel in ("ivn/mesh_offset.py", "tests/test_s3_perf_15_bvh_sdf_grid.py"):
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"bare except in {rel}:{node.lineno}"
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                    f"except: pass in {rel}:{node.lineno}"
                )
