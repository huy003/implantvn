"""S3-PERF-4b-5b: Native C++17 dispatch wiring tests for mesh_offset & mesh_selfint.

Covers:
1. Exact parity (<= 1e-12 mm for unsigned distances; exact counts & sorted pairs for self-intersections)
   between pure Python and native C++17 kernels across synthetic, adversarial, SE(3), >256-hit truncation
   retry, degenerate/sliver, extreme-scale, and empty inputs.
2. Env-switch controls: ``IVN_USE_NATIVE_CPP`` in ``("0", "false", "off")`` forces pure Python
   unconditionally (even if ``IVN_BVH_LIB`` / ``IVN_SELFINT_LIB`` points to an invalid path or symlink).
3. Fail-closed validation: explicit invalid/missing/directory/symlink/corrupt ``IVN_BVH_LIB`` or
   ``IVN_SELFINT_LIB`` raises ``BVHUnavailableError`` / ``SelfIntUnavailableError`` with zero fallback.
   Unset overrides with no prebuilt binary fall back cleanly to Python/VTK.
4. Explicit backend isolation: ``self_intersections(..., backend="numpy" | "bvh")`` never probes or
   dispatches native C++; ``backend="cpp"`` fails closed on disabled env, missing lib, or ``query`` subset.
5. Backend introspection helpers (``active_distance_backend()``, ``active_selfint_backend()``) and
   one-time ``DEBUG`` logging.
6. Real-case parity and end-to-end surgical guide speed benchmark on ``real_lower`` and ``real_upper``
   (when demo bundles are available).
7. Python 3.9 AST cleanliness and zero bare ``except: pass`` on touched Python files.
"""
from __future__ import annotations

import ast
import importlib.util
import logging
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Dict, Optional, Tuple

import numpy as np
import pytest

from ivn import _bvh_native, _selfint_native, frames, guide_body as gb, mesh_offset as mo, mesh_selfint as ms
from ivn.decision.model import ImplantPlan
from ivn.guide import SleeveSpec, place_sleeve

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_BVH = REPO_ROOT / "native" / "ivn_bvh" / "build_bvh.py"
BUILD_SELFINT = REPO_ROOT / "native" / "ivn_selfint" / "build_selfint.py"
PY_FILES_IN_SCOPE = (
    "ivn/mesh_offset.py",
    "ivn/mesh_selfint.py",
    "tests/test_s3_perf_4b_5b_cpp_wiring.py",
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


@pytest.fixture(scope="module")
def native_libs(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, Path]:
    env_bvh = os.environ.get("IVN_BVH_LIB")
    env_si = os.environ.get("IVN_SELFINT_LIB")
    out_dir: Optional[Path] = None

    def _tmp_dir() -> Path:
        nonlocal out_dir
        if out_dir is None:
            out_dir = tmp_path_factory.mktemp("ivn_native_wiring")
        return out_dir

    if env_bvh:
        _bvh_native.load_bvh_library(lib_path=env_bvh)
        bvh_lib = Path(env_bvh)
    else:
        if not _has_cxx_compiler():
            pytest.skip("No C++17 compiler available on host")
        bvh_mod = _load_mod("ivn_build_bvh_wiring", BUILD_BVH)
        bvh_lib = bvh_mod.build_bvh(out_dir=_tmp_dir(), arch="native")

    if env_si:
        _selfint_native.load_selfint_library(lib_path=env_si)
        si_lib = Path(env_si)
    else:
        if not _has_cxx_compiler():
            pytest.skip("No C++17 compiler available on host")
        si_mod = _load_mod("ivn_build_selfint_wiring", BUILD_SELFINT)
        si_lib = si_mod.build_selfint(out_dir=_tmp_dir(), arch="native")

    assert bvh_lib.is_file() and bvh_lib.stat().st_size > 0
    assert si_lib.is_file() and si_lib.stat().st_size > 0
    return bvh_lib, si_lib


def _clear_wiring_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mo, "_BVH_PROBE_CACHE", {})
    monkeypatch.setattr(mo, "_LOGGED_DIST_BACKENDS", set())
    monkeypatch.setattr(mo, "_WARNED_BVH_DEFAULT_ERRORS", set())
    monkeypatch.setattr(ms, "_SELFINT_PROBE_CACHE", {})
    monkeypatch.setattr(ms, "_LOGGED_SELFINT_BACKENDS", set())
    monkeypatch.setattr(ms, "_WARNED_SELFINT_DEFAULT_ERRORS", set())


def _icosphere(radius: float, sub: int) -> Tuple[np.ndarray, np.ndarray]:
    t = (1.0 + math.sqrt(5.0)) * 0.5
    verts = [
        (-1.0, t, 0.0), (1.0, t, 0.0), (-1.0, -t, 0.0), (1.0, -t, 0.0),
        (0.0, -1.0, t), (0.0, 1.0, t), (0.0, -1.0, -t), (0.0, 1.0, -t),
        (t, 0.0, -1.0), (t, 0.0, 1.0), (-t, 0.0, -1.0), (-t, 0.0, 1.0),
    ]
    v = np.asarray(verts, dtype=np.float64)
    v /= np.linalg.norm(v, axis=1)[:, None]
    f = np.asarray(
        [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ],
        dtype=np.int64,
    )
    for _ in range(sub):
        n = len(v)
        ed = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        u, inv = np.unique(ed, axis=0, return_inverse=True)
        m = v[u[:, 0]] + v[u[:, 1]]
        m /= np.linalg.norm(m, axis=1)[:, None]
        v = np.vstack([v, m])
        nf = len(f)
        ab, bc, ca = inv[:nf] + n, inv[nf:2 * nf] + n, inv[2 * nf:] + n
        a, b, c = f[:, 0], f[:, 1], f[:, 2]
        f = np.concatenate(
            [
                np.stack([a, ab, ca], 1),
                np.stack([b, bc, ab], 1),
                np.stack([c, ca, bc], 1),
                np.stack([ab, bc, ca], 1),
            ]
        )
    return np.ascontiguousarray(v * radius, dtype=np.float64), np.ascontiguousarray(f, dtype=np.int64)


def _box(h: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = h
    v = np.array([[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (-hz, hz)], dtype=np.float64)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    tris = []
    for a, b, c, d in quads:
        tris.extend([(a, b, c), (a, c, d)])
    f = np.array(tris, dtype=np.int64)
    cen = v.mean(axis=0)
    for i, (a, b, c) in enumerate(f):
        if np.cross(v[b] - v[a], v[c] - v[a]) @ (v[a] - cen) < 0.0:
            f[i] = (a, c, b)
    return v, f


def _random_se3(seed: int, trans: Tuple[float, float, float]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] *= -1.0
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = q
    m[:3, 3] = np.asarray(trans, dtype=np.float64)
    frames.assert_rigid(m)
    return m


def _sort_pairs(pairs: np.ndarray) -> np.ndarray:
    arr = np.asarray(pairs, dtype=np.int64)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    arr = arr.reshape(-1, 2)
    a = np.minimum(arr[:, 0], arr[:, 1])
    b = np.maximum(arr[:, 0], arr[:, 1])
    order = np.lexsort((b, a))
    return np.ascontiguousarray(np.column_stack((a[order], b[order])), dtype=np.int64)


def _resolve_demo_bundle_dir() -> Optional[Path]:
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for p in candidates:
        if (p / "real_lower" / "manifest.json").is_file() and (p / "real_upper" / "manifest.json").is_file():
            return p
    return None


def _prepare_real_case(key: str) -> Dict:
    slicer_mod = str(REPO_ROOT / "slicer" / "ImplantVN")
    if slicer_mod not in sys.path:
        sys.path.insert(0, slicer_mod)
    from ImplantVNLib.logic import real_sample, reg_step
    from ivn import guide_pipeline as gp

    bundle = real_sample.get_real_bundle(key)
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    ref_up = (0.0, 0.0, 1.0 if jaw == "lower" else -1.0)
    idx = reg_step.auto_mesh_index(bundle)
    preset = reg_step.load_registration_preset()
    prop = reg_step.propose_auto_registration(bundle, idx, preset)
    pose = prop.transform_ios_to_cbct if prop.transform_ios_to_cbct is not None else prop.best_candidate
    mesh = bundle.meshes[idx]
    V = np.asarray(mesh.vertices_lps, dtype=np.float64) @ pose[:3, :3].T + pose[:3, 3]
    F = np.asarray(mesh.faces, dtype=np.int64)
    teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
    prm = gp.default_arch_site_params()
    up = gp.occlusal_axis(teeth, jaw)
    site = gp.find_arch_site(teeth, prm, up)
    bone = bundle.masks["mandible" if jaw == "lower" else "maxilla_skull"]
    crest = gp.bone_crest_height(
        np.asarray(getattr(bone, "data", bone)).astype(bool),
        bundle.volume_affine_lps,
        site,
        prm.bone_window_mm,
    )
    sleeve = gp.research_sleeve_input(site, crest, gp.occlusal_level_h(V, site, prm), prm)
    return dict(
        key=key,
        jaw=jaw,
        ref_up=ref_up,
        V=V,
        F=F,
        teeth=teeth,
        plan=sleeve.plan,
        prm=prm,
    )


def _write_preview_preset(folder: Path) -> Path:
    import json
    from ivn import guide_pipeline as gp
    from ivn.guide_window import PRESET_PATH

    preset = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
    preset["values"]["guide.offset_mm"].update(
        value=gp.PREVIEW_SPACING_MM,
        source="ImplantVN preview only: one voxel, not a BSR offset",
    )
    out = folder / "guide_preview_draft.json"
    out.write_text(json.dumps(preset, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# 1. Env switches, default fallback, introspection & DEBUG logging
# ---------------------------------------------------------------------------

def test_env_switches_and_debug_logging(
    native_libs: Tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    tmp_path: Path,
) -> None:
    bvh_lib, si_lib = native_libs
    v, f = _icosphere(5.0, 2)  # 320 faces >= 64
    rng = np.random.default_rng(101)
    pts = rng.uniform(-8.0, 8.0, size=(128, 3))

    # Unset overrides with no prebuilt repo binaries -> clean fallback to Python/VTK
    _clear_wiring_caches(monkeypatch)
    monkeypatch.delenv("IVN_BVH_LIB", raising=False)
    monkeypatch.delenv("IVN_SELFINT_LIB", raising=False)
    monkeypatch.delenv("IVN_USE_NATIVE_CPP", raising=False)
    with monkeypatch.context() as fallback:
        fallback.setattr(_bvh_native, "candidate_library_paths", lambda: [tmp_path / bvh_lib.name])
        fallback.setattr(_selfint_native, "candidate_library_paths", lambda: [tmp_path / si_lib.name])
        assert mo.active_distance_backend() == "python_kdtree"
        assert ms.active_selfint_backend() == ("vtk" if ms.vtk_available() else "numpy")

    # Disabled switch overrides even invalid/symlink IVN_BVH_LIB / IVN_SELFINT_LIB unconditionally
    for val in ("0", "false", "off", " FALSE ", "Off"):
        _clear_wiring_caches(monkeypatch)
        monkeypatch.setenv("IVN_USE_NATIVE_CPP", val)
        monkeypatch.setenv("IVN_BVH_LIB", "/nonexistent/bvh_should_not_be_probed.dylib")
        monkeypatch.setenv("IVN_SELFINT_LIB", "/nonexistent/selfint_should_not_be_probed.dylib")
        assert mo.active_distance_backend() == "python_kdtree"
        assert ms.active_selfint_backend() == ("vtk" if ms.vtk_available() else "numpy")
        d = mo.unsigned_distance_to_mesh(v, f, pts)
        assert d.shape == (len(pts),) and d.dtype == np.float64
        ma, mall = mo._min_unsigned_distance_pair(v, f, pts[:64], pts[64:])
        assert mall <= ma + 1e-15
        assert ms.self_intersections(v, f, check_patch=True) == (0, 0)

    # Enabled with valid native libs -> cpp_bvh & cpp_selfint + DEBUG log emitted once
    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    monkeypatch.setenv("IVN_BVH_LIB", str(bvh_lib))
    monkeypatch.setenv("IVN_SELFINT_LIB", str(si_lib))
    assert ms.resolve_backend("auto") == ("vtk" if ms.vtk_available() else "numpy")
    assert ms.active_selfint_backend() == "cpp_selfint"
    assert mo.active_distance_backend() == "cpp_bvh"

    with caplog.at_level(logging.DEBUG):
        _ = mo.unsigned_distance_to_mesh(v, f, pts)
        _ = mo.unsigned_distance_to_mesh(v, f, pts)
        _ = ms.self_intersections(v, f, check_patch=True)
        _ = ms.self_intersections(v, f, check_patch=True)
    dist_logs = [r.message for r in caplog.records if r.name == "ivn.mesh_offset" and "cpp_bvh" in r.message]
    si_logs = [r.message for r in caplog.records if r.name == "ivn.mesh_selfint" and "cpp_selfint" in r.message]
    assert len(dist_logs) == 1
    assert len(si_logs) == 1

    # Explicit IVN_USE_NATIVE_CPP=0 logs python_kdtree & numpy once
    caplog.clear()
    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
    with caplog.at_level(logging.DEBUG):
        _ = mo.unsigned_distance_to_mesh(v, f, pts)
        _ = ms.self_intersections(v, f, check_patch=True)
    assert any(r.name == "ivn.mesh_offset" and "python_kdtree" in r.message for r in caplog.records)
    assert any(r.name == "ivn.mesh_selfint" and ("numpy" in r.message or "vtk" in r.message) for r in caplog.records)


# ---------------------------------------------------------------------------
# 2. Fail-closed checks on explicit invalid / symlink library overrides
# ---------------------------------------------------------------------------

def test_invalid_and_symlink_overrides_fail_closed(
    native_libs: Tuple[Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bvh_lib, si_lib = native_libs
    v, f = _box((2.0, 2.0, 2.0))
    pts = np.array([[3.0, 0.0, 0.0]], dtype=np.float64)
    empty_pts = np.empty((0, 3), dtype=np.float64)
    empty_f = np.empty((0, 3), dtype=np.int64)

    missing = tmp_path / "missing.dylib"
    corrupt = tmp_path / "corrupt.dylib"
    corrupt.write_bytes(b"not a valid shared library")
    dir_path = tmp_path / "not_a_file_dir"
    dir_path.mkdir()
    bvh_link = tmp_path / "bvh_link.dylib"
    bvh_link.symlink_to(bvh_lib)
    bvh_dangling = tmp_path / "bvh_dangling.dylib"
    bvh_dangling.symlink_to(missing)
    si_link = tmp_path / "si_link.dylib"
    si_link.symlink_to(si_lib)
    si_dangling = tmp_path / "si_dangling.dylib"
    si_dangling.symlink_to(missing)

    monkeypatch.delenv("IVN_USE_NATIVE_CPP", raising=False)
    for bad in (str(missing), str(corrupt), str(dir_path), "   ", str(bvh_link), str(bvh_dangling)):
        _clear_wiring_caches(monkeypatch)
        monkeypatch.setenv("IVN_BVH_LIB", bad)
        with pytest.raises(_bvh_native.BVHUnavailableError):
            mo.active_distance_backend()
        with pytest.raises(_bvh_native.BVHUnavailableError):
            mo.unsigned_distance_to_mesh(v, f, pts)
        with pytest.raises(_bvh_native.BVHUnavailableError):
            mo.unsigned_distance_to_mesh(v, f, empty_pts)
        with pytest.raises(_bvh_native.BVHUnavailableError):
            mo._min_unsigned_distance_pair(v, f, pts, empty_pts)

    for bad in (str(missing), str(corrupt), str(dir_path), "   ", str(si_link), str(si_dangling)):
        _clear_wiring_caches(monkeypatch)
        monkeypatch.setenv("IVN_SELFINT_LIB", bad)
        with pytest.raises(_selfint_native.SelfIntUnavailableError):
            ms.active_selfint_backend()
        with pytest.raises(_selfint_native.SelfIntUnavailableError):
            ms.resolve_backend("cpp")
        with pytest.raises(_selfint_native.SelfIntUnavailableError):
            ms.self_intersections(v, f, backend="auto")
        with pytest.raises(_selfint_native.SelfIntUnavailableError):
            ms.self_intersections(v, empty_f, backend="auto")
        with pytest.raises(_selfint_native.SelfIntUnavailableError):
            ms.self_intersections(v, f, query=np.array([0]), backend="auto")
        with pytest.raises(_selfint_native.SelfIntUnavailableError):
            ms.self_intersections(v, f, backend="cpp")
        # Explicit numpy/bvh MUST remain 100% isolated from IVN_SELFINT_LIB
        assert ms.self_intersections(v, f, backend="numpy", check_patch=True) == (0, 6)
        assert ms.self_intersections(v, f, backend="bvh", check_patch=True) == (0, 6)
        assert ms.self_intersections(v, f, backend="numpy", check_patch=False) == (0, 0)
        assert ms.self_intersections(v, f, backend="bvh", check_patch=False) == (0, 0)

    # Explicit backend="cpp" errors when disabled, missing, or given query subset
    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
    monkeypatch.setenv("IVN_SELFINT_LIB", str(si_lib))
    with pytest.raises(ValueError, match="IVN_USE_NATIVE_CPP"):
        ms.resolve_backend("cpp")
    with pytest.raises(ValueError, match="IVN_USE_NATIVE_CPP"):
        ms.self_intersections(v, f, backend="cpp")

    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    monkeypatch.setenv("IVN_SELFINT_LIB", str(si_lib))
    ref_q = ms.self_intersections(v, f, query=np.array([0]), backend="numpy", check_patch=True, return_pairs=True)
    got_q = ms.self_intersections(v, f, query=np.array([0]), backend="cpp", check_patch=True, return_pairs=True)
    assert got_q[:2] == ref_q[:2] and np.array_equal(_sort_pairs(got_q[2]), _sort_pairs(ref_q[2]))
    ref_qe = ms.self_intersections(v, f, query=np.empty(0, dtype=np.int64), backend="numpy", check_patch=True, return_pairs=True)
    got_qe = ms.self_intersections(v, f, query=np.empty(0, dtype=np.int64), backend="cpp", check_patch=True, return_pairs=True)
    assert got_qe[:2] == ref_qe[:2] and np.array_equal(_sort_pairs(got_qe[2]), _sort_pairs(ref_qe[2]))

    # Relative-path override must not stay cached as available after cwd changes
    rel_dir = tmp_path / "rel_override"
    rel_dir.mkdir()
    bvh_copy = rel_dir / bvh_lib.name
    si_copy = rel_dir / si_lib.name
    shutil.copy2(bvh_lib, bvh_copy)
    shutil.copy2(si_lib, si_copy)
    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    monkeypatch.setenv("IVN_BVH_LIB", bvh_copy.name)
    monkeypatch.setenv("IVN_SELFINT_LIB", si_copy.name)
    monkeypatch.chdir(rel_dir)
    assert mo.active_distance_backend() == "cpp_bvh"
    assert ms.active_selfint_backend() == "cpp_selfint"
    monkeypatch.chdir(tmp_path)
    with pytest.raises(_bvh_native.BVHUnavailableError):
        mo.active_distance_backend()
    with pytest.raises(_selfint_native.SelfIntUnavailableError):
        ms.active_selfint_backend()

    # Corrupt default binary warns once and falls back cleanly (when env override unset)
    _clear_wiring_caches(monkeypatch)
    monkeypatch.delenv("IVN_BVH_LIB", raising=False)
    monkeypatch.delenv("IVN_SELFINT_LIB", raising=False)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    bvh_warns = []
    si_warns = []
    monkeypatch.setattr(mo._LOG, "warning", lambda *a, **kw: bvh_warns.append(a))
    monkeypatch.setattr(ms._LOG, "warning", lambda *a, **kw: si_warns.append(a))

    def _bad_bvh(lib_path=None):
        raise _bvh_native.BVHUnavailableError("No usable native BVH library found (corrupt)")

    def _bad_si(lib_path=None):
        raise _selfint_native.SelfIntUnavailableError("No usable native self-intersection library found (corrupt)")

    monkeypatch.setattr(_bvh_native, "load_bvh_library", _bad_bvh)
    monkeypatch.setattr(_selfint_native, "load_selfint_library", _bad_si)
    assert mo.active_distance_backend() == "python_kdtree"
    assert mo.active_distance_backend() == "python_kdtree"
    assert ms.active_selfint_backend() == ("vtk" if ms.vtk_available() else "numpy")
    assert ms.active_selfint_backend() == ("vtk" if ms.vtk_available() else "numpy")
    assert len(bvh_warns) == 1
    assert len(si_warns) == 1


# ---------------------------------------------------------------------------
# 3. Exact float64 parity for mesh_offset native dispatch
# ---------------------------------------------------------------------------

def test_mesh_offset_native_parity_threshold_and_edge_cases(
    native_libs: Tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bvh_lib, _ = native_libs
    v_iso, f_iso = _icosphere(4.5, 2)  # 320 faces
    rng = np.random.default_rng(2026)
    pa0 = rng.uniform(-7.0, 7.0, size=(180, 3))
    pb0 = rng.uniform(-6.0, 6.0, size=(220, 3))
    pb0 = np.vstack([pb0, v_iso[0] * 1.0005])

    # Threshold: small queries (< 64) stay on Python; large (>= 64 faces & queries) hit C++
    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    monkeypatch.setenv("IVN_BVH_LIB", str(bvh_lib))
    calls = []
    orig_batch = _bvh_native.batch_unsigned_distance

    def _spy(*args, **kwargs):
        calls.append(args[2].shape[0])
        return orig_batch(*args, **kwargs)

    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", _spy)
    _ = mo.unsigned_distance_to_mesh(v_iso, f_iso, pa0[:10])
    assert calls == []
    _ = mo.unsigned_distance_to_mesh(v_iso, f_iso[:10], pa0)
    assert calls == []
    _ = mo.unsigned_distance_to_mesh(v_iso, f_iso, pa0)
    assert calls == [len(pa0)]
    calls.clear()
    _ = mo._min_unsigned_distance_pair(v_iso, f_iso, pa0, pb0)
    assert calls == [len(pa0) + len(pb0)]
    monkeypatch.setattr(_bvh_native, "batch_unsigned_distance", orig_batch)

    # Exact parity across identity & large SE(3) poses
    for pose in (np.eye(4), _random_se3(19, (1200.0, -2400.0, 3100.0))):
        v = frames.apply(pose, v_iso)
        pa = frames.apply(pose, pa0)
        pb = frames.apply(pose, pb0)

        monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
        d_py = mo.unsigned_distance_to_mesh(v, f_iso, pa)
        ma_py, mall_py = mo._min_unsigned_distance_pair(v, f_iso, pa, pb)

        monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
        monkeypatch.setenv("IVN_BVH_LIB", str(bvh_lib))
        d_cpp = mo.unsigned_distance_to_mesh(v, f_iso, pa)
        ma_cpp, mall_cpp = mo._min_unsigned_distance_pair(v, f_iso, pa, pb)

        assert d_cpp.dtype == np.float64 and d_cpp.shape == d_py.shape
        assert float(np.max(np.abs(d_cpp - d_py))) <= 1e-12
        assert abs(ma_cpp - ma_py) <= 1e-12
        assert abs(mall_cpp - mall_py) <= 1e-12

    # Degenerate/collinear/sliver triangles mixed into a >=64-face mesh
    v_deg = np.vstack([v_iso, [[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [14.0, 0.0, 0.0], [12.0, 1e-13, 0.0]]])
    n0 = len(v_iso)
    f_deg = np.vstack([f_iso, [[n0, n0 + 1, n0 + 2], [n0, n0, n0 + 1], [n0, n0 + 2, n0 + 3]]])
    p_deg = np.vstack([pa0, [[12.0, 0.25, 0.0], [12.0, -1e-6, 0.0]]])
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
    ref_deg = mo.unsigned_distance_to_mesh(v_deg, f_deg, p_deg)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    got_deg = mo.unsigned_distance_to_mesh(v_deg, f_deg, p_deg)
    assert float(np.max(np.abs(got_deg - ref_deg))) <= 1e-12

    # Extreme microscopic/macroscopic scale (1e-300, 1e-180, 1e+306) and overflow-bbox fallback (1e308)
    assert mo._safe_bvh_max_dist(v_iso * 1e-180, pa0 * 1e-180) is not None
    assert mo._safe_bvh_max_dist(v_iso * 1e-180, pa0 * 1e-180) < 1e-175
    assert mo._safe_bvh_max_dist(np.array([[-1e308, 0.0, 0.0], [1e308, 0.0, 0.0]]), np.zeros((1, 3))) is None
    assert mo._safe_bvh_max_dist(np.array([[0.0, 0.0, 0.0], [1.5e308, 0.0, 0.0]]), np.zeros((1, 3))) is None
    assert mo._safe_bvh_max_dist(np.zeros((3, 3)), np.zeros((10, 3))) == 1.0

    # At extreme scales, Python's squared dot products underflow/overflow while C++ stays exact via safe_vec_norm.
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    d_unit = mo.unsigned_distance_to_mesh(v_iso, f_iso, pa0)
    for scale in (1e-300, 1e-180, 1e306):
        d_s_cpp = mo.unsigned_distance_to_mesh(v_iso * scale, f_iso, pa0 * scale)
        expected_s = d_unit * scale
        rel_err = float(np.max(np.abs(d_s_cpp - expected_s) / np.maximum(expected_s, 1e-320)))
        assert np.all(np.isfinite(d_s_cpp)) and rel_err <= 1e-12, f"scale={scale}: rel_err={rel_err}"

    # Invalid inputs still fail closed with MeshOffsetError when native is active
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    p_nan = pa0.copy()
    p_nan[0, 0] = np.nan
    v_inf = v_iso.copy()
    v_inf[0, 0] = np.inf
    f_oob = f_iso.copy()
    f_oob[0, 0] = len(v_iso)
    for args in ((v_iso, f_iso, p_nan), (v_inf, f_iso, pa0), (v_iso, f_oob, pa0)):
        with pytest.raises(mo.MeshOffsetError):
            mo.unsigned_distance_to_mesh(*args)
    with pytest.raises(mo.MeshOffsetError):
        mo._min_unsigned_distance_pair(v_iso, f_iso, pa0, p_nan)

    # Empty groups
    empty = np.empty((0, 3), dtype=np.float64)
    assert mo._min_unsigned_distance_pair(v_iso, f_iso, empty, empty) == (float("inf"), float("inf"))
    ma_e, mall_e = mo._min_unsigned_distance_pair(v_iso, f_iso, empty, pa0)
    assert math.isinf(ma_e) and abs(mall_e - float(mo.unsigned_distance_to_mesh(v_iso, f_iso, pa0).min())) <= 1e-12

    # offset_mesh(..., verify=True) works end-to-end with native BVH active
    vb, fb = _icosphere(4.0, 2)
    res_off = mo.offset_mesh(vb, fb, offset_mm=0.6, spacing_mm=0.4, verify=True, iso_method="marching_tets", sdf_backend="numpy")
    assert res_off.is_closed and res_off.max_vertex_phi_error_mm is not None


# ---------------------------------------------------------------------------
# 4. Exact parity for mesh_selfint native dispatch (+ >256-hit retry)
# ---------------------------------------------------------------------------

def test_mesh_selfint_native_parity_and_retry(
    native_libs: Tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, si_lib = native_libs
    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    monkeypatch.setenv("IVN_SELFINT_LIB", str(si_lib))

    # Build suite of adversarial geometries
    v_box, f_box = _box((3.0, 2.0, 1.5))

    # Transverse intersecting pair
    v_cross = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0],
         [0.5, 0.5, -1.0], [0.5, 0.5, 1.0], [0.5, 1.5, 0.0]],
        dtype=np.float64,
    )
    f_cross = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)

    # Shared-edge fold rotated at ||T|| = 1000 mm (near-coplanar <= 4 ulp)
    R = _random_se3(7, (600.0, -500.0, 620.0))
    v_fold = frames.apply(
        R,
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, 0.8, 0.0]], dtype=np.float64),
    )
    f_fold = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)

    # 30 identical coplanar overlapping triangles -> 435 hits (> 256 initial witness cap -> tests retry!)
    v_many = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    f_many = np.tile([[0, 1, 2]], (30, 1)).astype(np.int64)

    # Empty faces
    f_empty = np.empty((0, 3), dtype=np.int64)

    cases = [
        ("box", v_box, f_box),
        ("cross", v_cross, f_cross),
        ("fold_se3", v_fold, f_fold),
        ("coplanar_30_gt256", v_many, f_many),
        ("empty", v_box, f_empty),
    ]
    for label, vv, ff in cases:
        for cp in (False, True):
            ref_cnt = ms.self_intersections(vv, ff, check_patch=cp, return_pairs=False, backend="numpy")
            ref_h, ref_c, ref_p = ms.self_intersections(vv, ff, check_patch=cp, return_pairs=True, backend="numpy")
            ref_bvh = ms.self_intersections(vv, ff, check_patch=cp, return_pairs=True, backend="bvh")
            assert (ref_h, ref_c) == ref_cnt

            for be in ("auto", "cpp"):
                got_cnt = ms.self_intersections(vv, ff, check_patch=cp, return_pairs=False, backend=be)
                got_h, got_c, got_p = ms.self_intersections(vv, ff, check_patch=cp, return_pairs=True, backend=be)
                assert got_cnt == ref_cnt, f"{label} cp={cp} be={be} count mismatch"
                assert (got_h, got_c) == (ref_h, ref_c), f"{label} cp={cp} be={be} (h,c) mismatch"
                assert got_p.dtype == np.int64 and got_p.shape == (ref_h, 2)
                assert np.array_equal(_sort_pairs(got_p), _sort_pairs(ref_p)), f"{label} cp={cp} be={be} pairs mismatch"
                assert np.array_equal(_sort_pairs(got_p), _sort_pairs(ref_bvh[2]))

    # Verify >256-hit retry issues max_witnesses=256 then max_witnesses=n_hits
    retry_calls = []
    orig_det = _selfint_native.detect_self_intersections

    def _spy_retry(*args, **kwargs):
        retry_calls.append(kwargs.get("max_witnesses"))
        return orig_det(*args, **kwargs)

    monkeypatch.setattr(_selfint_native, "detect_self_intersections", _spy_retry)
    h_r, c_r, p_r = ms.self_intersections(v_many, f_many, check_patch=True, return_pairs=True, backend="auto")
    assert h_r == 435 and c_r == 435 and p_r.shape == (435, 2)
    assert retry_calls == [256, 435]

    # Truncated retry fails closed with RuntimeError; n_hits > cap raises (cpp) or falls back (auto)
    fake_trunc = _selfint_native.SelfIntResult(
        n_hits=300,
        n_coplanar=0,
        witness_pairs=np.zeros((256, 2), dtype=np.int64),
        witness_kinds=np.ones((256,), dtype=np.int32),
    )
    monkeypatch.setattr(_selfint_native, "detect_self_intersections", lambda *a, **kw: fake_trunc)
    with pytest.raises(RuntimeError, match="truncated"):
        ms.self_intersections(v_cross, f_cross, return_pairs=True, backend="cpp")
    fake_big = _selfint_native.SelfIntResult(
        n_hits=_selfint_native._MAX_WITNESSES_CAP + 1,
        n_coplanar=0,
        witness_pairs=np.zeros((256, 2), dtype=np.int64),
        witness_kinds=np.ones((256,), dtype=np.int32),
    )
    monkeypatch.setattr(_selfint_native, "detect_self_intersections", lambda *a, **kw: fake_big)
    with pytest.raises(ValueError, match="witness"):
        ms.self_intersections(v_cross, f_cross, return_pairs=True, backend="cpp")
    assert ms.self_intersections(v_cross, f_cross, return_pairs=True, backend="auto")[:2] == (1, 0)

    # Explicit numpy & bvh NEVER invoke _selfint_native.detect_self_intersections
    def _forbid_native(*_args, **_kwargs):
        raise AssertionError("native selfint must not be called for explicit numpy/bvh")

    orig_sub = _selfint_native.detect_self_intersections_subset
    monkeypatch.setattr(_selfint_native, "detect_self_intersections", _forbid_native)
    monkeypatch.setattr(_selfint_native, "detect_self_intersections_subset", _forbid_native)
    assert ms.self_intersections(v_cross, f_cross, backend="numpy", check_patch=True) == (1, 0)
    assert ms.self_intersections(v_cross, f_cross, backend="bvh", check_patch=True) == (1, 0)
    assert ms.self_intersections(v_cross, f_cross, query=np.array([0]), backend="numpy", check_patch=True) == (1, 0)
    assert ms.self_intersections(v_cross, f_cross, query=np.array([0]), backend="bvh", check_patch=True) == (1, 0)
    monkeypatch.setattr(_selfint_native, "detect_self_intersections", orig_det)
    # Subset query with backend="auto" / "cpp" matches pure Python oracle via native subset kernel
    monkeypatch.setattr(_selfint_native, "detect_self_intersections_subset", orig_sub)
    assert ms.self_intersections(v_cross, f_cross, query=np.array([0]), backend="auto", check_patch=True) == (1, 0)
    assert ms.self_intersections(v_cross, f_cross, query=np.array([0]), backend="cpp", check_patch=True) == (1, 0)


# ---------------------------------------------------------------------------
# 5. Real-case parity & end-to-end surgical guide build speed benchmark
# ---------------------------------------------------------------------------

def test_real_cases_parity_and_surgical_guide_benchmark(
    native_libs: Tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir = _resolve_demo_bundle_dir()
    if bundle_dir is None:
        pytest.skip("IMPLANTVN_DEMO_BUNDLE_DIR not available in this environment")
    bvh_lib, si_lib = native_libs
    monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(bundle_dir))

    from ivn import guide_pipeline as gp

    rng = np.random.default_rng(55)
    has_vtk = ms.vtk_available()

    for key in ("real_lower", "real_upper"):
        c = _prepare_real_case(key)
        V, F = c["V"], c["F"]

        # 1) Distance parity & speedup on real IOS mesh
        lo = V.min(axis=0) - 3.0
        hi = V.max(axis=0) + 3.0
        queries = np.ascontiguousarray(rng.uniform(lo, hi, size=(10_000, 3)), dtype=np.float64)

        _clear_wiring_caches(monkeypatch)
        monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
        t0 = time.perf_counter()
        d_py = mo.unsigned_distance_to_mesh(V, F, queries)
        dt_d_py = time.perf_counter() - t0
        ma_py, mall_py = mo._min_unsigned_distance_pair(V, F, queries[:5000], queries[5000:])

        _clear_wiring_caches(monkeypatch)
        monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
        monkeypatch.setenv("IVN_BVH_LIB", str(bvh_lib))
        t0 = time.perf_counter()
        d_cpp = mo.unsigned_distance_to_mesh(V, F, queries)
        dt_d_cpp = time.perf_counter() - t0
        ma_cpp, mall_cpp = mo._min_unsigned_distance_pair(V, F, queries[:5000], queries[5000:])

        d_err = float(np.max(np.abs(d_cpp - d_py)))
        assert d_err <= 1e-12, f"{key} distance max_abs_err={d_err}"
        assert abs(ma_cpp - ma_py) <= 1e-12 and abs(mall_cpp - mall_py) <= 1e-12

        # 2) Self-intersection parity & speedup on real IOS mesh (full mesh, check_patch=True)
        _clear_wiring_caches(monkeypatch)
        monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
        t0 = time.perf_counter()
        si_py = ms.self_intersections(V, F, check_patch=True, return_pairs=True)
        dt_si_py = time.perf_counter() - t0

        _clear_wiring_caches(monkeypatch)
        monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
        monkeypatch.setenv("IVN_SELFINT_LIB", str(si_lib))
        t0 = time.perf_counter()
        si_cpp = ms.self_intersections(V, F, check_patch=True, return_pairs=True)
        dt_si_cpp = time.perf_counter() - t0

        assert si_cpp[:2] == si_py[:2], f"{key} selfint counts mismatch: {si_cpp[:2]} vs {si_py[:2]}"
        assert np.array_equal(_sort_pairs(si_cpp[2]), _sort_pairs(si_py[2])), f"{key} selfint pairs mismatch"

        print(
            f"\n[S3-PERF-4b-5b REAL] {key} (V={len(V)}, F={len(F)}):\n"
            f"  unsigned_dist(10k): Python={dt_d_py:.3f}s | C++17={dt_d_cpp:.3f}s "
            f"({dt_d_py / max(dt_d_cpp, 1e-9):.1f}x) | max_err={d_err:.2e} mm\n"
            f"  self_int(full,cp) : Python={dt_si_py:.3f}s | C++17={dt_si_cpp:.3f}s "
            f"({dt_si_py / max(dt_si_cpp, 1e-9):.1f}x) | hits={si_cpp[0]}, cops={si_cpp[1]}",
            flush=True,
        )

        # 3) End-to-end run_guide_from_pose (when VTK present, matching test_s2_5)
        #    AND pure-Python/C++ closed-IOS build_guide_body timing benchmark
        if has_vtk:
            plan = c["plan"]
            prm = c["prm"]
            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                preview_preset = _write_preview_preset(td_path)

                _clear_wiring_caches(monkeypatch)
                monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
                t0 = time.perf_counter()
                r_py = gp.run_guide_from_pose(
                    V, F,
                    platform_lps=plan.platform_lps, axis_lps=plan.axis_lps,
                    diameter_mm=plan.diameter_mm, length_mm=plan.length_mm,
                    teeth_points_lps=c["teeth"], jaw=c["jaw"],
                    output_dir=td_path / f"{key}_py",
                    spacing_mm=gp.PREVIEW_SPACING_MM,
                    site_params=prm,
                    guide_preset_path=preview_preset,
                    reference_up_lps=c["ref_up"],
                )
                dt_g_py = time.perf_counter() - t0

                _clear_wiring_caches(monkeypatch)
                monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
                monkeypatch.setenv("IVN_BVH_LIB", str(bvh_lib))
                monkeypatch.setenv("IVN_SELFINT_LIB", str(si_lib))
                t0 = time.perf_counter()
                r_cpp = gp.run_guide_from_pose(
                    V, F,
                    platform_lps=plan.platform_lps, axis_lps=plan.axis_lps,
                    diameter_mm=plan.diameter_mm, length_mm=plan.length_mm,
                    teeth_points_lps=c["teeth"], jaw=c["jaw"],
                    output_dir=td_path / f"{key}_cpp",
                    spacing_mm=gp.PREVIEW_SPACING_MM,
                    site_params=prm,
                    guide_preset_path=preview_preset,
                    reference_up_lps=c["ref_up"],
                )
                dt_g_cpp = time.perf_counter() - t0
                assert np.array_equal(r_cpp.guide.body.vertices, r_py.guide.body.vertices)
                assert np.array_equal(r_cpp.guide.body.faces, r_py.guide.body.faces)
                gap_py = r_py.guide.body.checks["min_gap_mm"]
                gap_cpp = r_cpp.guide.body.checks["min_gap_mm"]
                assert abs(gap_cpp - gap_py) <= 1e-12
                print(
                    f"  guide_e2e(vtk,0.38): Python={dt_g_py:.2f}s | C++17={dt_g_cpp:.2f}s "
                    f"({dt_g_py / max(dt_g_cpp, 1e-9):.2f}x) | gap_diff={abs(gap_cpp - gap_py):.2e}\n"
                    f"    py_timings ={r_py.metadata.get('timings_s')}\n"
                    f"    cpp_timings={r_cpp.metadata.get('timings_s')}",
                    flush=True,
                )

    # 4) Portable end-to-end build_guide_body timing benchmark (runs with OR without VTK)
    vb, fb = _icosphere(5.0, 3)  # 1280 faces
    vb = vb + np.array([0.0, 0.0, 5.0])
    fp = gb.FootprintSpec([(-7.0, -7.0), (7.0, -7.0), (7.0, 7.0), (-7.0, 7.0)], (0, 0, 0), (0, 0, 1), -6.0, 6.0)
    plan_s = ImplantPlan("standard", 4.0, 10.0, (9.5, 0.0, 4.0), (0.0, 0.0, 1.0), "none")
    sp_s = place_sleeve(plan_s, SleeveSpec(3.0, 8.0, 6.0, 0.0))

    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "0")
    t0 = time.perf_counter()
    res_py = gb.build_guide_body(
        vb, fb, footprint=fp, sleeves=[sp_s], thickness_mm=2.0, offset_mm=0.4, spacing_mm=0.35,
        bore_gap_mm=0.4, undercut="block", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
    )
    dt_gb_py = time.perf_counter() - t0

    _clear_wiring_caches(monkeypatch)
    monkeypatch.setenv("IVN_USE_NATIVE_CPP", "1")
    monkeypatch.setenv("IVN_BVH_LIB", str(bvh_lib))
    monkeypatch.setenv("IVN_SELFINT_LIB", str(si_lib))
    t0 = time.perf_counter()
    res_cpp = gb.build_guide_body(
        vb, fb, footprint=fp, sleeves=[sp_s], thickness_mm=2.0, offset_mm=0.4, spacing_mm=0.35,
        bore_gap_mm=0.4, undercut="block", axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
    )
    dt_gb_cpp = time.perf_counter() - t0

    assert np.array_equal(res_cpp.vertices, res_py.vertices)
    assert np.array_equal(res_cpp.faces, res_py.faces)
    assert abs(res_cpp.checks["min_gap_mm"] - res_py.checks["min_gap_mm"]) <= 1e-12
    assert res_cpp.checks["surface_stages"]["block_out"]["self_intersections"] == 0
    print(
        f"\n[S3-PERF-4b-5b GUIDE_BODY] icosphere(1280F, sp=0.35mm): "
        f"Python={dt_gb_py:.3f}s | C++17={dt_gb_cpp:.3f}s ({dt_gb_py / max(dt_gb_cpp, 1e-9):.2f}x)",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 6. Python 3.9 AST cleanliness & zero bare except: pass
# ---------------------------------------------------------------------------

def test_python39_ast_and_no_bare_except_pass() -> None:
    for rel in PY_FILES_IN_SCOPE:
        path = REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path), feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"bare except in {rel}:{node.lineno}"
                assert not (len(node.body) == 1 and isinstance(node.body[0], ast.Pass)), (
                    f"except: pass in {rel}:{node.lineno}"
                )
