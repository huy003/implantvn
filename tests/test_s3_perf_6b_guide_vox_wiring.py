"""Tests for S3-PERF-6b: wiring native C++17 ivn_guide_vox into ivn/guide_body.py.

Verifies:
- Native vs Python/VTK topological and geometric parity (single-sleeve, multi-sleeve
  with lip/stepped seats/window, and inflated-housing seat path).
- Bitwise deterministic reproducibility across repeated native builds.
- Explicit disable toggle (IVN_DISABLE_NATIVE_GUIDE_VOX=1/true/yes/on), missing or
  broken library fallback, mid-build GuideVoxUnavailableError fallback, explicit
  iso_method="flying_edges" preservation, and fail-closed native boundary errors.
- SE(3) invariance (pure 1000 mm translation and arbitrary rotation + 1000 mm).
- Wall-clock speedup of native C++17 Kuhn Marching Tetrahedra + CSG over Python.
- Python 3.9 AST cleanliness of ivn/guide_body.py.
"""
from __future__ import annotations

import ast
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Tuple

import numpy as np
import pytest

from ivn import _guide_vox_native as gv
from ivn.decision.model import ImplantPlan
from ivn.guide import LipSpec, SleeveSpec, place_sleeve
from ivn.guide_body import (
    FootprintSpec,
    GuideBodyError,
    SleeveSeatSpec,
    WindowSpec,
    build_guide_body,
    clear_sdf_cache,
    default_opening_radius,
)
from ivn.mesh_offset import min_unsigned_distance_to_mesh, vtk_available
from ivn.mesh_ops import mesh_topology_report

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_SCRIPT = REPO_ROOT / "native" / "ivn_guide_vox" / "build_guide_vox.py"
GUIDE_BODY_PY = REPO_ROOT / "ivn" / "guide_body.py"

S = 0.25
OFF = 0.4
THK = 2.0
BORE_GAP = 0.4
BOUND = math.sqrt(3.0) / 2.0 * S


def _load_build_module():
    spec = importlib.util.spec_from_file_location("ivn_build_guide_vox_s3_6b", str(BUILD_SCRIPT))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_cxx_compiler() -> bool:
    if sys.platform == "win32":
        return any(shutil.which(c) is not None for c in ("cl", "cl.exe", "g++", "clang++"))
    return any(shutil.which(c) is not None for c in ("clang++", "g++"))


@pytest.fixture(scope="module")
def vox_lib_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    env_lib = os.environ.get("IVN_GUIDE_VOX_LIB")
    if env_lib:
        cand = Path(env_lib).expanduser()
        if cand.is_file() and gv.guide_vox_available(lib_path=cand):
            return cand.resolve()
    if not _has_cxx_compiler():
        pytest.skip("No C++17 compiler available on host")
    build_mod = _load_build_module()
    out_dir = tmp_path_factory.mktemp("ivn_guide_vox_6b")
    arch = "universal" if (sys.platform == "darwin" and shutil.which("lipo") is not None) else "native"
    try:
        lib_path = build_mod.build_guide_vox(out_dir=out_dir, arch=arch)
    except build_mod.GuideVoxBuildError as exc:
        if "libxcrun" in str(exc):
            pytest.skip("C++17 toolchain incompatible with Rosetta PythonSlicer; set IVN_GUIDE_VOX_LIB to universal binary")
        raise
    assert lib_path.is_file() and lib_path.stat().st_size > 0
    return lib_path


def _box_mesh(hx: float = 5.0, hy: float = 5.0, z0: float = 0.0, z1: float = 10.0) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [[x, y, z] for x in (-hx, hx) for y in (-hy, hy) for z in (z0, z1)],
        dtype=np.float64,
    )
    quads = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    faces = []
    for a, b, c, d in quads:
        faces.append((a, b, c))
        faces.append((a, c, d))
    f = np.asarray(faces, dtype=np.int64)
    cen = v.mean(axis=0)
    for i, (a, b, c) in enumerate(f):
        if float(np.cross(v[b] - v[a], v[c] - v[a]) @ (v[a] - cen)) < 0.0:
            f[i] = (a, c, b)
    return v, f


def _default_footprint(half: float = 8.0, w: Tuple[float, float] = (-6.0, 6.0)) -> FootprintSpec:
    return FootprintSpec(
        [(-half, -half), (half, -half), (half, half), (-half, half)],
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        w[0],
        w[1],
    )


def _sleeve(
    x: float = 10.5,
    y: float = 0.0,
    z: float = 4.0,
    inner: float = 3.0,
    outer: float = 8.0,
    height: float = 6.0,
    axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    lip: LipSpec | None = None,
):
    plan = ImplantPlan("standard", 4.0, 10.0, (x, y, z), axis, "none")
    return place_sleeve(plan, SleeveSpec(inner, outer, height, 0.0, lip=lip))


def _rot_matrix(axis: Tuple[float, float, float], angle_rad: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    ux, uy, uz = u
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3) * c + s * k + (1.0 - c) * np.outer(u, u)


def _transform_sleeve(sp, rot: np.ndarray, trans: np.ndarray):
    def _tp(pt):
        q = rot @ np.asarray(pt, dtype=np.float64) + trans
        return (float(q[0]), float(q[1]), float(q[2]))

    ax = rot @ np.asarray(sp.axis_lps, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    plan = ImplantPlan("standard", 4.0, 10.0, _tp(sp.platform_lps), (float(ax[0]), float(ax[1]), float(ax[2])), "none")
    return place_sleeve(plan, sp.sleeve)


def _transform_window(wsp: WindowSpec, rot: np.ndarray, trans: np.ndarray) -> WindowSpec:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rot @ wsp.matrix_lps[:3, :3]
    m[:3, 3] = rot @ wsp.matrix_lps[:3, 3] + trans
    return WindowSpec(m, wsp.size_mm)


def _enable_native(monkeypatch: pytest.MonkeyPatch, lib_path: Path) -> None:
    monkeypatch.setenv("IVN_GUIDE_VOX_LIB", str(lib_path))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_GUIDE_VOX", raising=False)


def _disable_native(monkeypatch: pytest.MonkeyPatch, value: str = "1") -> None:
    monkeypatch.setenv("IVN_DISABLE_NATIVE_GUIDE_VOX", value)


def _canonical_oriented_triangle_diff(
    vn: np.ndarray,
    fn: np.ndarray,
    vp: np.ndarray,
    fp: np.ndarray,
    *,
    v_tol: float,
) -> Tuple[int, float]:
    """Return ``(symmetric_diff_count, max_vertex_dist)`` of oriented triangle sets."""
    from scipy.spatial import cKDTree

    assert vn.shape == vp.shape, f"vertex shape mismatch: native={vn.shape} vs py={vp.shape}"
    assert fn.shape == fp.shape, f"face shape mismatch: native={fn.shape} vs py={fp.shape}"
    if vn.shape[0] == 0 and fn.shape[0] == 0:
        return 0, 0.0
    dists, idx = cKDTree(vp).query(vn)
    assert int(np.unique(idx).shape[0]) == int(vp.shape[0]), "vertex match is not a 1-to-1 bijection"
    max_v_diff = float(np.max(dists))
    assert max_v_diff <= v_tol, f"max vertex mismatch {max_v_diff:.3e} > {v_tol:.3e}"

    def _canon_set(faces: np.ndarray) -> set:
        out = set()
        for a, b, c in faces:
            ia, ib, ic = int(a), int(b), int(c)
            if ib <= ia and ib <= ic:
                out.add((ib, ic, ia))
            elif ic <= ia and ic <= ib:
                out.add((ic, ia, ib))
            else:
                out.add((ia, ib, ic))
        return out

    sn = _canon_set(idx[fn])
    sp = _canon_set(fp)
    assert len(sn) == int(fn.shape[0]), "duplicate oriented triangles in native mesh"
    assert len(sp) == int(fp.shape[0]), "duplicate oriented triangles in Python mesh"
    return len(sn.symmetric_difference(sp)), max_v_diff


def _assert_watertight_result(res, expected_genus: int) -> None:
    rep = mesh_topology_report(res.vertices, res.faces)
    assert rep.is_closed_manifold is True
    assert rep.n_components == 1
    assert rep.n_zero_area_faces == 0
    assert rep.signed_volume is not None and rep.signed_volume > 0.0
    assert rep.genus == expected_genus
    assert res.checks["closed_manifold"] is True
    assert res.checks["n_components"] == 1
    assert res.checks["genus"] == expected_genus
    assert res.checks["signed_volume_mm3"] == pytest.approx(float(rep.signed_volume), rel=1e-12, abs=1e-12)
    assert res.checks["min_gap_mm"] >= res.checks["gap_required_mm"] - res.checks["tolerance_mm"]
    assert res.checks["min_thickness_mm"] >= res.checks["thickness_required_mm"] - res.checks["thickness_tolerance_mm"]
    for r_exact, r_nom in zip(res.checks["bore_rho_exact_min_mm"], res.checks["bore_radius_nominal_mm"]):
        assert r_exact >= r_nom - res.checks["tolerance_mm"]


# ---------------------------------------------------------------------------- AST check


def test_guide_body_python39_ast_clean() -> None:
    src = GUIDE_BODY_PY.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(GUIDE_BODY_PY), feature_version=(3, 9))
    assert isinstance(tree, ast.Module)


# ---------------------------------------------------------------------------- Parity & Determinism


def test_native_vs_python_single_sleeve_parity_and_determinism(
    monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path
) -> None:
    v, f = _box_mesh()
    kw = dict(
        footprint=_default_footprint(),
        sleeves=[_sleeve()],
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=S,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
    )

    _disable_native(monkeypatch)
    py_res = build_guide_body(v, f, iso_method="marching_tets", **kw)
    assert py_res.checks["guide_vox_native"] is False
    assert py_res.checks["csg_backend"] == "python"
    assert py_res.checks["iso_backend"] == "python_marching_tets"
    assert py_res.checks["iso_method"] == "marching_tets"

    _enable_native(monkeypatch, vox_lib_path)
    nat_auto = build_guide_body(v, f, **kw)
    nat_a = build_guide_body(v, f, iso_method="marching_tets", **kw)
    nat_b = build_guide_body(v, f, iso_method="marching_tets", **kw)

    assert nat_auto.checks["guide_vox_native"] is True
    assert nat_auto.checks["csg_backend"] == "native_cpp"
    if vtk_available():
        assert nat_auto.checks["iso_method"] == "flying_edges"
        assert nat_auto.checks["iso_backend"] == "vtk_flying_edges"
    else:
        assert nat_auto.checks["iso_method"] == "marching_tets"
        assert nat_auto.checks["iso_backend"] == "native_cpp"

    assert nat_a.checks["guide_vox_native"] is True
    assert nat_a.checks["csg_backend"] == "native_cpp"
    assert nat_a.checks["iso_backend"] == "native_cpp"
    assert nat_a.checks["iso_method"] == "marching_tets"

    # Bitwise determinism
    assert nat_a.vertices.tobytes() == nat_b.vertices.tobytes()
    assert nat_a.faces.tobytes() == nat_b.faces.tobytes()
    assert nat_a.checks["mesh_sha256"] == nat_b.checks["mesh_sha256"]

    # Watertight 2-manifold invariants
    _assert_watertight_result(py_res, expected_genus=1)
    _assert_watertight_result(nat_a, expected_genus=1)

    # Tight geometric parity vs Python marching_tets
    vol_py = float(py_res.checks["signed_volume_mm3"])
    vol_nat = float(nat_a.checks["signed_volume_mm3"])
    assert abs(vol_nat - vol_py) / vol_py < 1e-3
    assert abs(nat_a.checks["surface_area_mm2"] - py_res.checks["surface_area_mm2"]) / py_res.checks["surface_area_mm2"] < 1e-3
    assert abs(nat_a.checks["min_gap_mm"] - py_res.checks["min_gap_mm"]) < 1e-2
    assert abs(nat_a.checks["min_thickness_mm"] - py_res.checks["min_thickness_mm"]) < 1e-2
    assert abs(nat_a.checks["bore_rho_exact_min_mm"][0] - py_res.checks["bore_rho_exact_min_mm"][0]) < 1e-2

    # Symmetric vertex-to-surface discrepancy
    d_n2p = float(min_unsigned_distance_to_mesh(py_res.vertices, py_res.faces, nat_a.vertices))
    d_p2n = float(min_unsigned_distance_to_mesh(nat_a.vertices, nat_a.faces, py_res.vertices))
    assert d_n2p < 1e-2 and d_p2n < 1e-2

    if vtk_available():
        _disable_native(monkeypatch)
        fe_res = build_guide_body(v, f, iso_method="flying_edges", **kw)
        assert fe_res.checks["guide_vox_native"] is False
        assert fe_res.checks["iso_backend"] == "vtk_flying_edges"
        _assert_watertight_result(fe_res, expected_genus=1)
        vol_fe = float(fe_res.checks["signed_volume_mm3"])
        assert abs(vol_nat - vol_fe) / vol_fe < 1e-2


@pytest.mark.parametrize("use_opening", [False, True])
def test_native_vs_python_multi_sleeve_lip_seat_window_parity(
    monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path, use_opening: bool
) -> None:
    v, f = _box_mesh(hx=7.0, hy=6.0, z0=0.0, z1=10.0)
    fp = _default_footprint(half=10.0, w=(-6.5, 6.0))
    sp0 = _sleeve(
        x=13.5,
        y=0.0,
        z=6.0,
        inner=3.0,
        outer=10.0,
        height=3.5,
        lip=LipSpec(12.0, 2.5),
    )
    seat0 = SleeveSeatSpec(5.2, 3.4, "coronal", 3.0)
    sp1 = _sleeve(
        x=-13.5,
        y=0.0,
        z=6.0,
        inner=3.0,
        outer=10.0,
        height=3.5,
        lip=LipSpec(12.0, 2.5),
    )
    seat1 = SleeveSeatSpec(5.2, 3.4, "apical", 3.0)
    win_mat = np.eye(4, dtype=np.float64)
    win_mat[:3, 3] = (0.0, 0.0, -1.4)
    wins = [WindowSpec(win_mat, (4.0, 4.0, 10.0))]
    open_r = default_opening_radius(THK, S) if use_opening else None
    kw = dict(
        footprint=fp,
        sleeves=[sp0, sp1],
        seats=[seat0, seat1],
        windows=wins,
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=S,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
        opening_radius_mm=open_r,
        final_opening=True,
    )

    _disable_native(monkeypatch)
    py_res = build_guide_body(v, f, iso_method="marching_tets", **kw)
    _assert_watertight_result(py_res, expected_genus=3)

    _enable_native(monkeypatch, vox_lib_path)
    nat_res = build_guide_body(v, f, iso_method="marching_tets", **kw)
    _assert_watertight_result(nat_res, expected_genus=3)

    assert nat_res.checks["guide_vox_native"] is True
    assert nat_res.checks["csg_backend"] == "native_cpp"
    assert nat_res.checks["iso_backend"] == "native_cpp"
    assert nat_res.checks["iso_method"] == "marching_tets"

    vol_py = float(py_res.checks["signed_volume_mm3"])
    vol_nat = float(nat_res.checks["signed_volume_mm3"])
    assert nat_res.vertices.shape == py_res.vertices.shape
    assert nat_res.faces.shape == py_res.faces.shape
    assert abs(vol_nat - vol_py) / vol_py < 1e-5
    assert abs(nat_res.checks["min_gap_mm"] - py_res.checks["min_gap_mm"]) < 0.05
    tmin_py = float(py_res.checks["min_thickness_mm"])
    tmin_nat = float(nat_res.checks["min_thickness_mm"])
    assert abs(tmin_nat - tmin_py) < 1e-9, (
        f"use_opening={use_opening}: tmin_nat={tmin_nat:.12f} vs tmin_py={tmin_py:.12f} "
        f"(delta={abs(tmin_nat - tmin_py):.3e})"
    )
    for r_n, r_p in zip(nat_res.checks["bore_rho_exact_min_mm"], py_res.checks["bore_rho_exact_min_mm"]):
        assert abs(r_n - r_p) < 0.05
    for s_n, s_p in zip(nat_res.checks["seats"], py_res.checks["seats"]):
        assert abs(s_n["seat_radius_min_mm"] - s_p["seat_radius_min_mm"]) < 0.05
    assert nat_res.checks["windows"][0]["min_signed_distance_mm"] >= -nat_res.checks["tolerance_mm"]

    # Strict canonical oriented triangle-set parity (S3-PERF-14a / Opus P2-1),
    # plus symmetric nearest-vertex and surface-to-surface parity regression gate
    # (guards against missing local housing cap before _smooth_opening, which caused 0.1533 mm drift).
    from scipy.spatial import cKDTree
    from ivn.mesh_offset import unsigned_distance_to_mesh

    tri_diff, max_v_diff = _canonical_oriented_triangle_diff(
        nat_res.vertices, nat_res.faces, py_res.vertices, py_res.faces, v_tol=1e-4
    )
    assert tri_diff == 0, (
        f"use_opening={use_opening}: {tri_diff} differing oriented triangles (max_v_diff={max_v_diff:.3e} mm)"
    )

    sym_nn_max = float(
        max(
            cKDTree(py_res.vertices).query(nat_res.vertices)[0].max(),
            cKDTree(nat_res.vertices).query(py_res.vertices)[0].max(),
        )
    )
    sym_surf_max = float(
        max(
            unsigned_distance_to_mesh(py_res.vertices, py_res.faces, nat_res.vertices).max(),
            unsigned_distance_to_mesh(nat_res.vertices, nat_res.faces, py_res.vertices).max(),
        )
    )
    assert sym_nn_max < 1e-4, f"use_opening={use_opening}: sym_nn_max={sym_nn_max:.6e} mm"
    assert sym_surf_max < 1e-4, f"use_opening={use_opening}: sym_surf_max={sym_surf_max:.6e} mm"


def test_native_iso_with_inflated_unflanged_seat_matches_python(
    monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path
) -> None:
    """Matches the real_lower/real_upper config: unflanged seat + morphological opening."""
    v, f = _box_mesh(hx=5.0, hy=5.0, z0=0.0, z1=10.0)
    sp = _sleeve(x=11.5, z=4.0, inner=3.0, outer=10.0, height=6.0, lip=None)
    seat = SleeveSeatSpec(5.2, 3.4, "coronal", 3.0)
    open_r = default_opening_radius(THK, S)
    kw = dict(
        footprint=_default_footprint(),
        sleeves=[sp],
        seats=[seat],
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=S,
        bore_gap_mm=BORE_GAP,
        undercut="block",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
        opening_radius_mm=open_r,
        final_opening=True,
    )

    _disable_native(monkeypatch)
    py_res = build_guide_body(v, f, iso_method="marching_tets", **kw)
    _assert_watertight_result(py_res, expected_genus=1)

    _enable_native(monkeypatch, vox_lib_path)
    nat_res = build_guide_body(v, f, iso_method="marching_tets", **kw)
    _assert_watertight_result(nat_res, expected_genus=1)

    assert nat_res.checks["guide_vox_native"] is True
    assert nat_res.checks["csg_backend"] == "python_inflated"
    assert nat_res.checks["iso_backend"] == "native_cpp"
    assert nat_res.checks["iso_method"] == "marching_tets"
    vol_py = float(py_res.checks["signed_volume_mm3"])
    assert abs(float(nat_res.checks["signed_volume_mm3"]) - vol_py) / vol_py < 1e-12
    tri_diff, max_v_diff = _canonical_oriented_triangle_diff(
        nat_res.vertices, nat_res.faces, py_res.vertices, py_res.faces, v_tol=1e-12
    )
    assert tri_diff == 0, f"inflated seat MT: {tri_diff} differing oriented triangles (max_v_diff={max_v_diff:.3e} mm)"
    tmin_py = float(py_res.checks["min_thickness_mm"])
    tmin_nat = float(nat_res.checks["min_thickness_mm"])
    assert abs(tmin_nat - tmin_py) < 1e-9, f"inflated seat MT: tmin delta={abs(tmin_nat - tmin_py):.3e}"


# ---------------------------------------------------------------------------- Fallback & Error Handling


def test_disable_env_toggle_forces_python_fallback(
    monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path
) -> None:
    import ivn.guide_body as gb_mod

    _enable_native(monkeypatch, vox_lib_path)
    assert gb_mod._native_guide_vox_module() is not None
    monkeypatch.setenv("IVN_DISABLE_NATIVE_GUIDE_VOX", "0")
    assert gb_mod._native_guide_vox_module() is not None
    for flag in ("1", "true", "TRUE", "yes", "on"):
        _disable_native(monkeypatch, flag)
        assert gb_mod._native_guide_vox_module() is None

    _disable_native(monkeypatch, "1")
    v, f = _box_mesh()
    res = build_guide_body(
        v, f,
        footprint=_default_footprint(),
        sleeves=[_sleeve()],
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=S,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
    )
    assert res.checks["guide_vox_native"] is False
    assert res.checks["csg_backend"] == "python"
    assert res.checks["iso_backend"] in ("vtk_flying_edges", "python_marching_tets")
    _assert_watertight_result(res, expected_genus=1)


def test_absent_or_invalid_library_falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("IVN_DISABLE_NATIVE_GUIDE_VOX", raising=False)
    missing = tmp_path / "does_not_exist.dylib"
    monkeypatch.setenv("IVN_GUIDE_VOX_LIB", str(missing))
    assert gv.guide_vox_available() is False

    v, f = _box_mesh()
    res = build_guide_body(
        v, f,
        footprint=_default_footprint(),
        sleeves=[_sleeve()],
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=S,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
    )
    assert res.checks["guide_vox_native"] is False
    assert res.checks["csg_backend"] == "python"
    _assert_watertight_result(res, expected_genus=1)


def test_mid_build_unavailable_falls_back_and_boundary_error_fails_closed(
    monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path
) -> None:
    v, f = _box_mesh()
    kw = dict(
        footprint=_default_footprint(),
        sleeves=[_sleeve()],
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=S,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
    )

    # Mid-build GuideVoxUnavailableError on marching_tets -> clean fallback to Python/VTK
    _enable_native(monkeypatch, vox_lib_path)

    def _fail_mt(*args, **kwargs):
        raise gv.GuideVoxUnavailableError("simulated dlopen drop")

    with monkeypatch.context() as mp:
        mp.setattr(gv, "marching_tets", _fail_mt)
        res = build_guide_body(v, f, iso_method="marching_tets", **kw)
        assert res.checks["csg_backend"] == "native_cpp"
        assert res.checks["iso_backend"] == "python_marching_tets"
        _assert_watertight_result(res, expected_genus=1)

    # Mid-build GuideVoxUnavailableError on eval_sleeve_csg -> clean fallback for CSG & ISO
    def _fail_csg(*args, **kwargs):
        raise gv.GuideVoxUnavailableError("simulated csg drop")

    with monkeypatch.context() as mp:
        mp.setattr(gv, "eval_sleeve_csg", _fail_csg)
        res2 = build_guide_body(v, f, **kw)
        assert res2.checks["csg_backend"] == "python"
        assert res2.checks["iso_backend"] in ("vtk_flying_edges", "python_marching_tets")
        _assert_watertight_result(res2, expected_genus=1)

    # Native ValueError (e.g. boundary touch rc=8) MUST fail closed as GuideBodyError
    def _fail_bnd(*args, **kwargs):
        raise ValueError("ivn_vox_mt_extract failed: zero-level surface touches grid boundary")

    with monkeypatch.context() as mp:
        mp.setattr(gv, "marching_tets", _fail_bnd)
        with pytest.raises(GuideBodyError, match="boundary|marching_tets"):
            build_guide_body(v, f, iso_method="marching_tets", **kw)

    # Non-closed FlyingEdges under auto mode retries native C++17 marching_tets
    if vtk_available():
        import ivn.guide_body as gb_mod
        from ivn.mesh_offset import MeshOffsetError

        real_iso_surface = gb_mod.iso_surface

        def _nonclosed_fe(*args, **kwargs):
            if kwargs.get("method") == "flying_edges":
                raise MeshOffsetError("iso-surface (flying_edges) không kín/không đa tạp")
            return real_iso_surface(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(gb_mod, "iso_surface", _nonclosed_fe)
            retry_res = build_guide_body(v, f, **kw)
            assert retry_res.checks["iso_method"] == "marching_tets"
            assert retry_res.checks["iso_backend"] == "native_cpp"
            _assert_watertight_result(retry_res, expected_genus=1)

    # Explicit iso_method="flying_edges" is never hijacked by native marching_tets
    if vtk_available():
        fe = build_guide_body(v, f, iso_method="flying_edges", **kw)
        assert fe.checks["iso_method"] == "flying_edges"
        assert fe.checks["iso_backend"] == "vtk_flying_edges"
        assert fe.checks["csg_backend"] == "native_cpp"
    else:
        with pytest.raises(GuideBodyError, match="vtk"):
            build_guide_body(v, f, iso_method="flying_edges", **kw)


# ---------------------------------------------------------------------------- SE(3) Invariance


def test_se3_invariance_1000mm(monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path) -> None:
    _enable_native(monkeypatch, vox_lib_path)
    v0, f0 = _box_mesh(hx=5.0, hy=5.0, z0=0.0, z1=10.0)
    fp0 = _default_footprint()
    sp0 = _sleeve(x=10.5, z=4.0, inner=3.0, outer=8.0, height=6.0)
    wm = np.eye(4, dtype=np.float64)
    wm[:3, 3] = (0.0, 0.0, -1.4)
    w0 = WindowSpec(wm, (4.0, 4.0, 8.0))
    kw = dict(
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=S,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
        iso_method="marching_tets",
    )

    r0 = build_guide_body(v0, f0, footprint=fp0, sleeves=[sp0], windows=[w0], **kw)
    _assert_watertight_result(r0, expected_genus=2)

    # 1. Pure 1000 mm translation (exact grid invariance)
    t_only = np.array([1000.0, -650.0, 420.0], dtype=np.float64)
    r_tr = build_guide_body(
        v0 + t_only,
        f0,
        footprint=FootprintSpec(
            fp0.polygon_uv_mm,
            fp0.origin_lps + t_only,
            fp0.insertion_axis_lps,
            fp0.w_min_mm,
            fp0.w_max_mm,
            u_axis_lps=fp0.u_axis_lps,
        ),
        sleeves=[_transform_sleeve(sp0, np.eye(3), t_only)],
        windows=[_transform_window(w0, np.eye(3), t_only)],
        **kw,
    )
    _assert_watertight_result(r_tr, expected_genus=2)
    assert abs(r_tr.checks["signed_volume_mm3"] - r0.checks["signed_volume_mm3"]) / r0.checks["signed_volume_mm3"] < 1e-6
    assert abs(r_tr.checks["min_gap_mm"] - r0.checks["min_gap_mm"]) < 1e-6
    assert abs(r_tr.checks["min_thickness_mm"] - r0.checks["min_thickness_mm"]) < 1e-6
    assert abs(r_tr.checks["bore_rho_exact_min_mm"][0] - r0.checks["bore_rho_exact_min_mm"][0]) < 1e-6

    # 2. Full rigid SE(3) rotation + 1000 mm translation
    rot = _rot_matrix((0.37, -0.58, 0.72), 0.93)
    trans = np.array([600.0, -520.0, 610.0], dtype=np.float64)
    assert float(np.linalg.norm(trans)) > 990.0
    v1 = v0 @ rot.T + trans
    fp1 = FootprintSpec(
        fp0.polygon_uv_mm,
        rot @ fp0.origin_lps + trans,
        rot @ fp0.insertion_axis_lps,
        fp0.w_min_mm,
        fp0.w_max_mm,
        u_axis_lps=rot @ fp0.u_axis_lps,
    )
    r1 = build_guide_body(
        v1,
        f0,
        footprint=fp1,
        sleeves=[_transform_sleeve(sp0, rot, trans)],
        windows=[_transform_window(w0, rot, trans)],
        **kw,
    )
    _assert_watertight_result(r1, expected_genus=2)
    assert r1.checks["guide_vox_native"] is True
    assert abs(r1.checks["signed_volume_mm3"] - r0.checks["signed_volume_mm3"]) / r0.checks["signed_volume_mm3"] < 1e-3
    assert abs(r1.checks["surface_area_mm2"] - r0.checks["surface_area_mm2"]) / r0.checks["surface_area_mm2"] < 1e-3
    assert abs(r1.checks["min_gap_mm"] - r0.checks["min_gap_mm"]) < BOUND
    assert abs(r1.checks["min_thickness_mm"] - r0.checks["min_thickness_mm"]) < BOUND
    assert abs(r1.checks["bore_rho_exact_min_mm"][0] - r0.checks["bore_rho_exact_min_mm"][0]) < BOUND


# ---------------------------------------------------------------------------- Speedup


def test_native_guide_body_speedup(monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path) -> None:
    v, f = _box_mesh(hx=5.0, hy=5.0, z0=0.0, z1=10.0)
    s_bench = 0.25
    kw = dict(
        footprint=_default_footprint(),
        sleeves=[_sleeve()],
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=s_bench,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
        iso_method="marching_tets",
    )

    # Warm SDF cache once so both runs measure CSG + ISO apples-to-apples
    clear_sdf_cache()
    _enable_native(monkeypatch, vox_lib_path)
    _ = build_guide_body(v, f, **kw)

    _disable_native(monkeypatch)
    t0 = time.perf_counter()
    py_res = build_guide_body(v, f, **kw)
    py_total = time.perf_counter() - t0

    _enable_native(monkeypatch, vox_lib_path)
    t0 = time.perf_counter()
    nat_res = build_guide_body(v, f, **kw)
    nat_total = time.perf_counter() - t0

    extract_speedup = py_res.timings_s["iso_extract"] / max(nat_res.timings_s["iso_extract"], 1e-6)
    iso_speedup = py_res.timings_s["iso"] / max(nat_res.timings_s["iso"], 1e-6)
    csg_speedup = py_res.timings_s["tubes_bores"] / max(nat_res.timings_s["tubes_bores"], 1e-6)
    print(
        f"\n[S3-PERF-6b BENCH grid={nat_res.grid_shape} vox={int(np.prod(nat_res.grid_shape))}] "
        f"iso_extract: py={py_res.timings_s['iso_extract']:.3f}s vs native={nat_res.timings_s['iso_extract']:.3f}s ({extract_speedup:.1f}x) | "
        f"iso_self_int: py={py_res.timings_s['iso_self_int']:.3f}s vs native={nat_res.timings_s['iso_self_int']:.3f}s | "
        f"iso(total): py={py_res.timings_s['iso']:.3f}s vs native={nat_res.timings_s['iso']:.3f}s ({iso_speedup:.1f}x) | "
        f"tubes_bores: py={py_res.timings_s['tubes_bores']:.3f}s vs native={nat_res.timings_s['tubes_bores']:.3f}s ({csg_speedup:.1f}x) | "
        f"total(sdf_cached): py={py_total:.3f}s vs native={nat_total:.3f}s"
    )
    assert nat_res.checks["iso_backend"] == "native_cpp"
    assert nat_res.checks["csg_backend"] == "native_cpp"
    assert py_res.checks["iso_backend"] == "python_marching_tets"
    assert extract_speedup > 2.0, f"Expected >2x native marching_tets extract speedup, got {extract_speedup:.2f}x"
    assert nat_res.timings_s["iso"] < py_res.timings_s["iso"]
    assert os.environ.get("IVN_GUIDE_VOX_LIB") == str(vox_lib_path)


# ---------------------------------------------------------------------------- Adversarial Parity & Pre-Audit Regressions


def test_se3_invariance_1500mm_and_far_grid_origin(
    monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path
) -> None:
    """Verify SE(3) invariance >= 1500 mm (pure, rotated+window <= 1000/axis, and lo at 1500 mm)."""
    from ivn.mesh_offset import unsigned_distance_to_mesh

    _enable_native(monkeypatch, vox_lib_path)
    s_adv = 0.35
    b_adv = math.sqrt(3.0) / 2.0 * s_adv
    v0, f0 = _box_mesh(hx=4.0, hy=4.0, z0=0.0, z1=8.0)
    fp0 = _default_footprint(half=6.5, w=(-5.0, 5.0))
    sp0 = _sleeve(x=9.5, y=0.0, z=4.0, inner=3.0, outer=8.0, height=5.0)
    wm = np.eye(4, dtype=np.float64)
    wm[:3, :3] = _rot_matrix((0.0, 0.0, 1.0), 0.3)
    wm[:3, 3] = (0.0, 0.0, -1.4)
    w0 = WindowSpec(wm, (3.2, 3.2, 8.0))
    kw = dict(
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=s_adv,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=1e-6,
        max_grid_bound_fraction=1.0,
        iso_method="marching_tets",
    )

    r0 = build_guide_body(v0, f0, footprint=fp0, sleeves=[sp0], **kw)
    _assert_watertight_result(r0, expected_genus=1)

    # 1. Pure translation ||t|| > 2000 mm
    t_far = np.array([1500.0, -1100.0, 900.0], dtype=np.float64)
    assert float(np.linalg.norm(t_far)) > 2000.0
    r_tr = build_guide_body(
        v0 + t_far,
        f0,
        footprint=FootprintSpec(
            fp0.polygon_uv_mm,
            fp0.origin_lps + t_far,
            fp0.insertion_axis_lps,
            fp0.w_min_mm,
            fp0.w_max_mm,
            u_axis_lps=fp0.u_axis_lps,
        ),
        sleeves=[_transform_sleeve(sp0, np.eye(3), t_far)],
        **kw,
    )
    _assert_watertight_result(r_tr, expected_genus=1)
    assert abs(r_tr.checks["signed_volume_mm3"] - r0.checks["signed_volume_mm3"]) / r0.checks["signed_volume_mm3"] < 1e-6
    assert abs(r_tr.checks["min_gap_mm"] - r0.checks["min_gap_mm"]) < 1e-6
    assert abs(r_tr.checks["bore_rho_exact_min_mm"][0] - r0.checks["bore_rho_exact_min_mm"][0]) < 1e-6

    # 2. Rotation + translation ||t|| > 1550 mm (per-axis <= WINDOW_LIMIT_MM=1000) with window
    r0w = build_guide_body(v0, f0, footprint=fp0, sleeves=[sp0], windows=[w0], **kw)
    _assert_watertight_result(r0w, expected_genus=2)
    rot = _rot_matrix((0.41, -0.63, 0.66), 1.12)
    t_win = np.array([950.0, -900.0, 880.0], dtype=np.float64)
    assert float(np.linalg.norm(t_win)) > 1550.0
    r1w = build_guide_body(
        v0 @ rot.T + t_win,
        f0,
        footprint=FootprintSpec(
            fp0.polygon_uv_mm,
            rot @ fp0.origin_lps + t_win,
            rot @ fp0.insertion_axis_lps,
            fp0.w_min_mm,
            fp0.w_max_mm,
            u_axis_lps=rot @ fp0.u_axis_lps,
        ),
        sleeves=[_transform_sleeve(sp0, rot, t_win)],
        windows=[_transform_window(w0, rot, t_win)],
        **kw,
    )
    _assert_watertight_result(r1w, expected_genus=2)
    assert r1w.checks["guide_vox_native"] is True
    assert abs(r1w.checks["signed_volume_mm3"] - r0w.checks["signed_volume_mm3"]) / r0w.checks["signed_volume_mm3"] < 2e-3
    assert abs(r1w.checks["min_gap_mm"] - r0w.checks["min_gap_mm"]) < b_adv

    # 3. origin_lps=(0,0,0) with geometry and grid lo itself shifted to (1500, 1500, 1500)
    off_lo = np.array([1500.0, 1500.0, 1500.0], dtype=np.float64)
    fp_far = FootprintSpec(
        fp0.polygon_uv_mm + off_lo[:2],
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        fp0.w_min_mm + off_lo[2],
        fp0.w_max_mm + off_lo[2],
    )
    _disable_native(monkeypatch)
    py_far = build_guide_body(
        v0 + off_lo, f0, footprint=fp_far, sleeves=[_transform_sleeve(sp0, np.eye(3), off_lo)], **kw
    )
    _enable_native(monkeypatch, vox_lib_path)
    nat_far = build_guide_body(
        v0 + off_lo, f0, footprint=fp_far, sleeves=[_transform_sleeve(sp0, np.eye(3), off_lo)], **kw
    )
    _assert_watertight_result(py_far, expected_genus=1)
    _assert_watertight_result(nat_far, expected_genus=1)
    assert abs(nat_far.checks["signed_volume_mm3"] - py_far.checks["signed_volume_mm3"]) / py_far.checks["signed_volume_mm3"] < 1e-6
    assert float(unsigned_distance_to_mesh(py_far.vertices, py_far.faces, nat_far.vertices).max()) < 1e-4


def test_anisotropic_spacing_odd_dims_empty_windows_and_nonunit_tol(
    monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path
) -> None:
    from ivn.guide import SleevePlacement, _signed_distance
    from ivn.guide_body import _box_sd, _seat_sd
    from ivn.mesh_offset import unsigned_distance_to_mesh

    _enable_native(monkeypatch, vox_lib_path)
    for sh in ((23, 25, 19), (21, 17, 29), (19, 20, 21)):
        origin = (-6.1, -5.3, -4.7)
        spacing = (0.37, 0.29, 0.43)
        xs = origin[0] + np.arange(sh[0], dtype=np.float64) * spacing[0]
        ys = origin[1] + np.arange(sh[1], dtype=np.float64) * spacing[1]
        zs = origin[2] + np.arange(sh[2], dtype=np.float64) * spacing[2]
        xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
        pts = np.stack([xg.ravel(), yg.ravel(), zg.ravel()], axis=1)
        shell = _box_sd(pts, np.array([4.0, 3.5, 2.5])).reshape(sh).astype(np.float32)
        ax = np.array([0.12, -0.18, 0.976], dtype=np.float64)
        ax /= np.linalg.norm(ax)
        sp_g = gv.SleeveCSGSpec(
            (-1.0, 0.2, -1.5), tuple(ax.tolist()), 2.2, 3.0,
            lip_radius=2.8, lip_height=0.9, bore_radius=1.0,
            seat_radius=1.6, seat_shoulder=1.8, seat_opening_side="coronal",
        )
        rw = _rot_matrix((0.2, 0.3, 0.9), 0.5)
        wp_g = gv.WindowCSGSpec(
            (0.5, 1.5, 0.2), tuple(rw[:, 2].tolist()), (1.1, 1.3, 1.4),
            kind="cuboid", axis_x=tuple(rw[:, 0].tolist()), axis_y=tuple(rw[:, 1].tolist()),
        )
        nat_f = gv.eval_sleeve_csg(shell, origin, spacing, [sp_g], windows=[wp_g], n_threads=4, inplace=False)
        pl = SleevePlacement(
            SleeveSpec(2.0, 4.4, 3.0, 0.0, lip=LipSpec(5.6, 0.9)),
            tuple((-ax).tolist()), (-1.0, 0.2, -1.5), (-1.0, 0.2, -1.5),
            tuple((np.array([-1.0, 0.2, -1.5]) + 3.0 * ax).tolist()),
            tuple((np.array([-1.0, 0.2, -1.5]) + 3.9 * ax).tolist()),
        )
        wv = pts - np.array([-1.0, 0.2, -1.5])
        tv = wv @ ax
        rho = np.linalg.norm(wv - tv[:, None] * ax, axis=1)
        f_py = np.minimum(shell.astype(np.float64).ravel(), _signed_distance(pts, pl))
        f_py = np.maximum(f_py, -_box_sd((pts - np.array([0.5, 1.5, 0.2])) @ rw, np.array([1.1, 1.3, 1.4])))
        f_py = np.maximum(f_py, 1.0 - rho)
        f_py = np.maximum(f_py, -_seat_sd(rho, tv, 1.6, 1.8, "coronal")).reshape(sh).astype(np.float32)
        assert float(np.max(np.abs(nat_f - f_py))) <= 1e-5
        vn, fn = gv.marching_tets(nat_f, origin, spacing, pad_boundary=True)
        rep = mesh_topology_report(vn, fn)
        assert rep.is_closed_manifold is True and rep.n_zero_area_faces == 0

    # Empty windows=[] + odd grid_shape + axis_unit_tol=0.1 (> 1e-4) normalized cleanly
    import dataclasses

    v, f = _box_mesh(hx=4.0, hy=4.0, z0=0.0, z1=8.0)
    fp_odd = FootprintSpec([(-6.4, -6.6), (6.5, -6.4), (6.3, 6.7), (-6.2, 6.5)], (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -5.0, 4.9)
    sp_nonu = dataclasses.replace(_sleeve(x=9.5, z=4.0, inner=3.0, outer=8.0, height=5.0), axis_lps=(0.0, 0.0, 1.05))
    kw = dict(
        footprint=fp_odd,
        sleeves=[sp_nonu],
        windows=[],
        thickness_mm=THK,
        offset_mm=OFF,
        spacing_mm=0.35,
        bore_gap_mm=BORE_GAP,
        undercut="none",
        axis_unit_tol=0.1,
        max_grid_bound_fraction=1.0,
        iso_method="marching_tets",
    )
    _disable_native(monkeypatch)
    py_r = build_guide_body(v, f, **kw)
    _enable_native(monkeypatch, vox_lib_path)
    nat_r = build_guide_body(v, f, **kw)
    assert any(d % 2 == 1 for d in nat_r.grid_shape)
    assert nat_r.checks["csg_backend"] == "native_cpp"
    assert nat_r.checks["iso_backend"] == "native_cpp"
    assert nat_r.checks["windows"] == []
    _assert_watertight_result(py_r, expected_genus=1)
    _assert_watertight_result(nat_r, expected_genus=1)
    assert abs(nat_r.checks["signed_volume_mm3"] - py_r.checks["signed_volume_mm3"]) / py_r.checks["signed_volume_mm3"] < 1e-6
    assert float(unsigned_distance_to_mesh(py_r.vertices, py_r.faces, nat_r.vertices).max()) < 1e-4


def test_flush_shoulder_corrupt_dylib_and_p2_error_wrapping(
    monkeypatch: pytest.MonkeyPatch, vox_lib_path: Path, tmp_path: Path
) -> None:
    import ivn.guide_body as gb_mod
    from ivn.mesh_offset import MeshOffsetError

    v, f = _box_mesh(hx=4.0, hy=4.0, z0=0.0, z1=8.0)
    fp = _default_footprint(half=6.5, w=(-5.0, 5.0))
    sp_lip = _sleeve(x=9.5, z=4.0, inner=3.0, outer=8.0, height=3.5, lip=LipSpec(9.2, 2.0))
    s_adv = 0.35

    # 1. Flush-shoulder minimum depth boundary (2*s = 0.70 mm, total_h = 5.5 mm)
    for side, sh, expect_ok in (("coronal", 4.8, True), ("apical", 0.7, False)):
        kw_sh = dict(
            footprint=fp,
            sleeves=[sp_lip],
            seats=[SleeveSeatSpec(5.2, 3.4, side, sh)],
            thickness_mm=THK,
            offset_mm=OFF,
            spacing_mm=s_adv,
            bore_gap_mm=BORE_GAP,
            undercut="none",
            axis_unit_tol=1e-6,
            max_grid_bound_fraction=1.0,
            iso_method="marching_tets",
        )
        if expect_ok:
            _disable_native(monkeypatch)
            py_sh = build_guide_body(v, f, **kw_sh)
            _enable_native(monkeypatch, vox_lib_path)
            nat_sh = build_guide_body(v, f, **kw_sh)
            _assert_watertight_result(py_sh, expected_genus=1)
            _assert_watertight_result(nat_sh, expected_genus=1)
            assert abs(nat_sh.checks["signed_volume_mm3"] - py_sh.checks["signed_volume_mm3"]) / py_sh.checks["signed_volume_mm3"] < 1e-6
            assert abs(nat_sh.checks["seats"][0]["seat_radius_min_mm"] - py_sh.checks["seats"][0]["seat_radius_min_mm"]) < 1e-4
        else:
            _disable_native(monkeypatch)
            with pytest.raises(GuideBodyError):
                build_guide_body(v, f, **kw_sh)
            _enable_native(monkeypatch, vox_lib_path)
            with pytest.raises(GuideBodyError):
                build_guide_body(v, f, **kw_sh)

    # 2. Corrupt, empty, and directory library paths fall back cleanly to Python
    sp_one = _sleeve(x=9.5, z=4.0, inner=3.0, outer=8.0, height=5.0)
    corrupt = tmp_path / "corrupt.dylib"
    corrupt.write_bytes(b"NOT_A_DYLIB" * 32)
    empty = tmp_path / "empty.dylib"
    empty.write_bytes(b"")
    adir = tmp_path / "dir.dylib"
    adir.mkdir()
    monkeypatch.delenv("IVN_DISABLE_NATIVE_GUIDE_VOX", raising=False)
    for bad_path in (corrupt, empty, adir):
        monkeypatch.setenv("IVN_GUIDE_VOX_LIB", str(bad_path))
        res = build_guide_body(
            v, f, footprint=fp, sleeves=[sp_one], thickness_mm=THK, offset_mm=OFF,
            spacing_mm=s_adv, bore_gap_mm=BORE_GAP, undercut="none",
            axis_unit_tol=1e-6, max_grid_bound_fraction=1.0, iso_method="marching_tets",
        )
        assert res.checks["guide_vox_native"] is False
        assert res.checks["csg_backend"] == "python"
        assert res.checks["iso_backend"] == "python_marching_tets"
        _assert_watertight_result(res, expected_genus=1)

    # 3. P2: ValueError/RuntimeError in tubes loop and spec builders wrap to GuideBodyError
    _enable_native(monkeypatch, vox_lib_path)
    kw_one = dict(
        footprint=fp, sleeves=[sp_one], thickness_mm=THK, offset_mm=OFF,
        spacing_mm=s_adv, bore_gap_mm=BORE_GAP, undercut="none",
        axis_unit_tol=1e-6, max_grid_bound_fraction=1.0, iso_method="marching_tets",
    )
    with monkeypatch.context() as mp:
        mp.setattr(gv, "eval_sleeve_csg", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad tube csg")))
        with pytest.raises(GuideBodyError, match="eval_sleeve_csg"):
            build_guide_body(v, f, **kw_one)
    with monkeypatch.context() as mp:
        mp.setattr(gv, "SleeveCSGSpec", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad sleeve spec")))
        with pytest.raises(GuideBodyError, match="CSG sleeve"):
            build_guide_body(v, f, **kw_one)
    wm = np.eye(4, dtype=np.float64)
    wm[:3, 3] = (0.0, 0.0, -1.4)
    with monkeypatch.context() as mp:
        mp.setattr(gv, "WindowCSGSpec", lambda *a, **kw: (_ for _ in ()).throw(ValueError("bad window spec")))
        with pytest.raises(GuideBodyError, match="CSG cửa sổ"):
            gb_mod._build_window_csg_spec(gv, WindowSpec(wm, (3.0, 3.0, 8.0)), np.eye(3), np.zeros(3))

    # 4. P2: Non-closed flying_edges + mid-build GuideVoxUnavailableError invokes flying_edges only ONCE
    calls = []
    real_iso = gb_mod.iso_surface

    def _spy_iso(*args, **kwargs):
        calls.append(kwargs.get("method"))
        if kwargs.get("method") == "flying_edges":
            raise MeshOffsetError("iso-surface (flying_edges) không kín/không đa tạp")
        return real_iso(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(gb_mod, "vtk_available", lambda: True)
        mp.setattr(gb_mod, "iso_surface", _spy_iso)
        mp.setattr(gv, "marching_tets", lambda *a, **kw: (_ for _ in ()).throw(gv.GuideVoxUnavailableError("drop")))
        res_fb = build_guide_body(
            v, f, footprint=fp, sleeves=[sp_one], thickness_mm=THK, offset_mm=OFF,
            spacing_mm=s_adv, bore_gap_mm=BORE_GAP, undercut="none",
            axis_unit_tol=1e-6, max_grid_bound_fraction=1.0, iso_method="auto",
        )
        assert calls == ["flying_edges", "marching_tets"], calls
        assert res_fb.checks["iso_method"] == "marching_tets"
        assert res_fb.checks["iso_backend"] == "python_marching_tets"
        _assert_watertight_result(res_fb, expected_genus=1)
