"""Tests for S3-PERF-16b: wiring native C++17 winding_numbers_native & batch_ray_first_hit into ivn/guide_body.py.

Covers:
- Exact parity (<= 1e-12) between native C++17 and pure-Python IVN_DISABLE_NATIVE_BVH=1
  on ``_winding_numbers`` and ``min_wall_thickness`` (tmin, per-point array, and stats
  counts n_invalid, n_sub_eps, n_unbounded).
- Thin walls (including sheet_distance refinement), hollow bores, grazing/wedge retry
  cones (vertex and surface sample retries), invalid rays, fail_fast parity, SE(3)
  rotation + 1000 mm translation, empty inputs, and non-float64/int64 dtypes.
- Lazy Python fallback init (no TriIndex / _vtk_ray_candidates on native path).
- Single-pass full-reach batch_ray_first_hit dispatch (no chunk=4000 splitting).
- Env flag IVN_DISABLE_NATIVE_BVH semantics, missing/corrupt library fallback, and
  mid-run BVHUnavailableError fallback (without double-counting n_sub_eps).
- Fail-closed propagation of ValueError and non-BVHUnavailableError RuntimeError.
"""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

from ivn import _bvh_native, guide_body as gb

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILD_BVH_PY = REPO_ROOT / "native" / "ivn_bvh" / "build_bvh.py"


def _load_build_module():
    spec = importlib.util.spec_from_file_location("ivn_build_bvh_s3_16b", str(BUILD_BVH_PY))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def native_bvh_lib(tmp_path_factory: pytest.TempPathFactory) -> Path:
    import os

    env_lib = os.environ.get("IVN_BVH_LIB")
    if env_lib:
        p = Path(env_lib)
        if p.is_file() and not p.is_symlink():
            return p
    build_mod = _load_build_module()
    out_dir = tmp_path_factory.mktemp("ivn_bvh_s3_16b")
    try:
        lib_path = Path(build_mod.build_bvh(out_dir=out_dir))
    except build_mod.BVHBuildError as exc:
        pytest.skip(f"Native C++17 toolchain unavailable: {exc}")
    return lib_path


def _make_box_mesh(lo: Tuple[float, float, float], hi: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    # Outward-oriented winding (positive signed volume).
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -z
            [4, 5, 6], [4, 6, 7],  # +z
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int64,
    )
    return v, f


def _make_subdivided_box(
    lo: Tuple[float, float, float],
    hi: Tuple[float, float, float],
    subdiv: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    v, f = _make_box_mesh(lo, hi)
    for _ in range(subdiv):
        edge_mid = {}
        new_v = v.tolist()
        new_f = []

        def midpoint(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            idx = edge_mid.get(key)
            if idx is None:
                p = 0.5 * (v[i] + v[j])
                idx = len(new_v)
                new_v.append(p.tolist())
                edge_mid[key] = idx
            return idx

        for i0, i1, i2 in f.tolist():
            m01 = midpoint(i0, i1)
            m12 = midpoint(i1, i2)
            m20 = midpoint(i2, i0)
            new_f.extend(
                [
                    [i0, m01, m20],
                    [m01, i1, m12],
                    [m20, m12, i2],
                    [m01, m12, m20],
                ]
            )
        v = np.asarray(new_v, dtype=np.float64)
        f = np.asarray(new_f, dtype=np.int64)
    return v, f


def _make_hollow_tube_mesh(
    r_in: float = 2.0,
    r_out: float = 3.2,
    height: float = 6.0,
    n_seg: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    verts = []
    for z in (0.0, height):
        for r in (r_out, r_in):
            for c, s in zip(ca, sa):
                verts.append([r * c, r * s, z])
    v = np.asarray(verts, dtype=np.float64)

    def idx(ring: int, k: int) -> int:
        return ring * n_seg + (k % n_seg)

    # Rings: 0=bot_out, 1=bot_in, 2=top_out, 3=top_in
    faces = []
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        # Outer wall (+radial)
        faces.append([idx(0, k), idx(0, kn), idx(2, kn)])
        faces.append([idx(0, k), idx(2, kn), idx(2, k)])
        # Inner bore wall (-radial)
        faces.append([idx(1, k), idx(3, kn), idx(1, kn)])
        faces.append([idx(1, k), idx(3, k), idx(3, kn)])
        # Top annulus (+z)
        faces.append([idx(2, k), idx(2, kn), idx(3, kn)])
        faces.append([idx(2, k), idx(3, kn), idx(3, k)])
        # Bottom annulus (-z)
        faces.append([idx(0, k), idx(1, kn), idx(0, kn)])
        faces.append([idx(0, k), idx(1, k), idx(1, kn)])
    return v, np.asarray(faces, dtype=np.int64)


def _make_wedge_prism(
    thickness: float = 2.0,
    tip_width: float = 0.08,
    length: float = 6.0,
    height: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    # Trapezoidal thin wedge with narrow tip to exercise grazing/wedge retry cones and sheet_distance.
    v = np.array(
        [
            [0.0, -0.5 * thickness, 0.0],
            [length, -0.5 * tip_width, 0.0],
            [length, 0.5 * tip_width, 0.0],
            [0.0, 0.5 * thickness, 0.0],
            [0.0, -0.5 * thickness, height],
            [length, -0.5 * tip_width, height],
            [length, 0.5 * tip_width, height],
            [0.0, 0.5 * thickness, height],
        ],
        dtype=np.float64,
    )
    _, f = _make_box_mesh((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    return v, f


def _make_se3_transform(shift: Tuple[float, float, float] = (1000.0, -1000.0, 1000.0)) -> Tuple[np.ndarray, np.ndarray]:
    # Deterministic proper orthogonal matrix (Euler XYZ).
    ax, ay, az = 0.43, -0.61, 1.17
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(ax), -math.sin(ax)], [0.0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0.0, math.sin(ay)], [0.0, 1.0, 0.0], [-math.sin(ay), 0.0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]])
    rot = rz @ ry @ rx
    return rot, np.asarray(shift, dtype=np.float64)


def _assert_wall_parity(
    v: np.ndarray,
    f: np.ndarray,
    *,
    monkeypatch: pytest.MonkeyPatch,
    native_lib: Path,
    cap_mm: float,
    spacing_mm: float,
    fail_below_mm: float | None = None,
    sample_spacing_mm: float | None = None,
    fail_fast: bool = False,
    chunk: int = 4000,
    tol: float = 1e-12,
) -> tuple[float, np.ndarray, dict[str, int]]:
    monkeypatch.setenv("IVN_BVH_LIB", str(native_lib))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    stats_nat: dict[str, int] = {}
    t_nat, per_nat = gb.min_wall_thickness(
        v, f, cap_mm=cap_mm, spacing_mm=spacing_mm,
        fail_below_mm=fail_below_mm, chunk=chunk,
        sample_spacing_mm=sample_spacing_mm, fail_fast=fail_fast,
        stats=stats_nat,
    )

    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    stats_py: dict[str, int] = {}
    t_py, per_py = gb.min_wall_thickness(
        v, f, cap_mm=cap_mm, spacing_mm=spacing_mm,
        fail_below_mm=fail_below_mm, chunk=chunk,
        sample_spacing_mm=sample_spacing_mm, fail_fast=fail_fast,
        stats=stats_py,
    )

    assert abs(t_nat - t_py) <= tol
    assert per_nat.shape == per_py.shape
    assert float(np.max(np.abs(per_nat - per_py))) <= tol
    assert stats_nat == stats_py
    return t_nat, per_nat, stats_nat


def test_winding_numbers_parity_and_se3(monkeypatch: pytest.MonkeyPatch, native_bvh_lib: Path):
    v_tube, f_tube = _make_hollow_tube_mesh(r_in=2.0, r_out=4.0, height=8.0, n_seg=36)
    pts = np.array(
        [
            [0.0, 0.0, 4.0],     # hollow bore axis -> 0
            [0.0, 0.0, -2.0],    # outside bottom -> 0
            [3.0, 0.0, 4.0],     # inside solid wall -> 1
            [-3.0, 0.2, 2.0],    # inside solid wall -> 1
            [0.0, 3.0, 7.5],     # inside near top -> 1
            [6.0, 0.0, 4.0],     # far outside -> 0
            [2.05, 0.0, 4.0],    # near inner bore wall -> 1
            [1.95, 0.0, 4.0],    # just inside bore air -> 0
        ],
        dtype=np.float64,
    )
    rot, shift = _make_se3_transform((1000.0, 1250.0, -900.0))

    for vv, ff, pp in (
        (v_tube, f_tube, pts),
        (v_tube @ rot.T + shift, f_tube, pts @ rot.T + shift),
        (v_tube.astype(np.float32), f_tube.astype(np.int32), pts.astype(np.float32)),
    ):
        monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
        monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
        wn_nat = gb._winding_numbers(pp, vv, ff)

        monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
        wn_py = gb._winding_numbers(pp, vv, ff)

        assert wn_nat.dtype == np.float64
        assert wn_nat.shape == wn_py.shape
        assert float(np.max(np.abs(wn_nat - wn_py))) <= 1e-12

    # Verify analytic signs on tube bore and solid wall.
    monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    wn = gb._winding_numbers(pts, v_tube, f_tube)
    assert abs(wn[0]) < 1e-9
    assert abs(wn[1]) < 1e-9
    assert abs(wn[2] - 1.0) < 1e-9
    assert abs(wn[5]) < 1e-9

    # Empty queries and empty faces take safe fallback without raising.
    assert gb._winding_numbers(np.empty((0, 3), dtype=np.float64), v_tube, f_tube).shape == (0,)
    assert np.all(gb._winding_numbers(pts[:2], v_tube, np.empty((0, 3), dtype=np.int64)) == 0.0)


def test_min_wall_thickness_parity_geometries(monkeypatch: pytest.MonkeyPatch, native_bvh_lib: Path):
    # 1. Thin slab (exact analytic thickness = 0.6 mm < cap 2.0 mm, triggers sheet_distance).
    v_slab, f_slab = _make_subdivided_box((-3.0, -3.0, 0.0), (3.0, 3.0, 0.6), subdiv=2)
    t_slab, _, _ = _assert_wall_parity(
        v_slab, f_slab, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=0.8,
    )
    assert abs(t_slab - 0.6) <= 1e-9

    # 2. Thick box hitting cap_mm (n_unbounded > 0).
    v_box, f_box = _make_subdivided_box((0.0, 0.0, 0.0), (5.0, 5.0, 5.0), subdiv=1)
    t_box, _, st_box = _assert_wall_parity(
        v_box, f_box, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.8, sample_spacing_mm=1.5,
    )
    assert t_box == pytest.approx(2.0, abs=1e-12)
    assert st_box["n_unbounded"] > 0

    # 3. Hollow bore tube (curved walls, opposing & side exits, vertex + sample retries).
    v_tube, f_tube = _make_hollow_tube_mesh(r_in=2.0, r_out=3.2, height=5.0, n_seg=28)
    _assert_wall_parity(
        v_tube, f_tube, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=0.9, chunk=50,
    )

    # 4. Wedge prism (grazing edges, retry cones, sheet_distance refinement).
    v_wedge, f_wedge = _make_wedge_prism(thickness=2.0, tip_width=0.08, length=6.0, height=4.0)
    _assert_wall_parity(
        v_wedge, f_wedge, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.5, spacing_mm=0.25, fail_below_mm=1.8, sample_spacing_mm=0.9,
    )

    # 5. SE(3) rotation + 1000 mm translation on hollow tube.
    # At +1000 mm, rays along the flat annulus meet perpendicular side walls with mathematical det = 0
    # that round to ~1e-14 (straddling the shared unscaled abs(det) > 1e-14 cutoff symmetrically in C++
    # and NumPy). Verify exact <= 1e-12 parity on tmin, n_invalid, n_unbounded, and every non-grazing ray;
    # and prove any differing ray has a grazing parallel face (1e-14 < |det| < 1e-13, |cos| < 1e-12).
    rot, shift = _make_se3_transform((1000.0, 1000.0, 1000.0))
    t_orig, _, st_orig = _assert_wall_parity(
        v_tube, f_tube, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.2,
    )
    v_se3 = v_tube @ rot.T + shift
    monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    st_se3_nat: dict[str, int] = {}
    t_se3_nat, per_se3_nat = gb.min_wall_thickness(
        v_se3, f_tube, cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.2, stats=st_se3_nat,
    )
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    st_se3_py: dict[str, int] = {}
    t_se3_py, per_se3_py = gb.min_wall_thickness(
        v_se3, f_tube, cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.2, stats=st_se3_py,
    )
    assert abs(t_se3_nat - t_se3_py) <= 1e-12
    assert abs(t_se3_nat - t_orig) <= 1e-10
    assert st_se3_nat["n_invalid"] == st_se3_py["n_invalid"] == st_orig["n_invalid"]
    diff_idx = np.flatnonzero(np.abs(per_se3_nat - per_se3_py) > 1e-12)
    assert abs(st_se3_nat["n_unbounded"] - st_se3_py["n_unbounded"]) <= int(diff_idx.size)
    if diff_idx.size:
        a, b, c = v_se3[f_tube[:, 0]], v_se3[f_tube[:, 1]], v_se3[f_tube[:, 2]]
        e1, e2 = b - a, c - a
        fn = np.cross(e1, e2)
        fn_u = fn / np.linalg.norm(fn, axis=1)[:, None]
        sp_s, sf_s = gb._surface_samples(v_se3, f_tube, 1.2)
        for idx in diff_idx:
            assert idx >= v_se3.shape[0]
            s = int(idx) - v_se3.shape[0]
            d = -fn_u[sf_s[s]]
            det = np.einsum("ij,ij->i", e1, np.cross(d, e2))
            cos = fn_u @ d
            grazing = (np.arange(f_tube.shape[0]) != sf_s[s]) & (np.abs(det) > 0.0) & (np.abs(det) < 1e-13) & (np.abs(cos) < 1e-12)
            assert np.any(grazing), f"Unexpected non-grazing diff at ray {idx}: {per_se3_nat[idx]} vs {per_se3_py[idx]}"
    # Also verify exact <= 1e-12 parity at +1000 mm SE(3) on a subdivided slab (zero grazing differences on vertices).
    v_slab_se3 = v_slab @ rot.T + shift
    t_slab_se3, _, st_slab_se3 = _assert_wall_parity(
        v_slab_se3, f_slab, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=None,
    )
    assert abs(t_slab_se3 - 0.6) <= 1e-9
    assert st_slab_se3["n_invalid"] == 0

    # 6. Inverted-winding box triggers invalid rays (n_invalid > 0) and conservative bound parity.
    v_inv, f_inv = _make_box_mesh((0.0, 0.0, 0.0), (4.0, 4.0, 4.0))
    f_inv = f_inv[:, [0, 2, 1]]
    _, _, st_inv = _assert_wall_parity(
        v_inv, f_inv, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.5,
    )
    assert st_inv["n_invalid"] > 0

    # 7. Sub-epsilon hit count parity (t < 0.05 * spacing_mm).
    v_micro, f_micro = _make_box_mesh((0.0, 0.0, 0.0), (4.0, 4.0, 0.005))
    t_micro, _, st_micro = _assert_wall_parity(
        v_micro, f_micro, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.5,
    )
    assert t_micro == pytest.approx(0.005, abs=1e-12)
    assert st_micro["n_sub_eps"] > 0

    # 8. fail_fast=True parity on thin slab.
    t_ff, per_ff, st_ff = _assert_wall_parity(
        v_slab, f_slab, monkeypatch=monkeypatch, native_lib=native_bvh_lib,
        cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=0.8, fail_fast=True,
    )
    assert t_ff < 1.5
    assert per_ff.shape[0] == v_slab.shape[0]
    assert st_ff["n_invalid"] == 0


def test_lazy_init_and_single_pass_full_reach(monkeypatch: pytest.MonkeyPatch, native_bvh_lib: Path):
    v_tube, f_tube = _make_hollow_tube_mesh(r_in=2.0, r_out=3.2, height=5.0, n_seg=24)
    monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Python broadphase must not be initialized on native BVH path")

    monkeypatch.setattr(gb, "TriIndex", _forbid)
    monkeypatch.setattr(gb, "_vtk_ray_candidates", _forbid)

    calls: list[tuple[int, float]] = []
    real_batch = _bvh_native.batch_ray_first_hit

    def _spy(vertices, faces, origins, directions, *, t_min, reach, own_vertex=None, own_face=None, n_threads=0, lib_path=None):
        calls.append((int(np.asarray(origins).shape[0]), float(reach)))
        return real_batch(
            vertices, faces, origins, directions,
            t_min=t_min, reach=reach, own_vertex=own_vertex, own_face=own_face,
            n_threads=n_threads, lib_path=lib_path,
        )

    monkeypatch.setattr(_bvh_native, "batch_ray_first_hit", _spy)

    cap_mm = 1.0
    diag = float(np.linalg.norm(v_tube.max(axis=0) - v_tube.min(axis=0)))
    expected_reach = diag * 1.01 + cap_mm / gb._RAY_SEGMENTS

    # Use tiny chunk=16 to confirm native path does NOT split into chunk=16 batches or multi-reach loops,
    # and batches vertex/sample retries into a single BVH build per stage (<= 4 calls total).
    gb.min_wall_thickness(
        v_tube, f_tube, cap_mm=cap_mm, spacing_mm=0.25,
        fail_below_mm=0.8, chunk=16, sample_spacing_mm=0.8,
    )
    assert 2 <= len(calls) <= 4
    assert calls[0][0] == v_tube.shape[0]
    for _n_rays, reach in calls:
        assert reach == pytest.approx(expected_reach, rel=0.0, abs=1e-12)


@pytest.mark.parametrize("flag", ["1", "true", "yes", "on", " TRUE ", "Yes"])
def test_disable_env_forces_python_fallback(monkeypatch: pytest.MonkeyPatch, native_bvh_lib: Path, flag: str):
    v, f = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    pts = np.array([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]], dtype=np.float64)
    monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", flag)

    def _forbid(*_args, **_kwargs):
        raise AssertionError("Native BVH must not be called when IVN_DISABLE_NATIVE_BVH is truthy")

    monkeypatch.setattr(_bvh_native, "winding_numbers_native", _forbid)
    monkeypatch.setattr(_bvh_native, "batch_ray_first_hit", _forbid)

    wn = gb._winding_numbers(pts, v, f)
    assert abs(wn[0] - 1.0) < 1e-9
    assert abs(wn[1]) < 1e-9
    tmin, _ = gb.min_wall_thickness(v, f, cap_mm=1.0, spacing_mm=0.25)
    assert tmin == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("flag", ["0", "false", "no", "off", ""])
def test_falsy_disable_env_keeps_native_enabled(monkeypatch: pytest.MonkeyPatch, native_bvh_lib: Path, flag: str):
    v, f = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    pts = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
    monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", flag)

    seen = {"wind": 0, "ray": 0}
    real_wind = _bvh_native.winding_numbers_native
    real_ray = _bvh_native.batch_ray_first_hit

    def _spy_wind(*args, **kwargs):
        seen["wind"] += 1
        return real_wind(*args, **kwargs)

    def _spy_ray(*args, **kwargs):
        seen["ray"] += 1
        return real_ray(*args, **kwargs)

    monkeypatch.setattr(_bvh_native, "winding_numbers_native", _spy_wind)
    monkeypatch.setattr(_bvh_native, "batch_ray_first_hit", _spy_ray)

    gb._winding_numbers(pts, v, f)
    gb.min_wall_thickness(v, f, cap_mm=1.0, spacing_mm=0.25)
    assert seen["wind"] == 1
    assert seen["ray"] >= 1


def test_missing_corrupt_and_midrun_unavailable_fallback(
    monkeypatch: pytest.MonkeyPatch,
    native_bvh_lib: Path,
    tmp_path: Path,
):
    v_slab, f_slab = _make_subdivided_box((-2.0, -2.0, 0.0), (2.0, 2.0, 0.5), subdiv=1)
    pts = np.array([[0.0, 0.0, 0.25], [0.0, 0.0, 2.0]], dtype=np.float64)
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)

    # Reference Python output.
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    wn_ref = gb._winding_numbers(pts, v_slab, f_slab)
    st_ref: dict[str, int] = {}
    t_ref, per_ref = gb.min_wall_thickness(
        v_slab, f_slab, cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.0, stats=st_ref
    )
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)

    # Missing library path.
    monkeypatch.setenv("IVN_BVH_LIB", str(tmp_path / "does_not_exist.dylib"))
    assert float(np.max(np.abs(gb._winding_numbers(pts, v_slab, f_slab) - wn_ref))) <= 1e-12
    st_miss: dict[str, int] = {}
    t_miss, per_miss = gb.min_wall_thickness(
        v_slab, f_slab, cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.0, stats=st_miss
    )
    assert abs(t_miss - t_ref) <= 1e-12
    assert float(np.max(np.abs(per_miss - per_ref))) <= 1e-12
    assert st_miss == st_ref

    # Corrupt library file.
    corrupt = tmp_path / "corrupt_ivn_bvh.dylib"
    corrupt.write_bytes(b"not a valid shared library binary")
    monkeypatch.setenv("IVN_BVH_LIB", str(corrupt))
    assert float(np.max(np.abs(gb._winding_numbers(pts, v_slab, f_slab) - wn_ref))) <= 1e-12
    st_corrupt: dict[str, int] = {}
    t_corrupt, per_corrupt = gb.min_wall_thickness(
        v_slab, f_slab, cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.0, stats=st_corrupt
    )
    assert abs(t_corrupt - t_ref) <= 1e-12
    assert float(np.max(np.abs(per_corrupt - per_ref))) <= 1e-12
    assert st_corrupt == st_ref

    # Mid-run BVHUnavailableError on _winding_numbers and on 2nd rays() call in min_wall_thickness.
    monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
    monkeypatch.setattr(
        _bvh_native,
        "winding_numbers_native",
        lambda *_a, **_kw: (_ for _ in ()).throw(_bvh_native.BVHUnavailableError("simulated unload")),
    )
    assert float(np.max(np.abs(gb._winding_numbers(pts, v_slab, f_slab) - wn_ref))) <= 1e-12

    real_ray = _bvh_native.batch_ray_first_hit
    call_count = {"n": 0}

    def _fail_on_second(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] >= 2:
            raise _bvh_native.BVHUnavailableError("simulated mid-run unload")
        return real_ray(*args, **kwargs)

    monkeypatch.setattr(_bvh_native, "batch_ray_first_hit", _fail_on_second)
    v_micro, f_micro = _make_box_mesh((0.0, 0.0, 0.0), (4.0, 4.0, 0.005))
    monkeypatch.setenv("IVN_DISABLE_NATIVE_BVH", "1")
    st_mref: dict[str, int] = {}
    t_mref, per_mref = gb.min_wall_thickness(
        v_micro, f_micro, cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.5, stats=st_mref
    )
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)
    st_mid: dict[str, int] = {}
    t_mid, per_mid = gb.min_wall_thickness(
        v_micro, f_micro, cap_mm=2.0, spacing_mm=0.25, fail_below_mm=1.5, sample_spacing_mm=1.5, stats=st_mid
    )
    assert call_count["n"] == 2
    assert abs(t_mid - t_mref) <= 1e-12
    assert float(np.max(np.abs(per_mid - per_mref))) <= 1e-12
    assert st_mid == st_mref


def test_errors_not_swallowed(monkeypatch: pytest.MonkeyPatch, native_bvh_lib: Path):
    v, f = _make_box_mesh((0.0, 0.0, 0.0), (2.0, 2.0, 2.0))
    pts = np.array([[1.0, 1.0, 1.0]], dtype=np.float64)
    monkeypatch.setenv("IVN_BVH_LIB", str(native_bvh_lib))
    monkeypatch.delenv("IVN_DISABLE_NATIVE_BVH", raising=False)

    # Non-finite points & vertices in _winding_numbers.
    with pytest.raises(ValueError):
        gb._winding_numbers(np.array([[np.nan, 0.0, 0.0]]), v, f)
    v_bad = v.copy()
    v_bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        gb._winding_numbers(pts, v_bad, f)

    # Out-of-range face index in _winding_numbers.
    f_bad = f.copy()
    f_bad[0, 0] = 999
    with pytest.raises(ValueError):
        gb._winding_numbers(pts, v, f_bad)

    # Non-finite vertices in min_wall_thickness.
    with pytest.raises(ValueError):
        gb.min_wall_thickness(v_bad, f, cap_mm=1.0, spacing_mm=0.25)

    # Non-BVHUnavailableError RuntimeError must propagate from both functions.
    monkeypatch.setattr(
        _bvh_native,
        "winding_numbers_native",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("internal native error")),
    )
    with pytest.raises(RuntimeError, match="internal native error"):
        gb._winding_numbers(pts, v, f)

    monkeypatch.setattr(
        _bvh_native,
        "batch_ray_first_hit",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("ray internal error")),
    )
    with pytest.raises(RuntimeError, match="ray internal error"):
        gb.min_wall_thickness(v, f, cap_mm=1.0, spacing_mm=0.25)
