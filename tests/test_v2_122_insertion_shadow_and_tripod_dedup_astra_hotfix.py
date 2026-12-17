"""V2-122 regression suite closing BOTH GPT-6.3 Astra xhigh XA-CORE-GEO1 P1 findings (#10 & #11).

Covers:
1. Finding #10 P1 (`ivn/insertion.py`):
   - Exact Astra XZ extruded overhang counterexample at `a=2.0` (2-tri vs 4-tri split at x=2 vs
     finely subdivided floor & opposite diagonal -> invariant exact 0.30 FAIL, zero retriangulation flip).
   - Exact Astra XZ extruded overhang counterexample at `a=1.625` across Z-rotations
     (0°, 15°, 30°, 45°, 60°, 90°, 135°, 217.3°) and 6 random 3D SE(3) 1000 mm transforms
     -> invariant exact 0.3375 FAIL, plus rotationally symmetric Euclidean-disk `undercut_map`.
   - Generalization probes: dense 300-occluder sweep-line fallback, sloped roof crossing `z_j - z_i = eps`,
     sub-eps clearance PASS, vertical wall under overhang vs SE(3) rotated box walls (zero grazing),
     analytic spherical zone integral, and VTK vs NumPy parity (when VTK is available).
2. Finding #11 P1 (`ivn/guide_hug.py`):
   - Exact Astra square `[-2, 2]^2` tripod stability counterexample (area=16 FAIL vs active_area=24):
     repeated faces, reversed/cyclically-permuted faces, and fresh-vertex duplicate patch -> ALL return
     exact `active_contact_area_mm2 == 16.0`, `n_active_contact_faces == 2`, `FAIL`.
   - Generalization probes: opposite-diagonal overlay, subdivided overlay (coarse-first & fine-first),
     partial coplanar overlap exact union area (`20.0 FAIL` & `24.0 PASS`), `1e-12 mm` micro-noise +
     8-seed SE(3) 1000 mm invariance, 45°-sloped 3D duplicate triangle (preserves 3D `200*sqrt(2)` area),
     distinct parallel sheets (`z=0` & `z=0.5 mm` -> `32.0 PASS`), unindexed non-overlapping STL soup,
     high-multiplicity 200-copy stack, and curved-chain facet preservation.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import ivn
from ivn.guide_hug import (
    TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN,
    evaluate_guide_seating_tripod_stability,
)
from ivn.insertion import (
    _covered_area_in_convex_tri,
    insertion_direction_check,
    insertion_direction_check_ratio_only,
    undercut_map,
    vtk_available,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# Synthetic Geometry Builders (100% Analytical, Zero PHI)
# =============================================================================


def _ear_clip_xz(pts: List[Tuple[float, float]]) -> List[Tuple[int, int, int]]:
    """Deterministic ear-clipping triangulation for a simple 2D polygon in (x, z)."""
    n = len(pts)
    idx = list(range(n))
    signed_area = sum(
        pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1]
        for i in range(n)
    )
    if signed_area < 0.0:
        idx.reverse()

    def _cross2(o: Tuple[float, float], p: Tuple[float, float], q: Tuple[float, float]) -> float:
        return (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])

    def _in_tri(
        p: Tuple[float, float],
        a: Tuple[float, float],
        b: Tuple[float, float],
        c: Tuple[float, float],
    ) -> bool:
        return (
            _cross2(a, b, p) >= -1e-12
            and _cross2(b, c, p) >= -1e-12
            and _cross2(c, a, p) >= -1e-12
        )

    tris: List[Tuple[int, int, int]] = []
    while len(idx) > 3:
        clipped = False
        for k in range(len(idx)):
            i0 = idx[k - 1]
            i1 = idx[k]
            i2 = idx[(k + 1) % len(idx)]
            if _cross2(pts[i0], pts[i1], pts[i2]) > 1e-12:
                if not any(
                    _in_tri(pts[m], pts[i0], pts[i1], pts[i2])
                    for m in idx
                    if m not in (i0, i1, i2)
                ):
                    tris.append((i0, i1, i2))
                    idx.pop(k)
                    clipped = True
                    break
        assert clipped, "Polygon ear-clipping failed"
    tris.append((idx[0], idx[1], idx[2]))
    return tris


def _make_astra_overhang_mesh(
    a: float,
    *,
    floor_splits_x: Tuple[float, ...] = (),
    flip_floor_diag: bool = False,
    roof_z_low: float = 3.0,
    roof_z_high: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact Astra #10 extruded XZ polygon over y in [-5, 5], outward oriented.

    Base XZ polygon: (-5,-2), (6,-2), (6,4), (a,4), (a,3), (5,3), (5,0), (-5,0).
    Returns (V, F, floor_face_indices, inner_wall_face_indices).
    """
    splits = sorted((x for x in floor_splits_x if -5.0 < x < 5.0), reverse=True)
    poly: List[Tuple[float, float]] = [
        (-5.0, -2.0),
        (6.0, -2.0),
        (6.0, roof_z_high),
        (float(a), roof_z_high),
        (float(a), roof_z_low),
        (5.0, roof_z_low),
        (5.0, 0.0),
    ]
    for sx in splits:
        poly.append((float(sx), 0.0))
    poly.append((-5.0, 0.0))

    n = len(poly)
    verts = [[x, -5.0, z] for x, z in poly] + [[x, 5.0, z] for x, z in poly]
    cap_tris = _ear_clip_xz(poly)
    faces: List[List[int]] = []
    for i0, i1, i2 in cap_tris:
        faces.append([i0, i1, i2])
        faces.append([n + i0, n + i2, n + i1])

    floor_faces: List[int] = []
    inner_wall_faces: List[int] = []
    for k in range(n):
        k2 = (k + 1) % n
        x0, z0 = poly[k]
        x1, z1 = poly[k2]
        is_floor = abs(z0) < 1e-12 and abs(z1) < 1e-12
        is_inner_wall = abs(x0 - 5.0) < 1e-12 and abs(x1 - 5.0) < 1e-12
        if is_floor and flip_floor_diag:
            f1 = [k, n + k, k2]
            f2 = [k2, n + k, n + k2]
        else:
            f1 = [k, n + k, n + k2]
            f2 = [k, n + k2, k2]
        if is_floor:
            floor_faces.extend([len(faces), len(faces) + 1])
        if is_inner_wall:
            inner_wall_faces.extend([len(faces), len(faces) + 1])
        faces.append(f1)
        faces.append(f2)

    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    vol = float(np.einsum("ij,ij->", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]]))) / 6.0
    if vol < 0.0:
        F = F[:, ::-1].copy()
    return V, F, np.asarray(floor_faces, dtype=np.int64), np.asarray(inner_wall_faces, dtype=np.int64)


def _closed_box(hx: float, hy: float, hz: float) -> Tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [-hx, -hy, -hz],
            [hx, -hy, -hz],
            [hx, hy, -hz],
            [-hx, hy, -hz],
            [-hx, -hy, hz],
            [hx, -hy, hz],
            [hx, hy, hz],
            [-hx, hy, hz],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [2, 3, 7], [2, 7, 6],
            [0, 4, 7], [0, 7, 3],
            [1, 2, 6], [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return v, f


def _se3_transform(seed: int, t_norm: float = 1000.0) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    t = rng.normal(size=3)
    t = t / float(np.linalg.norm(t)) * t_norm
    return rot, t


def _astra_tripod_square() -> Tuple[np.ndarray, np.ndarray, dict]:
    v = np.array(
        [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    kw = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[0.0, 0.0, 2.0]],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=10.0,
        min_ap_spread_mm=2.0,
        min_active_contact_area_mm2=24.0,
    )
    return v, f, kw


# =============================================================================
# 0. Worktree Import Hygiene & Zero Legacy Branding
# =============================================================================


def test_00_worktree_hygiene_and_zero_legacy_branding() -> None:
    assert Path(ivn.__file__).resolve().is_relative_to(_REPO_ROOT)
    forbidden = "".join(["ce", "ph", "vn"])
    for rel in ("ivn/insertion.py", "ivn/guide_hug.py"):
        assert forbidden not in (_REPO_ROOT / rel).read_text(encoding="utf-8").lower()
    assert forbidden not in Path(__file__).read_text(encoding="utf-8").lower()


# =============================================================================
# 1. Finding #10 P1: Exact Retriangulation & Rotational Invariance in insertion.py
# =============================================================================


def test_01_p1_10_astra_retriangulation_invariance_at_a_eq_2() -> None:
    """Exact Astra #10 repro at a=2: 2-tri floor (both diags), 4-tri split at x=2, & 12-tri split all give 0.30 FAIL."""
    configs = [
        ("2tri_diagA", (), False),
        ("2tri_diagB", (), True),
        ("4tri_split_x2", (2.0,), False),
        ("4tri_split_x2_diagB", (2.0,), True),
        ("12tri_multi_split", (-3.0, -1.0, 1.0, 2.0, 3.5), False),
    ]
    for label, splits, flip_diag in configs:
        v, f, fl, _ = _make_astra_overhang_mesh(2.0, floor_splits_x=splits, flip_floor_diag=flip_diag)
        chk = insertion_direction_check(
            (v, f),
            (0.0, 0.0, -1.0),
            eps=0.05,
            max_undercut_fraction=0.10,
            jaw="lower",
            region_faces=fl,
        )
        assert chk.region_area_mm2 == pytest.approx(100.0, abs=1e-12), label
        assert chk.undercut_area_mm2 == pytest.approx(30.0, abs=1e-12), label
        assert chk.fraction == pytest.approx(0.30, abs=1e-12), label
        assert chk.ratio_passed is False, label
        assert chk.sign_status == "PASS", label
        assert chk.status == "FAIL" and chk.passed is False, label

        chk_ro = insertion_direction_check_ratio_only(
            (v, f),
            (0.0, 0.0, -1.0),
            eps=0.05,
            max_undercut_fraction=0.10,
            region_faces=fl,
        )
        assert chk_ro.fraction == pytest.approx(0.30, abs=1e-12), label
        assert chk_ro.status == "FAIL" and chk_ro.passed is False, label


@pytest.mark.parametrize("deg", [0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 135.0, 217.3])
def test_02_p1_10_astra_z_rotation_invariance_at_a_eq_1625(deg: float) -> None:
    """Exact Astra #10 repro at a=1.625: 2-tri floor gives exact 0.3375 FAIL across all Z-rotations (no 45° flip)."""
    v, f, fl, _ = _make_astra_overhang_mesh(1.625)
    rot_z = Rotation.from_euler("z", deg, degrees=True).as_matrix()
    d_rot = rot_z @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    v_rot = v @ rot_z.T

    chk = insertion_direction_check(
        (v_rot, f),
        d_rot,
        eps=0.05,
        max_undercut_fraction=0.10,
        jaw="lower",
        region_faces=fl,
    )
    assert chk.region_area_mm2 == pytest.approx(100.0, abs=1e-11)
    assert chk.undercut_area_mm2 == pytest.approx(33.75, abs=1e-11)
    assert chk.fraction == pytest.approx(0.3375, abs=1e-12)
    assert chk.status == "FAIL" and chk.passed is False

    # Centroid of floor tri 1 is at x=5/3=1.6667 (distance 0.04167 < eps=0.05 to roof edge x=1.625):
    # isotropic Euclidean-disk undercut_map MUST stay False at every angle (no 45° diamond stencil flip!).
    umap = undercut_map((v_rot, f), d_rot, 0.05, region_faces=fl, include_faces=True)
    assert umap.face_is_undercut is not None
    assert umap.face_is_undercut[fl].tolist() == [False, False]


def test_03_p1_10_se3_1000mm_and_isotropic_disk_threshold_symmetry() -> None:
    """SE(3) 1000 mm invariance on a=1.625 overhang + exact Euclidean disk boundary symmetry on undercut_map."""
    v, f, fl, _ = _make_astra_overhang_mesh(1.625)
    d0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for seed in range(6):
        rot, trans = _se3_transform(1220 + seed, t_norm=1000.0)
        d_se3 = rot @ d0
        v_se3 = v @ rot.T + trans
        chk = insertion_direction_check_ratio_only(
            (v_se3, f),
            d_se3,
            eps=0.05,
            max_undercut_fraction=0.10,
            region_faces=fl,
        )
        assert chk.fraction == pytest.approx(0.3375, abs=1e-10)
        assert chk.undercut_area_mm2 == pytest.approx(33.75, abs=1e-8)
        assert chk.status == "FAIL" and chk.passed is False

    # When a=1.60, centroid x=5/3=1.6667 is 0.0667 > eps=0.05 inside the roof shadow:
    # must be True at ALL Z-rotations (0°, 30°, 45°, 90°)!
    v_in, f_in, fl_in, _ = _make_astra_overhang_mesh(1.60)
    for deg in (0.0, 30.0, 45.0, 90.0):
        rot_z = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        umap = undercut_map((v_in @ rot_z.T, f_in), d0, 0.05, region_faces=fl_in, include_faces=True)
        assert umap.face_is_undercut is not None
        assert sorted(umap.face_is_undercut[fl_in].tolist()) == [False, True]


def test_04_p1_10_vertical_walls_sloped_eps_sub_eps_and_sweep_fallback() -> None:
    """Generalization probes: vertical walls, sloped roof crossing eps, sub-eps PASS, and 300-occluder sweep fallback."""
    # 1. Sub-eps roof clearance (z_roof=0.03 < eps=0.05) -> 0.0 PASS (not undercut)
    v_sub, f_sub, fl_sub, _ = _make_astra_overhang_mesh(2.0, roof_z_low=0.01, roof_z_high=0.03)
    chk_sub = insertion_direction_check(
        (v_sub, f_sub), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", region_faces=fl_sub
    )
    assert chk_sub.fraction == pytest.approx(0.0, abs=1e-12)
    assert chk_sub.status == "PASS" and chk_sub.passed is True

    # 2. Inner vertical back wall (x=5, z in [0, 3]) directly under roof -> 100% undercut across Z-rot & SE(3)
    v2, f2, _, iw2 = _make_astra_overhang_mesh(2.0)
    for deg in (0.0, 45.0):
        rot_z = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        chk_iw = insertion_direction_check(
            (v2 @ rot_z.T, f2), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", region_faces=iw2
        )
        assert chk_iw.fraction == pytest.approx(1.0, abs=1e-12)
        assert chk_iw.status == "FAIL"

    # 3. Convex box top + 4 vertical walls under 6 random 3D SE(3) 1000 mm transforms -> EXACT 0.0 (no grazing!)
    bv, bf = _closed_box(5.0, 5.0, 5.0)
    bn = np.cross(bv[bf[:, 1]] - bv[bf[:, 0]], bv[bf[:, 2]] - bv[bf[:, 0]])
    keep_no_bot = bn[:, 2] > -1e-9
    for seed in range(6):
        rot, trans = _se3_transform(1230 + seed, t_norm=1000.0)
        chk_b = insertion_direction_check_ratio_only(
            (bv @ rot.T + trans, bf),
            rot @ np.array([0.0, 0.0, -1.0]),
            eps=1e-6,
            max_undercut_fraction=0.0,
            region_faces=keep_no_bot,
        )
        assert chk_b.fraction == 0.0 and chk_b.passed is True

    # 4. Sloped roof crossing z = eps: tilt roof underside+topside linearly from z=0.05 at x=5 to z=1.05 at x=0?
    # Build XZ overhang whose roof underside is at z=0.02 at x=2 and z=0.10 at x=5, topside +0.02 above:
    # With eps=0.05, topside z_top(x) = 0.04 + (0.08/3)*(x - 2) >= 0.05 <=> x >= 2 + 0.01*3/0.08 = 2.375!
    # Shadow width on floor [-5, 5] is 5 - 2.375 = 2.625 -> exact fraction = 0.2625!
    poly_sloped = [
        (-5.0, -2.0), (6.0, -2.0), (6.0, 0.12), (5.0, 0.12),
        (2.0, 0.04), (2.0, 0.02), (5.0, 0.10), (5.0, 0.0), (-5.0, 0.0),
    ]
    n_s = len(poly_sloped)
    vs = np.asarray([[x, -5.0, z] for x, z in poly_sloped] + [[x, 5.0, z] for x, z in poly_sloped], dtype=np.float64)
    caps = _ear_clip_xz(poly_sloped)
    fs_list: List[List[int]] = []
    for i0, i1, i2 in caps:
        fs_list.append([i0, i1, i2])
        fs_list.append([n_s + i0, n_s + i2, n_s + i1])
    fl_s: List[int] = []
    for k in range(n_s):
        k2 = (k + 1) % n_s
        if abs(poly_sloped[k][1]) < 1e-12 and abs(poly_sloped[k2][1]) < 1e-12:
            fl_s.extend([len(fs_list), len(fs_list) + 1])
        fs_list.append([k, n_s + k, n_s + k2])
        fs_list.append([k, n_s + k2, k2])
    fs = np.asarray(fs_list, dtype=np.int64)
    if float(np.einsum("ij,ij->", vs[fs[:, 0]], np.cross(vs[fs[:, 1]], vs[fs[:, 2]]))) < 0.0:
        fs = fs[:, ::-1].copy()
    for deg in (0.0, 45.0):
        rot_z = Rotation.from_euler("z", deg, degrees=True).as_matrix()
        chk_sl = insertion_direction_check(
            (vs @ rot_z.T, fs), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", region_faces=fl_s
        )
        assert chk_sl.fraction == pytest.approx(0.2625, abs=1e-11)
        assert chk_sl.status == "FAIL"

    # 5. Sweep-line fallback stress test (>24 uncovered fragments): 300 overlapping roof tris over 1 giant tri
    tri = [(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0)]
    occs = []
    xs = np.linspace(2.0, 5.0, 11)
    ys = np.linspace(-5.0, 5.0, 11)
    for ix in range(10):
        for iy in range(10):
            p00 = (float(xs[ix]), float(ys[iy]))
            p10 = (float(xs[ix + 1]), float(ys[iy]))
            p11 = (float(xs[ix + 1]), float(ys[iy + 1]))
            p01 = (float(xs[ix]), float(ys[iy + 1]))
            occs.append([p00, p10, p11])
            occs.append([p00, p11, p01])
            occs.append([p00, p10, p01])
    # Exact area of [2, 5] x [-5, 5] ∩ {y <= x}: trapezoid height 3, bases 7 and 10 -> 25.5
    assert _covered_area_in_convex_tri(tri, occs, 1e-11) == pytest.approx(25.5, abs=1e-11)
    # Same under 37° rotation in 2D
    ca, sa = math.cos(math.radians(37.0)), math.sin(math.radians(37.0))
    tri_r = [(x * ca - y * sa, x * sa + y * ca) for x, y in tri]
    occs_r = [[(x * ca - y * sa, x * sa + y * ca) for x, y in p] for p in occs]
    assert _covered_area_in_convex_tri(tri_r, occs_r, 1e-11) == pytest.approx(25.5, abs=1e-11)


@pytest.mark.skipif(not vtk_available(), reason="VTK C++ only available inside Slicer runtime")
def test_05_p1_10_vtk_matches_numpy_on_astra_repros() -> None:
    """When VTK is present (PythonSlicer), backend='vtk' matches backend='numpy' identically on #10 repros."""
    for a_val, exp_frac in ((2.0, 0.30), (1.625, 0.3375)):
        v, f, fl, _ = _make_astra_overhang_mesh(a_val)
        for deg in (0.0, 45.0):
            rot_z = Rotation.from_euler("z", deg, degrees=True).as_matrix()
            v_r = v @ rot_z.T
            c_np = insertion_direction_check(
                (v_r, f), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", region_faces=fl, backend="numpy"
            )
            c_vtk = insertion_direction_check(
                (v_r, f), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", region_faces=fl, backend="vtk"
            )
            assert c_vtk.backend == "vtk" and c_np.backend == "numpy"
            assert c_vtk.fraction == pytest.approx(exp_frac, abs=1e-12)
            assert c_vtk.fraction == pytest.approx(c_np.fraction, abs=1e-12)
            assert c_vtk.status == "FAIL" and c_np.status == "FAIL"

            u_np = undercut_map((v_r, f), (0.0, 0.0, -1.0), 0.05, region_faces=fl, include_faces=True, backend="numpy")
            u_vtk = undercut_map((v_r, f), (0.0, 0.0, -1.0), 0.05, region_faces=fl, include_faces=True, backend="vtk")
            assert np.array_equal(u_np.is_undercut, u_vtk.is_undercut)
            assert u_np.face_is_undercut is not None and u_vtk.face_is_undercut is not None
            assert np.array_equal(u_np.face_is_undercut, u_vtk.face_is_undercut)


# =============================================================================
# 2. Finding #11 P1: Exact Contact Face Deduplication in guide_hug.py
# =============================================================================


def test_06_p1_11_astra_exact_duplicate_flipped_and_fresh_vertex_patch_fail() -> None:
    """Exact Astra #11 repro: square [-2,2]^2 (area=16 < 24 FAIL) must NOT inflate to 32 PASS under duplication."""
    v, f, kw = _astra_tripod_square()

    cases = [
        ("base", v, f),
        ("repeated_faces", v, np.vstack([f, f])),
        ("repeated_5x", v, np.tile(f, (5, 1))),
        ("reversed_winding_dup", v, np.vstack([f, f[:, ::-1]])),
        ("cyclic_permuted_dup", v, np.vstack([f, f[:, [1, 2, 0]], f[:, [2, 0, 1]]])),
        ("fresh_vertex_dup_patch", np.vstack([v, v]), np.vstack([f, f + 4])),
        ("fresh_vertex_flipped_patch", np.vstack([v, v]), np.vstack([f, f[:, ::-1] + 4])),
    ]
    for label, vc, fc in cases:
        rep = evaluate_guide_seating_tripod_stability(vc, fc, **kw)
        assert rep.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-12), label
        assert rep.support_polygon_area_mm2 == pytest.approx(16.0, abs=1e-12), label
        assert rep.ap_spread_mm == pytest.approx(4.0, abs=1e-12), label
        assert rep.min_sleeve_margin_mm == pytest.approx(2.0, abs=1e-12), label
        assert rep.n_active_contact_faces == 2, label
        assert rep.n_active_contact_vertices == 4, label
        assert rep.active_contact_area_passed is False, label
        assert rep.status == "FAIL" and rep.passed is False, label
        assert rep.failure_reasons == (TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN,), label


def test_07_p1_11_opposite_diagonal_subdivided_and_partial_coplanar_overlaps() -> None:
    """Adversarial #11 variants: opposite-diagonal overlay, subdivided overlay (both orders), & partial overlap union."""
    v, f, kw = _astra_tripod_square()

    # 1. Opposite diagonal overlay with fresh vertices: (0,1,2),(0,2,3) + (4,5,7),(5,6,7) -> exact 16.0 FAIL
    f_opp = np.array([[4, 5, 7], [5, 6, 7]], dtype=np.int64)
    rep_opp = evaluate_guide_seating_tripod_stability(np.vstack([v, v]), np.vstack([f, f_opp]), **kw)
    assert rep_opp.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-12)
    assert rep_opp.status == "FAIL" and rep_opp.passed is False

    # 2. Subdivided 4-tri center-vertex overlay (coarse-first AND fine-first!) -> exact 16.0 FAIL
    v_sub = np.vstack([v, v, [[0.0, 0.0, 0.0]]])
    f_fine = np.array([[4, 5, 8], [5, 6, 8], [6, 7, 8], [7, 4, 8]], dtype=np.int64)
    rep_cf = evaluate_guide_seating_tripod_stability(v_sub, np.vstack([f, f_fine]), **kw)
    rep_fc = evaluate_guide_seating_tripod_stability(v_sub, np.vstack([f_fine, f]), **kw)
    assert rep_cf.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-12)
    assert rep_fc.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-12)
    assert rep_cf.status == "FAIL" and rep_fc.status == "FAIL"

    # 3. Partial overlap [-2, 2]^2 ∪ [-1, 3]x[-2, 2] -> true union area = 5*4 = 20.0 (FAIL < 24), NOT 32.0!
    v_shift1 = v + np.array([1.0, 0.0, 0.0])
    rep_p20 = evaluate_guide_seating_tripod_stability(np.vstack([v, v_shift1]), np.vstack([f, f + 4]), **kw)
    assert rep_p20.active_contact_area_mm2 == pytest.approx(20.0, abs=1e-11)
    assert rep_p20.status == "FAIL" and rep_p20.passed is False

    # 4. Partial overlap [-2, 2]^2 ∪ [0, 4]x[-2, 2] -> true union area = 6*4 = 24.0 (PASS >= 24)
    v_shift2 = v + np.array([2.0, 0.0, 0.0])
    rep_p24 = evaluate_guide_seating_tripod_stability(np.vstack([v, v_shift2]), np.vstack([f, f + 4]), **kw)
    assert rep_p24.active_contact_area_mm2 == pytest.approx(24.0, abs=1e-11)
    assert rep_p24.status == "PASS" and rep_p24.passed is True


def test_08_p1_11_se3_1000mm_micro_noise_sloped_3d_parallel_sheets_and_high_multiplicity() -> None:
    """SE(3) 1000 mm + 1e-12 noise dedup, 45° sloped 3D duplicate, distinct parallel sheets, STL soup, & 200x stack."""
    v, f, kw = _astra_tripod_square()
    base_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    base_sleeve = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)

    # 1. SE(3) 1000 mm across 8 random rotations with fresh-vertex duplicate + 1e-12 mm perturbation
    rng_noise = np.random.default_rng(122)
    v_dup_noisy = np.vstack([v, v + rng_noise.uniform(-1e-12, 1e-12, size=v.shape)])
    f_dup_noisy = np.vstack([f, f + 4])
    for seed in range(8):
        rot, trans = _se3_transform(1240 + seed, t_norm=1000.0)
        rep = evaluate_guide_seating_tripod_stability(
            v_dup_noisy @ rot.T + trans,
            f_dup_noisy,
            insertion_axis_lps=rot @ base_axis,
            sleeve_centers_lps=base_sleeve @ rot.T + trans,
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=2.0,
            min_active_contact_area_mm2=24.0,
        )
        assert rep.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-9)
        assert rep.status == "FAIL" and rep.passed is False

    # 2. 45°-sloped 3D triangle duplicated 3 ways -> exact 3D area 200*sqrt(2) (NOT 600*sqrt(2) and NOT 2D 200!)
    v_slope = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 20.0]], dtype=np.float64)
    v_slope_dup = np.vstack([v_slope, v_slope])
    f_slope_dup = np.array([[0, 1, 2], [2, 1, 0], [3, 4, 5]], dtype=np.int64)
    rep_slope = evaluate_guide_seating_tripod_stability(
        v_slope_dup,
        f_slope_dup,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[5.0, 5.0, 10.0]],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=199.0,
        min_ap_spread_mm=10.0,
        min_active_contact_area_mm2=280.0,
    )
    assert rep_slope.support_polygon_area_mm2 == pytest.approx(200.0, abs=1e-11)
    assert rep_slope.active_contact_area_mm2 == pytest.approx(200.0 * math.sqrt(2.0), rel=1e-12)
    assert rep_slope.n_active_contact_faces == 1
    assert rep_slope.status == "PASS"

    # 3. Physically distinct parallel sheets (z=0 and z=0.5 mm) -> both count -> exact 32.0 PASS
    v_par = np.vstack([v, v + np.array([0.0, 0.0, 0.5])])
    f_par = np.vstack([f, f + 4])
    rep_par = evaluate_guide_seating_tripod_stability(v_par, f_par, **kw)
    assert rep_par.active_contact_area_mm2 == pytest.approx(32.0, abs=1e-12)
    assert rep_par.n_active_contact_faces == 4
    assert rep_par.status == "PASS" and rep_par.passed is True

    # 4. Unindexed non-overlapping STL triangle soup (6 distinct vertices for 2 adjacent triangles) -> exact 16.0
    v_soup = np.vstack([v[f[0]], v[f[1]]])
    f_soup = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    rep_soup = evaluate_guide_seating_tripod_stability(v_soup, f_soup, **kw)
    assert rep_soup.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-12)
    assert rep_soup.n_active_contact_faces == 2
    assert rep_soup.status == "FAIL"

    # 5. High-multiplicity 200 fresh-vertex copies (400 faces) -> exact 16.0 FAIL quickly
    v_200 = np.tile(v, (200, 1))
    f_200 = np.vstack([f + 4 * k for k in range(200)])
    rep_200 = evaluate_guide_seating_tripod_stability(v_200, f_200, **kw)
    assert rep_200.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-11)
    assert rep_200.n_active_contact_faces == 2
    assert rep_200.status == "FAIL"


def test_09_p1_11_curved_facet_chain_preserves_all_non_overlapping_facets() -> None:
    """Smooth high-resolution curved cylinder band never drops turned facets even when adjacent normals differ slightly."""
    # Build open cylinder of radius 10, height 4, 360 segments (1-deg facets) plus 1 duplicated strip
    n_seg = 360
    r = 10.0
    h = 4.0
    ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    bot = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.zeros(n_seg)])
    top = np.column_stack([r * np.cos(ang), r * np.sin(ang), np.full(n_seg, h)])
    v_cyl = np.vstack([bot, top])
    faces_cyl: List[List[int]] = []
    for k in range(n_seg):
        k2 = (k + 1) % n_seg
        faces_cyl.append([k, k2, n_seg + k2])
        faces_cyl.append([k, n_seg + k2, n_seg + k])
    f_cyl = np.asarray(faces_cyl, dtype=np.int64)
    chord = 2.0 * r * math.sin(math.pi / n_seg)
    expected_area = n_seg * chord * h

    # Duplicate the entire cylinder with fresh vertices!
    v_dup = np.vstack([v_cyl, v_cyl])
    f_dup = np.vstack([f_cyl, f_cyl + len(v_cyl)])

    rep = evaluate_guide_seating_tripod_stability(
        v_dup,
        f_dup,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[0.0, 0.0, 2.0]],
        min_support_margin_mm=5.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=15.0,
        min_active_contact_area_mm2=200.0,
    )
    assert rep.active_contact_area_mm2 == pytest.approx(expected_area, rel=1e-11)
    assert rep.n_active_contact_faces == len(f_cyl)
    assert rep.status == "PASS"


# =============================================================================
# 3. AUDIT-V2122 R2 Closure Tests (P1-1, P1-2, P2-1, P2-2, P3-1)
# =============================================================================


def test_10_p1_1_footprint_exact_clipping_convex_concave_vertical_and_se3() -> None:
    """P1-1: FootprintSpec path clips triangles exactly (convex, concave, vertical, SE(3) 1000mm, search)."""
    from ivn.guide_body import FootprintSpec
    from ivn.insertion import search_insertion_direction

    # 1. Exact AUDIT-V2122 P1-1 repro: a=4.0 overhang, FootprintSpec x in [-2, 5], y in [0, 5], w in [-0.5, 0.5].
    # Exact closed-prism surface inside footprint: floor [-2,5]x[0,5] (35.0, shadow 5.0) +
    # inner wall x=5, z in [0,0.5], y in [0,5] (2.5, 100% shadow) + end-cap y=5, x in [-2,5], z in [-0.5,0] (3.5, 0% shadow)
    # -> exact area = 41.0, shadow = 7.5, fraction = 7.5/41.0 = 0.182927 FAIL across ALL triangulations (no diagB 0.01 PASS!).
    fp_ref = FootprintSpec(
        polygon_uv_mm=((-2.0, 0.0), (5.0, 0.0), (5.0, 5.0), (-2.0, 5.0)),
        origin_lps=(0.0, 0.0, 0.0),
        insertion_axis_lps=(0.0, 0.0, -1.0),
        w_min_mm=-0.5,
        w_max_mm=0.5,
    )
    r_fp = fp_ref.rotation()
    world_rect = np.array([[-2.0, 0.0, 0.0], [5.0, 0.0, 0.0], [5.0, 5.0, 0.0], [-2.0, 5.0, 0.0]])
    uv_rect = tuple((float(p[0]), float(p[1])) for p in (world_rect @ r_fp.T)[:, :2])
    fp_rect = FootprintSpec(
        polygon_uv_mm=uv_rect,
        origin_lps=(0.0, 0.0, 0.0),
        insertion_axis_lps=(0.0, 0.0, -1.0),
        w_min_mm=-0.5,
        w_max_mm=0.5,
    )
    for label, splits, flip in [
        ("2tri_diagA", (), False),
        ("2tri_diagB", (), True),
        ("split_fine", (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0), False),
    ]:
        v, f, _, _ = _make_astra_overhang_mesh(4.0, floor_splits_x=splits, flip_floor_diag=flip)
        chk = insertion_direction_check(
            (v, f), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", footprint=fp_rect
        )
        assert chk.region_area_mm2 == pytest.approx(41.0, abs=1e-11), label
        assert chk.undercut_area_mm2 == pytest.approx(7.5, abs=1e-11), label
        assert chk.fraction == pytest.approx(7.5 / 41.0, abs=1e-12), label
        assert chk.status == "FAIL" and chk.passed is False, label

    # 1b. Strictly interior floor-only FootprintSpec: a=3.8, x in [-2.0, 4.8], y in [0.0, 4.8], w in [-0.5, 0.5]
    # (zero flush exterior/inner walls) -> exact area = 6.8*4.8 = 32.64, shadow [3.8,4.8]x[0,4.8] = 4.8 -> 4.8/32.64 FAIL.
    world_int = np.array([[-2.0, 0.0, 0.0], [4.8, 0.0, 0.0], [4.8, 4.8, 0.0], [-2.0, 4.8, 0.0]])
    uv_int = tuple((float(p[0]), float(p[1])) for p in (world_int @ r_fp.T)[:, :2])
    fp_int = FootprintSpec(
        polygon_uv_mm=uv_int,
        origin_lps=(0.0, 0.0, 0.0),
        insertion_axis_lps=(0.0, 0.0, -1.0),
        w_min_mm=-0.5,
        w_max_mm=0.5,
    )
    for label, splits, flip in [("int_diagA", (), False), ("int_diagB", (), True), ("int_split", (-1.0, 1.5, 3.8), False)]:
        v, f, _, _ = _make_astra_overhang_mesh(3.8, floor_splits_x=splits, flip_floor_diag=flip)
        chk_i = insertion_direction_check(
            (v, f), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", footprint=fp_int
        )
        assert chk_i.region_area_mm2 == pytest.approx(32.64, abs=1e-10), label
        assert chk_i.undercut_area_mm2 == pytest.approx(4.8, abs=1e-10), label
        assert chk_i.fraction == pytest.approx(4.8 / 32.64, abs=1e-12), label
        assert chk_i.status == "FAIL", label

    # 2. Strictly interior concave (U/L-shaped) FootprintSpec: [-4.8, 4.8]^2 minus [0, 3]x[-4.8, 0]
    # -> area = 9.6*9.6 - 3*4.8 = 77.76; roof [3.8, 4.8]x[-4.8, 4.8] inside L-shape -> shadow = 1.0*9.6 = 9.6!
    world_concave = np.array(
        [
            [-4.8, -4.8, 0.0], [0.0, -4.8, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0],
            [3.0, -4.8, 0.0], [4.8, -4.8, 0.0], [4.8, 4.8, 0.0], [-4.8, 4.8, 0.0],
        ]
    )
    uv_concave = tuple((float(p[0]), float(p[1])) for p in (world_concave @ r_fp.T)[:, :2])
    fp_concave = FootprintSpec(
        polygon_uv_mm=uv_concave,
        origin_lps=(0.0, 0.0, 0.0),
        insertion_axis_lps=(0.0, 0.0, -1.0),
        w_min_mm=-0.5,
        w_max_mm=0.5,
    )
    for label, splits, flip in [("concave_diagA", (), False), ("concave_diagB", (), True), ("concave_split", (0.0, 3.0, 3.8), False)]:
        v, f, _, _ = _make_astra_overhang_mesh(3.8, floor_splits_x=splits, flip_floor_diag=flip)
        chk_c = insertion_direction_check(
            (v, f), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", footprint=fp_concave
        )
        assert chk_c.region_area_mm2 == pytest.approx(77.76, abs=1e-10), label
        assert chk_c.undercut_area_mm2 == pytest.approx(9.6, abs=1e-10), label
        assert chk_c.fraction == pytest.approx(9.6 / 77.76, abs=1e-11), label
        assert chk_c.status == "FAIL", label

    # 3. Vertical inner wall clipped to w slab (w = -z in [-2.0, -0.5] => z in [0.5, 2.0], height 1.5, width 6 -> area 9.0, 100% undercut)
    world_wall_rect = np.array([[4.5, -3.0, 0.0], [5.5, -3.0, 0.0], [5.5, 3.0, 0.0], [4.5, 3.0, 0.0]])
    uv_wall = tuple((float(p[0]), float(p[1])) for p in (world_wall_rect @ r_fp.T)[:, :2])
    fp_wall = FootprintSpec(
        polygon_uv_mm=uv_wall,
        origin_lps=(0.0, 0.0, 0.0),
        insertion_axis_lps=(0.0, 0.0, -1.0),
        w_min_mm=-2.0,
        w_max_mm=-0.5,
    )
    vw, fw, _, _ = _make_astra_overhang_mesh(2.0)
    chk_w = insertion_direction_check(
        (vw, fw), (0.0, 0.0, -1.0), eps=0.05, max_undercut_fraction=0.10, jaw="lower", footprint=fp_wall
    )
    assert chk_w.region_area_mm2 == pytest.approx(9.0, abs=1e-10)
    assert chk_w.undercut_area_mm2 == pytest.approx(9.0, abs=1e-10)
    assert chk_w.fraction == pytest.approx(1.0, abs=1e-12)

    # 4. SE(3) 1000 mm invariance + search_insertion_direction diagA == diagB invariance
    v_a, f_a, _, _ = _make_astra_overhang_mesh(3.8, flip_floor_diag=False)
    v_b, f_b, _, _ = _make_astra_overhang_mesh(3.8, flip_floor_diag=True)
    for seed in range(4):
        rot, trans = _se3_transform(1280 + seed, t_norm=1000.0)
        d_se3 = rot @ np.array([0.0, 0.0, -1.0])
        u_se3 = rot @ fp_int.u_axis_lps
        fp_se3 = FootprintSpec(
            polygon_uv_mm=uv_int,
            origin_lps=trans,
            insertion_axis_lps=d_se3,
            w_min_mm=-0.5,
            w_max_mm=0.5,
            u_axis_lps=u_se3,
        )
        c_se3 = insertion_direction_check_ratio_only(
            (v_b @ rot.T + trans, f_b), d_se3, eps=0.05, max_undercut_fraction=0.10, footprint=fp_se3
        )
        assert c_se3.region_area_mm2 == pytest.approx(32.64, abs=1e-8)
        assert c_se3.fraction == pytest.approx(4.8 / 32.64, abs=1e-10)
        assert c_se3.status == "FAIL"

    sr_a = search_insertion_direction(
        (v_a, f_a), (0.0, 0.0, -1.0), eps=0.05, max_tilt_deg=15.0, n_rings=1, n_azimuth=4, footprint=fp_int
    )
    sr_b = search_insertion_direction(
        (v_b, f_b), (0.0, 0.0, -1.0), eps=0.05, max_tilt_deg=15.0, n_rings=1, n_azimuth=4, footprint=fp_int
    )
    assert sr_a.fraction == pytest.approx(sr_b.fraction, abs=1e-11)


def test_11_p1_2_stl_float32_and_submicron_near_coplanar_tripod_dedup() -> None:
    """P1-2: Binary-STL float32 quantization, sub-micron stacked sheets & tiny tilts do NOT flip FAIL -> PASS."""
    v, f, kw = _astra_tripod_square()
    f_opp = np.array([[4, 5, 7], [5, 6, 7]], dtype=np.int64)

    # 1. Sub-micron stacked sheets (dz up to 5e-4 mm) -> exact 16.0 FAIL; distinct sheets (>= 0.05 mm) -> 32.0 PASS
    for dz in (5e-7, 1e-6, 1e-5, 1e-4, 5e-4):
        rep = evaluate_guide_seating_tripod_stability(
            np.vstack([v, v + [0.0, 0.0, dz]]), np.vstack([f, f + 4]), **kw
        )
        assert rep.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-11), dz
        assert rep.n_active_contact_faces == 2, dz
        assert rep.status == "FAIL" and rep.passed is False, dz
    for dz_dist in (0.05, 0.5):
        rep_d = evaluate_guide_seating_tripod_stability(
            np.vstack([v, v + [0.0, 0.0, dz_dist]]), np.vstack([f, f + 4]), **kw
        )
        assert rep_d.active_contact_area_mm2 == pytest.approx(32.0, abs=1e-11), dz_dist
        assert rep_d.status == "PASS" and rep_d.passed is True, dz_dist

    # 2. Tiny tilts (5e-7 .. 1e-4 rad) & xyz micro-noise (1e-6, 1e-5 mm) -> FAIL (~16.0, never 32.0)
    for tilt_rad in (5e-7, 2e-6, 1e-5, 1e-4):
        rx = Rotation.from_euler("x", tilt_rad, degrees=False).as_matrix()
        rep_t = evaluate_guide_seating_tripod_stability(np.vstack([v, v @ rx.T]), np.vstack([f, f + 4]), **kw)
        assert rep_t.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-6), tilt_rad
        assert rep_t.status == "FAIL" and rep_t.passed is False, tilt_rad

    rng = np.random.default_rng(1227)
    for eps_n in (1e-6, 1e-5):
        vn = np.vstack([v, v + rng.uniform(-eps_n, eps_n, size=v.shape)])
        rep_n = evaluate_guide_seating_tripod_stability(vn, np.vstack([f, f + 4]), **kw)
        assert rep_n.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-3), eps_n
        assert rep_n.status == "FAIL" and rep_n.passed is False, eps_n

    # 3. Binary STL (float32) opposite-diagonal overlay & float64+float32 round-trip at 10..1000 mm SE(3)!
    base_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    base_sleeve = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)
    for offset_mm in (10.0, 50.0, 100.0, 1000.0):
        rot, trans = _se3_transform(1290 + int(offset_mm), t_norm=offset_mm)
        v_world = v @ rot.T + trans
        v_stl = v_world.astype(np.float32).astype(np.float64)
        kw_se3 = dict(
            insertion_axis_lps=rot @ base_axis,
            sleeve_centers_lps=base_sleeve @ rot.T + trans,
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=2.0,
            min_active_contact_area_mm2=24.0,
        )
        # Pure float32 STL opposite-diagonal overlay (exact Audit P1-2 repro at 100mm & 1000mm)
        rep_stl = evaluate_guide_seating_tripod_stability(
            np.vstack([v_stl, v_stl]), np.vstack([f, f_opp]), **kw_se3
        )
        assert rep_stl.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-3), offset_mm
        assert rep_stl.n_active_contact_faces == 2, offset_mm
        assert rep_stl.status == "FAIL" and rep_stl.passed is False, offset_mm

        # Float64 + float32 STL round-trip duplicate
        rep_mix = evaluate_guide_seating_tripod_stability(
            np.vstack([v_world, v_stl]), np.vstack([f, f + 4]), **kw_se3
        )
        assert rep_mix.active_contact_area_mm2 == pytest.approx(16.0, abs=1e-2), offset_mm
        assert rep_mix.status == "FAIL" and rep_mix.passed is False, offset_mm


def test_12_p2_1_exact_z_eq_eps_se3_1000mm_deadband_invariance() -> None:
    """P2-1: Roof at exact z_top == eps stays 0.0 PASS across 16 random SE(3) 1000 mm poses (zero deadband flip)."""
    v_eq, f_eq, fl_eq, _ = _make_astra_overhang_mesh(2.0, roof_z_low=0.02, roof_z_high=0.05)
    d0 = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    for seed in range(16):
        rot, trans = _se3_transform(1300 + seed, t_norm=1000.0)
        chk = insertion_direction_check_ratio_only(
            (v_eq @ rot.T + trans, f_eq), rot @ d0, eps=0.05, max_undercut_fraction=0.10, region_faces=fl_eq
        )
        assert chk.fraction == pytest.approx(0.0, abs=1e-12), seed
        assert chk.status == "PASS" and chk.passed is True, seed

    # Strictly above eps (z_top = 0.0501) stays exact 0.30 FAIL across SE(3) 1000 mm
    v_hi, f_hi, fl_hi, _ = _make_astra_overhang_mesh(2.0, roof_z_low=0.02, roof_z_high=0.0501)
    for seed in range(4):
        rot, trans = _se3_transform(1350 + seed, t_norm=1000.0)
        chk_hi = insertion_direction_check_ratio_only(
            (v_hi @ rot.T + trans, f_hi), rot @ d0, eps=0.05, max_undercut_fraction=0.10, region_faces=fl_hi
        )
        assert chk_hi.fraction == pytest.approx(0.30, abs=1e-10), seed
        assert chk_hi.status == "FAIL", seed


def test_13_p2_2_tripod_dedup_performance_curved_ribbon_and_large_dup() -> None:
    """P2-2: Gently curved 2000-face ribbon (axis-aligned & SE(3)) and 20k-face dup stay strictly sub-second/fast."""
    import time

    n_rib = 1000
    theta_step = 2e-6
    ang = np.arange(n_rib + 1, dtype=np.float64) * theta_step
    r_c = 5000.0
    v_l = np.column_stack([r_c * np.sin(ang), np.full(n_rib + 1, -2.0), r_c * (np.cos(ang) - 1.0)])
    v_r = np.column_stack([r_c * np.sin(ang), np.full(n_rib + 1, 2.0), r_c * (np.cos(ang) - 1.0)])
    v_rib = np.vstack([v_l, v_r])
    f_rib = np.asarray(
        [[k, k + 1, (n_rib + 1) + k + 1] for k in range(n_rib)]
        + [[k, (n_rib + 1) + k + 1, (n_rib + 1) + k] for k in range(n_rib)],
        dtype=np.int64,
    )
    exp_rib = float(
        np.sum(0.5 * np.linalg.norm(np.cross(v_rib[f_rib[:, 1]] - v_rib[f_rib[:, 0]], v_rib[f_rib[:, 2]] - v_rib[f_rib[:, 0]]), axis=1))
    )

    for label, use_se3 in (("axis", False), ("se3_1000mm", True)):
        if use_se3:
            rot, trans = _se3_transform(1400, t_norm=1000.0)
            vc = v_rib @ rot.T + trans
            ax = rot @ np.array([0.0, 0.0, -1.0])
            sl = np.array([[5.0, 0.0, 2.0]]) @ rot.T + trans
        else:
            vc, ax, sl = v_rib, (0.0, 0.0, -1.0), [[5.0, 0.0, 2.0]]
        t0 = time.perf_counter()
        rep = evaluate_guide_seating_tripod_stability(
            vc, f_rib,
            insertion_axis_lps=ax, sleeve_centers_lps=sl,
            min_support_margin_mm=0.1, min_support_polygon_area_mm2=1.0,
            min_ap_spread_mm=1.0, min_active_contact_area_mm2=1.0,
        )
        dt = time.perf_counter() - t0
        assert rep.active_contact_area_mm2 == pytest.approx(exp_rib, rel=1e-10), label
        assert rep.n_active_contact_faces == 2000, label
        assert dt < 1.5, f"{label} curved ribbon regression: {dt:.3f}s"

    # Large 10,000-face curved patch + 2x exact fresh-vertex dup AND 2x 1e-5 noisy dup
    nx_g, ny_g = 100, 50
    gx = np.linspace(-10.0, 10.0, nx_g + 1)
    gy = np.linspace(-5.0, 5.0, ny_g + 1)
    xx, yy = np.meshgrid(gx, gy, indexing="ij")
    zz = 0.05 * (xx * xx - 0.5 * yy * yy)
    vg = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    fg_list: List[List[int]] = []
    stride = ny_g + 1
    for ix in range(nx_g):
        for iy in range(ny_g):
            p00 = ix * stride + iy
            p10 = (ix + 1) * stride + iy
            p11 = p10 + 1
            p01 = p00 + 1
            fg_list.append([p00, p10, p11])
            fg_list.append([p00, p11, p01])
    fg = np.asarray(fg_list, dtype=np.int64)
    exp_g = float(np.sum(0.5 * np.linalg.norm(np.cross(vg[fg[:, 1]] - vg[fg[:, 0]], vg[fg[:, 2]] - vg[fg[:, 0]]), axis=1)))
    kw_g = dict(
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[0.0, 0.0, 5.0]],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=100.0,
        min_ap_spread_mm=5.0,
        min_active_contact_area_mm2=100.0,
    )
    t0 = time.perf_counter()
    rep_g2 = evaluate_guide_seating_tripod_stability(np.vstack([vg, vg]), np.vstack([fg, fg + len(vg)]), **kw_g)
    dt_g2 = time.perf_counter() - t0
    assert rep_g2.active_contact_area_mm2 == pytest.approx(exp_g, rel=1e-11)
    assert rep_g2.n_active_contact_faces == len(fg)
    assert dt_g2 < 2.0, f"20k exact dup regression: {dt_g2:.3f}s"

    rng_g = np.random.default_rng(1401)
    vg_noisy = np.vstack([vg, vg + rng_g.uniform(-1e-5, 1e-5, size=vg.shape)])
    t0 = time.perf_counter()
    rep_gn = evaluate_guide_seating_tripod_stability(vg_noisy, np.vstack([fg, fg + len(vg)]), **kw_g)
    dt_gn = time.perf_counter() - t0
    assert rep_gn.active_contact_area_mm2 == pytest.approx(exp_g, rel=1e-3)
    assert dt_gn < 4.0, f"20k noisy dup regression: {dt_gn:.3f}s"


def test_14_p3_1_no_unused_vtk_locator_in_search_and_updated_docstrings() -> None:
    """P3-1: search_insertion_direction does not build an unused _VtkLocator; docstrings match disk model."""
    import inspect
    import ivn.insertion as ins_mod

    src_search = inspect.getsource(ins_mod.search_insertion_direction)
    assert "_VtkLocator" not in src_search
    sig_ua = inspect.signature(ins_mod._face_undercut_area)
    assert "vloc" not in sig_ua.parameters
    assert "5 tia" not in (ins_mod.__doc__ or "")
    assert "5 tia" not in (ins_mod.undercut_map.__doc__ or "")
