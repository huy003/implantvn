"""Wave19-Geom regression: SE(3)-invariant coplanar self-intersection, guide_body iso gate, sinus K11 floor.

Closes (Opus geom audit part 1 / part 2, SHA b2fe21b0):
- P1-1 ``ivn/mesh_selfint.py``: coplanar overlap of faces sharing NO vertex was dropped once rigid
  rounding lifted the tips off the plane (missed 260/400 SE(3) poses; box face contact 21/300).
- P2-1 ``ivn/guide_body.py``: the iso-surface self-intersection gate used ``check_patch=False`` and
  ignored coplanar double sheets.
- P2-1 ``ivn/sinus.py``: certified ``implant_sinus_protrusion_mm`` measured against the DISPLAY floor
  instead of the K11 lower-bound floor.

Analytic answers only (no real-case data in this file).
"""
from __future__ import annotations

import numpy as np
import pytest

from ivn import sinus
from ivn.guide_body import _iso_self_intersection_count
from ivn.mesh_ops import _brush_intersection_count
from ivn.mesh_selfint import self_intersections

T_NORM_MM = 1000.0


def _rot(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    r = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])
    assert np.allclose(r @ r.T, np.eye(3), atol=1e-12) and np.linalg.det(r) > 0.0
    return r


def _poses(seed: int, n_se3: int, n_so3: int = 0):
    """Identity, ``n_se3`` random SE(3) poses with ||T|| = 1000 mm, ``n_so3`` pure rotations."""
    rng = np.random.default_rng(seed)
    out = [(np.eye(3), np.zeros(3))]
    for _ in range(n_se3):
        t = rng.normal(size=3)
        out.append((_rot(rng), t * (T_NORM_MM / np.linalg.norm(t))))
    for _ in range(n_so3):
        out.append((_rot(rng), np.zeros(3)))
    return out


def _apply(v: np.ndarray, pose) -> np.ndarray:
    r, t = pose
    return v @ r.T + t


# ------------------------------------------------------------------ fixtures (analytic geometry)

def _disjoint_coplanar_pair():
    # A=(0,0,0),(4,0,0),(0,4,0); B=(1,1,0),(5,1,0),(1,5,0): no shared vertex, overlap area = 4.5 mm^2
    v = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [1, 1, 0], [5, 1, 0], [1, 5, 0]], dtype=np.float64)
    f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    return v, f


def _box(lo, hi, rz_deg: float = 0.0, center_xy=None):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    if rz_deg:
        a = np.radians(rz_deg)
        cxy = np.asarray(center_xy, float)
        rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        c[:, :2] = (c[:, :2] - cxy) @ rz.T + cxy
    # outward-oriented, closed, manifold: 12 triangles
    f = np.array([
        [0, 2, 1], [1, 2, 3],      # z = lo (bottom, -z)
        [4, 5, 6], [5, 7, 6],      # z = hi (top, +z)
        [0, 1, 4], [1, 5, 4],      # y = lo
        [2, 6, 3], [3, 6, 7],      # y = hi
        [0, 4, 2], [2, 4, 6],      # x = lo
        [1, 3, 5], [3, 7, 5],      # x = hi
    ], dtype=np.int64)
    return c, f


def _box_on_box():
    """Box A=[0,4]^3; 2x2x2 box rotated 45 deg about z sitting on A's top face (pure area contact)."""
    va, fa = _box((0, 0, 0), (4, 4, 4))
    vb, fb = _box((1, 1, 4), (3, 3, 6), rz_deg=45.0, center_xy=(2.0, 2.0))
    # footprint half-diagonal sqrt(2) around (2,2) lies strictly inside [0,4]^2
    assert np.all((vb[:, :2] > 0.5) & (vb[:, :2] < 3.5))
    return np.vstack([va, vb]), np.vstack([fa, fb + len(va)])


def _icosphere(sub: int, radius: float = 10.0):
    t = (1 + 5 ** 0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
         (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
         (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    pts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    for _ in range(sub):
        cache: dict = {}
        nf = []

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                m = pts[a] + pts[b]
                pts.append(m / np.linalg.norm(m))
                cache[k] = len(pts) - 1
            return cache[k]

        for a, b, c in f:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = nf
    return np.array(pts) * radius, np.array(f, dtype=np.int64)


# ------------------------------------------------------------------ P1-1: disjoint-vertex coplanar overlap

def test_disjoint_coplanar_overlap_identity_reports_one_hit():
    v, f = _disjoint_coplanar_pair()
    assert self_intersections(v, f, check_patch=True)[0] == 1
    assert _brush_intersection_count(v, f) == 1


def test_disjoint_coplanar_overlap_is_se3_and_so3_invariant():
    """Identity + 100 SE(3) (||T||=1000 mm) + 50 SO(3): 100 % hits (old code missed 260/400 SE(3))."""
    v, f = _disjoint_coplanar_pair()
    poses = _poses(seed=19001, n_se3=100, n_so3=50)
    misses = [i for i, p in enumerate(poses) if self_intersections(_apply(v, p), f, check_patch=True)[0] < 1]
    assert misses == [], f"missed {len(misses)}/{len(poses)} poses: {misses[:10]}"
    brush_miss = [i for i, p in enumerate(poses) if _brush_intersection_count(_apply(v, p), f) < 1]
    assert brush_miss == [], f"_brush_intersection_count missed {len(brush_miss)}/{len(poses)}"


def test_disjoint_coplanar_overlap_reversed_face_order_and_query():
    v, f = _disjoint_coplanar_pair()
    for p in _poses(seed=19002, n_se3=20):
        vv = _apply(v, p)
        assert self_intersections(vv, f[::-1].copy(), check_patch=True)[0] == 1
        assert self_intersections(vv, f, check_patch=True, query=np.array([1]))[0] == 1
        assert self_intersections(vv, f, check_patch=True, backend="bvh")[0] == 1


def test_box_face_contact_is_se3_invariant_in_selfint_and_brush_gate():
    """Closed-manifold face-to-face contact: identity + 60 SE(3) -> both gates >= 1 (old: 21/300 clean)."""
    v, f = _box_on_box()
    assert self_intersections(v, f, check_patch=True)[0] >= 1
    poses = _poses(seed=19003, n_se3=60)
    si_miss, br_miss = [], []
    for i, p in enumerate(poses):
        vv = _apply(v, p)
        if self_intersections(vv, f, check_patch=True)[0] < 1:
            si_miss.append(i)
        if _brush_intersection_count(vv, f) < 1:
            br_miss.append(i)
    assert si_miss == [], f"self_intersections clean on {len(si_miss)}/{len(poses)} poses"
    assert br_miss == [], f"_brush_intersection_count clean on {len(br_miss)}/{len(poses)} poses"


# ------------------------------------------------------------------ zero false positives

def test_parallel_sheets_1e3mm_apart_are_never_hits():
    v, f = _disjoint_coplanar_pair()
    v = v.copy()
    v[3:, 2] = 1e-3   # B lifted 1 um off A's plane: separated, overlap in projection only
    same = v.copy()
    same[3:] = v[:3] + np.array([0.0, 0.0, 1e-3])   # identical footprint, 1 um apart
    for vv0 in (v, same):
        for p in _poses(seed=19004, n_se3=50):
            vv = _apply(vv0, p)
            assert self_intersections(vv, f, check_patch=True)[0] == 0
            assert _brush_intersection_count(vv, f) == 0


def test_clean_convex_sphere_hull_has_zero_hits_under_se3():
    v, f = _icosphere(3)                     # 642 vertices / 1280 faces, closed convex
    assert len(v) == 642 and len(f) == 1280
    for p in _poses(seed=19005, n_se3=20):
        vv = _apply(v, p)
        assert self_intersections(vv, f, check_patch=True)[0] == 0
        assert _brush_intersection_count(vv, f) == 0


def test_separate_boxes_with_gap_have_zero_hits_under_se3():
    va, fa = _box((0, 0, 0), (4, 4, 4))
    vb, fb = _box((1, 1, 4.001), (3, 3, 6), rz_deg=45.0, center_xy=(2.0, 2.0))
    v, f = np.vstack([va, vb]), np.vstack([fa, fb + len(va)])
    for p in _poses(seed=19006, n_se3=30):
        vv = _apply(v, p)
        assert self_intersections(vv, f, check_patch=True)[0] == 0
        assert _brush_intersection_count(vv, f) == 0


def test_flat_fan_shared_neighbours_stay_clean_under_se3():
    # flat 6x6 grid sheet: every neighbour pair is coplanar and shares a vertex/edge, none overlaps
    n = 6
    xs = np.linspace(0.0, 10.0, n)
    gx, gy = np.meshgrid(xs, xs)
    v = np.c_[gx.ravel(), gy.ravel(), np.zeros(n * n)]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    f = np.r_[np.c_[a, b, d], np.c_[a, d, c]].astype(np.int64)
    for p in _poses(seed=19007, n_se3=20):
        assert self_intersections(_apply(v, p), f, check_patch=True)[0] == 0


# ------------------------------------------------------------------ P2-1: guide_body iso gate

def test_guide_body_iso_gate_counts_coplanar_double_sheet():
    v, f = _disjoint_coplanar_pair()
    # the old gate (check_patch=False, [0]) ignored this double sheet
    assert self_intersections(v, f)[0] == 0
    assert _iso_self_intersection_count(v, f) >= 1
    # float32-exact rigid motions (integer translation, axis permutation) keep the verdict
    perm = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    for r, t in ((np.eye(3), np.array([100.0, -250.0, 37.0])), (perm, np.array([-12.0, 8.0, 512.0]))):
        assert _iso_self_intersection_count(v @ r.T + t, f) >= 1


def test_guide_body_iso_gate_counts_box_face_contact_and_keeps_clean_meshes_clean():
    v, f = _box_on_box()
    assert _iso_self_intersection_count(v, f) >= 1
    vs, fs = _icosphere(3)
    assert _iso_self_intersection_count(vs + np.array([30.0, -20.0, 10.0]), fs) == 0
    vg, fg = _disjoint_coplanar_pair()
    vg = vg.copy()
    vg[3:, 2] = 0.01   # 10 um apart: float32-resolvable separation -> clean
    assert _iso_self_intersection_count(vg, fg) == 0


# ------------------------------------------------------------------ P2-1: sinus K11 lower-bound floor

def _rbh(display_floor_z: float, lower_bound_floor_z, *, certified: bool = True):
    return sinus.ResidualBoneHeightResult(
        rbh_mm=display_floor_z,
        rbh_after_budget_mm=display_floor_z - 0.5,
        error_budget_mm=0.5,
        discretization_mm=0.4,
        crest_point_lps=(0.0, 0.0, 0.0),
        sinus_floor_point_lps=(0.0, 0.0, display_floor_z),
        site_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        provenance={"rbh_status": "CERTIFIED" if certified else "UNKNOWN"},
        rbh_lower_bound_mm=(lower_bound_floor_z if certified else None),
        rbh_lower_bound_after_budget_mm=((lower_bound_floor_z - 0.5) if certified else None),
        sinus_floor_lower_bound_point_lps=(
            None if lower_bound_floor_z is None else (0.0, 0.0, lower_bound_floor_z)
        ),
    )


@pytest.mark.parametrize("length, expected", [(9.0, 0.0), (9.6, 0.0), (9.8, 0.2), (10.0, 0.4), (10.3, 0.7)])
def test_certified_protrusion_uses_k11_lower_bound_floor(length, expected):
    # display floor z=10.0, K11 floor z=9.6 (old code: 0.0 / 0.0 / 0.3 for L = 9.8 / 10.0 / 10.3)
    r = _rbh(10.0, 9.6)
    got = sinus.implant_sinus_protrusion_mm(r, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), length)
    assert got == pytest.approx(expected, abs=1e-12)


def test_certified_protrusion_never_below_display_floor_value():
    # lower-bound point beyond the display floor must not shrink the protrusion (min of the two floors)
    r = _rbh(10.0, 10.4)
    assert sinus.implant_sinus_protrusion_mm(r, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.3) == pytest.approx(0.3)


def test_certified_protrusion_without_lower_bound_point_fails_closed():
    r = _rbh(10.0, 9.6)
    import dataclasses

    r_missing = dataclasses.replace(r, sinus_floor_lower_bound_point_lps=None)
    assert sinus.implant_sinus_protrusion_mm(r_missing, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 9.8) is None
    assert sinus.implant_sinus_protrusion_mm(r_missing, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 5.0) is None


def test_certified_protrusion_is_se3_invariant():
    rng = np.random.default_rng(19008)
    for _ in range(25):
        rmat = _rot(rng)
        t = rng.normal(size=3)
        t *= T_NORM_MM / np.linalg.norm(t)
        ax = rmat @ np.array([0.0, 0.0, 1.0])

        def p(z):
            return tuple(float(c) for c in rmat @ np.array([0.0, 0.0, z]) + t)

        r = sinus.ResidualBoneHeightResult(
            rbh_mm=10.0, rbh_after_budget_mm=9.5, error_budget_mm=0.5, discretization_mm=0.4,
            crest_point_lps=p(0.0), sinus_floor_point_lps=p(10.0), site_lps=p(0.0),
            axis_lps=tuple(float(c) for c in ax), provenance={"rbh_status": "CERTIFIED"},
            rbh_lower_bound_mm=9.6, rbh_lower_bound_after_budget_mm=9.1, sinus_floor_lower_bound_point_lps=p(9.6),
        )
        for length, expected in ((9.8, 0.2), (10.0, 0.4), (10.3, 0.7)):
            got = sinus.implant_sinus_protrusion_mm(r, p(0.0), tuple(float(c) for c in ax), length)
            assert got == pytest.approx(expected, abs=1e-9)


# ------------------------------------------------------------------ R2 P1-1: float64 cancellation on rotated slivers
# Elongated triangles (both edges O(L), height h = L / aspect) make float64 ``n`` / ``det`` in
# ``_near_coplanar_shared`` cancel with error ~eps*L^3, far above the 1-ulp sensitivity ~ulp*L*h.
# Exact-Fraction fallback in the uncertain band must give ZERO misses and ZERO false positives.

_L_MM = 10.0


def _sliver_case(kind: str, aspect: float):
    """Overlapping coplanar sliver pair (analytic: B lies strictly inside A, positive area)."""
    L, h = _L_MM, _L_MM / aspect
    a = [[0, 0, 0], [L, 0, 0], [0.7 * L, h, 0]]
    if kind == "edge":      # shares edge 0-1
        b, f = [[0, 0, 0], [L, 0, 0], [0.7 * L, 0.5 * h, 0]], [[0, 1, 2], [0, 1, 5]]
    elif kind == "vertex":  # shares vertex 0 only
        b, f = [[0, 0, 0], [0.8 * L, 0.05 * h, 0], [0.5 * L, 0.2 * h, 0]], [[0, 1, 2], [0, 4, 5]]
    elif kind == "disjoint":
        b, f = [[0.2 * L, 0.05 * h, 0], [0.6 * L, 0.05 * h, 0], [0.5 * L, 0.3 * h, 0]], [[0, 1, 2], [3, 4, 5]]
    elif kind == "normal":  # sliver + small normal-aspect triangle of size h/5
        s = 0.2 * h
        b = [[0.7 * L, 0.4 * h, 0], [0.7 * L + s, 0.4 * h, 0], [0.7 * L, 0.4 * h + s, 0]]
        f = [[0, 1, 2], [3, 4, 5]]
    else:
        raise AssertionError(kind)
    v = np.array(a + b, dtype=np.float64)
    if kind == "edge":
        v[3], v[4] = v[0], v[1]
    elif kind == "vertex":
        v[3] = v[0]
    return v, np.array(f, dtype=np.int64)


def _fixed_poses(seed: int, t_norm: float, n: int):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        t = rng.normal(size=3)
        out.append((_rot(rng), t * (t_norm / np.linalg.norm(t)) if t_norm else np.zeros(3)))
    return out


# (translation norm mm, aspect ratios) - the exact regimes reported by the audit
_SLIVER_REGIMES = [
    (0.0, (500.0, 1e4)),
    (100.0, (5000.0, 1e4)),
    (1000.0, (1e5, 1e6)),
]


@pytest.mark.parametrize("kind", ["edge", "vertex", "disjoint", "normal"])
@pytest.mark.parametrize("t_norm, aspects", _SLIVER_REGIMES)
def test_rotated_sliver_coplanar_overlap_has_zero_misses(kind, t_norm, aspects):
    for aspect in aspects:
        v0, f = _sliver_case(kind, aspect)
        assert self_intersections(v0, f, check_patch=True)[0] == 1
        miss = []
        for i, p in enumerate(_fixed_poses(19100 + int(aspect) % 1000, t_norm, 40)):
            if self_intersections(_apply(v0, p), f, check_patch=True)[0] != 1:
                miss.append(i)
        assert miss == [], f"{kind} aspect={aspect:g} |T|={t_norm:g}: missed {len(miss)}/40 poses"


def test_sliver_hit_survives_reversed_faces_and_query():
    v0, f = _sliver_case("disjoint", 1e5)
    for p in _fixed_poses(19120, 1000.0, 15):
        vv = _apply(v0, p)
        assert self_intersections(vv, f[::-1], check_patch=True)[0] == 1
        assert self_intersections(vv, f, check_patch=True, query=np.array([1]))[0] == 1


@pytest.mark.parametrize("aspect", [1e3, 1e5])
def test_sliver_parallel_sheets_1e3mm_apart_are_never_hits(aspect):
    L, h = _L_MM, _L_MM / aspect
    sheet = np.array([[0, 0, 0], [L, 0, 0], [0.7 * L, h, 0]], dtype=np.float64)
    gap = np.array([0.0, 0.0, 1e-3])
    other = sheet * 0.5 + np.array([0.1 * L, 0.0, 0.0]) + gap      # inside in projection, 1 um above
    for second in (sheet + gap, other):
        v = np.vstack([sheet, second])
        f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
        for t_norm in (0.0, 1000.0):
            for p in _fixed_poses(19130, t_norm, 25):
                vv = _apply(v, p)
                assert self_intersections(vv, f, check_patch=True)[0] == 0
                assert _brush_intersection_count(vv, f) == 0


def test_near_coplanar_shared_exact_fallback_matches_exact_oracle():
    """Direct unit check: float fast path + Fraction band must equal the pure-Fraction verdict."""
    from ivn.mesh_selfint import _exact_tip_near_plane, _near_coplanar_shared

    rng = np.random.default_rng(19140)
    t1s, t2s, want = [], [], []
    for _ in range(300):
        aspect = 10.0 ** rng.uniform(1, 6)
        v0, _f = _sliver_case(("disjoint", "normal")[int(rng.integers(2))], aspect)
        vv = _apply(v0, (_rot(rng), rng.normal(size=3) * 300.0))
        if rng.random() < 0.3:      # push one tip off the plane by 0..1e-6 mm to straddle the threshold
            vv[int(rng.integers(3, 6))] += rng.normal(size=3) * 10.0 ** rng.uniform(-10, -6)
        t1s.append(vv[:3])
        t2s.append(vv[3:])
    t1, t2 = np.array(t1s), np.array(t2s)
    fa = np.tile(np.array([0, 1, 2]), (len(t1), 1))
    fb = np.tile(np.array([3, 4, 5]), (len(t1), 1))
    got = _near_coplanar_shared(t1, t2, fa, fb)
    for i in range(len(t1)):
        ok = True
        for side, (ta, tb) in enumerate(((t1[i], t2[i]), (t2[i], t1[i]))):
            ulp = float(np.spacing(max(np.abs(t1[i]).max(), np.abs(t2[i]).max())))
            ok = ok and all(_exact_tip_near_plane(ta, tb[k], ulp) for k in range(3))
        want.append(ok)
    assert got.tolist() == want


# ------------------------------------------------------------------ R2 P3-1: sinus hand-built contradictory result

def _bad_rbh(lb, status="CERTIFIED"):
    return sinus.ResidualBoneHeightResult(
        rbh_mm=10.0, rbh_after_budget_mm=9.5, error_budget_mm=0.5, discretization_mm=0.4,
        crest_point_lps=(0.0, 0.0, 0.0), sinus_floor_point_lps=(0.0, 0.0, 10.0), site_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0), provenance={"rbh_status": status},
        rbh_lower_bound_mm=lb, rbh_lower_bound_after_budget_mm=None,
        sinus_floor_lower_bound_point_lps=(0.0, 0.0, 9.6),
    )


@pytest.mark.parametrize("lb", [None, float("nan"), float("inf"), -float("inf"), True, np.bool_(True)])
@pytest.mark.parametrize("length", [5.0, 9.8, 10.3])
def test_contradictory_certified_rbh_without_finite_bound_fails_closed(lb, length):
    r = _bad_rbh(lb)
    assert sinus.implant_sinus_protrusion_mm(r, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), length) is None


def test_nonfinite_bound_without_certified_status_fails_closed_and_valid_bound_unchanged():
    assert sinus.implant_sinus_protrusion_mm(
        _bad_rbh(float("nan"), status="UNKNOWN"), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.3) is None
    ok = _bad_rbh(9.6)
    assert sinus.implant_sinus_protrusion_mm(ok, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0) == pytest.approx(0.4)
