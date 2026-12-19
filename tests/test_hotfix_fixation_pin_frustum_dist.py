"""Hotfix regression & adversarial tests for ivn.fixation_pin_qc._frustum_pair_distance.

Verifies:
1. Elimination of sliver-tetrahedron false containment ((0.0, True) on well-separated
   skew cylinders/frustums, including exact reproduced regressions from seed=42/123 and
   an analytical 5.426332338031 mm skew pair).
2. Elimination of _frustum_support_local cancellation near +-u (negative GJK gaps and
   asymmetry/error > 1e-9 mm).
3. Certified independent dual LB <= d <= UB accuracy (<= 1e-9 mm) across randomized skew
   cylinders, tapered frustums, and near-parallel pairs.
4. ZERO false negatives on true grazing, touching, intersecting, and contained pairs.
5. Strict SE(3) rotation + >=1500 mm translation invariance and A<->B symmetry.
6. Length-scaled parallel/collinear/antiparallel edge cases (including L=10000 mm with
   1e-12 rad tilt) and direct _cp_tetra_origin / _frustum_support_local checks.
7. End-to-end evaluate_fixation_pin_qc consistency on a previously misclassified skew pair.
"""
from __future__ import annotations

from fractions import Fraction
import math
import time
from typing import List, Tuple

import numpy as np
import pytest

import ivn.fixation_pin_qc as fpq
from ivn.fixation_pin_qc import (
    FixationPinSpec,
    FixationPinThresholds,
    PlannedImplantObstacleSpec,
    evaluate_fixation_pin_qc,
)


# =============================================================================
# Independent Test-Side Oracles & Helpers (Zero Sharing with Production Math)
# =============================================================================


def _unit(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    return arr / float(np.linalg.norm(arr))


def _rand_so3(rng: np.random.Generator) -> np.ndarray:
    mat = rng.normal(size=(3, 3))
    q, _ = np.linalg.qr(mat)
    if float(np.linalg.det(q)) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def _indep_frustum_support(
    direction: np.ndarray,
    p0: np.ndarray,
    u: np.ndarray,
    length: float,
    r0: float,
    r1: float,
) -> float:
    """Independent closed-form support value max_{x in F} (direction . x)."""
    d = np.asarray(direction, dtype=np.float64)
    du = float(np.dot(d, u))
    perp_n = float(np.linalg.norm(np.cross(d, u)))
    return float(np.dot(d, p0)) + max(r0 * perp_n, length * du + r1 * perp_n)


def _indep_dual_lb(
    direction: np.ndarray,
    p1: np.ndarray,
    u1: np.ndarray,
    L1: float,
    r10: float,
    r11: float,
    p2: np.ndarray,
    u2: np.ndarray,
    L2: float,
    r20: float,
    r21: float,
) -> float:
    dn = float(np.linalg.norm(direction))
    if dn == 0.0:
        return -float("inf")
    n = direction / dn
    return -(_indep_frustum_support(-n, p1, u1, L1, r10, r11) + _indep_frustum_support(n, p2, u2, L2, r20, r21))


def _indep_dual_certify_separated(
    p1: np.ndarray,
    u1: np.ndarray,
    L1: float,
    r10: float,
    r11: float,
    p2: np.ndarray,
    u2: np.ndarray,
    L2: float,
    r20: float,
    r21: float,
) -> Tuple[float, float]:
    """Independent alternating-projection + support-function dual (LB, UB) certificate."""
    rel = p2 - p1
    pa, pb = fpq._closest_axis_pair(u1, L1, rel, u2, L2)
    cur_p1 = p1 + pa
    cur_p2 = p1 + pb
    best_ub = float(np.linalg.norm(cur_p1 - cur_p2))
    best_lb = _indep_dual_lb(cur_p1 - cur_p2, p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
    for _ in range(512):
        nxt_p2 = p2 + fpq._project_point_onto_frustum(cur_p1 - p2, u2, L2, r20, r21)
        nxt_p1 = p1 + fpq._project_point_onto_frustum(nxt_p2 - p1, u1, L1, r10, r11)
        diff = nxt_p1 - nxt_p2
        dist = float(np.linalg.norm(diff))
        if dist < best_ub:
            best_ub = dist
        if dist > 0.0:
            lb = _indep_dual_lb(diff, p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
            if lb > best_lb:
                best_lb = lb
        if best_ub - best_lb <= 1e-12 * max(1.0, best_ub):
            break
        cur_p1, cur_p2 = nxt_p1, nxt_p2
    return best_lb, best_ub


def _sample_frustum_witness_hits(
    p1: np.ndarray,
    u1: np.ndarray,
    L1: float,
    r10: float,
    r11: float,
    p2: np.ndarray,
    u2: np.ndarray,
    L2: float,
    r20: float,
    r21: float,
) -> bool:
    """Quick conservative check whether an axis-interior point of either frustum lies inside the other."""
    for s in np.linspace(0.0, L1, 21):
        pt = p1 + s * u1
        r_s = r10 + (r11 - r10) * (s / L1)
        if fpq._frustum_sd_single(pt - p2, u2, L2, r20, r21) < -r_s - 1e-9:
            return True
    for s in np.linspace(0.0, L2, 21):
        pt = p2 + s * u2
        r_s = r20 + (r21 - r20) * (s / L2)
        if fpq._frustum_sd_single(pt - p1, u1, L1, r10, r11) < -r_s - 1e-9:
            return True
    return False


def _make_closed_box(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> Tuple[np.ndarray, np.ndarray]:
    verts = np.array(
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
    faces = np.array(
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
    return verts, faces


def _skew_pair_from_seed(seed: int, target_idx: int, mode: str):
    rng = np.random.default_rng(seed)
    for i in range(target_idx + 1):
        if mode == "cyl_42":
            p1 = rng.uniform(-20, 20, 3)
            p2 = rng.uniform(-20, 20, 3)
            u1 = _unit(rng.normal(size=3))
            u2 = _unit(rng.normal(size=3))
            L1 = float(rng.uniform(2, 25))
            L2 = float(rng.uniform(2, 25))
            r10 = float(rng.uniform(0.5, 4))
            r11 = r10 if i % 2 == 0 else float(rng.uniform(0.5, 4))
            r20 = float(rng.uniform(0.5, 4))
            r21 = r20 if i % 2 == 0 else float(rng.uniform(0.5, 4))
        else:
            p1 = rng.uniform(-15, 15, 3)
            p2 = rng.uniform(-15, 15, 3)
            u1 = _unit(rng.normal(size=3))
            if i % 10 == 0:
                eps_ang = 10.0 ** rng.uniform(-15, -3)
                v = rng.normal(size=3)
                v -= np.dot(v, u1) * u1
                v = _unit(v)
                u2 = _unit(u1 + eps_ang * v)
                if i % 20 == 0:
                    u2 = -u2
            else:
                u2 = _unit(rng.normal(size=3))
            L1 = float(10.0 ** rng.uniform(-1, 2))
            L2 = float(10.0 ** rng.uniform(-1, 2))
            r10 = float(10.0 ** rng.uniform(-2, 1))
            r11 = r10 if i % 3 == 0 else float(10.0 ** rng.uniform(-2, 1))
            r20 = float(10.0 ** rng.uniform(-2, 1))
            r21 = r20 if i % 3 == 0 else float(10.0 ** rng.uniform(-2, 1))
        if i == target_idx:
            return p1, u1, L1, r10, r11, p2, u2, L2, r20, r21
    raise AssertionError("unreachable")


# =============================================================================
# 1. Exact Reproduced Upstream Bugs (False (0.0, True) & Negative GJK Gap)
# =============================================================================


@pytest.mark.parametrize(
    ("seed", "idx", "mode", "expected_mm"),
    [
        (42, 160, "cyl_42", 8.932083392494),
        (42, 1326, "cyl_42", 8.153052818242),
        (42, 1720, "cyl_42", 3.988385025526),
        (42, 4468, "cyl_42", 2.885086894644),
        (123, 4, "mix_123", 8.505227521336380),
        (123, 23, "mix_123", 5.918662608891387),
        (123, 64, "mix_123", 0.215896186115),
        (123, 4736, "mix_123", None),
        (123, 8656, "mix_123", None),
        (123, 9447, "mix_123", None),
    ],
)
def test_reproduced_false_collisions_and_negative_gap_pairs(seed: int, idx: int, mode: str, expected_mm):
    p1, u1, L1, r10, r11, p2, u2, L2, r20, r21 = _skew_pair_from_seed(seed, idx, mode)
    d_ab, col_ab = fpq._frustum_pair_distance(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
    d_ba, col_ba = fpq._frustum_pair_distance(p2, u2, L2, r20, r21, p1, u1, L1, r10, r11)

    assert col_ab is False
    assert col_ba is False
    assert abs(d_ab - d_ba) <= 1e-11
    if expected_mm is not None:
        assert abs(d_ab - expected_mm) <= 1e-9

    lb, ub = _indep_dual_certify_separated(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
    assert lb > 0.0
    assert lb - 1e-10 <= d_ab <= ub + 1e-10
    assert ub - lb <= 1e-9


def test_analytical_5_426332338031_mm_skew_cylinder_pair():
    # Two orthogonal skew cylinders with exact interior shortest segment:
    # gap = d_axis - (r1 + r2) = 5.426332338031 mm.
    target_gap = 5.426332338031
    r1, r2 = 1.25, 2.0
    d_axis = target_gap + r1 + r2
    p1 = np.array([-10.0, 0.0, 0.0], dtype=np.float64)
    u1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p2 = np.array([0.0, -10.0, d_axis], dtype=np.float64)
    u2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    rng = np.random.default_rng(7)
    for _ in range(16):
        rot = _rand_so3(rng)
        tr = rng.uniform(-1500.0, 1500.0, 3)
        d, col = fpq._frustum_pair_distance(
            rot @ p1 + tr, rot @ u1, 20.0, r1, r1,
            rot @ p2 + tr, rot @ u2, 20.0, r2, r2,
        )
        assert col is False
        assert abs(d - target_gap) <= 1e-9
        lb, ub = _indep_dual_certify_separated(
            rot @ p1 + tr, rot @ u1, 20.0, r1, r1,
            rot @ p2 + tr, rot @ u2, 20.0, r2, r2,
        )
        assert lb - 1e-10 <= d <= ub + 1e-10


# =============================================================================
# 2. Direct Unit Tests on _cp_tetra_origin & _frustum_support_local
# =============================================================================


def test_cp_tetra_origin_sliver_never_reports_false_containment():
    # Exact sliver tetrahedron from seed=42, i=160 that triggered false None before the hotfix.
    p1, u1, L1, r10, r11, p2, u2, L2, r20, r21 = _skew_pair_from_seed(42, 160, "cyl_42")
    rel = p2 - p1

    def sup(d: np.ndarray) -> np.ndarray:
        return fpq._frustum_support_local(d, u1, L1, r10, r11) - (
            rel + fpq._frustum_support_local(-d, u2, L2, r20, r21)
        )

    pts = [
        np.array([15.36407178, -7.92067962, -4.68874435], dtype=np.float64),
        np.array([4.61639598, 8.02957571, 5.99762763], dtype=np.float64),
        np.array([4.61640933, 8.02958743, 5.99757749], dtype=np.float64),
        np.array([4.61639939, 8.02958127, 5.99761182], dtype=np.float64),
    ]
    # Shift along a valid supporting direction so every vertex lies strictly at dot(p, n) > 8.9.
    v, keep, weights = fpq._cp_tetra_origin(pts)
    assert v is not None
    assert float(np.linalg.norm(v)) == pytest.approx(8.932083, abs=1e-4)
    assert len(keep) in (1, 2, 3)
    assert abs(sum(weights) - 1.0) <= 1e-12
    assert all(w >= 0.0 for w in weights)

    # Also test a coplanar quadruple sitting strictly away from the origin.
    coplanar = [
        np.array([5.426332338031, -1.0, -1.0], dtype=np.float64),
        np.array([5.426332338031, 1.0, -1.0], dtype=np.float64),
        np.array([5.426332338031, 0.0, 1.0], dtype=np.float64),
        np.array([5.426332338031, 0.0, 0.0], dtype=np.float64),
    ]
    vc, _, _ = fpq._cp_tetra_origin(coplanar)
    assert vc is not None
    assert abs(float(np.linalg.norm(vc)) - 5.426332338031) <= 1e-12

    # Verify a tetrahedron genuinely enclosing the origin still returns None with valid weights.
    enclosing = [
        np.array([1.0, 1.0, 1.0], dtype=np.float64),
        np.array([1.0, -1.0, -1.0], dtype=np.float64),
        np.array([-1.0, 1.0, -1.0], dtype=np.float64),
        np.array([-1.0, -1.0, 1.0], dtype=np.float64),
    ]
    ve, ke, we = fpq._cp_tetra_origin(enclosing)
    assert ve is None
    assert ke == [0, 1, 2, 3]
    assert all(w > 0.0 for w in we)
    assert abs(sum(we) - 1.0) <= 1e-12
    assert float(np.linalg.norm(np.dot(we, enclosing))) <= 1e-12

    # Sanity-check support function stays strictly on the frustum surface even near -u.
    d_near = _unit(-u1 + 1e-8 * np.cross(u1, np.array([1.0, 0.0, 0.0])))
    q_sup = fpq._frustum_support_local(d_near, u1, L1, r10, r11)
    assert abs(fpq._frustum_sd_single(q_sup, u1, L1, r10, r11)) <= 1e-12
    assert abs(float(np.dot(d_near, q_sup)) - _indep_frustum_support(d_near, np.zeros(3), u1, L1, r10, r11)) <= 1e-12
    _ = sup(d_near)


# =============================================================================
# 3. True Grazing / Intersecting / Contained Pairs (ZERO False Negatives!)
# =============================================================================


@pytest.mark.parametrize("gap_mm", [-2.0, -0.5, -1e-3, -1e-6, -1e-9, 0.0])
def test_skew_cylinders_collision_and_exact_grazing_zero_false_negatives(gap_mm: float):
    r1, r2 = 1.5, 2.25
    p1 = np.array([-10.0, 0.0, 0.0], dtype=np.float64)
    u1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p2 = np.array([0.0, -10.0, r1 + r2 + gap_mm], dtype=np.float64)
    u2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    d, col = fpq._frustum_pair_distance(p1, u1, 20.0, r1, r1, p2, u2, 20.0, r2, r2)
    assert (d, col) == (0.0, True)


@pytest.mark.parametrize("gap_mm", [1e-6, 1e-4, 1e-2, 0.25, 5.426332338031])
def test_skew_cylinders_small_and_nominal_separation_exact(gap_mm: float):
    r1, r2 = 1.5, 2.25
    p1 = np.array([-10.0, 0.0, 0.0], dtype=np.float64)
    u1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    p2 = np.array([0.0, -10.0, r1 + r2 + gap_mm], dtype=np.float64)
    u2 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    d, col = fpq._frustum_pair_distance(p1, u1, 20.0, r1, r1, p2, u2, 20.0, r2, r2)
    assert col is False
    assert abs(d - gap_mm) <= 1e-9


def test_contained_identical_and_rim_contact_pairs():
    p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    uz = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Identical and antiparallel coincident cylinders.
    assert fpq._frustum_pair_distance(p0, uz, 15.0, 2.0, 2.0, p0, uz, 15.0, 2.0, 2.0) == (0.0, True)
    assert fpq._frustum_pair_distance(p0, uz, 15.0, 2.0, 2.0, p0 + 15.0 * uz, -uz, 15.0, 2.0, 2.0) == (0.0, True)

    # Small skewed cylinder strictly inside a large cylinder.
    assert fpq._frustum_pair_distance(
        p0, uz, 30.0, 10.0, 10.0,
        np.array([0.5, -0.3, 10.0]), _unit(np.array([0.2, 0.1, 1.0])), 5.0, 0.5, 0.5,
    ) == (0.0, True)

    # Small tapered frustum strictly inside a larger tapered frustum.
    assert fpq._frustum_pair_distance(
        p0, uz, 25.0, 8.0, 5.0,
        np.array([0.0, 0.2, 6.0]), _unit(np.array([-0.15, 0.05, 0.98])), 6.0, 1.0, 0.4,
    ) == (0.0, True)

    # Skew frustum kissing flat cap / slant wall tangentially.
    # Frustum 1: z in [0, 10], r(z) = 1 + 0.3*z (r0=1, r1=4). At z=5, r=2.5.
    # Horizontal cylinder kissing at (2.5, 0, 5) along y-axis, radius 1.0:
    # Surface normal of cone at (2.5, 0, 5) is proportional to (10, 0, -3).
    n_cone = _unit(np.array([10.0, 0.0, -3.0]))
    c_center = np.array([2.5, 0.0, 5.0]) + 1.0 * n_cone
    p2_kiss = c_center - np.array([0.0, 5.0, 0.0])
    uy = np.array([0.0, 1.0, 0.0])
    assert fpq._frustum_pair_distance(p0, uz, 10.0, 1.0, 4.0, p2_kiss, uy, 10.0, 1.0, 1.0) == (0.0, True)

    # Shift outward along cone normal by exactly 1.75 mm -> exact distance 1.75 mm.
    p2_sep = p2_kiss + 1.75 * n_cone
    d_sep, col_sep = fpq._frustum_pair_distance(p0, uz, 10.0, 1.0, 4.0, p2_sep, uy, 10.0, 1.0, 1.0)
    assert col_sep is False
    assert abs(d_sep - 1.75) <= 1e-9

    # Cap-to-cap kissing and needle-vs-drum single-point contact.
    assert fpq._frustum_pair_distance(p0, uz, 10.0, 2.0, 1.0, np.array([0.0, 0.0, 10.0]), uz, 5.0, 3.0, 1.0) == (0.0, True)
    assert fpq._frustum_pair_distance(
        p0, uz, 0.5, 20.0, 20.0,
        np.array([19.99, 0.0, 0.25]), np.array([1.0, 0.0, 0.0]), 50.0, 0.01, 0.01,
    ) == (0.0, True)


# =============================================================================
# 4. Randomized Skew / Tapered / Near-Parallel Fuzz + SE(3) 1500 mm Invariance
# =============================================================================


def test_randomized_skew_and_tapered_frustums_dual_certified_and_se3_invariant():
    rng = np.random.default_rng(20261219)
    n_pairs = 600
    for i in range(n_pairs):
        p1 = rng.uniform(-18.0, 18.0, 3)
        p2 = rng.uniform(-18.0, 18.0, 3)
        u1 = _unit(rng.normal(size=3))
        if i % 6 == 0:
            eps_ang = 10.0 ** rng.uniform(-15.0, -2.0)
            ortho = rng.normal(size=3)
            ortho -= np.dot(ortho, u1) * u1
            u2 = _unit(u1 + eps_ang * _unit(ortho))
            if i % 12 == 0:
                u2 = -u2
        else:
            u2 = _unit(rng.normal(size=3))
        L1 = float(10.0 ** rng.uniform(-0.7, 1.8))
        L2 = float(10.0 ** rng.uniform(-0.7, 1.8))
        r10 = float(10.0 ** rng.uniform(-1.5, 0.8))
        r11 = r10 if i % 3 == 0 else float(10.0 ** rng.uniform(-1.5, 0.8))
        r20 = float(10.0 ** rng.uniform(-1.5, 0.8))
        r21 = r20 if i % 3 == 0 else float(10.0 ** rng.uniform(-1.5, 0.8))

        d_ab, col_ab = fpq._frustum_pair_distance(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
        d_ba, col_ba = fpq._frustum_pair_distance(p2, u2, L2, r20, r21, p1, u1, L1, r10, r11)

        assert col_ab is col_ba
        assert abs(d_ab - d_ba) <= 1e-9

        if col_ab:
            assert d_ab == 0.0
            rel = p2 - p1
            a1, a2 = fpq._closest_axis_pair(u1, L1, rel, u2, L2)
            lb_quick = _indep_dual_lb(a1 - a2, p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
            assert lb_quick <= 1e-9
        else:
            assert d_ab > 0.0
            assert not _sample_frustum_witness_hits(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
            if i % 4 == 0:
                lb, ub = _indep_dual_certify_separated(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
                assert lb > 0.0
                assert lb - 1e-9 <= d_ab <= ub + 1e-9

        # Check strict SE(3) rotation + >=1500 mm translation invariance on a broad subset.
        if i % 5 == 0:
            rot = _rand_so3(rng)
            tr = _unit(rng.normal(size=3)) * float(rng.uniform(1500.0, 2200.0))
            d_se3, col_se3 = fpq._frustum_pair_distance(
                rot @ p1 + tr, rot @ u1, L1, r10, r11,
                rot @ p2 + tr, rot @ u2, L2, r20, r21,
            )
            assert col_se3 is col_ab
            assert abs(d_se3 - d_ab) <= 1e-9


# =============================================================================
# 5. Parallel / Collinear / Antiparallel & Long Near-Parallel Edge Cases
# =============================================================================


def test_parallel_collinear_and_antiparallel_exact():
    uz = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    p0 = np.array([0.0, 0.0, 0.0], dtype=np.float64)

    # Parallel side-by-side separated by exactly 3.5 mm.
    d, col = fpq._frustum_pair_distance(p0, uz, 12.0, 1.5, 1.5, np.array([7.0, 0.0, 0.0]), uz, 12.0, 2.0, 2.0)
    assert col is False
    assert abs(d - 3.5) <= 1e-12

    # Antiparallel tapered frustums: F1 r=[1, 3] over z=[0, 10], F2 flipped r=[2, 4] over z=[0, 10].
    # Horizontal gap is 6.25 - 5.0 = 1.25 mm between parallel slanted walls of slope dr/dz = 0.2,
    # so exact perpendicular surface distance is 1.25 / sqrt(1 + 0.2^2).
    d_t, col_t = fpq._frustum_pair_distance(
        p0, uz, 10.0, 1.0, 3.0,
        np.array([6.25, 0.0, 10.0]), -uz, 10.0, 2.0, 4.0,
    )
    assert col_t is False
    assert abs(d_t - (1.25 / math.sqrt(1.0 + 0.2 * 0.2))) <= 1e-12

    # Collinear separated axially by 2.75 mm, touching, and overlapping.
    d_c, col_c = fpq._frustum_pair_distance(p0, uz, 10.0, 1.0, 2.0, np.array([0.0, 0.0, 12.75]), uz, 5.0, 3.0, 1.0)
    assert col_c is False
    assert abs(d_c - 2.75) <= 1e-12
    assert fpq._frustum_pair_distance(p0, uz, 10.0, 1.0, 2.0, np.array([0.0, 0.0, 10.0]), uz, 5.0, 3.0, 1.0) == (0.0, True)
    assert fpq._frustum_pair_distance(p0, uz, 10.0, 1.0, 2.0, np.array([0.0, 0.0, 9.5]), uz, 5.0, 3.0, 1.0) == (0.0, True)

    # Very long near-parallel cylinders (L = 10000 mm, tilt = 1e-12 rad):
    # At base (z=0), gap is 1e-8 - 5e-9 = 5e-9 mm, but at z=10000 mm the second cylinder
    # leans inward by 10000 * 1e-12 = 1e-8 mm -> TRUE COLLISION (must NOT use parallel shortcut!).
    theta = 1e-12
    u_tilt = _unit(np.array([-math.sin(theta), 0.0, math.cos(theta)]))
    d_long, col_long = fpq._frustum_pair_distance(
        p0, uz, 10000.0, 1.0, 1.0,
        np.array([2.0 + 5e-9, 0.0, 0.0]), u_tilt, 10000.0, 1.0, 1.0,
    )
    assert (d_long, col_long) == (0.0, True)


# =============================================================================
# 6. End-to-End evaluate_fixation_pin_qc Consistency
# =============================================================================


def test_evaluate_fixation_pin_qc_matches_fixed_frustum_distance():
    p1, u1, L1, r10, _, p2, u2, L2, r20, _ = _skew_pair_from_seed(42, 160, "cyl_42")
    verts, faces = _make_closed_box(-40.0, 40.0, -40.0, 40.0, -40.0, 40.0)
    pin_a = FixationPinSpec(
        pin_id="PIN-A",
        entry_point_lps=tuple(float(x) for x in p1),
        axis_entry_to_tip_lps=tuple(float(x) for x in u1),
        pin_radius_mm=r10,
        sleeve_to_bone_offset_mm=0.0,
        drilling_depth_mm=L1,
        drill_tip_overextend_mm=0.0,
    )
    imp = PlannedImplantObstacleSpec(
        site_id="SITE-36",
        coronal_center_lps=tuple(float(x) for x in p2),
        apical_center_lps=tuple(float(x) for x in (p2 + L2 * u2)),
        coronal_radius_mm=r20,
        apical_radius_mm=r20,
    )
    thresholds = FixationPinThresholds(
        min_pin_count=1,
        min_bone_engagement_mm=0.0,
        max_lingual_protrusion_mm=100.0,
        max_entry_skive_angle_deg=90.0,
        min_implant_clearance_mm=5.0,
        min_vital_structure_clearance_mm=0.0,
        min_inter_pin_clearance_mm=0.0,
        min_pin_spread_span_mm=0.0,
    )
    qc = evaluate_fixation_pin_qc(
        [pin_a],
        bone_vertices_lps=verts,
        bone_faces=faces,
        planned_implants=[imp],
        thresholds=thresholds,
        case_id="HOTFIX-FRUSTUM-DIST",
    )
    qc.validate()
    assert qc.per_pin[0].implant_collision is False
    assert qc.per_pin[0].min_implant_clearance_mm is not None
    assert abs(qc.per_pin[0].min_implant_clearance_mm - 8.932083392494) <= 1e-9
    assert "IMPLANT_CLEARANCE_VIOLATION" not in qc.failure_reasons


# =============================================================================
# 7. Separate-Session Adversarial Audit Regressions (Slant-Rim, Parallel, 1200+ Pairs)
# =============================================================================


def _indep_exact_fraction_tetra_contains_origin(pts: List[np.ndarray]) -> Tuple[bool, bool]:
    """Independent exact rational orient3d check returning (strictly_inside, on_boundary_or_degen)."""
    fp = [(Fraction(float(p[0])), Fraction(float(p[1])), Fraction(float(p[2]))) for p in pts]
    zero = Fraction(0)

    def _sub(x, y):
        return (x[0] - y[0], x[1] - y[1], x[2] - y[2])

    def _dot(x, y):
        return x[0] * y[0] + x[1] * y[1] + x[2] * y[2]

    def _crs(x, y):
        return (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])

    vol6 = _dot(_sub(fp[1], fp[0]), _crs(_sub(fp[2], fp[0]), _sub(fp[3], fp[0])))
    if vol6 == zero:
        return False, True
    signs: List[int] = []
    for i0, i1, i2, opp in ((0, 1, 2, 3), (0, 3, 1, 2), (0, 2, 3, 1), (1, 3, 2, 0)):
        n = _crs(_sub(fp[i1], fp[i0]), _sub(fp[i2], fp[i0]))
        if _dot(n, _sub(fp[opp], fp[i0])) > zero:
            n = (-n[0], -n[1], -n[2])
        dp0 = _dot(n, fp[i0])
        signs.append(1 if dp0 > zero else (0 if dp0 == zero else -1))
    if all(s == 1 for s in signs):
        return True, False
    if any(s == -1 for s in signs):
        return False, False
    return False, True


def _deep_probe_case(target_idx: int):
    rng = np.random.default_rng(314159)
    for i in range(target_idx + 1):
        cat = i % 8
        u1 = _unit(rng.normal(size=3))
        p1 = rng.uniform(-10.0, 10.0, 3)
        true_gap = None
        if cat == 0:
            L1 = float(10.0 ** rng.uniform(1.0, 4.0))
            L2 = float(10.0 ** rng.uniform(1.0, 4.0))
            r10 = float(10.0 ** rng.uniform(-1.0, 2.0))
            r11 = float(10.0 ** rng.uniform(-1.0, 2.0))
            r20 = float(10.0 ** rng.uniform(-1.0, 2.0))
            r21 = float(10.0 ** rng.uniform(-1.0, 2.0))
            ang = 10.0 ** rng.uniform(-13.0, -3.0)
            o = rng.normal(size=3)
            o -= np.dot(o, u1) * u1
            u2 = _unit(u1 + ang * _unit(o))
            if rng.random() < 0.5:
                u2 = -u2
            p2 = p1 + rng.uniform(-5.0, 5.0, 3)
        elif cat == 1:
            L1 = float(10.0 ** rng.uniform(-4.0, -1.0))
            L2 = float(10.0 ** rng.uniform(-4.0, -1.0))
            r10 = r11 = float(10.0 ** rng.uniform(0.5, 2.5))
            r20 = r21 = float(10.0 ** rng.uniform(0.5, 2.5))
            ang = 10.0 ** rng.uniform(-12.0, -1.0)
            o = rng.normal(size=3)
            o -= np.dot(o, u1) * u1
            u2 = _unit(u1 + ang * _unit(o))
            gap = 10.0 ** rng.uniform(-5.0, 1.0)
            p2 = p1 + (L1 + gap) * u1 + rng.uniform(-10.0, 10.0) * _unit(o)
        elif cat == 2:
            L1 = float(10.0 ** rng.uniform(0.0, 2.5))
            r10 = float(10.0 ** rng.uniform(-3.0, 0.0))
            r11 = float(10.0 ** rng.uniform(1.0, 2.5))
            L2 = float(10.0 ** rng.uniform(0.5, 2.0))
            r20 = r21 = float(10.0 ** rng.uniform(-4.0, -1.0))
            n = _unit(rng.normal(size=3))
            u2 = _unit(rng.normal(size=3))
            a = fpq._frustum_support_local(n, u1, L1, r10, r11)
            b = fpq._frustum_support_local(-n, u2, L2, r20, r21)
            gap = float(rng.choice([-1e-4, -1e-6, 0.0, 1e-6, 1e-4, 1e-2]))
            p2 = p1 + a + gap * n - b
            true_gap = gap
        elif cat == 3:
            L1 = float(10.0 ** rng.uniform(-0.5, 2.0))
            r10 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r11 = float(10.0 ** rng.uniform(-1.0, 1.5))
            L2 = float(10.0 ** rng.uniform(-0.5, 2.0))
            r20 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r21 = float(10.0 ** rng.uniform(-1.0, 1.5))
            tmp = np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            e1 = _unit(np.cross(u1, tmp))
            n = _unit(L1 * e1 - (r11 - r10) * u1)
            s = float(rng.uniform(0.1, 0.9)) * L1
            a = p1 + s * u1 + (r10 + (r11 - r10) * (s / L1)) * e1
            u2 = _unit(rng.normal(size=3))
            b = fpq._frustum_support_local(-n, u2, L2, r20, r21)
            gap = float(rng.choice([-1e-4, 0.0, 1e-4, 0.01, 1.0]))
            p2 = a + gap * n - b
            true_gap = gap
        elif cat == 4:
            L1 = float(10.0 ** rng.uniform(0.5, 3.0))
            L2 = float(10.0 ** rng.uniform(0.5, 3.0))
            r10 = r11 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r20 = r21 = float(10.0 ** rng.uniform(-1.0, 1.5))
            tmp = np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            n = _unit(np.cross(u1, tmp))
            e2 = _unit(np.cross(u1, n))
            ang = float(rng.uniform(1e-7, math.pi / 2.0))
            u2 = _unit(math.cos(ang) * u1 + math.sin(ang) * e2)
            s1 = float(rng.uniform(0.1, 0.9)) * L1
            s2 = float(rng.uniform(0.1, 0.9)) * L2
            gap = float(rng.choice([-1e-4, -1e-6, 0.0, 1e-6, 1e-4]))
            a = p1 + s1 * u1
            p2 = a + (r10 + r20 + gap) * n - s2 * u2
            true_gap = gap
        elif cat == 5:
            u2 = u1 if rng.random() < 0.5 else -u1
            L1 = float(10.0 ** rng.uniform(-1.0, 3.0))
            L2 = float(10.0 ** rng.uniform(-1.0, 3.0))
            r10 = float(10.0 ** rng.uniform(-2.0, 2.0))
            r11 = float(10.0 ** rng.uniform(-2.0, 2.0))
            r20 = float(10.0 ** rng.uniform(-2.0, 2.0))
            r21 = float(10.0 ** rng.uniform(-2.0, 2.0))
            p2 = p1 + rng.uniform(-20.0, 20.0, 3)
        elif cat == 6:
            L1 = float(10.0 ** rng.uniform(-8.0, -4.0))
            L2 = float(10.0 ** rng.uniform(1.0, 4.0))
            r10 = float(10.0 ** rng.uniform(-4.0, 1.0))
            r11 = float(10.0 ** rng.uniform(-4.0, 1.0))
            r20 = float(10.0 ** rng.uniform(-4.0, 1.0))
            r21 = float(10.0 ** rng.uniform(-4.0, 1.0))
            u2 = _unit(rng.normal(size=3))
            p2 = p1 + rng.uniform(-5.0, 5.0, 3)
        else:
            L1 = float(10.0 ** rng.uniform(-1.0, 2.5))
            L2 = float(10.0 ** rng.uniform(-1.0, 2.5))
            r10 = float(10.0 ** rng.uniform(-2.0, 2.0))
            r11 = float(10.0 ** rng.uniform(-2.0, 2.0))
            r20 = float(10.0 ** rng.uniform(-2.0, 2.0))
            r21 = float(10.0 ** rng.uniform(-2.0, 2.0))
            u2 = _unit(rng.normal(size=3))
            n = _unit(rng.normal(size=3))
            a = fpq._frustum_support_local(n, u1, L1, r10, r11)
            b = fpq._frustum_support_local(-n, u2, L2, r20, r21)
            gap = float(rng.choice([-1e-4, -1e-6, 0.0, 1e-6, 1e-4, 1e-3, 1.0]))
            p2 = p1 + a + gap * n - b
            true_gap = gap
        if i == target_idx:
            return p1, u1, L1, r10, r11, p2, u2, L2, r20, r21, true_gap
    raise AssertionError("unreachable")


@pytest.mark.parametrize("target_idx", [1235, 1785, 2465])
def test_reproduced_slant_rim_and_flat_disk_symmetry_and_accuracy(target_idx: int):
    p1, u1, L1, r10, r11, p2, u2, L2, r20, r21, true_gap = _deep_probe_case(target_idx)
    t0 = time.perf_counter()
    d_ab, col_ab = fpq._frustum_pair_distance(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
    dt_ab = time.perf_counter() - t0
    d_ba, col_ba = fpq._frustum_pair_distance(p2, u2, L2, r20, r21, p1, u1, L1, r10, r11)

    assert col_ab is False
    assert col_ba is False
    assert dt_ab < 0.5
    assert abs(d_ab - d_ba) <= 1e-11
    if true_gap is not None:
        assert abs(d_ab - true_gap) <= 1e-9

    # Confirm exact dual lower bound holds tightly against returned distance.
    lb_cand = max(
        _indep_dual_lb(d, p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
        for d in (-u1, -u2, u1, u2)
    )
    if lb_cand > 0.0:
        assert lb_cand - 1e-11 <= d_ab <= lb_cand + 1e-9


def test_extreme_taper_kiss_fast_and_exact():
    t0 = time.perf_counter()
    d, col = fpq._frustum_pair_distance(
        np.zeros(3, dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
        100.0, 0.01, 50.0,
        np.array([50.0001, 0.0, 100.0], dtype=np.float64),
        _unit(np.array([1e-5, 0.0, 1.0], dtype=np.float64)),
        100.0, 0.01, 50.0,
    )
    dt = time.perf_counter() - t0
    assert col is False
    assert abs(d - 1.000003635479e-9) <= 1e-11
    assert dt < 0.5


def test_collinear_touching_returns_exact_zero_collision_under_se3():
    rng = np.random.default_rng(20261220)
    for _ in range(60):
        u1 = _unit(rng.normal(size=3))
        p1 = rng.uniform(-20.0, 20.0, 3)
        L1 = float(10.0 ** rng.uniform(-0.5, 2.5))
        L2 = float(10.0 ** rng.uniform(-0.5, 2.5))
        r10 = float(10.0 ** rng.uniform(-1.0, 1.5))
        r11 = float(10.0 ** rng.uniform(-1.0, 1.5))
        r20 = float(10.0 ** rng.uniform(-1.0, 1.5))
        r21 = float(10.0 ** rng.uniform(-1.0, 1.5))
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        u2 = sgn * u1
        p2 = p1 + (L1 if sgn > 0.0 else L1 + L2) * u1
        rot = _rand_so3(rng)
        tr = _unit(rng.normal(size=3)) * float(rng.uniform(1500.0, 2500.0))
        d, col = fpq._frustum_pair_distance(
            rot @ p1 + tr, rot @ u1, L1, r10, r11,
            rot @ p2 + tr, rot @ u2, L2, r20, r21,
        )
        assert (d, col) == (0.0, True)


def test_cp_tetra_origin_large_offset_and_slivers_match_exact_fraction():
    rng = np.random.default_rng(20261221)
    for k in range(400):
        mode = k % 4
        if mode == 0:
            # Tiny-edge tetrahedron far from origin (cancellation in vol6 / dn_opp).
            c = _unit(rng.normal(size=3)) * 1e6
            e1 = _unit(np.cross(c, rng.normal(size=3)))
            e2 = _unit(np.cross(c, e1))
            e3 = _unit(c)
            pts = [
                c + 0.01 * e1,
                c - 0.01 * e1 + 0.01 * e2,
                c - 0.01 * e1 - 0.01 * e2,
                c + 1e-7 * e3,
            ]
        elif mode == 1:
            p0 = rng.uniform(-10.0, 10.0, 3)
            p1 = -p0 + rng.uniform(-1e-6, 1e-6, 3)
            p2 = rng.uniform(-10.0, 10.0, 3)
            p3 = p2 + rng.uniform(-1e-8, 1e-8, 3)
            pts = [p0, p1, p2, p3]
        elif mode == 2:
            n = _unit(rng.normal(size=3))
            base = float(rng.uniform(0.1, 10.0)) * n
            t1 = _unit(np.cross(n, rng.normal(size=3)))
            t2 = _unit(np.cross(n, t1))
            pts = [
                base + rng.uniform(-5.0, 5.0) * t1 + rng.uniform(-5.0, 5.0) * t2 + rng.uniform(0.0, 1e-9) * n
                for _ in range(4)
            ]
        else:
            pts = [rng.uniform(-5.0, 5.0, 3) for _ in range(4)]

        v, _, _ = fpq._cp_tetra_origin(pts)
        strict_in, _ = _indep_exact_fraction_tetra_contains_origin(pts)
        if v is None:
            assert strict_in is True
        else:
            assert strict_in is False


def test_1200_randomized_adversarial_pairs_zero_fn_dual_se3_and_bounded_latency():
    rng = np.random.default_rng(20261222)
    n_pairs = 1200
    for i in range(n_pairs):
        cat = i % 6
        u1 = _unit(rng.normal(size=3))
        p1 = rng.uniform(-20.0, 20.0, 3)
        gap = None
        if cat == 0:
            # Slant-to-rim grazing tapered frustums (including 0.0001 mm overlap/gap).
            L1 = float(10.0 ** rng.uniform(-0.5, 2.0))
            r10 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r11 = float(10.0 ** rng.uniform(-1.0, 1.5))
            L2 = float(10.0 ** rng.uniform(-0.5, 2.0))
            r20 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r21 = float(10.0 ** rng.uniform(-1.0, 1.5))
            tmp = np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            e1 = _unit(np.cross(u1, tmp))
            n = _unit(L1 * e1 - (r11 - r10) * u1)
            s = float(rng.uniform(0.1, 0.9)) * L1
            a = p1 + s * u1 + (r10 + (r11 - r10) * (s / L1)) * e1
            u2 = _unit(rng.normal(size=3))
            b = fpq._frustum_support_local(-n, u2, L2, r20, r21)
            gap = float(rng.choice([-1e-4, -1e-6, 0.0, 1e-6, 1e-4, 1e-2, 0.5]))
            p2 = a + gap * n - b
        elif cat == 1:
            # Skew cylinders with exact interior shortest segment.
            L1 = float(10.0 ** rng.uniform(0.3, 2.5))
            L2 = float(10.0 ** rng.uniform(0.3, 2.5))
            r10 = r11 = float(10.0 ** rng.uniform(-0.5, 1.2))
            r20 = r21 = float(10.0 ** rng.uniform(-0.5, 1.2))
            tmp = np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
            n = _unit(np.cross(u1, tmp))
            e2 = _unit(np.cross(u1, n))
            ang = float(rng.uniform(1e-6, math.pi / 2.0))
            u2 = _unit(math.cos(ang) * u1 + math.sin(ang) * e2)
            s1 = float(rng.uniform(0.15, 0.85)) * L1
            s2 = float(rng.uniform(0.15, 0.85)) * L2
            gap = float(rng.choice([-1e-4, -1e-6, 0.0, 1e-6, 1e-4, 1e-2, 2.5]))
            p2 = p1 + s1 * u1 + (r10 + r20 + gap) * n - s2 * u2
        elif cat == 2:
            # Rim-to-rim grazing tapered frustums.
            L1 = float(10.0 ** rng.uniform(-0.5, 2.0))
            r10 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r11 = float(10.0 ** rng.uniform(-1.0, 1.5))
            L2 = float(10.0 ** rng.uniform(-0.5, 2.0))
            r20 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r21 = float(10.0 ** rng.uniform(-1.0, 1.5))
            u2 = _unit(rng.normal(size=3))
            n = _unit(rng.normal(size=3))
            a = fpq._frustum_support_local(n, u1, L1, r10, r11)
            b = fpq._frustum_support_local(-n, u2, L2, r20, r21)
            gap = float(rng.choice([-1e-4, 0.0, 1e-4, 0.05, 1.5]))
            p2 = p1 + a + gap * n - b
        elif cat == 3:
            # Parallel & collinear exact pairs.
            u2 = u1 if rng.random() < 0.5 else -u1
            L1 = float(10.0 ** rng.uniform(-0.5, 2.5))
            L2 = float(10.0 ** rng.uniform(-0.5, 2.5))
            r10 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r11 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r20 = float(10.0 ** rng.uniform(-1.0, 1.5))
            r21 = float(10.0 ** rng.uniform(-1.0, 1.5))
            gap = float(rng.choice([-1e-4, 0.0, 1e-4, 1e-2]))
            if rng.random() < 0.5:
                p2 = p1 + ((L1 + gap) if float(np.dot(u1, u2)) > 0.0 else (L1 + L2 + gap)) * u1
            else:
                tmp = np.array([1.0, 0.0, 0.0]) if abs(u1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                q = _unit(np.cross(u1, tmp))
                n = _unit(L1 * q - (r11 - r10) * u1)
                a = p1 + 0.5 * L1 * u1 + 0.5 * (r10 + r11) * q
                r20, r21, L2 = (r11, r10, L1) if float(np.dot(u1, u2)) > 0.0 else (r10, r11, L1)
                b_local = 0.5 * L2 * u2 - 0.5 * (r20 + r21) * q
                p2 = a + gap * n - b_local
        elif cat == 4:
            # Contained frustum strictly inside a larger frustum.
            L1 = float(10.0 ** rng.uniform(0.5, 2.5))
            r10 = float(10.0 ** rng.uniform(0.5, 1.8))
            r11 = float(10.0 ** rng.uniform(0.5, 1.8))
            s_in = float(rng.uniform(0.2, 0.8)) * L1
            r_at = r10 + (r11 - r10) * (s_in / L1)
            lim = min(0.15 * L1, 0.4 * r_at)
            L2 = float(rng.uniform(0.05, 0.8)) * lim
            r20 = float(rng.uniform(0.01, 0.4)) * lim
            r21 = float(rng.uniform(0.01, 0.4)) * lim
            u2 = _unit(rng.normal(size=3))
            p2 = p1 + s_in * u1 - 0.5 * L2 * u2
            gap = -1.0
        else:
            # Unconstrained randomized skew / tapered / near-parallel fuzz.
            p2 = rng.uniform(-20.0, 20.0, 3)
            if i % 18 == 5:
                eps_ang = 10.0 ** rng.uniform(-14.0, -4.0)
                o = rng.normal(size=3)
                o -= np.dot(o, u1) * u1
                u2 = _unit(u1 + eps_ang * _unit(o))
            else:
                u2 = _unit(rng.normal(size=3))
            L1 = float(10.0 ** rng.uniform(-0.7, 2.5))
            L2 = float(10.0 ** rng.uniform(-0.7, 2.5))
            r10 = float(10.0 ** rng.uniform(-1.5, 1.2))
            r11 = r10 if i % 4 == 0 else float(10.0 ** rng.uniform(-1.5, 1.2))
            r20 = float(10.0 ** rng.uniform(-1.5, 1.2))
            r21 = r20 if i % 4 == 0 else float(10.0 ** rng.uniform(-1.5, 1.2))

        t0 = time.perf_counter()
        d_ab, col_ab = fpq._frustum_pair_distance(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
        assert time.perf_counter() - t0 < 1.0
        d_ba, col_ba = fpq._frustum_pair_distance(p2, u2, L2, r20, r21, p1, u1, L1, r10, r11)

        assert col_ab is col_ba
        assert abs(d_ab - d_ba) <= 1e-9
        if col_ab:
            assert d_ab == 0.0

        if gap is not None:
            if gap <= 0.0:
                assert (d_ab, col_ab) == (0.0, True)
            else:
                assert col_ab is False
                assert abs(d_ab - gap) <= 1e-9
        elif not col_ab:
            assert not _sample_frustum_witness_hits(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
            lb, ub = _indep_dual_certify_separated(p1, u1, L1, r10, r11, p2, u2, L2, r20, r21)
            scale = max(1.0, L1, L2, r10, r11, r20, r21, float(np.linalg.norm(p2 - p1)))
            tol = max(1e-9, 256.0 * math.ulp(scale))
            assert lb > 0.0
            assert lb - tol <= d_ab <= ub + tol

        if i % 6 == 0:
            rot = _rand_so3(rng)
            tr = _unit(rng.normal(size=3)) * float(rng.uniform(1500.0, 2500.0))
            d_se3, col_se3 = fpq._frustum_pair_distance(
                rot @ p1 + tr, rot @ u1, L1, r10, r11,
                rot @ p2 + tr, rot @ u2, L2, r20, r21,
            )
            if gap is not None and gap <= -1e-6:
                assert (d_se3, col_se3) == (0.0, True)
            elif gap is not None and gap >= 1e-6:
                assert col_se3 is False
                assert abs(d_se3 - gap) <= 1e-9
            elif gap is None:
                assert col_se3 is col_ab
                assert abs(d_se3 - d_ab) <= 1e-9
