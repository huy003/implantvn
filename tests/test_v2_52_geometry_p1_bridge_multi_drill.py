"""Wave 6 — V2-52 verification tests for the 6 core geometry P1 fixes (B-1, M-1..M-3, D-1, D-2).

Reproduces every counterexample from the hostile P1 audit plus exact Fraction oracles,
SO(3)/SE(3) invariance, and +-1 ULP boundary checks.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from fractions import Fraction
import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.bridge import (
    BridgeCollisionSettings,
    BridgeDesign,
    BridgeError,
    BridgeSupport,
    build_bridge,
)
from ivn.catalog import CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve, review_catalog
from ivn.crown import CollisionSettings, VirtualCrownSpec
from ivn.crown_eval import CrownEvalConfig, ThicknessProfile
from ivn.crown_tibase import load_crown_tibase_params
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import (
    DrillSpec,
    DrillStopSpec,
    ProtocolKitSpec,
    build_drill_stop_mesh,
    build_drilling_sequence,
)
from ivn.guide import DrillKitSpec, GuideError, LipSpec, SleeveSpec
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.multi_implant import (
    EXACT,
    LOWER_BOUND,
    ImplantSite,
    ImplantSolid,
    MultiImplantError,
    SurfaceDistanceResult,
    _capsule_lower_bound,
    _seg_seg_dist,
    _worst_sleeve_contact,
    check_common_insertion_path,
    implant_surface_distance_mm,
)


def _box(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    v = np.array(
        [
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
            [4, 5, 6], [4, 6, 7],
        ],
        dtype=np.int64,
    )
    return v, f


def _pose(seed: int, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    p = np.eye(4, dtype=np.float64)
    if seed:
        p[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    p[:3, 3] = np.asarray(translation, dtype=np.float64)
    frames.assert_rigid(p)
    return p


def _eval_cfg(**overrides) -> CrownEvalConfig:
    base = dict(
        occlusal_band_mm=(-0.10, 0.25),
        proximal_band_mm=(-0.10, 0.25),
        occlusal_region_max_gap_mm=0.6,
        cluster_radius_mm=0.25,
        cluster_min_samples=3,
        max_penetration_mm=0.4,
        max_margin_gap_mm=0.5,
        min_wall_mm=0.7,
        surface_sample_count=512,
    )
    return CrownEvalConfig(**(base | overrides))


def _bridge_fixture(
    pose: np.ndarray,
    *,
    gap_mm: float = 0.5,
    min_thickness_mm: float = 1.2,
    profile_targets: tuple[float, float, float] | None = (1.8, 1.8, 1.8),
    extra_samples_local: list[list[float]] | None = None,
):
    def placed(lo, hi):
        v, f = _box(lo, hi)
        return frames.apply(pose, v), f

    def support(x: float, fdi: int):
        mesh = placed((x - 2.0, -2.0, -2.0), (x + 2.0, 2.0, 2.0))
        return BridgeSupport(fdi, frames.apply(pose, [x, 0.0, 0.0])[0], mesh, mesh[0][4:], True)

    def pontic(x: float, fdi: int):
        return VirtualCrownSpec(
            fdi,
            tuple(frames.apply(pose, [x, 0.0, 0.0])[0]),
            tuple(pose[:3, 2]),
            4.0,
            4.0,
            4.0,
            tuple(pose[:3, 1]),
        )

    units = [support(-6.0, 14), pontic(0.0, 15), support(6.0, 16)]
    sample_pts = [u.center_lps for u in units if isinstance(u, BridgeSupport)]
    if extra_samples_local:
        sample_pts.extend(frames.apply(pose, np.asarray(extra_samples_local, dtype=np.float64)))
    samples = np.asarray(sample_pts, dtype=np.float64)

    profile = None
    if profile_targets is not None:
        margin_ring = frames.apply(
            pose,
            np.array([[-8.0, -2.0, 2.0], [-4.0, -2.0, 2.0], [-4.0, 2.0, 2.0], [-8.0, 2.0, 2.0]]),
        )
        m_mm, w_mm, o_mm = profile_targets
        profile = ThicknessProfile(
            margin_ring,
            -pose[:3, 2],
            margin_mm=m_mm,
            wall_mm=w_mm,
            occlusal_mm=o_mm,
            ramp_mm=1.0,
        )

    design = BridgeDesign(
        units,
        2.0,
        2.4,
        placed((-9.0, -6.0, 3.5), (9.0, 6.0, 4.5)),
        placed((-9.0, -6.0, -4.5), (9.0, 6.0, -3.5)),
        [placed((-10.0, -2.0, -2.0), (-9.0, 2.0, 2.0))],
    )
    settings = BridgeCollisionSettings(
        CollisionSettings(
            -pose[:3, 2],
            samples,
            _eval_cfg(),
            mesiodistal_lps=pose[:3, 0],
            profile=profile,
        ),
        replace(load_crown_tibase_params(gap_mm=gap_mm, min_thickness_mm=min_thickness_mm), spacing_mm=0.4),
        0.2,
        0.2,
        0.2,
    )
    return design, settings


# =============================================================================
# B-1: Bridge ThicknessProfile re-checked after subtracting params.gap_mm
# =============================================================================


def test_b1_thickness_profile_enforced_after_gap_relief():
    """Exact B-1 counterexample: 2.0 mm envelope - 0.5 mm gap = 1.5 mm < 1.8 mm profile -> REJECT."""
    pose = np.eye(4)
    design, settings = _bridge_fixture(pose, gap_mm=0.5, min_thickness_mm=1.2, profile_targets=(1.8, 1.8, 1.8))
    with pytest.raises(BridgeError, match="cement relief"):
        build_bridge(design, insertion_pose_lps=pose, collision_settings=settings)

    # Adequate wall after cement relief (2.0 - 0.1 = 1.9 >= 1.8) passes cleanly.
    design_ok, settings_ok = _bridge_fixture(pose, gap_mm=0.1, min_thickness_mm=1.2, profile_targets=(1.8, 1.8, 1.8))
    res = build_bridge(design_ok, insertion_pose_lps=pose, collision_settings=settings_ok)
    assert res.min_sampled_wall_mm >= 1.8 - 1e-9
    assert res.n_components == 1 and res.euler_characteristic == 2 and res.self_intersections == 0


def test_b1_spatially_varying_profile_and_se3_invariance():
    """Per-sample occlusal target cannot be bypassed when a margin sample has a lower target."""
    walls_ok = []
    for seed in (0, 11, 52):
        pose = _pose(seed, (120.0, -85.0, 60.0) if seed else (0.0, 0.0, 0.0))
        # Occlusal sample at z=-0.15 has ~1.85 mm to occlusal top (passes unrelieved target 1.7),
        # while cervical sample at z=+0.4 has ~1.60 mm to bottom (passes margin/wall target 1.2).
        # After gap_mm=0.25: scalar min wall = 1.35 >= max(0.7, 1.2) = 1.2, yet the occlusal
        # sample drops to 1.60 < 1.7 and MUST be blocked by _check_relieved_profile.
        d_fail, s_fail = _bridge_fixture(
            pose,
            gap_mm=0.25,
            min_thickness_mm=1.2,
            profile_targets=(1.2, 1.25, 1.7),
            extra_samples_local=[[-6.0, 0.0, -0.15], [-6.0, 0.0, 0.4]],
        )
        with pytest.raises(BridgeError, match="cement relief"):
            build_bridge(d_fail, insertion_pose_lps=pose, collision_settings=s_fail)

        d_pass, s_pass = _bridge_fixture(
            pose,
            gap_mm=0.1,
            min_thickness_mm=1.2,
            profile_targets=(1.2, 1.25, 1.7),
            extra_samples_local=[[-6.0, 0.0, -0.15], [-6.0, 0.0, 0.4]],
        )
        out = build_bridge(d_pass, insertion_pose_lps=pose, collision_settings=s_pass)
        walls_ok.append(out.min_sampled_wall_mm)
    assert max(walls_ok) - min(walls_ok) < 1e-6


# =============================================================================
# M-1: _seg_seg_dist near-parallel precision & _capsule_lower_bound soundness
# =============================================================================


def _exact_seg_seg_dist(p1, q1, p2, q2) -> float:
    P1 = [Fraction(float(x)) for x in p1]
    Q1 = [Fraction(float(x)) for x in q1]
    P2 = [Fraction(float(x)) for x in p2]
    Q2 = [Fraction(float(x)) for x in q2]
    d1 = [Q1[k] - P1[k] for k in range(3)]
    d2 = [Q2[k] - P2[k] for k in range(3)]
    r = [P1[k] - P2[k] for k in range(3)]

    def dot(u, v):
        return sum(u[k] * v[k] for k in range(3))

    def dist2(s, t):
        diff = [(P1[k] + s * d1[k]) - (P2[k] + t * d2[k]) for k in range(3)]
        return dot(diff, diff)

    a, e, b = dot(d1, d1), dot(d2, d2), dot(d1, d2)
    c, f = dot(d1, r), dot(d2, r)
    candidates = []
    den = a * e - b * b
    if den > 0:
        s = (b * f - c * e) / den
        t = (a * f - b * c) / den
        if 0 <= s <= 1 and 0 <= t <= 1:
            candidates.append(dist2(s, t))
    for s in (Fraction(0), Fraction(1)):
        t = max(Fraction(0), min(Fraction(1), (b * s + f) / e)) if e > 0 else Fraction(0)
        candidates.append(dist2(s, t))
    for t in (Fraction(0), Fraction(1)):
        s = max(Fraction(0), min(Fraction(1), (b * t - c) / a)) if a > 0 else Fraction(0)
        candidates.append(dist2(s, t))
    return math.sqrt(float(min(candidates)))


def test_m1_seg_seg_dist_near_parallel_and_exact_fraction_oracle():
    """Exact M-1 counterexamples + near-parallel sweep + 300 random pairs vs Fraction oracle."""
    # Endpoint-intersecting near-parallel segments (exact dist == 0.0; previously up to 9e-5 mm)
    for L in (10.0, 20.0, 100.0, 1000.0):
        eps_gap = 9e-8 * L
        p1, q1 = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, L])
        p2, q2 = np.array([eps_gap, 0.0, 0.0]), np.array([0.0, 0.0, L])
        assert _seg_seg_dist(p1, q1, p2, q2) == 0.0
        # Rotated + shifted SE(3) invariance
        pose = _pose(int(L), (1e4, -2e4, 3e4))
        pts = frames.apply(pose, np.vstack([p1, q1, p2, q2]))
        assert _seg_seg_dist(pts[0], pts[1], pts[2], pts[3]) <= 1e-12

    # Near-parallel interior crossing sweep theta in [1e-12, 1e-4]
    for exp in np.linspace(-12, -4, 33):
        th = 10.0 ** exp
        L = 100.0
        p1, q1 = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, L])
        p2 = np.array([0.5 * L * math.sin(th), 0.0, 0.0])
        q2 = np.array([-0.5 * L * math.sin(th), 0.0, L])
        got = _seg_seg_dist(p1, q1, p2, q2)
        ex = _exact_seg_seg_dist(p1, q1, p2, q2)
        assert abs(got - ex) <= 1e-12

    # 300 random segment pairs (near-parallel, large CBCT coords, general) vs Fraction oracle
    rng = np.random.default_rng(202652)
    max_err = 0.0
    for idx in range(300):
        if idx < 100:
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            v = u + rng.normal(size=3) * (10.0 ** rng.uniform(-12, -5))
            v /= np.linalg.norm(v)
            c1 = rng.uniform(-100.0, 100.0, 3)
            c2 = c1 + rng.uniform(-20.0, 20.0, 3)
            L1, L2 = rng.uniform(5.0, 500.0, 2)
            p1, q1, p2, q2 = c1, c1 + L1 * u, c2, c2 + L2 * v
        elif idx < 200:
            c1 = rng.uniform(-1e5, 1e5, 3)
            c2 = c1 + rng.uniform(-10.0, 10.0, 3)
            u = rng.normal(size=3)
            u /= np.linalg.norm(u)
            v = rng.normal(size=3)
            v /= np.linalg.norm(v)
            p1, q1, p2, q2 = c1, c1 + 10.0 * u, c2, c2 + 10.0 * v
        else:
            p1, q1, p2, q2 = rng.uniform(-50.0, 50.0, (4, 3))
        err = abs(_seg_seg_dist(p1, q1, p2, q2) - _exact_seg_seg_dist(p1, q1, p2, q2))
        max_err = max(max_err, err)
    assert max_err <= 1e-11


def test_m1_capsule_lower_bound_sound_on_touching_and_se3_poses():
    """_capsule_lower_bound must NEVER report a positive gap on touching/overlapping cylinders."""
    for L in (20.0, 1000.0):
        eps_gap = 9e-8 * L
        axis_b_local = np.array([-eps_gap, 0.0, L])
        axis_b_local /= np.linalg.norm(axis_b_local)
        for seed in (0, 3, 17, 42):
            pose = _pose(seed, (5e3, -8e3, 4e3) if seed else (0.0, 0.0, 0.0))
            R = pose[:3, :3]
            a = ImplantSolid.cylinder(
                "A",
                frames.apply(pose, [0.0, 0.0, 0.0])[0],
                R @ np.array([0.0, 0.0, 1.0]),
                L,
                4.0,
            )
            b = ImplantSolid.cylinder(
                "B",
                frames.apply(pose, [4.0 + eps_gap, 0.0, 0.0])[0],
                R @ axis_b_local,
                L,
                4.0,
            )
            gjk = implant_surface_distance_mm(a, b)
            lb = _capsule_lower_bound(a, b)
            assert gjk.overlap and gjk.distance_mm == 0.0
            assert lb <= 1e-11  # previously +1.8e-6 mm (L=20) and +9.0e-5 mm (L=1000)!


# =============================================================================
# M-2: Exact decimal drill depth without IEEE 754 false rejection
# =============================================================================


def _hp_review_sites(offset_mm, height_mm, lip_h_mm, *, pose=None, x2=12.0, lip_d=8.0):
    p = np.eye(4) if pose is None else pose
    R = p[:3, :3]
    axis = R @ np.array([0.0, 0.0, 1.0])
    p1 = ImplantPlan("standard", 4.0, 10.0, frames.apply(p, [0.0, 0.0, 0.0])[0], axis, "none", catalog_ref="I")
    p2 = ImplantPlan("standard", 4.0, 10.0, frames.apply(p, [x2, 0.0, 0.0])[0], axis, "none", catalog_ref="I")
    lip = LipSpec(lip_d, lip_h_mm) if lip_h_mm is not None else None
    sl = SleeveSpec(3.0, 6.0, height_mm, offset_mm, lip)
    hp = HandpiecePreset("H", "K", 18, 23, "synthetic")
    rev = CatalogReview(
        "1",
        (),
        (ReviewedImplant("I", 4.0, 4.0, 10.0),) * 2,
        (ReviewedSleeve("S", (3.0, 6.0, height_mm, offset_mm), None if lip is None else (lip_d, lip_h_mm)),) * 2,
        "K",
        hp,
    )
    sites = [ImplantSite(14, p1, sl, 8.0), ImplantSite(16, p2, sl, 8.0)]
    return sites, rev, hp


def test_m2_exact_decimal_drill_depth_and_ulp_boundaries():
    """Exact M-2 counterexample: 10+0.1+2.2+0.3+0.4 == 13.0 exact (IEEE 754 13.000000000000002)."""
    assert 10.0 + 0.1 + 2.2 + 0.3 + 0.4 > 13.0  # confirm IEEE 754 round-up

    for seed in (0, 29):
        pose = _pose(seed, (40.0, -30.0, 20.0) if seed else (0.0, 0.0, 0.0))
        sites, rev, hp = _hp_review_sites(0.1, 2.2, 0.3, pose=pose)
        kit_exact = DrillKitSpec(0.4, (13.0, 18.0), "K", ("I",), hp)
        out = check_common_insertion_path(
            sites,
            insertion_pose_lps=pose,
            catalog_review=rev,
            kit=kit_exact,
            min_surface_distance_mm=2.0,
            max_axis_angle_deg=15.0,
            min_sleeve_gap_mm=0.2,
        )
        assert out.compatible
        assert all(d.selected_drill_length_mm == 13.0 and d.total_mm == 13.0 and d.spare_mm == 0.0
                   for d in out.drill_depths)

    # -1 ULP alone MUST fail closed
    sites, rev, hp = _hp_review_sites(0.1, 2.2, 0.3)
    short_1ulp = float(np.nextafter(13.0, 0.0))
    with pytest.raises(MultiImplantError, match="no suitable drill length"):
        check_common_insertion_path(
            sites,
            insertion_pose_lps=np.eye(4),
            catalog_review=rev,
            kit=DrillKitSpec(0.4, (short_1ulp,), "K", ("I",), hp),
            min_surface_distance_mm=2.0,
            max_axis_angle_deg=15.0,
            min_sleeve_gap_mm=0.2,
        )

    # -1 ULP paired with a longer drill skips the short drill and picks 18.0
    out_next = check_common_insertion_path(
        sites,
        insertion_pose_lps=np.eye(4),
        catalog_review=rev,
        kit=DrillKitSpec(0.4, (short_1ulp, 18.0), "K", ("I",), hp),
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.2,
    )
    assert all(d.selected_drill_length_mm == 18.0 and d.spare_mm == 5.0 for d in out_next.drill_depths)

    # +1 ULP passes cleanly
    long_1ulp = float(np.nextafter(13.0, math.inf))
    out_p1 = check_common_insertion_path(
        sites,
        insertion_pose_lps=np.eye(4),
        catalog_review=rev,
        kit=DrillKitSpec(0.4, (long_1ulp,), "K", ("I",), hp),
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.2,
    )
    assert out_p1.compatible and all(d.selected_drill_length_mm == long_1ulp for d in out_p1.drill_depths)

    # Round-down decimal sum (10 + 0.1 + 3.1 + 0.1 + 0.7 = 13.999999999999998 < 14.0):
    # -1 ULP below 14.0 must still be REJECTED!
    sites_rd, rev_rd, hp_rd = _hp_review_sites(0.1, 3.1, 0.1)
    with pytest.raises(MultiImplantError, match="no suitable drill length"):
        check_common_insertion_path(
            sites_rd,
            insertion_pose_lps=np.eye(4),
            catalog_review=rev_rd,
            kit=DrillKitSpec(0.7, (float(np.nextafter(14.0, 0.0)),), "K", ("I",), hp_rd),
            min_surface_distance_mm=2.0,
            max_axis_angle_deg=15.0,
            min_sleeve_gap_mm=0.2,
        )


# =============================================================================
# M-3: Sleeve collision reports deepest penetration (including lip)
# =============================================================================


def test_m3_sleeve_reports_deepest_lip_penetration_and_se3_invariance():
    """Exact M-3 counterexample: body overlaps 0.05 mm; lip overlaps min(2.05, lip_h) -> report deepest."""
    for lip_h, expected_depth in ((1.0, 1.0), (3.0, 2.05)):
        for seed in (0, 5, 19, 61):
            pose = _pose(seed, (-75.0, 42.0, 110.0) if seed else (0.0, 0.0, 0.0))
            sites, rev, hp = _hp_review_sites(3.0, 4.0, lip_h, pose=pose, x2=5.95, lip_d=8.0)
            kit = DrillKitSpec(0.5, (20.5, 25.0), "K", ("I",), hp)
            for ordered in (sites, list(reversed(sites))):
                out = check_common_insertion_path(
                    ordered,
                    insertion_pose_lps=pose,
                    catalog_review=rev,
                    kit=kit,
                    min_surface_distance_mm=1.0,
                    max_axis_angle_deg=15.0,
                    min_sleeve_gap_mm=0.2,
                )
                pair = out.pairs[0]
                assert not out.compatible and "sleeve_collision" in pair.violations
                assert pair.sleeve.overlap and pair.sleeve.distance_mm == 0.0
                assert pair.sleeve.penetration_depth_mm == pytest.approx(expected_depth, abs=1e-9)


def test_m3_worst_sleeve_contact_preserves_finite_depth_and_never_masks_none_as_zero():
    body_shallow = SurfaceDistanceResult(0.0, True, 0.05, "body")
    lip_deep = SurfaceDistanceResult(0.0, True, 2.05, "lip")
    epa_none = SurfaceDistanceResult(0.0, True, None, "EPA không hội tụ")
    touch_zero = SurfaceDistanceResult(0.0, True, 0.0, "touch")
    sep_near = SurfaceDistanceResult(0.3, False, None, "không chồng lấn")
    sep_far = SurfaceDistanceResult(1.5, False, None, "không chồng lấn")

    # Deepest penetration wins regardless of order
    assert _worst_sleeve_contact([body_shallow, lip_deep]).penetration_depth_mm == 2.05
    assert _worst_sleeve_contact([lip_deep, body_shallow]).penetration_depth_mm == 2.05

    # Mixed EPA None + finite positive lip overlap preserves 2.05 mm as conservative lower bound
    mixed = _worst_sleeve_contact([epa_none, lip_deep, sep_far])
    assert mixed.overlap and mixed.penetration_depth_mm == 2.05 and mixed.exactness == LOWER_BOUND
    assert "EPA" in mixed.penetration_note

    # Mixed EPA None + 0.0 contact touch MUST NOT mask None as 0.0
    masked = _worst_sleeve_contact([epa_none, touch_zero])
    assert masked.overlap and masked.penetration_depth_mm is None

    # All separated -> minimum clearance
    assert _worst_sleeve_contact([sep_far, sep_near]).distance_mm == 0.3


# =============================================================================
# D-1 & D-2: Drill stop polygonal chord wall + exact decimal IEEE 754 guards
# =============================================================================


_PLAN = ImplantPlan("standard", 4.0, 10.0, (10.0, 20.0, 30.0), (0.0, 0.0, 1.0), "none", catalog_ref="I")
_SLEEVE = SleeveSpec(5.0, 7.0, 4.0, 3.0, LipSpec(9.0, 1.5))
_HP = HandpiecePreset("H", "K", 19, 31, "synthetic")
_PILOT = DrillSpec("P", "pilot", 2.0, 20.0)
_TWIST = DrillSpec("T", "twist", 2.5, 22.0)
_FINAL = DrillSpec("F", "final", 3.0, 22.0)
_STOP = DrillStopSpec(5.0, 9.0, 2.0, 90.0)
_KIT = ProtocolKitSpec(
    0.5,
    (18.0, 20.0, 22.0),
    "K",
    ("I",),
    _HP,
    implant_ref="I",
    sleeve_ref="S",
    source="analytic fixture",
    catalog_version="synthetic",
    drills=(_FINAL, _PILOT, _TWIST),
    guidance_type="c_stop",
    drill_stop=_STOP,
)


def _drill_review(plan=_PLAN, sleeve=_SLEEVE):
    saved = dict(
        schema_version=11,
        catalog_version="synthetic",
        units="mm",
        kit_ref="K",
        handpiece=asdict(_HP),
        components=[
            dict(
                catalog_ref="I",
                component="implant",
                diameter_mm=plan.diameter_mm,
                length_mm=plan.length_mm,
                apex_diameter_mm=min(3.0, plan.diameter_mm),
            ),
            dict(catalog_ref="S", component="sleeve", **asdict(sleeve)),
        ],
    )
    current = dict(
        units="mm",
        catalog_version="synthetic",
        items=[dict(saved["components"][0], ref="I")],
        components=[dict(saved["components"][1], ref="S")],
    )
    return review_catalog(saved, current)


def _drill_seq(plan=_PLAN, sleeve=_SLEEVE, kit=_KIT):
    return build_drilling_sequence(plan, sleeve, kit, _drill_review(plan, sleeve))


@pytest.mark.parametrize(
    "opening_deg,segments",
    [
        (90.0, 3),   # chord_wall = 1.41421 (-29.3%)
        (10.0, 4),   # chord_wall = 1.44473 (-27.8%)
        (90.0, 8),   # chord_wall = 1.91388 (-4.31%)
        (90.0, 16),  # chord_wall = 1.97835 (-1.08%)
    ],
)
def test_d1_rejects_coarse_polygonal_wall_thinning(opening_deg, segments):
    """Exact D-1 counterexamples with A=5, D=9, min_wall=2 must fail closed."""
    seq = _drill_seq(kit=replace(_KIT, drill_stop=DrillStopSpec(5.0, 9.0, 2.0, opening_deg)))
    with pytest.raises(GuideError, match="segments"):
        build_drill_stop_mesh(seq, step_index=1, opening_direction_lps=(1.0, 0.0, 0.0), segments=segments)


def test_d1_outer_chord_crossing_bore_and_abs_cap_and_valid_chord_wall_metric():
    """Outer chord intersecting inner bore radius & abs 0.01 mm cap rejected; valid collars report chord_wall_mm."""
    # Outer chord intersects inner radius: A=5.0, D=5.5, min_wall=0.05, opening=10, seg=4 -> (D/2)*chord=1.9865 <= 2.5
    seq_cross = _drill_seq(kit=replace(_KIT, drill_stop=DrillStopSpec(5.0, 5.5, 0.05, 10.0)))
    with pytest.raises(GuideError, match="segments"):
        build_drill_stop_mesh(seq_cross, step_index=1, opening_direction_lps=(1.0, 0.0, 0.0), segments=4)

    # Thick wall (m=5.0): at seg=32, rel deficit 0.27% < 0.5% BUT abs deficit 0.01355 > 0.01 mm -> REJECT
    seq_thick = _drill_seq(kit=replace(_KIT, drill_stop=DrillStopSpec(4.0, 14.0, 5.0, 90.0)))
    with pytest.raises(GuideError, match="segments"):
        build_drill_stop_mesh(seq_thick, step_index=1, opening_direction_lps=(1.0, 0.0, 0.0), segments=32)
    mesh_thick = build_drill_stop_mesh(seq_thick, step_index=1, opening_direction_lps=(1.0, 0.0, 0.0), segments=40)
    expected_thick = 5.0 * math.cos(math.radians(270.0) / 80.0)
    assert mesh_thick.chord_wall_mm == pytest.approx(expected_thick, abs=1e-12)
    assert 5.0 - mesh_thick.chord_wall_mm <= 0.01

    # Standard segments=32 and segments=64 pass with exact chord_wall_mm and SO(3)+SE(3) equivariance
    base = build_drill_stop_mesh(_drill_seq(), step_index=2, opening_direction_lps=(1.0, 0.0, 0.0), segments=32)
    assert base.chord_wall_mm == pytest.approx(2.0 * math.cos(math.radians(270.0) / 64.0), abs=1e-12)
    for seed in (1, 13, 47):
        pose = _pose(seed, (250.0, -180.0, 95.0))
        plan_r = replace(
            _PLAN,
            platform_lps=tuple(frames.apply(pose, _PLAN.platform_lps)[0]),
            axis_lps=tuple(pose[:3, :3] @ np.asarray(_PLAN.axis_lps)),
        )
        m = build_drill_stop_mesh(
            _drill_seq(plan=plan_r),
            step_index=2,
            opening_direction_lps=pose[:3, :3] @ np.array([1.0, 0.0, 0.0]),
            segments=32,
        )
        assert m.chord_wall_mm == pytest.approx(base.chord_wall_mm, abs=1e-14)
        np.testing.assert_allclose(m.vertices_lps, frames.apply(pose, base.vertices_lps), atol=1e-11, rtol=0)
        qc = mesh_topology_report(m.vertices_lps, m.faces)
        assert qc.is_closed_manifold and qc.n_components == 1 and qc.euler_characteristic == 2
        assert self_intersections(m.vertices_lps, m.faces, check_patch=True)[0] == 0


@pytest.mark.parametrize(
    "bore,outer,wall",
    [
        (3.1, 3.3, 0.1),
        (3.1, 3.9, 0.4),
        (3.1, 5.3, 1.1),
        (3.1, 6.3, 1.6),
        (3.1, 7.3, 2.1),
        (3.1, 3.5, 0.2),
        (5.0, 9.0, 2.0),
    ],
)
def test_d2_exact_decimal_wall_boundary_and_ulp_guards(bore, outer, wall):
    """Exact D-2 counterexamples: exact decimal D == A + 2m passes, -1 ULP fails, +1 ULP passes."""
    sleeve = SleeveSpec(3.05, 6.0, 4.0, 3.0, LipSpec(9.0, 1.5))
    # Exact decimal equality MUST pass
    seq = _drill_seq(sleeve=sleeve, kit=replace(_KIT, drill_stop=DrillStopSpec(bore, outer, wall, 90.0)))
    assert len(seq.steps) == 3

    # -1 ULP MUST fail closed
    outer_m1 = float(np.nextafter(outer, 0.0))
    with pytest.raises(GuideError):
        _drill_seq(sleeve=sleeve, kit=replace(_KIT, drill_stop=DrillStopSpec(bore, outer_m1, wall, 90.0)))

    # +1 ULP MUST pass
    outer_p1 = float(np.nextafter(outer, math.inf))
    seq_p1 = _drill_seq(sleeve=sleeve, kit=replace(_KIT, drill_stop=DrillStopSpec(bore, outer_p1, wall, 90.0)))
    assert len(seq_p1.steps) == 3


def test_d2_flush_shoulder_round_down_rejected_no_spurious_collar():
    """Exact D-2 flush-shoulder counterexample: 10+0.1+3.1+0.1+0.7 == 14.0 exact (IEEE 754 13.999999999999998)."""
    assert 10.0 + 0.1 + 3.1 + 0.1 + 0.7 < 14.0  # confirm IEEE 754 round-down

    sleeve_fb = SleeveSpec(5.0, 7.0, 3.1, 0.1, LipSpec(9.0, 0.1))
    kit_flush = replace(
        _KIT,
        drill_tip_length_mm=0.7,
        available_drill_lengths_mm=(14.0, 16.0),
        drills=(
            replace(_PILOT, working_length_mm=14.0),
            replace(_TWIST, working_length_mm=16.0),
            replace(_FINAL, working_length_mm=16.0),
        ),
    )
    # Flush shoulder must be REJECTED (previously passed with collar_height_mm = 1.776e-15 mm!)
    with pytest.raises(GuideError):
        _drill_seq(sleeve=sleeve_fb, kit=kit_flush)

    # -1 ULP below 14.0 also rejected
    wl_m1 = float(np.nextafter(14.0, 0.0))
    kit_short = replace(
        kit_flush,
        available_drill_lengths_mm=(wl_m1, 16.0),
        drills=(
            replace(_PILOT, working_length_mm=wl_m1),
            replace(_TWIST, working_length_mm=16.0),
            replace(_FINAL, working_length_mm=16.0),
        ),
    )
    with pytest.raises(GuideError):
        _drill_seq(sleeve=sleeve_fb, kit=kit_short)

    # Valid longer working length produces exact decimal tip_depth_mm=14.0 and collar_height_mm=1.0
    kit_ok = replace(
        kit_flush,
        available_drill_lengths_mm=(15.0, 16.0),
        drills=(
            replace(_PILOT, working_length_mm=15.0),
            replace(_TWIST, working_length_mm=16.0),
            replace(_FINAL, working_length_mm=16.0),
        ),
    )
    seq_ok = _drill_seq(sleeve=sleeve_fb, kit=kit_ok)
    assert seq_ok.steps[0].tip_depth_mm == 14.0
    assert seq_ok.steps[0].collar_height_mm == 1.0
    mesh = build_drill_stop_mesh(seq_ok, step_index=1, opening_direction_lps=(1.0, 0.0, 0.0), segments=64)
    assert mesh.n_components == 1 and mesh.euler_characteristic == 2 and mesh.self_intersections == 0

    # Round-up decimal sum (10+0.1+2.2+0.3+0.4 == 13.0 exact, IEEE 754 13.000000000000002):
    # flush 13.0 rejected, 14.0 yields exact tip_depth_mm=13.0 and collar_height_mm=1.0
    sleeve_ru = SleeveSpec(5.0, 7.0, 2.2, 0.1, LipSpec(9.0, 0.3))
    kit_ru_flush = replace(
        _KIT,
        drill_tip_length_mm=0.4,
        available_drill_lengths_mm=(13.0, 14.0),
        drills=(
            replace(_PILOT, working_length_mm=13.0),
            replace(_TWIST, working_length_mm=14.0),
            replace(_FINAL, working_length_mm=14.0),
        ),
    )
    with pytest.raises(GuideError):
        _drill_seq(sleeve=sleeve_ru, kit=kit_ru_flush)

    kit_ru_ok = replace(
        kit_ru_flush,
        drills=(
            replace(_PILOT, working_length_mm=14.0),
            replace(_TWIST, working_length_mm=14.0),
            replace(_FINAL, working_length_mm=14.0),
        ),
    )
    seq_ru = _drill_seq(sleeve=sleeve_ru, kit=kit_ru_ok)
    assert seq_ru.steps[0].tip_depth_mm == 13.0
    assert seq_ru.steps[0].collar_height_mm == 1.0
