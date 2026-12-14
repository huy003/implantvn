"""Independent cross-vendor adversarial probes for V2-12 (AUDIT-V212).

100% synthetic data; probes BSR/OSS boundary conditions, fail-closed guards,
mesh/brush isolation, pano/display SHA-256 invariance, and G1-G3/assert_rigid/ReviewGraph.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import math
from pathlib import Path
import sys
from unittest.mock import Mock, call

import numpy as np
import pytest

from ivn.decision.model import Constraint, ImplantPlan
from ivn.fdi_assign import FdiAssignError, ct_gap_neighbors, estimate_missing_teeth
from ivn.frames import FrameError, assert_rigid
from ivn.geom.dicom_io import DISPLAY_RANGE, Volume, density_window
from ivn.geom.grid import GeometryError, LabelMap
from ivn.guide_hug import HuggingError, preview_guide_brush
from ivn.mesh_ops import (
    MeshOpsError,
    _brush_intersection_count,
    brush_region,
    local_brush_deform,
)
from ivn.multi_implant import ImplantSolid
from ivn.pano import (
    FdiToothDetection,
    PanoConfig,
    PanoError,
    compare_arch_control,
    scan_arch_median,
)
from ivn.plan_default import plan_default
from ivn.planner import ProstheticTarget, suggest_ct_site, suggest_ridge_center
from ivn.review import Artifact, ReviewError, ReviewGraph
from ivn.safety_link import PairSafetyConfig, SafetyLinkError, require_constraints_for
from ivn.vns_refine import RefineError, compare_inclinations, inclination_profile
from tests.test_plan_refine import env  # noqa: F401

_EXT = Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"
if str(_EXT) not in sys.path:
    sys.path.insert(0, str(_EXT))

from ImplantVNLib.logic.layers import LayerError, apply_density_window  # noqa: E402
from ImplantVNLib.logic.pano_step import PanoStepPresenter  # noqa: E402


def _rot_z(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _vol_and_bone(
    *,
    lo: int = 8,
    hi: int = 17,
    angle: float = 0.7,
    spacing: tuple[float, float, float] = (0.5, 0.5, 1.0),
    origin: tuple[float, float, float] = (3.0, -4.0, 1.0),
    center_x: float = 12.0,
) -> tuple[Volume, LabelMap, ProstheticTarget]:
    r = _rot_z(angle)
    sx, sy, sz = spacing
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = r @ np.diag([sx, sy, sz])
    affine[:3, 3] = origin
    data = np.zeros((20, 16, 25), dtype=np.int16)
    data[:, :, lo:hi] = 150
    vol = Volume(data, affine, spacing, "synthetic")
    bl = tuple((r @ np.array([1.0, 0.0, 0.0])).tolist())
    plat = tuple(vol.index_to_lps([center_x, 8.0, 4.0])[0].tolist())
    target = ProstheticTarget(46, plat, (0.0, 0.0, 1.0), bl)
    return vol, LabelMap.from_volume(data > 0, vol), target


# ---------------------------------------------------------------------------
# 1. Autoplan: R11 centering, inclination, missing teeth count, CT site
# ---------------------------------------------------------------------------


def test_r11_ridge_center_rejects_one_sided_cavity_and_bad_affines() -> None:
    # Anisotropic rotated ridge with analytic offset = 0.0 mm
    vol, bone, target = _vol_and_bone(lo=8, hi=17, angle=0.6, spacing=(0.5, 0.8, 1.0), center_x=12.0)
    res = suggest_ridge_center(vol, bone, target)
    assert res["label"] == "ESTIMATED"
    assert res["review_status"] == "draft_ai"
    assert res["requires_doctor_confirmation"] is True
    assert res["pair_count"] == 11
    assert res["offset_mm"] == pytest.approx(0.0, abs=1e-9)

    # One side missing (extends >= 10 mm -> no exit within [0.5, 10))
    vol_one, bone_one, target_one = _vol_and_bone(lo=0, hi=17, spacing=(1.0, 1.0, 1.0), center_x=12.0)
    miss = suggest_ridge_center(vol_one, bone_one, target_one)
    assert miss["center_lps"] is None and miss["pair_count"] == 0 and miss["reason"] == "no_paired_limits"

    # Inconsistent limits across depth: z_0=3.5 puts depths 1.5..1.9 in k=5 (5 rays) and 2.0..2.5 in k=6 (6 rays)
    vol_c, bone_c, target_c = _vol_and_bone(lo=8, hi=17, angle=0.0, spacing=(1.0, 1.0, 1.0), center_x=12.0)
    target_c = replace(target_c, ideal_platform_lps=tuple(vol_c.index_to_lps([12.0, 8.0, 3.5])[0].tolist()))
    data_c = np.zeros_like(bone_c.data)
    # k=5 has bone [9, 13) -> (-3, +1), mid=-1; k=6 has bone [11, 21) -> (-1, +9), mid=+4; avg=(5*-1 + 6*4)/11 = +1.73 not < +1
    data_c[5, :, 9:13] = True
    data_c[6, :, 11:21] = True
    incon = suggest_ridge_center(vol_c, LabelMap(data_c, vol_c.affine), target_c)
    assert incon["center_lps"] is None and incon["reason"] == "inconsistent_limits"

    # Affine mismatch & left-handed reflection volume must fail closed
    with pytest.raises(GeometryError):
        suggest_ridge_center(vol, LabelMap(bone.data, np.eye(4)), target)
    refl_aff = vol.affine.copy()
    refl_aff[0, :] *= -1.0
    with pytest.raises(GeometryError):
        suggest_ridge_center(replace(vol, affine=refl_aff), LabelMap(bone.data, refl_aff), target)


def test_r11_inclination_oracle_gain_sensitivity_and_vns_isolation(env) -> None:
    # Exact analytic check of Nadaraya-Watson exp(-|dx|) + OLS + downward-step penalty at step=0.5
    step = 0.5
    raw = np.array([0.0, 0.005, 1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 4.0, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 11.0])
    prof = inclination_profile(raw * 100.0, step)
    assert prof is not None
    assert prof["first_depth_mm"] == pytest.approx(2 * step)
    assert prof["samples"] == 20
    y = raw[2:22]
    x = np.arange(20) * step
    w = np.exp(-np.abs(x[:, None] - x))
    smooth = (w @ y) / w.sum(axis=1)
    expected_slope = float(np.polyfit(x, smooth, 1)[0])
    expected_cost = abs(expected_slope) + 0.5 * float(np.maximum(-np.diff(smooth), 0.0).sum())
    assert prof["slope"] == pytest.approx(expected_slope, rel=1e-12, abs=1e-12)
    assert prof["cost"] == pytest.approx(expected_cost, rel=1e-12, abs=1e-12)

    # Edge rejections
    assert inclination_profile([0.99] * 25, 0.5) is None
    assert inclination_profile([1.0] * 19, 0.5) is None
    with pytest.raises(RefineError):
        inclination_profile([1.0, np.nan, 2.0], 0.5)

    # Unsupported grid (>5 mm spacing) & outside FOV fail cleanly
    vol_big, _, target_big = _vol_and_bone(spacing=(6.0, 6.0, 6.0))
    pi = env["inp"]
    out_grid = compare_inclinations(vol_big, target_big, pi.config.search_grid, target_big.ideal_platform_lps)
    assert out_grid["angle_deg"] is None and out_grid["reason"] == "unsupported_grid"
    vol_ok, _, target_ok = _vol_and_bone(spacing=(1.0, 1.0, 1.0))
    out_fov = compare_inclinations(vol_ok, target_ok, pi.config.search_grid, (9999.0, 9999.0, 9999.0))
    assert out_fov["angle_deg"] is None and out_fov["reason"] == "outside_fov"

    # Gain scaling (0.47x vs 2.6x) changes inclination cost, NEVER alters plan_default candidates
    base_res = plan_default(pi, planned_size=(3.0, 10.0))
    for g in (0.47, 2.6):
        scaled = replace(pi, volume=replace(pi.volume, data=pi.volume.data * g))
        res_g = plan_default(scaled, planned_size=(3.0, 10.0))
        assert res_g.candidates == base_res.candidates
        assert res_g.provenance["r11_comparison"]["applied"] is False


def test_r11_missing_teeth_and_ct_site_adversarial_cases() -> None:
    # Slot 1 (central incisor) is unsupported by BSR tables (indices 2..8 only)
    for incisor in (11, 21, 31, 41):
        r = estimate_missing_teeth(incisor, 9.0)
        assert r["count"] is None and r["warning"] == "unsupported_slot"
        assert r["label"] == "ESTIMATED" and r["review_status"] == "draft_ai"

    # Table A/B disagreement yields ambiguous None when no sourced width is supplied
    # Slot 6: A=9.9 -> 1.4*9.9=13.86; B=10.7 -> 1.4*10.7=14.98. Gap 14.4 -> A:2, B:1 -> None
    disagree = estimate_missing_teeth(46, 14.4)
    assert disagree["table_counts"] == {"A": 2, "B": 1}
    assert disagree["count"] is None and disagree["warning"] == "unverified_table_jaw"

    # Both agree on 2 missing teeth for wide gap
    two = estimate_missing_teeth(46, 18.0)
    assert two["count"] == 2 and two["warning"] == "unverified_table_jaw"

    # Non-positive / NaN / bool rejected
    for bad_gap in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(FdiAssignError):
            estimate_missing_teeth(46, bad_gap)  # type: ignore[arg-type]

    # Unequal neighbor widths interpolate midpoint of free span, not center-to-center midpoint
    t47 = FdiToothDetection(47, 4, (0.0, 0.0, 0.0), 0.0, 0.95, mesiodistal_width_mm=10.0)
    t45 = FdiToothDetection(45, 4, (19.0, 0.0, 0.0), 19.0, 0.95, mesiodistal_width_mm=6.0)
    # span=19, (wa+wb)/2=8 -> gap=11 (A/B slot 6: 1.4*9.9=13.86 -> count=1), midpoint s = 5 + 5.5 = 10.5
    sugg = suggest_ct_site(46, (t47, t45))
    assert sugg["status"] == "suggestion" and sugg["center_lps"] == pytest.approx((10.5, 0.0, 0.0))

    # Ambiguous cases: target is wisdom tooth, target already present, slot 1, low_confidence,
    # bad quadrant, duplicate centroid, wrong jaw, reversed order
    assert ct_gap_neighbors(48, (47, 46), (0.0, 10.0)) is None
    assert ct_gap_neighbors(46, (47, 46, 45), (0.0, 9.0, 18.0)) is None
    assert suggest_ct_site(11, (
        FdiToothDetection(12, 1, (0.0, 0.0, 0.0), 0.0, 0.9, mesiodistal_width_mm=6.0),
        FdiToothDetection(21, 2, (16.0, 0.0, 0.0), 16.0, 0.9, mesiodistal_width_mm=8.0),
    ))["center_lps"] is None
    assert suggest_ct_site(46, (replace(t47, flags=("low_confidence",)), t45))["center_lps"] is None
    assert suggest_ct_site(46, (replace(t47, quadrant=3), t45))["center_lps"] is None
    assert suggest_ct_site(46, (t47, replace(t45, centroid_lps=(0.0, 0.0, 0.0))))["center_lps"] is None

    # PanoStepPresenter blocks auto-selection on duplicate / reversed / wide gap CT detections
    cfg = PanoConfig(5, 512, 0.4, 0.4, 16.0, 0.5, -24.0, 24.0, "mip", 25, 0.6, 1.55, 2.0, 8.0)
    order = (48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38)
    wide_teeth = [
        FdiToothDetection(fdi, fdi // 10, (10.0 + 9.0 * i + (10.0 if i > 2 else 0.0), 1.0, 2.0),
                          10.0 + 9.0 * i + (10.0 if i > 2 else 0.0), 0.95, mesiodistal_width_mm=8.0)
        for i, fdi in enumerate(order) if fdi != 46
    ]
    st_wide = PanoStepPresenter().run_from_detections(
        wide_teeth, config=cfg, pano_source="cbct_reconstruction", arch_jaw="lower"
    )
    assert st_wide.suggested_target_fdi is None and st_wide.selected_target_fdi is None
    assert st_wide.requires_manual_selection is True and st_wide.status == "needs_manual_selection"
    assert st_wide.confirmed_target_fdi is None and st_wide.can_proceed is False


# ---------------------------------------------------------------------------
# 2. CAD local edit: R-21-04 BFS isolation & R-22-03 cos^2 brush + guards
# ---------------------------------------------------------------------------


def _two_close_sheets(gap_z: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    # 5x5 grid top sheet at z=0, plus identical bottom sheet at z=-gap_z facing -Z
    xs = np.linspace(-2.0, 2.0, 5)
    ys = np.linspace(-2.0, 2.0, 5)
    pts = np.array([(x, y, 0.0) for y in ys for x in xs], dtype=np.float64)
    tris = []
    for r in range(4):
        for c in range(4):
            i0 = r * 5 + c
            tris.append((i0, i0 + 1, i0 + 6))
            tris.append((i0, i0 + 6, i0 + 5))
    f_top = np.asarray(tris, dtype=np.int64)
    pts_bot = pts - np.array([0.0, 0.0, gap_z])
    f_bot = f_top[:, ::-1] + len(pts)
    return np.vstack([pts, pts_bot]), np.vstack([f_top, f_bot])


def test_r21_r22_brush_bfs_isolation_cos2_and_outside_lock() -> None:
    v, f = _two_close_sheets(gap_z=0.05)
    # Pick center face on top sheet, radius=1.5 mm (well larger than 0.05 mm sheet gap)
    pick = dict(face_id=12, center_lps=(0.0, 0.0, 0.0), radius_mm=1.5, view_direction_lps=(0.0, 0.0, -1.0))
    reg = brush_region(v, f, **pick)
    # Must NEVER bleed onto bottom sheet (vertex indices >= 25)
    assert len(reg.vertex_ids) > 0
    assert np.all(reg.vertex_ids < 25)
    # Analytic cos^2(pi * d^2 / (2 * R^2)) weights check
    d2 = np.sum((v[reg.vertex_ids] - np.array([0.0, 0.0, 0.0])) ** 2, axis=1)
    t = d2 / (1.5 ** 2)
    np.testing.assert_allclose(reg.weights, np.cos((math.pi / 2.0) * t) ** 2, atol=1e-12)

    # Deform top sheet +0.3 mm along +Z (away from bottom sheet); vertices outside R & bottom sheet stay exact
    trial, _ = local_brush_deform(v, f, displacement_mm=0.3, **pick)
    outside = np.setdiff1d(np.arange(len(v)), reg.vertex_ids)
    assert np.array_equal(trial[outside], v[outside])
    assert trial[12, 2] == pytest.approx(0.3, abs=1e-12)  # center vertex (0,0,0) has weight=1.0

    # Deforming -0.1 mm downward crosses the bottom sheet? Wait: local_brush_deform checks mesh self-intersection!
    with pytest.raises(MeshOpsError, match="self-intersects"):
        local_brush_deform(v, f, displacement_mm=-0.1, **pick)

    # Non-manifold edge touching inside must fail closed
    f_nm = np.vstack([f, [[12, 13, 18]]])
    with pytest.raises(MeshOpsError, match="non-manifold"):
        brush_region(v, f_nm, **pick)

    # Pinch vertex shared across two close sheets inside radius must fail closed
    v_p, f_p = _two_close_sheets(gap_z=0.05)
    f_p[f_p == 25 + 12] = 12
    with pytest.raises(MeshOpsError, match="non-manifold"):
        brush_region(v_p, f_p, **pick)


def test_r22_preview_guide_brush_wall_and_rational_det() -> None:
    # Closed prism with top center vertex at z=2.0, bottom at z=0.0
    v = np.array([(x, y, z) for z in (0, 2) for y in (-4, 4) for x in (-4, 4)] + [(0, 0, 2)], float)
    sides = [(0, 2, 3, 1), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    f = np.array([(8, 4, 5), (8, 5, 7), (8, 7, 6), (8, 6, 4)] +
                 [face for a, b, c, d in sides for face in ((a, b, c), (a, c, d))])
    pick = dict(face_id=0, center_lps=(0, 0, 2), radius_mm=2.0, view_direction_lps=(0, 0, -1))
    trial, info = preview_guide_brush(v, f, displacement_mm=-0.2, min_wall_mm=1.5, spacing_mm=0.5, **pick)
    assert info["label"] == "ESTIMATED" and info["review_status"] == "draft_ai"
    assert info["requires_doctor_confirmation"] is True
    assert info["self_intersections"] == 0
    assert trial[8, 2] == pytest.approx(1.8)
    assert v[8, 2] == 2.0  # original array untouched
    # Thinning below min_wall_mm must raise HuggingError
    with pytest.raises(HuggingError):
        preview_guide_brush(v, f, displacement_mm=-0.8, min_wall_mm=1.5, spacing_mm=0.5, **pick)

    # Rational determinant: two triangles sharing vertex 0; separated by 1e-12 vs crossing
    vs_sep = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.25, 0.25, 1e-12], [0.5, 0.25, 1e-12]])
    fs_sep = np.array([[0, 1, 2], [0, 3, 4]])
    assert _brush_intersection_count(vs_sep, fs_sep) == 0
    vs_cross = vs_sep.copy()
    vs_cross[3, 2] = -1e-12
    assert _brush_intersection_count(vs_cross, fs_sep) == 1


# ---------------------------------------------------------------------------
# 3. Pano & Display: R31-02 criteria, R32-01 bounds, SHA-256 invariance
# ---------------------------------------------------------------------------


def test_r31_02_diagonal_thresholds_sigma_and_empty_scans() -> None:
    img = np.zeros((8, 8), dtype=np.int16)
    # Exact diagonal |dx| == |dy| (4 == 4): along_x is False -> requires > 749, NOT > 527
    for k, val in enumerate((528, 528, 700, 700)):
        img[k, k] = val
    assert scan_arch_median(img, (0, 0), (4, 4)) is None
    # Now > 749 with sigma >= 30 -> succeeds at centroid/median of retained >= mu + 0.1*sigma
    img2 = np.zeros((8, 8), dtype=np.int16)
    for k, val in enumerate((750, 750, 810, 810)):
        img2[k, k] = val
    assert scan_arch_median(img2, (0, 0), (4, 4)) == (2.5, 2.5)
    # |dx| > |dy| (4 > 3): uses > 527; sigma=29 (< 30) rejected vs sigma=30 kept
    img_x = np.zeros((8, 8), dtype=np.int16)
    img_x[0, 0], img_x[0, 1] = 528, 528 + 58  # vals=[528, 586], mu=557, sigma=29 -> None
    assert scan_arch_median(img_x, (0, 0), (4, 3)) is None
    img_x[0, 1] = 528 + 60  # vals=[528, 588], mu=558, sigma=30 -> kept, (1.0, 0.0)
    assert scan_arch_median(img_x, (0, 0), (4, 3)) == (1.0, 0.0)
    # Empty / degenerate endpoints
    assert scan_arch_median(img_x, (2, 2), (2, 2)) is None


def test_r32_01_display_window_and_100pct_voxel_measurement_sha256_invariance(env) -> None:
    pi = env["inp"]
    # Make a valid int16 volume for pano arch comparison & plan_default
    data = np.full((7, 15, 15), 450, dtype=np.int16)
    data[3, 3:9, 7] = [750, 750, 810, 810, 820, 820]
    vol = Volume(data, np.eye(4, dtype=np.float64), (1.0, 1.0, 1.0), "synthetic")
    pts = [[2.0, 10.0, 3.0], [7.0, 4.0, 3.0], [12.0, 10.0, 3.0]]

    voxel_sha_before = hashlib.sha256(vol.data.tobytes()).hexdigest()
    arch_before = compare_arch_control(vol, pts)
    plan_before = plan_default(pi, planned_size=(3.0, 10.0))

    # Apply display window changes including width=0 and extreme boundaries
    display = Mock()
    for c, w, exp in ((0, 0, (0, 0)), (-1500, 100, (-1500, 0)), (7000, 100, (7000, 0)),
                      (-1495, 50, (-1495, 10)), (6995, 50, (6995, 10)), (300, 1500, (300, 1500))):
        win = apply_density_window(display, center=c, width=w)
        assert (win.center, win.width) == exp
        assert win.preset_source == "bsr_observed"
    assert DISPLAY_RANGE == (-1500, 7000)

    # Reject non-int inputs and invalid display nodes
    with pytest.raises(ValueError):
        density_window(True, 100)  # type: ignore[arg-type]
    with pytest.raises(LayerError):
        apply_density_window(object(), center=300, width=1000)

    # 100% SHA-256 & measurement invariance
    voxel_sha_after = hashlib.sha256(vol.data.tobytes()).hexdigest()
    arch_after = compare_arch_control(vol, pts)
    plan_after = plan_default(pi, planned_size=(3.0, 10.0))
    assert voxel_sha_after == voxel_sha_before
    assert arch_after == arch_before
    assert plan_after.candidates == plan_before.candidates


# ---------------------------------------------------------------------------
# 4. Invariants: G1-G3, assert_rigid, ReviewGraph
# ---------------------------------------------------------------------------


def test_invariants_assert_rigid_review_graph_and_g1_g3() -> None:
    # assert_rigid
    assert_rigid(np.eye(4))
    refl = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(FrameError):
        assert_rigid(refl, name="refl")
    scaled = np.diag([1.0 + 1e-4, 1.0, 1.0, 1.0])
    with pytest.raises(FrameError):
        assert_rigid(scaled, name="scaled")

    # ReviewGraph: AI/agent never approves; edit supersedes downstream
    rg = ReviewGraph()
    rg.add(Artifact("arch", "arch_curve"))
    rg.add(Artifact("plan_pose", "implant_plan", depends_on=["arch"]))
    rg.transition("arch", "under_review", by="clinician")
    with pytest.raises(ReviewError):
        rg.transition("arch", "approved", by="ai")
    with pytest.raises(ReviewError):
        rg.transition("arch", "approved", by="agent-audit")
    rg.transition("arch", "approved", by="dr_minh")
    rg.transition("plan_pose", "under_review", by="dr_minh")
    rg.transition("plan_pose", "approved", by="dr_minh")
    hit = rg.new_version("arch", by="dr_minh")
    assert hit == ["plan_pose"] and rg.a["plan_pose"].state == "superseded"

    # G1-G3 safety_link fail-closed when constraint missing or invalid PairSafetyConfig
    other = ImplantSolid.cylinder("other", (6.0, 0.0, 0.0), (0.0, 0.0, -1.0), 10.0, 4.0)
    with pytest.raises(SafetyLinkError):
        require_constraints_for(
            ["pair_violation_count"],
            [Constraint("c1", "other_metric", "<=", 0.0, "audit_test")],
        )
    with pytest.raises(SafetyLinkError):
        PairSafetyConfig(others=(other,), min_surface_distance_mm=-1.0, max_axis_angle_deg=15.0)
    with pytest.raises(SafetyLinkError):
        PairSafetyConfig(others=(), min_surface_distance_mm=1.5, max_axis_angle_deg=15.0)
