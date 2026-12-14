"""Independent cross-audit counter-example probes for WP V2-21 (multi-implant & bridge)."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.bridge import (
    BridgeCollisionSettings,
    BridgeDesign,
    BridgeError,
    BridgeResult,
    BridgeSupport,
    build_bridge,
)
from ivn.catalog import CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve
from ivn.crown import CollisionSettings, CrownError, VirtualCrownSpec
from ivn.crown_eval import CrownEvalConfig
from ivn.crown_tibase import CrownTiBaseError, CrownTiBaseParams, load_crown_tibase_params
from ivn.decision.model import ImplantPlan
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import Implant, conservative_clearance_bound_mm
from ivn.geom.grid import GeometryError, LabelMap
from ivn.guide import DrillKitSpec, GuideError, LipSpec, SleeveSpec
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.multi_implant import (
    CONTACT_TOL_MM,
    CommonPathCheck,
    ImplantSite,
    ImplantSolid,
    MultiImplantError,
    check_common_insertion_path,
    check_implant_pairs,
    implant_surface_distance_mm,
    inter_axis_angle_deg,
)
from ivn.planner import (
    AnatomyMasks,
    MultiImplantAssessment,
    MultiImplantLimits,
    PlannerError,
    evaluate_multi_implant_plan,
)
from tests.test_crown_eval import box, config


_HP = HandpiecePreset("AUDIT-HP", "AUDIT-KIT", 18.0, 23.0, "audit-synthetic")
_KIT = DrillKitSpec(0.5, (18.0, 25.0), "AUDIT-KIT", ("AUD-I",), _HP)
_LIMITS = MultiImplantLimits("audit-synthetic", 2.0, 15.0, 0.2, 1.0, 1.0, 1.0, 0.2)


def _rigid_pose(seed: int, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    if seed:
        pose[:3, :3] = Rotation.random(random_state=seed).as_matrix()
    pose[:3, 3] = np.asarray(translation, dtype=np.float64)
    frames.assert_rigid(pose)
    return pose


def _site(
    fdi: int,
    x: float,
    angle_deg: float = 0.0,
    *,
    pose: np.ndarray | None = None,
    lip: LipSpec | None = None,
    max_abutment_deg: float = 12.0,
    y: float = 0.0,
) -> ImplantSite:
    p = np.eye(4) if pose is None else pose
    axis = p[:3, :3] @ Rotation.from_euler("y", angle_deg, degrees=True).apply([0.0, 0.0, 1.0])
    platform = frames.apply(p, [x, y, 4.0])[0]
    plan = ImplantPlan("standard", 4.0, 10.0, platform, axis, "none", catalog_ref="AUD-I")
    return ImplantSite(fdi, plan, SleeveSpec(3.0, 6.0, 4.0, 3.0, lip), max_abutment_deg)


def _review(sites: list[ImplantSite]) -> CatalogReview:
    sleeves = tuple(
        ReviewedSleeve(
            "AUD-S",
            (3.0, 6.0, 4.0, 3.0),
            None if s.sleeve.lip is None else (s.sleeve.lip.diameter_mm, s.sleeve.lip.height_mm),
        )
        for s in sites
    )
    implants = tuple(ReviewedImplant("AUD-I", 4.0, 4.0, 10.0) for _ in sites)
    return CatalogReview("audit-1", (), implants, sleeves, "AUDIT-KIT", _HP)


def _make_bridge(pose: np.ndarray, *, span_x=(-6.0, 0.0, 6.0), width=2.2, height=2.6):
    def placed(low, high):
        v, f = box(low, high)
        return frames.apply(pose, v), f

    fdi_start = 14
    units = []
    samples = []
    for idx, x in enumerate(span_x):
        fdi = fdi_start + idx
        if idx == 0 or idx == len(span_x) - 1:
            v, f = placed((x - 2.0, -2.0, -2.0), (x + 2.0, 2.0, 2.0))
            center = frames.apply(pose, [x, 0.0, 0.0])[0]
            units.append(BridgeSupport(fdi, center, (v, f), v[4:], True))
            samples.append(center)
        else:
            center = tuple(frames.apply(pose, [x, 0.0, 0.0])[0])
            units.append(
                VirtualCrownSpec(
                    fdi,
                    center,
                    tuple(pose[:3, 2]),
                    4.0,
                    4.0,
                    4.0,
                    tuple(pose[:3, 1]),
                )
            )
    lo_x, hi_x = min(span_x) - 3.0, max(span_x) + 3.0
    design = BridgeDesign(
        units,
        width,
        height,
        placed((lo_x, -4.0, 3.0), (hi_x, 4.0, 4.0)),
        placed((lo_x, -4.0, -4.0), (hi_x, 4.0, -3.0)),
        [placed((lo_x - 1.0, -2.0, -2.0), (lo_x, 2.0, 2.0))],
    )
    settings = BridgeCollisionSettings(
        CollisionSettings(-pose[:3, 2], np.asarray(samples), config(), mesiodistal_lps=pose[:3, 0]),
        replace(load_crown_tibase_params(gap_mm=0.1, min_thickness_mm=1.2), spacing_mm=0.35),
        0.2,
        0.2,
        0.2,
    )
    return design, settings


def _make_planner_inputs(*, upper: bool = True, with_sinus: bool = True, with_canal: bool = True):
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 3] = [-25.0, -25.0, -20.0]
    vol = Volume(np.zeros((51, 51, 51), dtype=np.float32), aff, (1.0, 1.0, 1.0), "audit-synth")
    k, j, i = np.indices(vol.data.shape)
    bone = abs(j - 25) < 10
    canal = (j == 13) if with_canal else None
    sinus = ((j == 39) & (i > 0) & (i < 50) & (k > 0) & (k < 50)) if with_sinus else None
    masks = AnatomyMasks(
        bone=LabelMap(bone, aff),
        mandibular_canal=None if canal is None else LabelMap(canal, aff),
        maxillary_sinus=None if sinus is None else LabelMap(sinus, aff),
    )
    pose = np.eye(4, dtype=np.float64)
    design, settings = _make_bridge(pose)
    if upper:
        sites = [_site(14, -6.0), _site(16, 6.0)]
    else:
        # Lower jaw supports matching sites 44, 46
        units = [
            replace(design.units[0], site_fdi=44),
            replace(design.units[1], site_fdi=45),
            replace(design.units[2], site_fdi=46),
        ]
        design = replace(design, units=units)
        sites = [_site(44, -6.0), _site(46, 6.0)]
    return dict(
        sites=sites,
        catalog_review=_review(sites),
        kit=_KIT,
        insertion_pose_lps=pose,
        volume=vol,
        masks=masks,
        limits=_LIMITS,
        bridge_design=design,
        collision_settings=settings,
    )


# ---------------------------------------------------------------------------
# 1. GJK K4 integrity & multi-implant pairwise / common path checks
# ---------------------------------------------------------------------------


def test_gjk_k4_core_remains_intact():
    a = ImplantSolid("A", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 3.0)
    b = ImplantSolid("B", (5.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 3.0)
    res_sep = implant_surface_distance_mm(a, b)
    assert not res_sep.overlap and res_sep.distance_mm == pytest.approx(1.0, abs=1e-7)

    # Tangent within CONTACT_TOL_MM triggers conservative overlap
    c = ImplantSolid("C", (4.0 + 0.5 * CONTACT_TOL_MM, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0, 3.0)
    res_touch = implant_surface_distance_mm(a, c)
    assert res_touch.overlap and res_touch.distance_mm == 0.0

    # Penetrating parallel cylinders report analytical penetration depth
    p1 = ImplantSolid.cylinder("P1", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    p2 = ImplantSolid.cylinder("P2", (3.2, 0.0, 0.0), (0.0, 0.0, 1.0), 10.0, 4.0)
    res_ov = implant_surface_distance_mm(p1, p2)
    assert res_ov.overlap and res_ov.penetration_depth_mm == pytest.approx(0.8, abs=1e-7)

    # Directed vs undirected axis angle
    opp = ImplantSolid.cylinder("OPP", (10.0, 0.0, 0.0), (0.0, 0.0, -1.0), 10.0, 4.0)
    assert inter_axis_angle_deg(p1, opp, undirected=False) == pytest.approx(180.0, abs=1e-9)
    assert inter_axis_angle_deg(p1, opp, undirected=True) == pytest.approx(0.0, abs=1e-9)

    pairs = check_implant_pairs([p1, p2, opp], min_surface_distance_mm=1.0, max_axis_angle_deg=15.0)
    assert len(pairs) == 3
    assert not pairs[0].passed and "overlap" in pairs[0].violations and "too_close" in pairs[0].violations
    assert not pairs[1].passed and "angle_exceeded" in pairs[1].violations


def test_common_path_checks_distant_pairs_sleeves_lip_and_divergence():
    # 4 implants: adjacent pairs are within 10 deg, but distant pair (R11 vs R14) diverges by 18 deg (> 15 deg)!
    # Also R14 exceeds abutment limit (9 deg > 8 deg) if we set max_abutment_deg=8.
    angles = (-9.0, -3.0, 3.0, 9.0)
    sites = [_site(11 + i, i * 10.0, angle_deg=ang, max_abutment_deg=10.0) for i, ang in enumerate(angles)]
    out = check_common_insertion_path(
        sites,
        insertion_pose_lps=np.eye(4),
        catalog_review=_review(sites),
        kit=_KIT,
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.2,
    )
    assert isinstance(out, CommonPathCheck)
    assert out.status == "ESTIMATED" and out.requires_doctor_confirmation is True
    assert len(out.pairs) == 6
    assert not out.compatible
    # Adjacent pairs pass angle, distant pair (R11/R14) fails angle_exceeded
    distant_pair = [p for p in out.pairs if p.implant.id_a == "11" and p.implant.id_b == "14"][0]
    assert distant_pair.implant.axis_angle_deg == pytest.approx(18.0, abs=1e-9)
    assert "angle_exceeded" in distant_pair.violations
    assert "R11/R14:angle_exceeded" in out.violations

    # Whole group pointing opposite to insertion +Z cannot cheat by defining its own average
    flipped = [_site(14, 0.0, angle_deg=180.0), _site(16, 12.0, angle_deg=180.0)]
    out_rev = check_common_insertion_path(
        flipped,
        insertion_pose_lps=np.eye(4),
        catalog_review=_review(flipped),
        kit=_KIT,
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.2,
    )
    assert not out_rev.compatible
    assert "R14:reversed_axis" in out_rev.violations and "R16:reversed_axis" in out_rev.violations

    # Lip-only sleeve collision (implant bodies far apart, main sleeve cylinders clear, only 8mm lip overlaps)
    lip = LipSpec(8.5, 1.0)
    lip_sites = [_site(24, 0.0, lip=lip), _site(25, 8.2, lip=lip)]
    lip_out = check_common_insertion_path(
        lip_sites,
        insertion_pose_lps=np.eye(4),
        catalog_review=_review(lip_sites),
        kit=_KIT,
        min_surface_distance_mm=2.0,
        max_axis_angle_deg=15.0,
        min_sleeve_gap_mm=0.0,
    )
    assert not lip_out.compatible
    assert lip_out.pairs[0].implant.passed
    assert lip_out.pairs[0].sleeve.overlap
    assert "sleeve_collision" in lip_out.pairs[0].violations


@pytest.mark.parametrize(
    "bad_pose",
    [
        np.diag([-1.0, 1.0, 1.0, 1.0]),  # det == -1 reflection
        np.diag([2.0, 1.0, 1.0, 1.0]),   # scaling (det != 1)
        np.array([[1, 0, 0, np.nan], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float),
        np.array([[1, 0, 0, np.inf], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float),
    ],
)
def test_fail_closed_bad_poses_missing_kit_and_nan_inf(bad_pose):
    sites = [_site(14, 0.0), _site(16, 12.0)]
    rev = _review(sites)
    with pytest.raises(frames.FrameError):
        check_common_insertion_path(
            sites,
            insertion_pose_lps=bad_pose,
            catalog_review=rev,
            kit=_KIT,
            min_surface_distance_mm=2.0,
            max_axis_angle_deg=15.0,
            min_sleeve_gap_mm=0.2,
        )

    # Missing kit / incompatible ref / missing drill length / too short drill
    for bad_kit in (
        None,
        replace(_KIT, available_drill_lengths_mm=None),
        replace(_KIT, available_drill_lengths_mm=(17.0,)),
        replace(_KIT, compatible_implant_refs=("OTHER",)),
    ):
        with pytest.raises((MultiImplantError, GuideError)):
            check_common_insertion_path(
                sites,
                insertion_pose_lps=np.eye(4),
                catalog_review=rev,
                kit=bad_kit,
                min_surface_distance_mm=2.0,
                max_axis_angle_deg=15.0,
                min_sleeve_gap_mm=0.2,
            )

    # NaN / Inf thresholds & limits
    for bad_val in (np.nan, np.inf, -np.inf, -0.1, True):
        with pytest.raises(MultiImplantError):
            check_common_insertion_path(
                sites,
                insertion_pose_lps=np.eye(4),
                catalog_review=rev,
                kit=_KIT,
                min_surface_distance_mm=bad_val,
                max_axis_angle_deg=15.0,
                min_sleeve_gap_mm=0.2,
            )
        with pytest.raises(PlannerError):
            MultiImplantLimits("audit", 2.0, 15.0, 0.2, 1.0, 1.0, 1.0, bad_val)


# ---------------------------------------------------------------------------
# 2. Sinus phantom separation & fail-closed UNKNOWN when sinus mask missing
# ---------------------------------------------------------------------------


def test_sinus_phantom_measured_vs_unknown_when_missing_or_empty_or_truncated():
    # Upper WITH valid sinus mask -> measures sinus_mm accurately
    args_ok = _make_planner_inputs(upper=True, with_sinus=True, with_canal=False)
    out_ok = evaluate_multi_implant_plan(**args_ok)
    assert isinstance(out_ok, MultiImplantAssessment)
    assert out_ok.status == "ESTIMATED" and out_ok.requires_doctor_confirmation is True
    assert not out_ok.blocked and out_ok.bridge is not None
    for site, clr in zip(args_ok["sites"], out_ok.clearances):
        imp = Implant(site.plan.platform_lps, site.plan.apex_lps, 4.0)
        bound = conservative_clearance_bound_mm(imp, (1.0, 1.0, 1.0)) + _LIMITS.error_budget_mm
        assert clr.sinus_mm == pytest.approx(12.0 - bound, abs=0.002)
        assert clr.canal_mm is None  # upper jaw does not invent canal

    # Upper WITHOUT sinus mask -> NEVER invents sinus; stays None + sinus_unknown + blocked
    args_no_sinus = _make_planner_inputs(upper=True, with_sinus=False, with_canal=False)
    out_missing = evaluate_multi_implant_plan(**args_no_sinus)
    assert out_missing.blocked
    assert all(c.sinus_mm is None and "sinus_unknown" in c.violations for c in out_missing.clearances)

    # Upper WITH all-False empty sinus mask -> stays None + sinus_unknown + blocked
    args_empty_sinus = _make_planner_inputs(upper=True, with_sinus=False, with_canal=False)
    empty_sinus = LabelMap(np.zeros_like(args_empty_sinus["masks"].bone.data), args_empty_sinus["volume"].affine)
    args_empty_sinus["masks"] = replace(args_empty_sinus["masks"], maxillary_sinus=empty_sinus)
    out_empty = evaluate_multi_implant_plan(**args_empty_sinus)
    assert out_empty.blocked
    assert all(c.sinus_mm is None and "sinus_unknown" in c.violations for c in out_empty.clearances)

    # Upper WITH FOV-truncated sinus mask -> stays None + sinus_unknown + blocked
    args_trunc = _make_planner_inputs(upper=True, with_sinus=True, with_canal=False)
    sinus_arr = args_trunc["masks"].maxillary_sinus.data.copy()
    sinus_arr[0, 39, 20] = True
    args_trunc["masks"] = replace(
        args_trunc["masks"],
        maxillary_sinus=LabelMap(sinus_arr, args_trunc["volume"].affine),
    )
    out_trunc = evaluate_multi_implant_plan(**args_trunc)
    assert out_trunc.blocked
    assert all(c.sinus_mm is None and "sinus_unknown" in c.violations for c in out_trunc.clearances)

    # Lower WITHOUT sinus mask -> allowed when canal & bone are safe; lower WITHOUT canal -> blocked
    args_lower = _make_planner_inputs(upper=False, with_sinus=False, with_canal=True)
    out_lower = evaluate_multi_implant_plan(**args_lower)
    assert not out_lower.blocked
    assert all(c.sinus_mm is None and c.canal_mm is not None for c in out_lower.clearances)

    args_lower_no_canal = _make_planner_inputs(upper=False, with_sinus=False, with_canal=False)
    out_lower_blk = evaluate_multi_implant_plan(**args_lower_no_canal)
    assert out_lower_blk.blocked
    assert all(c.canal_mm is None and "canal_unknown" in c.violations for c in out_lower_blk.clearances)


# ---------------------------------------------------------------------------
# 3. Bridge validation: collision_settings, Ti-base, penetration, SO(3), topology
# ---------------------------------------------------------------------------


def test_bridge_requires_collision_settings_and_tibase_params():
    pose = np.eye(4)
    design, settings = _make_bridge(pose)

    for bad_settings in (
        None,
        replace(settings, crown=None),
        replace(settings, tibase=None),
        replace(settings, tibase=replace(settings.tibase, backend="mesh")),
        replace(settings, tibase=replace(settings.tibase, backend="vtk_boolean")),
        replace(settings, min_gingival_gap_mm=-0.01),
        replace(settings, min_occlusal_gap_mm=np.nan),
        replace(settings, min_proximal_gap_mm=np.inf),
        replace(settings, tibase=replace(settings.tibase, gap_mm=0.95)),  # leaves < min_thickness wall
    ):
        with pytest.raises((BridgeError, CrownError, CrownTiBaseError)):
            build_bridge(design, insertion_pose_lps=pose, collision_settings=bad_settings)

    with pytest.raises(BridgeError, match="SDF"):
        build_bridge(
            design,
            insertion_pose_lps=pose,
            collision_settings=replace(settings, tibase=replace(settings.tibase, backend="vtk_boolean")),
        )

    # Unconfirmed support & stale crown pose miss
    with pytest.raises(BridgeError, match="confirmed"):
        build_bridge(
            replace(design, units=[replace(design.units[0], confirmed=False), *design.units[1:]]),
            insertion_pose_lps=pose,
            collision_settings=settings,
        )

    # Planner also rejects missing collision_settings and stale crown after implant shift
    args = _make_planner_inputs(upper=True, with_sinus=True, with_canal=False)
    with pytest.raises(PlannerError):
        evaluate_multi_implant_plan(**(args | {"collision_settings": None}))
    with pytest.raises((BridgeError, CrownError)):
        evaluate_multi_implant_plan(**(args | {"collision_settings": replace(settings, tibase=None)}))
    shifted_sites = [args["sites"][0], _site(16, 10.5)]
    with pytest.raises(PlannerError, match="misses the confirmed support"):
        evaluate_multi_implant_plan(**(args | {"sites": shifted_sites}))


@pytest.mark.parametrize("target", ["gingival", "opposing", "adjacent", "support_crown"])
def test_bridge_rejects_penetration_into_gingiva_opposing_adjacent_and_old_crown(target):
    pose = np.eye(4)
    design, settings = _make_bridge(pose)
    # Closed obstacle penetrating the pontic / connector zone
    obstacle = box((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))

    if target == "gingival":
        with pytest.raises(BridgeError, match="gingival collision"):
            build_bridge(replace(design, gingival_mesh=obstacle), insertion_pose_lps=pose, collision_settings=settings)
    elif target == "opposing":
        with pytest.raises(BridgeError, match="occlusal collision"):
            build_bridge(replace(design, opposing_mesh=obstacle), insertion_pose_lps=pose, collision_settings=settings)
    elif target == "adjacent":
        with pytest.raises(BridgeError, match="proximal collision"):
            build_bridge(
                replace(design, adjacent_meshes=[obstacle]),
                insertion_pose_lps=pose,
                collision_settings=settings,
            )
    else:
        # Confirmed old crown placed colliding into opposing mesh is rejected without mutating crown
        orig_v = design.units[0].crown_mesh[0].copy()
        v_opp, f_opp = box((-7.0, -1.0, -1.0), (-5.0, 1.0, 1.0))
        with pytest.raises(BridgeError, match="occlusal collision"):
            build_bridge(
                replace(design, opposing_mesh=(v_opp, f_opp)),
                insertion_pose_lps=pose,
                collision_settings=settings,
            )
        assert np.array_equal(orig_v, design.units[0].crown_mesh[0])


def test_bridge_topology_connector_section_and_so3_equivariance():
    ref_local = None
    ref_connectors = None
    poses = [
        _rigid_pose(0, (0.0, 0.0, 0.0)),
        _rigid_pose(7, (42.5, -19.25, 113.0)),
        _rigid_pose(99, (-85.0, 64.0, -27.5)),
    ]
    for pose in poses:
        design, settings = _make_bridge(pose, width=2.2, height=2.6)
        orig_v = design.units[0].crown_mesh[0].copy()
        out = build_bridge(design, insertion_pose_lps=pose, collision_settings=settings)
        assert isinstance(out, BridgeResult)
        assert out.status == "ESTIMATED"
        assert out.requires_doctor_confirmation is True
        assert out.frame == "CBCT_LPS"
        assert np.array_equal(orig_v, design.units[0].crown_mesh[0])

        report = mesh_topology_report(out.vertices_lps, out.faces)
        assert report.is_closed_manifold
        assert out.n_components == report.n_components == 1
        assert out.euler_characteristic == report.euler_characteristic == 2
        assert out.self_intersections == 0
        assert self_intersections(out.vertices_lps, out.faces)[0] == 0

        assert len(out.connectors) == 2
        expected_area = np.pi * (2.2 / 2.0) * (2.6 / 2.0)
        for c in out.connectors:
            assert c.section_count >= 1
            assert c.area_mm2 == pytest.approx(expected_area, rel=0.05)
            assert c.min_width_mm == pytest.approx(2.2, abs=0.05)
            assert c.min_height_mm == pytest.approx(2.6, abs=0.05)

        local_v = frames.apply(frames.inverse_rigid(pose), out.vertices_lps)
        if ref_local is None:
            ref_local = local_v
            ref_connectors = out.connectors
        else:
            assert local_v.shape == ref_local.shape
            assert cKDTree(ref_local).query(local_v)[0].max() < 1e-8
            assert cKDTree(local_v).query(ref_local)[0].max() < 1e-8
            for c_cur, c_ref in zip(out.connectors, ref_connectors):
                assert c_cur.area_mm2 == pytest.approx(c_ref.area_mm2, abs=1e-8)
                assert c_cur.min_width_mm == pytest.approx(c_ref.min_width_mm, abs=1e-8)
                assert c_cur.min_height_mm == pytest.approx(c_ref.min_height_mm, abs=1e-8)

    # Reflected pose det <= 0 must be rejected
    reflected = np.diag([-1.0, 1.0, 1.0, 1.0])
    d0, s0 = _make_bridge(np.eye(4))
    with pytest.raises(frames.FrameError):
        build_bridge(d0, insertion_pose_lps=reflected, collision_settings=s0)
