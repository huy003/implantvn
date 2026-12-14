"""Synthetic V2-21 unit probes. All dimensions and kit identifiers are fixtures."""
from __future__ import annotations

from dataclasses import replace
from itertools import combinations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn import frames
from ivn.bridge import BridgeCollisionSettings, BridgeDesign, BridgeError, BridgeSupport, build_bridge
from ivn.catalog import CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve
from ivn.crown import CollisionSettings, CrownError, VirtualCrownSpec
from ivn.crown_tibase import load_crown_tibase_params
from ivn.decision.model import ImplantPlan
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import Implant, conservative_clearance_bound_mm
from ivn.geom.grid import GeometryError, LabelMap
from ivn.guide import DrillKitSpec, GuideError, LipSpec, SleeveSpec
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.multi_implant import ImplantSite, MultiImplantError, check_common_insertion_path
from ivn.planner import AnatomyMasks, MultiImplantLimits, PlannerError, evaluate_multi_implant_plan
from tests.test_crown_eval import box, config


HP = HandpiecePreset("H", "K", 18, 23, "synthetic")
KIT = DrillKitSpec(.5, (18., 25.), "K", ("I",), HP)
LIMITS = MultiImplantLimits("synthetic", 2., 15., .2, 1., 1., 1., .2)


def _pose(seed):
    p = np.eye(4)
    if seed:
        p[:3, :3] = Rotation.random(random_state=seed).as_matrix()
        p[:3, 3] = [31., -45., 89.]
    frames.assert_rigid(p)
    return p


def _site(fdi, x, angle=0., *, pose=None, lip=None):
    p = np.eye(4) if pose is None else pose
    axis = p[:3, :3] @ Rotation.from_euler("y", angle, degrees=True).apply([0, 0, 1])
    platform = frames.apply(p, [x, 0., 4.])[0]
    plan = ImplantPlan("standard", 4., 10., platform, axis, "none", catalog_ref="I")
    return ImplantSite(fdi, plan, SleeveSpec(3., 6., 4., 3., lip), 8.)


def _review(sites):
    sleeves = tuple(ReviewedSleeve("S", (3., 6., 4., 3.), None if s.sleeve.lip is None
                                   else (s.sleeve.lip.diameter_mm, s.sleeve.lip.height_mm)) for s in sites)
    return CatalogReview("1", (), (ReviewedImplant("I", 4., 4., 10.),)*len(sites), sleeves, "K", HP)


def _path(sites, **kwargs):
    options = dict(insertion_pose_lps=np.eye(4), kit=KIT, catalog_review=_review(sites),
                   min_surface_distance_mm=2., max_axis_angle_deg=15., min_sleeve_gap_mm=.2)
    return check_common_insertion_path(sites, **(options | kwargs))


@pytest.mark.parametrize("n", range(2, 7))
def test_all_pairs_centers_surfaces_sleeves_and_path(n):
    sites = [_site(11+i, 8*i) for i in range(n)]
    path = _path(sites)
    assert path.compatible and path.status == "ESTIMATED" and path.requires_doctor_confirmation
    assert len(path.pairs) == n*(n-1)//2
    assert path.min_center_distance_mm == 8 and path.min_surface_distance_mm == 4
    for pair, (i, j) in zip(path.pairs, combinations(range(n), 2)):
        assert pair.platform_distance_mm == pair.center_distance_mm == 8*(j-i)
        assert pair.implant.surface_distance_mm == 8*(j-i)-4
        assert pair.sleeve.distance_mm == 8*(j-i)-6
    assert all(d.selected_drill_length_mm == 18 and d.total_mm == 17.5 for d in path.drill_depths)


@pytest.mark.parametrize("seed", [0, 12, 28, 47])
def test_converging_tips_and_divergence(seed):
    p = _pose(seed)
    sites = [_site(45, -8, 10, pose=p), _site(47, 8, -10, pose=p)]
    path = _path(sites, insertion_pose_lps=p)
    pair = path.pairs[0]
    assert not path.compatible and "angle_exceeded" in pair.violations
    assert "R45:abutment_limit" in path.violations
    assert path.deviations_deg == pytest.approx((10., 10.))
    assert pair.implant.axis_angle_deg == pytest.approx(20)
    expected = 16 - 20*np.sin(np.deg2rad(10))
    assert pair.center_distance_mm == pytest.approx(expected)
    assert pair.implant.surface_distance_mm == pytest.approx(expected - 4*np.cos(np.deg2rad(10)))


def test_reversed_outlier_and_lip_only_contact():
    path = _path([_site(41+i, i*8, 180 if i == 3 else 0) for i in range(4)])
    assert not path.compatible and "R44:reversed_axis" in path.violations
    assert path.pairs[-1].implant.axis_angle_deg == pytest.approx(180)
    lip = LipSpec(8., 1.)
    sites = [_site(11, 0, lip=lip), _site(12, 8, lip=lip)]
    pair = _path(sites, min_sleeve_gap_mm=0).pairs[0]
    assert pair.implant.passed and pair.sleeve.overlap and "sleeve_collision" in pair.violations
    assert not _path([_site(11, 0), _site(12, 6.199999)]).compatible
    assert _path([_site(11, 0), _site(12, 6.200001)]).compatible


@pytest.mark.parametrize("ids", [(14,), (14, 14), (14, 44), tuple(range(11, 18))])
def test_invalid_arch(ids):
    with pytest.raises(MultiImplantError):
        _path([_site(fdi, i*8) for i, fdi in enumerate(ids)])


@pytest.mark.parametrize("kit", [None, replace(KIT, available_drill_lengths_mm=None),
                                 replace(KIT, available_drill_lengths_mm=(17.4999999999,)),
                                 replace(KIT, compatible_implant_refs=("other",))])
def test_no_kit_or_no_exact_length(kit):
    with pytest.raises((MultiImplantError, GuideError)):
        _path([_site(14, 0), _site(16, 12)], kit=kit)


def _design(p, *, multiple=False):
    def placed(low, high):
        v, f = box(low, high)
        return frames.apply(p, v), f

    def support(x, fdi):
        mesh = placed((x-2, -2, -2), (x+2, 2, 2))
        return BridgeSupport(fdi, frames.apply(p, [x, 0, 0])[0], mesh, mesh[0][4:], True)

    def pontic(x, fdi):
        return VirtualCrownSpec(fdi, tuple(frames.apply(p, [x, 0, 0])[0]), tuple(p[:3, 2]),
                                4., 4., 4., tuple(p[:3, 1]))

    units = [support(-6, 14), pontic(0, 15), support(6, 16)]
    if multiple:
        units.extend([pontic(12, 17), support(18, 18)])
    samples = np.array([u.center_lps for u in units if isinstance(u, BridgeSupport)])
    design = BridgeDesign(units, 2., 2.4, placed((-9, -4, 3), (21, 4, 4)),
                          placed((-9, -4, -4), (21, 4, -3)), [placed((-10, -2, -2), (-9, 2, 2))])
    settings = BridgeCollisionSettings(
        CollisionSettings(-p[:3, 2], samples, config(), mesiodistal_lps=p[:3, 0]),
        replace(load_crown_tibase_params(gap_mm=.1, min_thickness_mm=1.2), spacing_mm=.4),
        .2, .2, .2)
    return design, settings


@pytest.mark.parametrize("seed", [0, 17, 48])
def test_multi_span_measured_after_union_and_rigid_pose(seed):
    p = _pose(seed)
    design, settings = _design(p, multiple=True)
    original = design.units[0].crown_mesh[0].copy()
    out = build_bridge(design, collision_settings=settings, insertion_pose_lps=p)
    assert out.status == "ESTIMATED" and out.requires_doctor_confirmation and out.frame == "CBCT_LPS"
    assert np.array_equal(original, design.units[0].crown_mesh[0])
    report = mesh_topology_report(out.vertices_lps, out.faces)
    assert report.is_closed_manifold and report.n_components == 1 and report.euler_characteristic == 2
    assert self_intersections(out.vertices_lps, out.faces)[0] == 0
    assert (out.gingival_gap_mm, out.occlusal_gap_mm, *out.proximal_gaps_mm) == pytest.approx((1, 1, 1), abs=2e-6)
    assert len(out.connectors) == 4
    for link in out.connectors:
        assert link.area_mm2 == pytest.approx(np.pi*1.2, rel=.04)
        assert link.min_width_mm == pytest.approx(2., abs=.03)
        assert link.min_height_mm == pytest.approx(2.4, abs=.03)


@pytest.mark.parametrize("label", ["gingival", "occlusal", "proximal"])
def test_final_connector_only_collision_and_gap_limit(label):
    design, settings = _design(np.eye(4))
    # The small closed obstacle lies entirely inside the connector, away from both units.
    obstacle = box((2.8, -.1, -.1), (3.2, .1, .1))
    change = {"gingival": dict(gingival_mesh=obstacle), "occlusal": dict(opposing_mesh=obstacle),
              "proximal": dict(adjacent_meshes=[obstacle])}
    with pytest.raises(BridgeError, match=label):
        build_bridge(replace(design, **change[label]), collision_settings=settings, insertion_pose_lps=np.eye(4))
    with pytest.raises(BridgeError, match=label):
        build_bridge(design, insertion_pose_lps=np.eye(4),
                     collision_settings=replace(settings, **{f"min_{label}_gap_mm": 1.0001}))


def test_reject_incomplete_inputs_and_unconfirmed_support():
    d, settings = _design(np.eye(4))
    reflected = np.diag([-1., 1., 1., 1.])
    with pytest.raises(frames.FrameError):
        build_bridge(d, insertion_pose_lps=reflected, collision_settings=settings)
    with pytest.raises(frames.FrameError):
        _path([_site(14, 0), _site(16, 12)], insertion_pose_lps=reflected)
    for units in ([replace(d.units[0], confirmed=False), *d.units[1:]],
                  [d.units[0], replace(d.units[1], site_fdi=45), d.units[2]]):
        with pytest.raises(BridgeError):
            build_bridge(replace(d, units=units), insertion_pose_lps=np.eye(4), collision_settings=settings)
    for bad in (None, replace(settings, min_proximal_gap_mm=np.nan),
                replace(settings, min_gingival_gap_mm=np.inf), replace(settings, crown=None)):
        with pytest.raises(CrownError):
            build_bridge(d, insertion_pose_lps=np.eye(4), collision_settings=bad)
    for val in (np.nan, np.inf, None):
        with pytest.raises(MultiImplantError):
            _path([_site(14, 0), _site(16, 12)], max_axis_angle_deg=val)
    with pytest.raises(BridgeError, match="cement"):
        build_bridge(d, insertion_pose_lps=np.eye(4),
                     collision_settings=replace(settings, tibase=replace(settings.tibase, gap_mm=1.)))


def _planner_args():
    aff = np.eye(4)
    aff[:3, 3] = [-25., -25., -20.]
    vol = Volume(np.zeros((51,)*3, np.float32), aff, (1.,)*3, "synthetic")
    k, j, i = np.indices(vol.data.shape)
    bone = abs(j-25) < 10
    canal = j == 13
    sinus = (j == 39) & (i > 0) & (i < 50) & (k > 0) & (k < 50)
    masks = AnatomyMasks(*(LabelMap(a, aff) for a in (bone, canal, sinus)))
    design, settings = _design(np.eye(4))
    sites = [_site(14, -6), _site(16, 6)]
    return dict(sites=sites, kit=KIT, catalog_review=_review(sites), insertion_pose_lps=np.eye(4),
                volume=vol, masks=masks, limits=LIMITS, bridge_design=design, collision_settings=settings)


def test_planner_edt_and_collision_settings_reach_bridge():
    args = _planner_args()
    out = evaluate_multi_implant_plan(**args)
    assert not out.blocked and out.requires_doctor_confirmation
    for site, c in zip(args["sites"], out.clearances):
        imp = Implant(site.plan.platform_lps, site.plan.apex_lps, 4.)
        bound = conservative_clearance_bound_mm(imp, (1.,)*3) + LIMITS.error_budget_mm
        assert (c.canal_mm, c.sinus_mm, c.bone_wall_mm) == pytest.approx(np.array([10., 12., 8.])-bound, abs=.002)
    with pytest.raises(BridgeError, match="gingival"):
        evaluate_multi_implant_plan(**(args | {"collision_settings": replace(args["collision_settings"],
                                                                             min_gingival_gap_mm=2.)}))
    with pytest.raises(PlannerError):
        evaluate_multi_implant_plan(**(args | {"collision_settings": None}))


def test_missing_mask_is_unknown_mismatched_mask_rejected_and_sleeves_block():
    args = _planner_args()
    args["masks"] = replace(args["masks"], maxillary_sinus=None)
    review = evaluate_multi_implant_plan(**args)
    assert review.blocked and review.bridge is not None
    assert all(c.sinus_mm is None and "sinus_unknown" in c.violations for c in review.clearances)
    args["sites"][1] = _site(16, -.5)
    conflict = evaluate_multi_implant_plan(**args)
    assert conflict.blocked and conflict.bridge is None and "sleeve_collision" in conflict.path.pairs[0].violations
    args["masks"] = replace(args["masks"], bone=LabelMap(args["masks"].bone.data, np.eye(4)))
    with pytest.raises(GeometryError):
        evaluate_multi_implant_plan(**args)


def test_section_ignores_second_loop_of_curved_arch():
    from ivn.bridge import _section

    v, f = box((-5, -1, -1), (5, 1, 1))
    # Plane cuts two disjoint arms of the arch. A summed area or common
    # bounding box would incorrectly report 8 mm² and 10 mm width.
    both = np.vstack((v, v + [0., 8., 0.]))
    faces = np.vstack((f, f + len(v)))
    assert _section(both, faces, 0.) == pytest.approx((4., 2., 2.))
    with pytest.raises(BridgeError):
        _section(both + [0., 3., 0.], faces, 0.)


def test_stale_crown_after_implant_move():
    args = _planner_args()
    args["sites"][1] = _site(16, 10.)
    with pytest.raises(PlannerError, match="misses the confirmed support"):
        evaluate_multi_implant_plan(**args)


@pytest.mark.parametrize("stop, reason", [(35, "bone_wall_unknown"), (34, "outside_fov")])
def test_cropped_volume_cannot_certify_a_distant_boundary(stop, reason):
    args = _planner_args()
    vol = args["volume"]
    args["volume"] = replace(vol, data=vol.data[:, :, :stop])
    masks = args["masks"]
    args["masks"] = AnatomyMasks(*(LabelMap(m.data[:, :, :stop], vol.affine)
                                   for m in (masks.bone, masks.mandibular_canal, masks.maxillary_sinus)))
    out = evaluate_multi_implant_plan(**args)
    assert out.blocked and out.clearances[1].bone_wall_mm is None
    assert reason in out.clearances[1].violations


def test_sinus_truncation_and_bone_defect_inside_solid():
    args = _planner_args()
    masks = args["masks"]
    sinus = masks.maxillary_sinus.data.copy()
    sinus[0, 39, 20] = True
    bone = masks.bone.data.copy()
    bone[29, 25, 19] = False
    args["masks"] = replace(masks, maxillary_sinus=LabelMap(sinus, masks.bone.affine),
                            bone=LabelMap(bone, masks.bone.affine))
    out = evaluate_multi_implant_plan(**args)
    assert out.blocked and out.clearances[0].sinus_mm is None
    assert "bone_wall_clearance" in out.clearances[0].violations
    assert out.clearances[1].bone_wall_mm > LIMITS.min_bone_wall_mm


def test_no_rim_relaxation_after_remesh_or_unsigned_context():
    design, s = _design(np.eye(4))
    strict = replace(s, crown=replace(s.crown, config=config(max_margin_gap_mm=.01)))
    with pytest.raises(BridgeError, match="Bridge margin"):
        build_bridge(design, insertion_pose_lps=np.eye(4), collision_settings=strict)
    v, f = design.gingival_mesh
    with pytest.raises(CrownError, match="gingival"):
        build_bridge(replace(design, gingival_mesh=(v, f[1:])), insertion_pose_lps=np.eye(4),
                     collision_settings=s)


def test_asymmetric_pontic_without_explicit_transverse_axis_rotates_with_arch():
    from scipy.spatial import cKDTree

    for seed in (0, 21, 24):
        pose = _pose(seed)
        design, settings = _design(pose)
        left, middle, right = design.units
        middle = replace(middle, buccolingual_dir_lps=None, buccolingual_mm=5.)
        out = build_bridge(replace(design, units=(left, middle, right)), insertion_pose_lps=pose,
                           collision_settings=settings)
        local = frames.apply(frames.inverse_rigid(pose), out.vertices_lps)
        if not seed:
            reference = local
        else:
            assert local.shape == reference.shape
            assert cKDTree(reference).query(local)[0].max() < 1e-8
            assert cKDTree(local).query(reference)[0].max() < 1e-8
