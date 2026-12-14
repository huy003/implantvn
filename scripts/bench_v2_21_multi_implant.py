"""Local V2-21 PythonSlicer probe on both prebuilt BlueSky demo bundles.

Poses, FDI labels, support confirmations, kit and limits are simulated.
Use the registered IOS cervical region as a gingival proxy and the opposite
CBCT tooth surface as antagonist. The convex closures are bench geometry,
not segmented gingiva. Only aggregate diagnostics are printed.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "slicer" / "ImplantVN"))

import ivn
from ImplantVNLib.logic import real_sample, reg_step
from ivn import frames, guide_pipeline, reg_auto
from ivn.bridge import BridgeCollisionSettings, BridgeDesign, BridgeError, BridgeSupport, build_bridge
from ivn.catalog import HandpiecePreset, review_catalog
from ivn.crown import CollisionSettings, VirtualCrownSpec, generate_virtual_crown
from ivn.crown_eval import CrownEvalConfig
from ivn.crown_tibase import load_crown_tibase_params
from ivn.decision.model import ImplantPlan
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.guide import DrillKitSpec, SleeveSpec
from ivn.mesh_selfint import self_intersections
from ivn.multi_implant import ImplantSite, check_common_insertion_path
from ivn.planner import AnatomyMasks, MultiImplantLimits, evaluate_multi_implant_plan


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _closed_context(points, pose):
    """Close a sampled local patch with outward triangle orientation."""
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = np.einsum("ij,ij->i", np.cross(b-a, c-a), hull.equations[:, :3]) < 0
    faces[flip] = faces[flip, ::-1]
    ids, inverse = np.unique(faces, return_inverse=True)
    return frames.apply(pose, points[ids]), inverse.reshape(-1, 3)


def _scan_context(bundle, jaw):
    preset = reg_step.load_registration_preset()
    teeth, _, _ = reg_step.teeth_target_from_bundle(bundle, preset)
    other = "upper_teeth" if jaw == "lower" else "lower_teeth"
    opposing, _, _ = reg_auto.teeth_surface_from_mask(
        bundle.masks[other], bundle.volume_affine_lps, **preset.auto["surface"])
    idx = reg_step.auto_mesh_index(bundle)
    _require(idx >= 0, "Unknown IOS")
    registration = reg_step.propose_auto_registration(bundle, idx, preset)
    rigid = registration.transform_ios_to_cbct
    _require(registration.status == "ESTIMATED" and rigid is not None, "Unknown IOS registration")
    frames.assert_rigid(rigid)
    ios = frames.apply(rigid, bundle.meshes[idx].vertices_lps)

    # Posterior right arch in CBCT_LPS. FDI positions are simulated relative to
    # the scan, not labels or missing teeth inferred from the actual case.
    right = teeth[teeth[:, 0] < np.quantile(teeth[:, 0], .20)]
    lo, hi = np.quantile(right[:, 1], [.32, .65])
    center = right[(right[:, 1] > lo) & (right[:, 1] < hi)].mean(0)
    axis = -guide_pipeline.occlusal_axis(teeth, jaw)
    x = np.array([0., 1., 0.])
    x -= axis * (x @ axis)
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(axis, x), axis))
    pose[:3, 3] = center
    local = frames.inverse_rigid(pose)
    ios = frames.apply(local, ios)
    opposing = frames.apply(local, opposing)

    def roi(points):
        return points[(abs(points[:, 0]) <= 10) & (abs(points[:, 1]) <= 4)]

    # Simulate removal of the clinical crowns. Use the apical quarter of
    # registered IOS points as a conservative convex cervical closure.
    patch = roi(ios)
    tissue = patch[patch[:, 2] >= np.quantile(patch[:, 2], .75)]
    antagonist = roi(opposing)
    neighbours = [ios[(side*ios[:, 0] > 11) & (side*ios[:, 0] < 16) & (abs(ios[:, 1]) < 5)]
                  for side in (-1, 1)]
    neighbours = [_closed_context(points, pose) for points in neighbours if len(points) >= 4]
    _require(neighbours, "No proximal context")
    return pose, tissue, antagonist, neighbours


def _kit():
    handpiece = HandpiecePreset("sim-handpiece", "sim-kit", 18, 31, "V2-21 simulation")
    kit = DrillKitSpec(.5, (20, 25), handpiece.kit_ref, ("sim-I",), handpiece)
    implant = dict(component="implant", catalog_ref="sim-I", diameter_mm=4., apex_diameter_mm=3.5, length_mm=10.)
    sleeve = dict(component="sleeve", catalog_ref="sim-S", inner_diameter_mm=3., outer_diameter_mm=6.,
                  height_mm=4., offset_mm=4.)
    saved = dict(schema_version=11, units="mm", catalog_version="simulation", components=[implant, sleeve]*2,
                 kit_ref=kit.kit_ref, handpiece=asdict(handpiece))
    catalog = dict(units="mm", catalog_version="simulation", items=[dict(implant, ref="sim-I")],
                   components=[dict(sleeve, ref="sim-S")])
    return kit, review_catalog(saved, catalog)


def _run(key):
    _require((real_sample.real_bundle_dir(key) / "manifest.json").is_file(), "Missing demo bundle")
    bundle = real_sample.get_real_bundle(key)
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    _require(key == "real_" + jaw, "Jaw mismatch")
    pose, tissue, antagonist, neighbours = _scan_context(bundle, jaw)
    start = 45 if jaw == "lower" else 14
    axis, lateral = pose[:3, 2], pose[:3, 0]
    crest, bite = tissue[:, 2].min(), antagonist[:, 2].max()
    height = .65*(crest-bite)
    units, sites, samples = [], [], []
    for i, x in enumerate((-7., 0., 7.)):
        center = frames.apply(pose, (x, 0, (crest+bite)/2))[0]
        spec = VirtualCrownSpec(start+i, tuple(center), tuple(axis), 6., 5.5, height, tuple(pose[:3, 1]))
        if i == 1:
            units.append(spec)
            continue
        v, f = generate_virtual_crown(spec)
        # Four mid-edge reference samples from the support's cervical plane.
        rim = v[np.isclose((v-center) @ axis, height/2, atol=1e-9, rtol=0)]
        directions = np.column_stack((pose[:, :2], -pose[:, :2]))[:3]
        margin = rim[np.argmax((rim-center) @ directions, axis=0)]
        units.append(BridgeSupport(start+i, center, (v, f), margin, confirmed=True))
        samples.extend(center + np.array([lateral, -lateral, axis, -axis]))
        tilt = np.deg2rad(3 if i == 0 else -3)
        plan = ImplantPlan("simulation", 4., 10., frames.apply(pose, (x, 0., crest+1))[0],
                           np.cos(tilt)*axis + np.sin(tilt)*lateral, "none", catalog_ref="sim-I")
        sites.append(ImplantSite(start+i, plan, SleeveSpec(3., 6., 4., 4.), 8.))
    design = BridgeDesign(units, 3., 3.5, _closed_context(tissue, pose),
                          _closed_context(antagonist, pose), neighbours)
    config = CrownEvalConfig((0., .25), (0., .25), .6, .25, 3, 0., .35, .7, 512)
    params = replace(load_crown_tibase_params(gap_mm=.08, min_thickness_mm=1.05), spacing_mm=.35)
    settings = BridgeCollisionSettings(CollisionSettings(-axis, samples, config, mesiodistal_lps=lateral),
                                       params, .1, .1, .1)
    kit, review = _kit()
    aff = bundle.volume_affine_lps
    volume = Volume(bundle.volume_data, aff, tuple(np.linalg.norm(aff[:3, :3], axis=0)), "BlueSky-demo")
    bone = "mandible" if jaw == "lower" else "maxilla_skull"
    masks = AnatomyMasks(LabelMap(bundle.masks[bone], aff),
                         mandibular_canal=LabelMap(bundle.masks["mandibular_canal"], aff) if jaw == "lower" else None)
    limits = MultiImplantLimits("V2-21 simulation", 2., 15., .2, 1., 1., 1., .2)
    result = evaluate_multi_implant_plan(sites, catalog_review=review, kit=kit, insertion_pose_lps=pose,
                                         volume=volume, masks=masks, limits=limits,
                                         bridge_design=design, collision_settings=settings)
    bridge, path = result.bridge, result.path
    _require(path.compatible and bridge is not None, "Missing bridge")
    pair = path.pairs[0]
    _require(abs(pair.implant.axis_angle_deg - 6.) < 1e-8 and not pair.sleeve.overlap, "Bad pair metrics")
    _require(bridge.n_components == 1 and bridge.euler_characteristic == 2 and bridge.self_intersections == 0
             and self_intersections(bridge.vertices_lps, bridge.faces)[0] == 0, "Bridge topology")
    _require(bridge.requires_doctor_confirmation and bridge.status == "ESTIMATED", "Lost research label")
    _require(all(c.bone_wall_mm is not None for c in result.clearances), "Missing bone measurement")
    if jaw == "lower":
        _require(all(c.canal_mm is not None for c in result.clearances), "Missing canal measurement")
    else:
        _require(result.blocked and all(c.sinus_mm is None for c in result.clearances), "Missing sinus passed")

    # Move the second implant to a lip-free, sleeve-only collision.
    first = sites[0].plan
    shifted = replace(first, platform_lps=np.asarray(first.platform_lps) + 5.*lateral)
    bad = check_common_insertion_path([sites[0], replace(sites[1], plan=shifted)], insertion_pose_lps=pose,
                                      catalog_review=review, kit=kit, min_surface_distance_mm=0.,
                                      min_sleeve_gap_mm=0., max_axis_angle_deg=15.)
    _require(not bad.compatible and bad.pairs[0].implant.passed and bad.pairs[0].sleeve.overlap,
             "Sleeve collision was missed")

    # Translate an actual antagonist vertex into the pontic for the negative control.
    v, f = design.opposing_mesh
    shift = np.eye(4)
    shift[:3, 3] = units[1].center_lps - v[np.argmax(v @ axis)]
    frames.assert_rigid(shift)
    try:
        build_bridge(replace(design, opposing_mesh=(frames.apply(shift, v), f)),
                     insertion_pose_lps=pose, collision_settings=settings)
    except BridgeError as exc:
        if "occlusal collision" not in str(exc):
            raise
    else:
        raise RuntimeError("Occlusal collision was missed")
    print(json.dumps(dict(case=key, status=result.status, fdi=[s.site_fdi for s in sites],
                          blocked=result.blocked, anatomy=[asdict(c) for c in result.clearances],
                          platform_mm=pair.platform_distance_mm, center_mm=pair.center_distance_mm,
                          surface_mm=pair.implant.surface_distance_mm, angle_deg=pair.implant.axis_angle_deg,
                          path_deg=path.deviations_deg, sleeve_mm=pair.sleeve.distance_mm,
                          faces=len(bridge.faces), components=bridge.n_components, euler=bridge.euler_characteristic,
                          intersections=bridge.self_intersections, sections=[asdict(c) for c in bridge.connectors],
                          gingival_mm=bridge.gingival_gap_mm, occlusal_mm=bridge.occlusal_gap_mm,
                          proximal_mm=bridge.proximal_gaps_mm, margin_mm=bridge.max_margin_gap_mm,
                          sleeve_collision_blocked=True, antagonist_collision_blocked=True),
                     ensure_ascii=False, allow_nan=False), flush=True)


if __name__ == "__main__":
    print(sys.version, ivn.__file__, flush=True)
    _require(Path(ivn.__file__).resolve().parents[1] == ROOT, "Wrong ivn checkout")
    _require(os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"), "Set IMPLANTVN_DEMO_BUNDLE_DIR")
    for case in ("real_lower", "real_upper"):
        _run(case)
