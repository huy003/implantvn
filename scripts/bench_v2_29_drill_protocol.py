"""PythonSlicer --real or Slicer --additional-module-paths slicer/ImplantVN --python-script <this file>.

The two local BlueSky demo segmentations supply the arch, gap, bone crest
and orientation. The kit is an explicit engineering fixture only. No export.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import os
from pathlib import Path
import sys
import traceback

import numpy as np

GUI = "slicer" in sys.modules and hasattr(sys.modules["slicer"], "mrmlScene")
if GUI:
    import slicer

    ROOT = Path(slicer.modules.implantvn.path).resolve().parents[2]
else:
    ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "slicer" / "ImplantVN")]

import ivn
from ImplantVNLib.logic import real_sample, reg_step
from ivn import frames, guide_pipeline as guide
from ivn.catalog import HandpiecePreset, review_catalog
from ivn.decision.model import ImplantPlan
from ivn.drill_protocol import (
    DrillSpec, DrillStopSpec, ProtocolKitSpec, build_drill_stop_mesh, build_drilling_sequence,
)
from ivn.guide import GuideError, SleeveSpec, place_sleeve
from ivn.guide_window import load_guide_preset
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_selfint import self_intersections
from ivn.report_data import build_k14_sections


def _simulation(platform, axis):
    """V2-03 synthetic fixture for implant, sleeve, handpiece, tip and working lengths.

    Diameter samples only from https://blueskybio.com/store/biomax-guided-surgical-kit
    (2, 2.5, 3 mm). Roles and pairing are simulated, never a manufacturer protocol.
    """
    plan = ImplantPlan("standard", 4, 10, platform, axis, "none", catalog_ref="sim-I")
    sleeve = SleeveSpec(4.95, 6.95, 4, 3)
    hp = HandpiecePreset("sim-H", "sim-K", 19, 31, "V2-03 synthetic")
    implant = dict(component="implant", catalog_ref=plan.catalog_ref, diameter_mm=4, length_mm=10,
                   apex_diameter_mm=3)
    tube = dict(component="sleeve", catalog_ref="sim-S", **asdict(sleeve))
    saved = dict(schema_version=11, units="mm", catalog_version="simulation", components=[implant, tube],
                 kit_ref=hp.kit_ref, handpiece=asdict(hp))
    catalog = dict(units="mm", catalog_version="simulation", items=[dict(implant, ref="sim-I")],
                   components=[dict(tube, ref="sim-S")])
    defaults = load_guide_preset().value("drill.defaults")
    wall = defaults["drill_stop_min_thickness_mm"]
    bore = sleeve.inner_diameter_mm
    stop = DrillStopSpec(bore, max(sleeve.outer_diameter_mm, bore + 2*wall), wall,
                         defaults["drill_stop_opening_angle_deg"])
    kit = ProtocolKitSpec(
        .5, (18, 26), hp.kit_ref, (plan.catalog_ref,), hp,
        implant_ref=plan.catalog_ref, sleeve_ref="sim-S", catalog_version="simulation",
        source="Mô phỏng V2-03 · Ø mẫu Blue Sky Bio · cữ bsr_observed",
        drills=(DrillSpec("sim-P", "pilot", 2, 18), DrillSpec("sim-T", "twist", 2.5, 26),
                DrillSpec("sim-F", "final", 3, 26)), guidance_type="c_stop", drill_stop=stop,
    )
    return plan, sleeve, kit, review_catalog(saved, catalog)


def _case_inputs(key):
    assert (real_sample.real_bundle_dir(key) / "manifest.json").is_file()
    bundle = real_sample.get_real_bundle(key)
    jaw = "lower" if bundle.pathway == "mandible" else "upper"
    assert key == "real_" + jaw == bundle.case_key
    points, _, _ = reg_step.teeth_target_from_bundle(bundle, reg_step.load_registration_preset())
    params = guide.default_arch_site_params()
    site = guide.find_arch_site(points, params, guide.occlusal_axis(points, jaw))
    bone = bundle.masks["mandible" if jaw == "lower" else "maxilla_skull"]
    crest = guide.bone_crest_height(bone, bundle.volume_affine_lps, site, params.bone_window_mm)
    platform = site.center_lps + crest * site.up_lps
    opening = site.center_lps - points.mean(axis=0)
    return _simulation(platform, -site.up_lps), opening


def _check_widget(inputs, opening, expected, bad_kits):
    from ImplantVNLib.logic.guide_export_step import mesh_from_model_node
    from ImplantVNLib.ui.drill_protocol_panel import DrillProtocolPanel

    panel = DrillProtocolPanel()
    scene = slicer.mrmlScene
    plan, sleeve, _, review = inputs
    try:
        for bad in bad_kits:
            panel.refresh(*inputs, opening_direction_lps=opening)
            slicer.app.processEvents()
            assert panel.table.rowCount == len(expected) and "ESTIMATED" in panel.status.text
            assert "bác sĩ" in panel.status.text
            previous = None
            for row, mesh in enumerate(expected):
                panel.table.setCurrentCell(row, 0)
                slicer.app.processEvents()
                node = panel.preview_node
                assert node is not None and scene.IsNodePresent(node) and not node.GetSaveWithScene()
                assert previous is None or not scene.IsNodePresent(previous)
                vertices, faces = mesh_from_model_node(node)
                np.testing.assert_allclose(vertices, mesh.vertices_lps, rtol=2e-7, atol=1e-6)
                np.testing.assert_array_equal(faces, mesh.faces)
                previous = node
            panel.refresh(plan, sleeve, bad, review, opening_direction_lps=opening)
            assert "BLOCKED" in panel.status.text and panel.table.rowCount == 0
            assert panel.preview_node is None and not scene.IsNodePresent(previous)
    finally:
        panel.dispose()


def _run(key):
    inputs, opening = _case_inputs(key)
    plan, sleeve, kit, review = inputs
    seq = build_drilling_sequence(*inputs)
    case = {"coordinate_frame": "CBCT_LPS",
            "implant": dict(plan.to_dict(), sleeve_ref=kit.sleeve_ref, review_status="draft_ai")}
    table = build_k14_sections(case, drilling_sequence=seq)[0]["tables"][-1]
    assert table["requires_doctor_confirmation"] is True and table["status"] == "ESTIMATED"
    assert len(table["rows"]) == 3 and [s.role for s in seq.steps] == ["pilot", "twist", "final"]
    assert all(s.drill_stop_depth_mm == 17 and s.tip_depth_mm == 17.5 for s in seq.steps)
    origin = place_sleeve(plan, sleeve).reference_point_lps
    transform = np.eye(4)
    transform[:3, :3] = np.roll(np.eye(3), 1, axis=0)
    transform[:3, 3] = (7., 11., -3.)
    frames.assert_rigid(transform)
    rotated = replace(plan, platform_lps=frames.apply(transform, plan.platform_lps)[0],
                      axis_lps=transform[:3, :3] @ plan.axis_lps)
    moved = build_drilling_sequence(rotated, sleeve, kit, review)
    assert moved.steps == seq.steps
    meshes = []
    for step in seq.steps:
        mesh = build_drill_stop_mesh(seq, step_index=step.step_index, opening_direction_lps=opening)
        vertices, faces = mesh.vertices_lps, mesh.faces
        qc = mesh_topology_report(vertices, faces)
        assert qc.is_closed_manifold and qc.n_components == 1 and qc.euler_characteristic == 2
        assert self_intersections(vertices, faces, check_patch=True)[0] == 0
        axial = (vertices - origin) @ -np.asarray(plan.axis_lps)
        np.testing.assert_allclose([axial.min(), axial.max()], [0, step.collar_height_mm], atol=1e-10)
        second = build_drill_stop_mesh(moved, step_index=step.step_index,
                                       opening_direction_lps=transform[:3, :3] @ opening)
        np.testing.assert_allclose(second.vertices_lps, frames.apply(transform, vertices), atol=1e-10, rtol=0)
        meshes.append(mesh)
    bad_kits = (replace(kit, drill_stop=replace(kit.drill_stop, opening_angle_deg=0)),
                replace(kit, available_drill_lengths_mm=None), replace(kit, drills=()))
    for bad in bad_kits:
        try:
            build_drilling_sequence(plan, sleeve, bad, review)
        except GuideError:
            continue
        raise RuntimeError("Invalid kit passed")
    if GUI:
        _check_widget(inputs, opening, meshes, bad_kits)
    print(f"V2-29 {key} PASS simulated kit ESTIMATED steps=3 stop=17 tip=17.5 "
          f"components=1 Euler=2 intersections=0 SO(3) invalid=BLOCKED Qt/MRML={GUI}", flush=True)


def main():
    if not GUI:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--real", action="store_true", required=True)
        parser.parse_args()
    assert os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] and Path(ivn.__file__).resolve().parents[1] == ROOT
    print(sys.version, ivn.__file__, slicer.app.applicationVersion if GUI else "PythonSlicer", flush=True)
    for key in ("real_lower", "real_upper"):
        _run(key)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if not GUI:
            raise
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        if GUI:
            slicer.util.exit(0)
