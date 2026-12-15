"""V2-42 technical demo, local sample IOS only, no clinical kit.

Slicer --no-splash --no-main-window --additional-module-paths slicer/ImplantVN \
    --python-script scripts/slicer_window_drillstop_check.py
PythonSlicer scripts/slicer_window_drillstop_check.py --read-back DIR
DIR is printed by the Slicer run. No patient data or screenshots are saved.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

GUI = hasattr(sys.modules.get("slicer"), "mrmlScene")
if GUI:
    import slicer

    ROOT = Path(slicer.modules.implantvn.path).resolve().parents[2]
else:
    ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "slicer" / "ImplantVN")]

import ivn
from ivn import guide_pipeline as gp
from ivn.guide_body import min_rho_clipped, min_wall_thickness
from ivn.mesh_io import load_mesh
from ivn.mesh_ops import mesh_topology_report, _brush_intersection_count
from slicer_window_check import _MARKS


# Simulated operator 5-degree manual tilt azimuth around automatic insertion axis
# (same role as _MARKS in slicer_window_check.py: user-chosen feasible tilt per arch).
_TILT_AZIMUTH_DEG = {
    "real_lower": 60.,
    "real_upper": 0.,
}


def _tilt_window(direction, key):
    """Tilt 5 degrees off the automatic insertion axis at the case's simulated operator azimuth."""
    axis = np.asarray(direction, dtype=float)
    e1 = np.cross([1., 0., 0.], axis)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    e2 /= np.linalg.norm(e2)
    rad = np.deg2rad(_TILT_AZIMUTH_DEG[key])
    side = np.cos(rad) * e1 + np.sin(rad) * e2
    return np.round(axis + np.tan(np.deg2rad(5.)) * side, 6)


def _read_back(folder, key):
    md = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    assert md["review_status"] == "draft" and md["status"] == "ESTIMATED"
    assert not md["approval_implied"] and md["requires_doctor_confirmation"]
    assert md["frame"] == "CBCT_LPS" and md["units"] == "mm"
    assert md["n_windows"] == 1 and md["window_measurements"][0]["through"]
    assert md["sleeve_model"][0]["status"] == "CLEAR"
    assert md["insertion"]["passed"] and md["ios_close"]["crop"]["plane_normal_source"] == "selected_direction"
    direction = np.asarray(md["insertion"]["direction"])
    np.testing.assert_allclose(md["ios_close"]["crop"]["up_lps"], -direction, atol=1e-10)
    tube, = md["sleeves"]
    axis = np.asarray(tube["axis_lps"])
    auto = np.asarray(json.loads((folder.parent / "automatic.json").read_text(encoding="utf-8")))
    tilt = np.rad2deg(np.arccos(auto @ direction))
    np.testing.assert_allclose(direction, _tilt_window(auto, key) / np.linalg.norm(_tilt_window(auto, key)), atol=1e-10)
    assert abs(tilt - 5) < .0001
    ds = md["drill_stop"]
    assert ds["kit_ref"] == md["kit_ref"] == "sim42-K" and ds["requires_doctor_confirmation"]
    assert ds["collar_euler"] == 2 and ds["collar_self_intersections"] == 0
    assert abs(ds["pocket"]["shoulder_from_bottom_mm"] + ds["axial_relief_mm"] - ds["sleeve"]["height_mm"]) < 1e-9
    height = ds["step"]["working_length_mm"] - ds["step"]["tip_depth_mm"]
    assert height == ds["step"]["collar_height_mm"] > 0
    v, f = load_mesh(folder / "guide.stl", strict=True)
    qc = mesh_topology_report(v, f)
    assert qc.is_closed_manifold and qc.n_components == 1 and qc.n_boundary_edges == 0
    assert qc.euler_characteristic == md["euler_characteristic"] == -2
    assert md["self_intersections"] == _brush_intersection_count(v, f) == 0
    start = ds["sleeve"]["height_mm"]
    rho = min_rho_clipped(v, f, np.asarray(tube["bottom_center_lps"]), -axis, start, start + height)
    gap = rho - ds["stop"]["outer_diameter_mm"] / 2
    assert gap > 0 and abs(gap - ds["radial_clearance_mm"]) < 1e-6
    params = md["guide_parameters"]
    stats = {}
    wall, _ = min_wall_thickness(v, f, cap_mm=params["thickness_mm"], spacing_mm=params["spacing_mm"],
                                 sample_spacing_mm=params["spacing_mm"], fail_below_mm=md["required_wall_mm"],
                                 stats=stats, fail_fast=True)
    assert not stats["n_invalid"] and wall >= md["required_wall_mm"] >= 2.6
    assert abs(wall - md["min_wall_stl_mm"]) < 1e-6
    clearance = md["window_measurements"][0]["sleeve_clearance_bound_mm"]
    assert clearance >= md["required_clearance_mm"] > 0.
    print(f"[V2-42] {key} tilt={tilt:.5f} undercut={md['insertion']['fraction']:.6%} "
          f"wall={wall:.6f} required={md['required_wall_mm']:.6f} clearance={clearance:.6f} "
          f"pocket_depth={height:.6f} radial_gap={gap:.6f} triangles={len(f)} "
          "Euler=-2 components=1 boundary=0 self=0 collar_Euler=2", flush=True)


def _marks(step, mesh, teeth, origin, radial, tangent, direction, margin, spacing, tube, side, clearance):
    """Rank simulated marks on the actual fixed crop, with the new housing.

    Project the surviving opening-ball centers as in V2-20. Keep the depth
    coordinate of the supporting ball instead of assuming a level arch.
    """
    from dataclasses import replace
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    from ivn.guide_body import _polygon_sd, default_opening_radius
    from ivn.mesh_offset import signed_distance_grid

    params = replace(gp.default_arch_site_params(), arch_margin_mm=margin)
    thickness, offset = (step.preset.value(k) for k in ("guide.thickness_mm", "guide.offset_mm"))
    shell = thickness + offset
    up = -direction / np.linalg.norm(direction)
    support = step.inspection_support(*mesh, teeth, up, origin, shell, params, fixed=True)
    fp = gp._footprint(support.footprint_points_lps, -support.site.up_lps, support.extension_mm)
    rot, anchor, poly = fp.rotation(), fp.origin_lps, fp.polygon_uv_mm
    ends = (np.array([tube.bottom_center_lps, tube.reference_point_lps]) - anchor) @ rot.T
    outer = tube.sleeve.outer_diameter_mm / 2
    pad = shell + 3 * spacing
    lo = np.minimum(np.r_[poly.min(axis=0), fp.w_min_mm] - pad, ends.min(axis=0) - outer - 2 * spacing)
    hi = np.maximum(np.r_[poly.max(axis=0), fp.w_max_mm] + pad, ends.max(axis=0) + outer + 2 * spacing)
    vertices = (support.vertices - anchor) @ rot.T
    tri = vertices[support.faces]
    overlap = ((tri[:, :, :2].max(axis=1) >= lo[:2]) & (tri[:, :, :2].min(axis=1) <= hi[:2])).all(axis=1)
    lo[2] = min(lo[2], tri[overlap, :, 2].min() - pad)
    shape = np.ceil((hi - lo) / spacing).astype(int) + 1
    grid = signed_distance_grid(vertices, support.faces, origin=lo, shape=shape,
                                spacing_mm=spacing, band_mm=shell + 2 * spacing)
    u, v, w = (start + spacing * np.arange(n) for start, n in zip(lo, shape))
    depth = np.minimum.accumulate(grid.phi, axis=2)
    radius = default_opening_radius(thickness, spacing)
    core = (depth > offset + radius) & (depth < shell - radius)
    core &= (_polygon_sd(u, v, poly) < -radius)[:, :, None]
    core &= (w > fp.w_min_mm + radius) & (w < fp.w_max_mm - radius)
    centers = (lo + spacing * np.argwhere(core)) @ rot + anchor
    assert len(centers)
    axes = np.column_stack((radial, tangent))
    x, y = np.mgrid[-margin:margin:spacing, -2*margin:2*margin:spacing]
    xy = np.column_stack((x.ravel(), y.ravel()))
    tree = cKDTree((centers - origin) @ axes)
    distance, nearest = tree.query(xy)
    radial_distance = np.linalg.norm(xy, axis=1)
    mask = (distance <= spacing) & (radial_distance >= outer)
    inset = distance_transform_edt(mask.reshape(x.shape), sampling=spacing).ravel()
    valid = mask & (radial_distance >= outer + clearance + side / np.sqrt(2.) + 3 * spacing)
    choices = np.flatnonzero(valid & (inset >= radius))
    if not len(choices):
        return []
    # A projected patch can join two disconnected faces. Prefer a
    # continuous ring of support around the four corners of the box.
    angle = np.arange(32) * np.pi / 16
    ring = (radius + side / np.sqrt(2.) + spacing) * np.column_stack((np.cos(angle), np.sin(angle)))
    gap, indices = tree.query(xy[choices, None, :] + ring)
    jumps = np.linalg.norm(np.diff(centers[indices[:, np.r_[0:32, 0]]], axis=1), axis=2)
    score = inset[choices] - gap.max(axis=1) - jumps.max(axis=1)
    marks = []
    for _ in range(3):
        if not np.isfinite(score).any():
            break
        best = choices[np.argmax(score)]
        p = origin + axes @ xy[best]
        normal = np.cross(radial, tangent)
        marks.append((float(inset[best]), p + normal * ((centers[nearest[best]] - p) @ normal)))
        score[np.linalg.norm(xy[choices] - xy[best], axis=1) < 2.5 * spacing] = -np.inf
    return marks


def _run_case(shell, key, folder, _manager):
    from ImplantVNLib.logic.implant_edit import transform_between
    from ImplantVNLib.logic.guide_window_step import simulated_window_stop
    from ivn.guide_window import drill_stop_pocket
    from ImplantVNLib.logic.mrml_bridge import set_linear_transform_from_lps
    from slicer_e2e_real_chain import _drag_pose, _wait_until
    from slicer_l5_widgets_check import _add_points, _click, _step

    if not shell.chairside.advanced.checked:
        _click(shell.chairside.advanced)
    _step(shell, 7)
    pose = _drag_pose(shell, shell.reg_panel._model)
    editor = shell.implant_edit_panel.editor
    _wait_until(lambda: not editor.pending and editor.report_is_current, "implant")
    guide, panel = shell.guide_export_panel, shell.guide_window_panel
    panel.output_dir_provider = lambda: str(folder)
    implant, reference, margin, *_ = _MARKS[key]
    side = 1.1
    for combo, fdi in ((panel.implant_combo, implant), (panel.tooth_combo, reference)):
        combo.setCurrentIndex(combo.findData(fdi))
    panel.every_spin.setValue(1)
    panel.wall_spin.setValue(2.60)
    panel.clearance_spin.setValue(1.)
    panel.arch_margin_spin.setValue(margin)
    teeth, _ = guide._teeth_and_jaw(shell.session.demo_bundle, pose.to_plan())
    mesh = guide._registered_mesh()
    origin = gp.axis_point_at_surface(pose.platform_lps, pose.axis_lps, mesh[0], gp.default_arch_site_params())
    up = -np.asarray(pose.axis_lps)
    radial = origin - teeth.mean(axis=0)
    radial -= (radial @ up) * up
    radial /= np.linalg.norm(radial)
    tangent = np.cross(up, radial)
    # As in V2-33, tilt the measured insertion direction. A scan's open
    # rim normal and the implant axis can differ substantially.
    guide.insertion_mode.setCurrentIndex(0)
    _click(guide.insertion_button)
    _wait_until(lambda: guide._insertion_job is None, "automatic direction")
    auto = guide.last_insertion.check.direction
    vector = _tilt_window(auto, key)
    spacing = guide._opt("spacing", .23)
    request = simulated_window_stop(pose.to_plan(), mesh[0], teeth, spacing)
    tube, _, _ = drill_stop_pocket(request, panel.step.preset.value("guide.tube_gap_g_mm"), spacing)
    def candidates():
        for width in (margin, margin + 2.):
            panel.arch_margin_spin.setValue(width)
            print(f"[V2-42] {key} arch margin={width:g}", flush=True)
            try:
                yield from _marks(panel.step, mesh, teeth, origin, radial, tangent, vector, width, spacing,
                                  tube, side, panel.clearance_spin.value)
            except gp.GuidePipelineError as exc:
                print(f"[V2-42] {key} rejected crop {ascii(str(exc))}", flush=True)

    def set_mark(inset, mark):
        print(f"[V2-42] {key} support inset={inset:.3f} mm", flush=True)
        _click(panel.mark_btn)
        _add_points(panel.reference_line.currentNode(), (mark - 2 * radial, mark + 2 * radial))
        guide._place.setPlaceModeEnabled(False)
        _click(panel.auto_btn)
        assert len(panel.step.windows) == 1
        for spin, value in zip(panel.size_spins, (side, side, 12.)):
            spin.setValue(value)
        _click(panel.apply_btn)

    marks = candidates()
    set_mark(*next(marks))
    graph = shell.session.gate.graph
    before = deepcopy(vars(graph))
    panel.drill_stop_check.setChecked(True)
    panel.stop_kit.setCurrentIndex(0)

    def blocked():
        _click(panel.build_btn)
        assert panel._job is None and panel.step.last_error and not panel.export_btn.enabled
        assert panel.step.preview_node is None and not list(folder.iterdir())

    blocked()
    assert "kit" in panel.step.last_error
    panel.stop_kit.setCurrentIndex(1)
    guide.insertion_mode.setCurrentIndex(2)
    for values in ((0., 0., 0.), up, (float("nan"), 0., 0.), vector):
        for spin, value in zip(guide.direction_spins, values):
            spin.setValue(float(value))
        if values is not vector:
            blocked()
    print(f"[V2-42] {key} missing kit, zero, reverse, NaN BLOCKED", flush=True)
    # Try successive well-supported marks without changing any CAD gate.
    while True:
        _click(panel.build_btn)
        _wait_until(lambda: panel._job is None, "window + drill-stop")
        if panel.step.preview_node is not None:
            node = panel.step.preview_node
            assert node.GetScene() and panel.export_btn.enabled
            assert node.GetAttribute("ImplantVN.review_status") == "draft"
            _click(panel.export_btn)
            _wait_until(lambda: panel._job is None, "STL")
            if panel.last_directory:
                break
        print(f"[V2-42] {key} rejected {ascii(str(panel.step.last_error))}", flush=True)
        assert not panel.export_btn.enabled and panel.step.preview_node is None and not list(folder.iterdir())
        candidate = next(marks, None)
        assert candidate is not None, ascii(str(panel.step.last_error))
        set_mark(*candidate)
    (folder / "automatic.json").write_text(json.dumps(auto, ensure_ascii=False), encoding="utf-8")
    _read_back(panel.last_directory, key)
    scene = editor.scene
    moved = pose.replaced(platform_lps=np.asarray(pose.platform_lps) + [.5, 0., 0.])
    set_linear_transform_from_lps(scene.transform_node, transform_between(scene.base_pose, moved))
    # Synchronous assertions, without processing Qt events or calling _poll.
    assert not panel.export_btn.enabled and panel.step.preview_node is None and node.GetScene() is None
    assert panel._draft is panel._preview_key is None
    assert shell.session.gate.graph is graph and vars(graph) == before
    print(f"[V2-42] {key} immediate pose clear, ReviewGraph unchanged PASS", flush=True)


if __name__ == "__main__":
    try:
        assert os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] and Path(ivn.__file__).resolve().parents[1] == ROOT
        print(sys.version, ivn.__file__, flush=True)
        if GUI:
            from slicer_e2e_real_chain import run_cases
            run_cases(_run_case, "V2-42")
        else:
            root = Path(sys.argv[sys.argv.index("--read-back") + 1])
            for case in ("real_lower", "real_upper"):
                directory, = (root / case).glob("guide-windows-*")
                _read_back(directory, case)
    except Exception:
        if not GUI:
            raise
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        if GUI:
            slicer.util.exit(0)
