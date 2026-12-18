"""V2-20. Set IMPLANTVN_DEMO_BUNDLE_DIR as in slicer_e2e_real_chain.py.

    Slicer --no-splash --no-main-window --additional-module-paths slicer/ImplantVN \
        --python-script scripts/slicer_window_check.py
    PythonSlicer scripts/slicer_window_check.py --read-back DIR

The IOS and masks are local BlueSky samples. The drag, FDI labels and two
reference marks simulate user input. No approval or clinical interpretation.
DIR is the output directory printed by the Qt run, containing both cases.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np


# Simulated operator inputs only: implant and reference FDI, arch extension
# and square side in mm, side of the arch tangent and final drag in grid steps.
# The adjacent reference lies on opposite sides of the tangent on the two
# jaws. On the upper arch move the line one step inward and one toward the
# implant to leave material at the distal edge of the opening.
_MARKS = {
    "real_lower": (46, 45, 16., 2., 1, (0, 0)),
    "real_upper": (16, 15, 17.5, 1.5, -1, (-1, 1)),
}


def _read_back(folder, key, expected_frame=None):
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    from ivn.frames import assert_rigid
    from ivn.mesh_io import STL_RESEARCH_LABEL

    md = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    params = md["guide_parameters"]
    assert md["frame"] == "CBCT_LPS" and md["units"] == "mm"
    assert md["review_status"] == "draft" and md["status"] == "ESTIMATED"
    assert md["requires_doctor_confirmation"] and not md["approval_implied"]
    assert md["n_windows"] == params["n_windows"] == params["n_sleeves"] == 1
    assert params["spacing_mm"] == 0.23
    assert md["closed_manifold"] and md["n_components"] == 1
    assert md["n_boundary_edges"] == md["self_intersections"] == 0
    assert md["min_wall_stl_mm"] >= md["required_wall_mm"] >= 2.60
    window, = md["windows"]
    implant, reference, margin, side_mm, _, _ = _MARKS[key]
    assert md["site_params"]["arch_margin_mm"] == margin
    assert md["implant_fdi"] == implant
    assert window["size_mm"] == [side_mm, side_mm, 12.]
    measured, = md["window_measurements"]
    assert measured["reference_fdi"] == reference
    assert measured["source"] == "STL" and measured["through"]
    assert measured["sleeve_clearance_bound_mm"] >= md["required_clearance_mm"] == 1.
    frame = np.asarray(window["matrix_lps"])
    assert_rigid(frame)
    if expected_frame is not None:
        np.testing.assert_allclose(frame, expected_frame, atol=1e-6, rtol=0)
    path = folder / "guide.stl"
    with path.open("rb") as stream:
        assert stream.read(80).startswith(STL_RESEARCH_LABEL.encode("ascii"))
    reader = vtk.vtkSTLReader()
    reader.SetFileName(str(path))
    reader.MergingOn()
    reader.Update()
    poly = reader.GetOutput()
    assert poly.GetNumberOfPolys() == md["triangles_written"] > 0
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(poly)
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.BoundaryEdgesOn()
    edges.NonManifoldEdgesOn()
    edges.Update()
    assert edges.GetOutput().GetNumberOfCells() == 0
    connected = vtk.vtkPolyDataConnectivityFilter()
    connected.SetInputData(poly)
    connected.SetExtractionModeToAllRegions()
    connected.Update()
    assert connected.GetNumberOfExtractedRegions() == 1
    # Closed triangulation, 2E = 3F. One sleeve and one through window.
    assert poly.GetNumberOfPoints() - poly.GetNumberOfPolys() / 2 == md["euler_characteristic"] == -2

    # Intersect the actual triangles with two orthogonal planes through
    # the marks. Measure the clear span between the closest opposing edges.
    center = frame[:3, 3]
    spans = []
    for axis in (0, 1):
        plane = vtk.vtkPlane()
        plane.SetOrigin(center)
        plane.SetNormal(frame[:3, 1 - axis])
        section = vtk.vtkCutter()
        section.SetInputData(poly)
        section.SetCutFunction(plane)
        section.Update()
        points = vtk_to_numpy(section.GetOutput().GetPoints().GetData())
        projected = (points - center) @ frame[:3, axis]
        spans.append(projected[projected > 0].min() - projected[projected < 0].max())
    # vtkCutter emits float32 points for a float32 STL.
    vertices = vtk_to_numpy(poly.GetPoints().GetData())
    precision = np.finfo(vertices.dtype).eps * np.linalg.norm(vertices, axis=1).max()
    np.testing.assert_allclose(spans, [measured["width_mm"], measured["height_mm"]],
                               rtol=0, atol=2 * precision)
    corners = np.asarray(measured["corners_lps"])
    assert corners.shape == (4, 3)
    assert all(np.any(np.all(vertices == p, axis=1)) for p in corners)
    assert np.isfinite(measured["azimuth_deg"]) and np.isfinite(measured["center_lps"]).all()
    print(f"[V2-20] {key} VTK PASS {spans[0]:.6f} x {spans[1]:.6f} mm "
          f"azimuth={measured['azimuth_deg']:.5f} deg wall={md['min_wall_stl_mm']:.6f} "
          f"required={md['required_wall_mm']:.6f} clearance>={measured['sleeve_clearance_bound_mm']:.6f} "
          f"triangles={md['triangles_written']} Euler=-2 components=1 boundary=0 self=0", flush=True)
    return md


def _support_mark(step, mesh, teeth, pose, origin, radial, tangent, up, margin, spacing,
                  tangent_side, drag_steps):
    """Simulate placing the reference line over the widest supported patch.

    Only ranks candidate marks. The actual UI job independently rebuilds
    the IOS crop and tests the resulting shell, sleeve and exported STL.
    """
    from dataclasses import replace
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    from ivn import guide_pipeline as gp
    from ivn.guide import place_sleeve
    from ivn.guide_body import _polygon_sd, default_opening_radius
    from ivn.guide_window import window_matrix
    from ivn.mesh_offset import signed_distance_grid

    params = replace(gp.default_arch_site_params(), arch_margin_mm=margin)
    thickness = step.preset.value("guide.thickness_mm")
    offset = step.preset.value("guide.offset_mm")
    shell = thickness + offset
    support = step.inspection_support(*mesh, teeth, up, origin, shell, params)
    # Match the CAD lattice. Only consider centers of balls surviving the
    # guide's morphological opening, not all visible IOS vertices.
    fp = gp._footprint(support.footprint_points_lps, -support.site.up_lps, support.extension_mm)
    rot, anchor, poly = fp.rotation(), fp.origin_lps, fp.polygon_uv_mm
    plan = pose.to_plan()
    sleeve = gp.sleeve_input_for_pose(plan.platform_lps, plan.axis_lps, plan.diameter_mm,
                                      plan.length_mm, mesh[0], params)
    tube = place_sleeve(sleeve.plan, sleeve.sleeve)
    ends = (np.array([tube.bottom_center_lps, tube.reference_point_lps]) - anchor) @ rot.T
    pad = shell + 3 * spacing
    lo = np.r_[poly.min(axis=0), fp.w_min_mm] - pad
    hi = np.r_[poly.max(axis=0), fp.w_max_mm] + pad
    lo = np.minimum(lo, ends.min(axis=0) - sleeve.sleeve.outer_diameter_mm / 2 - 2 * spacing)
    vertices = (support.vertices - anchor) @ rot.T
    lo[2] = min(lo[2], vertices[:, 2].min() - pad)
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
    axes = window_matrix(origin, radial, tangent)[:3, :2]
    # Same local search area on each scan, sampled at the CAD grid pitch.
    x, y = np.mgrid[-15:15:spacing, -22:22:spacing]
    xy = np.column_stack((x.ravel(), y.ravel()))
    distance = cKDTree((centers - origin) @ axes).query(xy)[0]
    mask = (distance <= spacing) & (np.linalg.norm(xy, axis=1) >= params.occlusal_radius_mm)
    inset = distance_transform_edt(mask.reshape(x.shape), sampling=spacing)
    candidates = mask & (tangent_side * xy[:, 1] > 0)
    assert candidates.any()
    peak = np.argmax(np.where(candidates, inset.ravel(), 0.))
    index = np.unravel_index(peak, x.shape) + np.asarray(drag_steps)
    chosen = np.ravel_multi_index(index, x.shape)
    assert candidates[chosen]
    print(f"[V2-20] support inset={inset.ravel()[chosen]:.3f} mm "
          f"local mark={xy[chosen].round(3).tolist()}", flush=True)
    return origin + axes @ xy[chosen] + up


def _run_case(shell, key, case_dir, manager):
    from dataclasses import replace

    import slicer
    from slicer_e2e_real_chain import _drag_pose, _wait_until
    from slicer_l5_widgets_check import _add_points, _click, _step
    from ivn.guide_pipeline import axis_point_at_surface, default_arch_site_params
    from ivn.guide_window import GuideWindowError, window_matrix

    if not shell.chairside.advanced.checked:
        _click(shell.chairside.advanced)
    if getattr(shell.reg_panel, "auto_busy", False) and hasattr(shell.reg_panel, "wait_auto"):
        shell.reg_panel.wait_auto()
    assert shell.session.demo_mode and shell.reg_panel.last_proposal.status == "ESTIMATED"
    _step(shell, 7)
    pose = _drag_pose(shell, shell.reg_panel._model)
    editor = shell.implant_edit_panel.editor
    _wait_until(lambda: not editor.pending and editor.report_is_current, "implant drag")
    guide, panel = shell.guide_export_panel, shell.guide_window_panel
    step = panel.step
    panel.output_dir_provider = lambda: str(case_dir)
    implant, reference, margin, side_mm, tangent_side, drag_steps = _MARKS[key]
    for combo, fdi in ((panel.implant_combo, implant), (panel.tooth_combo, reference)):
        combo.setCurrentIndex(combo.findData(fdi))
        assert combo.currentData == fdi
    panel.every_spin.setValue(1)  # one marked reference, one implant
    panel.clearance_spin.setValue(1.)
    panel.arch_margin_spin.setValue(margin)
    teeth, _ = guide._teeth_and_jaw(shell.session.demo_bundle, pose.to_plan())
    mesh = guide._registered_mesh()
    origin = axis_point_at_surface(pose.platform_lps, pose.axis_lps, mesh[0], default_arch_site_params())
    up = -np.asarray(pose.axis_lps)
    radial = origin - teeth.mean(axis=0)
    radial -= (radial @ up) * up
    radial /= np.linalg.norm(radial)
    tangent = np.cross(up, radial)

    def mark(point):
        _click(panel.mark_btn)
        line = panel.reference_line.currentNode()
        assert line is not None and line.GetScene() is slicer.mrmlScene
        _add_points(line, (point - 2 * radial, point + 2 * radial))
        guide._place.setPlaceModeEnabled(False)
        slicer.app.processEvents()

    def build(blocked=None):
        _click(panel.build_btn)
        _wait_until(lambda: panel._job is None, "window preview")
        if blocked:
            assert blocked in str(step.last_error), str(panel.info_text.toPlainText())
            assert not panel.export_btn.enabled and step.preview_node is None
            assert not list(case_dir.iterdir())
            # Slicer 5.8's console can truncate multi-byte log messages.
            reason = "sleeve overlap" if blocked == "sleeve" else "thin wall"
            print(f"[V2-20] {key} blocked {reason}, no export", flush=True)
        else:
            assert panel.export_btn.enabled and step.preview_node is not None, step.last_error
            node = step.preview_node
            assert node.GetScene() is slicer.mrmlScene and node.GetDisplayNode().GetVisibility()
            assert node.GetAttribute("ImplantVN.n_windows") == "1"
            assert node.GetAttribute("ImplantVN.review_status") == "draft"
            checks = step.last_result.body.checks
            print(f"[V2-20] {key} MRML preview genus={checks['genus']} "
                  f"wall={checks['min_thickness_mm']:.6f} mm", flush=True)

    mark(origin)
    _click(panel.add_btn)
    assert len(step.windows) == 1, str(panel.info_text.toPlainText())
    build("sleeve")
    _click(panel.remove_btn)
    assert not step.windows
    center = _support_mark(step, mesh, teeth, pose, origin, radial, tangent, up,
                           float(panel.arch_margin_spin.value), guide._opt("spacing", .23),
                           tangent_side, drag_steps)
    mark(center)
    _click(panel.auto_btn)
    assert len(step.windows) == 1 and step.windows[0].fdi == reference, str(panel.info_text.toPlainText())
    assert step.last_auto.provenance["implant_fdi"] == (implant,)
    assert step.last_auto.provenance["start_index"] is None
    for spin, value in zip(panel.size_spins, (side_mm, side_mm, 12.)):
        spin.setValue(value)
    _click(panel.apply_btn)
    panel.wall_spin.setValue(step.preset.value("guide.thickness_mm") + 1)
    build("m\u1ecfng")
    panel.wall_spin.setValue(2.60)  # CAD also enforces thickness - 2 * grid bound
    build()
    # The UI already rejected an impossible input above. Now require the
    # nominal shell thickness everywhere on the actual, rounded STL. Even
    # with valid inputs, a shortfall must discard the entire staged export.
    nominal = step.preset.value("guide.thickness_mm")
    try:
        replace(panel._draft, wall=nominal).export(case_dir / "thin")
    except GuideWindowError as exc:
        assert "Th\u00e0nh STL m\u1ecfng" in str(exc), str(exc)
        assert not list(case_dir.iterdir())
        print(f"[V2-20] {key} measured wall below {nominal:g} mm, no export", flush=True)
    else:
        raise AssertionError("Expected STL wall check to reject the nominal minimum")
    _click(panel.export_btn)
    _wait_until(lambda: panel._job is None, "export and STL measurements")
    folder = panel.last_directory
    assert folder and list(case_dir.iterdir()) == [folder], step.last_error
    _read_back(folder, key, window_matrix(center, radial, tangent))
    assert shell.session.current_real_pose().same_as(pose)
    assert not shell.session.gate.can_export_report()
    assert all(shell.session.gate.step_status(i).state != "approved" for i in range(1, 10))


if __name__ == "__main__":
    if "--read-back" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        root = Path(sys.argv[sys.argv.index("--read-back") + 1])
        for case in ("real_lower", "real_upper"):
            directory, = (root / case).glob("guide-windows-*")
            _read_back(directory, case)
    else:
        import slicer
        try:
            repo = Path(slicer.modules.implantvn.path).resolve().parents[2]
            sys.path[:0] = [str(repo / "scripts"), str(repo)]
            from slicer_e2e_real_chain import run_cases
            run_cases(_run_case, "V2-20")
        except Exception:
            traceback.print_exc()
            slicer.util.exit(1)
        else:
            slicer.util.exit(0)
