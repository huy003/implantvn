"""V2-14 unit probes. Run as a Slicer --python-script for the local MRML probe."""
from __future__ import annotations

import json
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np


def _sample_pairs(vertices, closed):
    """Simulate clicks on real IOS vertices. No traced gingiva is supplied with the samples."""
    from scipy.spatial import cKDTree

    up = closed.site.up_lps
    rel = vertices - closed.site.center_lps
    projection = rel - np.outer(rel @ up, up)
    local = projection[np.linalg.norm(projection, axis=1) <= 14.]
    tangent = np.linalg.eigh(np.cov(local.T))[1][:, -1]
    across = np.cross(up, tangent)
    stations = local.mean(axis=0) + np.outer(np.linspace(-11., 11., 5), tangent)
    samples = np.stack((stations + 3 * across, stations - 3 * across), axis=1).reshape(-1, 3)
    return vertices[cKDTree(projection).query(samples)[1]]


def _run_case(shell, key, folder, _manager):
    import slicer
    import vtk
    from slicer_e2e_real_chain import _drag_pose, _wait_until
    from ImplantVNLib.logic.guide_export_step import prepare_pose, points_from_markups_node
    from ivn import frames, insertion, mesh_io
    from ivn.guide_window import load_guide_preset

    shell._step_buttons[4].click()
    reg = shell.reg_panel
    if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
        reg.wait_auto()
    if reg.last_proposal is None:
        reg._auto_btn.click()
        if getattr(reg, "auto_busy", False) and hasattr(reg, "wait_auto"):
            reg.wait_auto()
    shell._step_buttons[7].click()
    plan = _drag_pose(shell, reg._model).to_plan()
    panel = shell.guide_export_panel
    panel.output_dir_provider = lambda: str(folder)
    assert panel.advanced.collapsed and not panel.decimate_check.checked and not panel.hugging_check.checked
    panel.advanced.collapsed = False
    panel.gingival_button.click()
    assert panel.rim.currentNode() is None and "mốc" in panel.status.text, str(panel.status.text)
    mesh = panel._registered_mesh()
    teeth, jaw = panel._teeth_and_jaw(shell.session.demo_bundle, plan)
    closed = prepare_pose(mesh, plan, teeth, jaw, load_guide_preset())
    marks = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "TestGingivalPairs")
    for xyz in frames.lps_to_ras_points(_sample_pairs(mesh[0], closed)):
        marks.AddControlPointWorld(vtk.vtkVector3d(*xyz))
    panel.gingival_marks.setCurrentNode(marks)
    for margin in panel.margins:
        margin.setValue(4.)
    panel.gingival_button.click()
    _wait_until(lambda: panel._suggestion_job is None, "V2-14 gingival curve")
    rim = panel.rim.currentNode()
    assert rim is not None and panel._using_suggestion(), str(panel.status.text)
    assert panel._options().edited_rim is None
    panel.decimate_check.click()
    panel.hugging_check.click()
    print(f"[V2-14] {key} suggestion PASS", flush=True)
    panel.preview_button.click()
    _wait_until(lambda: panel._preview_future is None, "V2-14 preview")
    assert panel.last_preview and panel.preview_node.GetScene(), str(panel.status.text)
    assert panel.last_preview.metadata["guide_curve"]["source"] == "gingival"
    assert "RMS" in panel.status.text, str(panel.status.text)
    print(f"[V2-14] {key} preview PASS", flush=True)
    panel.start_package("SYNTHETIC-REVIEWER-1")
    _wait_until(lambda: panel._package_job is None, "V2-14 package")
    result = panel.last_result
    assert result is not None and "RMS" in panel.status.text, str(panel.status.text)
    md = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert md["guide_curve"]["source"] == "gingival" and md["guide_parameters"]["spacing_mm"] == .23
    assert md["decimation"]["requested_fraction"] == .975
    assert md["hugging_parameters"]["target_gap_mm"] == .2 and np.isfinite(md["hugging"]["rms_gap_mm"])
    stl = insertion.check_prepared_surface(mesh_io.load_mesh(result.stl_path))
    assert stl["components"] == 1 and stl["stl_self_intersections"] == 0
    print(f"[V2-14] {key} STL {stl} RMS {md['hugging']['initial_rms_gap_mm']} -> "
          f"{md['hugging']['rms_gap_mm']} {md['hugging']['exit_reason']}", flush=True)
    old = panel.preview_node
    panel.decimate_check.click()
    panel.decimate_check.click()
    assert panel.last_result is panel.last_preview is panel.preview_node is None and old.GetScene() is None
    xyz = [0., 0., 0.]
    rim.GetNthControlPointPositionWorld(0, xyz)
    xyz[0] += .05
    rim.SetNthControlPointPositionWorld(0, *xyz)
    edited = points_from_markups_node(rim)
    panel.gingival_button.click()
    assert panel.rim.currentNode() is rim
    np.testing.assert_array_equal(panel._options().edited_rim, edited)
    print(f"[V2-14] {key} immediate invalidation and manual edit PASS", flush=True)
    panel.rim.setCurrentNode(None)
    panel.gingival_marks.setCurrentNode(None)
    slicer.mrmlScene.RemoveNode(marks)
    slicer.mrmlScene.RemoveNode(rim)
    panel.decimate_check.click()
    panel.hugging_check.click()
    panel.advanced.collapsed = True


if __name__ == "__main__":
    import slicer
    import traceback

    try:
        repo = Path(slicer.modules.implantvn.path).resolve().parents[2]
        sys.path[:0] = [str(repo / "scripts"), str(repo)]
        from slicer_e2e_real_chain import run_cases
        import ivn

        print(ivn.__file__, flush=True)
        assert Path(ivn.__file__).resolve().parents[1] == repo
        run_cases(_run_case, "V2-14")
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
else:
    import pytest

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ImplantVNLib.logic.guide_export_step import GuideExportStep, GuideOptions, gingival_suggestion
    from ImplantVNLib.logic.chairside_export import validate_package
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
    from ivn.guide_pipeline import GuidePipelineError
    from ivn.guide_window import GingivalCurve, load_guide_preset
    from tests.test_guide_pipeline import guide_inputs


def _closed():
    return NS(report={"is_closed": True, "n_boundary_loops": 0}, site=NS(up_lps=np.array([0., 0., 1.])),
              footprint_points_lps=np.zeros((4, 3)))


def _pairs():
    return np.array([[-3., 3., 0.], [-3., -3., 0.], [3., 3., 0.], [3., -3., 0.]])


def test_no_suggestion_from_incomplete_off_surface_wrong_jaw_or_patched_pairs(guide_inputs):
    v, f, cap, params = guide_inputs
    for points, fdi in ((_pairs()[:-1], 16), (_pairs() + [0., 0., -1.], 16), (_pairs(), 46), (_pairs(), None)):
        with pytest.raises(GuidePipelineError):
            gingival_suggestion((v, f), _closed(), points, fdi, "upper", (0., 0.))
    closed = _closed()
    closed.report["n_boundary_loops"] = 1
    with pytest.raises(GuidePipelineError, match="lỗ"):
        gingival_suggestion((v, f), closed, _pairs(), 16, "upper", (0., 0.))
    curve, _ = gingival_suggestion((v, f), _closed(), _pairs(), 16, "upper", (0., 0.))
    params.pop("footprint_points_lps")
    with pytest.raises(GuidePipelineError, match="lỗ"):
        GuideExportStep().export(v, f[~cap], gingival_curve=curve, **params)
    assert not params["output_dir"].exists()


def test_step_uses_curve_until_explicit_edit_and_never_falls_back_on_error(guide_inputs):
    v, f, _, params = guide_inputs
    curve, ring = gingival_suggestion((v, f), _closed(), _pairs(), 16, "upper", (3.5, 3.5))
    np.testing.assert_array_equal(ring, [[-3, 6.5, 0], [3, 6.5, 0], [3, -6.5, 0], [-3, -6.5, 0]])
    step = GuideExportStep()
    manual = params.pop("footprint_points_lps")
    params.update(gingival_curve=curve, prepare_only=True)
    result = step.export(v, f, footprint_points_lps=manual, **params)
    np.testing.assert_array_equal(result.metadata["footprint_points_lps"], manual)
    assert result.metadata["guide_curve"]["source"] == "explicit"
    with pytest.raises(GuidePipelineError):
        step.export(v, f, footprint_points_lps=manual[[0, 2, 1, 3]], **params)
    assert step.last_result is None


def test_options_default_off_and_use_current_preset_per_job(guide_inputs):
    v, f, _, params = guide_inputs
    preset = load_guide_preset(params["guide_preset_path"])
    assert GuideOptions().postprocess(.35, preset) == {}
    options = GuideOptions(True, True)
    job = options.postprocess(.35, preset)
    assert job["hugging"] is not options.postprocess(.35, preset)["hugging"]
    assert job["hugging"].params.reach_mm == pytest.approx(.405)
    assert job["decimate"].max_error_mm == .0001
    rim = params.pop("footprint_points_lps")
    curve = GingivalCurve([16, 16], rim[:2], rim[3:1:-1], 16, 0, 0, 0., 0.)
    result = GuideExportStep().export(v, f, gingival_curve=curve, **params, **job)
    md = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert md["guide_curve"]["source"] == "gingival"
    np.testing.assert_array_equal(md["footprint_points_lps"], rim)
    assert md["decimation"]["requested_fraction"] == .975
    assert md["hugging_parameters"]["target_gap_mm"] == .4
    assert list(md["surface_stages"]) == ["block_out", "decimate", "hug"]
    assert "RMS" in " ".join(GuideExportPanel._option_lines(md))
    pdf = result.stl_path.with_name("test.pdf")
    pdf.write_bytes(b"%PDF-1.7\n%%EOF")
    validate_package(pdf.parent, pdf, .35, options=GuideOptions(True, True, curve))
    for flags in ((False, True), (True, False)):
        with pytest.raises(ValueError, match="tùy chọn"):
            validate_package(pdf.parent, pdf, .35, options=GuideOptions(*flags, curve))


def test_toggles_and_landmark_undo_cancel_preview_suggestion_and_package():
    panel = object.__new__(GuideExportPanel)
    panel.session = NS(demo_mode=True, demo_bundle=NS(pathway="maxilla"),
                       is_real_case=lambda: True, current_real_pose=lambda: 1,
                       layers=NS(mode="clinician"), gate=NS(is_intake_blocked=False))
    panel.step = GuideExportStep()
    panel.ios_provider = None
    panel.ios = panel.rim = panel.implant_axis = panel.direction = panel.window = NS(currentNode=lambda: None)
    points = _pairs()
    events = {}

    def observe(event, callback):
        events[event] = callback
        return event

    marks = NS(GetID=lambda: "landmarks", GetParentTransformNode=lambda: None,
               GetNumberOfControlPoints=lambda: len(points), GetNthControlPointPositionStatus=lambda i: 2,
               GetNthControlPointPositionWorld=lambda i, v: v.__setitem__(slice(None), points[i]),
               PointModifiedEvent=101, AddObserver=observe, RemoveObserver=events.pop)
    panel.gingival_marks = NS(currentNode=lambda: marks)
    panel._watched, panel._observers = (), []
    panel._preview_timer, panel._package_timer, panel._suggestion_timer = Mock(), Mock(), Mock()
    panel.status, panel.preview_button = Mock(), Mock()
    panel._preview_inputs = panel._preview_future = panel.preview_node = None
    panel.decimate_check, panel.hugging_check = NS(checked=False), NS(checked=False)
    panel.refresh()
    for control in (panel.decimate_check, panel.hugging_check, marks):
        key, revision = panel._context, panel._revision
        panel._preview_inputs, panel.last_preview, panel.last_result = key, object(), object()
        preview = panel._preview_future = Future()
        suggestion, export = Future(), Future()
        panel._suggestion_job = suggestion, revision, key
        panel._package_job = export, Mock(), key, "tester"
        for value in (True, False):
            if control is marks:
                points[0, 0] = -2. if value else -3.
                events[101]()
            else:
                control.checked = value
                panel._input_changed()
        assert panel._context == key and panel._revision == revision + 2
        assert preview.cancelled() and suggestion.cancelled() and export.cancelled()
        assert panel.last_preview is panel.last_result is None
    panel._watch(())
    assert not events


def test_case_switch_keeps_edits_out_of_new_case_without_deleting_them():
    panel = object.__new__(GuideExportPanel)
    panel.session = NS(demo_bundle=object())
    draft = panel._suggested_rim = Mock()
    panel._rim_edited = lambda: True
    panel.rim = Mock()
    panel.rim.currentNode.return_value = draft
    panel.gingival_marks = Mock()
    panel.margins = (Mock(), Mock())
    panel.decimate_check, panel.hugging_check, panel.advanced = Mock(), Mock(), Mock()
    panel._reset_case_options()
    panel.rim.setCurrentNode.assert_called_once_with(None)
    draft.SetDisplayVisibility.assert_called_once_with(False)
    draft.GetScene().RemoveNode.assert_not_called()
    assert panel._suggested_rim is None and panel.advanced.collapsed
