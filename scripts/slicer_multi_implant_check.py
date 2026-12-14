"""V2-24. Run with PythonSlicer for the worker and with Slicer --python-script for Qt/MRML.

Use IMPLANTVN_DEMO_BUNDLE_DIR and the launch options in slicer_e2e_real_chain.py.
V2-21 simulated FDI, poses, kit, marked points, confirmations and limits on local
demo anatomy. Convex registered IOS patch represents gum. No export or approval.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
from threading import Event
import traceback

import numpy as np


def _inputs(bundle):
    from bench_v2_21_multi_implant import _closed_context, _scan_context
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.logic.multi_implant_step import Draft
    from ImplantVNLib.ui.multi_implant_panel import _CAD, _LIMITS
    from ivn import frames

    lower = bundle.pathway == "mandible"
    assert bundle.case_key == ("real_lower" if lower else "real_upper")
    frame, gum, opposing, neighbours = _scan_context(bundle, "lower" if lower else "upper")
    lateral, axis = frame[:3, 0], frame[:3, 2]
    crest, bite = gum[:, 2].min(), opposing[:, 2].max()
    centers = frames.apply(frame, [(x, 0., (crest+bite)/2) for x in (-7., 0., 7.)])
    samples, drafts = [], []
    for i, x in ((0, -7.), (2, 7.)):
        angle = np.deg2rad(3 if i == 0 else -3)
        pose = EditPose(frames.apply(frame, [x, 0., crest+1])[0],
                        np.cos(angle)*axis + np.sin(angle)*lateral, 4., 10., "sim-I")
        drafts.append(Draft((45 if lower else 14)+i, pose, "sim-kit", "sim-S"))
        samples.extend(centers[i] + np.array([lateral, -lateral, axis, -axis]))
    points = dict(axis=frames.apply(frame, [(0, 0, 0), (0, 0, 10), (10, 0, 0)]),
                  centers=centers, samples=np.array(samples))
    surfaces = dict(gingiva=_closed_context(gum, frame), opposing=_closed_context(opposing, frame))
    surfaces.update(zip(("left", "right"), neighbours))
    values = {k: v for k, _, v in _LIMITS + _CAD}
    values["height"] = .65*(crest-bite)
    return tuple(drafts), points, surfaces, values


def _verify(key, result):
    from ivn.mesh_ops import mesh_topology_report

    assert result.status == "ESTIMATED" and result.blocked and result.path.compatible
    assert result.requires_doctor_confirmation
    pair, = result.path.pairs
    assert abs(pair.implant.axis_angle_deg-6.) < 1e-6 and not pair.sleeve.overlap
    assert all(c.bone_wall_mm is not None for c in result.clearances)
    if key == "real_upper":
        assert all(c.sinus_mm is None and "sinus_unknown" in c.violations for c in result.clearances)
    else:
        assert all(c.canal_mm is not None for c in result.clearances)
    b = result.bridge
    assert b.status == "ESTIMATED" and b.requires_doctor_confirmation
    qc = mesh_topology_report(b.vertices_lps, b.faces)
    assert qc.is_closed_manifold and qc.n_components == 1 and qc.euler_characteristic == 2
    assert b.self_intersections == 0 and len(b.connectors) == 2
    print(f"[V2-24] {key} PASS blocked={result.blocked} sinus_unknown={key == 'real_upper'} "
          f"edge={pair.implant.surface_distance_mm:.5f} angle={pair.implant.axis_angle_deg:.2f} "
          f"sleeve={pair.sleeve.distance_mm:.5f} faces={len(b.faces)} closed=1 Euler=2", flush=True)


def _backend():
    from ImplantVNLib.logic import multi_implant_step as multi, real_sample
    from ImplantVNLib.logic.implant_edit import EditContext

    for key in ("real_lower", "real_upper"):
        bundle = real_sample.get_real_bundle(key)
        ctx = EditContext.from_bundle(bundle, preview_only=True)
        rows, points, surfaces, values = _inputs(bundle)
        wax = multi.WaxUp(points["centers"], points["samples"], surfaces["gingiva"], surfaces["opposing"],
                          tuple(surfaces[k] for k in ("left", "right") if k in surfaces), True)
        request = multi.AssessmentRequest(bundle.pathway, rows, multi.simulation_catalog(),
                                          multi.insertion_frame(points["axis"]), ctx.volume,
                                          multi.anatomy(bundle, ctx), values, wax)
        _verify(key, request.evaluate(Event()))


def _widget_case(shell, key, _case_dir, _manager):
    import slicer
    from ImplantVNLib.logic.mrml_bridge import model_node_from_mesh_lps, set_linear_transform_from_lps
    from slicer_e2e_real_chain import _wait_until
    from slicer_l5_widgets_check import _add_points, _click, _step

    shell.chairside.advanced.setChecked(True)
    _step(shell, 7)
    owner = shell.implant_edit_panel
    assert owner.multi_box.collapsed and owner.multi_panel is None
    session = shell.session
    graph = session.gate.graph
    before = {k: (a.state, a.version) for k, a in graph.a.items()}
    owner.multi_box.collapsed = False
    slicer.app.processEvents()
    ui = owner.multi_panel
    assert ui and ui.active() and ui.kit.findData("simulation") > 0
    rows, points, surfaces, values = _inputs(session.demo_bundle)

    def add_rows():
        ui.kit.setCurrentIndex(ui.kit.findData("simulation"))
        for row in rows:
            owner.editor.set_platform(row.pose.platform_lps)
            owner.editor.set_tip(row.pose.apex_lps)
            owner.editor.flush()
            ui.fdi.setCurrentIndex(ui.fdi.findData(row.fdi))
            _click(ui.add_button)
            assert row.fdi in ui.editors, ascii(ui.status.text)
        assert len(ui.editors) == 2
        ui.fields["height"].setText(str(values["height"]))

    add_rows()
    owner.multi_box.collapsed = True
    assert all(not ed.scene.handles_visible() for ed in ui.editors.values())
    owner.multi_box.collapsed = False
    assert len(ui.editors) == 2 and ui.editors[rows[-1].fdi].scene.handles_visible()
    primary = owner.editor.current_pose
    scene = slicer.mrmlScene
    nodes = []
    for name, coords in points.items():
        node = scene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
        node.SetSaveWithScene(False)
        _add_points(node, coords)
        nodes.append(node)
        ui.nodes[name].setCurrentNode(node)
    for name, mesh in surfaces.items():
        node = model_node_from_mesh_lps(*mesh, name=name)
        node.SetSaveWithScene(False)
        nodes.append(node)
        ui.nodes[name].setCurrentNode(node)
    ui.bridge_box.collapsed = False
    _click(ui.evaluate_button)
    _wait_until(lambda: ui.step.future is None, "implant assessment")
    assert ui.step.result and ui.step.result.path.compatible, ascii(ui.status.text)
    assert ui.step.result.bridge is None and ui.preview_node is None
    if key == "real_upper":
        assert ui.step.result.blocked and "sinus_unknown" in ui.report.plainText
        assert "xoang UNKNOWN" in ui.report.plainText
    ui.confirm.setChecked(True)
    _click(ui.preview_button)
    _wait_until(lambda: ui.step.future is None, "bridge assessment")
    assert ui.step.result is not None, ascii(ui.status.text)
    _verify(key, ui.step.result)
    preview = ui.preview_node
    assert preview.GetScene() is scene and not preview.GetSaveWithScene()
    assert "ESTIMATED" in preview.GetName() and "BLOCKED" in ui.status.text
    assert preview.GetPolyData().GetNumberOfPolys() == len(ui.step.result.bridge.faces)

    def drag(fdi):
        shift = np.eye(4)
        shift[0, 3] = .4
        set_linear_transform_from_lps(ui.editors[fdi].scene.transform_node, shift)
        assert ui.step.result is None and ui.preview_node is None and not ui.report.plainText
        ui.editors[fdi].flush()
        assert owner.editor.current_pose == primary

    drag(rows[-1].fdi)
    assert not scene.IsNodePresent(preview)
    ui.confirm.setChecked(True)
    _click(ui.preview_button)
    job, cancel = ui.step.future, ui.step._cancel
    assert job is not None
    drag(rows[0].fdi)
    assert cancel.is_set() and ui.step.future is None
    _wait_until(job.done, "worker cancellation")
    assert ui.preview_node is None and ui.step.result is None
    ui.confirm.setChecked(True)
    _click(ui.preview_button)
    cancel = ui.step._cancel
    ui.kit.setCurrentIndex(0)
    assert cancel.is_set() and not ui.editors and not ui.report.plainText
    add_rows()
    ui.confirm.setChecked(True)
    _click(ui.preview_button)
    job, cancel = ui.step.future, ui.step._cancel
    assert job is not None and not cancel.is_set()
    transforms = [ed.scene.transform_node for ed in ui.editors.values()]
    assert before == {k: (a.state, a.version) for k, a in graph.a.items()}
    if key == "real_lower":
        _click(shell._quick_buttons["real_upper"])
        assert session.demo_bundle.case_key == "real_upper"
    else:
        _step(shell, 5)
    assert owner.multi_panel is None and owner.multi_box.collapsed
    assert cancel.is_set() and ui.step.result is None and ui.preview_node is None
    assert not any(scene.IsNodePresent(tf) for tf in transforms)
    _wait_until(job.done, "cancel on case or step change")
    for node in nodes:
        if scene.IsNodePresent(node):
            scene.RemoveNode(node)
    change = "case" if key == "real_lower" else "step"
    print(f"[V2-24] {key} Qt/MRML PASS drag, cancel, kit, {change}, ReviewGraph unchanged", flush=True)


def main():
    import ivn

    assert Path(ivn.__file__).resolve().parents[1] == root and os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"]
    print(sys.version, ivn.__file__, flush=True)
    if gui:
        from slicer_e2e_real_chain import run_cases

        run_cases(_widget_case, "V2-24")
    else:
        _backend()


if __name__ == "__main__":
    gui = "slicer" in sys.modules and hasattr(sys.modules["slicer"], "mrmlScene")
    if gui:
        import slicer

        root = Path(slicer.modules.implantvn.path).resolve().parents[2]
    else:
        root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / "scripts"), str(root / "slicer" / "ImplantVN")]
    try:
        main()
    except Exception:
        if not gui:
            raise
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        if gui:
            slicer.util.exit(0)
