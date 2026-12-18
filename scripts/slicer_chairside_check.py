"""Real Slicer 5.8 widget probe. Use the same launch options as slicer_e2e_real_chain.py.

Count QPushButton activations and actual page changes from loading each selected
case. Report scripted elapsed times including computation, never operator time.
One simulated drag per completed run. Dialog selection and mode setup excluded.
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path
from time import perf_counter


def run(shell, key, folder, route):
    import slicer
    from slicer_e2e_real_chain import _drag_pose, _wait_until
    from ImplantVNLib.logic.chairside_export import validate_package

    ui, s = shell.chairside, shell.session
    compact = route == "four"
    if ui.advanced.checked == compact:
        ui.advanced.click()
    shell.set_workflow_mode("audit" if route == "audit" else "demo")
    shell.select_demo_case(key)
    guide = shell.guide_export_panel
    guide.output_dir_provider = lambda: str(folder)
    shell.pdf_output_dir = folder
    slicer.app.processEvents()
    clicks, changes = [], []
    start = perf_counter()

    def position():
        return ui.page if compact else s.current_step

    def click(button):
        slicer.app.processEvents()
        before = position()
        if compact:
            assert not ui.advanced.checked and not shell._advanced.visible and ui.tool is None
        assert button.visible and button.enabled, ascii((str(button.text), str(ui.message.text)))
        def exposed():
            # A queued layout pass after switching jaws can reposition the
            # entire S7 stack. Scroll again once its size has settled.
            ui.scroll.ensureWidgetVisible(button)
            return not button.visibleRegion().isEmpty()

        _wait_until(exposed, ascii(str(button.text)), timeout=5)
        assert button.visible and button.enabled and not button.visibleRegion().isEmpty()
        clicks.append(str(button.text))
        button.click()
        slicer.app.processEvents()
        if position() != before and button is not shell._load_btn:
            changes.append(position())
        if compact:
            assert not ui.advanced.checked and not shell._advanced.visible and ui.tool is None

    def report(outcome):
        print(f"[V2-UX] {key} {route} {outcome} clicks={len(clicks)} changes={changes} "
              f"elapsed={perf_counter()-start:.2f}s", flush=True)
        assert not s.gate.can_export_report()
        assert all(s.gate.step_status(i).state != "approved" for i in range(1, 10))

    assert shell._demo_case_combo.visible and shell._demo_case_combo.currentData == key
    click(shell._load_btn)
    assert s.demo_bundle.case_key == key and position() == 1, str(shell._status_label.text)
    if route == "audit":
        assert not s.demo_mode and len(shell._step_buttons) == 9
        click(shell._step_buttons[2])
        assert s.current_step == 1 and s.blocking_steps(2) == [1]
        report("BLOCKED S2 requires S1 review")
        return

    if getattr(shell.reg_panel, "auto_busy", False) and hasattr(shell.reg_panel, "wait_auto"):
        shell.reg_panel.wait_auto()
    model = shell.reg_panel._model
    assert s.demo_mode and model is not None and model.GetParentTransformNode() is not None
    assert shell.reg_panel.last_proposal.status == "ESTIMATED"
    overlay = perf_counter() - start
    print(f"[V2-UX] {key} {route} overlay {overlay:.2f}s", flush=True)
    if compact:
        click(ui.primary)
        assert ui.page == 2 and shell.implant_edit_panel.diameter_spin.visible
        assert "UNKNOWN" in ui.safety.text
    else:
        click(shell._step_buttons[4])
        click(shell._step_buttons[7])
    editor = shell.implant_edit_panel.editor
    pose = _drag_pose(shell, model)
    _wait_until(lambda: not editor.pending and editor.report_is_current, "drag")
    assert s.current_real_pose().same_as(pose)
    if compact:
        click(ui.primary)
        assert ui.page == 3 and s.current_step == 7 and shell.implant_edit_panel.editor is editor
        assert not shell.implant_edit_panel.diameter_spin.visible
    click(ui.primary if compact else guide.preview_button)
    assert guide._preview_future is not None, (str(ui.message.text), str(guide.status.text))
    _wait_until(lambda: guide._preview_future is None, "preview")
    assert guide.last_preview is not None and guide.preview_node.GetDisplayNode().GetVisibility(), str(guide.status.text)
    assert guide.last_preview.metadata["preview_only"] is True
    preview = perf_counter() - start
    print(f"[V2-UX] {key} {route} preview {preview:.2f}s", flush=True)
    if compact:
        click(ui.primary)
        assert ui.page == 4 and s.current_step == 9 and s.current_real_pose().same_as(pose)
        click(ui.primary)
        assert guide._package_job is not None, (str(ui.message.text), str(guide.status.text))
        _wait_until(lambda: guide._package_job is None, "package")
        assert guide.last_result is not None, str(guide.status.text)
        package = guide.last_result.stl_path.parent
        assert package.parent == folder and len(list(folder.iterdir())) == 1
        validate_package(package, package / f"report_{key}_DRAFT.pdf", 0.23)
        assert changes == [2, 3, 4]
    else:
        click(guide.export_button)
        assert guide.last_result is not None, str(guide.status.text)
        click(shell._step_buttons[9])
        click(shell.pdf_export_button)
        pdf = (folder / f"report_{key}_DRAFT.pdf").read_bytes()
        assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    assert guide.last_result.metadata["guide_parameters"]["spacing_mm"] == 0.23
    assert s.current_real_pose().same_as(pose)
    report(f"PASS overlay={overlay:.2f}s preview={preview:.2f}s drag=1")


def main():
    import qt
    import slicer

    repo = Path(slicer.modules.implantvn.path).resolve().parents[2]
    sys.path[:0] = [str(repo / "scripts"), str(repo)]
    os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
    viewport = qt.QWidget()
    if slicer.app.layoutManager() is None:
        manager = slicer.qSlicerLayoutManager(viewport)
        manager.setMRMLScene(slicer.mrmlScene)
        slicer.app.setLayoutManager(manager)
        viewport.resize(960, 720)
        viewport.show()
    slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    widget = slicer.util.getModuleWidget("ImplantVN")
    widget.enter()
    shell = widget.shell_view
    assert not shell.chairside.advanced.checked
    # Expose the actual module panel even under --no-main-window.
    panel = qt.QWidget()
    panel.resize(350, 780)
    qt.QVBoxLayout(panel).addWidget(shell.root_widget)
    panel.show()
    slicer.app.processEvents()
    print(f"[V2-UX] Slicer {slicer.app.applicationVersion}, width={panel.width}", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="ivn-chairside-") as out:
            for key in ("real_lower", "real_upper"):
                for route in ("four", "nine-demo", "audit"):
                    folder = Path(out) / key / route
                    folder.mkdir(parents=True)
                    run(shell, key, folder, route)
        slicer.mrmlScene.Clear(0)
        slicer.app.processEvents()
        assert shell.session.demo_bundle is None and shell.session.current_step == 1
        assert shell.implant_edit_panel._autoplan_future is None
        assert shell.guide_export_panel._package_job is None and shell.guide_export_panel._preview_future is None
        print("[V2-UX] scene close PASS", flush=True)
    finally:
        widget.layout.addWidget(shell.root_widget)
        panel.close()


if __name__ == "__main__":
    import slicer

    try:
        main()
    except Exception:
        traceback.print_exc()
        slicer.util.exit(1)
    else:
        slicer.util.exit(0)
