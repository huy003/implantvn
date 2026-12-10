# -*- coding: utf-8 -*-
"""Kich ban demo: di qua Buoc 1..9 cua module ImplantVN cho ca R46 va R16 trong Slicer CO cua so chinh.

Chay (ASCII only):
    Slicer --python-script scripts/slicer_demo_walkthrough.py --repo <repo> [--out outputs/demo_video]

LUU Y: day la KICH BAN DEMO. Ma reviewer tong hop SYNTHETIC-REVIEWER-1 mo phong bac si
duyet tung buoc qua chinh cac nut/cong duyet cua module; KHONG phai AI tu duyet that.
Phantom tong hop - khong dung lam sang. Dau ra: frames/*.png + frames/manifest.json
(dung boi scripts/build_demo_video.py de ghep mp4).
"""
import json
import os
import sys
import traceback
from pathlib import Path

REVIEWER = "SYNTHETIC-REVIEWER-1"
N_ROTATE = 36


def _arg(name, default=None):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return default


def _repo_root():
    cand = _arg("--repo") or os.environ.get("IMPLANTVN_ROOT")
    if cand:
        return Path(cand).expanduser().resolve()
    here = globals().get("__file__")
    return Path(here).resolve().parents[1] if here else Path.cwd()


def _process(n=6):
    import slicer

    for _ in range(n):
        slicer.app.processEvents()
    slicer.util.forceRenderAllViews()
    slicer.app.processEvents()


class Recorder(object):
    def __init__(self, out_dir):
        self.dir = Path(out_dir) / "frames"
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in self.dir.glob("*.png"):
            old.unlink()
        self.items = []
        self.n = 0

    def still(self, case, step, kind, title, lines, seconds=1.5):
        import slicer

        _process()
        name = "f%04d_%s_s%s_%s.png" % (self.n, case, step, kind)
        self.n += 1
        if not slicer.util.mainWindow().grab().save(str(self.dir / name)):
            raise RuntimeError("khong luu duoc " + name)
        self.items.append(
            {"file": name, "case": case, "step": step, "kind": kind, "title": title,
             "lines": list(lines), "seconds": seconds}
        )

    def rotate_frame(self, case, view3d, title, lines):
        import ScreenCapture

        name = "f%04d_%s_rot.png" % (self.n, case)
        self.n += 1
        ScreenCapture.ScreenCaptureLogic().captureImageFromView(view3d, str(self.dir / name))
        self.items.append(
            {"file": name, "case": case, "step": "rot", "kind": "rotate", "title": title,
             "lines": list(lines), "seconds": 1.0 / 24.0}
        )

    def save(self):
        (self.dir / "manifest.json").write_text(
            json.dumps(self.items, ensure_ascii=True, indent=1), encoding="utf-8"
        )


def _scroll_to_steps(shell):
    """Cuon panel module toi vung noi dung buoc (QScrollArea cha)."""
    import qt
    import slicer

    _process(3)
    w = shell._step_stack
    p = w.parent()
    while p is not None:
        if hasattr(p, "verticalScrollBar") and hasattr(p, "ensureWidgetVisible"):
            inner = p.widget()
            y = w.mapTo(inner, qt.QPoint(0, 0)).y()
            p.verticalScrollBar().setValue(max(0, int(y) - 120))
            break
        p = p.parent()
    _process(3)


def _fix_window():
    import slicer

    mw = slicer.util.mainWindow()
    mw.showNormal()
    mw.resize(1600, 950)
    _process(4)


def _status(shell):
    return str(shell._status_label.text) if shell._status_label is not None else ""


def _walk_case(key, widget, rec):
    import slicer
    from ImplantVNLib.logic.mrml_bridge import points_lps_to_ras
    from ImplantVNLib.logic.workflow_gate import STEPS

    shell = widget.shell_view
    session = widget.logic.session
    _fix_window()
    shell.select_demo_case(key)
    shell.load_selected_demo()
    if session.demo_bundle is None:
        raise RuntimeError("nap ca %s that bai: %s" % (key, _status(shell)))
    bundle = session.demo_bundle
    shell._clinician_input.setText(REVIEWER)
    shell.refresh()

    lm = slicer.app.layoutManager()
    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    refs = session.demo_scene
    slicer.util.setSliceViewerLayers(background=refs.volume_node, fit=True)
    plat = points_lps_to_ras([list(bundle.selected_implant.platform_lps)])[0]
    slicer.modules.markups.logic().JumpSlicesToLocation(float(plat[0]), float(plat[1]), float(plat[2]), True)
    view3d = lm.threeDWidget(0).threeDView()
    view3d.resetFocalPoint()
    view3d.resetCamera()

    tag = "%s (R%d)" % (bundle.case_id, bundle.site_fdi)
    rec.still(key, 0, "loaded", "Nap ca demo " + tag,
              ["Ca phantom da nap; moi buoc con khoa, cho bac si ra soat va duyet.",
               "Kich ban demo: " + REVIEWER + " mo phong bac si, khong phai AI tu duyet."], 2.0)
    for spec in STEPS:
        i = spec.index
        shell._on_select_step(i)
        shell.refresh()
        _scroll_to_steps(shell)
        lines = session.demo_step_lines(i)
        title = "Buoc %d: %s" % (i, spec.title_vi)
        rec.still(key, i, "open", title, lines + ["Trang thai: " + _status(shell)], 1.8)
        shell._on_begin_review(i)
        shell._on_approve_step(i)
        shell.refresh()
        if "BLOCKED" in _status(shell):
            raise RuntimeError("cong duyet buoc %d bi chan: %s" % (i, _status(shell)))
        if i == 9:
            out = session.export_demo_report(Path(rec.dir).parent / "pdf", REVIEWER)
            shell._set_status("Da xuat PDF qua cong Buoc 9: " + str(out.name))
        rec.still(key, i, "approved", title + " - da duyet (kich ban demo)", lines + ["Trang thai: " + _status(shell)], 1.2)

    # Xoay camera 3D quanh implant (tat ca node da mo khoa).
    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView)
    _process()
    view3d = lm.threeDWidget(0).threeDView()
    cam = view3d.renderWindow().GetRenderers().GetFirstRenderer().GetActiveCamera()
    cam.SetFocalPoint(float(plat[0]), float(plat[1]), float(plat[2]))
    view3d.resetCamera()
    cam.SetFocalPoint(float(plat[0]), float(plat[1]), float(plat[2]))
    refs.segmentation_node.GetDisplayNode().SetOpacity3D(0.3)  # xuong trong hon de thay tru implant
    _process(2)
    for k in range(N_ROTATE):
        cam.Azimuth(360.0 / N_ROTATE)
        cam.OrthogonalizeViewUp()
        view3d.renderWindow().Render()
        _process(2)
        rec.rotate_frame(key, view3d, "Xoay 3D quanh implant - " + tag, ["Mao, IOS, xuong, tru implant va truc."])
    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    _fix_window()


def main():
    import slicer

    repo = _repo_root()
    out_dir = Path(_arg("--out") or (repo / "outputs" / "demo_video"))
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("IMPLANTVN_ROOT", str(repo))
    rec = Recorder(out_dir)
    slicer.util.selectModule("ImplantVN")
    _process()
    widget = slicer.modules.implantvn.widgetRepresentation().self()
    for key in ("r46", "r16"):
        _walk_case(key, widget, rec)
        rec.save()
        print("[WALK] %s: %d frames" % (key, len(rec.items)))


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        rc = 1
    try:
        import slicer

        if _arg("--no-exit") is None:
            slicer.util.exit(rc)
    except ImportError:
        pass
