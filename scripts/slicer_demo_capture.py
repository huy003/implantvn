# -*- coding: utf-8 -*-
"""Chup anh man hinh demo ImplantVN (phantom R46/R16) trong 3D Slicer CO cua so chinh.

Chay (ASCII only, doc duoc boi --python-script):
    Slicer --python-script scripts/slicer_demo_capture.py [--repo <repo>] [--out <dir>]

Nap lan luot ca R46 va R16 qua module ImplantVN (cung duong nap voi nut "Nap ca demo"),
dat layout Four-Up (3D + MPR), canh slice vao platform implant, roi luu anh vao
outputs/demo_screens/. Cac node 3D duoc bat het chi de chup (bo qua cong duyet);
thao tac that van phai duyet tung buoc. Phantom tong hop - khong dung lam sang.
Neu Slicer thieu matplotlib: chay scripts/build_demo_bundles.py ngoai Slicer truoc
(bundle o outputs/demo_bundles/, hoac IMPLANTVN_DEMO_BUNDLE_DIR).
"""
import os
import sys
import traceback
from pathlib import Path


def _arg(name, default=None):
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
    return default


def _repo_root():
    cand = _arg("--repo") or os.environ.get("IMPLANTVN_ROOT")
    if cand:
        return Path(cand).expanduser().resolve()
    here = globals().get("__file__")
    if here:
        return Path(here).resolve().parents[1]
    return Path.cwd()


def _process(n=5):
    import slicer

    for _ in range(n):
        slicer.app.processEvents()
    slicer.util.forceRenderAllViews()
    slicer.app.processEvents()


def _grab_widget(widget, path):
    pix = widget.grab()
    return bool(pix.save(str(path)))


def _capture_case(key, widget, out_dir):
    import slicer
    import vtk  # noqa: F401
    from ImplantVNLib.logic.mrml_bridge import points_lps_to_ras

    # Chon ca qua chinh o chon trong UI roi bam nut nap (cung duong voi nguoi dung).
    widget.shell_view.select_demo_case(key)
    if str(widget.shell_view._demo_case_combo.currentData) != key:
        raise RuntimeError("o chon ca khong dat duoc %s" % key)
    widget.shell_view.load_selected_demo()
    if widget.logic.session.demo_bundle is None:
        raise RuntimeError("nap ca %s that bai (xem thanh trang thai)" % key)
    widget.shell_view.refresh()
    if str(widget.shell_view._demo_case_combo.currentData) != key:
        raise RuntimeError("o chon ca khong dong bo voi ca dang nap")
    session = widget.logic.session
    refs = session.demo_scene
    bundle = session.demo_bundle
    # Chi de chup: hien moi nhom node (bo qua cong duyet), khong duyet thay bac si.
    refs.apply_gate_visibility(lambda _step: True)
    seg = refs.segmentation_node
    seg.GetDisplayNode().SetVisibility(1)
    seg.GetDisplayNode().SetVisibility3D(True)

    lm = slicer.app.layoutManager()
    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    slicer.util.setSliceViewerLayers(background=refs.volume_node, fit=True)
    plat_ras = points_lps_to_ras([list(bundle.selected_implant.platform_lps)])[0]
    slicer.modules.markups.logic().JumpSlicesToLocation(
        float(plat_ras[0]), float(plat_ras[1]), float(plat_ras[2]), True
    )
    view3d = lm.threeDWidget(0).threeDView()
    view3d.resetFocalPoint()
    view3d.resetCamera()
    _process()

    paths = {}
    p = out_dir / ("demo_%s_fourup_window.png" % key)
    if not _grab_widget(slicer.util.mainWindow(), p):
        raise RuntimeError("khong luu duoc anh cua so chinh: %s" % p)
    paths["window"] = p

    import ScreenCapture

    cap = ScreenCapture.ScreenCaptureLogic()
    p3 = out_dir / ("demo_%s_3d.png" % key)
    cap.captureImageFromView(view3d, str(p3))
    paths["3d"] = p3
    for color in ("Red", "Green", "Yellow"):
        sw = lm.sliceWidget(color)
        ps = out_dir / ("demo_%s_slice_%s.png" % (key, color.lower()))
        cap.captureImageFromView(sw.sliceView(), str(ps))
        paths[color.lower()] = ps
    return paths


def main():
    import slicer

    repo = _repo_root()
    out_dir = Path(_arg("--out") or (repo / "outputs" / "demo_screens"))
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = repo / "slicer" / "ImplantVN"
    for p in (str(ext), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("IMPLANTVN_ROOT", str(repo))

    slicer.util.selectModule("ImplantVN")
    _process()
    widget = slicer.modules.implantvn.widgetRepresentation().self()
    results = {}
    for key in ("r46", "r16"):
        results[key] = _capture_case(key, widget, out_dir)
        print("[CAPTURE] %s: %s" % (key, ", ".join(str(v) for v in results[key].values())))
    return results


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
