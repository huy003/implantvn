# -*- coding: utf-8 -*-
"""A11-16: do ghep tu dong IOS-CBCT tren ca that trong Slicer (thoi gian tung giai doan + anh).

Chay (ASCII only):
    IMPLANTVN_DEMO_BUNDLE_DIR=<demo_bundles> Slicer --no-splash --additional-module-paths <repo>/slicer/ImplantVN \
        --python-script scripts/slicer_auto_reg_check.py --out <dir> [--cases real_lower,real_upper]
Anh co the chua hinh anh benh nhan noi bo: chi ghi vao thu muc --out ngoai repo.
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path


def _arg(name, default=None):
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
    return default


def _process(n=8, ms=400):
    import qt
    import slicer

    for _ in range(n):
        slicer.app.processEvents()
    slicer.util.forceRenderAllViews()
    loop = qt.QEventLoop()
    qt.QTimer.singleShot(ms, loop.quit)
    loop.exec_()
    slicer.app.processEvents()
    slicer.util.forceRenderAllViews()


def _grab(widget, path):
    if not widget.grab().save(str(path)):
        raise RuntimeError("khong luu duoc anh %s" % path)
    return str(path)


def _prepare_view(panel, centre_ras):
    """Chi hien rang (phan doan) + IOS cua ham dang ghep; IOS hien ca trong lat cat 2D (giao tuyen)."""
    import slicer

    refs = panel.session.demo_scene
    for n in refs.mesh_nodes:
        n.GetDisplayNode().SetVisibility(n is panel._model)
    d = panel._model.GetDisplayNode()
    d.SetSliceIntersectionVisibility(True)
    d.SetSliceIntersectionThickness(3)
    d.SetColor(1.0, 0.1, 0.1)
    d.SetOpacity(1.0)
    seg = refs.segmentation_node
    if seg is not None:
        sd = seg.GetDisplayNode()
        segm = seg.GetSegmentation()
        for i in range(segm.GetNumberOfSegments()):
            sid = segm.GetNthSegmentID(i)
            sd.SetSegmentVisibility(sid, "teeth" in segm.GetNthSegment(i).GetName().lower())
        sd.SetOpacity(0.5)
        sd.SetOpacity2DFill(0.0)
        sd.SetOpacity2DOutline(1.0)


def _shots(case, out_dir, tag, centre_ras, panel=None):
    import slicer

    lm = slicer.app.layoutManager()
    shots = {}
    if panel is not None:
        _prepare_view(panel, centre_ras)
    w3 = lm.threeDWidget(0).threeDView()
    cam = w3.renderWindow().GetRenderers().GetFirstRenderer().GetActiveCamera()
    cam.SetFocalPoint(*centre_ras)
    cam.SetPosition(centre_ras[0], centre_ras[1], centre_ras[2] + 250.0)   # nhin tu tren xuong
    cam.SetViewUp(0, 1, 0)
    w3.renderWindow().GetRenderers().GetFirstRenderer().ResetCameraClippingRange()
    for name in ("Red", "Yellow", "Green"):
        sn = lm.sliceWidget(name).sliceLogic().GetSliceNode()
        sn.SetSliceVisible(False)
        if name == "Red":
            sn.SetSliceOffset(centre_ras[2])
        elif name == "Green":
            sn.SetSliceOffset(centre_ras[1])
        else:
            sn.SetSliceOffset(centre_ras[0])
    _process()
    for name in ("Red", "Yellow", "Green"):
        shots[name] = _grab(lm.sliceWidget(name), out_dir / ("%s_%s_%s.png" % (case, tag, name)))
    shots["3D"] = _grab(lm.threeDWidget(0), out_dir / ("%s_%s_3D.png" % (case, tag)))
    shots["window"] = _grab(slicer.util.mainWindow(), out_dir / ("%s_%s_window.png" % (case, tag)))
    return shots


def main():
    import slicer

    repo = Path(__file__).resolve().parents[1]
    out_dir = Path(_arg("--out", "/tmp/a1116_shots"))
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("IMPLANTVN_ROOT", str(repo))
    slicer.util.selectModule("ImplantVN")
    _process()
    widget = slicer.modules.implantvn.widgetRepresentation().self()
    widget.applyPanelWidth()
    shell = widget.shell_view
    shell.set_workflow_mode(_arg("--mode", "demo"))
    _process()
    report = {}
    for key in [c.strip() for c in _arg("--cases", "real_lower,real_upper").split(",") if c.strip()]:
        shell.select_demo_case(key)
        t0 = time.perf_counter()
        shell.open_case(key, async_load=False)           # che do demo: bang Buoc 4 tu de xuat mot lan/ca
        panel = shell.reg_panel
        if getattr(panel, "auto_busy", False) and hasattr(panel, "wait_auto"):
            panel.wait_auto()
        t_open = time.perf_counter() - t0
        _process(ms=900)
        prop = panel.last_proposal
        entry = {"open_case_total_s": round(t_open, 2)}
        if prop is None:
            entry["error"] = str(panel._status.text)
        else:
            entry.update({
                "status": prop.status, "reasons": list(prop.reasons), "method": prop.method,
                "seconds": {k: round(v, 2) for k, v in prop.seconds.items()},
                "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in prop.metrics.items()
                            if k not in ("branches", "ios_extent_mm")},
                "branches": prop.metrics.get("branches"),
                "pose": None if prop.best_candidate is None else [[round(float(x), 4) for x in r] for r in prop.best_candidate],
            })
            bundle = panel._bundle
            centre = None
            if panel._model is not None:
                b = [0.0] * 6
                panel._model.GetRASBounds(b)
                centre = [(b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2]
                entry["model_ras_bounds"] = [round(x, 1) for x in b]
            entry["status_text"] = str(panel._status.text)
            if centre is not None:
                entry["shots_aligned"] = _shots(key, out_dir, "aligned", centre, panel)
                # doi chung: go transform de thay IOS khi CHUA ghep (hoan tac duoc)
                panel._model.SetAndObserveTransformNodeID(None)
                _process()
                entry["shots_unaligned"] = _shots(key, out_dir, "unaligned", centre, panel)
                panel._model.SetAndObserveTransformNodeID(panel._transform_node.GetID())
                _process()
        report[key] = entry
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=True, indent=1), encoding="utf-8")
    print("[AUTOREG] " + json.dumps(report, ensure_ascii=True))


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        rc = 1
    try:
        import slicer

        if "--no-exit" not in sys.argv:
            slicer.util.exit(rc)
    except ImportError:
        pass
