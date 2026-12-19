# -*- coding: utf-8 -*-
"""Chup anh cua so chinh ImplantVN (CO main window) + do ti le dien tich cac khung nhin.

Chay (ASCII only):
    IMPLANTVN_NO_AUTOLOAD=1 Slicer --no-splash --additional-module-paths <repo>/slicer/ImplantVN \
        --python-script scripts/slicer_demo_capture.py --out <dir> [--cases real_lower,real_upper]
        [--mode demo|audit] [--steps 3,5,7] [--phantom] [--no-exit]

Voi moi ca: chon qua o chon ca + nut mo ca (cung duong nguoi dung), cho dung hinh, luu anh
cua so chinh, roi (neu co --steps) bam tung nut buoc va chup tiep. In JSON do hinh hoc:
panel_fraction (be rong panel/cua so) va views_fraction (3D + 3 MPR / dien tich cua so).
Anh co the chua hinh anh benh nhan noi bo: chi ghi vao thu muc --out ngoai repo. Che do demo
KHONG duyet gi. Phantom R46/R16 chi hien khi co --phantom (IVN_SHOW_PHANTOM=1).
"""
import json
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


def _flag(name):
    return name in sys.argv


def _repo_root():
    cand = _arg("--repo") or os.environ.get("IMPLANTVN_ROOT")
    if cand:
        return Path(cand).expanduser().resolve()
    here = globals().get("__file__")
    return Path(here).resolve().parents[1] if here else Path.cwd()


def _process(n=8, ms=300):
    import qt
    import slicer

    for _ in range(n):
        slicer.app.processEvents()
    slicer.util.forceRenderAllViews()
    # cho cac timer 0 ms (refresh gop) + render
    loop = qt.QEventLoop()
    qt.QTimer.singleShot(ms, loop.quit)
    loop.exec_()
    slicer.app.processEvents()
    slicer.util.forceRenderAllViews()


def _geometry():
    """Ti le be rong panel va dien tich 4 khung nhin so voi cua so chinh (toa do man hinh)."""
    import qt
    import slicer

    win = slicer.util.mainWindow()
    lm = slicer.app.layoutManager()
    wrect = (win.mapToGlobal(qt.QPoint(0, 0)).x(), win.mapToGlobal(qt.QPoint(0, 0)).y(), win.width, win.height)
    dock = win.findChild("QDockWidget", "PanelDockWidget")
    panel_w = dock.width if dock is not None and dock.isVisible() else 0
    views = [lm.threeDWidget(0)] + [lm.sliceWidget(n) for n in ("Red", "Yellow", "Green")]
    area = sum(v.width * v.height for v in views if v is not None and v.isVisible())
    return {
        "window": [win.width, win.height],
        "panel_width_px": int(panel_w),
        "panel_fraction": round(panel_w / float(win.width), 4),
        "views_area_fraction": round(area / float(win.width * win.height), 4),
        "view_sizes": {
            n: [v.width, v.height] for n, v in zip(("3D", "Red", "Yellow", "Green"), views) if v is not None
        },
    }


def _save(path):
    import slicer

    pix = slicer.util.mainWindow().grab()
    if not pix.save(str(path)):
        raise RuntimeError("khong luu duoc anh: %s" % path)
    return str(path)


def _open_case(shell, key):
    shell.select_demo_case(key)
    if str(shell._demo_case_combo.currentData) != key:
        raise RuntimeError("o chon ca khong co %s" % key)
    shell.session.demo_bundle = None if shell.session.demo_bundle is None else shell.session.demo_bundle
    shell.open_case(key, async_load=False)
    if shell.session.demo_bundle is None or shell.session.demo_bundle.case_key != key:
        raise RuntimeError("nap ca %s that bai: %s" % (key, shell._status_label.text))


def main():
    import slicer

    repo = _repo_root()
    out_dir = Path(_arg("--out") or (repo / "outputs" / "demo_screens"))
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
    if _flag("--phantom"):
        os.environ["IVN_SHOW_PHANTOM"] = "1"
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
    steps = [int(s) for s in (_arg("--steps", "") or "").split(",") if s.strip()]
    report = {}
    for key in [c.strip() for c in (_arg("--cases", "real_lower") or "").split(",") if c.strip()]:
        _open_case(shell, key)
        _process(ms=900)
        shots = {"load": _save(out_dir / ("%s_%s_load.png" % (key, shell.session.workflow_mode)))}
        geo = _geometry()
        for st in steps:
            btn = shell._step_buttons[st]
            if not btn.checked:
                btn.toggle()
            _process()
            shots["step%d" % st] = _save(out_dir / ("%s_%s_step%d.png" % (key, shell.session.workflow_mode, st)))
        approved = [i for i in range(1, 10) if shell.session.gate.step_status(i).state == "approved"]
        report[key] = {"shots": shots, "geometry": geo, "approved_steps": approved,
                       "status": str(shell._status_label.text)[:160]}
    print("[CAPTURE] " + json.dumps(report, ensure_ascii=True))
    return report


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        rc = 1
    try:
        import slicer

        if not _flag("--no-exit"):
            slicer.util.exit(rc)
    except ImportError:
        pass
