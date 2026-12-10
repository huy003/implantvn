# -*- coding: utf-8 -*-
"""Kiem tra trong Slicer that: nap R46 -> Buoc 8 -> nap R16 -> Buoc 8 chi con 1 bang quyet dinh (R16).

    LANG=C Slicer --no-splash --no-main-window --additional-module-paths <repo>/slicer/ImplantVN \
        --python-script scripts/slicer_panel_rebind_check.py --repo <repo>
Can bundle demo (scripts/build_demo_bundles.py hoac IMPLANTVN_DEMO_BUNDLE_DIR). Thoat 0 neu dat.
"""
import os
import sys
import traceback
from pathlib import Path


def _arg(name):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def _walk_to_step8(shell, session, key):
    import slicer

    shell.select_demo_case(key)
    shell.load_selected_demo()
    if session.demo_bundle is None or session.demo_bundle.case_key != key:
        raise RuntimeError("nap ca %s that bai: %s" % (key, shell._status_label.text))
    shell._clinician_input.setText("SYNTHETIC-REVIEWER-1")
    for i in range(1, 8):
        shell._on_select_step(i)
        shell._on_begin_review(i)
        shell._on_approve_step(i)
    shell.refresh()
    shell._on_select_step(8)
    for _ in range(5):
        slicer.app.processEvents()
    if session.current_step != 8:
        raise AssertionError("khong mo duoc Buoc 8: " + str(shell._status_label.text))


def _panel_report(shell):
    import qt
    import slicer

    for _ in range(5):
        slicer.app.processEvents()
    root = shell.decision_panel.widget
    tables = root.findChildren(qt.QTableWidget)
    texts = [str(l.text) for l in root.findChildren(qt.QLabel)]
    for t in tables:
        for r in range(t.rowCount):
            for c in range(t.columnCount):
                it = t.item(r, c)
                if it is not None:
                    texts.append(str(it.text()))
    n_panels = len([w for w in root.children() if w.metaObject().className() == "QWidget"])
    return tables, texts, n_panels


def main():
    import slicer

    repo = Path(_arg("--repo") or os.environ.get("IMPLANTVN_ROOT") or Path(__file__).resolve().parents[1]).resolve()
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if slicer.util.mainWindow() is not None:
        slicer.util.selectModule("ImplantVN")
        rep = slicer.modules.implantvn.widgetRepresentation()
    else:
        rep = slicer.modules.implantvn.createNewWidgetRepresentation()
    widget = rep.self()
    shell, session = widget.shell_view, widget.logic.session

    _walk_to_step8(shell, session, "r46")
    t46, texts46, _ = _panel_report(shell)
    if not any("R46" in t for t in texts46):
        raise AssertionError("bang R46 khong chua R46 (kiem tra sai)")
    shell._on_approve_step(8)
    shell._on_select_step(9)
    shell._on_approve_step(9)

    _walk_to_step8(shell, session, "r16")
    tables, texts, n_panels = _panel_report(shell)
    stale = [t for t in texts if "R46" in t]
    n_cfg = len([t for t in texts if "Config" in t or "config" in t])
    if stale:
        raise AssertionError("con noi dung R46: %r" % stale[:3])
    if not any("R16" in t for t in texts):
        raise AssertionError("khong thay noi dung R16")
    if n_cfg > 1:
        raise AssertionError("co %d dong Config (>1)" % n_cfg)
    if len(tables) != len(t46):
        raise AssertionError("so bang R16 (%d) khac so bang 1 panel R46 (%d): nhan doi?" % (len(tables), len(t46)))
    print("[REBIND] PASS tables=%d (R46 truoc do: %d) panel_children=%d stale_R46=0" % (len(tables), len(t46), n_panels))


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        rc = 1
    try:
        import slicer

        slicer.util.exit(rc)
    except ImportError:
        pass
