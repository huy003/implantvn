# -*- coding: utf-8 -*-
"""Kiem tra trong Slicer that: btn.toggle() (nhu AXPress) tren nut Buoc 2 doi buoc hien tai thanh 2.

    LANG=C Slicer --no-splash --no-main-window --additional-module-paths <repo>/slicer/ImplantVN \
        --python-script scripts/slicer_step_toggle_check.py --repo <repo>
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


def main():
    import slicer

    repo = Path(_arg("--repo") or os.environ.get("IMPLANTVN_ROOT") or Path(__file__).resolve().parents[1]).resolve()
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if slicer.util.mainWindow() is not None:
        slicer.util.selectModule("ImplantVN")
        rep = slicer.modules.implantvn.widgetRepresentation()
    else:  # headless --no-main-window: tao widget rieng
        rep = slicer.modules.implantvn.createNewWidgetRepresentation()
    widget = rep.self()
    shell, session = widget.shell_view, widget.logic.session
    shell.select_demo_case("r46")
    shell.load_selected_demo()
    if session.demo_bundle is None:
        raise RuntimeError("nap ca that bai: " + str(shell._status_label.text))
    shell._clinician_input.setText("SYNTHETIC-REVIEWER-1")
    btn2 = shell._step_buttons[2]
    # Truoc khi duyet Buoc 1: Buoc 2 bi khoa -> nut disabled, khong doi buoc.
    if session.current_step != 1:
        raise AssertionError("buoc dau phai la 1")
    shell._on_begin_review(1)
    shell._on_approve_step(1)
    shell.refresh()
    if not btn2.enabled:
        raise AssertionError("nut Buoc 2 phai mo sau khi duyet Buoc 1")
    btn2.toggle()
    if session.current_step != 2:
        raise AssertionError("toggle() khong doi buoc: current_step=%s" % session.current_step)
    if not btn2.checked or shell._step_buttons[1].checked:
        raise AssertionError("trang thai checked khong dong bo")
    btn2.toggle()  # bam lai nut dang chon
    if session.current_step != 2 or not btn2.checked:
        raise AssertionError("bam lai nut dang chon phai giu chon")
    print("[TOGGLE] PASS current_step=%d checked=%s" % (session.current_step, btn2.checked))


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
