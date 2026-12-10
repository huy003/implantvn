# -*- coding: utf-8 -*-
"""Kiem tra ca MAU THAT (BlueSky, an danh, chi noi bo) qua UI Slicer that, headless. Bo qua neu thieu bien moi truong.

    IVN_EXTERNAL_SAMPLES_DIR=<dir> LANG=C Slicer --no-splash --no-main-window \
        --additional-module-paths <repo>/slicer/ImplantVN --python-script scripts/slicer_real_sample_check.py --repo <repo>

Chi dung widget Qt that (combo, nut). ASCII-only: chuoi tieng Viet viet bang \\uXXXX.
"""
import os
import sys
import traceback
from pathlib import Path

ENV = "IVN_EXTERNAL_SAMPLES_DIR"
BANNER_PART = "NG\u01af\u1edcI TH\u1eacT"
T_LOAD = "ca demo (phantom"
T_REVIEW = "B\u1eaft \u0111\u1ea7u r\u00e0 so\u00e1t"
T_APPROVE = "Duy\u1ec7t b\u01b0\u1edbc n\u00e0y"
LOCKED = "thi\u1ebfu d\u1eef li\u1ec7u"


def _arg(name):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def _a(s):
    return s.encode("unicode_escape").decode("ascii")


def main():
    if not os.environ.get(ENV, "").strip():
        print("[REAL] SKIP: %s chua dat" % ENV)
        return
    import slicer
    from qt import QPushButton

    repo = Path(_arg("--repo") or Path(__file__).resolve().parents[1]).resolve()
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    rep = slicer.modules.implantvn.createNewWidgetRepresentation()
    shell = rep.self().shell_view
    root = shell.root_widget
    pump = slicer.app.processEvents

    def btn(parent, text):
        for b in parent.findChildren(QPushButton):
            if text in str(b.text):
                return b
        raise AssertionError("khong thay nut " + _a(text))

    combo = shell._demo_case_combo
    for key, n_meshes in (("real_lower", 2), ("real_upper", 2)):
        idx = combo.findData(key)
        if idx < 0:
            raise AssertionError("combo thieu muc " + key)
        combo.setCurrentIndex(idx)
        pump()
        btn(root, T_LOAD).click()
        pump()
        st = str(shell._status_label.text)
        if st.startswith("BLOCKED"):
            raise AssertionError("nap " + key + ": " + _a(st))
        banner = str(shell._demo_warning_label.text)
        if BANNER_PART not in banner:
            raise AssertionError("banner khong phai du lieu that: " + _a(banner))
        vols = slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode")
        models = [n for n in slicer.util.getNodesByClass("vtkMRMLModelNode") if key.upper() in n.GetName()]
        if not vols or len(models) != n_meshes:
            raise AssertionError("scene: volumes=%d models=%d (can %d)" % (len(vols), len(models), n_meshes))
        vol = [v for v in vols if key.upper() in v.GetName()][0]
        b = [0.0] * 6
        vol.GetBounds(b)
        print("[REAL] %s: volume dims=%s spacing=%s bounds=%s models=%d" % (
            key, vol.GetImageData().GetDimensions(), vol.GetSpacing(), [round(x, 1) for x in b], len(models)))
        # Buoc 1: ra soat + duyet bang nut that
        shell._clinician_input.setText("SYNTHETIC-REVIEWER-1")
        pump()
        btn(shell._step_stack.widget(0), T_REVIEW).click()
        pump()
        btn(shell._step_stack.widget(0), T_APPROVE).click()
        pump()
        if str(shell._status_label.text).startswith("BLOCKED"):
            raise AssertionError("duyet buoc 1: " + _a(str(shell._status_label.text)))
        # Buoc 2..9: bam phai hien ly do khoa, khong doi buoc
        for step in range(2, 10):
            sb = shell._step_buttons[step]
            sb.toggle()
            pump()
            st = str(shell._status_label.text)
            if LOCKED not in st or st.startswith("BLOCKED"):
                raise AssertionError("buoc %d khong neu ly do khoa: %s" % (step, _a(st)))
            if shell.session.current_step != 1:
                raise AssertionError("buoc %d khong duoc mo" % step)
        print("[REAL] %s: 8 buoc con lai deu khoa kem ly do; cuoi: %s" % (key, _a(str(shell._status_label.text))[:160]))
    print("[REAL] PASS")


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
