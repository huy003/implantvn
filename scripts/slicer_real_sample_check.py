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
T_CONFIRM = "X\u00e1c nh\u1eadn v\u1ecb tr\u00ed m\u1ea5t r\u0103ng"
T_NOT_APPROVED = "tr\u01b0\u1edbc khi duy\u1ec7t"
T_DONE = "[\u0110\u00e3 duy\u1ec7t]"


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
        # Buoc 1..3 bang nut that; Buoc 2 can bac si xac nhan FDI (script tu nhan la bac si demo SYNTHETIC-REVIEWER-1)
        shell._clinician_input.setText("SYNTHETIC-REVIEWER-1")
        pump()

        def do_step(step):
            sb = shell._step_buttons[step]
            if not sb.checked:
                sb.toggle()
            pump()
            if shell.session.current_step != step:
                raise AssertionError("khong mo duoc buoc %d: %s" % (step, _a(str(shell._status_label.text))))
            page = shell._step_stack.widget(step - 1)
            btn(page, T_REVIEW).click()
            pump()
            if step == 2:
                import re
                label = str(shell._real_fdi_label.text)
                m = re.search(r"-> FDI (\d\d)", label)
                print("[REAL] %s: buoc 2 goi y: %s" % (key, _a(label[:240])))
                if not m:
                    raise AssertionError("khong co goi y FDI de bac si xac nhan")
                shell._real_fdi_combo.setCurrentIndex(shell._real_fdi_combo.findData(int(m.group(1))))
                pump()
                btn(page, T_CONFIRM).click()
                pump()
            btn(page, T_APPROVE).click()
            pump()
            st = str(shell._status_label.text)
            if st.startswith("BLOCKED") or T_NOT_APPROVED in st:
                raise AssertionError("duyet buoc %d: %s" % (step, _a(st)))

        for step in (1, 2, 3):
            do_step(step)
        # Buoc 4..9: bam phai hien ly do khoa, khong doi buoc
        for step in range(4, 10):
            sb = shell._step_buttons[step]
            sb.toggle()
            pump()
            st = str(shell._status_label.text)
            if LOCKED not in st or st.startswith("BLOCKED"):
                raise AssertionError("buoc %d khong neu ly do khoa: %s" % (step, _a(st)))
            if shell.session.current_step != 3:
                raise AssertionError("buoc %d khong duoc mo" % step)
            print("[REAL] %s: Buoc %d khoa: %s" % (key, step, _a(st)[:230]))
        done = [i for i in range(1, 10) if T_DONE in str(shell._step_buttons[i].text)]
        print("[REAL] %s: DA DUYET %d/9 buoc: %s" % (key, len(done), done))
        if done != [1, 2, 3]:
            raise AssertionError("ket qua duyet khong nhu mong doi: %s" % done)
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
