# -*- coding: utf-8 -*-
"""Click-through nhu nguoi dung trong Slicer that (headless), chi qua widget Qt that.

    LANG=C Slicer --no-splash --no-main-window --additional-module-paths <repo>/slicer/ImplantVN \
        --python-script scripts/slicer_full_clickthrough_check.py --repo <repo>

Chi dung .click()/.toggle()/setText tren nut/o that; khong goi session/gate.
PDF xuat vao thu muc tam (HOME tro ve thu muc tam), khong dung report.pdf cua bundle.
File ASCII-only (LANG=C): chuoi tieng Viet viet bang \\uXXXX.
"""
import os
import sys
import tempfile
import traceback
from pathlib import Path

ACTOR = "BAC-SI-TAI-MAY"  # khong con o nhap ma (Huy 11/12)
T_LOAD = "N\u1ea1p ca \u0111\u00e3 ch\u1ecdn"  # A11-15: nut nap ca da chon
T_REVIEW = "B\u1eaft \u0111\u1ea7u r\u00e0 so\u00e1t"
T_APPROVE = "Duy\u1ec7t b\u01b0\u1edbc n\u00e0y"
T_EXPORT = "Xu\u1ea5t b\u00e1o c\u00e1o PDF"
T_XNAV = "Xu\u1ea5t XNav (NGHI\u00caN C\u1ee8U)"  # A11-12
T_PANEL_APPROVE = "Duy\u1ec7t (Approve)"
T_DONE = "[\u0110\u00e3 duy\u1ec7t]"
T_SELECT = "Ch\u1ecdn"


def _arg(name):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def _ascii(s):
    return s.encode("unicode_escape").decode("ascii")


class Check:
    def __init__(self, slicer, shell):
        self.slicer, self.shell = slicer, shell
        self.statuses = []
        self.notes = []

    def pump(self):
        self.slicer.app.processEvents()

    def status(self):
        t = str(self.shell._status_label.text)
        self.statuses.append(t)
        return t

    def buttons(self, root):
        from qt import QPushButton  # noqa: F401  (PythonQt)

        return root.findChildren(QPushButton)

    def find_btn(self, root, text, exact=False):
        for b in self.buttons(root):
            t = str(b.text)
            if (t == text) if exact else (text in t):
                return b
        raise AssertionError("khong thay nut: " + _ascii(text))

    def click(self, btn):
        if not btn.enabled:
            raise AssertionError("nut dang tat: " + _ascii(str(btn.text)))
        btn.click()
        self.pump()

    def page(self, idx):
        return self.shell._step_stack.widget(idx - 1)

    def step_text(self, idx):
        return str(self.shell._step_buttons[idx].text)

    def click_step(self, idx):
        btn = self.shell._step_buttons[idx]
        if not btn.checked:
            btn.toggle()
        self.pump()


def run_case(ck, key, tmp_home):
    import qt

    shell = ck.shell
    root = shell.root_widget
    combo = shell._demo_case_combo
    idx = combo.findData(key)
    if idx < 0:
        raise AssertionError("combo khong co ca " + key)
    combo.setCurrentIndex(idx)
    ck.pump()
    ck.click(ck.find_btn(root, T_LOAD))
    st = ck.status()
    if st.startswith("BLOCKED"):
        raise AssertionError("nap ca loi: " + _ascii(st))
    assert shell._actor_id() == ACTOR, "o bac si khong tu chon san: %r" % shell._actor_id()
    ck.pump()

    # Negative: duyet Buoc 6 khi Buoc 5 con nhap -> Buoc 7 phai khoa va noi ro Buoc 5.
    # (Buoc 6 khong phu thuoc Buoc 5 nen duoc phep duyet; Buoc 7 can ca 5 va 6.)
    neg_done = False
    for step in range(1, 10):
        if step == 5 and not neg_done:
            # lam Buoc 6 truoc, bo qua Buoc 5
            ck.click_step(6)
            ck.click(ck.find_btn(ck.page(6), T_REVIEW))
            ck.click(ck.find_btn(ck.page(6), T_APPROVE))
            st = ck.status()
            if st.startswith("BLOCKED"):
                raise AssertionError("duyet Buoc 6 bi chan: " + _ascii(st))
            ck.click_step(7)  # nut Buoc 7 phai bam duoc va giai thich
            st = ck.status()
            if "B\u01b0\u1edbc 5" not in st or "kh\u00f3a" not in st:
                raise AssertionError("thong bao khoa Buoc 7 khong neu Buoc 5: " + _ascii(st))
            if "B\u01b0\u1edbc 6" in st.split("tr\u01b0\u1edbc", 1)[-1]:
                raise AssertionError("khong duoc neu Buoc 6 la chan: " + _ascii(st))
            ck.notes.append("NEG[%s]: %s" % (key, _ascii(st)))
            hint = str(shell._next_step_label.text)
            if "B\u01b0\u1edbc 5" not in hint:
                raise AssertionError("goi y buoc ke tiep sai: " + _ascii(hint))
            ck.notes.append("HINT[%s]: %s" % (key, _ascii(hint)))
            neg_done = True
            ck.click_step(5) if shell._step_buttons[5].enabled else None
        ck.click_step(step)
        if not shell._step_buttons[step].checked:
            raise AssertionError("khong chon duoc buoc %d: %s" % (step, _ascii(ck.status())))
        page = ck.page(step)
        if step == 6 and T_DONE in ck.step_text(6):
            continue  # da duyet trong ca negative
        ck.click(ck.find_btn(page, T_REVIEW))
        st = ck.status()
        if st.startswith("BLOCKED"):
            raise AssertionError("buoc %d rasoat: %s" % (step, _ascii(st)))
        if step == 8:
            panel = shell.decision_panel.panel_widget
            if panel is None:
                raise AssertionError("buoc 8: bang quyet dinh chua noi")
            table = panel._pareto_table
            sel = table.cellWidget(0, 0)
            if sel is None:
                raise AssertionError("buoc 8: khong co phuong an Pareto")
            ck.click(sel)
            ab = panel._approve_btn
            ck.notes.append("STEP8[%s]: pareto_first=%s approve_enabled=%s" % (key, _ascii(str(sel.text)), bool(ab.enabled)))
            if ab.enabled:
                ck.click(ab)
                ck.notes.append("STEP8[%s]: panel banner=%s" % (key, _ascii(str(panel._banners_label.text))))
            else:
                ck.notes.append("STEP8[%s]: approve DISABLED, banner=%s" % (key, _ascii(str(panel._banners_label.text))))
        ck.click(ck.find_btn(page, T_APPROVE))
        st = ck.status()
        if st.startswith("BLOCKED"):
            raise AssertionError("buoc %d duyet: %s" % (step, _ascii(st)))
        if step == 9:
            os.environ["HOME"] = tmp_home
            ck.click(ck.find_btn(page, T_EXPORT))
            st = ck.status()
            if st.startswith("BLOCKED"):
                raise AssertionError("xuat PDF: " + _ascii(st))
            ck.notes.append("PDF[%s]: %s" % (key, _ascii(st)))
            ck.click(ck.find_btn(page, T_XNAV))  # A11-12: xuat XNav NGHIEN CUU qua cung cong duyet
            st = ck.status()
            if st.startswith("BLOCKED") or "RESEARCH ONLY" not in st:
                raise AssertionError("xuat XNav: " + _ascii(st))
            ck.notes.append("XNAV[%s]: %s" % (key, _ascii(st)))
    for step in range(1, 10):
        if T_DONE not in ck.step_text(step):
            raise AssertionError("buoc %d chua [Da duyet]: %s" % (step, _ascii(ck.step_text(step))))
    ck.notes.append("[%s] 9/9 da duyet" % key)


def main():
    import slicer

    # A11-15: duong kiem dinh (audit) + phantom R46/R16 hien trong o chon ca, khong tu nap ca thuc.
    os.environ["IVN_SHOW_PHANTOM"] = "1"
    os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"

    repo = Path(_arg("--repo") or Path(__file__).resolve().parents[1]).resolve()
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    if slicer.util.mainWindow() is not None:
        slicer.util.selectModule("ImplantVN")
        rep = slicer.modules.implantvn.widgetRepresentation()
    else:
        rep = slicer.modules.implantvn.createNewWidgetRepresentation()
    shell = rep.self().shell_view
    shell.set_workflow_mode("audit")  # A11-15: chuoi khoa + duyet tung buoc
    assert shell.session.workflow_mode == "audit"
    ck = Check(slicer, shell)
    tmp = tempfile.mkdtemp(prefix="ivn_clickthrough_")
    for key in ("r46", "r16"):
        sub = os.path.join(tmp, key)
        os.makedirs(sub)
        run_case(ck, key, sub)
    bad = [s for s in ck.statuses if s.startswith("BLOCKED")]
    if bad:
        raise AssertionError("co dong BLOCKED: " + _ascii(bad[0]))
    pdfs = list(Path(tmp).rglob("*.pdf"))
    if len(pdfs) < 2:
        raise AssertionError("thieu PDF trong thu muc tam: %s" % pdfs)
    for n in ck.notes:
        print("[CLICK] " + n)
    print("[CLICK] PASS pdfs=%d tmp=%s" % (len(pdfs), tmp))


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
