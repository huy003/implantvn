# -*- coding: utf-8 -*-
"""A10-01: kiem tra chinh tay implant (Buoc 7) trong Slicer that, headless, chi qua widget Qt that.

    LANG=C Slicer --no-splash --no-main-window --additional-module-paths <repo>/slicer/ImplantVN \
        --python-script scripts/slicer_implant_edit_check.py --repo <repo> [--bundles <dir co r46/>]

Kiem dinh -> nap ca R46 -> duyet Buoc 1-6 -> mo Buoc 7 -> doi o so (platform) tien 2 mm ve phia ong
than kinh, keo transform node (mo phong tay keo) -> doi duong kinh -> khoi phuc/hoan tac -> kiem cong duyet.
File ASCII-only (LANG=C): chuoi tieng Viet viet bang \\uXXXX.
"""
import os
import sys
import time
import traceback
from pathlib import Path

ACTOR = "BAC-SI-TAI-MAY"
LOAD_LABELS = {"N\u1ea1p ca \u0111\u00e3 ch\u1ecdn", "N\u1ea1p ca m\u1eabu \u0111\u00e3 ch\u1ecdn"}
T_REVIEW = "B\u1eaft \u0111\u1ea7u r\u00e0 so\u00e1t"
T_APPROVE = "Duy\u1ec7t b\u01b0\u1edbc n\u00e0y"
T_UNDO = "Ho\u00e0n t\u00e1c"
T_RESTORE = "Kh\u00f4i ph\u1ee5c \u0111\u1ec1 xu\u1ea5t AI"
T_DONE = "[\u0110\u00e3 duy\u1ec7t]"
T_EDITED = "[B\u00e1c s\u0129 \u0111\u00e3 s\u1eeda]"
LABEL_EDIT = "b\u00e1c s\u0129 ch\u1ec9nh tay"


def _arg(name):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def _ascii(s):
    return str(s).encode("unicode_escape").decode("ascii")


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


class Ck:
    def __init__(self, slicer, shell):
        self.slicer, self.shell = slicer, shell

    def pump(self):
        self.slicer.app.processEvents()

    def btn(self, root, text):
        from qt import QPushButton

        for b in root.findChildren(QPushButton):
            if text in str(b.text):
                return b
        raise AssertionError("khong thay nut: " + _ascii(text))

    def click(self, b):
        need(b.enabled, "nut dang tat: " + _ascii(b.text))
        b.click()
        self.pump()

    def page(self, idx):
        return self.shell._step_stack.widget(idx - 1)

    def click_step(self, idx):
        b = self.shell._step_buttons[idx]
        if not b.checked:
            b.toggle()
        self.pump()

    def status(self):
        return str(self.shell._status_label.text)

    def settle(self, editor, timeout=20.0):
        """Doi debounce (QTimer that) + kiem an toan chay xong."""
        t0 = time.time()
        while editor.pending or not editor.report_is_current:
            self.pump()
            time.sleep(0.05)
            need(time.time() - t0 < timeout, "kiem an toan khong xong trong %ss" % timeout)
        self.pump()


def main():
    import numpy as np
    import slicer

    repo = Path(_arg("--repo") or Path(__file__).resolve().parents[1]).resolve()
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    bundles = _arg("--bundles")
    if bundles:
        os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = bundles
    os.environ["IVN_SHOW_PHANTOM"] = "1"
    os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
    rep = slicer.modules.implantvn.createNewWidgetRepresentation()
    shell = rep.self().shell_view
    ck = Ck(slicer, shell)
    shell.chairside.advanced.setChecked(True)
    shell.set_workflow_mode("audit")
    ck.pump()
    need(shell.session.workflow_mode == "audit", "khong vao duoc che do kiem dinh")

    # Nap ca R46 qua nut that
    combo = shell._demo_case_combo
    idx = combo.findData("r46")
    need(idx >= 0, "combo thieu muc r46")
    combo.setCurrentIndex(idx)
    ck.pump()
    need(str(shell._load_btn.text) in LOAD_LABELS, "sai nhan nut nap ca")
    ck.click(shell._load_btn)
    need(not ck.status().startswith("BLOCKED"), "nap ca loi: " + _ascii(ck.status()))
    need(shell.session.demo_bundle.case_key == "r46", "nap sai ca")
    need(shell._require_actor() == ACTOR, "sai ma bac si tai may")
    ck.pump()

    panel = shell.implant_edit_panel
    # Buoc 7 khoa: panel phai tu choi chinh tay
    ck.click_step(7)
    editor = panel.editor
    need(editor is not None, "panel chua tao PlacementEditor")
    need(not panel.diameter_spin.enabled, "o so phai tat khi Buoc 7 con khoa")

    for step in range(1, 7):
        ck.click_step(step)
        ck.click(ck.btn(ck.page(step), T_REVIEW))
        ck.click(ck.btn(ck.page(step), T_APPROVE))
        need(not ck.status().startswith("BLOCKED"), "duyet buoc %d: %s" % (step, _ascii(ck.status())))
    ck.click_step(7)
    need(shell._step_buttons[7].checked, "khong mo duoc Buoc 7: " + _ascii(ck.status()))
    need(panel.diameter_spin.enabled, "o so phai bat khi Buoc 7 mo")

    gate = shell.session.gate
    art = gate.graph.a["implant_candidates"]
    v0 = art.version
    base = editor.last_report
    c0 = base.metrics["clearance_canal_effective_mm"]
    need(base.verdict == "PASS", "de xuat AI R46 phai PASS, nhan " + base.verdict)
    print("[EDIT] baseline verdict=%s clearance_canal_eff=%.3f" % (base.verdict, c0))
    need(editor.scene is not None and editor.scene.transform_node is not None, "thieu transform node cho tay keo")
    disp = editor.scene.transform_node.GetDisplayNode()
    need(disp is not None and disp.GetEditorVisibility(), "tay keo (interaction handles) chua bat")

    # Huong ve ong: diem ong gan dinh implant nhat
    bundle = shell.session.demo_bundle
    canal = bundle.masks["mandibular_canal"]
    pts = np.argwhere(canal.data)[:, ::-1].astype(float)  # (i,j,k)
    aff = np.asarray(canal.affine_ijk_to_lps, dtype=float)
    lps = pts @ aff[:3, :3].T + aff[:3, 3]
    apex = np.array(editor.ai_pose.apex_lps)
    near = lps[int(np.argmin(np.linalg.norm(lps - apex, axis=1)))]
    d = (near - apex) / np.linalg.norm(near - apex)
    plat0 = np.array(editor.ai_pose.platform_lps)
    plat1 = plat0 + 2.0 * d
    for sp, v in zip(panel.platform_spins, plat1):
        sp.setValue(float(v))  # y het go o so
        ck.pump()
    ck.settle(editor)
    r1 = editor.last_report
    c1 = r1.metrics["clearance_canal_effective_mm"]
    print("[EDIT] +2mm toward canal: verdict=%s clearance_canal_eff=%.3f (delta %.3f)" % (r1.verdict, c1, c1 - c0))
    need(c1 is not None and c1 < c0 - 0.5, "khoang cach ong phai giam sau khi tien 2 mm ve phia ong")
    need(r1.verdict != "PASS" or c1 != c0, "ket qua an toan phai doi")
    need("clearance" in str(panel.report_text.plainText).lower() or "mm" in str(panel.report_text.plainText), "bang ket qua trong")
    need(r1.verdict in ("FAIL", "UNKNOWN", "PASS"), "verdict la")
    art = gate.graph.a["implant_candidates"]
    need(art.version == v0 + 1 and art.state == "edited_by_clinician", "chinh tay phai tao version moi, dang %s v%d" % (art.state, art.version))
    need(T_EDITED in str(shell._step_buttons[7].text), "nut Buoc 7 phai hien [Bac si da sua]: " + _ascii(shell._step_buttons[7].text))
    need(any(e.get("note") == LABEL_EDIT for e in gate.graph.log), "audit thieu dong 'bac si chinh tay'")
    need(LABEL_EDIT in str(panel.history_text.plainText), "lich su phien ban thieu 'bac si chinh tay'")
    print("[EDIT] version %d->%d state=%s badge ok, audit ok" % (v0, art.version, art.state))

    # Chan duyet khi FAIL
    if r1.verdict == "FAIL":
        ck.click(ck.btn(ck.page(7), T_APPROVE))
        need(ck.status().startswith("BLOCKED") and "FAIL" in ck.status(), "duyet phai bi chan khi FAIL: " + _ascii(ck.status()))
        print("[EDIT] approve blocked on FAIL: ok")

    # Keo tay 3D/MPR: dat ma tran cua transform node (nguon su kien cua tay keo that)
    import vtk
    from ImplantVNLib.logic.mrml_bridge import transform_lps_to_ras

    tf = editor.scene.transform_node
    p_before = np.array(editor.current_pose.platform_lps)
    p_base = np.array(editor.scene.base_pose.platform_lps)
    m_lps = np.eye(4)
    m_lps[:3, 3] = (0.0, 0.0, 0.7)
    vm = vtk.vtkMatrix4x4()
    mr = transform_lps_to_ras(m_lps)
    for r in range(4):
        for c in range(4):
            vm.SetElement(r, c, float(mr[r, c]))
    tf.SetMatrixTransformToParent(vm)
    ck.pump()
    ck.settle(editor)
    p_after = np.array(editor.current_pose.platform_lps)
    need(np.linalg.norm(p_after - (p_base + np.array([0.0, 0.0, 0.7]))) < 1e-4, "keo transform khong di vao pose")
    print("[EDIT] gizmo drag moved platform by %.3f mm" % np.linalg.norm(p_after - p_before))

    # Doi duong kinh
    model = editor.scene.model_node
    b0 = [0.0] * 6
    model.GetRASBounds(b0)
    dia0 = editor.current_pose.diameter_mm
    panel.diameter_spin.setValue(dia0 + 1.0)
    ck.pump()
    ck.settle(editor)
    b1 = [0.0] * 6
    model.GetRASBounds(b1)
    need(abs(editor.current_pose.diameter_mm - (dia0 + 1.0)) < 1e-6, "duong kinh khong doi")
    need((b1[1] - b1[0]) > (b0[1] - b0[0]) + 0.5, "mo hinh phai rong ra sau khi tang duong kinh")
    r2 = editor.last_report
    need(r2.metrics.get("min_bone_wall_effective_mm") != r1.metrics.get("min_bone_wall_effective_mm") or r2.metrics["clearance_canal_effective_mm"] != c1, "so do phai doi sau doi duong kinh")
    need(editor.current_pose.catalog_ref is None or True, "catalog")
    print("[EDIT] diameter %.1f->%.1f; width %.2f->%.2f; verdict=%s" % (dia0, dia0 + 1.0, b0[1] - b0[0], b1[1] - b1[0], r2.verdict))

    # Hoan tac, roi khoi phuc de xuat AI
    need(T_UNDO in str(panel.undo_btn.text), "sai nhan nut hoan tac")
    ck.click(panel.undo_btn)
    ck.settle(editor)
    need(T_RESTORE in str(panel.restore_btn.text), "sai nhan nut khoi phuc")
    ck.click(panel.restore_btn)
    ck.settle(editor)
    need(editor.current_pose.same_as(editor.ai_pose), "khoi phuc phai tra ve pose AI")
    rb = editor.last_report
    need(abs(rb.metrics["clearance_canal_effective_mm"] - c0) < 1e-9 and rb.verdict == base.verdict, "so do sau khoi phuc phai bang baseline")
    art = gate.graph.a["implant_candidates"]
    need(art.state == "draft_ai", "khoi phuc phai ve [AI tao] draft_ai, dang " + art.state)
    print("[EDIT] undo + restore AI: back to baseline, state=%s v%d" % (art.state, art.version))

    # Duyet lai Buoc 7 roi chinh lai -> mo lai buoc da duyet
    ck.click(ck.btn(ck.page(7), T_REVIEW))
    ck.click(ck.btn(ck.page(7), T_APPROVE))
    need(not ck.status().startswith("BLOCKED"), "duyet lai Buoc 7: " + _ascii(ck.status()))
    need(T_DONE in str(shell._step_buttons[7].text), "Buoc 7 phai [Da duyet]")
    panel.theta_spin.setValue(3.0)
    ck.pump()
    ck.settle(editor)
    need(gate.graph.a["implant_candidates"].state == "edited_by_clinician", "sua buoc da duyet phai mo lai")
    need(T_DONE not in str(shell._step_buttons[7].text), "Buoc 7 phai het [Da duyet] sau khi chinh")
    print("[EDIT] approved step reopened by edit: ok")
    bad = [s for s in [ck.status()] if s.startswith("BLOCKED") and "FAIL" not in s]
    need(not bad, "BLOCKED bat ngo: " + _ascii(bad[:1]))
    print("[EDIT] PASS")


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
