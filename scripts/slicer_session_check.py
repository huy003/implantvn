# -*- coding: utf-8 -*-
"""A11-09: kiem tra Luu/Mo phien + Hoan tac/Lam lai CAD tren Slicer that (headless), qua widget Qt that.

    LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8 PYTHONUTF8=1 Slicer --no-splash --no-main-window \
        --additional-module-paths <repo>/slicer/ImplantVN --python-script scripts/slicer_session_check.py \
        --exit-after-startup [--repo <repo>] [--bundles <dir co r46/>]

Kiem dinh -> nap demo R46 -> duyet Buoc 1-6 -> Buoc 7: doi o so platform (chinh tay) + them cua so mang ->
Luu phien (thu muc tam, ban sao bundle) -> Hoan tac x2 -> Lam lai x2 -> Mo lai phien -> kiem so do pose/cua so/cong duyet.
Chi du lieu tong hop (phantom), thu muc tam.
"""
import os
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path

ACTOR = "BAC-SI-TAI-MAY"  # khong con o nhap ma (Huy 11/12)
LOAD_LABELS = {"N\u1ea1p ca \u0111\u00e3 ch\u1ecdn", "N\u1ea1p ca m\u1eabu \u0111\u00e3 ch\u1ecdn"}
T_REVIEW = "B\u1eaft \u0111\u1ea7u r\u00e0 so\u00e1t"
T_APPROVE = "Duy\u1ec7t b\u01b0\u1edbc n\u00e0y"


def _arg(name):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def need(cond, msg):
    if not cond:
        raise AssertionError(msg)


def main():
    import numpy as np
    import slicer
    from qt import QPushButton

    repo = Path(_arg("--repo") or Path(__file__).resolve().parents[1]).resolve()
    for p in (str(repo / "slicer" / "ImplantVN"), str(repo)):
        if p not in sys.path:
            sys.path.insert(0, p)
    bundles = _arg("--bundles") or os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR") or str(repo / "outputs" / "demo_bundles")
    os.environ["IMPLANTVN_DEMO_BUNDLE_DIR"] = bundles
    need((Path(bundles) / "r46" / "manifest.json").is_file(), "khong co bundle r46 tai " + bundles)

    os.environ["IVN_SHOW_PHANTOM"] = "1"
    os.environ["IMPLANTVN_NO_AUTOLOAD"] = "1"
    rep = slicer.modules.implantvn.createNewWidgetRepresentation()
    shell = rep.self().shell_view
    pump = slicer.app.processEvents
    shell.chairside.advanced.setChecked(True)
    shell.set_workflow_mode("audit")
    pump()
    need(shell.session.workflow_mode == "audit", "khong vao duoc che do kiem dinh")

    def btn(widget, text):
        for b in widget.findChildren(QPushButton):
            if text in str(b.text):
                return b
        raise AssertionError("khong thay nut: " + text.encode("unicode_escape").decode("ascii"))

    def click(b):
        need(b.enabled, "nut dang tat: " + str(b.text).encode("unicode_escape").decode("ascii"))
        b.click()
        pump()

    def status():
        return str(shell._status_label.text)

    def settle(editor, timeout=20.0):
        t0 = time.time()
        while editor.pending or not editor.report_is_current:
            pump()
            time.sleep(0.05)
            need(time.time() - t0 < timeout, "kiem an toan khong xong")
        pump()

    tmp = Path(tempfile.mkdtemp(prefix="ivn_session_check_"))
    try:
        case_dir = tmp / "case"
        (case_dir / "bundles").mkdir(parents=True)
        shutil.copytree(Path(bundles) / "r46", case_dir / "bundles" / "r46")
        shell.session_bundle_dir_provider = lambda _b: case_dir / "bundles" / "r46"
        session_file = case_dir / "r46.ivnsess.json"

        combo = shell._demo_case_combo
        idx = combo.findData("r46")
        need(idx >= 0, "combo thieu muc r46")
        combo.setCurrentIndex(idx)
        pump()
        need(str(shell._load_btn.text) in LOAD_LABELS, "sai nhan nut nap ca")
        click(shell._load_btn)
        need(not status().startswith("BLOCKED"), "nap ca loi: " + status())
        need(shell.session.demo_bundle.case_key == "r46", "nap sai ca")
        assert shell._actor_id() == ACTOR, "o bac si khong tu chon san: %r" % shell._actor_id()
        pump()
        sp = shell.session_panel
        need(sp is not None and set(sp._buttons) == {"save", "open", "undo", "redo"}, "thieu SessionPanel")
        need(sp._buttons["save"].enabled and not sp._buttons["undo"].enabled, "nut sau khi nap ca sai")

        for step in range(1, 7):
            b = shell._step_buttons[step]
            if not b.checked:
                b.toggle()
            pump()
            page = shell._step_stack.widget(step - 1)
            click(btn(page, T_REVIEW))
            click(btn(page, T_APPROVE))
            need(not status().startswith("BLOCKED"), "duyet buoc %d: %s" % (step, status()))
        b7 = shell._step_buttons[7]
        if not b7.checked:
            b7.toggle()
        pump()
        panel = shell.implant_edit_panel
        editor = panel.editor
        need(editor is not None, "chua co PlacementEditor")
        gate = shell.session.gate
        ai = editor.ai_pose
        v0 = gate.graph.a["implant_candidates"].version

        # 1) chinh tay qua o so (nhu bac si go)
        plat1 = np.array(ai.platform_lps) + np.array([1.5, -0.75, 0.25])
        for spn, v in zip(panel.platform_spins, plat1):
            spn.setValue(float(v))
            pump()
        settle(editor)
        p1 = editor.current_pose
        need(np.allclose(p1.platform_lps, plat1, atol=1e-6), "pose sau go so sai")
        need(gate.graph.a["implant_candidates"].version == v0 + 1, "phai co dung 1 version sau chinh tay")
        need(sp._stack.can_undo, "Hoan tac phai bat sau chinh tay")
        # 2) them cua so mang
        click(btn(shell.guide_window_panel.widget, "Th\u00eam c\u1eeda s\u1ed5"))
        need(len(shell.guide_window_panel.step.windows) == 1, "chua them duoc cua so")
        win = shell.guide_window_panel.step.windows[0]
        print("[SESSION] edit: platform %s -> %s; windows=%d; implant v%d" % (
            tuple(round(x, 3) for x in ai.platform_lps), tuple(round(x, 3) for x in p1.platform_lps), 1,
            gate.graph.a["implant_candidates"].version))

        # 3) Luu phien
        sp.save(session_file)
        need(session_file.is_file(), "khong ghi duoc tep phien")
        print("[SESSION] saved %s (%d bytes)" % (session_file.name, session_file.stat().st_size))

        # 4) Hoan tac x2 (cua so, roi pose) bang nut that
        click(sp._buttons["undo"])
        need(not shell.guide_window_panel.step.windows, "Hoan tac #1 phai bo cua so: " + status())
        click(sp._buttons["undo"])
        need(editor.current_pose.same_as(ai), "Hoan tac #2 phai tra pose AI")
        need(np.allclose(editor.current_pose.apex_lps, ai.apex_lps, atol=1e-9), "dinh implant sau Hoan tac")
        need(not sp._buttons["undo"].enabled and sp._buttons["redo"].enabled, "nut Undo/Redo sau 2 lan hoan tac")
        tf = editor.scene.transform_node
        print("[SESSION] undo x2: platform back to %s (analytic apex match)" % (tuple(round(x, 3) for x in editor.current_pose.platform_lps),))
        need(gate.graph.a["implant_candidates"].state == "edited_by_clinician", "undo phai tao version moi, khong phuc hoi duyet")
        need(gate.graph.a["implant_candidates"].version >= v0 + 2, "undo phai tang version")
        # 5) Lam lai x2
        click(sp._buttons["redo"])
        need(editor.current_pose.same_as(p1), "Lam lai #1 phai ve pose chinh tay")
        click(sp._buttons["redo"])
        need(len(shell.guide_window_panel.step.windows) == 1, "Lam lai #2 phai co lai cua so")
        need(np.allclose(editor.current_pose.apex_lps, p1.apex_lps, atol=1e-9), "dinh implant sau Lam lai")
        print("[SESSION] redo x2 ok; platform %s" % (tuple(round(x, 3) for x in editor.current_pose.platform_lps),))

        # 6) di chuyen tiep (de Mo phien that su doi trang thai), roi Mo phien da luu
        click(sp._buttons["undo"])
        click(sp._buttons["undo"])
        need(editor.current_pose.same_as(ai), "chuan bi Mo: pose AI")
        log_before = None
        sp.open(session_file)
        pump()
        editor2 = shell.implant_edit_panel.editor
        need(editor2 is not None and editor2 is not editor, "Mo phien phai dung editor moi")
        need(shell.session.plan_edit is editor2, "plan_edit phai la editor moi")
        pose2 = editor2.current_pose
        need(np.allclose(pose2.platform_lps, p1.platform_lps, atol=1e-9), "Mo phien: platform sai")
        need(np.allclose(pose2.apex_lps, p1.apex_lps, atol=1e-9), "Mo phien: dinh implant sai")
        need(len(shell.guide_window_panel.step.windows) == 1 and shell.guide_window_panel.step.windows[0] == win, "Mo phien: cua so sai")
        need(editor2.ledger == [], "Mo phien khong duoc tao dong chinh sua")
        gate2 = shell.session.gate
        need(shell.session.current_step == 7, "Mo phien phai ve Buoc 7")
        need(gate2.graph.a["implant_candidates"].state == "edited_by_clinician", "trang thai implant sau Mo")
        need(not any(a.state == "approved" for a in (gate2.graph.a["approved_plan"],)), "Mo phien khong duoc tu duyet ke hoach")
        need(sp._buttons["save"].enabled and not sp._buttons["undo"].enabled, "Mo phien bat dau lich su moi")
        # mo hinh implant tren canh khop pose (tam LPS -> RAS)
        model = editor2.scene.model_node
        bnd = [0.0] * 6
        model.GetRASBounds(bnd)
        center_ras = np.array([(bnd[0] + bnd[1]) / 2, (bnd[2] + bnd[3]) / 2, (bnd[4] + bnd[5]) / 2])
        mid = np.array(pose2.platform_lps) + np.array(pose2.axis_lps) * pose2.length_mm / 2.0
        mid_ras = np.array([-mid[0], -mid[1], mid[2]])
        err = float(np.linalg.norm(center_ras - mid_ras))
        print("[SESSION] open: platform %s apex %s windows=%d scene-center err=%.3f mm" % (
            tuple(round(x, 3) for x in pose2.platform_lps), tuple(round(x, 3) for x in pose2.apex_lps),
            len(shell.guide_window_panel.step.windows), err))
        need(err < 0.6, "tam mo hinh trong canh lech %.3f mm" % err)
        bad = status().startswith("BLOCKED")
        need(not bad, "BLOCKED bat ngo: " + status())
        print("[SESSION] PASS")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
