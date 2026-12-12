"""A11-15: chế độ Trải nghiệm vs Kiểm định chặt, thứ tự ô chọn ca, chính sách bề rộng panel, gộp bounds."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_EXT = Path(__file__).resolve().parents[1]
for _p in (str(_EXT), str(_EXT.parents[1])):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.logic.view_fit import merge_bounds
from ImplantVNLib.logic.workflow_gate import STEPS, WorkflowGateError
from ImplantVNLib.logic.real_sample import REAL_CASE_KEYS
from ImplantVNLib.ui import main_shell as ms


def _snapshot(session: ShellSession):
    g = session.gate.graph
    return {aid: (a.state, a.version) for aid, a in g.a.items()}, len(g.log)


def test_session_defaults_to_audit_and_locks_as_before() -> None:
    s = ShellSession()
    assert s.workflow_mode == "audit" and not s.demo_mode
    assert s.step_available(1) and not s.step_available(2)
    with pytest.raises(WorkflowGateError):
        s.select_step(5)
    assert "Bước 5 đang khóa" in s.locked_message(5)


def test_demo_mode_free_navigation_approves_nothing() -> None:
    s = ShellSession(workflow_mode="demo")
    before = _snapshot(s)
    for spec in STEPS:
        assert s.step_available(spec.index)
        s.select_step(spec.index)
        assert s.current_step == spec.index
    assert _snapshot(s) == before  # không duyệt, không ghi nhật ký
    assert all(s.gate.step_status(i).state != "approved" for i in range(1, 10))
    assert s.step_available_strict(1) and not s.step_available_strict(5)
    assert s.missing_note(5) and s.missing_note(1) is None
    assert "Trải nghiệm" in s.next_step_hint()


def test_demo_mode_blocks_official_export_until_approved(tmp_path) -> None:
    s = ShellSession(workflow_mode="demo")
    assert not s.gate.can_export_report() and not s.gate.can_enter_patient_mode()
    with pytest.raises(WorkflowGateError):
        s.export_demo_report(tmp_path, "BAC-SI-TAI-MAY")  # chưa nạp ca
    assert "PDF/XNav" in ms.EXPORT_BLOCKED_DEMO_VI


def test_preview_pose_is_scoped_to_demo_and_current_case() -> None:
    from types import SimpleNamespace

    from ImplantVNLib.logic.implant_edit import EditPose

    session = ShellSession(workflow_mode="demo")
    bundle = SimpleNamespace(case_id="SYNTHETIC", pathway="mandible", is_real=True, site_fdi=None, locks={})
    session.load_real_bundle(bundle)
    preview = EditPose((10, 10, 10), (0, 0, -1), 4.0, 10.0)
    edited = preview.replaced(platform_lps=(11, 10, 10))
    session.draft_implant_pose = preview
    assert session.current_real_pose() == preview
    session.real_seed = preview
    session.plan_edit = SimpleNamespace(current_pose=edited, dispose=lambda: None)
    assert session.current_real_pose() == edited
    session.drop_plan_edit()
    assert session.current_real_pose() == preview
    session.real_seed = None
    session.set_workflow_mode("audit")
    assert session.current_real_pose() is None
    session.set_workflow_mode("demo")
    assert session.current_real_pose() is None
    session.draft_implant_pose = preview
    session.load_real_bundle(bundle)
    assert session.current_real_pose() is None


def test_switching_mode_never_changes_review_graph() -> None:
    s = ShellSession(workflow_mode="demo")
    s.select_step(7)
    before = _snapshot(s)
    s.set_workflow_mode("audit")
    assert _snapshot(s) == before
    assert s.current_step == 1 and not s.step_available(7)  # audit: về bước hợp lệ, khóa như cũ
    s.set_workflow_mode("demo")
    assert s.step_available(7) and _snapshot(s) == before
    with pytest.raises(WorkflowGateError):
        s.set_workflow_mode("khac")
    with pytest.raises(WorkflowGateError):
        ShellSession(workflow_mode="khac")


def test_audit_mode_approval_chain_unchanged() -> None:
    s = ShellSession(workflow_mode="audit")
    s.gate.approve_step(1, actor="BAC-SI-TAI-MAY")
    assert s.step_available(2) and not s.step_available(3)


def test_case_combo_real_first_and_phantom_hidden() -> None:
    real = ms.case_combo_entries(True, False)
    assert [k for _l, k in real] == list(REAL_CASE_KEYS) and all("BlueSky" in l for l, _k in real)
    assert ms.DEFAULT_CASE_KEY == real[0][1] == "real_lower"
    both = ms.case_combo_entries(True, True)
    assert [k for _l, k in both] == ["real_lower", "real_upper", "r46", "r16"]  # thật đứng đầu
    assert [k for _l, k in ms.case_combo_entries(False, False)] == ["r46", "r16"]  # không có ca thật: dự phòng


def test_phantom_env_switch(monkeypatch) -> None:
    monkeypatch.delenv("IVN_SHOW_PHANTOM", raising=False)
    assert not ms.show_phantom_enabled()
    monkeypatch.setenv("IVN_SHOW_PHANTOM", "1")
    assert ms.show_phantom_enabled()


@pytest.mark.parametrize("w", [1280, 1440, 1728, 1920, 2560])
def test_panel_width_policy(w: int) -> None:
    px = ms.panel_width_for(w)
    assert px <= ms.PANEL_MAX_FRACTION * w + 1 and px >= 0.25 * w
    assert 1 - px / w >= 0.70


def test_merge_bounds() -> None:
    assert merge_bounds([None, [1, 0, 0, 1, 0, 1]]) is None
    assert merge_bounds([[0, 1, 0, 1, 0, 1], [-2, 0.5, 3, 4, 0, 9]]) == [-2.0, 1.0, 0.0, 4.0, 0.0, 9.0]
