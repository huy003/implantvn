"""Pure-Python unit tests for the ImplantVN 3D Slicer extension shell (A9-04).

Runs completely outside 3D Slicer via ``pytest``.
"""
from __future__ import annotations

import ast
import importlib
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parents[1]
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ImplantVNLib.decision_panel import DecisionPanelPlaceholder, DecisionSlotContext, I017_SPEC_REF  # noqa: E402
from ivn.frames import FrameError, assert_rigid, lps_to_ras_points  # noqa: E402
from ivn.review import ReviewError  # noqa: E402
from ImplantVNLib.logic.env_check import check_python_numpy_compat, run_env_check  # noqa: E402
from ImplantVNLib.logic.layers import (  # noqa: E402
    AUGMENTATION_DISCLAIMER_VI,
    LAYER_SPECS,
    LayerError,
    LayerManager,
)
from ImplantVNLib.logic.mrml_bridge import (  # noqa: E402
    ijk_lps_to_ijk_ras,
    ijk_ras_to_ijk_lps,
    transform_lps_to_ras,
    transform_ras_to_lps,
)
from ImplantVNLib.logic.reslice import compute_reslice_matrices  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import STEPS, WorkflowGate, WorkflowGateError  # noqa: E402


def _approve_up_to_step(gate: WorkflowGate, max_step: int, actor: str = "bs_linh") -> None:
    for idx in range(1, max_step + 1):
        gate.approve_step(idx, actor=actor)


# ---------------------------------------------------------------------------
# 1. WorkflowGate (9 steps & 13 artifacts, AI block, provenance, superseded)
# ---------------------------------------------------------------------------


def test_workflow_gate_has_9_steps_and_13_artifacts_per_pathway() -> None:
    assert len(STEPS) == 9
    mandible_gate = WorkflowGate(pathway="mandible")
    maxilla_gate = WorkflowGate(pathway="maxilla")
    assert len(mandible_gate.graph.a) == 13
    assert len(maxilla_gate.graph.a) == 13
    assert "anatomy_canal" in mandible_gate.graph.a
    assert "anatomy_sinus" not in mandible_gate.graph.a
    assert "anatomy_sinus" in maxilla_gate.graph.a
    assert "anatomy_canal" not in maxilla_gate.graph.a


def test_steps_lock_and_unlock_sequentially() -> None:
    gate = WorkflowGate(pathway="mandible")
    assert gate.can_open_step(1) is True
    for idx in range(2, 10):
        assert gate.can_open_step(idx) is False
        assert gate.step_status(idx).state == "blocked"

    for idx in range(1, 9):
        gate.approve_step(idx, actor="bs_huy")
        assert gate.can_open_step(idx + 1) is True

    assert gate.can_enter_patient_mode() is True
    assert gate.can_export_report() is False
    gate.approve_step(9, actor="bs_huy")
    assert gate.can_export_report() is True


@pytest.mark.parametrize("bad_actor", ["", "ai", "AI", "agent", "agent-01", "system", "claude", "gemini"])
def test_ai_and_agent_cannot_approve_or_edit(bad_actor: str) -> None:
    gate = WorkflowGate(pathway="mandible")
    with pytest.raises(ReviewError):
        gate.approve_step("case_intake", actor=bad_actor)
    assert gate.graph.a["case_intake"].state == "draft_ai"

    with pytest.raises(ReviewError):
        gate.mark_clinician_edited("case_intake", actor=bad_actor)
    assert gate.graph.a["case_intake"].state == "draft_ai"


def test_clinician_edit_badge_and_downstream_superseded_propagation() -> None:
    gate = WorkflowGate(pathway="mandible")
    assert gate.provenance_badge("case_intake") == "[AI tạo]"

    _approve_up_to_step(gate, 8, actor="bs_an")
    assert gate.can_enter_patient_mode() is True
    gate.approve_step(9, actor="bs_an")
    assert gate.can_export_report() is True

    # Clinician edits Step 3 canal segmentation -> creates v2 and supersedes downstream Steps 4..9
    hit = gate.mark_clinician_edited("anatomy_canal", actor="bs_an", note="Chỉnh ống thần kinh")
    assert "bone_measurements" in hit
    assert "implant_candidates" in hit
    assert "augmentation_plan" in hit
    assert "approved_plan" in hit
    assert "report_bundle" in hit

    assert gate.graph.a["anatomy_canal"].version == 2
    assert gate.graph.a["anatomy_canal"].state == "edited_by_clinician"
    assert gate.provenance_badge("anatomy_canal") == "[Bác sĩ đã sửa]"
    assert gate.step_status(3).clinician_edited is True
    assert gate.step_status(3).provenance_badge == "[Bác sĩ đã sửa]"

    # Patient consultation mode & Step 9 export are immediately fail-closed
    assert gate.can_enter_patient_mode() is False
    assert gate.can_export_report() is False
    assert gate.step_status(5).state == "superseded"
    assert gate.step_status(5).superseded_warning is not None


def test_intake_block_locks_all_steps_and_patient_mode() -> None:
    gate = WorkflowGate(pathway="maxilla")
    gate.set_intake_blocked(["Phát hiện thẻ DICOM PatientName"])
    assert gate.can_open_step(1) is False
    assert gate.can_enter_patient_mode() is False
    with pytest.raises(WorkflowGateError):
        gate.approve_step(1, actor="bs_an")


# ---------------------------------------------------------------------------
# 2. Oblique implant-axis reslice matrices (analytic verification)
# ---------------------------------------------------------------------------


def test_reslice_vertical_implant_analytic() -> None:
    p0 = (10.0, 20.0, 30.0)
    axis = (0.0, 0.0, -1.0)
    bl = (0.0, 1.0, 0.0)
    planes = compute_reslice_matrices(p0, axis, bl, depth_mm=5.0)

    # Analytic center in LPS = (10, 20, 25) -> RAS = (-10, -20, 25)
    expected_center_lps = np.array([10.0, 20.0, 25.0])
    expected_center_ras = lps_to_ras_points(expected_center_lps)[0]
    np.testing.assert_allclose(planes.frame.T_lps[:3, 3], expected_center_lps, atol=1e-9)
    np.testing.assert_allclose(planes.frame.T_ras[:3, 3], expected_center_ras, atol=1e-9)

    # In LPS: u_bl=(0,1,0), v_md=a x u = (1,0,0), a=(0,0,-1)
    # In RAS: u_ras=(0,-1,0), v_ras=(-1,0,0), a_ras=(0,0,-1)
    expected_bl = np.array([
        [0.0, 0.0, -1.0, -10.0],
        [-1.0, 0.0, 0.0, -20.0],
        [0.0, 1.0, 0.0, 25.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    expected_md = np.array([
        [-1.0, 0.0, 0.0, -10.0],
        [0.0, 0.0, 1.0, -20.0],
        [0.0, 1.0, 0.0, 25.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    expected_ax = np.array([
        [0.0, -1.0, 0.0, -10.0],
        [-1.0, 0.0, 0.0, -20.0],
        [0.0, 0.0, -1.0, 25.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    np.testing.assert_allclose(planes.Slice_BL, expected_bl, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_MD, expected_md, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_AxialImplant, expected_ax, atol=1e-9)

    for name, mat in planes.as_dict().items():
        assert_rigid(mat, name=name)
        assert math.isclose(np.linalg.det(mat[:3, :3]), 1.0, abs_tol=1e-9)


def test_reslice_oblique_30deg_implant_analytic() -> None:
    sin30 = 0.5
    cos30 = math.sqrt(3.0) / 2.0
    p0 = (12.0, -8.0, 40.0)
    axis = (sin30, 0.0, -cos30)  # Tilted 30 deg from -S toward +L
    bl_ref = (1.0, 0.0, 0.0)
    depth = 10.0

    planes = compute_reslice_matrices(p0, axis, bl_ref, depth_mm=depth)

    # Analytic orthogonal projection:
    # u_bl_lps = (cos30, 0, sin30), v_md_lps = axis x u_bl = (0, -1, 0)
    expected_u_lps = np.array([cos30, 0.0, sin30])
    expected_v_lps = np.array([0.0, -1.0, 0.0])
    expected_a_lps = np.array([sin30, 0.0, -cos30])
    expected_c_lps = np.array([12.0 + 10.0 * sin30, -8.0, 40.0 - 10.0 * cos30])

    np.testing.assert_allclose(planes.frame.T_lps[:3, 0], expected_u_lps, atol=1e-9)
    np.testing.assert_allclose(planes.frame.T_lps[:3, 1], expected_v_lps, atol=1e-9)
    np.testing.assert_allclose(planes.frame.T_lps[:3, 2], expected_a_lps, atol=1e-9)
    np.testing.assert_allclose(planes.frame.T_lps[:3, 3], expected_c_lps, atol=1e-9)

    # In RAS via ivn.frames: (-L, -P, S)
    expected_u_ras = np.array([-cos30, 0.0, sin30])
    expected_v_ras = np.array([0.0, 1.0, 0.0])
    expected_a_ras = np.array([-sin30, 0.0, -cos30])
    expected_c_ras = lps_to_ras_points(expected_c_lps)[0]

    np.testing.assert_allclose(planes.Slice_BL[:3, 0], expected_u_ras, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_BL[:3, 1], -expected_a_ras, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_BL[:3, 2], expected_v_ras, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_BL[:3, 3], expected_c_ras, atol=1e-9)

    np.testing.assert_allclose(planes.Slice_MD[:3, 0], expected_v_ras, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_MD[:3, 1], -expected_a_ras, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_MD[:3, 2], -expected_u_ras, atol=1e-9)

    np.testing.assert_allclose(planes.Slice_AxialImplant[:3, 0], expected_u_ras, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_AxialImplant[:3, 1], expected_v_ras, atol=1e-9)
    np.testing.assert_allclose(planes.Slice_AxialImplant[:3, 2], expected_a_ras, atol=1e-9)

    for name, mat in planes.as_dict().items():
        assert_rigid(mat, name=name)


def test_reslice_collinear_fallback_and_degenerate_failure() -> None:
    planes = compute_reslice_matrices((0.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0))
    assert planes.frame.fallback_used is True
    assert planes.frame.warning is not None
    assert_rigid(planes.Slice_BL, name="Slice_BL")

    with pytest.raises(FrameError):
        compute_reslice_matrices((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# 3. Layers, Patient Mode hiding, and parameterized safety margin
# ---------------------------------------------------------------------------


def test_layers_no_hardcoded_safety_margin_default() -> None:
    mgr = LayerManager()
    assert len(LAYER_SPECS) == 10
    assert mgr.safety_margin_mm is None
    assert mgr.safety_margin_status == "THAM_SO_MO"
    assert mgr.safety_margin_visible is False

    with pytest.raises(LayerError):
        mgr.configure_safety_margin(2.0, approved_by="ai")
    with pytest.raises(LayerError):
        mgr.configure_safety_margin(-1.0, approved_by="bs_huy")
    with pytest.raises(LayerError):
        mgr.configure_safety_margin(True, approved_by="bs_huy")  # type: ignore[arg-type]

    mgr.configure_safety_margin(1.5, approved_by="bs_huy")
    assert mgr.safety_margin_mm == 1.5
    assert mgr.safety_margin_visible is True


def test_layers_patient_mode_hides_unapproved_and_disables_editing() -> None:
    gate = WorkflowGate(pathway="mandible")
    mgr = LayerManager()

    # Patient mode is blocked until approved_plan is approved
    with pytest.raises(LayerError):
        mgr.set_mode("patient_consultation", gate=gate)

    _approve_up_to_step(gate, 8, actor="bs_huy")
    mgr.set_mode("patient_consultation", gate=gate)
    eff = mgr.get_effective_layers(gate)

    # All approved layers in mandible pathway can show, all editable=False
    assert all(not st.editable for st in eff.values())
    assert eff["cbct_volume"].approved is True
    assert eff["implant_envelope"].approved is True
    # anatomy_sinus is not part of mandible pathway -> not approved -> forced hidden
    assert eff["sinus"].approved is False
    assert eff["sinus"].visible is False

    # If clinician edits upstream bone after approval, patient mode hides invalidated layers
    gate.mark_clinician_edited("anatomy_bone", actor="bs_huy")
    eff_after_edit = mgr.get_effective_layers(gate)
    assert eff_after_edit["bone"].visible is False
    assert eff_after_edit["implant_envelope"].visible is False
    assert eff_after_edit["planned_augmentation"].visible is False

    # Before/After augmentation toggle returns mandatory disclaimer
    disclaimer = mgr.set_augmentation_phase("before")
    assert disclaimer == AUGMENTATION_DISCLAIMER_VI
    assert eff_after_edit["planned_augmentation"].visible is False


# ---------------------------------------------------------------------------
# 4. MRML bridge affine LPS <-> RAS & rigid transform validation
# ---------------------------------------------------------------------------


def test_mrml_bridge_ijk_affine_uses_left_multiply_only() -> None:
    # Diagonal spacing (0.3, 0.3, 0.5) with origin in LPS (15, -25, 40)
    m_ijk_to_lps = np.array([
        [0.3, 0.0, 0.0, 15.0],
        [0.0, 0.3, 0.0, -25.0],
        [0.0, 0.0, 0.5, 40.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    m_ijk_to_ras = ijk_lps_to_ijk_ras(m_ijk_to_lps)
    # Left-multiply D: cols 0,1 and origin flip X,Y signs (NOT D M D!)
    expected_ras = np.array([
        [-0.3, 0.0, 0.0, -15.0],
        [0.0, -0.3, 0.0, 25.0],
        [0.0, 0.0, 0.5, 40.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    np.testing.assert_allclose(m_ijk_to_ras, expected_ras, atol=1e-12)
    np.testing.assert_allclose(ijk_ras_to_ijk_lps(m_ijk_to_ras), m_ijk_to_lps, atol=1e-12)


def test_mrml_bridge_rejects_reflection_transform() -> None:
    reflection = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(FrameError):
        transform_lps_to_ras(reflection)
    with pytest.raises(FrameError):
        transform_ras_to_lps(reflection)


# ---------------------------------------------------------------------------
# 5. Env check, DecisionPanelPlaceholder, ShellSession, and ImplantVN.py
# ---------------------------------------------------------------------------


def test_env_check_and_slicer_58_510_versions() -> None:
    res = run_env_check(check_slicer=False)
    assert res.ok is True
    assert res.ivn_importable is True
    assert res.utf8_ok is True

    ok_58, np_58, warn_58, err_58 = check_python_numpy_compat(
        py_version=(3, 9, 10),
        numpy_version="1.26.4",
    )
    assert ok_58 is True and np_58 == "1.26.4" and not err_58 and len(warn_58) == 1

    ok_510, np_510, _warn_510, err_510 = check_python_numpy_compat(
        py_version=(3, 12, 10),
        numpy_version="2.0.2",
    )
    assert ok_510 is True and np_510 == "2.0.2" and not err_510

    ok_old, _, _, err_old = check_python_numpy_compat(
        py_version=(3, 8, 18),
        numpy_version="1.26.4",
    )
    assert ok_old is False and err_old


def test_implantvn_entrypoint_imports_cleanly_outside_slicer() -> None:
    mod = importlib.import_module("ImplantVN")
    for cls_name in ("ImplantVN", "ImplantVNWidget", "ImplantVNLogic", "ImplantVNTest"):
        assert hasattr(mod, cls_name)

    module_obj = mod.ImplantVN(parent=None)
    widget = mod.ImplantVNWidget(parent=None)
    logic = mod.ImplantVNLogic()
    test_case = mod.ImplantVNTest()
    assert module_obj is not None
    widget.setup()
    test_case.runTest()
    assert logic.checkEnvironment().ok is True


def test_decision_panel_placeholder_and_report_guard_delegation() -> None:
    panel = DecisionPanelPlaceholder()
    assert "I017" in panel.spec_reference
    assert I017_SPEC_REF in panel.summary_text()

    ctx = DecisionSlotContext(
        case_id="IVN-0001",
        site_fdi=46,
        clinician_id="bs_huy",
        decision_result_dict={"fronts": [["cand_1"]], "rejected": {"cand_2": ["margin"]}},
        candidates=["cand_1", "cand_2"],
        decision_config=None,
        plan_tolerance=None,
        knowledge_base=None,
        proposal_record_id="prop-01",
    )
    panel.bind_context(ctx)
    assert "IVN-0001" in panel.summary_text()
    assert "FDI 46" in panel.summary_text()
    panel.set_read_only(True)
    assert panel.read_only is True

    session = ShellSession(case_id="IVN-0001", site_fdi=46)
    guarded = session.guard_patient_explanation(
        "Vị trí 46 an toàn 99.5 mm",
        {"site_fdi": 46},
        "Vui lòng xem bảng số đo đã duyệt.",
    )
    assert guarded["used_fallback"] is True
    assert guarded["text"] == "Vui lòng xem bảng số đo đã duyệt."


# ---------------------------------------------------------------------------
# 6. Static compliance: Python 3.9 AST, zero inline * -1, zero Mac-only imports
# ---------------------------------------------------------------------------


def test_all_slicer_python_files_parse_under_python_39_and_no_inline_flip() -> None:
    py_files = sorted(
        p for p in _EXT_DIR.rglob("*.py")
        if "__pycache__" not in p.parts
    )
    assert len(py_files) >= 10

    inline_flip_re = re.compile(r"(?:\*\s*-1\b|-1\s*\*)")
    mac_only_re = re.compile(r"^\s*(?:import|from)\s+(?:AppKit|Foundation|Cocoa|objc|pyobjc|Metal|mlx)\b", re.M)

    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        # Python 3.9 AST compatibility check
        ast.parse(src, filename=str(py_path), feature_version=(3, 9))
        # No inline * -1 LPS<->RAS hack anywhere (except inside this test's own regex string)
        if py_path.name != "test_slicer_shell.py":
            assert not inline_flip_re.search(src), f"Found inline * -1 in {py_path}"
        assert not mac_only_re.search(src), f"Found Mac-only import in {py_path}"


def test_step_button_select_via_toggled_not_clicked() -> None:
    """AXPress/ban phim chi goi toggle(): chon buoc phai chay theo toggled, khong goi doi, khong de quy."""
    from ImplantVNLib.ui.main_shell import ImplantVNShellView

    class FakeBtn:
        def __init__(self) -> None:
            self.checked = False
            self.handler = None

        def toggle(self) -> None:
            self.setChecked(not self.checked)

        def setChecked(self, v: bool) -> None:  # noqa: N802
            if v != self.checked:
                self.checked = v
                if self.handler:
                    self.handler(v)

    session = ShellSession()
    view = ImplantVNShellView(session)  # khong Qt -> khong dung UI
    calls = []
    real = view._on_select_step

    def spy(idx: int) -> None:
        calls.append(idx)
        real(idx)
        view._set_step_button_checked(session.current_step, True)  # nhu refresh()
        for i, b in view._step_buttons.items():
            if i != session.current_step:
                view._set_step_button_checked(i, False)

    view._on_select_step = spy  # type: ignore[assignment]
    for i in (1, 2):
        b = FakeBtn()
        b.handler = lambda c, idx=i: view._on_step_toggled(idx, c)
        view._step_buttons[i] = b
    view._step_buttons[1].checked = True
    # Bước 2 bị khóa -> chọn thất bại, giữ nguyên bước 1, nút 2 không còn checked.
    view._step_buttons[2].toggle()
    assert calls == [2] and session.current_step == 1 and view._step_buttons[2].checked is False
    # Mở khóa bước 2 rồi toggle: chạy đúng 1 lần.
    session.gate.approve_step(1, actor="bs_demo")
    calls.clear()
    view._step_buttons[2].toggle()
    assert calls == [2] and session.current_step == 2
    assert view._step_buttons[2].checked is True and view._step_buttons[1].checked is False
    # Bấm lại nút đang chọn: vẫn chọn, không chọn lại bước.
    calls.clear()
    view._step_buttons[2].toggle()
    assert calls == [] and view._step_buttons[2].checked is True and session.current_step == 2


def test_empty_actor_gets_guidance_and_gate_not_called():
    from ImplantVNLib.ui.main_shell import ACTOR_REQUIRED_MESSAGE_VI, ImplantVNShellView

    class Gate:
        calls = 0

        def __getattr__(self, name):
            def _f(*a, **k):
                Gate.calls += 1
                raise AssertionError("gate must not be called")

            return _f

    class Label:
        text = ""

        def setText(self, t):
            self.text = t

    class Inp:
        def __init__(self, t):
            self.text = t

    session = ShellSession()
    before = {a: session.gate.graph.a[a].state for a in session.gate.graph.a}
    view = ImplantVNShellView(session)
    view.refresh = lambda: None
    view._status_label = Label()
    real_gate = session.gate
    session.gate = Gate()
    assert "AI" not in ACTOR_REQUIRED_MESSAGE_VI
    for txt in ("", "   "):
        view._clinician_input = Inp(txt)
        for fn in (view._on_begin_review, view._on_mark_edited, view._on_approve_step, view._on_reject_step):
            view._status_label.text = ""
            fn(1)
            assert view._status_label.text == ACTOR_REQUIRED_MESSAGE_VI
            assert "BLOCKED" not in view._status_label.text
    assert Gate.calls == 0
    session.gate = real_gate
    after = {a: session.gate.graph.a[a].state for a in session.gate.graph.a}
    assert before == after


def test_locked_step_message_names_real_blockers_and_next_hint():
    session = ShellSession()
    # Duyệt tuần tự 1..4 rồi chỉ Bước 6 (Bước 5 còn nháp): Bước 7 phải nêu Bước 5, không nêu Bước 6.
    for i in range(1, 5):
        session.gate.approve_step(i, actor="SYNTHETIC-REVIEWER-1")
    session.gate.begin_review("prosthetic_plan", actor="SYNTHETIC-REVIEWER-1")
    session.gate.approve_step(6, actor="SYNTHETIC-REVIEWER-1")
    assert session.blocking_steps(7) == [5]
    msg = session.locked_message(7)
    assert msg.startswith("Bước 7 đang khóa: cần duyệt trước Bước 5 (")
    assert "Bước 6" not in msg
    assert session.next_step_hint() == "Bước tiếp theo cần làm: Bước 5"
    with pytest.raises(Exception, match="Bước 5"):
        session.select_step(7)

    from ImplantVNLib.ui.main_shell import ImplantVNShellView

    class Label:
        text = ""

        def setText(self, t):
            self.text = t

    class Inp:
        text = "SYNTHETIC-REVIEWER-1"

    view = ImplantVNShellView(session)
    view.refresh = lambda: None
    view._status_label, view._clinician_input = Label(), Inp()
    for fn in (view._on_select_step, view._on_begin_review, view._on_approve_step):
        view._status_label.text = ""
        fn(7)
        assert "Bước 5" in view._status_label.text and "BLOCKED" not in view._status_label.text
    assert session.gate.step_status(7).state != "approved"


def test_no_clinician_id_field_default_local_reviewer_still_manual_approve():
    """Huy 11/12: không còn ô nhập mã; người duyệt mặc định có trong reviewers.json, vẫn phải bấm Duyệt (không tự duyệt)."""
    from ivn.decision.model import _validate_reviewer
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui.main_shell import LOCAL_CLINICIAN_ID, ImplantVNShellView

    view = ImplantVNShellView(ShellSession())
    assert view._clinician_input is None
    assert view._actor_id() == LOCAL_CLINICIAN_ID
    assert _validate_reviewer(LOCAL_CLINICIAN_ID, err_cls=ValueError, context="t") == LOCAL_CLINICIAN_ID
    assert view.session.gate.step_status(1).state != "approved"  # không tự duyệt
    with pytest.raises(Exception):
        _validate_reviewer("ai", err_cls=ValueError, context="t")
