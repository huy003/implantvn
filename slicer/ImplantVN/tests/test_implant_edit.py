"""A10-01: test chỉnh tay implant (fake, ngoài Slicer): hình học giải tích, đo an toàn fail-closed,
debounce, hoàn tác/khôi phục AI, cổng duyệt (version mới, mở lại bước đã duyệt), K11 phương án A.

Ngưỡng dùng trong test là ngưỡng CỦA TEST (không phải ngưỡng lâm sàng của sản phẩm). Phantom tổng hợp.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, List, Optional

import numpy as np
import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _EXT_DIR.parents[1]
for _p in (_EXT_DIR, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from ivn.decision.model import Constraint, DecisionConfig, Objective  # noqa: E402
from ImplantVNLib.logic.demo_case import ImplantPose  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    FAIL,
    PASS,
    UNKNOWN,
    Debouncer,
    EditContext,
    EditPose,
    PlacementEditError,
    PlacementEditor,
    apply_transform,
    axis_tilt_deg,
    evaluate_pose,
    rotation_between,
    tilt_axis,
    transform_between,
)
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402

ACTOR = "SYNTHETIC-REVIEWER-1"


# ------------------------------ phantom giải tích ------------------------------


def _bundle(pathway: str = "mandible", *, with_params: bool = True) -> Any:
    n = 40
    affine = np.eye(4)
    affine[:3, 3] = (-20.0, -20.0, -20.0)  # LPS = index - 20 (spacing 1 mm)
    z = np.arange(n)[:, None, None] - 20.0
    y = np.arange(n)[None, :, None] - 20.0
    x = np.arange(n)[None, None, :] - 20.0
    bone = (np.abs(x) <= 10) & (np.abs(y) <= 10) & (z <= 5) & (z >= -20)
    masks = {"bone": bone}
    cons: List[Constraint] = [Constraint("C-CAT", "in_catalog", "==", False, source="test")]
    if pathway == "mandible":
        masks["mandibular_canal"] = (z <= -10) & (np.abs(x) <= 10) & (np.abs(y) <= 10)
        cons = [
            Constraint("C-CANAL", "clearance_canal_effective_mm", ">=", 1.5, source="test"),
            Constraint("C-COL", "collision_canal", "==", False, source="test"),
        ]
    else:
        masks["maxillary_sinus"] = (z >= 8) & (np.abs(x) <= 10) & (np.abs(y) <= 10)
    pose = ImplantPose(4.0, 10.0, (0.0, 0.0, 4.0) if pathway == "mandible" else (0.0, 0.0, -10.0),
                       (0.0, 0.0, -1.0) if pathway == "mandible" else (0.0, 0.0, 1.0), None, "none")
    params = {"error_budget_mm": 0.2, "min_wall_mm": 1.0, "bl_dir_lps": [1.0, 0.0, 0.0]} if with_params else {}
    return SimpleNamespace(
        is_real=False,
        data_kind="SYNTHETIC_PHANTOM",
        pathway=pathway,
        volume_data=np.zeros((n, n, n), dtype=np.float32),
        volume_affine_lps=affine,
        masks={k: SimpleNamespace(data=v, affine_ijk_to_lps=affine) for k, v in masks.items()},
        decision_config=DecisionConfig("T", ACTOR, tuple(cons), (Objective("estimated_cost_vnd", "min"),)),
        measurement_params=params,
        selected_implant=pose,
        selected_option_id="opt",
    )


class FakeTimer:
    def __init__(self) -> None:
        self.cb: Optional[Callable[[], None]] = None
        self.started = 0
        self.stopped = 0
        self.timeout = SimpleNamespace(connect=self._connect)

    def _connect(self, fn: Callable[[], None]) -> None:
        self.cb = fn

    def setSingleShot(self, _v: bool) -> None:  # noqa: N802
        pass

    def start(self, _ms: int) -> None:
        self.started += 1

    def stop(self) -> None:
        self.stopped += 1

    def fire(self) -> None:
        assert self.cb is not None
        self.cb()


class FakeScene:
    def __init__(self, base: EditPose) -> None:
        self.base_pose = base
        self.shown: List[Any] = []
        self.editor: Any = None
        self.disposed = False

    def attach(self, editor: Any) -> None:
        self.editor = editor

    def show_pose(self, pose: EditPose, *, rebuild: bool) -> None:
        self.shown.append((pose, rebuild))
        if rebuild:
            self.base_pose = pose

    def dispose(self) -> None:
        self.disposed = True


def _approved_to_6(gate: WorkflowGate) -> None:
    for i in range(1, 7):
        gate.approve_step(i, actor=ACTOR)


def _editor(pathway: str = "mandible", actor: str = ACTOR, with_scene: bool = False, **kw: Any):
    bundle = _bundle(pathway, **kw)
    gate = WorkflowGate(pathway=pathway)
    _approved_to_6(gate)
    ctx = EditContext.from_bundle(bundle)
    ai = EditPose.from_pose(bundle.selected_implant)
    timer = FakeTimer()
    scene = FakeScene(ai) if with_scene else None
    holder = {"actor": actor}
    ed = PlacementEditor(
        ctx, gate, ai,
        actor_provider=lambda: holder["actor"],
        step_available=gate.can_open_step,
        scene=scene,
        timer_factory=lambda: timer,
    )
    return ed, gate, timer, scene, holder


# ------------------------------ hình học giải tích ------------------------------


def test_tilt_axis_roundtrip_and_angle() -> None:
    a0 = (0.0, 0.0, -1.0)
    ax = tilt_axis(a0, 10.0, 35.0)
    assert math.degrees(math.acos(float(np.dot(ax, a0)))) == pytest.approx(10.0, abs=1e-9)
    th, ph = axis_tilt_deg(a0, ax)
    assert th == pytest.approx(10.0, abs=1e-9) and ph == pytest.approx(35.0, abs=1e-7)
    assert axis_tilt_deg(a0, a0) == (0.0, 0.0)


def test_rotation_between_maps_a_to_b_including_antiparallel() -> None:
    for a, b in (((0, 0, 1), (1, 0, 0)), ((0, 0, -1), (0.3, -0.2, 0.9)), ((0, 0, 1), (0, 0, -1)), ((1, 2, 3), (1, 2, 3))):
        r = rotation_between(a, b)
        assert np.allclose(r @ (np.array(a) / np.linalg.norm(a)), np.array(b) / np.linalg.norm(b), atol=1e-12)
        assert np.allclose(r.T @ r, np.eye(3), atol=1e-12) and np.linalg.det(r) == pytest.approx(1.0)


def test_transform_between_and_apply_roundtrip() -> None:
    base = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    tgt = base.replaced(platform_lps=(4.0, -1.0, 0.5), axis_lps=tuple(tilt_axis(base.axis_lps, 12.0, 80.0)))
    m = transform_between(base, tgt)
    assert apply_transform(m, base).same_as(tgt)
    bad = np.eye(4)
    bad[0, 0] = 2.0  # scale -> không cứng -> từ chối
    with pytest.raises(PlacementEditError):
        apply_transform(bad, base)
    bad = np.eye(4)
    bad[3, 1] = 0.5  # phép chiếu phối cảnh, dù block xoay là ma trận đơn vị
    with pytest.raises(PlacementEditError):
        apply_transform(bad, base)


def test_pose_rejects_degenerate() -> None:
    with pytest.raises(PlacementEditError):
        EditPose((0, 0, 0), (0, 0, 0), 4.0, 10.0)
    with pytest.raises(PlacementEditError):
        EditPose((0, 0, 0), (0, 0, 1), 0.0, 10.0)
    with pytest.raises(PlacementEditError):
        EditPose((float("nan"), 0, 0), (0, 0, 1), 4.0, 10.0)


# ------------------------------ đo an toàn ------------------------------


def test_moving_2mm_toward_canal_reduces_clearance_by_2_and_flips_pass_to_fail() -> None:
    ctx = EditContext.from_bundle(_bundle())
    ai = EditPose.from_pose(_bundle().selected_implant)
    r0 = evaluate_pose(ctx, ai)
    moved = ai.replaced(platform_lps=(0.0, 0.0, ai.platform_lps[2] - 2.0))
    r1 = evaluate_pose(ctx, moved)
    c0 = r0.metrics["clearance_canal_effective_mm"]
    c1 = r1.metrics["clearance_canal_effective_mm"]
    assert c0 - c1 == pytest.approx(2.0, abs=0.05)
    assert r0.row("clearance_canal_effective_mm").status == PASS and r0.verdict == PASS
    assert r1.row("clearance_canal_effective_mm").status == FAIL and r1.verdict == FAIL
    assert "FAIL" in r1.lines_vi()[0] and "mm" in r1.row("clearance_canal_effective_mm").line_vi()


def test_missing_config_param_is_unknown_never_pass() -> None:
    ctx = EditContext.from_bundle(_bundle(with_params=False))
    rep = evaluate_pose(ctx, EditPose.from_pose(_bundle().selected_implant))
    assert rep.row("clearance_canal_effective_mm").status == UNKNOWN
    assert rep.row("clearance_canal_effective_mm").value is None  # không phải 0
    assert rep.verdict == UNKNOWN
    assert ctx.notes


def test_implant_outside_fov_is_unknown_not_zero() -> None:
    ctx = EditContext.from_bundle(_bundle())
    far = EditPose((0.0, 0.0, 100.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    rep = evaluate_pose(ctx, far)
    assert rep.row("clearance_canal_effective_mm").value is None
    assert rep.verdict in (UNKNOWN, FAIL) and rep.verdict != PASS


def test_no_constraints_means_unknown_verdict() -> None:
    b = _bundle()
    b.decision_config = DecisionConfig("T", ACTOR, (), (Objective("estimated_cost_vnd", "min"),))
    rep = evaluate_pose(EditContext.from_bundle(b), EditPose.from_pose(b.selected_implant))
    assert rep.verdict == UNKNOWN  # không có ngưỡng trong config -> không tự PASS


def test_k11_rbh_row_never_passes_and_blocks_verdict_pass() -> None:
    b = _bundle("maxilla")
    rep = evaluate_pose(EditContext.from_bundle(b), EditPose.from_pose(b.selected_implant))
    row = rep.row("residual_bone_height_mm")
    assert row is not None and row.status in (UNKNOWN, FAIL)
    assert "bác sĩ đo tay xác nhận" in row.line_vi()
    assert rep.row("sinus_lift_mm").status == UNKNOWN
    assert rep.verdict != PASS


# ------------------------------ debounce ------------------------------


def test_debouncer_collapses_burst_into_one_call() -> None:
    calls: List[int] = []
    t = FakeTimer()
    d = Debouncer(lambda: calls.append(1), 300, lambda: t)
    for _ in range(5):
        d.schedule()
    assert calls == [] and t.started == 5
    t.fire()
    t.fire()  # nổ lần hai không gọi lại
    assert calls == [1]
    d.schedule()
    d.flush()
    assert calls == [1, 1]


# ------------------------------ PlacementEditor + cổng duyệt ------------------------------


def test_edit_creates_new_version_marked_hand_edit_and_needs_review() -> None:
    ed, gate, timer, _s, _h = _editor()
    v0 = gate.graph.a["implant_candidates"].version
    ed.set_platform((0.0, 0.0, 2.0))
    ed.set_platform((0.0, 0.0, 2.5))  # hai thay đổi liên tiếp -> một lần kiểm/ghi
    assert ed.pending and gate.graph.a["implant_candidates"].version == v0
    assert not ed.report_is_current
    timer.fire()
    art = gate.graph.a["implant_candidates"]
    assert art.version == v0 + 1 and art.state == "edited_by_clinician"
    assert gate.step_status(7).provenance_badge == "[Bác sĩ đã sửa]"
    assert any(e["note"] == "bác sĩ chỉnh tay" and e["by"] == ACTOR for e in gate.graph.log)
    assert ed.ledger[-1].label_vi == "bác sĩ chỉnh tay" and ed.ledger[-1].version == art.version
    assert ed.report_is_current and ed.last_report.metrics["clearance_canal_effective_mm"] is not None
    # phải rà soát → duyệt, và FAIL/pending chặn duyệt
    gate.begin_review("implant_candidates", ACTOR)
    assert gate.graph.a["implant_candidates"].state == "under_review"


def test_fail_blocks_approval_and_undo_restores_previous() -> None:
    ed, gate, timer, _s, _h = _editor()
    ed.set_platform((0.0, 0.0, 2.0))  # sâu thêm 2 mm -> vi phạm ngưỡng test
    ed.flush()
    assert ed.last_report.verdict == FAIL
    assert "FAIL" in ed.approval_blocker()
    assert ed.undo() is True
    assert ed.current_pose.same_as(ed.ai_pose) and ed.last_report.verdict == PASS
    assert ed.approval_blocker() is None
    assert ed.ledger[-1].label_vi == "khôi phục đề xuất AI"  # undo về đúng AI -> huy hiệu [AI tạo]
    assert gate.step_status(7).provenance_badge == "[AI tạo]"
    assert ed.undo() is False


def test_restore_ai_button_returns_ai_pose_and_new_draft_version() -> None:
    ed, gate, _t, _s, _h = _editor()
    ed.set_tilt(8.0, 20.0)
    ed.set_size(5.0, 11.5)
    ed.flush()
    assert ed.is_edited and ed.current_pose.diameter_mm == 5.0 and ed.current_pose.catalog_ref is None
    v = gate.graph.a["implant_candidates"].version
    ed.restore_ai()
    assert ed.current_pose.same_as(ed.ai_pose) and not ed.is_edited
    assert gate.graph.a["implant_candidates"].version == v + 1
    assert gate.graph.a["implant_candidates"].state == "draft_ai"


def test_editing_approved_step_reopens_and_can_be_reapproved() -> None:
    ed, gate, _t, _s, _h = _editor()
    gate.approve_step(7, actor=ACTOR)
    gate.approve_step(8, actor=ACTOR)
    assert gate.is_artifact_approved("approved_plan")
    ed.set_platform((0.0, 0.0, 3.0))
    ed.flush()
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"
    assert not gate.is_artifact_approved("approved_plan")  # downstream bị vô hiệu
    assert not gate.can_open_step(8)
    ed.undo()
    gate.approve_step(7, actor=ACTOR)  # không kẹt: augmentation_plan đã về nháp
    assert gate.is_artifact_approved("implant_candidates") and gate.is_artifact_approved("augmentation_plan")


def test_edit_refused_without_actor_or_when_step_locked() -> None:
    ed, gate, _t, _s, holder = _editor(actor="")
    with pytest.raises(PlacementEditError, match="mã bác sĩ"):
        ed.set_platform((0.0, 0.0, 3.0))
    assert ed.current_pose.same_as(ed.ai_pose)
    holder["actor"] = "ai"
    with pytest.raises(PlacementEditError):
        ed.set_size(5.0, 10.0)
    bundle = _bundle()
    g2 = WorkflowGate("mandible")  # chưa duyệt Bước 1-6 -> Bước 7 khóa
    ed2 = PlacementEditor(EditContext.from_bundle(bundle), g2, EditPose.from_pose(bundle.selected_implant),
                          actor_provider=lambda: ACTOR, step_available=g2.can_open_step)
    with pytest.raises(PlacementEditError, match="Bước 7 đang khóa"):
        ed2.set_platform((0.0, 0.0, 3.0))
    with pytest.raises(WorkflowGateError):
        g2.record_placement_edit("implant_candidates", "agent-x")


def test_scene_handle_drag_flows_into_pose_and_scene_gets_programmatic_moves() -> None:
    ed, gate, timer, scene, _h = _editor(with_scene=True)
    assert scene.shown[0][1] is True  # dựng mô hình ban đầu
    m = np.eye(4)
    m[:3, 3] = (0.0, 0.0, -1.5)  # kéo tay: tịnh tiến 1.5 mm
    ed.on_scene_transform(m)
    assert ed.current_pose.platform_lps[2] == pytest.approx(2.5)
    n_shown = len(scene.shown)
    timer.fire()
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"
    ed.set_platform((0.0, 0.0, 1.0))  # nhập số -> cảnh cập nhật theo
    assert len(scene.shown) == n_shown + 1 and not scene.shown[-1][1]
    ed.set_size(4.0, 12.0)
    assert scene.shown[-1][1] is True  # đổi kích thước -> dựng lại mô hình
    ed.dispose()
    assert scene.disposed


def test_set_tip_reaims_axis_keeping_platform_and_length() -> None:
    ed, *_ = _editor()
    ed.set_tip((3.0, 0.0, 4.0 - 10.0 * math.cos(math.radians(17.0)) + 0.0))
    p = ed.current_pose
    assert p.platform_lps == ed.ai_pose.platform_lps and p.length_mm == 10.0
    assert abs(p.axis_lps[2]) < 1.0 and p.axis_lps[0] > 0.0


def test_catalog_pick_and_size_match_sets_catalog_ref() -> None:
    ed, *_ = _editor()
    ed.ctx.catalog = (SimpleNamespace(ref="T-4.5x12", diameter_mm=4.5, length_mm=12.0, kind="standard"),)
    ed.pick_catalog("T-4.5x12")
    assert ed.current_pose.catalog_ref == "T-4.5x12" and ed.current_pose.diameter_mm == 4.5
    ed.set_size(4.5, 12.0)
    assert ed.current_pose.catalog_ref == "T-4.5x12"
    ed.set_size(4.6, 12.0)
    assert ed.current_pose.catalog_ref is None
    with pytest.raises(PlacementEditError):
        ed.pick_catalog("không-có")


def test_session_blocks_pdf_export_and_flags_edit() -> None:
    ed, gate, _t, _s, _h = _editor()
    s = ShellSession(pathway="mandible")
    s.gate = gate
    s.plan_edit = ed
    s.demo_bundle = SimpleNamespace(is_real=False, pdf_path=Path("x.pdf"))
    assert s.approval_blocker(7) is None and not s.plan_is_hand_edited()
    ed.set_platform((0.0, 0.0, 2.0))
    assert s.approval_blocker(7) is not None  # đang chờ kiểm
    ed.flush()
    assert s.plan_is_hand_edited() and "FAIL" in s.approval_blocker(7)
    with pytest.raises(WorkflowGateError, match="chỉnh tay"):
        s.export_demo_report(Path("."), ACTOR)
