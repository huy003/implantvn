"""V2-50: Opus 5.5 recheck P1-1/P1-2/P1-3 clinical gates + P2-5/P2-6/P2-7.

Synthetic phantoms with analytic answers. Test thresholds are TEST values, not clinical ones.
"""
from __future__ import annotations

import gc
import sys
import weakref
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

EXT = Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"
sys.path.insert(0, str(EXT))
from ImplantVNLib.logic import canal_step, launcher  # noqa: E402
from ImplantVNLib.logic.canal_step import build_canal_draft  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    CLINICIAN_CANAL_INPUT,
    FAIL,
    PASS,
    UNKNOWN,
    EditContext,
    EditPose,
    build_editor_for_session,
    evaluate_pose,
    sync_clinician_canal,
)
from ImplantVNLib.logic.session_state import CADState, SessionState, SessionStateError  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate  # noqa: E402
from ImplantVNLib.logic.workflow_gate import is_ai_actor as gate_is_ai_actor  # noqa: E402
from ImplantVNLib.ui import prosthetic_panel, session_panel  # noqa: E402
from ImplantVNLib.ui.canal_panel import CanalPanel, _CanalTimer  # noqa: E402
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter  # noqa: E402
from ImplantVNLib.ui.session_panel import SessionPanel  # noqa: E402
sys.path.pop(0)

from ivn.decision.model import Constraint, DecisionConfig, Objective  # noqa: E402
from ivn.review import Artifact, ReviewError, ReviewGraph, is_ai_actor  # noqa: E402

DOCTOR = "SYNTHETIC-REVIEWER-1"


# ----------------------------------------------------------------- P1-2 harness
def _canal_harness(monkeypatch, actor):
    """Real CanalPanel/_update_draft/ShellSessionAdapter/ReviewGraph without Qt or VTK (as V2-39)."""
    who = {"actor": actor}
    points = []
    scene = canal_step.SlicerCanalScene.__new__(canal_step.SlicerCanalScene)
    scene.model, scene.markups, scene.volume_node = Mock(), Mock(), Mock()
    scene.affine_lps = np.eye(4)
    scene.volume_node.GetImageData.return_value.GetExtent.return_value = (0, 10, 0, 10, 0, 10)
    scene._check_nodes = Mock()
    scene.point_indices = lambda: range(len(points))
    scene._point_ras = points.__getitem__
    scene.draft = scene.error = None
    scene._inputs = ((), 1.)
    monkeypatch.setattr(canal_step, "tube_polydata_ras", lambda draft: object())

    bundle = SimpleNamespace(pathway="mandible")
    editor = SimpleNamespace(preview_only=False, current_pose=None, set_clinician_canal=Mock(return_value=True))
    session = SimpleNamespace(
        gate=WorkflowGate(), demo_bundle=bundle, demo_mode=False, plan_edit=editor, layers=SimpleNamespace(mode="clinician"),
        demo_scene=SimpleNamespace(volume_node=scene.volume_node), is_real_case=lambda: False, real_inputs={},
    )

    class Shell:
        def refresh(self):
            pass

        def request_refresh(self):
            pass

    shell = Shell()
    panel = shell.canal_panel = CanalPanel(session, lambda: who["actor"], shell.request_refresh)
    panel._bundle, panel._scene, panel._volume = bundle, scene, scene.volume_node
    panel._points = Mock(currentRow=0, count=1)
    panel._radius = SimpleNamespace(value=1.)
    panel._status = Mock()
    panel._sync_selection = Mock()
    panel.refresh = panel._update_status
    panel._timer = _CanalTimer(Mock())
    panel._timer.timeout.connect(panel._update_draft)
    adapter = shell.session_adapter = ShellSessionAdapter(
        session, editor_provider=lambda: None, window_step_provider=lambda: None,
        actor_provider=lambda: who["actor"], status=pytest.fail, refresh=shell.refresh,
    )
    adapter.panel.bind_case(SessionState("synthetic", "SYNTHETIC_PHANTOM", "bundle", session.gate, CADState()))
    adapter._remember_versions()
    return SimpleNamespace(points=points, scene=scene, session=session, panel=panel, adapter=adapter,
                           graph=session.gate.graph, editor=editor, who=who)


def _edit(h):
    h.panel._queue_update()
    return h.panel.approval_blocker()


def _approve_all(gate):
    for step in range(1, 10):
        gate.approve_step(step, DOCTOR)
    assert gate.can_export_report()


def _assert_invalidated(h, version, state):
    canal = h.graph.a["anatomy_canal"]
    assert canal.version == version + 1 and canal.state == state
    for aid in ("bone_measurements", "implant_candidates", "approved_plan", "report_bundle"):
        assert h.graph.a[aid].state == "superseded", aid
    assert not h.session.gate.can_export_report()


@pytest.mark.parametrize("actor,state", [("doctor", "edited_by_clinician"), ("ai", "draft_ai")])
def test_p1_2_delete_approved_canal_to_one_and_zero_points_supersedes_plan(monkeypatch, actor, state):
    h = _canal_harness(monkeypatch, "doctor")
    h.points.extend([[0., 0., 0.], [0., 0., 2.]])
    assert _edit(h) is None
    _approve_all(h.session.gate)
    h.who["actor"] = actor  # an AI-attributed change after approval must invalidate too
    plan_version = h.graph.a["approved_plan"].version

    version = h.graph.a["anatomy_canal"].version
    h.points.pop()  # 1 point
    assert _edit(h)
    assert h.panel.draft is None
    _assert_invalidated(h, version, state)
    if actor == "doctor":
        snapshot = deepcopy((h.graph.a, h.graph.log))
        h.adapter._sync_inputs()  # the adapter must not version the same change twice
        assert (h.graph.a, h.graph.log) == snapshot
        assert len(h.adapter.panel.current_cad.canal_points_lps) == 1 and h.adapter.panel._stack.can_undo
    assert h.panel.approval_blocker() and h.graph.a["anatomy_canal"].version == version + 1  # no-op re-check

    version += 1
    h.points.pop()  # 0 points
    assert _edit(h)
    _assert_invalidated(h, version, state)
    assert h.graph.a["approved_plan"].version == plan_version  # superseded, not silently re-drafted


@pytest.mark.parametrize("breakage", ["radius_zero", "radius_negative", "out_of_fov"])
def test_p1_2_invalid_input_on_approved_canal_supersedes_plan(monkeypatch, breakage):
    h = _canal_harness(monkeypatch, "doctor")
    h.points.extend([[0., 0., 0.], [0., 0., 2.]])
    assert _edit(h) is None
    _approve_all(h.session.gate)
    version = h.graph.a["anatomy_canal"].version
    if breakage == "radius_zero":
        h.panel._radius.value = 0.
    elif breakage == "radius_negative":
        h.panel._radius.value = -1.
    else:
        h.points[1][2] = 10.000001
    assert _edit(h)
    _assert_invalidated(h, version, "edited_by_clinician")


def test_p1_2_never_approved_draft_keeps_v2_39_no_version_path(monkeypatch):
    h = _canal_harness(monkeypatch, "doctor")
    h.points.append([0., 0., 0.])
    snapshot = deepcopy((h.graph.a, h.graph.log))
    assert _edit(h)  # first point of a fresh draft
    assert (h.graph.a, h.graph.log) == snapshot
    h.points.append([0., 0., 2.])
    assert _edit(h) is None
    version = h.graph.a["anatomy_canal"].version
    h.points.pop()  # edited_by_clinician, never approved -> still no version
    assert _edit(h)
    assert h.graph.a["anatomy_canal"].version == version
    assert all(e["to"] != "approved" for e in h.graph.log if e["artifact"] == "anatomy_canal")


def test_p1_2_states_other_than_draft_count_as_locked(monkeypatch):
    h = _canal_harness(monkeypatch, "doctor")
    h.points.extend([[0., 0., 0.], [0., 0., 2.]])
    assert _edit(h) is None
    h.session.gate.begin_review("anatomy_canal", DOCTOR)  # under_review, never approved
    version = h.graph.a["anatomy_canal"].version
    h.points.pop()
    assert _edit(h)
    assert h.graph.a["anatomy_canal"].version == version + 1


def test_p1_1_canal_panel_pushes_clinician_canal_into_step7(monkeypatch):
    h = _canal_harness(monkeypatch, "doctor")
    assert h.session.real_inputs[CLINICIAN_CANAL_INPUT]() is None  # nothing drawn: AI mask fallback
    h.points.extend([[0., 0., 0.], [0., 0., 2.]])
    assert _edit(h) is None
    path, error = h.editor.set_clinician_canal.call_args.args
    assert path is h.panel.draft.path and error is None
    h.points.pop()
    assert _edit(h)
    path, error = h.editor.set_clinician_canal.call_args.args
    assert path is None and "hai điểm" in error


# ----------------------------------------------------------------- P1-1 phantom
def _canal_bundle(*, ai_mask=True):
    """1 mm grid, LPS = index - 20. Implant D4 L10 at (0,0,4) along -S: axis segment z in [-6, 4]."""
    n = 40
    affine = np.eye(4)
    affine[:3, 3] = (-20.0, -20.0, -20.0)
    z = np.arange(n)[:, None, None] - 20.0
    y = np.arange(n)[None, :, None] - 20.0
    x = np.arange(n)[None, None, :] - 20.0
    masks = {"bone": (np.abs(x) <= 10) & (np.abs(y) <= 10) & (z <= 5) & (z >= -20)}
    if ai_mask:
        # AI canal 2 mm too far laterally (voxels from x = 6): K7 mask clearance 2.197 mm, PASS on its own.
        masks["mandibular_canal"] = (x >= 6) & (x <= 8) & (np.abs(z + 1) <= 1) & (np.abs(y) <= 10)
    cons = (Constraint("C-CANAL", "clearance_canal_effective_mm", ">=", 1.5, source="test"),
            Constraint("C-COL", "collision_canal", "==", False, source="test"))
    return SimpleNamespace(
        is_real=False, data_kind="SYNTHETIC_PHANTOM", pathway="mandible",
        volume_data=np.zeros((n, n, n), dtype=np.float32), volume_affine_lps=affine,
        masks={k: SimpleNamespace(data=v, affine_ijk_to_lps=affine) for k, v in masks.items()},
        decision_config=DecisionConfig("T", DOCTOR, cons, (Objective("estimated_cost_vnd", "min"),)),
        measurement_params={"error_budget_mm": 0.2, "min_wall_mm": 1.0, "bl_dir_lps": [1.0, 0.0, 0.0]},
        selected_implant=SimpleNamespace(diameter_mm=4.0, length_mm=10.0, platform_lps=(0.0, 0.0, 4.0),
                                         axis_lps=(0.0, 0.0, -1.0), catalog_ref=None, graft_type="none"),
        selected_option_id="opt",
    )


POSE = EditPose((0.0, 0.0, 4.0), (0.0, 0.0, -1.0), 4.0, 10.0)
# Straight canal along P at x = 3.4, z = -1, radius 1: analytic gap 3.4 - 2 - 1 = 0.4 mm.
CLINICIAN = build_canal_draft([(3.4, -8.0, -1.0), (3.4, 0.0, -1.0), (3.4, 8.0, -1.0)], 1.0, input_frame="CBCT_LPS")


def test_p1_1_ai_mask_alone_reports_the_optimistic_pass():
    report = evaluate_pose(EditContext.from_bundle(_canal_bundle()), POSE)
    assert report.metrics["clearance_canal_mm"] > 2.0
    assert report.row("clearance_canal_effective_mm").status == PASS and report.verdict == PASS


def test_p1_1_clinician_canal_closer_than_ai_mask_wins():
    ctx = EditContext.from_bundle(_canal_bundle())
    ctx.clinician_canal = CLINICIAN.path
    report = evaluate_pose(ctx, POSE)
    step3_gap = CLINICIAN.implant_gap_mm(POSE)
    print("V2-50 P1-1 analytic=0.400 step3=%.6f step7=%.6f eff=%.6f verdict=%s" % (
        step3_gap, report.metrics["clearance_canal_mm"], report.metrics["clearance_canal_effective_mm"], report.verdict))
    assert step3_gap == pytest.approx(0.4, abs=1e-9)
    assert report.metrics["clearance_canal_mm"] == step3_gap <= 0.4 + 1e-9
    assert report.metrics["clearance_canal_effective_mm"] == pytest.approx(0.4 - 0.2, abs=1e-9)
    assert report.metrics["collision_canal"] is False
    assert report.row("clearance_canal_effective_mm").status == FAIL and report.verdict == FAIL


def test_p1_1_min_rule_keeps_ai_mask_when_it_is_closer():
    far = build_canal_draft([(9.0, -8.0, -1.0), (9.0, 8.0, -1.0)], 1.0, input_frame="CBCT_LPS")
    ai_only = evaluate_pose(EditContext.from_bundle(_canal_bundle()), POSE).metrics
    ctx = EditContext.from_bundle(_canal_bundle())
    ctx.clinician_canal = far.path
    merged = evaluate_pose(ctx, POSE).metrics
    assert far.implant_gap_mm(POSE) == pytest.approx(6.0, abs=1e-9)
    assert merged["clearance_canal_mm"] == ai_only["clearance_canal_mm"]
    assert merged["clearance_canal_effective_mm"] == ai_only["clearance_canal_effective_mm"]


def test_p1_1_collision_with_clinician_canal_is_reported():
    hit = build_canal_draft([(2.5, -8.0, -1.0), (2.5, 8.0, -1.0)], 1.0, input_frame="CBCT_LPS")
    ctx = EditContext.from_bundle(_canal_bundle())
    ctx.clinician_canal = hit.path
    report = evaluate_pose(ctx, POSE)
    assert report.metrics["collision_canal"] is True and report.verdict == FAIL


def test_p1_1_clinician_canal_without_ai_mask_and_invalid_manual_canal_fail_closed():
    ctx = EditContext.from_bundle(_canal_bundle(ai_mask=False))
    assert "clearance_canal_mm" not in evaluate_pose(ctx, POSE).metrics  # unchanged fallback
    ctx.clinician_canal = CLINICIAN.path
    assert evaluate_pose(ctx, POSE).metrics["clearance_canal_mm"] == pytest.approx(0.4, abs=1e-9)

    bad = EditContext.from_bundle(_canal_bundle())
    bad.clinician_canal_error = "Cần ít nhất hai điểm điều khiển theo thứ tự dọc ống."
    report = evaluate_pose(bad, POSE)
    assert report.metrics["clearance_canal_effective_mm"] is None
    assert report.row("clearance_canal_effective_mm").status == UNKNOWN and report.verdict != PASS
    assert "Bước 3" in report.reasons["clearance_canal_effective_mm"]


def test_p1_1_no_manual_canal_is_byte_identical_to_previous_behaviour():
    base = evaluate_pose(EditContext.from_bundle(_canal_bundle()), POSE)
    session = SimpleNamespace(real_inputs={CLINICIAN_CANAL_INPUT: lambda: None})
    ctx = EditContext.from_bundle(_canal_bundle())
    from ImplantVNLib.logic.implant_edit import clinician_canal_for

    ctx.clinician_canal, ctx.clinician_canal_error = clinician_canal_for(session)
    again = evaluate_pose(ctx, POSE)
    assert again.metrics == base.metrics and again.verdict == base.verdict
    assert clinician_canal_for(SimpleNamespace()) == (None, None)

    def broken():
        raise RuntimeError("panel gone")

    path, error = clinician_canal_for(SimpleNamespace(real_inputs={CLINICIAN_CANAL_INPUT: broken}))
    assert path is None and "RuntimeError" in error


def _editor_session(provider):
    bundle = _canal_bundle()
    gate = WorkflowGate()
    for step in range(1, 7):
        gate.approve_step(step, DOCTOR)
    return SimpleNamespace(
        demo_bundle=bundle, real_seed=None, demo_mode=False, demo_scene=None, gate=gate,
        layers=SimpleNamespace(mode="clinician"), step_available=lambda idx: True,
        approved_values=lambda: None, real_inputs={CLINICIAN_CANAL_INPUT: provider}, plan_edit=None,
    )


def test_p1_1_step7_editor_reads_and_resyncs_the_clinician_canal():
    state = {"canal": None}
    session = _editor_session(lambda: state["canal"])
    editor = session.plan_edit = build_editor_for_session(session, actor_provider=lambda: DOCTOR)
    assert editor.last_report.metrics["clearance_canal_mm"] > 2.0 and editor.last_report.verdict == PASS

    state["canal"] = CLINICIAN.path  # clinician corrects the canal at Step 3
    assert sync_clinician_canal(session) is True
    assert editor.report_is_current
    assert editor.last_report.metrics["clearance_canal_mm"] <= 0.4 + 1e-9
    assert editor.last_report.verdict == FAIL
    assert sync_clinician_canal(session) is False  # unchanged canal: no re-measure

    state["canal"] = "Điểm thứ 2 nằm ngoài FOV CBCT."
    assert sync_clinician_canal(session) is True
    assert editor.last_report.metrics["clearance_canal_mm"] is None and editor.last_report.verdict != PASS

    fresh = build_editor_for_session(_editor_session(lambda: CLINICIAN.path), actor_provider=lambda: DOCTOR)
    assert fresh.last_report.metrics["clearance_canal_mm"] <= 0.4 + 1e-9


# ----------------------------------------------------------------- P1-3
def _cad(radius):
    return CADState(canal_points_lps=((0.0, 0.0, 0.0), (0.0, 0.0, 2.0)), canal_radius_mm=radius)


def test_p1_3_failed_open_unbinds_and_blocks_undo_redo_record(monkeypatch, tmp_path):
    live = SimpleNamespace(gate=WorkflowGate())
    gate_a, gate_b = live.gate, WorkflowGate()
    applied = []

    def install(state, bundle):
        live.gate = state.gate  # the live session is already case B ...
        raise RuntimeError("apply_cad failed")  # ... when the scene restore fails

    panel = SessionPanel(capture=Mock(), install=install, apply_cad=applied.append, actor_provider=lambda: DOCTOR,
                         status=Mock(), live_gate=lambda: live.gate)
    panel.bind_case(SessionState("A", "SYNTHETIC_PHANTOM", "bundle", gate_a, CADState()))
    panel.record_edit(_cad(1.0))
    panel.record_edit(_cad(1.5))
    panel.undo()
    assert panel._stack.can_undo and panel._stack.can_redo

    state_b = SessionState("B", "SYNTHETIC_PHANTOM", "bundle", gate_b, CADState())
    monkeypatch.setattr(session_panel, "load_session", lambda path: state_b)
    monkeypatch.setattr(session_panel, "load_session_bundle", lambda path, state: object())
    with pytest.raises(RuntimeError, match="apply_cad failed"):
        panel.open(tmp_path / "b.ivnsession")
    assert panel._stack is None and panel._bound is None and live.gate is gate_b

    applied.clear()
    snapshot = deepcopy((gate_a.graph.a, gate_a.graph.log, gate_b.graph.a, gate_b.graph.log))
    for action in (panel.undo, panel.redo, lambda: panel.record_edit(_cad(2.0))):
        with pytest.raises(SessionStateError):
            action()
    assert applied == []
    assert (gate_a.graph.a, gate_a.graph.log, gate_b.graph.a, gate_b.graph.log) == snapshot


def test_p1_3_swapped_live_gate_blocks_every_command_before_flush():
    live = SimpleNamespace(gate=WorkflowGate())
    flushed, applied = [], []
    panel = SessionPanel(capture=Mock(), install=Mock(), apply_cad=applied.append, actor_provider=lambda: DOCTOR,
                         status=Mock(), before_action=lambda: flushed.append(1), live_gate=lambda: live.gate)
    panel.bind_case(SessionState("A", "SYNTHETIC_PHANTOM", "bundle", live.gate, CADState()))
    panel.record_edit(_cad(1.0))
    panel.undo()
    flushed.clear()
    applied.clear()
    live.gate = WorkflowGate()  # another case is on screen without bind_case
    assert not panel.is_bound_to_live()
    for action in (panel.undo, panel.redo, lambda: panel.record_edit(_cad(3.0))):
        with pytest.raises(SessionStateError, match="Ca đang mở đã thay đổi"):
            action()
    assert flushed == [] and applied == []


class _FakeShellSession:
    def __init__(self):
        self.gate = WorkflowGate()
        self.demo_mode = False
        self.demo_bundle = SimpleNamespace(data_kind="SYNTHETIC_PHANTOM", case_key="a", pathway="mandible")
        self.layers = SimpleNamespace(mode="clinician")
        self.plan_edit = None
        self.case_id, self.current_step, self.site_fdi = "A", 3, 46
        self.real_fdi_confirmed_by = self.real_seed = self.demo_scene = None

    def switch_mode(self, mode):
        self.layers.mode = mode

    def load_demo_bundle(self, bundle, scene=None):
        self.demo_bundle, self.gate = bundle, WorkflowGate()

    def step_available(self, _idx):
        return True

    def select_step(self, idx):
        self.current_step = idx

    def is_real_case(self):
        return False

    def is_clinic_case(self):
        return False


def test_p1_3_shell_adapter_failed_install_cannot_write_case_a_onto_case_b(monkeypatch, tmp_path):
    session = _FakeShellSession()
    statuses = []
    adapter = ShellSessionAdapter(session, editor_provider=lambda: None, window_step_provider=lambda: None,
                                  actor_provider=lambda: DOCTOR, status=statuses.append, refresh=lambda: None)
    adapter.bind_case()
    gate_a = session.gate
    assert adapter.panel._live_gate() is gate_a
    adapter.panel.record_edit(_cad(1.0))
    assert adapter.panel._stack.can_undo

    gate_b = WorkflowGate()
    state_b = SessionState("B", "SYNTHETIC_PHANTOM", "bundle", gate_b, _cad(2.0))
    bundle_b = SimpleNamespace(data_kind="SYNTHETIC_PHANTOM", case_key="b", pathway="mandible")
    monkeypatch.setattr(session_panel, "load_session", lambda path: state_b)
    monkeypatch.setattr(session_panel, "load_session_bundle", lambda path, state: bundle_b)
    calls = []

    def failing_apply(cad):
        calls.append(cad)
        raise SessionStateError("Không thể khôi phục lưới IOS của phiên.")

    monkeypatch.setattr(adapter, "apply_cad", failing_apply)
    with pytest.raises(SessionStateError):
        adapter.panel.open(tmp_path / "b.ivnsession")
    assert session.gate is gate_b and session.demo_bundle is bundle_b
    assert adapter.panel._stack is None and adapter.panel._bound is None

    calls.clear()
    snapshot = deepcopy((gate_a.graph.a, gate_a.graph.log, gate_b.graph.a, gate_b.graph.log))
    for action in (adapter.panel.undo, adapter.panel.redo,
                   lambda: adapter.panel.record_edit(_cad(4.0))):
        with pytest.raises(SessionStateError):
            action()
    adapter._record(canal_radius_mm=5.0)  # editor commit path: BLOCKED, no snapshot painted
    assert calls == [] and statuses and statuses[-1].startswith("BLOCKED")
    assert (gate_a.graph.a, gate_a.graph.log, gate_b.graph.a, gate_b.graph.log) == snapshot


# ----------------------------------------------------------------- P2-7 / P2-5 / P2-6
AI_IDS = ["", "  ", "ai", "AI", "system", "System ", "claude", "Claude-Opus-5.5", "gemini", "gemini-3-pro", "codex",
          "codex2", "openai", "gpt", "gpt-4o", "chatgpt", "bot", "assistant", "llm", "agent", "agent-neon",
          "Agent_Carbon", "subagent", "anthropic", "copilot", "antigravity", "dr.claude", "review@bot", None, 7]
HUMAN_IDS = [DOCTOR, "BAC-SI-TAI-MAY", "dr_a", "dr_minh", "doctor", "BS-Hai", "reviewer"]


def _chain():
    g = ReviewGraph()
    g.add(Artifact("a", "seg"))
    g.transition("a", "under_review", by=DOCTOR)
    return g


@pytest.mark.parametrize("by", AI_IDS)
def test_p2_7_review_graph_rejects_every_ai_identity(by):
    g = _chain()
    with pytest.raises(ReviewError):
        g.transition("a", "approved", by=by)
    assert g.a["a"].state == "under_review"
    assert is_ai_actor(by)


@pytest.mark.parametrize("by", HUMAN_IDS)
def test_p2_7_review_graph_accepts_identified_humans(by):
    g = _chain()
    g.transition("a", "approved", by=by)
    assert g.a["a"].state == "approved" and not is_ai_actor(by)


def test_p2_7_review_check_is_at_least_as_strict_as_workflow_gate():
    for by in AI_IDS + HUMAN_IDS:
        if isinstance(by, str) and gate_is_ai_actor(by):
            assert is_ai_actor(by), by


def test_p2_5_launcher_strips_optimize_and_startup():
    env = {"PYTHONOPTIMIZE": "2", "PYTHONSTARTUP": "/tmp/evil.py", "PYTHONPATH": "x", "PATH": "p"}
    child = launcher.build_environment(root=Path.cwd(), env=env, platform="win32")
    assert "PYTHONOPTIMIZE" not in child and "PYTHONSTARTUP" not in child and "PYTHONPATH" not in child
    assert child["PATH"] == "p" and child["PYTHONUTF8"] == "1"


def test_p2_6_prosthetic_input_key_holds_the_bundle_not_its_address():
    class Bundle:
        pass

    def key_for(bundle):
        fake = SimpleNamespace(
            session=SimpleNamespace(demo_bundle=bundle, demo_mode=False, real_fdi_confirmed=46,
                                    current_real_pose=lambda: None),
            _ios_provider=None,
        )
        return prosthetic_panel.ProstheticPanel._input_key(fake)

    bundle = Bundle()
    ref = weakref.ref(bundle)
    key = key_for(bundle)
    assert not isinstance(key[0], int)
    assert key == key_for(bundle) and key[:2] == key_for(bundle)[:2]
    assert key != key_for(Bundle())
    del bundle
    gc.collect()
    assert ref() is not None  # the key keeps the bundle alive, so its id cannot be reused


# =========================================================== AUDIT-V250 fixes (P1-1a/b/c, P2)
from dataclasses import asdict  # noqa: E402

from ImplantVNLib.logic import real_plan  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    PlacementEditError,
    PlacementEditor,
    SlicerImplantScene,
    edit_context_for_session,
    safety_report_blocker,
)
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGateError  # noqa: E402
from ImplantVNLib.ui.main_shell import ImplantVNShellView  # noqa: E402

# Straight canal along P at LPS x = c, z = -1, radius 1 next to the implant D4 (axis x = 0):
# analytic Step 3 gap = c - 2 - 1. The phantom AI mask alone measures 2.197 mm (PASS).
AI_MASK_GAP = 2.197


def _canal_at(c, radius=1.0):
    return build_canal_draft([(c, -8.0, -1.0), (c, 0.0, -1.0), (c, 8.0, -1.0)], radius, input_frame="CBCT_LPS")


def _ras_line(c):
    """Same canal as RAS control points (what the Step 3 markups node holds)."""
    return [[-c, 8.0, -1.0], [-c, 0.0, -1.0], [-c, -8.0, -1.0]]


def _shell_case(monkeypatch):
    """Real ShellSession + CanalPanel (headless, as V2-39) + ImplantVNShellView._on_approve_step on phantom."""
    bundle = _canal_bundle()
    bundle.locks, bundle.case_id, bundle.site_fdi, bundle.pdf_path = {}, "SYN-CANAL", 46, Path("x.pdf")
    session = ShellSession(pathway="mandible")
    session.demo_bundle = bundle
    points = []
    scene = canal_step.SlicerCanalScene.__new__(canal_step.SlicerCanalScene)
    scene.model, scene.markups, scene.volume_node = Mock(), Mock(), Mock()
    scene.affine_lps = np.asarray(bundle.volume_affine_lps, dtype=float)
    scene.volume_node.GetImageData.return_value.GetExtent.return_value = (0, 39, 0, 39, 0, 39)
    scene._check_nodes = Mock()
    scene.point_indices = lambda: range(len(points))
    scene._point_ras = points.__getitem__
    scene.draft = scene.error = None
    scene._inputs = ((), 1.)
    monkeypatch.setattr(canal_step, "tube_polydata_ras", lambda draft: object())
    session.demo_scene = SimpleNamespace(volume_node=scene.volume_node)

    statuses = []
    view = ImplantVNShellView.__new__(ImplantVNShellView)
    view.session = session
    view._clinician_input = SimpleNamespace(text=DOCTOR)
    view._set_status = statuses.append
    view.refresh = lambda: None
    panel = view.canal_panel = CanalPanel(session, lambda: DOCTOR, lambda: None)
    panel._bundle, panel._scene, panel._volume = bundle, scene, scene.volume_node
    panel._points = Mock(currentRow=0, count=1)
    panel._radius = SimpleNamespace(value=1.)
    panel._status = Mock()
    panel._sync_selection = Mock()
    panel.refresh = panel._update_status
    queued = []
    panel._timer = _CanalTimer(lambda _delay, cb: queued.append(cb))
    panel._timer.timeout.connect(panel._update_draft)

    def draw(c):
        points[:] = _ras_line(c)
        panel._queue_update()
        return panel.approval_blocker()

    def approve(step):
        statuses.clear()
        view._on_approve_step(step)
        return statuses[-1] if statuses else ""

    return SimpleNamespace(session=session, view=view, panel=panel, points=points, queued=queued,
                           draw=draw, approve=approve, statuses=statuses)


def _step_approved(gate, step):
    return all(gate.graph.a[aid].state == "approved" for aid in gate.step_artifacts(step))


def test_p1_1b_canal_moved_into_collision_after_full_approval_blocks_steps_7_8_9_and_export(monkeypatch):
    h = _shell_case(monkeypatch)
    s, gate = h.session, h.session.gate
    assert h.draw(9.0) is None  # far canal: AI mask (2.197 mm) decides, PASS
    for step in range(1, 7):
        h.approve(step)
        assert _step_approved(gate, step), (step, h.statuses)
    editor = s.plan_edit = build_editor_for_session(s, actor_provider=lambda: DOCTOR)
    assert editor.last_report.verdict == PASS and editor.last_report.metrics["clearance_canal_mm"] > 2.0
    for step in (7, 8, 9):
        h.approve(step)
        assert _step_approved(gate, step), (step, h.statuses)
    assert gate.can_export_report() and s.plan_safety_blocker() is None

    # Back to Step 3: implant untouched, canal moved into the implant (analytic gap -0.3 mm).
    assert h.draw(2.7) is None
    assert h.panel.clearance_mm == pytest.approx(-0.3, abs=1e-9)
    assert not gate.can_export_report()  # export closes immediately
    rep = editor.last_report
    print("V2-50 P1-1b step3=%.6f step7=%.6f collision=%s verdict=%s edited=%s" % (
        h.panel.clearance_mm, rep.metrics["clearance_canal_mm"], rep.metrics["collision_canal"], rep.verdict,
        editor.is_edited))
    assert rep.metrics["clearance_canal_mm"] == pytest.approx(-0.3, abs=1e-9)
    assert rep.metrics["collision_canal"] is True and rep.verdict == FAIL
    assert editor.is_edited is False and editor.report_is_current  # error comes only from the canal edit

    for step in range(3, 7):  # re-review 3-6
        h.approve(step)
        assert _step_approved(gate, step), (step, h.statuses)
    status7 = h.approve(7)
    assert status7.startswith("BLOCKED") and "FAIL" in status7
    assert not _step_approved(gate, 7)
    for step in (8, 9):
        h.approve(step)
        assert not _step_approved(gate, step)
        assert s.approval_blocker(step) and "FAIL" in s.approval_blocker(step)
    # Even if Step 7 is pushed through another path, Steps 8/9 stay blocked by the live safety report.
    gate.approve_step(7, DOCTOR)
    status8 = h.approve(8)
    assert status8.startswith("BLOCKED") and not _step_approved(gate, 8)
    assert gate.graph.a["approved_plan"].state != "approved"
    assert gate.can_export_report() is False
    with pytest.raises(WorkflowGateError, match="FAIL|Chưa duyệt"):
        s.export_demo_report(Path("."), DOCTOR)
    # Step 8 / PDF numbers are those of Step 7 (P1-1a).
    s.real_seed = None
    assert asdict(real_plan.evaluate_current(s)[2]) == asdict(editor.last_report)


def _shell_session(provider, *, approve_to=6):
    bundle = _canal_bundle()
    bundle.locks, bundle.case_id, bundle.case_key, bundle.site_fdi = {}, "SYN-CANAL", "syn_canal", 46
    session = ShellSession(pathway="mandible")
    session.demo_bundle = bundle
    session.real_inputs[CLINICIAN_CANAL_INPUT] = provider
    session.real_seed = bundle.selected_implant  # real_plan.current_pose without an editor
    for step in range(1, approve_to + 1):
        session.gate.approve_step(step, DOCTOR)
    return session


@pytest.mark.parametrize("source,gap,verdict,collision", [
    (None, AI_MASK_GAP, PASS, False),
    (_canal_at(3.8).path, 0.8, FAIL, False),
    (_canal_at(2.7).path, -0.3, FAIL, True),
    ("Điểm thứ 2 nằm ngoài FOV CBCT.", None, UNKNOWN, None),
])
def test_p1_1a_step7_step8_and_pdf_share_one_context_with_and_without_editor(source, gap, verdict, collision):
    session = _shell_session(lambda: source)
    ctx_a, _p, no_editor = real_plan.evaluate_current(session)  # editor never created
    assert ctx_a.clinician_canal is (source if not isinstance(source, str) else None)
    assert ctx_a.clinician_canal_error == (source if isinstance(source, str) else None)
    blocked_without_editor = session.approval_blocker(8)
    editor = session.plan_edit = build_editor_for_session(session, actor_provider=lambda: DOCTOR)
    step7 = editor.last_report
    _c, _p, with_editor = real_plan.evaluate_current(session)
    print("V2-50 P1-1a source=%s S7=%s %s %s evaluate_current=%s %s %s" % (
        type(source).__name__, step7.metrics["clearance_canal_mm"], step7.metrics["collision_canal"], step7.verdict,
        no_editor.metrics["clearance_canal_mm"], no_editor.metrics["collision_canal"], no_editor.verdict))
    assert asdict(no_editor) == asdict(step7) == asdict(with_editor)
    assert step7.verdict == verdict and step7.metrics["collision_canal"] is collision
    if gap is None:
        assert step7.metrics["clearance_canal_mm"] is None
    else:
        assert step7.metrics["clearance_canal_mm"] == pytest.approx(gap, abs=1e-3)
    # Approval verdict identical with and without the Step 7 editor, for every downstream step.
    for step in (7, 8, 9):
        assert (session.approval_blocker(step) is None) == (verdict == PASS)
    assert (blocked_without_editor is None) == (verdict == PASS)


def test_p1_1a_pdf_uses_the_clinician_canal_and_refuses_a_stale_approval(monkeypatch):
    state = {"canal": _canal_at(9.0).path}
    session = _shell_session(lambda: state["canal"], approve_to=9)
    session._approved = SimpleNamespace()
    editor = session.plan_edit = build_editor_for_session(session, actor_provider=lambda: DOCTOR)
    session.real_decision_pose = editor.current_pose
    captured = {}
    vendor_seq = SimpleNamespace(
        kit=SimpleNamespace(
            kit_ref="VEND-KIT-1",
            implant_ref="VEND-4010",
            sleeve_ref="VEND-SLV-1",
            source="Vendor IFU 2026 rev 1",
            catalog_version="vendor-2026.1",
            handpiece=SimpleNamespace(
                preset_id="VEND-HP-1",
                kit_ref="VEND-KIT-1",
                source="Vendor IFU 2026",
            ),
        )
    )

    def sections(_s, pose, report, _approved, **_kw):
        captured["report"] = report
        return [{"id": "drill_protocol", "tables": [["ok"]]}]

    monkeypatch.setattr(real_plan, "_validate_sequence_for_pose", lambda *a, **kw: None)
    monkeypatch.setattr(real_plan, "_verify_real_catalog_match", lambda *a, **kw: None)
    monkeypatch.setattr(real_plan, "build_real_report_sections", sections)
    import ivn.report_pdf as report_pdf

    monkeypatch.setattr(report_pdf, "render_sections_pdf", lambda sec, case_id, target: target)
    real_plan.export_real_report(session, Path("."), DOCTOR, drilling_sequence=vendor_seq)
    assert asdict(captured["report"]) == asdict(editor.last_report) and captured["report"].verdict == PASS

    # Canal source changes while the graph still says "approved" (stale/legacy state): the PDF path
    # re-measures with the clinician canal and refuses, it never prints the old AI-mask PASS.
    state["canal"] = _canal_at(2.7).path
    captured.clear()
    with pytest.raises(WorkflowGateError, match="FAIL"):
        real_plan.export_real_report(session, Path("."), DOCTOR, drilling_sequence=vendor_seq)
    assert captured == {}
    assert editor.last_report.metrics["collision_canal"] is True  # Step 7 editor synced to the same source
    state["canal"] = "Cần ít nhất hai điểm điều khiển theo thứ tự dọc ống."
    with pytest.raises(WorkflowGateError, match="ống thần kinh bắt buộc"):
        real_plan.export_real_report(session, Path("."), DOCTOR, drilling_sequence=vendor_seq)


def test_p1_1b_restored_pose_with_failing_canal_still_blocks_approval():
    session = _shell_session(lambda: _canal_at(3.4).path)  # gap 0.4 mm, FAIL on the AI pose itself
    editor = session.plan_edit = build_editor_for_session(session, actor_provider=lambda: DOCTOR)
    assert not editor.is_edited and editor.last_report.verdict == FAIL
    assert "FAIL" in editor.approval_blocker() and "FAIL" in session.approval_blocker(7)
    editor.set_platform((0.0, 0.0, 3.0))
    editor.flush()
    editor.undo()  # back to the original pose: is_edited False, still FAIL
    assert not editor.is_edited and editor.report_is_current and editor.last_report.verdict == FAIL
    assert "FAIL" in session.approval_blocker(9)
    assert safety_report_blocker(None) is not None  # no report -> blocked


class _MatrixScene(SlicerImplantScene):
    """Real SlicerImplantScene callbacks; MRML display and matrix replaced (no Slicer)."""

    def __init__(self, base, matrix):
        super().__init__(None, None, base)
        self.matrix = matrix
        self.shown = []

    def attach(self, editor):
        self._editor = editor

    def show_pose(self, pose, *, rebuild):
        self.shown.append(pose)

    def _follow_platform(self, pose, *, center=False):
        pass

    def _matrix_lps(self):
        return self.matrix

    def dispose(self):
        pass


class _Timer:
    def __init__(self):
        self.cb = None
        self.timeout = SimpleNamespace(connect=lambda fn: setattr(self, "cb", fn))

    def setSingleShot(self, _v):  # noqa: N802
        pass

    def start(self, _ms):
        pass

    def stop(self):
        pass


@pytest.mark.parametrize("accepted", [False, True])
def test_p1_1c_canal_change_during_drag_never_keeps_the_cached_pass(accepted):
    state = {"canal": None}
    session = _shell_session(lambda: state["canal"])
    bundle = session.demo_bundle
    ctx = edit_context_for_session(session)
    ai = EditPose.from_pose(bundle.selected_implant)
    scaled = np.eye(4)
    scaled[0, 0] = 2.0  # non-rigid -> rejected drag
    scene = _MatrixScene(ai, np.eye(4) if accepted else scaled)
    editor = session.plan_edit = PlacementEditor(ctx, session.gate, ai, actor_provider=lambda: DOCTOR,
                                                 step_available=session.step_available, scene=scene,
                                                 timer_factory=_Timer)
    cached = editor.last_report
    assert cached.verdict == PASS and cached.metrics["clearance_canal_mm"] == pytest.approx(AI_MASK_GAP, abs=1e-3)

    scene._on_interaction(None, "StartInteractionEvent")
    assert editor.pending
    state["canal"] = CLINICIAN.path  # Step 3 sync while dragging: gap 0.4 mm
    assert sync_clinician_canal(session) is True
    assert not editor.report_is_current and editor.approval_blocker()  # cached PASS invalidated at once
    scene._on_interaction(None, "EndInteractionEvent")
    assert not editor.pending
    if not accepted:
        assert editor.last_error  # the scaled matrix went through _reject_drag
    rep = editor.last_report
    print("V2-50 P1-1c accepted=%s cached=%.3f %s -> %.6f %s current=%s" % (
        accepted, cached.metrics["clearance_canal_mm"], cached.verdict, rep.metrics["clearance_canal_mm"],
        rep.verdict, editor.report_is_current))
    assert rep is not cached and rep.verdict == FAIL
    assert rep.metrics["clearance_canal_mm"] == pytest.approx(0.4, abs=1e-9)
    assert editor.report_is_current and "FAIL" in editor.approval_blocker()
    assert sync_clinician_canal(session) is False and editor.last_report.verdict == FAIL


def test_p1_1c_direct_reject_drag_sequence():
    state = {"canal": None}
    session = _shell_session(lambda: state["canal"])
    ai = EditPose.from_pose(session.demo_bundle.selected_implant)
    scene = _MatrixScene(ai, np.eye(4))
    editor = PlacementEditor(edit_context_for_session(session), session.gate, ai, actor_provider=lambda: DOCTOR,
                             step_available=session.step_available, scene=scene, timer_factory=_Timer)
    v0 = editor.canal_version
    editor.begin_drag()
    assert editor.set_clinician_canal(CLINICIAN.path, None) is True and editor.canal_version == v0 + 1
    assert editor.last_report.verdict == PASS and not editor.report_is_current
    editor._reject_drag(PlacementEditError("scale"))
    assert editor.last_report.verdict == FAIL
    assert editor.last_report.metrics["clearance_canal_mm"] == pytest.approx(0.4, abs=1e-9)
    assert editor.report_is_current


# ----------------------------------------------------------------- P2 canal FOV / undo-redo / review tokens
def test_p2_out_of_fov_point_moved_again_is_a_new_change(monkeypatch):
    h = _canal_harness(monkeypatch, "doctor")
    h.points.extend([[0., 0., 0.], [0., 0., 2.]])
    assert _edit(h) is None
    _approve_all(h.session.gate)
    v = h.graph.a["anatomy_canal"].version
    h.points[1][2] = 10.000001  # FOV ends at 10 mm
    assert _edit(h) and h.graph.a["anatomy_canal"].version == v + 1
    assert _edit(h) and h.graph.a["anatomy_canal"].version == v + 1  # same point re-read: no new version
    assert h.panel._scene.update(h.panel._radius.value) is False
    h.points[1][2] = 11.0  # still outside, different coordinates -> a real change
    assert _edit(h) and h.graph.a["anatomy_canal"].version == v + 2
    h.points.pop()  # deleting the out-of-FOV point is a change too
    assert _edit(h) and h.graph.a["anatomy_canal"].version == v + 3


def test_p2_out_of_fov_drag_from_20_000001_to_21_versions_through_the_panel(monkeypatch):
    h = _canal_harness(monkeypatch, "doctor")
    h.scene.volume_node.GetImageData.return_value.GetExtent.return_value = (0, 20, 0, 20, 0, 20)
    h.points.extend([[0., 0., 0.], [0., 0., 2.]])
    assert _edit(h) is None
    _approve_all(h.session.gate)
    v = h.graph.a["anatomy_canal"].version
    h.points[1][2] = 20.000001
    assert _edit(h) and h.graph.a["anatomy_canal"].version == v + 1
    h.points[1][2] = 21.0
    assert _edit(h) and h.graph.a["anatomy_canal"].version == v + 2
    assert not h.session.gate.can_export_report()


def test_p1_1b_pre_flush_require_export_and_demo_export_block_immediately(monkeypatch, tmp_path):
    """AUDIT-V250R P1-1b: moving canal points before the 0 ms timer fires must block export/approval at once."""
    import shutil

    def _approved_case(*, with_editor=True):
        h = _shell_case(monkeypatch)
        s = h.session
        assert h.draw(9.0) is None
        for step in range(1, 7):
            h.approve(step)
            assert _step_approved(s.gate, step)
        editor = None
        if with_editor:
            editor = s.plan_edit = build_editor_for_session(s, actor_provider=lambda: DOCTOR)
            s.real_decision_pose = editor.current_pose
        else:
            s.real_seed = s.demo_bundle.selected_implant
            s.real_decision_pose = EditPose.from_pose(s.real_seed)
        for step in (7, 8, 9):
            h.approve(step)
            assert _step_approved(s.gate, step)
        assert not h.panel._timer.pending and s.gate.can_export_report()
        return h, editor

    # 1. Pre-flush _require_export after moving canal into collision (-0.3 mm).
    h, editor = _approved_case(with_editor=True)
    s = h.session
    _p, _c, rep0 = real_plan._require_export(s, DOCTOR, "PDF")
    assert rep0.verdict == PASS
    h.queued.clear()
    h.points[:] = _ras_line(2.7)  # analytic gap -0.3 mm
    h.panel._queue_update()
    assert h.panel._timer.pending and len(h.queued) == 1
    with pytest.raises(WorkflowGateError, match="Chưa duyệt toàn chuỗi"):
        real_plan._require_export(s, DOCTOR, "PDF")
    assert not h.panel._timer.pending and not s.gate.can_export_report()
    assert editor.last_report.metrics["clearance_canal_mm"] == pytest.approx(-0.3, abs=1e-9)
    assert editor.last_report.metrics["collision_canal"] is True and editor.last_report.verdict == FAIL
    version_after_flush = s.gate.graph.a["anatomy_canal"].version
    h.queued.pop()()  # stale 0 ms Qt timeout arriving later must be a no-op
    assert s.gate.graph.a["anatomy_canal"].version == version_after_flush

    # 2. Pre-flush export_demo_report must block before shutil.copy2 (copy_called=False).
    copied = []
    monkeypatch.setattr(shutil, "copy2", lambda src, dst: copied.append((src, dst)))
    h2, editor2 = _approved_case(with_editor=True)
    h2.session.export_demo_report(tmp_path, DOCTOR)
    assert len(copied) == 1
    copied.clear()
    h2.points[:] = _ras_line(2.7)
    h2.panel._queue_update()
    assert h2.panel._timer.pending
    with pytest.raises(WorkflowGateError, match="Chưa duyệt toàn chuỗi"):
        h2.session.export_demo_report(tmp_path, DOCTOR)
    assert copied == [] and not h2.panel._timer.pending and not h2.session.gate.can_export_report()
    assert editor2.last_report.verdict == FAIL and editor2.last_report.metrics["collision_canal"] is True

    # 3. Pre-flush move to another PASS position (x=8.0) still supersedes approval & blocks export.
    h3, _ = _approved_case(with_editor=False)  # also proves flush works without Step 7 editor
    h3.points[:] = _ras_line(8.0)
    h3.panel._queue_update()
    assert h3.panel._timer.pending
    with pytest.raises(WorkflowGateError, match="Chưa duyệt toàn chuỗi"):
        h3.session.export_demo_report(tmp_path, DOCTOR)
    assert copied == [] and not h3.panel._timer.pending and not h3.session.gate.can_export_report()

    # 4. Re-reading identical coordinates while pending creates NO new version and keeps approval.
    h4, _ = _approved_case(with_editor=True)
    v4 = h4.session.gate.graph.a["anatomy_canal"].version
    h4.panel._queue_update()
    assert h4.panel._timer.pending
    _p, _c, rep4 = real_plan._require_export(h4.session, DOCTOR, "PDF")
    assert rep4.verdict == PASS and not h4.panel._timer.pending
    assert h4.session.gate.graph.a["anatomy_canal"].version == v4 and h4.session.gate.can_export_report()

    # 5. Pre-flush _on_approve_step blocks downstream approval when Step 3 points just changed.
    h5 = _shell_case(monkeypatch)
    assert h5.draw(9.0) is None
    for step in range(1, 7):
        h5.approve(step)
    h5.points[:] = _ras_line(2.7)
    h5.panel._queue_update()
    assert h5.panel._timer.pending
    h5.approve(7)
    assert not h5.panel._timer.pending and not _step_approved(h5.session.gate, 7)
    assert h5.session.gate.graph.a["anatomy_canal"].state == "edited_by_clinician"


def test_p2_undo_redo_refuse_before_flush_without_a_bound_stack(tmp_path):
    flushed = []
    panel = SessionPanel(capture=Mock(), install=Mock(), apply_cad=Mock(), actor_provider=lambda: DOCTOR,
                         status=Mock(), before_action=lambda: flushed.append(1), live_gate=lambda: None)
    for action in (panel.undo, panel.redo, lambda: panel.save(tmp_path / "u.ivnsess.json")):
        with pytest.raises(SessionStateError, match="Chưa nạp ca"):
            action()
    assert flushed == []

    # Standalone bound SessionPanel without has_pending: empty undo/redo skip before_action (== 0).
    live = SimpleNamespace(gate=WorkflowGate())
    plain = SessionPanel(capture=Mock(), install=Mock(), apply_cad=Mock(), actor_provider=lambda: DOCTOR,
                         status=Mock(), before_action=lambda: flushed.append(1), live_gate=lambda: live.gate)
    plain.bind_case(SessionState("A", "SYNTHETIC_PHANTOM", "bundle", live.gate, CADState()))
    assert plain.undo() is None and plain.redo() is None and flushed == []
    # Swapped live gate refuses save() before before_action.
    live.gate = WorkflowGate()
    with pytest.raises(SessionStateError, match="Ca đang mở đã thay đổi"):
        plain.save(tmp_path / "swapped.ivnsess.json")
    assert flushed == []

    # Bound SessionPanel with has_pending: empty + no pending skips flush; pending edit flushes then undoes.
    live = SimpleNamespace(gate=WorkflowGate())
    pending = []

    def flush():
        flushed.append(1)
        while pending:
            panel.record_edit(pending.pop())

    panel = SessionPanel(capture=Mock(), install=Mock(), apply_cad=Mock(), actor_provider=lambda: DOCTOR,
                         status=Mock(), before_action=flush, has_pending=lambda: bool(pending),
                         live_gate=lambda: live.gate)
    panel.bind_case(SessionState("A", "SYNTHETIC_PHANTOM", "bundle", live.gate, CADState()))
    flushed.clear()
    assert panel.undo() is None and panel.redo() is None and flushed == []
    pending.append(_cad(1.0))  # an editor change still waiting for its debounce
    assert panel.undo() is not None and flushed == [1]  # flushed into history, then undone
    # V2-153 (55fcbac2/76fa82c2): every undo/redo-restored CAD state is re-flagged as a doctor edit that
    # still needs doctor confirmation; geometry is restored exactly, the confirmation gate stays armed.
    assert panel.current_cad == replace(CADState(), user_edited=True, requires_doctor_confirmation=True)
    assert panel._stack.can_redo
    assert panel.redo() is not None and flushed == [1, 1]
    assert panel.current_cad.canal_radius_mm == 1.0
    assert panel.current_cad.user_edited is True and panel.current_cad.requires_doctor_confirmation is True


@pytest.mark.parametrize("fail_at", ["on_installed", "apply_cad"])
def test_p2_failed_open_save_and_empty_adapter_undo_skip_before_action(monkeypatch, tmp_path, fail_at):
    """AUDIT-V250R P2: after failed open save() raises with before_action==0; empty bound undo skips flush."""
    session = _FakeShellSession()
    flushes = []
    adapter = ShellSessionAdapter(session, editor_provider=lambda: None, window_step_provider=lambda: None,
                                  actor_provider=lambda: DOCTOR, status=lambda _: None, refresh=lambda: None)
    orig_flush = adapter._flush_editor
    adapter.panel._before_action = lambda: (flushes.append(1), orig_flush())
    adapter.bind_case()
    assert adapter.panel.undo() is None and adapter.panel.redo() is None and flushes == []

    state_b = SessionState("B", "SYNTHETIC_PHANTOM", "bundle", WorkflowGate(), _cad(2.0))
    bundle_b = SimpleNamespace(data_kind="SYNTHETIC_PHANTOM", case_key="b", pathway="mandible")
    monkeypatch.setattr(session_panel, "load_session", lambda path: state_b)
    monkeypatch.setattr(session_panel, "load_session_bundle", lambda path, state: bundle_b)
    if fail_at == "on_installed":
        adapter._on_installed = lambda: (_ for _ in ()).throw(RuntimeError("install boom"))
    else:
        monkeypatch.setattr(adapter, "apply_cad", lambda _cad: (_ for _ in ()).throw(RuntimeError("apply boom")))
    with pytest.raises(RuntimeError):
        adapter.panel.open(tmp_path / "b.ivnsess.json")
    assert adapter.panel._stack is None and adapter.panel._bound is None
    out = tmp_path / "should_not_exist.ivnsess.json"
    with pytest.raises(SessionStateError):
        adapter.panel.save(out)
    assert flushes == [] and not out.exists()


AUDIT_AI = ["AI+Reviewer", "AI—Reviewer", "AI–Reviewer", "codex7", "gpt-5", "claude-3", "agent_1", "Agent1",
            "GPT4o", "ClaudeOpus", "AIReviewer", "dr.claude", "codex", "openai", "claude", "gemini", "bot",
            "assistant", "llm", "system", "AI Reviewer", "AI_Reviewer", "AI/Reviewer", "AI.Reviewer", "review+bot",
            "gemini2.5", "Ｃｌａｕｄｅ", "...", "llm-01", "copilot4"]
AUDIT_HUMAN = ["dr.claudette", "Claudette", "dr_mai", "dr_hai", "bs_nguyen_van_bai", "dr_dai", "BS-01", "dr.linh",
               "dr.gemma", "BS Nguyễn Thị Ái", "dr.botha", "codexa.nguyen", "dr_aidan"]


@pytest.mark.parametrize("by", AUDIT_AI)
def test_p2_7_unicode_separators_and_versioned_models_are_blocked(by):
    g = _chain()
    with pytest.raises(ReviewError):
        g.transition("a", "approved", by=by)
    assert g.a["a"].state == "under_review" and is_ai_actor(by)


@pytest.mark.parametrize("by", AUDIT_HUMAN)
def test_p2_7_real_names_that_merely_contain_a_model_name_are_accepted(by):
    g = _chain()
    g.transition("a", "approved", by=by)
    assert g.a["a"].state == "approved" and not is_ai_actor(by)
    assert not gate_is_ai_actor(by)


# =========================================================== AUDIT-V250R2 fixes (P1-A, P1-B, P2)
def _attach_decision_bundle_fields(bundle, out_dir):
    from ivn.decision.model import Candidate

    bundle.out_dir = out_dir
    bundle.case_id = "IVN-SYN-CANAL"
    bundle.case_key = "syn_canal"
    bundle.reviewer_id = DOCTOR
    bundle.decision_candidates = [
        Candidate(
            id=bundle.selected_option_id,
            plan=POSE.to_plan("standard"),
            metrics={"clearance_canal_effective_mm": 2.0, "collision_canal": False, "estimated_cost_vnd": 10_000_000},
        )
    ]
    return bundle


@pytest.mark.parametrize("gap_x,expect_gap,expect_col", [(2.7, -0.3, True), (3.8, 0.8, False)])
@pytest.mark.parametrize("with_editor", [True, False])
def test_r2_p1a_decision_panel_approve_and_first_bind_block_while_canal_pending(
    monkeypatch, tmp_path, gap_x, expect_gap, expect_col, with_editor
):
    """AUDIT-V250R2 P1-A: direct DecisionPanelPresenter.approve() & first bind sync canal before KB/graph."""
    sys.path.insert(0, str(EXT))
    from ImplantVNLib.decision_panel import DecisionPanelError, DecisionPanelPlaceholder
    sys.path.pop(0)

    # Case 1: Panel bound before canal edit, then canal moves while pending=True -> approve() MUST fail closed.
    h = _shell_case(monkeypatch)
    s = h.session
    _attach_decision_bundle_fields(s.demo_bundle, tmp_path / "case1")
    (tmp_path / "case1").mkdir()
    assert h.draw(9.0) is None
    for step in range(1, 7):
        h.approve(step)
    editor = None
    if with_editor:
        editor = s.plan_edit = build_editor_for_session(s, actor_provider=lambda: DOCTOR)
    h.approve(7)
    dp = DecisionPanelPlaceholder()
    assert s.bind_demo_decision_panel(dp, DOCTOR) is True
    presenter = dp.presenter
    assert presenter is not None
    presenter.select_base_candidate(s.demo_bundle.selected_option_id)
    kb = presenter.context.knowledge_base
    rid = presenter.context.proposal_record_id
    assert kb._records()[rid].get("review") is None
    log_before_move = len(s.gate.graph.log)

    h.points[:] = _ras_line(gap_x)
    h.panel._queue_update()
    assert h.panel._timer.pending
    with pytest.raises(DecisionPanelError):
        presenter.approve()
    assert not h.panel._timer.pending
    assert kb._records()[rid].get("review") is None  # 0 review written to KB
    assert s.gate.graph.a["approved_plan"].state != "approved"
    assert all(
        not (ev.get("artifact") == "approved_plan" and ev.get("to") == "approved")
        for ev in s.gate.graph.log[log_before_move:]
    )
    if editor is not None:
        assert editor.last_report.metrics["clearance_canal_mm"] == pytest.approx(expect_gap, abs=1e-9)
        assert editor.last_report.metrics["collision_canal"] is expect_col
        assert editor.last_report.verdict == FAIL

    # Case 2: first_bind AFTER canal moved while pending=True -> bind_demo_decision_panel flushes and refuses.
    h2 = _shell_case(monkeypatch)
    s2 = h2.session
    _attach_decision_bundle_fields(s2.demo_bundle, tmp_path / "case2")
    (tmp_path / "case2").mkdir()
    assert h2.draw(9.0) is None
    for step in range(1, 7):
        h2.approve(step)
    if with_editor:
        s2.plan_edit = build_editor_for_session(s2, actor_provider=lambda: DOCTOR)
    h2.approve(7)
    h2.points[:] = _ras_line(gap_x)
    h2.panel._queue_update()
    assert h2.panel._timer.pending
    dp2 = DecisionPanelPlaceholder()
    assert s2.bind_demo_decision_panel(dp2, DOCTOR) is False
    assert not h2.panel._timer.pending and dp2.presenter is None
    assert s2.gate.graph.a["approved_plan"].state != "approved"


def test_r2_p1a_decision_panel_approve_succeeds_when_same_coordinates_returned(monkeypatch, tmp_path):
    """Control: returning to identical coordinates keeps approval path working with dv=0."""
    sys.path.insert(0, str(EXT))
    from ImplantVNLib.decision_panel import DecisionPanelPlaceholder
    sys.path.pop(0)

    h = _shell_case(monkeypatch)
    s = h.session
    _attach_decision_bundle_fields(s.demo_bundle, tmp_path)
    assert h.draw(9.0) is None
    for step in range(1, 8):
        h.approve(step)
    dp = DecisionPanelPlaceholder()
    assert s.bind_demo_decision_panel(dp, DOCTOR) is True
    dp.presenter.select_base_candidate(s.demo_bundle.selected_option_id)
    v0 = s.gate.graph.a["anatomy_canal"].version
    h.panel._queue_update()  # same coordinates pending
    out = dp.presenter.approve()
    assert out["verdict"] == "accepted"
    assert s.gate.graph.a["anatomy_canal"].version == v0
    assert s.gate.graph.a["approved_plan"].state == "approved"


@pytest.mark.parametrize("command", ["require", "pdf", "xnav", "cost", "switch", "approve_step8", "presenter_approve"])
@pytest.mark.parametrize("with_editor", [True, False])
def test_r2_p1b_transient_mrml_read_fault_fails_closed_and_preserves_pending(
    monkeypatch, tmp_path, command, with_editor
):
    """AUDIT-V250R2 P1-B: one transient RuntimeError in read_points_ras() must fail closed & keep pending=True."""
    import shutil
    import ivn.xnav_case_export as xnav_mod
    from ivn.cost import CostError

    sys.path.insert(0, str(EXT))
    from ImplantVNLib.decision_panel import DecisionPanelError, DecisionPanelPlaceholder
    from ImplantVNLib.logic.layers import LayerError
    sys.path.pop(0)

    h = _shell_case(monkeypatch)
    s = h.session
    _attach_decision_bundle_fields(s.demo_bundle, tmp_path)
    assert h.draw(9.0) is None
    for step in range(1, 7):
        h.approve(step)
    editor = None
    if with_editor:
        editor = s.plan_edit = build_editor_for_session(s, actor_provider=lambda: DOCTOR)
        s.real_decision_pose = editor.current_pose
    else:
        s.real_seed = s.demo_bundle.selected_implant
        s.real_decision_pose = EditPose.from_pose(s.real_seed)

    presenter = None
    if command in ("approve_step8", "presenter_approve"):
        h.approve(7)
        if command == "presenter_approve":
            dp = DecisionPanelPlaceholder()
            assert s.bind_demo_decision_panel(dp, DOCTOR) is True
            presenter = dp.presenter
            presenter.select_base_candidate(s.demo_bundle.selected_option_id)
    else:
        for step in (7, 8, 9):
            h.approve(step)
        assert s.gate.can_export_report()

    copied, xnav_written = [], []
    monkeypatch.setattr(shutil, "copy2", lambda src, dst: copied.append((src, dst)))
    monkeypatch.setattr(xnav_mod, "export_xnav_research", lambda *a, **kw: xnav_written.append(1) or {})

    # Move points to -0.3 mm and inject a 1-shot RuntimeError on the next read_points_ras().
    h.queued.clear()
    h.points[:] = _ras_line(2.7)
    h.panel._queue_update()
    assert h.panel._timer.pending and len(h.queued) == 1

    orig_read = h.panel._scene.read_points_ras
    reads = {"n": 0}

    def flaky_read():
        reads["n"] += 1
        if reads["n"] == 1:
            raise RuntimeError("transient MRML read fault")
        return orig_read()

    monkeypatch.setattr(h.panel._scene, "read_points_ras", flaky_read)

    if command == "require":
        with pytest.raises(WorkflowGateError):
            real_plan._require_export(s, DOCTOR, "PDF")
    elif command == "pdf":
        with pytest.raises(WorkflowGateError):
            s.export_demo_report(tmp_path, DOCTOR)
    elif command == "xnav":
        with pytest.raises(WorkflowGateError):
            s.export_xnav_research(tmp_path, DOCTOR)
    elif command == "cost":
        with pytest.raises(CostError):
            s.prepare_patient_cost_options([{"id": "opt", "approved": True, "total_vnd": 10_000_000}], 20_000_000)
    elif command == "switch":
        with pytest.raises(LayerError):
            s.switch_mode("patient_consultation")
        assert s.layers.mode == "clinician"
    elif command == "approve_step8":
        blocker = s.approval_blocker(8)
        assert blocker is not None and "ống thần kinh" in blocker
    elif command == "presenter_approve":
        with pytest.raises(DecisionPanelError):
            presenter.approve()
        assert presenter.context.knowledge_base._records()[presenter.context.proposal_record_id].get("review") is None
        assert s.gate.graph.a["approved_plan"].state != "approved"

    assert reads["n"] == 1
    assert h.panel._timer.pending is True and h.panel._sync_error is not None and h.panel.draft is None
    assert copied == [] and xnav_written == []
    if editor is not None:
        assert editor.last_report.verdict == UNKNOWN

    # Delivering the queued 0 ms callback retries read #2, resolves -0.3 mm FAIL, and closes export.
    h.queued.pop()()
    assert reads["n"] == 2
    assert h.panel._timer.pending is False and h.panel._sync_error is None
    assert s.gate.can_export_report() is False
    if editor is not None:
        assert editor.last_report.metrics["clearance_canal_mm"] == pytest.approx(-0.3, abs=1e-9)
        assert editor.last_report.metrics["collision_canal"] is True and editor.last_report.verdict == FAIL


def test_r2_p1b_transient_fault_recovers_cleanly_on_same_coordinates(monkeypatch):
    """AUDIT-V250R2 P1-B recovery: 1-shot fault on unchanged points blocks, then recovers with dv=0."""
    h = _shell_case(monkeypatch)
    s = h.session
    assert h.draw(9.0) is None
    for step in range(1, 7):
        h.approve(step)
    editor = s.plan_edit = build_editor_for_session(s, actor_provider=lambda: DOCTOR)
    s.real_decision_pose = editor.current_pose
    for step in (7, 8, 9):
        h.approve(step)
    v0 = s.gate.graph.a["anatomy_canal"].version

    h.queued.clear()
    h.panel._queue_update()  # same coordinates
    orig_read = h.panel._scene.read_points_ras
    reads = {"n": 0}

    def flaky_read():
        reads["n"] += 1
        if reads["n"] == 1:
            raise RuntimeError("transient MRML read fault")
        return orig_read()

    monkeypatch.setattr(h.panel._scene, "read_points_ras", flaky_read)
    with pytest.raises(WorkflowGateError):
        real_plan._require_export(s, DOCTOR, "PDF")
    assert reads["n"] == 1 and h.panel._timer.pending is True and editor.last_report.verdict == UNKNOWN

    # Delayed callback arrives with same coordinates -> recovers cleanly without bumping version.
    h.queued.pop()()
    assert reads["n"] == 2 and h.panel._timer.pending is False and h.panel._sync_error is None
    assert s.gate.graph.a["anatomy_canal"].version == v0 and s.gate.can_export_report() is True
    assert editor.last_report.verdict == PASS
    _p, _c, rep = real_plan._require_export(s, DOCTOR, "PDF")
    assert rep.verdict == PASS


def test_r2_p2_real_facts_flushes_canal_before_reading_approved_steps(monkeypatch):
    """AUDIT-V250R2 P2: real_facts() reads flushing inputs before approved_steps so both match live graph."""
    h = _shell_case(monkeypatch)
    s = h.session

    def canal_points():
        h.panel.flush_pending()
        d = h.panel.draft
        return 0 if d is None else len(d.path.points)

    s.real_inputs["canal_points"] = canal_points
    assert h.draw(9.0) is None
    for step in range(1, 10):
        h.approve(step)
    assert s.gate.can_export_report()

    h.points[:] = _ras_line(2.7)
    h.panel._queue_update()
    assert h.panel._timer.pending
    facts = s.real_facts()
    live_approved = frozenset(i for i in range(1, 10) if s.gate.step_status(i).state == "approved")
    assert not h.panel._timer.pending
    assert facts.canal_points == 3
    assert facts.approved_steps == live_approved
    assert 7 not in facts.approved_steps and 8 not in facts.approved_steps and 9 not in facts.approved_steps
