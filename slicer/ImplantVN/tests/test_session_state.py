"""Synthetic unit tests for portable case sessions and the CAD command history."""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

_EXT_DIR = Path(__file__).resolve().parents[1]
if str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))

from ImplantVNLib.logic import demo_bundle_io  # noqa: E402
from ImplantVNLib.logic.guide_window_step import WindowDraft  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.session_state import (  # noqa: E402
    CADCommandStack,
    CADState,
    SessionState,
    SessionStateError,
    bundle_reference,
    load_session,
    load_session_bundle,
    save_session,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402
from ImplantVNLib.ui.session_panel import SessionPanel, restore_shell_session  # noqa: E402

ACTOR = "SYNTHETIC-REVIEWER-1"
CASE_ID = "IVN-DEMO-R46-001"
KIND = "SYNTHETIC_PHANTOM"
POSE = EditPose((10.25, -20.5, 32.125), (0, 0, 1), 4.0, 10.0, "ivn-4x10")
MATRIX = ((0., -1., 0., 1.25), (1., 0., 0., -2.5), (0., 0., 1., 3.75), (0., 0., 0., 1.))
POINTS = ((1.25, 2.0, 3.0), (5.0, 4.0, 6.75))
WINDOW = WindowDraft(3, (1., 2., 3.), (1., 0., 0.), (0., 1., 0.), (10., 5., 10.), "manual", "user")


@pytest.fixture
def session_path(tmp_path: Path) -> Path:
    case_dir = tmp_path / "portable"
    bundle_dir = case_dir / "bundles" / "r46"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "manifest.json").write_text("{}", encoding="utf-8")
    return case_dir / "test.ivnsess.json"


def _state(gate: WorkflowGate, cad: CADState = CADState()) -> SessionState:
    return SessionState(CASE_ID, KIND, "bundles/r46", gate, cad, current_step=7, site_fdi=46)


def _approve(gate: WorkflowGate, stop: int) -> None:
    for step in range(1, stop + 1):
        gate.approve_step(step, actor=ACTOR)


def test_session_round_trip_preserves_editable_cad_and_review_graph(session_path: Path) -> None:
    gate = WorkflowGate()
    _approve(gate, 9)
    gate.record_placement_edit("implant_candidates", ACTOR)
    gate.approve_step("implant_candidates", actor=ACTOR)
    gate.set_intake_blocked(["Chưa xác minh QC đầu vào."])
    cad = CADState(
        implant_pose=POSE, canal_points_lps=POINTS, canal_radius_mm=1.2,
        registration_matrix_lps=MATRIX, registration_mesh_index=0,
        registration_landmarks_lps=(POINTS, POINTS, (), ()), guide_windows=(WINDOW,),
        user_edited=True, requires_doctor_confirmation=True,
    )
    original = _state(gate, cad)
    save_session(session_path, original)
    restored = load_session(session_path)
    assert (restored.case_id, restored.data_kind, restored.bundle_ref) == (CASE_ID, KIND, "bundles/r46")
    assert restored.cad == original.cad
    assert (restored.current_step, restored.site_fdi) == (7, 46)
    assert restored.gate.graph.a == gate.graph.a
    assert restored.gate.graph.log == gate.graph.log
    assert restored.gate.all_step_statuses() == gate.all_step_statuses()
    assert restored.gate.is_intake_blocked
    assert not restored.gate.can_export_report()
    raw = session_path.read_text(encoding="utf-8")
    assert str(session_path.parent) not in raw
    assert "volume_data" not in raw and "vertices_lps" not in raw


def test_edits_and_undo_supersede_approved_downstream_work() -> None:
    gate = WorkflowGate()
    _approve(gate, 9)
    base = CADState(implant_pose=POSE)
    stack = CADCommandStack(base, gate)
    stack.record(replace(base, implant_pose=POSE.replaced(platform_lps=(11.5, -20.5, 32.125))), actor=ACTOR)
    assert gate.graph.a["implant_candidates"].state == "edited_by_clinician"
    assert gate.graph.a["implant_candidates"].version == 2
    assert gate.graph.a["registration"].state == "approved"
    assert all(gate.graph.a[aid].state == "superseded" for aid in
               ("augmentation_plan", "approved_plan", "report_bundle"))
    assert not gate.can_enter_patient_mode()
    assert not gate.can_export_report()
    assert stack.undo(actor=ACTOR) == replace(base, user_edited=True, requires_doctor_confirmation=True)
    assert gate.graph.a["implant_candidates"].version == 3
    assert gate.graph.a["report_bundle"].state == "superseded"


def test_undo_redo_multi_step_analytic_millimetres_and_snapshot_isolation() -> None:
    gate = WorkflowGate()
    base = CADState(implant_pose=POSE)
    seen = []
    stack = CADCommandStack(base, gate, seen.append)
    move = POSE.replaced(platform_lps=(11.5, -23.75, 32.625))
    rotate_resize = move.replaced(axis_lps=(0, 1, 0), diameter_mm=4.5, length_mm=12, catalog_ref="ivn-4.5x12")
    first = stack.record(replace(base, implant_pose=move), actor=ACTOR)
    second = stack.record(replace(first, implant_pose=rotate_resize), actor=ACTOR)
    third = stack.record(replace(second, canal_points_lps=POINTS, canal_radius_mm=1.25,
                                 registration_matrix_lps=MATRIX, registration_mesh_index=0,
                                 registration_landmarks_lps=(POINTS, POINTS, (), ()),
                                 guide_windows=(WINDOW,)), actor=ACTOR)
    assert third.implant_pose.apex_lps == (11.5, -11.75, 32.625)
    assert third.implant_pose.catalog_ref == "ivn-4.5x12"
    third.guide_windows[0].size_mm = (1., 1., 1.)
    third = stack.current
    assert third.guide_windows[0].size_mm == (10., 5., 10.)
    assert third.user_edited and third.requires_doctor_confirmation

    assert stack.undo(actor=ACTOR) == second
    assert stack.undo(actor=ACTOR) == first
    assert first.implant_pose.apex_lps == (11.5, -23.75, 42.625)
    restored_base = replace(base, user_edited=True, requires_doctor_confirmation=True)
    assert stack.undo(actor=ACTOR) == restored_base
    assert base.implant_pose.apex_lps == (10.25, -20.5, 42.125)
    assert stack.undo(actor=ACTOR) is None
    assert stack.redo(actor=ACTOR) == first
    assert stack.redo(actor=ACTOR) == second
    assert stack.redo(actor=ACTOR) == third
    assert stack.redo(actor=ACTOR) is None
    assert seen == [first, second, third, second, first, restored_base, first, second, third]
    stack.undo(actor=ACTOR)
    stack.record(replace(second, guide_windows=(WINDOW,)), actor=ACTOR)
    assert not stack.can_redo


@pytest.mark.parametrize("mutate", [
    lambda r: r.pop("case_id"),
    lambda r: r.update(version=True),
    lambda r: r.update(version=0),
    lambda r: r.update(version=1),
    lambda r: r.update(version=3),
    lambda r: r.update(version=99),
    lambda r: r.update(version="2"),
    lambda r: r.pop("workflow_mode"),
    lambda r: r.update(frame="SLICER_RAS"),
    lambda r: r.update(bundle_ref="../other"),
    lambda r: r.update(bundle_ref="C:" + chr(92) + "outside"),
    lambda r: r.update(bundle_ref=str(Path.cwd())),
    lambda r: r["cad"].pop("guide_windows"),
    lambda r: r["cad"].update(registration_matrix_lps=[[2, 0, 0, 0], *MATRIX[1:]]),
    lambda r: r["cad"].update(canal_points_lps=[[float("nan"), 2, 3]], canal_radius_mm=1),
    lambda r: r["cad"].update(guide_windows=[dict(vars(WINDOW), up_axis_lps=WINDOW.x_axis_lps)]),
    lambda r: r["gate"]["log"][-1].update(by="agent-fake"),
    lambda r: r["gate"]["artifacts"]["report_bundle"].update(state="approved"),
    lambda r: r["gate"]["artifacts"]["approved_plan"].update(depends_on=[]),
])
def test_invalid_session_fails_closed(session_path: Path, mutate) -> None:
    gate = WorkflowGate()
    _approve(gate, 1)
    save_session(session_path, _state(gate))
    raw = json.loads(session_path.read_text(encoding="utf-8"))
    del raw["content_sha256"]
    mutate(raw)
    encoded = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    raw["content_sha256"] = hashlib.sha256(encoded).hexdigest()
    session_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionStateError):
        load_session(session_path)


def test_supported_v1_and_v2_sessions_keep_fail_closed_guards(session_path: Path) -> None:
    def write_signed(raw: dict) -> None:
        payload = {k: v for k, v in raw.items() if k != "content_sha256"}
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        payload["content_sha256"] = hashlib.sha256(encoded).hexdigest()
        session_path.write_text(json.dumps(payload), encoding="utf-8")

    gate = WorkflowGate()
    _approve(gate, 1)
    save_session(session_path, _state(gate))
    v2_raw = json.loads(session_path.read_text(encoding="utf-8"))
    assert v2_raw["version"] == 2
    assert load_session(session_path).workflow_mode == "audit"

    v1_raw = json.loads(json.dumps(v2_raw))
    v1_raw["version"] = 1
    v1_raw.pop("workflow_mode")
    for key in ("draft_implant_pose", "multi_implant_drafts", "sinus_points_lps", "guide_ui_options"):
        v1_raw["cad"].pop(key)
    write_signed(v1_raw)
    assert load_session(session_path).workflow_mode == "audit"

    for mutate in (
        lambda r: r.update(frame="SLICER_RAS"),
        lambda r: r.update(workflow_mode="audit"),
        lambda r: r["gate"]["log"][-1].update(by="agent-fake"),
        lambda r: r["gate"]["artifacts"]["report_bundle"].update(state="approved"),
    ):
        bad = json.loads(json.dumps(v1_raw))
        mutate(bad)
        write_signed(bad)
        with pytest.raises(SessionStateError):
            load_session(session_path)


@pytest.mark.parametrize("content", ["{", '{"format": 1, "format": 2}', "[]"])
def test_corrupt_json_fails_closed(session_path: Path, content: str) -> None:
    session_path.write_text(content, encoding="utf-8")
    with pytest.raises(SessionStateError):
        load_session(session_path)


def test_failed_save_keeps_existing_file(session_path: Path) -> None:
    gate = WorkflowGate()
    save_session(session_path, _state(gate))
    old = session_path.read_bytes()
    with pytest.raises(SessionStateError):
        save_session(session_path, replace(_state(gate), bundle_ref=str(session_path.parent)))
    assert session_path.read_bytes() == old


def test_save_redacts_local_paths_and_preserves_intake_lock(session_path: Path) -> None:
    gate = WorkflowGate()
    gate.approve_step(1, actor=ACTOR, note=f"Tệp nguồn: {session_path}")
    gate.set_intake_blocked([f"QC: {session_path}"])
    save_session(session_path, _state(gate))
    assert str(session_path) not in session_path.read_text(encoding="utf-8")
    restored = load_session(session_path)
    assert restored.gate.is_intake_blocked
    assert restored.gate.graph.a["case_intake"].state == "approved"
    assert not restored.gate.can_open_step(2)


def test_valid_cad_values_changed_after_save_fail_checksum(session_path: Path) -> None:
    save_session(session_path, _state(WorkflowGate(), CADState(implant_pose=POSE)))
    raw = json.loads(session_path.read_text(encoding="utf-8"))
    raw["cad"]["implant_pose"]["platform_lps"][0] += 0.25
    session_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionStateError, match="SHA-256"):
        load_session(session_path)


def test_restore_shell_uses_saved_gate_and_current_step(session_path: Path) -> None:
    gate = WorkflowGate()
    _approve(gate, 6)
    save_session(session_path, _state(gate))
    restored = load_session(session_path)
    bundle = SimpleNamespace(case_id=CASE_ID, pathway="mandible", site_fdi=46)
    shell = ShellSession(case_dir=session_path.parent)
    restore_shell_session(shell, restored, bundle)
    assert shell.demo_bundle is bundle
    assert shell.current_step == restored.current_step == 7
    assert shell.site_fdi == 46
    assert shell.gate is restored.gate
    assert shell.case_dir is None


def test_panel_reopens_relocated_case_and_checks_bundle_before_install(
    session_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    gate = WorkflowGate()
    base = _state(gate, CADState(implant_pose=POSE))
    installed, scene = [], []
    bundle = SimpleNamespace(case_id=CASE_ID, data_kind=KIND, pathway="mandible")
    monkeypatch.setattr(demo_bundle_io, "load_bundle", lambda root: bundle)
    panel = SessionPanel(
        capture=lambda path, cad: replace(base, cad=cad),
        install=lambda state, loaded: installed.append((state, loaded)),
        apply_cad=scene.append, actor_provider=lambda: ACTOR, status=lambda _: None,
    )
    panel.bind_case(base)
    target = replace(base.cad, implant_pose=POSE.replaced(platform_lps=(9.25, -20.5, 32.125)))
    edited = panel.record_edit(target)
    assert scene[-1] == edited
    assert panel.undo() == replace(base.cad, user_edited=True, requires_doctor_confirmation=True)
    assert panel.redo() == edited
    panel.save(session_path)
    relocated = tmp_path / "relocated"
    shutil.move(str(session_path.parent), relocated)
    path = relocated / session_path.name
    assert bundle_reference(path, relocated / "bundles" / "r46") == base.bundle_ref
    restored = panel.open(path)
    assert restored.cad == edited
    assert installed == [(restored, bundle)]
    assert panel.undo() is None  # Open starts a new command history.
    bundle.case_id = "IVN-DIFFERENT-CASE"
    with pytest.raises(SessionStateError):
        panel.open(path)
    assert len(installed) == 1
    bundle.case_id = CASE_ID

    (relocated / "bundles" / "r46" / "manifest.json").write_text('{"changed": true}', encoding="utf-8")
    with pytest.raises(SessionStateError):
        load_session_bundle(path, restored)
    assert len(installed) == 1


def test_failed_callback_leaves_gate_and_history_unchanged() -> None:
    gate = WorkflowGate()
    base = CADState(implant_pose=POSE)
    old_log = list(gate.graph.log)

    def reject_scene_update(_state: CADState) -> None:
        raise RuntimeError("scene unavailable")

    stack = CADCommandStack(base, gate, reject_scene_update)
    modified = replace(base, implant_pose=POSE.replaced(platform_lps=(0, 0, 0)))
    with pytest.raises(WorkflowGateError):
        stack.record(modified, actor="agent-fake")
    with pytest.raises(RuntimeError, match="scene unavailable"):
        stack.record(modified, actor=ACTOR)
    assert stack.current == base
    assert gate.graph.log == old_log
    assert gate.graph.a["implant_candidates"].state == "draft_ai"
    assert not stack.can_undo
