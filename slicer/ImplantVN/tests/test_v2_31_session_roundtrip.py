"""V2-31 adapter unit probes. Local clinic inputs here are generated phantoms."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ivn import mesh_io
from ivn.geom import phantom
from ImplantVNLib.logic import implant_edit
from ImplantVNLib.logic.clinic_case_import import import_clinic_case
from ImplantVNLib.logic.guide_window_step import GuideWindowStep
from ImplantVNLib.logic.implant_edit import EditPose, PlacementEditor
from ImplantVNLib.logic.session_state import (
    CADCommandStack, CADState, SessionState, SessionStateError,
    load_session, load_session_bundle, save_session,
)
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.logic.workflow_gate import WorkflowGate
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter

ACTOR = "SYNTHETIC-REVIEWER"
POINTS = ((1.25, 0., 0.), (0., 1., 0.), (0., 0., -1.))
MATRIX = ((0., -1., 0., 3.), (1., 0., 0., 2.), (0., 0., 1., 1.), (0., 0., 0., 1.))


class Timer:
    def __init__(self):
        self.timeout = SimpleNamespace(connect=lambda cb: setattr(self, "queued", cb))

    def setSingleShot(self, single):
        assert single

    def start(self, delay):
        self.delay = delay

    def stop(self):
        self.delay = None  # already queued callbacks may still arrive


def _adapter(session, step=None):
    return ShellSessionAdapter(
        session, editor_provider=lambda: session.plan_edit, window_step_provider=lambda: step,
        actor_provider=lambda: ACTOR, refresh=lambda: None, status=pytest.fail,
    )


def test_old_timeout_after_local_and_session_undo_cannot_commit_next_edit(monkeypatch):
    initial = EditPose((1., 2., 3.), (0., 0., 1.), 4., 10.)
    s = ShellSession(workflow_mode="audit")
    s.load_demo_bundle(SimpleNamespace(selected_implant=initial, pathway="mandible", site_fdi=46,
                                       case_id="synthetic", data_kind="SYNTHETIC_PHANTOM"))
    for step_idx in range(1, 7):
        s.gate.approve_step(step_idx, ACTOR)
    adapter = _adapter(s)
    monkeypatch.setattr(implant_edit, "evaluate_pose", lambda *_: SimpleNamespace(verdict="UNKNOWN"))
    ed = s.plan_edit = PlacementEditor(None, s.gate, initial, actor_provider=lambda: ACTOR,
                                       step_available=s.step_available, timer_factory=Timer,
                                       on_commit=adapter.on_implant_commit)
    stale = ed._debounce._timer.queued
    adapter.bind_case()
    sp = adapter.panel
    ed.set_platform((2., 2., 3.))
    first = ed._debounce.active._timer.queued
    assert ed.undo() and ed.current_pose == initial
    ed.set_platform((3., 2., 3.))
    second = ed._debounce.active._timer.queued
    first()
    assert ed.pending and not sp._stack.can_undo
    assert sp.undo().implant_pose == initial and sp._stack.can_redo
    version = s.gate.graph.a["implant_candidates"].version
    ed.set_platform((4., 2., 3.))
    third = ed._debounce.active._timer.queued
    ed.set_platform((5., 2., 3.))
    last = ed._debounce.active._timer.queued
    for callback in (third, first, second, stale):
        callback()
        assert ed.pending and sp._stack.can_redo
        assert s.gate.graph.a["implant_candidates"].version == version
    last()
    last()
    assert not ed.pending and not sp._stack.can_redo
    assert s.gate.graph.a["implant_candidates"].version == version + 1
    assert sp.current_cad.implant_pose.apex_lps == (5., 2., 13.)
    assert sp.undo().implant_pose == initial
    assert sp.redo().implant_pose == ed.current_pose
    assert ed.current_pose.apex_lps == (5., 2., 13.)


@pytest.mark.parametrize("axis", [
    (0., 0., -1.), (1., 2., 3.), (0.09, 0.17, 0.37), (1., 1., 1.),
    (1., 1., 7.),  # a second normalization changes the last bit of the apex
])
def test_exact_history_and_graph_after_repeated_saves(tmp_path, axis):
    path = tmp_path / "analytic.ivnsess.json"
    (tmp_path / "manifest.json").write_text("{}", encoding="utf-8")
    gate = WorkflowGate()
    stack = CADCommandStack(CADState(), gate)
    pose = EditPose((10., -2., 1.125), axis, 4., 10.)
    step = GuideWindowStep()
    step.add_window((1., 2., 3.), x_axis_lps=(1, 0, 0), up_axis_lps=(0, 0, 1))
    snapshots = [stack.current]
    for change in (
        dict(implant_pose=pose), dict(canal_points_lps=POINTS, canal_radius_mm=1.25),
        dict(registration_mesh_index=0, registration_landmarks_lps=(POINTS,) * 4),
        dict(registration_matrix_lps=MATRIX), dict(guide_windows=tuple(step.windows)),
    ):
        snapshots.append(stack.record(replace(stack.current, **change), actor=ACTOR))
    expected_undo = snapshots[-2:0:-1] + [replace(snapshots[0], user_edited=True, requires_doctor_confirmation=True)]
    assert [stack.undo(actor=ACTOR) for _ in range(5)] == expected_undo
    assert [stack.redo(actor=ACTOR) for _ in range(5)] == snapshots[1:]
    state = SessionState("synthetic", "SYNTHETIC_PHANTOM", ".", gate, stack.current)
    for _ in range(4):
        save_session(path, state)
        state = load_session(path)
        assert state.gate.graph.a == gate.graph.a and state.gate.graph.log == gate.graph.log
        assert state.cad == snapshots[-1] and state.cad.implant_pose == pose
        assert state.cad.implant_pose.apex_lps == pose.apex_lps


@pytest.mark.parametrize("applied", [False, True])
def test_no_mandibular_canal_on_maxilla(applied):
    stack = CADCommandStack(CADState(), WorkflowGate("maxilla"))
    with pytest.raises(SessionStateError):
        stack.record(CADState(canal_points_lps=POINTS, canal_radius_mm=1.), actor=ACTOR, applied=applied)
    assert not stack.can_undo


@pytest.fixture
def clinic(tmp_path, monkeypatch):
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(tmp_path / "private-source"))
    folder = tmp_path / "synthetic-secret"
    phantom.write_phantom(folder, spacing=(1.5, 2., 2.5), noise_sd=0.0)
    ios = folder / "synthetic-secret.ply"
    mesh_io.write_mesh(ios, np.array([[0., 0., 0.], [32., 0., 0.], [0., 24., 0.], [0., 0., 12.]]),
                       np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]))
    bundle = import_clinic_case(folder, ios, "upper", 16)
    session = ShellSession()
    session.load_real_bundle(bundle)
    adapter = _adapter(session)
    adapter.bind_case()
    path = tmp_path / "portable.ivnsess.json"
    return bundle, session, adapter, path


def test_clinic_uses_key_and_manifest_only_and_preserves_intake_lock(clinic, monkeypatch):
    bundle, session, adapter, path = clinic
    gate = session.gate
    gate.record_placement_edit("registration", "synthetic-secret", note="unstructured-private-text")
    gate.set_intake_blocked(["unstructured-private-text", str(bundle.out_dir)])
    adapter.panel.save(path)
    text = path.read_text(encoding="utf-8")
    for marker in (str(path.parent), "synthetic-secret", "unstructured-private-text", "private-source", "volume_data"):
        assert marker not in text
    raw = json.loads(text)
    assert raw["data_kind"] == "LOCAL_CLINIC_CBCT" and raw["bundle_ref"] == bundle.case_key
    assert raw["bundle_manifest_sha256"] == hashlib.sha256((bundle.out_dir / "manifest.json").read_bytes()).hexdigest()
    assert gate.graph.log[-1]["by"] != "" and any(e["by"] == "synthetic-secret" for e in gate.graph.log)
    new_root = path.parent / "moved-store"
    bundle.out_dir.parent.rename(new_root)
    with pytest.raises(SessionStateError):
        adapter.panel.open(path)
    assert session.demo_bundle is bundle
    monkeypatch.setenv("IVN_CLINIC_CASE_DIR", str(new_root))
    state = adapter.panel.open(path)
    assert state.gate.graph.a == gate.graph.a and state.gate.is_intake_blocked
    assert session.is_clinic_case() and session.needs_clinic_segmentation() and not session.step_available(2)
    assert session.demo_bundle.out_dir == new_root / bundle.case_key
    manifest = session.demo_bundle.out_dir / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(SessionStateError, match="Manifest"):
        load_session_bundle(path, state)
    with pytest.raises(SessionStateError):
        adapter.panel.save(path)
    assert path.read_text(encoding="utf-8") == text


def test_invalid_clinic_references_and_actor_fail_closed(clinic):
    bundle, session, adapter, path = clinic
    state = adapter.capture(path, CADState())
    for ref in (".", "../private", str(bundle.out_dir), "C:" + chr(92) + "private", "real_upper",
                bundle.case_key.replace("upper", "lower"), "clinic_upper_not_a_uuid"):
        with pytest.raises(SessionStateError):
            save_session(path, replace(state, bundle_ref=ref))
    for change in (dict(case_id="synthetic-secret"), dict(real_fdi_confirmed_by="agent-fake", site_fdi=16),
                   dict(real_fdi_confirmed_by=str(bundle.out_dir), site_fdi=16)):
        with pytest.raises(SessionStateError):
            save_session(path, replace(state, **change))
    assert not path.exists()


def test_clinic_manifest_is_pinned_at_bind_before_first_save(clinic):
    bundle, _, adapter, path = clinic
    manifest = bundle.out_dir / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b" ")
    with pytest.raises(SessionStateError, match="Bundle"):
        adapter.panel.save(path)
    assert not path.exists()


def test_clinic_rejects_store_link_outside_root(clinic):
    bundle, _, adapter, path = clinic
    adapter.panel.save(path)
    moved = path.parent / "other"
    bundle.out_dir.rename(moved)
    try:
        bundle.out_dir.symlink_to(moved, target_is_directory=True)
    except OSError:
        pytest.skip("OS disallows creation of symlinks")
    with pytest.raises(SessionStateError):
        adapter.panel.open(path)


def test_clinic_rejects_unstructured_metadata_even_with_recomputed_checksum(clinic):
    _, _, adapter, path = clinic
    adapter.panel.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    del raw["content_sha256"]
    raw["gate"]["intake_block_reasons"] = ["synthetic-secret"]
    data = json.dumps(raw, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    raw["content_sha256"] = hashlib.sha256(data.encode("utf-8")).hexdigest()
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SessionStateError):
        load_session(path)
