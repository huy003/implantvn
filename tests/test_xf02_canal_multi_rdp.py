"""XF-02 unit probes. Synthetic CBCT_LPS mm, no clinical approval."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ivn.canal import CanalPath, simplify_control_points_bsr
from ivn.decision.model import ImplantPlan
from ivn.geom.grid import GeometryError
from ivn.session_autosave import compute_session_recovery_diff

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN"))
from ImplantVNLib.logic import canal_step, implant_edit, session_state as state
from ImplantVNLib.logic.workflow_gate import WorkflowGate
from ImplantVNLib.ui.canal_panel import CanalPanel, _subsample_centerline_for_ui

ACTOR = "SYNTHETIC-REVIEWER-1"
PTS = ((0., 0., 0.), (4., 0., 0.), (6., 4., 0.), (8., 2., 0.))


@pytest.mark.parametrize("offset", [(0, 0, 0), (-105., 22., 300.)])
def test_rdp_circle_and_apex(offset):
    angle = np.linspace(0, np.pi, 401)
    pts = np.column_stack((20*np.cos(angle), 20*np.sin(angle), 0*angle)) + offset
    reduced = simplify_control_points_bsr(pts, preserve_indices=(193,))
    np.testing.assert_array_equal(reduced[[0, -1]], pts[[0, -1]])
    assert np.any(np.all(reduced == pts[193], axis=1))
    chords = np.linalg.norm(np.diff(reduced, axis=0), axis=1)
    assert chords.max() <= 10
    assert np.max(20 - np.sqrt(400 - (chords/2)**2)) < 1


def test_rdp_strict_thresholds_priority_and_dense_apex():
    pts = np.array([[0, 0, 0], [5, 1, 0], [10, 0, 0]], float)
    assert len(simplify_control_points_bsr(pts)) == 2
    pts[1, 1] = np.nextafter(1., 2.)
    assert len(simplify_control_points_bsr(pts)) == 3
    line = np.column_stack((np.arange(18), np.zeros((18, 2))))
    assert simplify_control_points_bsr(line)[:, 0].tolist() == [0, 10, 11, 17]
    apex = (4.5, .2, .0)
    result, _ = _subsample_centerline_for_ui(SimpleNamespace(centerline_lps=line, anterior_loop_apex_lps=apex))
    assert apex in result


@pytest.mark.parametrize("pts", [PTS[:2], [(0, 0, 0)]*4, [(0, 0, 0), (20, 0, 0), (24, 0, 0)],
                                  [*PTS, (0, np.nan, 0)]])
def test_rdp_reject_unusable_input(pts):
    with pytest.raises(GeometryError):
        simplify_control_points_bsr(pts)


@pytest.mark.parametrize("count", [2, 3, 4])
def test_derivative_and_short_buffer(count):
    curve = CanalPath.bsr_reproduction(PTS[:count], 1.25)
    m = count - 1
    for k in range(m):
        u, h = .37, 1e-5
        samples = curve.bsr_sample("cache", t=(k + u + np.array([-h, h])) / m)
        np.testing.assert_allclose(curve.bsr_derivative(k, u), (samples[1]-samples[0])/(2*h), atol=2e-8)
    if count < 4:
        # Reflected first ghost, repeated last control at the terminal span.
        a, b, c, d = np.array(PTS)[[1 if count == 2 else 0, m-1, m, m]]
        mid = curve.bsr_sample("cache", t=[(m - .5) / m])[0]
        np.testing.assert_allclose(mid, (-a + 9*b + 9*c - d) / 16)
    else:
        np.testing.assert_array_equal(curve.bsr_derivative(0, 0), np.zeros(3))
    last = np.asarray(PTS[m]) - PTS[m-1]
    np.testing.assert_allclose(curve.bsr_derivative(m-1, 1), last/2 if count < 4 else np.zeros(3))
    np.testing.assert_allclose(curve.bsr_sample("length")[[0, -1]], [PTS[0], PTS[m]])


def test_r31_01_slot12_only_substitutes_endpoints():
    curve = CanalPath.bsr_reproduction(PTS, 1.25)
    t = [0, 5e-5, 1e-4, .99995, 1]
    values = curve.bsr_sample("validator", t=t)
    expected = curve.bsr_sample("cache", t=[.0001, .00005, .0001, .99995, .9999])
    np.testing.assert_array_equal(values, expected)
    clipped = curve.bsr_sample("cache", t=np.clip(t, .0001, .9999))
    assert (values[1] != clipped[1]).any() and (values[3] != clipped[3]).any()
    assert len(curve.bsr_sample("cache")) == 64
    assert len(curve.bsr_sample("length")) == 193
    assert len(curve.bsr_sample("validator")) == 65
    for q, pair in enumerate([(64, 12), (128, 16), (256, 64), (512, 360)]):
        assert curve.bsr_tube_resolution(q) == pair
        assert len(curve.bsr_sample("tube", q=q)) == pair[0]+1
    for mode, kwargs in [("cache", dict(n=1)), ("validator", dict(n=0)), ("tube", dict(q=4))]:
        with pytest.raises(GeometryError):
            curve.bsr_sample(mode, **kwargs)


def test_r31_01_first_interior_sample_of_long_curve():
    m = 157
    pts = np.zeros((m + 1, 3))
    pts[:, 0] = np.arange(m + 1)
    curve = CanalPath.bsr_reproduction(pts, 1.25)
    samples = curve.bsr_sample("validator", n=m * 64)
    # Unit-spaced points with reflected first ghost give x(u)=2u²-u³.
    u = 1 / 64
    assert samples[1, 0] == pytest.approx(2*u**2 - u**3, abs=1e-14)
    assert samples[-2, 0] == pytest.approx(m - (2*u**2 - u**3), abs=1e-13)
    legacy = curve.bsr_sampled_points(64)
    assert legacy[1, 0] - samples[1, 0] == pytest.approx(4.64355426562518e-6, abs=1e-14)


def test_manual_diameter_and_auto_only_cap():
    preset = canal_step.load_canal_preset()
    assert preset["requires_doctor_confirmation"] and preset["preset_source"] == "bsr_observed"
    assert preset["diameter_step_mm"] == .1 and preset["anterior_loop_safety_margin_mm"] == 2
    assert canal_step.radius_from_diameter_mm(2.5, preset) == preset["radius_mm"] == 1.25
    assert canal_step.radius_from_diameter_mm(50, preset) == 25
    assert canal_step.radius_from_diameter_mm(.1, preset) == .05
    assert canal_step.automatic_radius_mm([2, 3, 4], preset) == 2.5
    assert canal_step.automatic_radius_mm([1, 2, 4], preset) == 2
    for r in (0, -1, np.inf, np.nan, True):
        with pytest.raises(ValueError):
            canal_step.automatic_radius_mm([1., r], preset)
    for d in (.099, 50.01, np.nan, True):
        with pytest.raises(ValueError):
            canal_step.radius_from_diameter_mm(d, preset)


def test_bad_canal_preset_is_rejected(tmp_path):
    preset = canal_step.load_canal_preset()
    path = tmp_path / "preset.json"
    for bad in (dict(diameter_step_mm=True), dict(diameter_range_mm=[50., .1]),
                dict(auto_detect_max_radius_mm=-1.), dict(anterior_loop_safety_margin_mm=None)):
        path.write_text(json.dumps({**preset, **bad}), encoding="utf-8")
        with pytest.raises(canal_step.CanalStepError):
            canal_step.load_canal_preset(path)


def test_slot_allocation_snapshot_and_strict_decoder():
    slots = tuple(state.CanalSlot(i, "left", PTS, 1.25, i == 0x709) for i in state.CANAL_IDS)
    assert state.first_free_canal_id(slots[:2]+slots[3:]) == 0x70b
    with pytest.raises(state.SessionStateError):
        state.first_free_canal_id(slots)
    cad = state.CADState(canals=slots)
    raw = json.loads(json.dumps(state._encode_cad(cad)))
    assert state._decode_cad(raw) == cad
    for bad in (dict(slot_id=0x708), dict(slot_id=0x70a), dict(locked=1), dict(visible="true"),
                dict(side="bad"), dict(radius_mm=float("inf")), dict(radius_mm=.049), dict(radius_mm=25.01)):
        raw = state._encode_cad(cad)
        raw["canals"][0].update(bad)
        with pytest.raises(state.SessionStateError):
            state._decode_cad(raw)


def test_second_slot_is_recovered_and_maxilla_rejects_it():
    first = state.CanalSlot(0x709, "left", PTS, 1.25)
    second = state.CanalSlot(0x70a, "right", PTS, 1.5)
    cad = state.CADState(canals=(first, second))
    changed = replace(cad, canals=(first, replace(second, locked=True)))
    before, after = (json.loads(json.dumps({"cad": state._encode_cad(item)})) for item in (cad, changed))
    assert compute_session_recovery_diff(before, after).canal_changed
    stack = state.CADCommandStack(state.CADState(), WorkflowGate("maxilla"))
    with pytest.raises(state.SessionStateError):
        stack.record(changed, actor=ACTOR, applied=True)
    assert not stack.current.canals


def test_step7_detects_silent_mrml_edit_of_inactive_slot():
    scene = canal_step.SlicerCanalScene.__new__(canal_step.SlicerCanalScene)
    scene.locked = True
    scene.radius_mm = 1.25
    scene._inputs = (PTS, 1.25)
    scene.read_points_ras = lambda: np.asarray(PTS[:2])
    session = SimpleNamespace(demo_bundle=object(), real_inputs={})
    panel = CanalPanel.__new__(CanalPanel)
    panel.session, panel._bundle = session, session.demo_bundle
    panel._eligible = lambda: True
    panel._startup_error = panel._sync_error = None
    panel._scene = SimpleNamespace(locked=False, visible=True, draft=SimpleNamespace(path=CanalPath(PTS, 1.)))
    panel._scenes = {0x709: panel._scene, 0x70a: scene}
    session.real_inputs[implant_edit.CLINICIAN_CANAL_INPUT] = panel.clinician_canal
    paths, error = implant_edit.clinician_canal_for(session)
    assert paths is None and "CanalStepError" in error


def test_locks_block_applied_edits_overwrite_and_history():
    slot = state.CanalSlot(0x709, "left", PTS, 1.25)
    locked = replace(slot, locked=True)
    stack = state.CADCommandStack(state.CADState(canals=(slot,)), WorkflowGate())
    stack.record(state.CADState(canals=(locked,)), actor=ACTOR)
    assert not stack.can_undo
    with pytest.raises(state.SessionStateError):
        stack.undo(actor=ACTOR)
    for change in [(), (replace(locked, radius_mm=2.),), (replace(slot, points_lps=PTS[:2]),)]:
        for applied in [False, True]:
            with pytest.raises(state.SessionStateError):
                stack.record(state.CADState(canals=change), applied=applied, actor=ACTOR)
    stack.record(state.CADState(canals=(slot,)), actor=ACTOR)
    assert stack.undo(actor=ACTOR).canals == (locked,)
    assert not stack.can_redo
    with pytest.raises(state.SessionStateError):
        stack.redo(actor=ACTOR)
    scene = canal_step.SlicerCanalScene.__new__(canal_step.SlicerCanalScene)
    scene.locked = True
    with pytest.raises(canal_step.CanalStepError):
        scene.edit_coordinate(0, 1, 9.)
    with pytest.raises(canal_step.CanalStepError):
        scene.insert_midpoint(0)
    panel = CanalPanel.__new__(CanalPanel)
    panel._can_manage = lambda: True
    panel._scene = scene
    assert not panel.remove_canal() and not panel._can_edit()


def test_step7_uses_nearest_of_all_canals_and_keeps_unknown():
    paths = tuple(CanalPath([(-5, y, 4), (5, y, 4)], 1.) for y in (8, 2.5))
    plan = ImplantPlan(implant_kind="custom", diameter_mm=4, length_mm=8, platform_lps=(0, 0, 0),
                       axis_lps=(0, 0, 1), graft_type="none")
    ctx = SimpleNamespace(clinician_canal=paths, clinician_canal_error=None, error_budget_mm=.2, min_wall_mm=1)
    metrics = {}
    implant_edit._apply_clinician_canal(ctx, plan, metrics, {}, ai_canal=False)
    assert metrics["clearance_canal_mm"] == pytest.approx(-.5)
    assert metrics["clearance_canal_effective_mm"] == pytest.approx(-.7)
    assert metrics["collision_canal"] is True
    ctx.clinician_canal = (paths[0], None)
    implant_edit._apply_clinician_canal(ctx, plan, metrics, {}, ai_canal=False)
    assert all(metrics[k] is None for k in implant_edit._CANAL_KEYS)


def test_multi_site_reads_both_paths_and_preserves_mask_violation_on_fault():
    from threading import Event
    from ImplantVNLib.logic import multi_implant_step as multi
    from tests.test_v2_60_clinical_gates_and_multi_canal import _multi_implant_fixture

    bundle, ctx, rows, values = _multi_implant_fixture()
    # Each horizontal path spans just one implant axis (x=-4, +4).
    paths = (CanalPath([(-6, 2.5, 9), (-2, 2.5, 9)], 1.),
             CanalPath([(2, 4.5, 9), (6, 4.5, 9)], 1.))
    session = SimpleNamespace(real_inputs={implant_edit.CLINICIAN_CANAL_INPUT: lambda: paths})
    request = multi.AssessmentRequest.for_session(
        session, bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values,
    )
    for order in (paths, paths[::-1]):
        result = replace(request, clinician_canal=order).evaluate(Event())
        assert [c.canal_mm for c in result.clearances] == pytest.approx([-.7, 1.3])
        assert "canal_clearance" in result.clearances[0].violations
        assert not result.clearances[1].violations

    # Move the mask onto both axes. A missing or broken path must not erase the hit.
    bundle.masks["mandibular_canal"][:, 25, :] = True
    request = multi.AssessmentRequest.for_session(
        session, bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values,
    )
    # The mask reaches zero surface distance before subtracting the 0.2 mm budget.
    collided = request.evaluate(Event()).clearances
    assert [c.canal_mm for c in collided] == pytest.approx([-.7, -.2])
    assert all("canal_clearance" in c.violations for c in collided)
    for bad in ((), (paths[1], None), paths * 10):
        result = replace(request, clinician_canal=bad).evaluate(Event())
        assert result.blocked
        for clearance in result.clearances:
            assert clearance.canal_mm is None
            assert {"canal_unknown", "canal_clearance"} <= set(clearance.violations)


@pytest.mark.parametrize("protect", ["locked", "hidden"])
def test_apply_ai_respects_target_side_and_reuses_slot(monkeypatch, protect):
    from tests import test_s3_wire_4_ai_anatomy_canal_sinus_ui as ui
    from ImplantVNLib.ui import canal_panel

    class Scene(ui._FakeCanalScene):
        def assert_unchanged(self):
            np.testing.assert_array_equal(self.markups.points[0][0], self.first)

    scene = ui._install_qt_slicer(monkeypatch)
    monkeypatch.setattr(canal_panel, "SlicerCanalScene", Scene)
    monkeypatch.setattr(implant_edit, "sync_clinician_canal", lambda session: None)
    bundle, _ = ui._make_canal_bundle()
    session = ui._make_gate_and_session(None, bundle, scene)
    panel = CanalPanel(session, lambda: ACTOR)
    assert len(panel.extract_ai_canal().canals) == 2
    panel._ai_confirm_check.setChecked(True)
    assert panel.apply_ai_canal_draft()
    first = panel._scene
    first.first = list(first.markups.points[0][0])
    if protect == "locked":
        assert panel.set_locked(True)
    else:
        panel.set_slot_visible(False)
    assert panel._ai_extract_button.enabled and panel._ai_side_combo.enabled
    assert not panel._ai_confirm_check.enabled
    panel._ai_side_combo.setCurrentIndex(1)
    panel._ai_confirm_check.setChecked(True)
    assert panel.apply_ai_canal_draft()
    second = panel._scene
    second.first = list(second.markups.points[0][0])
    assert {first.side, second.side} == {"left", "right"}
    panel._ai_side_combo.setCurrentIndex(0)
    assert not panel._ai_confirm_check.enabled
    panel._ai_confirm_check.setChecked(True)
    assert not panel.apply_ai_canal_draft()
    assert panel._scene is second and len(panel._scenes) == 2
    panel._slot_combo.setCurrentIndex(0)
    panel._radius_changed(25.)
    assert panel._radius.value == first.radius_mm
    if protect == "locked":
        assert panel.set_locked(False)
    else:
        panel.set_slot_visible(True)
    panel._slot_combo.setCurrentIndex(1)
    panel._ai_confirm_check.setChecked(True)
    assert panel.apply_ai_canal_draft()
    assert panel._scene is first and len(panel._scenes) == 2


@pytest.mark.parametrize("partial_count", [0, 1])
def test_incomplete_slot_blocks_qc_and_real_facts_for_either_selection(partial_count):
    from unittest.mock import Mock
    from ImplantVNLib.ui.case_qc_dashboard import collect_live_case_qc_inputs
    from ImplantVNLib.ui.main_shell import ImplantVNShellView

    session = SimpleNamespace(real_inputs={})
    panel = CanalPanel(session, lambda: ACTOR)
    shell = SimpleNamespace(session=session, canal_panel=panel)
    ImplantVNShellView._register_real_inputs(shell)
    valid = SimpleNamespace(draft=canal_step.build_canal_draft(PTS, 1., input_frame="CBCT_LPS"), error=None)
    partial = canal_step.SlicerCanalScene.__new__(canal_step.SlicerCanalScene)
    partial.side, partial._inputs = "left", None
    partial.markups, partial.model = Mock(), Mock()
    partial.read_points_ras = lambda: np.zeros((partial_count, 3))
    assert partial.update(1.) and partial.draft is None and partial.error
    panel._scenes = {0x709: partial, 0x70a: valid}
    panel._status = Mock()
    valid.assert_unchanged = Mock()
    valid.locked, valid.visible = False, True
    panel._eligible = lambda: True
    panel._bundle = session.demo_bundle = object()
    for panel._scene in (valid, partial):
        panel._update_status()
        assert "UNKNOWN" in panel._status.setText.call_args.args[0]
        assert panel.clinician_canal() == partial.error
        assert session.real_inputs["canal_points"]() == 0
        assert collect_live_case_qc_inputs(shell)["anatomy_qc"]["status"] == "UNKNOWN"
    partial.draft = canal_step.build_canal_draft(PTS[:2], 1., input_frame="CBCT_LPS")
    partial.error = None
    panel._scene = valid
    assert session.real_inputs["canal_points"]() == 2
    assert collect_live_case_qc_inputs(shell)["anatomy_qc"]["status"] == "PASS"
    panel._update_draft = Mock()  # A retry cannot clear this simulated MRML fault.
    for fault in ("_startup_error", "_sync_error"):
        setattr(panel, fault, "fault")
        assert session.real_inputs["canal_points"]() == 0
        assert collect_live_case_qc_inputs(shell)["anatomy_qc"]["status"] == "UNKNOWN"
        setattr(panel, fault, None)


def test_rdp_open_canal_duplicate_edges_and_near_node_apex():
    with pytest.raises(GeometryError, match="khép kín"):
        simplify_control_points_bsr((*PTS, PTS[0]))
    pts = (PTS[0], PTS[1], PTS[1], PTS[2])
    with np.errstate(all="raise"):
        for apex, expected in [((4.00001, 0., 0.), PTS[1]), ((5., 2., 0.), (5., 2., 0.))]:
            reduced, _ = _subsample_centerline_for_ui(
                SimpleNamespace(centerline_lps=pts, anterior_loop_apex_lps=apex))
            assert expected in reduced
            canal_step.build_canal_draft(reduced, 1., input_frame="CBCT_LPS")


def test_mask_centerline_preserves_arc_length_to_short_last_span():
    from ivn.canal import _cubic_smooth_in_mask

    mask = np.ones((4, 4, 10), bool)
    pts = np.array([[1., 2., 2.], [7.01, 2., 2.]])
    stations, arc, _, _ = _cubic_smooth_in_mask(
        pts, np.ones(2), np.eye(4), mask, mask.astype(float), np.zeros(3), np.ones(3), 1., None)
    np.testing.assert_allclose(arc, [0, 1, 2, 3, 4, 5, 6, 6.01], atol=1e-12, rtol=0)
    np.testing.assert_allclose(stations[:, 0], 1 + arc)
