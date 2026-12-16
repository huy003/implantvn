"""V2-68 regression & counterexample tests for Slicer panel P2 lifecycle/gate cleanup.

Covers all 6 audit items:
1. AUDIT-V239 P2-1: CanalPanel + ShellSessionAdapter empty 0-point scene never enables can_undo.
2. AUDIT-V240 P2-2: ProstheticPanel clears _ios_observers even with manual _tibase_node.
3. AUDIT-V243 P2-1: GuideExportPanel locks insertion_button when context[3] is None with clear reason.
4. AUDIT-V260R P3:  GuideExportPanel clears _package_plan = None on all exit paths & enforces CS-2 fallback.
5. AUDIT-V245 P2-1/P2-3/P2-4: MultiImplantPanel._catalog_ready, ImplantEditPanel._drop_multi,
   and SinusPanel register_sinus_step.get_bone safe attribute/type guards.
6. Invariants: CS-2 gates, EditPose.same_as, and _finish_preview remain intact.
"""
from __future__ import annotations

from concurrent.futures import Future
from copy import deepcopy
from pathlib import Path
import sys
from types import MappingProxyType, SimpleNamespace as NS
from unittest.mock import Mock, call

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ImplantVNLib.logic import canal_step  # noqa: E402
from ImplantVNLib.logic import multi_implant_step as multi  # noqa: E402
from ImplantVNLib.logic.chairside_export import Package  # noqa: E402
from ImplantVNLib.logic.implant_edit import EditPose  # noqa: E402
from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND  # noqa: E402
from ImplantVNLib.logic.session_state import CADState, SessionState  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError  # noqa: E402
from ImplantVNLib.ui import guide_export_panel, prosthetic_panel, sinus_panel  # noqa: E402
from ImplantVNLib.ui.canal_panel import CanalPanel, _CanalTimer  # noqa: E402
from ImplantVNLib.ui.guide_export_panel import GuideExportPanel  # noqa: E402
from ImplantVNLib.ui.implant_edit import ImplantEditPanel  # noqa: E402
from ImplantVNLib.ui.multi_implant_panel import MultiImplantPanel  # noqa: E402
from ImplantVNLib.ui.session_adapter import ShellSessionAdapter  # noqa: E402
from tests.test_audit_v214 import _bare_s7_panel  # noqa: E402
from tests.test_v2_60_clinical_gates_and_multi_canal import DOCTOR, _guide_panel_for, _synthetic_real_bundle  # noqa: E402


# =============================================================================
# 1. AUDIT-V239 P2-1: 0-point canal scene must not push bogus undo snapshot
# =============================================================================

def _canal_rig(monkeypatch, *, actor: str = "doctor", initial_pose: EditPose | None = None):
    points: list[list[float]] = []
    scene = canal_step.SlicerCanalScene.__new__(canal_step.SlicerCanalScene)
    scene.model, scene.markups, scene.volume_node = Mock(), Mock(), Mock()
    scene.affine_lps = np.eye(4)
    scene.volume_node.GetImageData.return_value.GetExtent.return_value = (0, 10, 0, 10, 0, 10)
    scene._check_nodes = Mock()
    scene.point_indices = lambda: range(len(points))
    scene._point_ras = points.__getitem__
    scene.draft = scene.error = None
    scene._inputs = ((), 1.5)
    monkeypatch.setattr(canal_step, "tube_polydata_ras", lambda _draft: object())

    bundle = NS(pathway="mandible")
    session = NS(
        gate=WorkflowGate("mandible"),
        demo_bundle=bundle,
        plan_edit=None,
        layers=NS(mode="clinician"),
        demo_scene=NS(volume_node=scene.volume_node),
        is_real_case=lambda: False,
        real_seed=None,
    )

    class _Shell:
        def refresh(self):
            pass

        def request_refresh(self):
            pass

    shell = _Shell()
    panel = shell.canal_panel = CanalPanel(session, lambda: actor, shell.request_refresh)
    panel._bundle, panel._scene, panel._volume = bundle, scene, scene.volume_node
    panel._default_radius_mm = 1.5
    panel._points = Mock(currentRow=0, count=0)
    panel._radius = NS(value=1.5)
    panel._status = Mock()
    panel._sync_selection = Mock()
    panel.refresh = panel._update_status
    panel._timer = _CanalTimer(Mock())
    panel._timer.timeout.connect(panel._update_draft)
    adapter = shell.session_adapter = ShellSessionAdapter(
        session,
        editor_provider=lambda: None,
        window_step_provider=lambda: None,
        actor_provider=lambda: actor,
        status=pytest.fail,
        refresh=shell.refresh,
    )
    adapter.panel.bind_case(
        SessionState("synthetic", "SYNTHETIC_PHANTOM", "bundle", session.gate, CADState(implant_pose=initial_pose))
    )
    adapter._remember_versions()
    return NS(points=points, scene=scene, session=session, panel=panel, adapter=adapter, graph=session.gate.graph)


def test_v239_p2_1_empty_zero_point_canal_scene_never_enables_can_undo_or_mutates_graph(monkeypatch):
    rig = _canal_rig(monkeypatch)
    snapshot = deepcopy((rig.graph.a, rig.graph.log))

    # Repeatedly sync an opened 0-point scene (default radius and adjusted radius).
    rig.panel._update_draft()
    rig.adapter._sync_inputs()
    rig.panel._radius.value = 2.2
    rig.panel._update_draft()
    rig.adapter._sync_inputs()

    assert not rig.adapter.panel._stack.can_undo
    assert rig.adapter.panel.current_cad.canal_points_lps == ()
    assert rig.adapter.panel.current_cad.canal_radius_mm is None
    assert rig.adapter.panel.current_cad.user_edited is False
    assert (rig.graph.a, rig.graph.log) == snapshot
    # Step 3 approval must still be blocked while an empty manual scene is active.
    assert rig.panel.approval_blocker()

    # Direct defensive check: even if an adapter stub returns a non-None radius for 0 points,
    # _record_partial_history must not push a no-op undo snapshot.
    monkeypatch.setattr(rig.adapter, "_canal_inputs", lambda: {"canal_points_lps": (), "canal_radius_mm": 2.2})
    rig.panel._record_partial_history()
    assert not rig.adapter.panel._stack.can_undo
    assert (rig.graph.a, rig.graph.log) == snapshot


def test_v239_p2_1_empty_canal_scene_does_not_corrupt_prior_implant_undo(monkeypatch):
    pose0 = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    pose1 = EditPose((2.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    rig = _canal_rig(monkeypatch, initial_pose=pose0)
    rig.adapter.panel.record_edit(CADState(implant_pose=pose1), applied=True)
    assert len(rig.adapter.panel._stack._past) == 1
    canal_before = (rig.graph.a["anatomy_canal"].version, rig.graph.a["anatomy_canal"].state)

    # Syncing a newly opened 0-point canal scene must not push a bogus 2nd undo entry.
    rig.adapter._sync_inputs()
    assert len(rig.adapter.panel._stack._past) == 1
    assert rig.adapter.panel.current_cad.canal_radius_mm is None

    # Undoing restores pose0 without falsely versioning anatomy_canal.
    restored = rig.adapter.panel.undo()
    assert restored is not None and restored.implant_pose.same_as(pose0)
    assert (rig.graph.a["anatomy_canal"].version, rig.graph.a["anatomy_canal"].state) == canal_before


def test_v239_p2_1_first_point_and_delete_to_zero_remain_undoable(monkeypatch):
    rig = _canal_rig(monkeypatch)
    snapshot = deepcopy((rig.graph.a, rig.graph.log))

    # Placing the 1st point enables undo without versioning ReviewGraph.
    rig.points.append([0.0, 0.0, 0.0])
    rig.panel._update_draft()
    rig.adapter._sync_inputs()
    assert rig.adapter.panel._stack.can_undo
    assert len(rig.adapter.panel.current_cad.canal_points_lps) == 1
    assert rig.adapter.panel.current_cad.canal_radius_mm == 1.5
    assert (rig.graph.a, rig.graph.log) == snapshot

    # Deleting that point back to 0 records the deletion cleanly so it can be undone.
    rig.points.pop()
    rig.panel._update_draft()
    rig.adapter._sync_inputs()
    assert rig.adapter.panel.current_cad.canal_points_lps == ()
    assert rig.adapter.panel.current_cad.canal_radius_mm is None
    assert len(rig.adapter.panel._stack._past) == 2
    assert (rig.graph.a, rig.graph.log) == snapshot


# =============================================================================
# 2. AUDIT-V240 P2-2: ProstheticPanel unwatches _ios_observers with manual _tibase_node
# =============================================================================

@pytest.mark.parametrize("change", ["leave_step", "pose", "fdi", "ios"])
@pytest.mark.parametrize("has_drafts", [True, False])
def test_v240_p2_2_audit_unwatches_ios_even_with_manual_tibase(monkeypatch, change, has_drafts):
    session = NS(
        demo_bundle=object(),
        demo_mode=False,
        current_step=6,
        current_real_pose=Mock(return_value=None),
        real_fdi_confirmed=None,
    )
    ios = Mock(key=1, TransformModifiedEvent=10, MeshModifiedEvent=11)
    ios.AddObserver.side_effect = [101, 102]
    monkeypatch.setattr(prosthetic_panel, "registered_ios_key", lambda model: model.key)
    panel = prosthetic_panel.ProstheticPanel(session, lambda: "", lambda: None, lambda: ios)

    presenter = panel.presenter
    manual = [Mock(), Mock()]
    panel._nodes.extend(manual)
    tibase = panel._tibase_node = Mock()
    panel._tibase_auto = False
    panel._watch_ios()
    assert len(panel._ios_observers) == 2

    if has_drafts:
        panel._draft_nodes["CrownContact"] = Mock()
        panel._print_future = Future()

    if change == "leave_step":
        session.current_step = 7
    elif change == "pose":
        session.current_real_pose.return_value = object()
    elif change == "fdi":
        session.real_fdi_confirmed = 46
    else:
        ios.key += 1

    panel.refresh()
    assert panel._ios_observers == []
    assert ios.RemoveObserver.call_args_list == [call(101), call(102)]
    assert panel.presenter is presenter
    assert panel._nodes == manual
    assert panel._tibase_node is tibase
    for node in manual + [tibase]:
        node.GetScene().RemoveNode.assert_not_called()


def test_v240_p2_2_demo_manual_vs_auto_tibase_and_dispose(monkeypatch):
    session = NS(
        demo_bundle=object(),
        demo_mode=True,
        current_step=6,
        current_real_pose=Mock(return_value=None),
        real_fdi_confirmed=None,
        is_real_case=lambda: True,
    )
    ios = Mock(key=1, TransformModifiedEvent=10, MeshModifiedEvent=11)
    ios.AddObserver.side_effect = [201, 202, 203, 204]
    monkeypatch.setattr(prosthetic_panel, "registered_ios_key", lambda model: model.key)
    panel = prosthetic_panel.ProstheticPanel(session, lambda: "", lambda: None, lambda: ios)

    # Manual tibase in demo mode leaving Step 6 still clears _ios_observers.
    panel._tibase_node = Mock()
    panel._tibase_auto = False
    panel._watch_ios()
    session.current_step = 7
    panel.refresh()
    assert panel._ios_observers == []
    assert ios.RemoveObserver.call_args_list == [call(201), call(202)]

    # Auto tibase keeps IOS watch on step switch until dispose() or IOS change clears it.
    session.current_step = 6
    panel._tibase_auto = True
    panel._watch_ios()
    session.current_step = 7
    panel.refresh()
    assert len(panel._ios_observers) == 2
    panel.dispose()
    assert panel._ios_observers == []
    assert panel._tibase_node is None and panel._tibase_auto is False
    assert ios.RemoveObserver.call_args_list == [call(201), call(202), call(203), call(204)]


# =============================================================================
# 3. AUDIT-V243 P2-1: GuideExportPanel locks insertion_button when context[3] is None
# =============================================================================

@pytest.mark.parametrize("ios_mode", ["no_provider", "returns_none", "unregistered_model"])
def test_v243_p2_1_insertion_button_disabled_without_registered_ios(monkeypatch, ios_mode):
    panel = _bare_s7_panel()
    if ios_mode == "no_provider":
        panel.ios_provider = None
    elif ios_mode == "returns_none":
        panel.ios_provider = lambda: None
    else:
        unreg = Mock()
        unreg.GetParentTransformNode.return_value = None
        panel.ios_provider = lambda: unreg

    panel.insertion_mode = NS(currentIndex=0)
    panel.insertion_box, panel.insertion_status, panel.insertion_button = Mock(), Mock(), Mock()
    panel.direction.setEnabled = Mock()
    panel.direction_spins = [Mock(value=v) for v in (0.0, 0.0, 1.0)]
    panel.drill_box = Mock()
    panel._context = None  # fresh initial refresh after attaching insertion controls
    panel.session.select_step(7)
    panel.refresh()

    assert panel._context[2] is not None
    assert panel._context[3] is None
    assert not panel._context[5]
    panel.insertion_button.setEnabled.assert_called_with(False)
    status_text = panel.insertion_status.setText.call_args.args[0]
    tip_text = panel.insertion_button.setToolTip.call_args.args[0]
    assert "Bước 4" in status_text and "IOS" in status_text
    assert "Bước 4" in tip_text and "IOS" in tip_text
    # Missing automatic IOS must not inject an _insertion_error that breaks manual export_button.
    assert panel._insertion_error is None
    panel.export_button.setEnabled.assert_called_with(True)

    # Once a registered IOS is supplied, insertion_button unlocks cleanly.
    reg_ios = Mock()
    panel.ios_provider = lambda: reg_ios
    monkeypatch.setattr(guide_export_panel, "registered_ios_key", lambda m: ("ios", 7) if m is reg_ios else None)
    panel.refresh()
    assert panel._context[3] == ("ios", 7)
    panel.insertion_button.setEnabled.assert_called_with(True)
    assert "Chưa đo vùng lẹm trên IOS đã ghép" in panel.insertion_status.setText.call_args.args[0]

    # Removing IOS registration re-locks insertion_button with clear reason.
    panel.ios_provider = lambda: None
    panel.refresh()
    assert panel._context[3] is None
    panel.insertion_button.setEnabled.assert_called_with(False)
    assert "Bước 4" in panel.insertion_status.setText.call_args.args[0]


def test_v243_p2_1_preserves_cs2_preview_and_finish_preview_gates(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))

    session = ShellSession(workflow_mode="demo")
    bundle = _synthetic_real_bundle("lower", data_kind=CLINIC_DATA_KIND)
    session.load_real_bundle(bundle)
    pose = EditPose((24.0, 24.0, 24.0), (0.0, 0.0, -1.0), 4.0, 6.0)
    session.draft_implant_pose = pose
    session.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)

    panel = _guide_panel_for(session, tmp_path, manual=False)
    assert panel._preview_key() is None
    with pytest.raises(WorkflowGateError):
        panel._on_preview()
    # Late future into _finish_preview on unapproved clinic case stays blocked.
    fut: Future = Future()
    fut.set_result(NS(metadata={}, guide=NS(body=NS(vertices=np.zeros((3, 3)), faces=np.zeros((1, 3), int)))))
    panel._preview_future = fut
    panel._preview_inputs = panel._export_key()
    panel._finish_preview()
    assert panel.preview_node is None and panel.last_preview is None


# =============================================================================
# 4. AUDIT-V260R P3: _package_plan cleaned in finally / cancel + CS-2 fallback
# =============================================================================

@pytest.mark.parametrize("outcome", ["success", "worker_error", "gate_error"])
def test_v260r_p3_finish_package_always_clears_package_plan(monkeypatch, tmp_path, outcome):
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))
    session = ShellSession(workflow_mode="demo")
    bundle = _synthetic_real_bundle("lower", data_kind="REAL_ANONYMIZED_CBCT")
    session.load_real_bundle(bundle)
    pose = EditPose((24.0, 24.0, 24.0), (0.0, 0.0, -1.0), 4.0, 6.0)
    session.draft_implant_pose = pose

    panel = _guide_panel_for(session, tmp_path, manual=False)
    panel._package_timer = Mock()
    panel.on_change = Mock()
    key = (panel._revision, panel._export_key())
    plan = pose.to_plan()
    pkg = Mock(destination=tmp_path / "out")
    fut: Future = Future()
    if outcome == "worker_error":
        fut.set_exception(RuntimeError("boom"))
    else:
        fut.set_result(NS(metadata={}))

    def fake_publish(result, _render, check):
        check()
        return result

    pkg.publish.side_effect = fake_publish
    panel._package_job = (fut, pkg, key, DOCTOR)
    panel._package_plan = plan
    if outcome == "gate_error":
        session.gate.set_intake_blocked(["QC blocked"])

    panel._finish_package()
    assert panel._package_job is None
    assert panel._package_plan is None
    if outcome == "success":
        pkg.discard.assert_not_called()
    else:
        pkg.discard.assert_called_once_with()


def test_v260r_p3_cancel_clear_and_private_injection_fallback(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))
    session = ShellSession(workflow_mode="audit")
    bundle = _synthetic_real_bundle("lower", data_kind=CLINIC_DATA_KIND)
    session.load_real_bundle(bundle)
    approved_pose = EditPose((24.0, 24.0, 24.0), (0.0, 0.0, -1.0), 4.0, 6.0)
    tampered_pose = EditPose((33.0, 24.0, 24.0), (0.0, 0.0, -1.0), 4.0, 6.0)
    session.draft_implant_pose = approved_pose
    session.real_decision_pose = approved_pose
    for step_idx in range(1, 10):
        session.gate.approve_step(step_idx, actor=DOCTOR)

    panel = _guide_panel_for(session, tmp_path, manual=False)
    panel._package_timer = Mock()
    panel.on_change = None

    # 1. cancel_package clears stale _package_plan even when _package_job is already None.
    panel._package_job = None
    panel._package_plan = approved_pose.to_plan()
    panel.cancel_package()
    assert panel._package_plan is None

    # 2. Direct private-attribute injection with _package_plan = None falls back to _implant_plan()
    # and still blocks tampered plan under CS-2.
    pkg = Package(tmp_path, 0.23)
    fut: Future = Future()
    fut.set_result(NS(metadata={}))
    panel.pose_provider = lambda: tampered_pose
    panel._package_job = (fut, pkg, (panel._revision, panel._export_key()), DOCTOR)
    panel._package_plan = None
    panel._finish_package()
    assert panel._package_job is None
    assert panel._package_plan is None
    assert panel.last_result is None
    assert not list(tmp_path.iterdir())


# =============================================================================
# 5a. AUDIT-V245 P2-1: MultiImplantPanel._catalog_ready type hardening
# =============================================================================

_ITEM = {"ref": "I", "diameter_mm": 4.0, "length_mm": 10.0}
_SLEEVE = {"component": "sleeve", "ref": "S", "outer_diameter_mm": 6.0}


def _multi_panel(catalog, count: int = 0) -> MultiImplantPanel:
    panel = object.__new__(MultiImplantPanel)
    panel.step = NS(future=None, result=None)
    panel.editors = {i: object() for i in range(count)}
    panel.catalog = catalog
    panel.add_button, panel.remove_button = Mock(), Mock()
    panel.evaluate_button, panel.preview_button, panel.cancel_button = Mock(), Mock(), Mock()
    panel.confirm = NS(checked=False)
    return panel


@pytest.mark.parametrize(
    "bad_catalog",
    [
        None,
        42,
        "catalog",
        [],
        object(),
        {"items": 123, "components": [_SLEEVE]},
        {"items": [_ITEM], "components": 123},
        {"items": "corrupt", "components": [_SLEEVE]},
        {"items": [_ITEM], "components": "sleeve"},
        {"items": {"a": 1}, "components": [_SLEEVE]},
        {"items": [None], "components": [_SLEEVE]},
        {"items": [_ITEM, None], "components": [_SLEEVE]},
        {"items": [_ITEM], "components": [None, "sleeve"]},
        {"items": True, "components": [_SLEEVE]},
    ],
)
def test_v245_p2_1_catalog_ready_rejects_malformed_types_without_typeerror(bad_catalog):
    panel = _multi_panel(bad_catalog)
    assert panel._catalog_ready() is False
    panel._sync()
    panel.add_button.setEnabled.assert_called_with(False)


def test_v245_p2_1_catalog_ready_accepts_list_tuple_and_simulation_catalog():
    for catalog in (
        {"items": [_ITEM], "components": [_SLEEVE]},
        {"items": (_ITEM,), "components": (_SLEEVE,)},
        multi.simulation_catalog(),
    ):
        panel = _multi_panel(catalog)
        assert panel._catalog_ready() is True
        panel._sync()
        panel.add_button.setEnabled.assert_called_with(True)


# =============================================================================
# 5b. AUDIT-V245 P2-3: ImplantEditPanel._drop_multi guards redundant collapse
# =============================================================================

def test_v245_p2_3_drop_multi_avoids_redundant_assign_and_reentrant_recursion():
    class _HostileBox:
        """Calls owner._refresh_multi() on every write to .collapsed (even redundant True->True)."""

        def __init__(self, owner: ImplantEditPanel, initial: bool, *, emit_before_set: bool = False):
            self._owner = owner
            self._collapsed = initial
            self._emit_before_set = emit_before_set
            self.writes = 0
            self.enabled = True

        def setEnabled(self, flag: bool) -> None:
            self.enabled = bool(flag)

        @property
        def collapsed(self) -> bool:
            return self._collapsed

        @collapsed.setter
        def collapsed(self, value: bool) -> None:
            self.writes += 1
            if self._emit_before_set:
                self._owner._refresh_multi()
                self._collapsed = bool(value)
            else:
                self._collapsed = bool(value)
                self._owner._refresh_multi()

    def _make_owner(initial: bool, *, emit_before_set: bool = False):
        owner = object.__new__(ImplantEditPanel)
        owner.editor = None
        owner.session = NS(current_step=1, gate=NS(is_intake_blocked=False))
        owner._handles_allowed = lambda _ed: False
        owner.multi_layout = Mock()
        owner.multi_panel = Mock()
        owner.multi_box = _HostileBox(owner, initial, emit_before_set=emit_before_set)
        return owner

    # Already collapsed: 0 redundant writes, 0 recursion, panel disposed once.
    owner_true = _make_owner(initial=True)
    panel_true = owner_true.multi_panel
    owner_true._refresh_multi()
    assert owner_true.multi_box.writes == 0
    assert owner_true.multi_panel is None
    panel_true.dispose.assert_called_once_with()

    # Open drawer (both emit-after-set and hostile emit-before-set): exactly 1 write, 0 recursion.
    for emit_before_set in (False, True):
        owner_open = _make_owner(initial=False, emit_before_set=emit_before_set)
        panel_open = owner_open.multi_panel
        owner_open._refresh_multi()
        assert owner_open.multi_box.collapsed is True
        assert owner_open.multi_box.writes == 1
        assert owner_open.multi_panel is None
        owner_open.multi_layout.removeWidget.assert_called_once_with(panel_open.widget)
        panel_open.dispose.assert_called_once_with()

    # Invariant: EditPose.same_as from V2-61 remains intact.
    a = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-1")
    b = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0, "REF-1")
    c = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 5.0, 10.0, "REF-1")
    assert a.same_as(b) and not a.same_as(c)


# =============================================================================
# 5c. AUDIT-V245 P2-4: SinusPanel register_sinus_step.get_bone safe masks lookup
# =============================================================================

def _capture_get_bone(monkeypatch, session):
    captured = {}
    monkeypatch.setattr(
        sinus_panel,
        "attach_sinus_panel",
        lambda _layout, _vol, _imp, **kw: captured.update(kw) or Mock(),
    )
    sinus_panel.register_sinus_step(session, Mock())
    return captured["get_bone"]


@pytest.mark.parametrize("real", [True, False])
@pytest.mark.parametrize(
    "bundle",
    [
        NS(pathway="maxilla", volume_affine_lps=np.eye(4)),  # missing masks attr completely
        NS(pathway="mandible", masks=None, volume_affine_lps=np.eye(4)),
        NS(pathway="maxilla", masks="corrupt", volume_affine_lps=np.eye(4)),
        NS(pathway="maxilla", masks=123, volume_affine_lps=np.eye(4)),
        NS(pathway="maxilla", masks=[], volume_affine_lps=np.eye(4)),
    ],
)
def test_v245_p2_4_get_bone_safe_on_missing_or_non_mapping_masks(monkeypatch, real, bundle):
    session = NS(demo_bundle=bundle, is_real_case=lambda: real, current_step=3)
    assert _capture_get_bone(monkeypatch, session)() is None


def test_v245_p2_4_get_bone_reads_real_and_simulated_mappings(monkeypatch):
    arr = np.ones((2, 2, 2), dtype=bool)
    affine = np.eye(4)

    real_bundle = NS(
        pathway="maxilla",
        masks=MappingProxyType({"maxilla_skull": arr}),
        volume_affine_lps=affine,
    )
    real_lm = _capture_get_bone(monkeypatch, NS(demo_bundle=real_bundle, is_real_case=lambda: True, current_step=3))()
    assert real_lm is not None and real_lm.data.shape == (2, 2, 2)

    sim_mask = NS(data=arr, affine_ijk_to_lps=affine)
    sim_bundle = NS(pathway="maxilla", masks={"bone": sim_mask})
    sim_lm = _capture_get_bone(monkeypatch, NS(demo_bundle=sim_bundle, is_real_case=lambda: False, current_step=3))()
    assert sim_lm is not None and sim_lm.data.shape == (2, 2, 2)
