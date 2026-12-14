"""AUDIT-V2UX: independent counterexample probes for team/V2-UX (c45fb60).

No product code is modified. Covers:
1. CBCT_LPS coordinates, rigid transform rejection, and rim drag + Undo in one event loop.
2. Case / context / workflow switch while preview, package, or segmentation workers are in flight.
3. VNS V2-10 autoplan cancellation on step change, pose drag, and read-only switch.
4. ReviewGraph never auto-approves, never batch-approves, and blocks AI actors.
5. Audit 9-step (and 4-page) fail-closed enforcement when S1 is unapproved.
6. Transactional STL/PDF export fails closed on missing, symlinked, truncated, or corrupt artifacts.
"""
from __future__ import annotations

import json
import struct
import sys
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SLICER_ROOT = _ROOT / "slicer" / "ImplantVN"


@pytest.fixture(autouse=True)
def _slicer_path(monkeypatch):
    monkeypatch.syspath_prepend(str(_SLICER_ROOT))


def _real_session(pathway="mandible", workflow_mode="demo"):
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.logic.shell_logic import ShellSession

    session = ShellSession(workflow_mode=workflow_mode)
    session.load_real_bundle(NS(
        case_id="synthetic-audit-v2ux",
        case_key="real_lower" if pathway == "mandible" else "real_upper",
        pathway=pathway,
        site_fdi=None,
        is_real=True,
        fdi_suggestion={"suggested_fdi": 46 if pathway == "mandible" else 16},
        locks={},
        meshes=[1],
        volume_data=np.zeros((4, 4, 4), dtype=np.int16),
        volume_affine_lps=np.eye(4),
        masks={},
        seg_meta={"volume_sha256": "v1", "mask_sha256": "m1", "input_sha256": "i1"},
    ))
    if workflow_mode == "demo":
        session.draft_implant_pose = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    return session


def _bare_export_panel(session):
    from ImplantVNLib.logic.guide_export_step import GuideExportStep
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    panel = object.__new__(GuideExportPanel)
    panel.step = GuideExportStep()
    panel.session = session
    panel.ios_provider = panel.pose_provider = panel.output_dir_provider = None
    none_picker = NS(currentNode=lambda: None)
    panel.ios = none_picker
    panel.rim = none_picker
    panel.implant_axis = none_picker
    panel.direction = none_picker
    panel.window = none_picker
    panel.fields = {}
    panel.opening_side = None
    panel._preview_inputs = panel._preview_future = panel._preview_dir = panel.preview_node = panel.last_preview = None
    panel._package_job = None
    panel._observers = []
    panel._watched = ()
    panel.on_change = None
    panel._revision = 0
    panel._context = None
    panel._preview_timer = NS(stop=lambda: None, start=lambda: None)
    panel._package_timer = NS(stop=lambda: None, start=lambda: None)
    panel.status = Mock()
    panel.preview_button = Mock()
    panel.export_button = Mock()
    return panel


# 1. CBCT_LPS coordinates & rim drag + Undo in one event loop
def test_rim_drag_and_undo_same_event_loop_invalidates_package_and_preview(tmp_path):
    from ImplantVNLib.logic.chairside_export import Package
    from ImplantVNLib.ui.guide_export_panel import GuideExportPanel

    class ObservableCurve:
        PositionDefined = 2
        PointModifiedEvent = 1001
        PointAddedEvent = 1002
        PointRemovedEvent = 1003

        def __init__(self):
            self.points = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0]]
            self._next_tag = 1
            self._callbacks = {}

        GetID = staticmethod(lambda: "rim")
        GetMTime = staticmethod(lambda: 7)  # Never changes, as observed in Slicer 5.8.1
        GetParentTransformNode = staticmethod(lambda: None)

        def GetNumberOfControlPoints(self):
            return len(self.points)

        def GetNthControlPointPositionStatus(self, _i):
            return self.PositionDefined

        def GetNthControlPointPositionWorld(self, i, out):
            out[:] = self.points[i]
            return 1

        def AddObserver(self, event, cb):
            tag = self._next_tag
            self._next_tag += 1
            self._callbacks.setdefault(event, {})[tag] = cb
            return tag

        def RemoveObserver(self, tag):
            for listeners in self._callbacks.values():
                listeners.pop(tag, None)

        def emit(self, event):
            for cb in list(self._callbacks.get(event, {}).values()):
                cb()

    s = _real_session()
    node = ObservableCurve()
    panel = _bare_export_panel(s)
    panel.rim = NS(currentNode=lambda: node)
    panel.refresh()
    assert node._callbacks.get(node.PointModifiedEvent)

    panel.last_result = object()
    panel.last_preview = object()
    panel._preview_inputs = panel._export_key()
    pkg = Package(tmp_path, 0.23)
    fut = Future()
    panel._package_job = (fut, pkg, (panel._revision, panel._context), "SYNTHETIC-REVIEWER-1")
    rev_before = panel._revision

    # Drag a rim point, then Undo back to exact original coordinates in the same event loop.
    orig = [list(p) for p in node.points]
    node.points[1] = [25.0, 3.0, 0.0]
    node.emit(node.PointModifiedEvent)
    node.points = orig
    node.emit(node.PointModifiedEvent)

    assert panel.last_result is None
    assert panel.last_preview is None
    assert panel._package_job is None
    assert panel._revision > rev_before
    assert not list(tmp_path.iterdir())


def test_cbct_lps_conversion_and_non_rigid_transform_rejected():
    from ImplantVNLib.logic.guide_export_step import points_from_markups_node
    from ivn.guide_pipeline import GuidePipelineError

    class BadTransformedCurve:
        PositionDefined = 2
        points = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]
        GetParentTransformNode = staticmethod(lambda: object())

        def GetNumberOfControlPoints(self):
            return len(self.points)

        def GetNthControlPointPositionStatus(self, _i):
            return self.PositionDefined

        def GetNthControlPointPositionWorld(self, i, out):
            out[:] = self.points[i]
            return 1

    # Inject a scaled (non-rigid) transform into mrml_bridge lookup via monkeypatch-free node check:
    # verify RAS->LPS without parent transform flips X/Y and keeps Z in mm.
    class PlainCurve(BadTransformedCurve):
        GetParentTransformNode = staticmethod(lambda: None)

    lps = points_from_markups_node(PlainCurve())
    np.testing.assert_allclose(lps, [[-1.0, -2.0, 3.0], [-4.0, -5.0, 6.0], [-7.0, -8.0, 9.0]])

    # A scaled/reflected matrix must be rejected by ivn.frames.assert_rigid via _model_or_markup_transform.
    from ivn import frames

    scaled = np.diag([1.05, 1.0, 1.0, 1.0])
    with pytest.raises(frames.FrameError):
        frames.assert_rigid(scaled)
    reflected = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(frames.FrameError):
        frames.assert_rigid(reflected)


# 2. Switching case / context while worker is running
def test_context_switch_drops_in_flight_preview_and_package(tmp_path, monkeypatch):
    from ImplantVNLib.logic.chairside_export import Package
    import ImplantVNLib.logic.prosthetic_step as prosthetic_step

    s = _real_session("mandible", workflow_mode="demo")
    panel = _bare_export_panel(s)
    model = NS(GetParentTransformNode=lambda: None)  # registration_panel is None -> registered_ios_key checks transform
    tf = NS(GetMatrixTransformToWorld=lambda m: True)
    # Build a minimal valid registered_ios_key by stubbing registered_ios_key on guide_export_panel
    import ImplantVNLib.ui.guide_export_panel as gep_mod

    monkeypatch.setattr(gep_mod, "registered_ios_key", lambda m: ("ios-1", 1, (1.0,) * 16) if m is not None else None)
    panel.ios_provider = lambda: model
    panel.refresh()

    # Case A: in-flight preview when case switches before _finish_preview() runs.
    preview_fut = Future()
    assert preview_fut.set_running_or_notify_cancel()
    panel._preview_inputs = panel._preview_key()
    assert panel._preview_inputs is not None
    panel._preview_future = preview_fut
    panel._preview_dir = NS(cleanup=Mock())

    # Switch to a different case bundle mid-flight.
    s2_bundle = NS(
        case_id="other-case", case_key="real_upper", pathway="maxilla", site_fdi=None, is_real=True,
        fdi_suggestion={"suggested_fdi": 16}, locks={}, meshes=[1],
        volume_data=np.zeros((4, 4, 4), dtype=np.int16), volume_affine_lps=np.eye(4),
        masks={}, seg_meta={"volume_sha256": "v2", "mask_sha256": "m2", "input_sha256": "i2"},
    )
    s.load_real_bundle(s2_bundle)
    panel.refresh()
    # Even if worker finishes late with a valid body, _finish_preview must not publish.
    called = []
    monkeypatch.setattr(prosthetic_step, "publish_mesh", lambda *a, **kw: called.append(True))
    preview_fut.set_result(NS(guide=NS(body=NS(vertices=np.zeros((3, 3)), faces=np.zeros((1, 3), dtype=int)))))
    panel._finish_preview()
    assert not called and panel.last_preview is None and panel.preview_node is None

    # Case B: in-flight package job when workflow switches to audit mid-flight.
    s.load_real_bundle(NS(
        case_id="c1", case_key="real_lower", pathway="mandible", site_fdi=None, is_real=True,
        fdi_suggestion={"suggested_fdi": 46}, locks={}, meshes=[1],
        volume_data=np.zeros((4, 4, 4), dtype=np.int16), volume_affine_lps=np.eye(4),
        masks={}, seg_meta={"volume_sha256": "v1", "mask_sha256": "m1", "input_sha256": "i1"},
    ))
    from ImplantVNLib.logic.implant_edit import EditPose
    s.draft_implant_pose = EditPose((1, 2, 3), (0, 0, -1), 4, 10)
    panel.refresh()
    pkg = Package(tmp_path, 0.23)
    pkg.folder.mkdir()
    pkg_fut = Future()
    assert pkg_fut.set_running_or_notify_cancel()
    job = (pkg_fut, pkg, (panel._revision, panel._context), "SYNTHETIC-REVIEWER-1")
    panel._package_job = job

    s.set_workflow_mode("audit")
    panel.refresh()
    assert panel._package_job is None
    pkg_fut.set_result(object())
    panel._finish_package()
    assert panel.last_result is None
    assert not pkg.destination.exists()
    assert not list(tmp_path.iterdir())


def test_segmentation_worker_ignores_stale_case_on_finish():
    from ImplantVNLib.ui.chairside_panel import ChairsidePanel

    s = _real_session("mandible", workflow_mode="demo")
    old_bundle = s.demo_bundle
    new_bundle = NS(case_id="new-case", pathway="maxilla", site_fdi=None, is_real=True,
                    fdi_suggestion={"suggested_fdi": 16}, locks={}, meshes=[1], masks={})
    ui = object.__new__(ChairsidePanel)
    ui.session = s
    ui.shell = NS(select_demo_case=Mock(), load_selected_demo=Mock(), refresh=Mock())
    ui._seg_timer = NS(stop=Mock())
    ui.refresh = Mock()
    ui._block = Mock()
    fut = Future()
    fut.set_result(None)
    flag = Event()
    ui._seg_job = (fut, flag, old_bundle)
    s.demo_bundle = new_bundle

    ui._finish_segmentation()
    ui.shell.select_demo_case.assert_not_called()
    ui.shell.load_selected_demo.assert_not_called()
    assert ui._seg_job is None


# 3. Cancel VNS V2-10 on step change or pose drag
def test_vns_autoplan_cancelled_on_step_change_and_pose_drag(monkeypatch):
    import ImplantVNLib.ui.implant_edit as ie_mod
    from ImplantVNLib.logic.implant_edit import EditPose, autoplan_preview_key

    s = _real_session("mandible", workflow_mode="demo")
    s.current_step = 7
    pose0 = EditPose((1.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0)
    pose1 = EditPose((2.0, 2.0, 3.0), (0.0, 0.0, -1.0), 4.0, 10.0)

    class FakeEditor:
        preview_only = True
        report_is_current = True
        is_edited = False
        pending = False
        last_error = ""
        last_report = None
        scene = None

        def __init__(self, gate, pose):
            self.gate = gate
            self.current_pose = pose
            self.ctx = NS(pathway="mandible", volume=NS(data=s.demo_bundle.volume_data, affine=s.demo_bundle.volume_affine_lps), catalog=[])

        def edit_blocker(self):
            return None

        def can_undo(self):
            return False

        def tilt_deg(self):
            return (0.0, 0.0)

        def history_lines_vi(self):
            return []

        def dispose(self):
            pass

    editor = FakeEditor(s.gate, pose0)
    panel = object.__new__(ie_mod.ImplantEditPanel)
    panel.session = s
    panel._bundle_ref = s.demo_bundle
    panel.editor = editor
    panel._error = ""
    panel._syncing = False
    panel._actor_provider = lambda: "SYNTHETIC-REVIEWER-1"
    panel._shell_refresh = lambda: None
    panel._on_commit = None
    panel._autoplan_key = None
    panel._autoplan_future = None
    panel._autoplan_cancel = Event()
    panel.widget = object()
    panel.autoplan_btn = Mock()
    panel.autoplan_label = NS(text="", setText=lambda t: setattr(panel.autoplan_label, "text", t), setVisible=lambda _v: None)
    panel._autoplan_timer = NS(start=lambda: None, stop=lambda: None)
    panel.platform_spins = [Mock(), Mock(), Mock()]
    panel.tip_spins = [Mock(), Mock(), Mock()]
    panel.theta_spin = Mock()
    panel.phi_spin = Mock()
    panel.diameter_spin = Mock()
    panel.length_spin = Mock()
    panel.catalog_combo = NS(findData=lambda _d: 0, setCurrentIndex=lambda _i: None, setEnabled=lambda _e: None)
    panel.undo_btn = Mock()
    panel.restore_btn = Mock()
    panel.handles_check = Mock()
    panel.verdict_label = Mock()
    panel.info_label = Mock()
    panel.report_text = Mock()
    panel.history_text = Mock()
    panel._edit_widgets = []

    gate_wait = Event()
    monkeypatch.setattr(ie_mod, "_HAS_QT", True)
    monkeypatch.setattr(ie_mod, "prepare_autoplan", lambda sess, ed, cancelled=None: (lambda: (gate_wait.wait(2.0), {"status": "ESTIMATED", "suggestion": {"platform_lps": (9, 9, 9)}})[1]))

    # Start VNS at step 7
    panel._on_autoplan()
    assert panel._autoplan_future is not None and not panel._autoplan_cancel.is_set()
    cancel_evt_1 = panel._autoplan_cancel

    # Drag pose -> _on_editor_change must cancel VNS and discard late result
    editor.current_pose = pose1
    panel._on_editor_change()
    assert cancel_evt_1.is_set() and panel._autoplan_key is None
    gate_wait.set()
    panel._autoplan_future.result(timeout=2.0)
    panel._finish_autoplan()
    assert panel.autoplan_label.text == ""

    # Start VNS again, then change step 7 -> 5 (e.g., open measurement tool)
    gate_wait.clear()
    panel._on_autoplan()
    cancel_evt_2 = panel._autoplan_cancel
    assert not cancel_evt_2.is_set() and autoplan_preview_key(s, editor) is not None
    s.current_step = 5
    panel.refresh()
    assert cancel_evt_2.is_set() and panel._autoplan_key is None
    assert autoplan_preview_key(s, editor) is None
    gate_wait.set()
    panel._autoplan_future.result(timeout=2.0)
    panel._finish_autoplan()
    assert panel.autoplan_label.text == ""


# 4. ReviewGraph never auto-approves, never batch-approves, blocks AI actors
def test_review_graph_never_auto_approves_or_allows_ai_actor():
    from ImplantVNLib.logic.chairside_export import require_export
    from ImplantVNLib.logic.chairside_flow import page_state
    from ImplantVNLib.logic.workflow_gate import WorkflowGateError
    from ImplantVNLib.ui.chairside_panel import ChairsidePanel

    s = _real_session("mandible", workflow_mode="demo")
    graph = s.gate.graph
    assert all(a.state != "approved" for a in graph.a.values())

    for page in range(1, 5):
        st = page_state(s, page)
        assert st.available
        s.select_step(st.step)
    s.confirm_real_fdi(46, "SYNTHETIC-REVIEWER-1")
    s.set_real_implant_seed((1, 2, 3), (0, 0, -1), 4, 10, "SYNTHETIC-REVIEWER-1")

    # ChairsidePanel._approve in demo mode must do nothing and never approve.
    shell = NS(_on_approve_step=Mock())
    ui = object.__new__(ChairsidePanel)
    ui.session = s
    ui.shell = shell
    ui._approve()
    shell._on_approve_step.assert_not_called()

    # Switching to step 8 in audit mode also must not approve via ChairsidePanel._approve.
    s.set_workflow_mode("audit")
    s.current_step = 8
    ui._approve()
    shell._on_approve_step.assert_not_called()

    assert all(a.state != "approved" for a in graph.a.values())
    assert not any(ev.get("to") == "approved" for ev in graph.log)

    for ai_actor in ("agent", "ai", "system", "claude", "gemini", "agent-1", ""):
        with pytest.raises(WorkflowGateError):
            s.gate.approve_step(1, actor=ai_actor)
        with pytest.raises(WorkflowGateError):
            s.set_real_implant_seed((1, 2, 3), (0, 0, -1), 4, 10, ai_actor)
        with pytest.raises(WorkflowGateError):
            require_export(s, ai_actor)
    from ImplantVNLib.logic.pano_step import PanoStepError

    with pytest.raises(PanoStepError):
        s.confirm_real_fdi(46, "agent")


# 5. Audit 9-step (and 4-page) fail-closed when S1 is unapproved
def test_audit_mode_nine_steps_and_four_pages_fail_closed_without_s1_approval():
    from ImplantVNLib.logic.chairside_export import require_export
    from ImplantVNLib.logic.chairside_flow import page_state
    from ImplantVNLib.logic.workflow_gate import WorkflowGateError

    s = _real_session("upper" if False else "maxilla", workflow_mode="demo")
    s.select_step(7)
    assert s.current_step == 7 and s.current_real_pose() is not None

    s.set_workflow_mode("audit")
    assert s.current_step == 1
    assert s.current_real_pose() is None
    assert s.gate.step_status(1).state != "approved"
    assert not s.gate.can_export_report()

    for step in range(2, 10):
        assert not s.step_available_strict(step)
        assert not s.step_available(step)
        with pytest.raises(WorkflowGateError):
            s.select_step(step)
    for page in (2, 3, 4):
        st = page_state(s, page)
        assert not st.available and st.repair == 1
    for tool in (2, 3, 4):
        st = page_state(s, 1, tool=tool)
        assert not st.available and st.repair == 1
    with pytest.raises(WorkflowGateError):
        require_export(s, "SYNTHETIC-REVIEWER-1")


# 6. Export STL / PDF fails closed on missing or corrupt artifacts
@pytest.mark.parametrize("corrupt", [
    "missing_stl",
    "missing_metadata",
    "symlink_stl",
    "bad_header",
    "preview_header",
    "zero_triangles",
    "stl_extra_byte",
    "bad_json",
    "approval_implied",
    "wrong_spacing",
    "wrong_frame",
    "bad_pdf_magic",
    "truncated_pdf",
    "pdf_outside_folder",
])
def test_export_package_fails_closed_on_missing_or_corrupt_files(tmp_path, corrupt):
    from ImplantVNLib.logic.chairside_export import Package
    from ivn.guide_pipeline import GuidePipelineResult
    from ivn.mesh_io import STL_RESEARCH_LABEL

    existing = tmp_path / "existing.txt"
    existing.write_text("keep", encoding="utf-8")
    pkg = Package(tmp_path, 0.23)
    pkg.folder.mkdir()

    md = {
        "label": STL_RESEARCH_LABEL,
        "status": "ESTIMATED",
        "review_status": "draft",
        "approval_implied": False,
        "requires_doctor_confirmation": True,
        "preview_only": False,
        "insertion": {"passed": True},
        "frame": "CBCT_LPS" if corrupt != "wrong_frame" else "RAS",
        "units": "mm",
        "guide_parameters": {"spacing_mm": 0.38 if corrupt == "wrong_spacing" else 0.23},
        "triangles_written": 0 if corrupt == "zero_triangles" else 1,
    }
    if corrupt == "approval_implied":
        md["approval_implied"] = True

    md_path = pkg.folder / "metadata.json"
    if corrupt == "bad_json":
        md_path.write_text("{broken", encoding="utf-8")
    elif corrupt != "missing_metadata":
        md_path.write_text(json.dumps(md), encoding="utf-8")

    stl_path = pkg.folder / "guide.stl"
    if corrupt == "symlink_stl":
        target = tmp_path / "real.stl"
        target.write_bytes((STL_RESEARCH_LABEL + " | ESTIMATED").encode("ascii").ljust(80) + struct.pack("<I", 1) + b"\x00" * 50)
        stl_path.symlink_to(target)
    elif corrupt != "missing_stl":
        label = "UNLABELED" if corrupt == "bad_header" else (
            STL_RESEARCH_LABEL + " | PREVIEW | ESTIMATED" if corrupt == "preview_header" else STL_RESEARCH_LABEL + " | ESTIMATED"
        )
        header = label.encode("ascii").ljust(80)
        n_tri = 0 if corrupt == "zero_triangles" else 1
        body_len = 51 if corrupt == "stl_extra_byte" else 50 * n_tri
        stl_path.write_bytes(header + struct.pack("<I", n_tri) + b"\x00" * body_len)

    result = GuidePipelineResult(None, stl_path, md_path, md)

    def render(folder):
        if corrupt == "pdf_outside_folder":
            p = tmp_path / "outside.pdf"
            p.write_bytes(b"%PDF-1.4\n%%EOF")
            return p
        p = folder / "report.pdf"
        if corrupt == "bad_pdf_magic":
            p.write_bytes(b"NOTPDF\n%%EOF")
        elif corrupt == "truncated_pdf":
            p.write_bytes(b"%PDF-1.4\nbody")
        else:
            p.write_bytes(b"%PDF-1.4\n%%EOF")
        return p

    with pytest.raises((ValueError, OSError, json.JSONDecodeError)):
        pkg.publish(result, render, lambda: None)

    assert not pkg.destination.exists()
    assert existing.read_text(encoding="utf-8") == "keep"
    assert not pkg.folder.parent.exists()
