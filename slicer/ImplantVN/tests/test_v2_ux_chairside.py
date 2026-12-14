"""Unit tests for the chairside view model and transactional export."""
from __future__ import annotations

import json
import struct
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ImplantVNLib.logic.chairside_export import Package, require_export
from ImplantVNLib.logic.chairside_flow import page_for_step, page_state, safety_feedback
from ImplantVNLib.logic.implant_edit import EditPose, FAIL, PASS
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.logic.workflow_gate import WorkflowGateError
from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
from ivn.guide_pipeline import GuidePipelineResult
from ivn.mesh_io import STL_RESEARCH_LABEL


def _session(pathway="mandible"):
    session = ShellSession(workflow_mode="demo")
    session.load_real_bundle(NS(case_id="synthetic", pathway=pathway, site_fdi=None, is_real=True,
                                fdi_suggestion={"suggested_fdi": None}, locks={}, meshes=[1], volume_data=object()))
    session.draft_implant_pose = EditPose((1, 2, 3), (0, 0, 1), 4, 8)
    return session


@pytest.mark.parametrize("jaw", ["mandible", "maxilla"])
def test_view_only_shared_step_and_strict_audit(jaw):
    s = _session(jaw)
    graph = s.gate.graph
    before = list(graph.log)
    assert [page_for_step(i) for i in range(1, 10)] == [1, 1, 1, 1, 2, 2, 2, 2, 4]
    for page, step in enumerate((1, 7, 7, 9), 1):
        state = page_state(s, page)
        assert state.available and state.step == step
        s.select_step(step)
    assert page_state(s, 2, 2).step == 2
    assert page_state(s, 2, 5).step == 5
    s.set_workflow_mode("audit")
    assert s.current_step == 1 and s.current_real_pose() is None
    for page in (2, 3, 4):
        blocked = page_state(s, page)
        assert not blocked.available and blocked.repair == 1
    assert s.gate.graph is graph and graph.log == before
    with pytest.raises(WorkflowGateError):
        require_export(s, "agent")


def test_unsafe_or_missing_inputs_never_green():
    s = _session()
    editor = NS(pending=False, report_is_current=True, preview_only=False, last_report=NS(verdict=PASS))
    assert safety_feedback(editor, s)[0] == "wait"
    editor.last_report = NS(verdict=FAIL, rows=[])
    assert safety_feedback(editor, s)[0] == "fail"
    editor.pending = True
    assert safety_feedback(editor, s)[0] == "wait"
    editor.pending = False
    editor.report_is_current = False
    assert safety_feedback(editor, s)[0] == "wait"
    s.gate.set_intake_blocked(["bad input"])
    assert not page_state(s, 3).available
    with pytest.raises(WorkflowGateError):
        require_export(s, "SYNTHETIC-REVIEWER-1")
    s.close_case()
    assert not page_state(s, 2).available and s.current_real_pose() is None


def test_change_fdi_and_drop_previous_context():
    s = _session()
    actor = "SYNTHETIC-REVIEWER-1"
    with pytest.raises(WorkflowGateError):
        s.confirm_real_fdi(16, actor)
    s.confirm_real_fdi(46, actor)
    version = s.gate.graph.a["fdi_site"].version
    s.real_decision_pose = s.current_real_pose()
    s.confirm_real_fdi(45, actor)
    assert s.gate.graph.a["fdi_site"].version > version
    assert s.real_decision_pose is s.current_real_pose() is None
    assert not s.gate.can_export_report()


def test_read_only_stops_actions_even_with_draft_pose():
    session = _session()
    session.layers = NS(mode="patient_consultation")
    before = session.current_real_pose()
    assert all(not page_state(session, page).available for page in range(1, 5))
    with pytest.raises(WorkflowGateError):
        require_export(session, "SYNTHETIC-REVIEWER-1")
    with pytest.raises(WorkflowGateError):
        session.set_real_implant_seed((0, 0, 0), (0, 0, 1), 4, 8, "SYNTHETIC-REVIEWER-1")
    assert session.current_real_pose() == before


@pytest.mark.parametrize("running", [False, True])
def test_cancel_package_retains_only_worker_staging_until_return(tmp_path, running):
    panel = object.__new__(GuideExportPanel)
    package = Package(tmp_path, 0.23)
    future = Future()
    if running:
        assert future.set_running_or_notify_cancel()
    panel._package_job = (future, package, (), None)
    panel._package_timer = NS(stop=lambda: None)
    panel.status = NS(setText=lambda text: None)
    panel.cancel_package()
    assert panel._package_job is None
    if running:
        assert package.folder.parent.is_dir()
        package.folder.mkdir()
        future.set_result(object())
    else:
        assert future.cancelled()
    panel._finish_package()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", [None, "preview", "truncated", "missing_pdf", "late_change", "write"])
def test_single_publication_or_rollback(tmp_path, failure):
    package = Package(tmp_path, 0.23)
    out = package.folder
    out.mkdir()
    old = tmp_path / "old"
    old.write_bytes(b"unchanged")
    md = dict(label=STL_RESEARCH_LABEL, status="ESTIMATED", review_status="draft", approval_implied=False,
              requires_doctor_confirmation=True, preview_only=failure == "preview", insertion={"passed": True},
              frame="CBCT_LPS", units="mm", guide_parameters={"spacing_mm": 0.23}, triangles_written=1)
    result = GuidePipelineResult(None, out / "guide.stl", out / "metadata.json", md)
    result.metadata_path.write_text(json.dumps(md, ensure_ascii=False), encoding="utf-8")
    header = (STL_RESEARCH_LABEL + " | ESTIMATED").encode("ascii").ljust(80)
    result.stl_path.write_bytes(header + struct.pack("<I", 1) + bytes(49 if failure == "truncated" else 50))
    checks = []

    def render(folder):
        assert not package.destination.exists()
        if failure == "write":
            raise OSError("disk full")
        pdf = folder / "report.pdf"
        if failure != "missing_pdf":
            pdf.write_bytes(b"%PDF-1.4\n%%EOF")
        return pdf

    def check():
        if checks and failure == "late_change":
            raise ValueError("stale")
        checks.append(True)

    if failure:
        with pytest.raises((ValueError, OSError)):
            package.publish(result, render, check)
        assert list(tmp_path.iterdir()) == [old]
    else:
        published = package.publish(result, render, check)
        assert published.stl_path.is_file() and len(checks) == 2
        assert (package.destination / "report.pdf").is_file()
    assert old.read_bytes() == b"unchanged"
    assert not out.parent.exists()
