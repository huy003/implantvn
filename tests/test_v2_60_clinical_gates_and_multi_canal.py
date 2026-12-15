"""Wave 7 V2-60 regression suite: CS-1, CS-2, CS-3, CS-6, and V2-54 (synthetic)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
from threading import Event
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXT_DIR = _REPO_ROOT / "slicer" / "ImplantVN"
for _p in (str(_EXT_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ivn.geom.dicom_io import Volume
from ivn.geom.grid import LabelMap
from ivn.planner import AnatomyMasks
from ivn.review import Artifact, ReviewError, ReviewGraph, is_ai_actor
from ImplantVNLib.logic import multi_implant_step as multi
from ImplantVNLib.logic.canal_step import build_canal_draft
from ImplantVNLib.logic.chairside_export import require_export
from ImplantVNLib.logic.demo_case import MeshData
from ImplantVNLib.logic.guide_export_step import register_guide_export_step
from ImplantVNLib.logic.implant_edit import CLINICIAN_CANAL_INPUT, EditPose
from ImplantVNLib.logic.real_sample import CLINIC_DATA_KIND, REAL_DATA_KIND, RealSampleBundle, real_bundle_dir
from ImplantVNLib.logic.shell_logic import ShellSession
from ImplantVNLib.logic.workflow_gate import WorkflowGate, WorkflowGateError
from ImplantVNLib.ui.guide_export_panel import GuideExportPanel
from ImplantVNLib.ui.main_shell import ImplantVNShellView
from ImplantVNLib.ui.multi_implant_panel import _CAD, _LIMITS, MultiImplantPanel
from tests.test_crown_eval import box

DOCTOR = "BAC-SI-TAI-MAY"


# =============================================================================
# Helpers
# =============================================================================


def _synthetic_real_bundle(jaw: str, *, data_kind: str = CLINIC_DATA_KIND) -> RealSampleBundle:
    shape = (48, 48, 48)
    lower = jaw == "lower"
    bone = np.ones(shape, dtype=bool)
    teeth = np.zeros(shape, dtype=bool)
    teeth[28:36, 18:30, 18:30] = True
    structure = np.zeros(shape, dtype=bool)
    structure[12:36, 12:36, 22:26] = True
    is_clinic = data_kind == CLINIC_DATA_KIND
    case_key = f"clinic_{jaw}_{'a' * 32}" if is_clinic else f"real_{jaw}"
    case_id = f"IVN-{'A' * 32}" if is_clinic else f"SYNTH-{jaw}-{data_kind}"
    verts = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    meshes = [MeshData(name=f"IOS_{jaw}", vertices_lps=verts, faces=faces)]
    source_hashes = {"arrays.npz": "0" * 64, "meta.json": "1" * 64}
    seg_meta = (
        {
            "case_key": case_key,
            "case_id": case_id,
            "review_status": "draft_ai",
            "volume_sha256": source_hashes["arrays.npz"],
            "meta_sha256": source_hashes["meta.json"],
        }
        if is_clinic
        else {}
    )
    return RealSampleBundle(
        case_key=case_key,
        case_id=case_id,
        pathway="mandible" if lower else "maxilla",
        data_kind=data_kind,
        disclaimer_vi="PHANTOM TỔNG HỢP — CHỈ DÙNG KIỂM THỬ",
        volume_data=np.zeros(shape, dtype=np.int16),
        volume_affine_lps=np.eye(4),
        meshes=meshes,
        locks={},
        out_dir=real_bundle_dir(case_key) if is_clinic else Path("."),
        seg_meta=seg_meta,
        source_hashes=source_hashes,
        meta={
            "jaw": jaw,
            "requested_fdi": 46 if lower else 16,
            "dims_kji": list(shape),
            "spacing_mm": [1.0, 1.0, 1.0],
            "source_kind": "synthetic",
            "gray_min": 0,
            "gray_max": 0,
            "intensity_unit": "gray",
            "meshes": [f"IOS_{jaw}"],
        },
        masks={
            "mandible" if lower else "maxilla_skull": bone,
            f"{jaw}_teeth": teeth,
            "mandibular_canal" if lower else "maxillary_sinus": structure,
        },
    )


def _guide_panel_for(session: ShellSession, tmp_path: Path, *, manual: bool = False) -> GuideExportPanel:
    panel = object.__new__(GuideExportPanel)
    panel.session = session
    panel.step = register_guide_export_step(session)
    panel.pose_provider = session.current_real_pose
    panel.actor_provider = lambda: DOCTOR
    panel.output_dir_provider = lambda: tmp_path
    model = Mock()
    model.GetID.return_value = "IOS"
    model.GetPolyData.return_value.GetMTime.return_value = 1
    transform = model.GetParentTransformNode.return_value
    transform.GetMatrixTransformToWorld.return_value = True
    panel.ios_provider = lambda: model
    panel._preview_future = panel._preview_inputs = panel.last_preview = panel.preview_node = None
    panel._preview_timer = Mock()
    panel.preview_button = Mock()
    panel.export_button = Mock()
    panel.status = Mock()
    panel._place = Mock()
    if manual:
        fake_node = Mock()
        fake_node.GetID.return_value = "MANUAL"
        fake_node.GetMTime.return_value = 1
        fake_node.GetNumberOfControlPoints.return_value = 0
        fake_node.GetPolyData.return_value.GetMTime.return_value = 1
        fake_node.GetParentTransformNode.return_value = None
        panel.ios = NS(currentNode=lambda: fake_node)
        panel.rim = NS(currentNode=lambda: fake_node)
        panel.implant_axis = NS(currentNode=lambda: fake_node)
        panel.window = NS(currentNode=lambda: None)
        panel.opening_side = NS(currentIndex=1)
    else:
        panel.ios = panel.rim = panel.implant_axis = NS(currentNode=lambda: None)
    panel._registered_mesh = lambda: ()
    panel._opt = lambda _key, default: default
    panel._run_from_pose = Mock(
        return_value=NS(
            metadata={"timings_s": {"total": 0.1}, "guide_parameters": {"thickness_mm": 3.0}},
            stl_path=tmp_path / "guide.stl",
        )
    )
    panel.step.export = Mock()
    panel.refresh()
    return panel


def _multi_implant_fixture(*, ai_canal: bool = True, upper: bool = False, step_mm: float = 8.0):
    affine = np.eye(4)
    affine[:3, 3] = (-40.0, -25.0, -20.0)
    volume = Volume(np.zeros((51, 51, 81), np.float32), affine, (1.0, 1.0, 1.0), "phantom")
    _, y, _ = np.indices(volume.data.shape)
    bone_arr = abs(y - 25) < 10
    canal_arr = y == 13  # LPS y = -12 mm -> ~10 mm away from implants at y = 0 (diameter 4 -> radius 2)
    pathway = "maxilla" if upper else "mandible"
    bundle_masks = {"maxilla_skull" if upper else "mandible": bone_arr}
    if ai_canal and not upper:
        bundle_masks["mandibular_canal"] = canal_arr
    bundle = NS(
        pathway=pathway,
        volume_affine_lps=affine,
        is_real=True,
        masks=bundle_masks,
    )
    ctx = NS(
        pathway=pathway,
        volume=volume,
        masks={
            "bone": LabelMap(bone_arr, affine),
            **({"mandibular_canal": LabelMap(canal_arr, affine)} if (ai_canal and not upper) else {}),
        },
        clinician_canal=None,
        clinician_canal_error=None,
    )
    rows = tuple(
        multi.Draft(
            (11 if upper else 41) + i,
            EditPose(((i - 0.5) * step_mm, 0.0, 4.0), (0.0, 0.0, 1.0), 4.0, 10.0, "sim-I"),
            "sim-kit",
            "sim-S",
        )
        for i in range(2)
    )
    values = {key: value for key, _, value in _LIMITS + _CAD}
    return bundle, ctx, rows, values


# =============================================================================
# CS-1: ReviewGraph.new_version must never accept arbitrary or approved states
# =============================================================================


@pytest.mark.parametrize(
    "bad_state",
    ["approved", "nonsense", "rejected", "under_review", "superseded", "", "APPROVED", None, 123],
)
def test_cs1_new_version_rejects_disallowed_states(bad_state):
    gate = WorkflowGate("mandible")
    before_states = {aid: (art.state, art.version) for aid, art in gate.graph.a.items()}
    before_log = list(gate.graph.log)

    for aid in list(gate.graph.a):
        with pytest.raises(ReviewError):
            gate.graph.new_version(aid, by=DOCTOR, state=bad_state)

    assert {aid: (art.state, art.version) for aid, art in gate.graph.a.items()} == before_states
    assert gate.graph.log == before_log
    assert gate.can_export_report() is False
    assert gate.can_enter_patient_mode() is False


@pytest.mark.parametrize(
    "bad_actor",
    [
        "ai",
        "AI",
        "agent",
        "agent-7",
        "Claude",
        "Claude-Opus-5.5",
        "Gemini-2.5-pro",
        "GPT-4o",
        "Copilot",
        "codex2",
        "system",
        "C\u200blaude",
        "A\u0130",
        "helperOpus1",
        "dr.CLaUdE",
        "",
        "   ",
        "...",
        None,
        42,
    ],
)
def test_cs1_new_version_edited_by_clinician_rejects_ai_and_empty_actors(bad_actor):
    gate = WorkflowGate("mandible")
    before = (gate.graph.a["anatomy_canal"].state, gate.graph.a["anatomy_canal"].version, len(gate.graph.log))
    with pytest.raises(ReviewError):
        gate.graph.new_version("anatomy_canal", by=bad_actor, state="edited_by_clinician")
    assert (gate.graph.a["anatomy_canal"].state, gate.graph.a["anatomy_canal"].version, len(gate.graph.log)) == before


def test_cs1_new_version_allows_valid_human_edit_and_system_draft():
    g = ReviewGraph()
    g.add(Artifact("canal", "mask"))
    g.add(Artifact("plan", "implant_plan", depends_on=["canal"]))
    g.transition("canal", "under_review", by=DOCTOR)
    g.transition("canal", "approved", by=DOCTOR)
    g.transition("plan", "under_review", by=DOCTOR)
    g.transition("plan", "approved", by=DOCTOR)

    hit = g.new_version("canal", by=DOCTOR, state="edited_by_clinician")
    assert hit == ["plan"]
    assert g.a["canal"].state == "edited_by_clinician" and g.a["canal"].version == 2
    assert g.a["plan"].state == "superseded"

    g.new_version("plan", by="system", state="draft_ai")
    assert g.a["plan"].state == "draft_ai" and g.a["plan"].version == 2

    for bad_draft_by in ("", "   ", None, 7):
        with pytest.raises(ReviewError):
            g.new_version("plan", by=bad_draft_by, state="draft_ai")


# =============================================================================
# CS-3: ReviewGraph.transition blocks AI variants across all human states
# =============================================================================


AI_ACTOR_VARIANTS = [
    "ai",
    "AI",
    "agent-7",
    "subagent_01",
    "Claude",
    "Gemini-2.5-pro",
    "GPT-4o",
    "Copilot",
    "codex2",
    "system",
    "C\u200blaude",
    "a\u200bi",
    "A\u0130",
    "dr.CLaUdE",
    "helperOpus1",
    "deepseek3_clinician",
    "team|codex",
    "AI—Reviewer",
    "Ｃｌａｕｄｅ",
    "",
    "   ",
    "...",
    None,
    99,
]


@pytest.mark.parametrize("target", ["under_review", "edited_by_clinician", "rejected", "approved"])
@pytest.mark.parametrize("by", AI_ACTOR_VARIANTS)
def test_cs3_transition_blocks_ai_variants_across_all_human_states(target, by):
    g = ReviewGraph()
    g.add(Artifact("seg", "mask"))
    if target == "approved":
        g.transition("seg", "under_review", by=DOCTOR)
    state_before = g.a["seg"].state
    log_before = list(g.log)

    with pytest.raises(ReviewError):
        g.transition("seg", target, by=by)

    assert g.a["seg"].state == state_before
    assert g.log == log_before
    assert is_ai_actor(by) is True


@pytest.mark.parametrize("human", [DOCTOR, "dr.claudette", "dr.gemma", "BS Nguyễn Thị Ái", "dr_aidan", "Dr. A1"])
def test_cs3_transition_allows_identified_humans(human):
    assert is_ai_actor(human) is False
    g = ReviewGraph()
    g.add(Artifact("seg", "mask"))
    g.transition("seg", "edited_by_clinician", by=human)
    g.transition("seg", "under_review", by=human)
    g.transition("seg", "approved", by=human)
    assert g.a["seg"].state == "approved"

    g2 = ReviewGraph()
    g2.add(Artifact("seg", "mask"))
    g2.transition("seg", "rejected", by=human)
    assert g2.a["seg"].state == "rejected"


# =============================================================================
# CS-2: Clinic patient cases NEVER bypass clinical approval in demo_mode=True
# =============================================================================


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_cs2_clinic_case_in_demo_mode_blocked_on_all_export_paths(jaw, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))

    session = ShellSession(workflow_mode="demo")
    bundle = _synthetic_real_bundle(jaw, data_kind=CLINIC_DATA_KIND)
    session.load_real_bundle(bundle)
    pose = EditPose((24.0, 24.0, 24.0), (0.0, 0.0, -1.0 if jaw == "lower" else 1.0), 4.0, 6.0)
    session.draft_implant_pose = pose
    session.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)

    assert session.is_clinic_case() is True
    assert session.is_real_case() is True
    assert session.demo_mode is True
    assert session.gate.can_export_report() is False
    assert {a.state for a in session.gate.graph.a.values()} == {"draft_ai"}

    # 1. require_export MUST raise even in demo_mode=True
    with pytest.raises(WorkflowGateError):
        require_export(session, DOCTOR)

    # 2. export_draft_report MUST raise and write 0 files
    with pytest.raises(WorkflowGateError):
        session.export_draft_report(tmp_path)
    assert list(tmp_path.iterdir()) == []

    # 3. GuideExportPanel._on_export (auto pose STL path) MUST raise and write 0 files
    panel = _guide_panel_for(session, tmp_path, manual=False)
    with pytest.raises(WorkflowGateError):
        panel._on_export()
    panel._run_from_pose.assert_not_called()
    assert "BLOCKED" in panel.status.setText.call_args.args[0]
    assert list(tmp_path.iterdir()) == []

    # Direct _export_from_pose call MUST also raise
    with pytest.raises(WorkflowGateError):
        panel._export_from_pose(bundle)
    panel._run_from_pose.assert_not_called()

    # 4. GuideExportPanel._on_export (manual STL path) MUST raise before step.export
    manual_panel = _guide_panel_for(session, tmp_path, manual=True)
    with pytest.raises(WorkflowGateError):
        manual_panel._on_export()
    manual_panel.step.export.assert_not_called()
    assert list(tmp_path.iterdir()) == []

    # 5. Main shell PDF export button MUST refuse (never emit *_DRAFT.pdf)
    shell = ImplantVNShellView(session)
    shell.pdf_output_dir = tmp_path
    shell._on_export_pdf()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_cs2_real_anonymized_sample_keeps_demo_draft_export(jaw, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))

    session = ShellSession(workflow_mode="demo")
    bundle = _synthetic_real_bundle(jaw, data_kind=REAL_DATA_KIND)
    session.load_real_bundle(bundle)
    pose = EditPose((24.0, 24.0, 24.0), (0.0, 0.0, -1.0 if jaw == "lower" else 1.0), 4.0, 6.0)
    session.draft_implant_pose = pose

    assert session.is_clinic_case() is False
    assert session.is_real_case() is True
    assert session.demo_mode is True

    # 1-click demo draft export continues to work for REAL_ANONYMIZED_CBCT demo samples
    require_export(session, DOCTOR)
    draft_pdf = session.export_draft_report(tmp_path)
    assert draft_pdf.is_file() and draft_pdf.name == f"report_real_{jaw}_DRAFT.pdf"
    payload = draft_pdf.read_bytes()
    assert payload.startswith(b"%PDF-") and payload.rstrip().endswith(b"%%EOF")

    panel = _guide_panel_for(session, tmp_path, manual=False)
    panel._on_export()
    panel._run_from_pose.assert_called_once()

    # In audit mode (demo_mode=False), even REAL_ANONYMIZED_CBCT requires full approval
    session.set_workflow_mode("audit")
    session.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)
    with pytest.raises(WorkflowGateError):
        require_export(session, DOCTOR)
    with pytest.raises(WorkflowGateError):
        session.export_draft_report(tmp_path)
    with pytest.raises(WorkflowGateError):
        panel._on_export()


# =============================================================================
# CS-6: WorkflowGate.approve_step must be atomic
# =============================================================================


def test_cs6_approve_step3_with_rejected_artifact_leaves_all_unchanged_and_step4_closed():
    gate = WorkflowGate("mandible")
    gate.approve_step(1, DOCTOR)
    gate.approve_step(2, DOCTOR)
    gate.reject_step("anatomy_canal", DOCTOR, note="ống thần kinh sai vị trí")

    step3_ids = gate.step_artifacts(3)
    assert set(step3_ids) == {"anatomy_bone", "anatomy_teeth", "anatomy_canal"}
    before_states = {aid: gate.graph.a[aid].state for aid in step3_ids}
    assert before_states == {
        "anatomy_bone": "draft_ai",
        "anatomy_teeth": "draft_ai",
        "anatomy_canal": "rejected",
    }
    log_before = list(gate.graph.log)

    with pytest.raises(ReviewError):
        gate.approve_step(3, DOCTOR)

    assert {aid: gate.graph.a[aid].state for aid in step3_ids} == before_states
    assert gate.graph.log == log_before
    assert gate.step_status(3).state == "rejected"
    assert gate.can_open_step(4) is False


def test_cs6_approve_step_atomic_when_superseded_or_single_upstream_missing():
    gate = WorkflowGate("mandible")
    for step in range(1, 7):
        gate.approve_step(step, DOCTOR)
    gate.reject_step("augmentation_plan", DOCTOR, note="từ chối phương án ghép")
    log_before = list(gate.graph.log)

    with pytest.raises(WorkflowGateError):
        gate.approve_step(7, DOCTOR)
    assert gate.graph.a["implant_candidates"].state == "draft_ai"
    assert gate.graph.a["augmentation_plan"].state == "rejected"
    assert gate.graph.log == log_before
    assert gate.can_open_step(8) is False

    # Single-artifact approval with unapproved upstream must not leave partial under_review
    gate2 = WorkflowGate("mandible")
    log2_before = list(gate2.graph.log)
    with pytest.raises(WorkflowGateError):
        gate2.approve_step("implant_candidates", DOCTOR)
    assert gate2.graph.a["implant_candidates"].state == "draft_ai"
    assert gate2.graph.log == log2_before


# =============================================================================
# V2-54: Multi-implant clearance uses live Step-3 clinician canal & fails closed
# =============================================================================


def test_v254_multi_implant_uses_step3_clinician_canal_and_detects_clearance_and_collision():
    bundle, ctx, rows, values = _multi_implant_fixture(ai_canal=True, upper=False)
    # 1. Baseline without clinician canal: AI mask at y=-12 mm (~10 mm clearance) -> passes
    session = NS(real_inputs={CLINICIAN_CANAL_INPUT: lambda: None})
    base_req = multi.AssessmentRequest.for_session(
        session, bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values
    )
    base_res = base_req.evaluate(Event())
    assert all(c.canal_mm is not None and c.canal_mm > 5.0 and not c.violations for c in base_res.clearances)

    # 2. Clinician traces Step-3 canal along X at y = -3.5, z = 9, radius 1.0 mm:
    #    Implant cylinders centered at y = 0, radius 2.0 -> analytic gap = 3.5 - 2.0 - 1.0 = 0.5 mm;
    #    effective after 0.2 mm error budget = 0.3 mm (< 1.0 mm limit) -> canal_clearance violation!
    near_canal = build_canal_draft([(-20.0, -3.5, 9.0), (0.0, -3.5, 9.0), (20.0, -3.5, 9.0)], 1.0, input_frame="CBCT_LPS")
    session.real_inputs[CLINICIAN_CANAL_INPUT] = lambda: near_canal.path
    near_req = multi.AssessmentRequest.for_session(
        session, bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values
    )
    near_res = near_req.evaluate(Event())
    assert near_res.blocked is True
    for c in near_res.clearances:
        assert c.canal_mm == pytest.approx(0.3, abs=1e-5)
        assert "canal_clearance" in c.violations
        assert "canal_unknown" not in c.violations

    # 3. Clinician moves canal into direct collision with R41 (x=-4) while staying far from R42 (x=+4):
    #    Segment near x=-4, y=-2.5 (dist 2.5 < 2+1 = 3 -> collision -0.5 mm, eff -0.7 mm),
    #    then turns away to y=-11 at x=+4.
    hit_r41 = build_canal_draft([(-10.0, -2.5, 9.0), (-4.0, -2.5, 9.0), (4.0, -11.0, 9.0)], 1.0, input_frame="CBCT_LPS")
    session.real_inputs[CLINICIAN_CANAL_INPUT] = lambda: hit_r41.path
    hit_res = multi.AssessmentRequest.for_session(
        session, bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values
    ).evaluate(Event())
    assert hit_res.blocked is True
    c_r41, c_r42 = hit_res.clearances
    assert c_r41.site_fdi == 41 and c_r41.canal_mm is not None and c_r41.canal_mm < 0.0
    assert "canal_clearance" in c_r41.violations
    assert c_r42.site_fdi == 42 and c_r42.canal_mm is not None and c_r42.canal_mm > 1.0
    assert not c_r42.violations

    # 4. Clinician canal WITHOUT AI mask: safe clinician canal resolves canal_unknown; colliding blocks
    bundle_no_ai, ctx_no_ai, rows_no_ai, values_no_ai = _multi_implant_fixture(ai_canal=False, upper=False)
    safe_canal = build_canal_draft([(-20.0, -6.0, 9.0), (20.0, -6.0, 9.0)], 1.0, input_frame="CBCT_LPS")
    session_no_ai = NS(real_inputs={CLINICIAN_CANAL_INPUT: lambda: safe_canal.path})
    safe_res = multi.AssessmentRequest.for_session(
        session_no_ai, bundle_no_ai, ctx_no_ai, rows_no_ai, multi.simulation_catalog(), np.eye(4), values_no_ai
    ).evaluate(Event())
    for c in safe_res.clearances:
        assert c.canal_mm == pytest.approx(2.8, abs=1e-5)  # 6 - 2 - 1 - 0.2 = 2.8 mm
        assert not c.violations


def test_v254_multi_implant_fails_closed_when_clinician_canal_invalid_or_faulty():
    bundle, ctx, rows, values = _multi_implant_fixture(ai_canal=True, upper=False)

    # Case A: Step-3 canal panel returns geometric error string (e.g., < 2 points / out of FOV)
    session_err = NS(real_inputs={CLINICIAN_CANAL_INPUT: lambda: "Cần ít nhất hai điểm điều khiển."})
    res_err = multi.AssessmentRequest.for_session(
        session_err, bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values
    ).evaluate(Event())
    assert res_err.blocked is True
    assert all(c.canal_mm is None and "canal_unknown" in c.violations for c in res_err.clearances)
    assert "ống UNKNOWN" in multi.describe(res_err)

    # Case B: Step-3 provider raises MRML read exception -> must NOT fall back to AI mask PASS!
    def _boom():
        raise RuntimeError("MRML node detached")

    session_fault = NS(real_inputs={CLINICIAN_CANAL_INPUT: _boom})
    res_fault = multi.AssessmentRequest.for_session(
        session_fault, bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values
    ).evaluate(Event())
    assert res_fault.blocked is True
    assert all(c.canal_mm is None and "canal_unknown" in c.violations for c in res_fault.clearances)

    # Case C: Panel holds unresolved _sync_error on provider.__self__ -> fail closed
    class _BrokenPanel:
        _sync_error = "không đồng bộ được mốc ống thần kinh"

        def clinician_canal(self):
            return None

    session_sync = NS(real_inputs={CLINICIAN_CANAL_INPUT: _BrokenPanel().clinician_canal})
    res_sync = multi.AssessmentRequest.for_session(
        session_sync, bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values
    ).evaluate(Event())
    assert res_sync.blocked is True
    assert all(c.canal_mm is None and "canal_unknown" in c.violations for c in res_sync.clearances)

    # Case D: Non-CanalPath object passed directly -> fail closed
    bad_req = replace(
        multi.AssessmentRequest.for_session(
            NS(real_inputs={}), bundle, ctx, rows, multi.simulation_catalog(), np.eye(4), values
        ),
        clinician_canal="not-a-canal-path",
    )
    res_bad = bad_req.evaluate(Event())
    assert res_bad.blocked is True
    assert all(c.canal_mm is None and "canal_unknown" in c.violations for c in res_bad.clearances)


def test_v254_bridge_waxup_and_panel_invalidation_when_canal_moves():
    # 1. With confirmed bridge WaxUp, colliding clinician canal still flips result.blocked to True
    bundle, ctx, rows, values = _multi_implant_fixture(ai_canal=True, upper=False, step_mm=14.0)
    a, b = rows
    rows_span = (a, replace(b, fdi=43))
    centers = np.array([[-7.0, 0.0, 0.0], [0.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    wax = multi.WaxUp(
        centers,
        centers[::2],
        box((-12, -5, 4), (12, 5, 5)),
        box((-12, -5, -5), (12, 5, -4)),
        (),
        True,
    )
    hit_canal = build_canal_draft([(-20.0, -2.2, 9.0), (20.0, -2.2, 9.0)], 1.0, input_frame="CBCT_LPS")
    session = NS(real_inputs={CLINICIAN_CANAL_INPUT: lambda: hit_canal.path})
    req = multi.AssessmentRequest.for_session(
        session, bundle, ctx, rows_span, multi.simulation_catalog(), np.eye(4), dict(values, height=5.0), wax
    )
    out = req.evaluate(Event())
    assert out.bridge is not None and out.path.compatible is True
    assert out.blocked is True
    assert all("canal_clearance" in c.violations for c in out.clearances)

    # 2. Maxilla ignores mandibular canal provider
    assert multi.resolve_clinician_canal("maxilla", session=session, ctx=ctx) == (None, None)

    # 3. MultiImplantPanel._finish invalidates stale worker result if live Step-3 canal changed mid-job
    c1 = build_canal_draft([(-20.0, -8.0, 9.0), (20.0, -8.0, 9.0)], 1.0, input_frame="CBCT_LPS").path
    c2 = build_canal_draft([(-20.0, -2.0, 9.0), (20.0, -2.0, 9.0)], 1.0, input_frame="CBCT_LPS").path
    current_canal = [c1]
    panel = MultiImplantPanel.__new__(MultiImplantPanel)
    panel._disposed = False
    panel.bundle = NS(pathway="mandible")
    panel.mode = "demo"
    gate = NS(is_intake_blocked=False)
    pose = rows[0].pose
    panel.primary_pose = pose
    panel.editor = NS(gate=gate, current_pose=pose, ctx=ctx, edit_blocker=lambda: None)
    panel.owner = NS(editor=panel.editor, multi_box=NS(collapsed=False))
    panel.session = NS(
        demo_bundle=panel.bundle,
        current_step=7,
        gate=gate,
        workflow_mode="demo",
        layers=NS(mode="clinician"),
        real_inputs={CLINICIAN_CANAL_INPUT: lambda: current_canal[0]},
    )
    panel._submitted_canal = (c1, None)
    events = []
    panel.invalidate = lambda: events.append("invalidate")
    panel._publish = lambda: events.append("publish")

    # Canal moved while background worker ran -> must invalidate, NOT publish!
    current_canal[0] = c2
    panel._finish()
    assert events == ["invalidate"]

    # When canal matches submission -> publishes normally
    events.clear()
    panel._submitted_canal = (c2, None)
    panel._finish()
    assert events == ["publish"]


# =============================================================================
# AUDIT-V260 Regressions: P1-A, P1-B, P1-C, and Bonus P2 (review + gate)
# =============================================================================


@pytest.mark.parametrize("case_kind,mode", [(CLINIC_DATA_KIND, "demo"), (REAL_DATA_KIND, "audit")])
@pytest.mark.parametrize("tamper", ["shifted_axis", "diameter", "length"])
def test_audit_p1a_manual_axis_mismatch_with_approved_pose_blocked(
    case_kind, mode, tamper, tmp_path, monkeypatch
):
    from unittest.mock import patch
    from scripts.slicer_v250_canal_consistency_check import _approved
    from ImplantVNLib.logic import real_plan, real_unlock
    from ImplantVNLib.logic.implant_edit import evaluate_pose
    from ImplantVNLib.ui import guide_export_panel as ui
    from tests.test_mesh_offset import box as mesh_box

    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))

    s = ShellSession(pathway="mandible", workflow_mode=mode)
    s.load_real_bundle(_synthetic_real_bundle("lower", data_kind=case_kind))
    s._approved = _approved()
    s.set_real_implant_seed((15.0, 24.0, 30.0), (0.0, 0.0, -1.0), 4.0, 10.0, DOCTOR)
    s.real_decision_pose = s.current_real_pose()
    canal_path = build_canal_draft(
        [(24.0, y, 25.0) for y in (12.0, 24.0, 36.0)], 1.0, input_frame="CBCT_LPS"
    ).path
    s.real_inputs.update({CLINICIAN_CANAL_INPUT: lambda: canal_path, "canal_points": lambda: 3})
    for step_idx in range(1, 10):
        s.gate.approve_step(step_idx, DOCTOR)

    if tamper == "shifted_axis":
        manual_axis = np.array([[24.0, 24.0, 30.0], [24.0, 24.0, 20.0]])  # 9 mm shifted -> collides with canal!
        manual_diam = 4.0
    elif tamper == "diameter":
        manual_axis = np.array([[15.0, 24.0, 30.0], [15.0, 24.0, 20.0]])
        manual_diam = 5.0
    else:
        manual_axis = np.array([[15.0, 24.0, 30.0], [15.0, 24.0, 18.0]])  # length 12 != 10
        manual_diam = 4.0

    rim = np.array([[16.0, 16.0, 32.0], [32.0, 16.0, 32.0], [32.0, 32.0, 32.0], [16.0, 32.0, 32.0]])
    v, f = mesh_box((11.0, 11.0, 4.0))
    v = v + np.array([24.0, 24.0, 28.0])
    params = dict(
        implant_diameter=manual_diam, channel=2.0, outer=11.0, height=7.0, offset=2.4,
        seat=3.6, shoulder=4.0, undercut=0.5, eps=0.05, spacing=0.23,
    )

    with patch.object(real_unlock, "price_list_status", return_value=(None, "")):
        panel = _guide_panel_for(s, tmp_path, manual=True)
        panel.fields = {k: (NS(text=str(val)), k) for k, val in params.items()}
        points_fn = lambda _node, minimum=3: manual_axis if minimum == 2 else rim
        with patch.object(ui, "points_from_markups_node", points_fn), patch.object(
            ui, "mesh_from_model_node", return_value=(v, f)
        ):
            ctx, pose_a, rep_a = real_plan.evaluate_current(s)
            plan_b = panel._implant_plan()
            pose_b = EditPose.from_pose(plan_b)
            assert not pose_a.same_as(pose_b) and rep_a.verdict == "PASS"
            if tamper == "shifted_axis":
                rep_b = evaluate_pose(ctx, pose_b)
                assert rep_b.verdict == "FAIL" and rep_b.metrics["collision_canal"] is True

            # Direct require_export(plan=...) rejects mismatched CAD plan
            with pytest.raises(WorkflowGateError):
                require_export(s, DOCTOR, plan=plan_b)
            # Approved plan A passes
            require_export(s, DOCTOR, plan=pose_a.to_plan())

            # _on_export MUST refuse mismatched manual plan B before calling step.export or writing STL
            with pytest.raises(WorkflowGateError):
                panel._on_export()
            panel.step.export.assert_not_called()
            assert "BLOCKED" in panel.status.setText.call_args.args[0]
            assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("jaw", ["lower", "upper"])
def test_audit_p1b_clinic_unapproved_preview_never_writes_stl_or_metadata(jaw, tmp_path, monkeypatch):
    from concurrent.futures import Future
    from ImplantVNLib.logic import prosthetic_step

    monkeypatch.setitem(sys.modules, "qt", NS())
    monkeypatch.setitem(sys.modules, "vtk", NS(vtkMatrix4x4=lambda: NS(GetElement=lambda i, j: float(i == j))))

    # 1. Clinic case in demo_mode=True with 0 approvals -> preview MUST fail closed, 0 disk writes
    s_clinic = ShellSession(workflow_mode="demo")
    s_clinic.load_real_bundle(_synthetic_real_bundle(jaw, data_kind=CLINIC_DATA_KIND))
    pose = EditPose((24.0, 24.0, 24.0), (0.0, 0.0, -1.0 if jaw == "lower" else 1.0), 4.0, 10.0)
    s_clinic.draft_implant_pose = pose
    s_clinic.set_real_implant_seed(pose.platform_lps, pose.axis_lps, pose.diameter_mm, pose.length_mm, DOCTOR)

    panel = _guide_panel_for(s_clinic, tmp_path, manual=False)
    panel._executor = Mock()
    panel._run_preview = Mock()
    panel._registered_mesh = lambda: (np.zeros((3, 3)), np.zeros((1, 3), dtype=int))
    panel.refresh()

    assert panel._preview_key() is None
    panel.preview_button.setVisible.assert_called_with(False)
    panel.preview_button.setEnabled.assert_called_with(False)

    with pytest.raises(WorkflowGateError):
        panel._on_preview()
    assert panel._preview_future is None
    assert getattr(panel, "_preview_dir", None) is None
    panel._executor.submit.assert_not_called()
    panel._run_preview.assert_not_called()
    assert "BLOCKED" in panel.status.setText.call_args.args[0]

    # Even if a stale preview future completes on an unapproved clinic case, _finish_preview discards it
    pub = Mock()
    monkeypatch.setattr(prosthetic_step, "publish_mesh", pub)
    panel._preview_inputs = panel._export_key()
    panel._preview_future = Future()
    panel._preview_future.set_result(NS(guide=NS(body=NS(vertices=[], faces=[]))))
    panel._finish_preview()
    pub.assert_not_called()
    assert panel.preview_node is None and panel.last_preview is None

    # 2. Control: REAL_ANONYMIZED_CBCT demo sample STILL allows 1-click preview in demo_mode=True
    s_demo = ShellSession(workflow_mode="demo")
    s_demo.load_real_bundle(_synthetic_real_bundle(jaw, data_kind=REAL_DATA_KIND))
    s_demo.draft_implant_pose = pose
    demo_panel = _guide_panel_for(s_demo, tmp_path, manual=False)
    demo_panel._executor = Mock()
    demo_panel._executor.submit.return_value = Future()
    demo_panel._registered_mesh = lambda: (np.zeros((3, 3)), np.zeros((1, 3), dtype=int))
    demo_panel.refresh()

    assert demo_panel._preview_key() is not None
    demo_panel.preview_button.setVisible.assert_called_with(True)
    demo_panel.preview_button.setEnabled.assert_called_with(True)
    demo_panel._on_preview()
    demo_panel._executor.submit.assert_called_once()
    demo_panel._clear_preview()


def test_audit_p1c_canal_panel_startup_error_fails_closed_in_single_and_multi_implant(monkeypatch):
    from ImplantVNLib.logic.canal_step import CanalStepError
    from ImplantVNLib.logic.implant_edit import (
        clinician_canal_for,
        edit_context_for_session,
        evaluate_pose,
        sync_clinician_canal_checked,
    )
    from ImplantVNLib.ui import canal_panel as cp

    bundle, ctx, rows, values = _multi_implant_fixture(ai_canal=True, upper=False, step_mm=14.0)
    a, b = rows
    rows_span = (a, replace(b, fdi=43))
    centers = np.array([[-7.0, 0.0, 0.0], [0.0, 0.0, 0.0], [7.0, 0.0, 0.0]])
    wax = multi.WaxUp(
        centers,
        centers[::2],
        box((-12, -5, 4), (12, 5, 5)),
        box((-12, -5, -5), (12, 5, -4)),
        (),
        True,
    )

    session = ShellSession(pathway="mandible", workflow_mode="demo")
    session.demo_bundle = bundle
    session.current_step = 3
    vol_node = NS(GetScene=lambda: object())

    # Construct a minimal CanalPanel instance without Qt runtime and bind its real clinician_canal method
    panel = object.__new__(cp.CanalPanel)
    panel.session = session
    panel._actor_provider = lambda: DOCTOR
    panel._on_change = None
    panel.widget = None
    panel._bundle = bundle
    panel._volume = vol_node
    panel._scene = None
    panel._startup_error = ""
    panel._sync_error = None
    panel._measurement_error = None
    panel.clearance_mm = None
    panel._radius = NS(value=1.5)
    panel._place = NS(
        currentNodeActive=False,
        setCurrentNodeActive=Mock(),
        setCurrentNode=Mock(),
        setPlaceModePersistency=Mock(),
        setPlaceModeEnabled=Mock(),
    )
    panel._draw = NS(blockSignals=Mock(), setChecked=Mock(), setText=Mock())
    panel._status = NS(setText=Mock())
    panel._timer = NS(pending=False, stop=Mock(), flush=Mock())
    panel.refresh = Mock()
    session.real_inputs[CLINICIAN_CANAL_INPUT] = panel.clinician_canal

    # 1. Trigger SlicerCanalScene failure inside _toggle_placement(True)
    def _fail_scene(*_args, **_kwargs):
        raise CanalStepError("MRML failed")

    monkeypatch.setattr(cp, "SlicerCanalScene", _fail_scene)
    panel._toggle_placement(True)

    assert panel._scene is None
    assert panel._startup_error == "MRML failed"
    raw_val = panel.clinician_canal()
    assert isinstance(raw_val, str) and "MRML failed" in raw_val

    # Shared V2-50 resolver + checked sync report fault=True (fail-closed)
    path, err = clinician_canal_for(session)
    assert path is None and err is not None and "MRML failed" in err
    _upd, fault = sync_clinician_canal_checked(session)
    assert fault is not None and "MRML failed" in fault

    # V2-54 resolve_clinician_canal + multi-implant implants-only AND bridge WaxUp MUST fail closed!
    m_path, m_err = multi.resolve_clinician_canal("mandible", session=session, ctx=ctx)
    assert m_path is None and m_err is not None and "MRML failed" in m_err

    res_only = multi.AssessmentRequest.for_session(
        session, bundle, ctx, rows_span, multi.simulation_catalog(), np.eye(4), values
    ).evaluate(Event())
    assert res_only.blocked is True
    assert all(c.canal_mm is None and "canal_unknown" in c.violations for c in res_only.clearances)

    res_bridge = multi.AssessmentRequest.for_session(
        session, bundle, ctx, rows_span, multi.simulation_catalog(), np.eye(4), dict(values, height=5.0), wax
    ).evaluate(Event())
    assert res_bridge.bridge is not None and res_bridge.path.compatible is True
    assert res_bridge.blocked is True
    assert all(c.canal_mm is None and "canal_unknown" in c.violations for c in res_bridge.clearances)

    # 2. Recovery when subsequent scene initialization succeeds
    fake_scene = NS(
        draft=None,
        error=None,
        markups=object(),
        point_indices=lambda: (),
        set_visible=Mock(),
        dispose=Mock(),
    )
    monkeypatch.setattr(cp, "SlicerCanalScene", lambda *_a, **_kw: fake_scene)
    panel._toggle_placement(True)
    assert panel._startup_error == ""
    assert panel.clinician_canal() is None
    assert multi.resolve_clinician_canal("mandible", session=session, ctx=ctx) == (None, None)

    # 3. dispose() clears _startup_error so it cannot leak to another case
    panel._scene = None
    panel._startup_error = "stale startup fault"
    panel.dispose()
    assert panel._startup_error == ""
    assert panel.clinician_canal() is None


@pytest.mark.parametrize("invisible", ["\u200d", "\u200b", "\ufeff", "\u2060", " \u200d \u200b ", "\u00ad"])
def test_audit_p2_review_draft_ai_rejects_invisible_unicode_actors(invisible):
    g = ReviewGraph()
    g.add(Artifact("canal", "mask"))
    log_before = list(g.log)
    with pytest.raises(ReviewError):
        g.new_version("canal", by=invisible, state="draft_ai")
    assert g.a["canal"].version == 1
    assert g.log == log_before


def test_audit_p2_workflow_gate_missing_required_artifacts_fail_closed_without_keyerror():
    # Case 1: missing upstream artifact (fdi_site deleted) -> never KeyError, fail closed
    gate = WorkflowGate("mandible")
    gate.approve_step(1, DOCTOR)
    gate.approve_step(2, DOCTOR)
    del gate.graph.a["fdi_site"]
    log_before = list(gate.graph.log)

    assert gate.can_open_step(3) is False
    assert gate.can_open_step(4) is False
    assert gate.step_status(4).state == "blocked"
    assert gate.can_export_report() is False
    with pytest.raises(WorkflowGateError):
        gate.approve_step(3, DOCTOR)
    with pytest.raises(WorkflowGateError):
        gate.approve_step(4, DOCTOR)
    with pytest.raises(WorkflowGateError):
        gate.approve_step("anatomy_bone", DOCTOR)
    assert gate.graph.log == log_before

    # Case 2: missing step artifact (anatomy_canal deleted on mandible) -> Step 3 cannot silently pass
    gate2 = WorkflowGate("mandible")
    gate2.approve_step(1, DOCTOR)
    gate2.approve_step(2, DOCTOR)
    del gate2.graph.a["anatomy_canal"]
    log2_before = list(gate2.graph.log)

    assert gate2.can_open_step(3) is False
    assert gate2.step_status(3).state == "blocked"
    with pytest.raises(WorkflowGateError):
        gate2.approve_step(3, DOCTOR)
    assert gate2.graph.a["anatomy_bone"].state == "draft_ai"
    assert gate2.graph.a["anatomy_teeth"].state == "draft_ai"
    assert gate2.graph.log == log2_before

