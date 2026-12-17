"""V2-161 regression tests closing XA-SLICER-LOGIC1 P0/P1/P2 findings.

Covers all non-V2-113-overlapping Slicer bridge logic modules:
- implant_edit.py (P0-1, P0-2, P1-1)
- workflow_gate.py (P0-2, P2-2)
- shell_logic.py (P0-2, P1-4)
- chairside_export.py (P0-3)
- reg_step.py (P0-4, P1-3, P2-1)
- chairside_flow.py (P2-1)
"""
from __future__ import annotations

import json
import math
import sys
import unicodedata
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_ROOT = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_ROOT) not in sys.path:
    sys.path.insert(0, str(SLICER_ROOT))

from ImplantVNLib.logic import (  # noqa: E402
    chairside_export,
    chairside_flow,
    implant_edit,
    real_plan,
    real_sample,
    reg_step,
    reslice_measure_step,
    shell_logic,
    workflow_gate,
)
from ImplantVNLib.logic.demo_case import ImplantPose, MaskLayer, MeshData  # noqa: E402
from ImplantVNLib.logic.implant_edit import (  # noqa: E402
    FAIL,
    PASS,
    UNKNOWN,
    CheckRow,
    EditContext,
    EditPose,
    PlacementEditError,
    PlacementEditor,
    SafetyReport,
    build_editor_for_session,
    evaluate_pose,
    safety_report_blocker,
)
from ImplantVNLib.logic.real_sample import REAL_DATA_KIND, RealSampleBundle  # noqa: E402
from ImplantVNLib.logic.real_unlock import ApprovedValues  # noqa: E402
from ImplantVNLib.logic.shell_logic import ShellSession  # noqa: E402
from ImplantVNLib.logic.workflow_gate import (  # noqa: E402
    STEPS,
    WorkflowGate,
    WorkflowGateError,
    assert_human_clinician,
    is_ai_actor,
)
from ivn import frames, reg, reg_auto, reg_p2v  # noqa: E402
from ivn.bone_quality import CORTICAL_OPTIONS, DEFECT_OPTIONS, TRABECULAR_OPTIONS  # noqa: E402
from ivn.cost import CostError  # noqa: E402
from ivn.decision.model import Constraint  # noqa: E402
from ivn.geom.geometry import LabelMap, Volume  # noqa: E402
from ivn.report_pdf import ReportPDFError  # noqa: E402


DOCTOR = "BAC-SI-TAI-MAY"


class _EvilStr(str):
    pass


def _approved_values() -> ApprovedValues:
    vals = {
        "measurement.error_budget_mm": 0.5,
        "measurement.min_wall_mm": 1.0,
        "safety.min_implant_nerve_distance_mm": 2.0,
        "safety.min_adjacent_tooth_distance_mm": 1.5,
        "decision.min_bone_wall_effective_mm": 1.0,
        "decision.bone_containment_ratio_min": 0.8,
        "plan_tolerance.position_mm": 0.5,
        "plan_tolerance.angle_deg": 2.0,
        "registration.min_landmark_pairs": 4.0,
        "registration.max_tre_mm": 1.0,
        "registration.max_rms_mm": 0.5,
    }
    prov = {k: {"approved_by": DOCTOR, "approved_at": "2026-01-01T00:00:00Z"} for k in vals}
    return ApprovedValues(values=vals, provenance=prov, source_path=Path("/tmp/v2_161_unlock.json"))


def _approve_all_steps(session: ShellSession, actor: str = DOCTOR) -> None:
    for spec in STEPS:
        session.gate.approve_step(spec.index, actor)


def _synth_real_bundle(
    out_dir: Path,
    *,
    pathway: str = "mandible",
    with_roots: bool = True,
    with_sinus: bool = False,
    root_collides: bool = True,
    sinus_collides: bool = True,
    bl_dir_lps: tuple[float, float, float] | None = None,
) -> RealSampleBundle:
    out_dir.mkdir(parents=True, exist_ok=True)
    vol = np.full((24, 24, 24), 500.0, dtype=np.float32)
    affine = np.eye(4, dtype=float)
    bone = np.zeros((24, 24, 24), dtype=bool)
    bone[2:21, 4:21, 4:21] = True
    masks: dict[str, np.ndarray] = {"mandible" if pathway == "mandible" else "maxilla_skull": bone}
    if pathway == "mandible":
        canal = np.zeros((24, 24, 24), dtype=bool)
        canal[20:23, 10:14, 10:14] = True
        masks["mandibular_canal"] = canal
    if with_roots:
        roots = np.zeros((24, 24, 24), dtype=bool)
        if root_collides:
            roots[6:11, 10:15, 10:15] = True
        else:
            roots[6:11, 19:21, 19:21] = True
        masks["adjacent_roots"] = roots
    if with_sinus:
        sinus = np.zeros((24, 24, 24), dtype=bool)
        if sinus_collides:
            sinus[9:16, 10:15, 10:15] = True
        else:
            sinus[20:23, 10:15, 10:15] = True
        masks["maxillary_sinus"] = sinus
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int32)
    meta: dict[str, object] = {"spacing_mm": [1.0, 1.0, 1.0], "frame": "CBCT_LPS"}
    if bl_dir_lps is not None:
        meta["bl_dir_lps"] = list(bl_dir_lps)
    return RealSampleBundle(
        case_key="real_lower" if pathway == "mandible" else "real_upper",
        case_id=f"SYNTH-V2161-{pathway.upper()}",
        pathway=pathway,
        data_kind=REAL_DATA_KIND,
        disclaimer_vi="NGHIÊN CỨU — CHƯA DUYỆT",
        volume_data=vol,
        volume_affine_lps=affine,
        meshes=[MeshData(name=f"ios_{pathway}", vertices_lps=v, faces=f)],
        meta=meta,
        locks={},
        masks=masks,
        out_dir=out_dir,
        fdi_suggestion={"fdi": 36 if pathway == "mandible" else 16},
    )


def _synth_phantom_bundle(out_dir: Path) -> SimpleNamespace:
    out_dir.mkdir(parents=True, exist_ok=True)
    vol = np.full((24, 24, 24), 500.0, dtype=np.float32)
    affine = np.eye(4, dtype=float)
    bone = np.zeros((24, 24, 24), dtype=bool)
    bone[2:21, 4:21, 4:21] = True
    canal = np.zeros((24, 24, 24), dtype=bool)
    canal[20:23, 10:14, 10:14] = True
    pdf_path = out_dir / "phantom_report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%%EOF\n")
    pose = ImplantPose(4.0, 8.0, (12.0, 12.0, 4.0), (0.0, 0.0, 1.0), "SYN-4008", "none")
    return SimpleNamespace(
        case_key="phantom_lower",
        case_id="PHANTOM-V2161",
        title_vi="Synthetic Phantom",
        pathway="mandible",
        data_kind="SYNTHETIC_PHANTOM",
        is_real=False,
        out_dir=out_dir,
        pdf_path=pdf_path,
        volume_data=vol,
        volume_affine_lps=affine,
        masks={
            "bone": MaskLayer("bone", bone, affine),
            "mandibular_canal": MaskLayer("mandibular_canal", canal, affine),
        },
        graft_bone=None,
        selected_option_id="opt-1",
        selected_implant=pose,
        site_fdi=36,
        meta={"spacing_mm": [1.0, 1.0, 1.0], "frame": "CBCT_LPS"},
        decision_config=SimpleNamespace(
            constraints=(Constraint("C-NERVE", "clearance_canal_effective_mm", ">=", 2.0, "test"),)
        ),
        measurement_params={"error_budget_mm": 0.5, "min_wall_mm": 1.0, "bl_dir_lps": (1.0, 0.0, 0.0)},
        disclaimer_vi="PHANTOM SYNTHETIC",
        locks={},
        meshes=[],
    )


def _valid_bone_quality_payload() -> dict[str, object]:
    return {
        "cortical": CORTICAL_OPTIONS[0],
        "trabecular": TRABECULAR_OPTIONS[0],
        "defect": DEFECT_OPTIONS[0],
        "notes": "Qualitative assessment probe",
    }


# ---------------------------------------------------------------------------
# P0-1: Real-case masks, bl_dir_lps & safety_report_blocker
# ---------------------------------------------------------------------------


def test_p0_1_real_context_preserves_roots_sinus_bl_and_blocks_collisions_and_out_of_fov(tmp_path: Path):
    approved = _approved_values()

    # 1. Mandible colliding with adjacent_roots MUST FAIL & block export
    b_mand = _synth_real_bundle(
        tmp_path / "mand", pathway="mandible", with_roots=True, root_collides=True, bl_dir_lps=(1.0, 0.0, 0.0)
    )
    pose = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0)
    ctx_mand = EditContext.from_bundle(b_mand, (), approved, preview_only=False)
    assert "adjacent_roots" in ctx_mand.masks
    assert ctx_mand.bl_dir_lps == (1.0, 0.0, 0.0)
    rep_mand = evaluate_pose(ctx_mand, pose)
    assert rep_mand.metrics["collision_root"] is True
    assert rep_mand.verdict == FAIL
    assert safety_report_blocker(rep_mand, ctx_mand) is not None

    sess_mand = ShellSession(pathway="mandible", workflow_mode="audit")
    sess_mand.demo_bundle = b_mand
    sess_mand.approved_values = lambda: approved
    sess_mand.real_fdi_confirmed = sess_mand.site_fdi = 36
    sess_mand.real_seed = pose.to_plan()
    sess_mand.real_decision_pose = pose
    sess_mand.real_missing = lambda _s: []
    sess_mand.real_inputs["canal_points"] = lambda: np.array([[10.0, 12.0, 21.0], [14.0, 12.0, 21.0]])
    _approve_all_steps(sess_mand)
    with pytest.raises(WorkflowGateError):
        real_plan._require_export(sess_mand, DOCTOR, "XNav nghiên cứu")

    # 2. Maxilla colliding with maxillary_sinus + adjacent_roots MUST block export
    b_max = _synth_real_bundle(
        tmp_path / "max", pathway="maxilla", with_roots=True, with_sinus=True,
        root_collides=True, sinus_collides=True,
    )
    ctx_max = EditContext.from_bundle(b_max, (), approved, preview_only=False)
    assert "adjacent_roots" in ctx_max.masks and "maxillary_sinus" in ctx_max.masks
    rep_max = evaluate_pose(ctx_max, pose)
    assert rep_max.metrics["collision_root"] is True
    assert rep_max.metrics["collision_sinus"] is True
    assert safety_report_blocker(rep_max, ctx_max) is not None

    sess_max = ShellSession(pathway="maxilla", workflow_mode="audit")
    sess_max.demo_bundle = b_max
    sess_max.approved_values = lambda: approved
    sess_max.real_fdi_confirmed = sess_max.site_fdi = 16
    sess_max.real_seed = pose.to_plan()
    sess_max.real_decision_pose = pose
    sess_max.real_missing = lambda _s: []
    _approve_all_steps(sess_max)
    with pytest.raises(WorkflowGateError):
        real_plan._require_export(sess_max, DOCTOR, "XNav nghiên cứu")

    # 3. Maxilla pose completely outside CBCT FOV MUST block export
    pose_oof = EditPose((500.0, 500.0, 500.0), (0.0, 0.0, 1.0), 4.0, 8.0)
    rep_oof = evaluate_pose(ctx_max, pose_oof)
    blk_oof = safety_report_blocker(rep_oof, ctx_max)
    assert blk_oof is not None and "FOV" in blk_oof
    sess_max.real_seed = pose_oof.to_plan()
    sess_max.real_decision_pose = pose_oof
    with pytest.raises(WorkflowGateError):
        real_plan._require_export(sess_max, DOCTOR, "XNav nghiên cứu")

    # 4. Unconstrained direct root/sinus collision MUST still block
    ctx_uncon = EditContext.from_bundle(b_max, (), None, preview_only=False)
    ctx_uncon.error_budget_mm = 0.5
    ctx_uncon.min_wall_mm = 1.0
    rep_uncon = evaluate_pose(ctx_uncon, pose)
    assert rep_uncon.metrics["collision_root"] is True
    assert rep_uncon.metrics["collision_sinus"] is True
    assert safety_report_blocker(rep_uncon, ctx_uncon) is not None

    # 5. Positive control: non-colliding real mandible inside FOV clears safety_report_blocker
    b_safe = _synth_real_bundle(
        tmp_path / "safe", pathway="mandible", with_roots=True, root_collides=False, bl_dir_lps=(1.0, 0.0, 0.0)
    )
    ctx_safe = EditContext.from_bundle(b_safe, (), approved, preview_only=False)
    rep_safe = evaluate_pose(ctx_safe, pose)
    assert rep_safe.verdict == PASS
    assert safety_report_blocker(rep_safe, ctx_safe) is None


# ---------------------------------------------------------------------------
# P0-2: Read-only patient_consultation, intake_blocked, and demo_mode locks
# ---------------------------------------------------------------------------


def test_p0_2_workflow_gate_blocks_mutations_when_intake_blocked_readonly_or_preview():
    g = WorkflowGate()
    g.set_intake_blocked(["DICOM PHI violation"])
    for fn in (
        lambda: g.mark_clinician_edited("bone_quality_form", DOCTOR),
        lambda: g.reject_step("case_intake", DOCTOR),
        lambda: g.mark_ai_regenerated("bone_quality_form"),
        lambda: g.begin_review("case_intake", DOCTOR),
        lambda: g.approve_step(1, DOCTOR),
        lambda: g.record_placement_edit("implant_candidates", DOCTOR),
        lambda: g.record_ai_restore("implant_candidates", DOCTOR),
    ):
        with pytest.raises(WorkflowGateError):
            fn()
    assert g.graph.a["bone_quality_form"].state == "draft_ai"
    assert g.graph.a["bone_quality_form"].version == 1
    assert g.graph.a["case_intake"].state == "draft_ai"

    g2 = WorkflowGate()
    g2.set_read_only_mode(True)
    for fn in (
        lambda: g2.mark_clinician_edited("bone_quality_form", DOCTOR),
        lambda: g2.reject_step("case_intake", DOCTOR),
        lambda: g2.mark_ai_regenerated("bone_quality_form"),
        lambda: g2.record_placement_edit("implant_candidates", DOCTOR),
    ):
        with pytest.raises(WorkflowGateError):
            fn()

    g3 = WorkflowGate()
    g3.set_preview_mode(True)
    for fn in (
        lambda: g3.mark_clinician_edited("bone_quality_form", DOCTOR),
        lambda: g3.reject_step("case_intake", DOCTOR),
        lambda: g3.mark_ai_regenerated("bone_quality_form"),
    ):
        with pytest.raises(WorkflowGateError):
            fn()


def test_p0_2_patient_consultation_intake_blocked_and_demo_mode_cannot_mutate_or_export(tmp_path: Path):
    b_ph = _synth_phantom_bundle(tmp_path / "ph")
    sess = ShellSession(pathway="mandible", workflow_mode="audit")
    sess.demo_bundle = b_ph
    _approve_all_steps(sess)
    sess.switch_mode("patient_consultation")

    # 1. save_assessment blocked in patient_consultation
    rstep = reslice_measure_step.ResliceMeasureStep(sess, None)
    with pytest.raises(WorkflowGateError):
        rstep.save_assessment(_valid_bone_quality_payload(), actor=DOCTOR)
    assert sess.gate.graph.a["approved_plan"].state == "approved"
    assert sess.gate.graph.a["bone_quality_form"].state == "approved"

    # 2. Phantom editor blocked in patient_consultation
    ed = build_editor_for_session(sess, actor_provider=lambda: DOCTOR, delay_ms=0)
    with pytest.raises(PlacementEditError):
        ed.set_platform((13.0, 12.0, 4.0))
    assert ed.current_pose.platform_lps == (12.0, 12.0, 4.0)
    assert sess.gate.graph.a["approved_plan"].state == "approved"

    # 3. export_demo_report & export_xnav_research blocked in patient_consultation
    out_ro = tmp_path / "ro_out"
    out_ro.mkdir()
    with pytest.raises(WorkflowGateError):
        sess.export_demo_report(out_ro, DOCTOR)
    with pytest.raises(WorkflowGateError):
        sess.export_xnav_research(out_ro, DOCTOR)
    assert list(out_ro.iterdir()) == []

    # 4. demo_mode + intake_blocked: step_available(5) False, save_assessment & export_draft_report blocked
    b_real = _synth_real_bundle(tmp_path / "real", pathway="mandible")
    sess_demo = ShellSession(pathway="mandible", workflow_mode="demo")
    sess_demo.load_real_bundle(b_real)
    sess_demo.draft_implant_pose = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0)
    sess_demo.gate.set_intake_blocked(["DICOM PHI violation"])
    assert sess_demo.step_available(5) is False
    with pytest.raises((WorkflowGateError, reslice_measure_step.ResliceMeasureError)):
        reslice_measure_step.ResliceMeasureStep(sess_demo, None).save_assessment(
            _valid_bone_quality_payload(), actor=DOCTOR
        )
    draft_blk = tmp_path / "draft_blk"
    draft_blk.mkdir()
    with pytest.raises(WorkflowGateError):
        sess_demo.export_draft_report(draft_blk)
    assert list(draft_blk.iterdir()) == []

    # 5. demo_mode without intake block: save_assessment blocked, non-preview editor blocked, F06 draft PDF blocked
    sess_demo.gate.clear_intake_blocked()
    with pytest.raises(WorkflowGateError):
        reslice_measure_step.ResliceMeasureStep(sess_demo, None).save_assessment(
            _valid_bone_quality_payload(), actor=DOCTOR
        )
    sess_demo.set_real_implant_seed((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0, DOCTOR)
    ed_demo = build_editor_for_session(sess_demo, actor_provider=lambda: DOCTOR, delay_ms=0)
    with pytest.raises(PlacementEditError):
        ed_demo.set_platform((13.0, 12.0, 4.0))
    assert sess_demo.gate.graph.a["implant_candidates"].state == "draft_ai"

    # F06 density claim inside pose.catalog_ref MUST be blocked by _render_draft_pdf
    sess_f06 = ShellSession(pathway="mandible", workflow_mode="demo")
    sess_f06.load_real_bundle(b_real)
    sess_f06.draft_implant_pose = EditPose(
        (12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0, catalog_ref="CAT-850 HU Misch D2"
    )
    f06_dir = tmp_path / "draft_f06"
    f06_dir.mkdir()
    with pytest.raises(WorkflowGateError, match="F06"):
        sess_f06.export_draft_report(f06_dir)
    assert list(f06_dir.iterdir()) == []

    # export_draft_report in patient_consultation mode MUST be blocked
    sess_dro = ShellSession(pathway="mandible", workflow_mode="demo")
    sess_dro.load_real_bundle(b_real)
    _approve_all_steps(sess_dro)
    sess_dro.switch_mode("patient_consultation")
    sess_dro.draft_implant_pose = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0)
    with pytest.raises(WorkflowGateError):
        sess_dro.export_draft_report(f06_dir)
    assert list(f06_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# P0-3: chairside_export implant_kind & demo AI-actor checks
# ---------------------------------------------------------------------------


def test_p0_3_chairside_export_requires_implant_kind_and_rejects_ai_actor_in_demo(tmp_path: Path):
    b_mand = _synth_real_bundle(tmp_path / "mand", pathway="mandible")
    pose_std = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0, implant_kind="standard")

    sess_audit = ShellSession(pathway="mandible", workflow_mode="audit")
    sess_audit.demo_bundle = b_mand
    sess_audit.real_seed = pose_std.to_plan("standard")
    sess_audit.real_decision_pose = pose_std

    plan_missing_kind = SimpleNamespace(
        platform_lps=pose_std.platform_lps,
        axis_lps=pose_std.axis_lps,
        diameter_mm=pose_std.diameter_mm,
        length_mm=pose_std.length_mm,
        catalog_ref=pose_std.catalog_ref,
        graft_type="none",
    )
    with pytest.raises(WorkflowGateError):
        chairside_export.require_plan_matches_approved(sess_audit, plan_missing_kind)

    plan_none_kind = SimpleNamespace(**vars(plan_missing_kind), implant_kind=None)
    with pytest.raises(WorkflowGateError):
        chairside_export.require_plan_matches_approved(sess_audit, plan_none_kind)

    # Matching explicit implant_kind passes cleanly
    chairside_export.require_plan_matches_approved(sess_audit, pose_std.to_plan("standard"))

    # Demo mode require_export MUST still reject AI actors
    sess_demo = ShellSession(pathway="mandible", workflow_mode="demo")
    sess_demo.demo_bundle = b_mand
    sess_demo.real_seed = pose_std.to_plan("standard")
    for bad_actor in ("claude", "a.i.", "c\u0301laude", "o1-preview", ""):
        with pytest.raises(WorkflowGateError):
            chairside_export.require_export(sess_demo, bad_actor)
    chairside_export.require_export(sess_demo, DOCTOR)


# ---------------------------------------------------------------------------
# P0-4: Hardened dual_scan_diagnostics & p2v_diagnostics (ivn.phi_f06_guard)
# ---------------------------------------------------------------------------


def test_p0_4_dual_scan_and_p2v_diagnostics_block_phi_f06_forgery_and_overflow():
    dent = np.array([
        [0.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [5.0, 18.0, 0.0],
        [12.0, 7.0, 11.0],
        [25.0, 14.0, 4.0],
    ], dtype=np.float64)
    good_prop = reg_auto.register_dual_scan_markers(dent, dent)
    assert good_prop.status == reg_auto.STATUS_ESTIMATED
    good_diag = reg_step.dual_scan_diagnostics(good_prop)
    assert good_diag["status"] == "ESTIMATED"
    assert json.dumps(good_diag, allow_nan=False)

    # Forged PHI / F06 / EvilStr / missing transform / bad indices / rms > max / overflow
    bad_proposals = [
        replace(good_prop, method="PatientName=Nguyen_Van_A /Users/dr/cbct.dcm 850 HU Misch D2"),
        replace(good_prop, reasons=("DOB: 1990-01-01 phone 0912-345-678 email doc@clinic.vn",)),
        replace(good_prop, metrics={"PatientID_123456789": 1.0}),
        replace(good_prop, metrics={"Misch_D2_HU": 850}),
        replace(good_prop, status=_EvilStr("ESTIMATED")),
        replace(good_prop, frame=_EvilStr("CBCT_LPS")),
        replace(good_prop, review_status=_EvilStr("draft_ai")),
        replace(good_prop, transform_denture_to_cbct=None),
        replace(good_prop, matched_cbct_indices=(0,), matched_denture_indices=(0, 1, -5)),
        replace(good_prop, matched_cbct_indices=(0, 1, 1, 2, 3), matched_denture_indices=(0, 1, 2, 3, 4)),
        replace(good_prop, rms_mm=5.0, max_error_mm=1.0),
        replace(good_prop, rms_mm=10**400),
        replace(good_prop, status=reg_auto.STATUS_UNKNOWN, transform_denture_to_cbct=np.eye(4)),
    ]
    for bad in bad_proposals:
        with pytest.raises(reg.RegistrationError) as exc_info:
            reg_step.dual_scan_diagnostics(bad)
        msg = str(exc_info.value)
        assert "Nguyen_Van_A" not in msg and "0912-345-678" not in msg and "123456789" not in msg

    # p2v_diagnostics: valid PointToVolumeResult passes, forged objects fail closed
    good_p2v = reg_p2v.PointToVolumeResult(
        np.eye(4), 0.15, 0.92, 0.3, np.eye(6), np.zeros(3), 0.5, 5, 0.85,
        observability_ratio=0.5, metal_artifact_fraction=0.1, robust_weight_mode="huber",
    )
    p2v_out = reg_step.p2v_diagnostics(good_p2v)
    assert p2v_out["requires_doctor_confirmation"] is True
    assert json.dumps(p2v_out, allow_nan=False)

    forged_ns = SimpleNamespace(
        status="PatientName=Nguyen_Van_A /Users/dr/cbct.dcm 850 HU",
        frame="RAS PatientID=999999999",
        requires_doctor_confirmation=False,
        observability_ratio=0.5,
        metal_artifact_fraction=0.1,
        robust_weight_mode="huber",
        rms_mm=-5.0,
        inlier_fraction=True,
        spread_ratio=False,
        iterations=-3,
        heldout_tre_mm=-1.0,
        normal_agreement_fraction=2.5,
        T_lps_from_ios=np.eye(4),
    )
    with pytest.raises(reg.RegistrationError):
        reg_step.p2v_diagnostics(forged_ns)  # type: ignore[arg-type]

    def _tamper_p2v(field: str, val: object) -> reg_p2v.PointToVolumeResult:
        obj = reg_p2v.PointToVolumeResult(
            np.eye(4), 0.15, 0.92, 0.3, np.eye(6), np.zeros(3), 0.5, 5, 0.85,
            observability_ratio=0.5, metal_artifact_fraction=0.1, robust_weight_mode="huber",
        )
        object.__setattr__(obj, field, val)
        return obj

    for field, bad_val in (
        ("status", "PatientName=Nguyen_Van_A"),
        ("frame", "RAS"),
        ("requires_doctor_confirmation", False),
        ("rms_mm", -0.1),
        ("rms_mm", 10**400),
        ("inlier_fraction", True),
        ("inlier_fraction", 1.5),
        ("spread_ratio", False),
        ("spread_ratio", -1.0),
        ("iterations", -1),
        ("iterations", True),
        ("heldout_tre_mm", -0.1),
        ("normal_agreement_fraction", 2.5),
        ("T_lps_from_ios", 2.0 * np.eye(4)),
    ):
        with pytest.raises(reg.RegistrationError):
            reg_step.p2v_diagnostics(_tamper_p2v(field, bad_val))


# ---------------------------------------------------------------------------
# P1-1: SE(3)-invariant analytic FOV check & no upward wall rounding
# ---------------------------------------------------------------------------


def test_p1_1_analytic_fov_is_se3_invariant_and_wall_not_rounded_up():
    bone = np.ones((21, 21, 21), dtype=bool)
    aff0 = np.eye(4, dtype=float)
    vol0 = Volume(data=np.zeros((21, 21, 21), dtype=np.float32), affine=aff0, spacing=(1.0, 1.0, 1.0), series_uid="f0")
    ctx0 = EditContext(
        volume=vol0, masks={"bone": LabelMap(bone, aff0)}, graft_bone=None, constraints=(),
        pathway="mandible", error_budget_mm=0.0, min_wall_mm=1.0, bl_dir_lps=(0.0, 1.0, 0.0),
    )
    pose0 = EditPose((18.0001, 10.0, 5.0), (0.0, 0.0, 1.0), 4.0, 10.0)
    rep0 = evaluate_pose(ctx0, pose0)
    assert rep0.metrics["bone_containment_ratio"] is None

    # Exact +90 deg Z-rotation AND 45 deg Y-rotation + 1000 mm translation MUST give identical out-of-FOV result
    R_90z = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    c45 = math.sqrt(0.5)
    R_45y = np.array([[c45, 0.0, c45], [0.0, 1.0, 0.0], [-c45, 0.0, c45]], dtype=float)
    for R, t in ((R_90z, np.zeros(3)), (R_45y, np.array([1000.0, -1000.0, 1000.0]))):
        aff_t = np.eye(4, dtype=float)
        aff_t[:3, :3] = R
        aff_t[:3, 3] = t
        vol_t = Volume(data=np.zeros((21, 21, 21), dtype=np.float32), affine=aff_t, spacing=(1.0, 1.0, 1.0), series_uid="ft")
        ctx_t = EditContext(
            volume=vol_t, masks={"bone": LabelMap(bone, aff_t)}, graft_bone=None, constraints=(),
            pathway="mandible", error_budget_mm=0.0, min_wall_mm=1.0,
            bl_dir_lps=tuple((R @ np.array([0.0, 1.0, 0.0])).tolist()),
        )
        pose_t = EditPose(
            tuple((R @ np.array(pose0.platform_lps) + t).tolist()),
            tuple((R @ np.array(pose0.axis_lps)).tolist()),
            4.0, 10.0,
        )
        rep_t = evaluate_pose(ctx_t, pose_t)
        assert rep_t.metrics["bone_containment_ratio"] is None

    # Upward rounding regression: true wall 0.9996 mm < 1.0 mm MUST FAIL (never round up to 1.0 PASS)
    bone_w = np.zeros((21, 21, 21), dtype=bool)
    bone_w[2:19, 7:14, 7:14] = True
    ctx_w = EditContext(
        volume=vol0,
        masks={"bone": LabelMap(bone_w, aff0)},
        graft_bone=None,
        constraints=(Constraint("C-WALL", "min_bone_wall_effective_mm", ">=", 1.0, "test"),),
        pathway="mandible",
        error_budget_mm=0.0,
        min_wall_mm=1.0,
        bl_dir_lps=(1.0, 0.0, 0.0),
    )
    r_probe = evaluate_pose(ctx_w, EditPose((10.0, 10.0, 4.0), (0.0, 0.0, 1.0), 4.0, 10.0))
    buccal_bone = r_probe.metrics["min_bone_wall_mm"] + 2.0
    d_fail = 2.0 * (buccal_bone - 0.9996)
    r_fail = evaluate_pose(ctx_w, EditPose((10.0, 10.0, 4.0), (0.0, 0.0, 1.0), d_fail, 10.0))
    assert r_fail.metrics["min_bone_wall_mm"] < 1.0
    assert r_fail.metrics["min_bone_wall_effective_mm"] == pytest.approx(0.9996, abs=1e-9)
    assert r_fail.verdict == FAIL


# ---------------------------------------------------------------------------
# P1-3: reg_step frame, pathway, and bone-mask shape validation
# ---------------------------------------------------------------------------


def test_p1_3_reg_step_rejects_ras_frame_invalid_pathway_and_mismatched_bone_mask():
    preset = reg_step.load_registration_preset()
    ras_bundle = SimpleNamespace(
        volume_data=np.zeros((10, 10, 10), dtype=np.float32),
        volume_affine_lps=np.eye(4, dtype=float),
        meta={"frame": "RAS", "spacing_mm": [1.0, 1.0, 1.0]},
        pathway="both",
        masks={
            "upper_teeth": np.ones((10, 10, 10), dtype=bool),
            "maxilla_skull": np.ones((2, 2, 2), dtype=bool),
        },
        case_id="SYN-RAS",
    )
    with pytest.raises(reg.RegistrationError):
        reg_step.volume_from_bundle(ras_bundle)

    lps_bundle = SimpleNamespace(**{**vars(ras_bundle), "meta": {"frame": "CBCT_LPS", "spacing_mm": [1.0, 1.0, 1.0]}})
    vol = reg_step.volume_from_bundle(lps_bundle)
    assert vol.provenance == {"frame": "CBCT_LPS"}

    # Invalid / ambiguous pathway ("both" or typo) rejected fail-closed
    with pytest.raises(reg.RegistrationError):
        reg_step.teeth_target_from_bundle(lps_bundle, preset)

    # Valid pathway with mismatched bone mask shape MUST fail closed when exposed_crowns_only=True
    bad_bone_bundle = SimpleNamespace(**{**vars(lps_bundle), "pathway": "maxilla"})
    with pytest.raises(reg.RegistrationError):
        reg_step.teeth_target_from_bundle(bad_bone_bundle, preset, exposed_crowns_only=True)


# ---------------------------------------------------------------------------
# P1-4: Stale guide_export_step reset & cost catalog validation when today=None
# ---------------------------------------------------------------------------


def test_p1_4_shell_resets_guide_export_step_and_validates_cost_catalog_when_today_none(tmp_path: Path):
    class _FakeGuideStep:
        def __init__(self) -> None:
            self.last_result: object = {"stale_guide_for": "old_pose"}
            self.reset_calls = 0

        def reset(self) -> None:
            self.last_result = None
            self.reset_calls += 1

    class _FakeRegPanel:
        def __init__(self) -> None:
            self.cleared = 0

        def clear_scene(self) -> None:
            self.cleared += 1

    b_mand = _synth_real_bundle(tmp_path / "mand", pathway="mandible")
    sess = ShellSession(pathway="mandible", workflow_mode="audit")
    sess.demo_bundle = b_mand
    sess.guide_export_step = _FakeGuideStep()
    sess.registration_panel = _FakeRegPanel()

    sess.set_real_implant_seed((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0, DOCTOR)
    assert sess.guide_export_step.reset_calls == 1
    assert sess.guide_export_step.last_result is None

    sess.guide_export_step.last_result = {"stale_guide_for": "seed_1"}
    sess.close_case()
    assert sess.guide_export_step.reset_calls == 2
    assert sess.guide_export_step.last_result is None
    assert sess.registration_panel.cleared == 1

    # prepare_patient_cost_options MUST validate catalog_raw even when today=None
    sess_cost = ShellSession(pathway="mandible", workflow_mode="audit")
    _approve_all_steps(sess_cost)
    bad_catalog = {"version": "expired", "effective_until": "2020-01-01", "items": []}
    priced_ok = [{"id": "o1", "approved": True, "total_vnd": 10_000_000}]
    with pytest.raises(CostError):
        sess_cost.prepare_patient_cost_options(priced_ok, 20_000_000, catalog_raw=bad_catalog, today=None)


# ---------------------------------------------------------------------------
# P2-1 & P2-2: bool coercions, blank intake block reasons, & expanded AI actors
# ---------------------------------------------------------------------------


def test_p2_1_bool_inputs_rejected_in_manual_transform_and_chairside_flow():
    with pytest.raises(reg.RegistrationError):
        reg_step.manual_transform(np.eye(4), [True, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(reg.RegistrationError):
        reg_step.manual_transform(np.eye(4), [0.0, 0.0, 0.0], [False, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(reg.RegistrationError):
        reg_step.manual_transform(np.eye(4), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, True])
    with pytest.raises(reg.RegistrationError):
        reg_step.manual_transform(np.eye(4, dtype=bool), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    sess = ShellSession()
    with pytest.raises(ValueError):
        chairside_flow.page_state(sess, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        chairside_flow.page_state(sess, 1, tool=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        chairside_flow.next_action_vi(sess, True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        chairside_flow.page_for_step(True)  # type: ignore[arg-type]


def test_p2_2_blank_intake_block_reasons_rejected_and_ai_actors_expanded():
    g = WorkflowGate()
    for bad_reasons in (["", "   "], ["\t\n"]):
        with pytest.raises(WorkflowGateError):
            g.set_intake_blocked(bad_reasons)
    # Empty list explicitly clears block state (used by session_state._decode_gate)
    g.set_intake_blocked(["QC failure"])
    assert g.is_intake_blocked is True
    g.set_intake_blocked([])
    assert g.is_intake_blocked is False

    for ai_name in ("a.i.", "A.I.", "l.l.m.", "c\u0301laude", "ge\u0301mini", "o1-preview", "o3-mini", "o4-mini"):
        assert is_ai_actor(ai_name) is True, ai_name

    # Human Vietnamese & Latin clinician names remain accepted
    for human_name in (
        "BS. Nguyễn Văn Ái",
        "BS. Lê Hoàng Hải",
        "Bác sĩ Trần Đại",
        "Dr. Claudette",
        "Dr. A1",
        "BAC-SI-TAI-MAY",
        "SYNTHETIC-REVIEWER-1",
    ):
        assert is_ai_actor(human_name) is False, human_name


# ---------------------------------------------------------------------------
# AUDIT_V2161.md Mandatory Regression Closures (2 P0 · 3 P1 · 3 P2 · 1 P3)
# ---------------------------------------------------------------------------


def test_audit_v2161_p0_1_maxilla_sinus_unknown_parallel_huge_bl_mandible_air_forged_and_np_bool(tmp_path: Path):
    approved = _approved_values()
    pose = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0)

    # 1. Real maxilla unmeasurable maxillary_sinus (shape mismatch OR shifted affine) MUST block even with gating=False
    b_shape = _synth_real_bundle(
        tmp_path / "max_shape", pathway="maxilla", with_roots=False, with_sinus=False, bl_dir_lps=(1.0, 0.0, 0.0)
    )
    b_shape.masks["maxillary_sinus"] = np.ones((10, 10, 10), dtype=bool)
    ctx_shape = EditContext.from_bundle(b_shape, (), approved, preview_only=False)
    assert "maxillary_sinus" in ctx_shape.masks
    rep_shape = evaluate_pose(ctx_shape, pose)
    assert rep_shape.metrics["collision_sinus"] is None
    assert rep_shape.metrics["clearance_sinus_effective_mm"] is None
    assert rep_shape.row("clearance_sinus_effective_mm").gating is False
    assert safety_report_blocker(rep_shape, ctx_shape) is not None

    sess_max = ShellSession(pathway="maxilla", workflow_mode="audit")
    sess_max.demo_bundle = b_shape
    sess_max.approved_values = lambda: approved
    sess_max.real_fdi_confirmed = sess_max.site_fdi = 16
    sess_max.real_seed = pose.to_plan()
    sess_max.real_decision_pose = pose
    sess_max.real_missing = lambda _s: []
    _approve_all_steps(sess_max)
    with pytest.raises(WorkflowGateError):
        real_plan._require_export(sess_max, DOCTOR, "XNav")

    b_shift = _synth_real_bundle(
        tmp_path / "max_shift", pathway="maxilla", with_roots=False, with_sinus=False, bl_dir_lps=(1.0, 0.0, 0.0)
    )
    shifted_aff = np.eye(4, dtype=float)
    shifted_aff[0, 3] = 5.0
    sinus_arr = np.zeros((24, 24, 24), dtype=bool)
    sinus_arr[20:23, 10:15, 10:15] = True
    b_shift.masks["maxillary_sinus"] = MaskLayer("maxillary_sinus", sinus_arr, shifted_aff)  # type: ignore[assignment]
    ctx_shift = EditContext.from_bundle(b_shift, (), approved, preview_only=False)
    rep_shift = evaluate_pose(ctx_shift, pose)
    assert rep_shift.metrics["collision_sinus"] is None
    assert safety_report_blocker(rep_shift, ctx_shift) is not None
    sess_max.demo_bundle = b_shift
    with pytest.raises(WorkflowGateError):
        real_plan._require_export(sess_max, DOCTOR, "XNav")

    # Unconstrained unmeasurable adjacent_roots (gating=False) MUST also block
    b_bad_root = _synth_real_bundle(tmp_path / "bad_root", pathway="maxilla", with_roots=False, with_sinus=False)
    b_bad_root.masks["adjacent_roots"] = np.ones((8, 8, 8), dtype=bool)
    ctx_bad_root = EditContext.from_bundle(b_bad_root, (), None, preview_only=False)
    ctx_bad_root.error_budget_mm = 0.5
    ctx_bad_root.min_wall_mm = 1.0
    rep_bad_root = evaluate_pose(ctx_bad_root, pose)
    assert rep_bad_root.row("clearance_root_effective_mm").gating is False
    assert safety_report_blocker(rep_bad_root, ctx_bad_root) is not None

    # 2. Directly COLLIDING maxillary_sinus MUST NOT be wiped out by parallel/1e200/bool/10**400 bl_dir_lps (P0-1, P2-1)
    for bad_bl in ((0.0, 0.0, 1.0), (1e200, 0.0, 0.0), (True, 0.0, 0.0), (10**400, 0, 0), (0.0, 0.0, 0.0)):
        b_col = _synth_real_bundle(
            tmp_path / "max_col", pathway="maxilla", with_roots=False, with_sinus=True, sinus_collides=True
        )
        b_col.meta["bl_dir_lps"] = list(bad_bl)
        ctx_col = EditContext.from_bundle(b_col, (), approved, preview_only=False)
        if bad_bl != (0.0, 0.0, 1.0):
            assert ctx_col.bl_dir_lps is None
        rep_col = evaluate_pose(ctx_col, pose)
        assert rep_col.metrics["collision_sinus"] is True
        blk_col = safety_report_blocker(rep_col, ctx_col)
        assert blk_col is not None and "xoang" in blk_col
        sess_max.demo_bundle = b_col
        with pytest.raises(WorkflowGateError):
            real_plan._require_export(sess_max, DOCTOR, "XNav")

    # Non-unit finite bl_dir_lps is unit-normalized (P2-1), and measurable safe maxillary_sinus clears blocker
    b_max_ok = _synth_real_bundle(
        tmp_path / "max_ok", pathway="maxilla", with_roots=True, with_sinus=True,
        root_collides=False, sinus_collides=False, bl_dir_lps=(2.0, 0.0, 0.0),
    )
    ctx_max_ok = EditContext.from_bundle(b_max_ok, (), approved, preview_only=False)
    assert ctx_max_ok.bl_dir_lps == (1.0, 0.0, 0.0)
    rep_max_ok = evaluate_pose(ctx_max_ok, pose)
    assert rep_max_ok.metrics["collision_sinus"] is False
    assert rep_max_ok.metrics["clearance_sinus_effective_mm"] is not None
    assert safety_report_blocker(rep_max_ok, ctx_max_ok) is None

    # 3. Mandible implant floating in air outside bone MUST block export
    b_air = _synth_real_bundle(
        tmp_path / "mand_air", pathway="mandible", with_roots=True, root_collides=False, bl_dir_lps=(1.0, 0.0, 0.0)
    )
    pose_air = EditPose((2.5, 2.5, 4.0), (0.0, 0.0, 1.0), 2.0, 8.0)
    ctx_air = EditContext.from_bundle(b_air, (), approved, preview_only=False)
    rep_air = evaluate_pose(ctx_air, pose_air)
    assert rep_air.metrics["bone_containment_ratio"] == 0.0
    assert rep_air.row("min_bone_wall_effective_mm").status == UNKNOWN
    assert safety_report_blocker(rep_air, ctx_air) is not None

    sess_air = ShellSession(pathway="mandible", workflow_mode="audit")
    sess_air.demo_bundle = b_air
    sess_air.approved_values = lambda: approved
    sess_air.real_fdi_confirmed = sess_air.site_fdi = 36
    sess_air.real_seed = pose_air.to_plan()
    sess_air.real_decision_pose = pose_air
    sess_air.real_missing = lambda _s: []
    sess_air.real_inputs["canal_points"] = lambda: np.array([[10.0, 12.0, 21.0], [14.0, 12.0, 21.0]])
    _approve_all_steps(sess_air)
    with pytest.raises(WorkflowGateError):
        real_plan._require_export(sess_air, DOCTOR, "XNav")

    # 4. Additional fail-open bypass closures: forged PASS, np.bool_(True), NaN/Inf, empty-bone out-of-FOV
    forged_fail_row = SafetyReport(
        rows=(CheckRow("min_bone_wall_effective_mm", "Thành xương", 0.2, FAIL, ">= 1.0", "fail", True),),
        verdict=PASS,
        metrics={"min_bone_wall_effective_mm": 0.2},
        reasons={},
    )
    assert safety_report_blocker(forged_fail_row) is not None

    forged_empty_pass = SafetyReport(rows=(), verdict=PASS, metrics={}, reasons={})
    assert safety_report_blocker(forged_empty_pass) is not None

    ok_row = (CheckRow("min_bone_wall_effective_mm", "Thành xương", 2.0, PASS, ">= 1.0", "", True),)
    for col_key in ("collision_canal", "collision_root", "collision_sinus"):
        rep_np_bool = SafetyReport(
            rows=ok_row,
            verdict=PASS,
            metrics={"min_bone_wall_effective_mm": 2.0, col_key: np.bool_(True)},
            reasons={},
        )
        assert safety_report_blocker(rep_np_bool) is not None

    for bad_num in (float("nan"), float("inf"), float("-inf")):
        rep_nan = SafetyReport(
            rows=ok_row,
            verdict=PASS,
            metrics={"min_bone_wall_effective_mm": 2.0, "clearance_sinus_mm": bad_num},
            reasons={},
        )
        assert safety_report_blocker(rep_nan) is not None

    vol_empty = Volume(
        data=np.zeros((24, 24, 24), dtype=np.float32), affine=np.eye(4), spacing=(1.0, 1.0, 1.0), series_uid="e"
    )
    ctx_empty = EditContext(
        volume=vol_empty,
        masks={"bone": LabelMap(np.zeros((24, 24, 24), dtype=bool), np.eye(4))},
        graft_bone=None,
        constraints=(),
        pathway="maxilla",
        error_budget_mm=0.5,
        min_wall_mm=1.0,
        bl_dir_lps=(1.0, 0.0, 0.0),
    )
    rep_empty_oof = evaluate_pose(ctx_empty, EditPose((500.0, 500.0, 500.0), (0.0, 0.0, 1.0), 4.0, 8.0))
    blk_empty_oof = safety_report_blocker(rep_empty_oof, ctx_empty)
    assert blk_empty_oof is not None and "FOV" in blk_empty_oof

    # P3-1: no undefined Vec3 annotation in implant_edit.py
    src_ie = (SLICER_ROOT / "ImplantVNLib" / "logic" / "implant_edit.py").read_text(encoding="utf-8")
    assert "Vec3" not in src_ie


def test_audit_v2161_p0_2_and_p2_2_reg_step_zero_echo_bool_overflow_and_non_emitted_fields():
    class _FakeBoolArr:
        def __array__(self, dtype=None):
            arr = np.eye(4, dtype=bool)
            return arr if dtype is None else arr.astype(dtype)

    phi_secret = "PatientName=Nguyen_Van_A_0912-345-678_850HU"
    phi_mat = [[1, 0, 0, phi_secret], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    overflow_mat = [[1, 0, 0, 10**400], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    huge_trans_mat = np.eye(4, dtype=np.float64)
    huge_trans_mat[0, 3] = 1e200
    bool_nested = [[i == j for j in range(4)] for i in range(4)]
    bool_mv = memoryview(np.eye(4, dtype=bool))

    dent = np.array([
        [0.0, 0.0, 0.0],
        [20.0, 0.0, 0.0],
        [5.0, 18.0, 0.0],
        [12.0, 7.0, 11.0],
        [25.0, 14.0, 4.0],
    ], dtype=np.float64)
    good_prop = reg_auto.register_dual_scan_markers(dent, dent)

    def _make_p2v(**overrides: object) -> reg_p2v.PointToVolumeResult:
        obj = reg_p2v.PointToVolumeResult(
            np.eye(4), 0.15, 0.92, 0.3, np.eye(6), np.zeros(3), 0.5, 5, 0.85,
            observability_ratio=0.5, metal_artifact_fraction=0.1, robust_weight_mode="huber",
        )
        for k, v in overrides.items():
            object.__setattr__(obj, k, v)
        return obj

    for bad_pose in (phi_mat, overflow_mat, huge_trans_mat, np.eye(4, dtype=bool), bool_nested, _FakeBoolArr(), bool_mv):
        with pytest.raises(reg.RegistrationError) as exc_p2v:
            reg_step.p2v_diagnostics(_make_p2v(T_lps_from_ios=bad_pose))
        for leak in ("PatientName", "Nguyen_Van_A", "0912-345-678", "850HU"):
            assert leak not in str(exc_p2v.value)

        with pytest.raises(reg.RegistrationError) as exc_ds:
            reg_step.dual_scan_diagnostics(replace(good_prop, transform_denture_to_cbct=bad_pose))  # type: ignore[arg-type]
        for leak in ("PatientName", "Nguyen_Van_A", "0912-345-678", "850HU"):
            assert leak not in str(exc_ds.value)

        with pytest.raises(reg.RegistrationError) as exc_bc:
            reg_step.dual_scan_diagnostics(
                replace(good_prop, status=reg_auto.STATUS_UNKNOWN, transform_denture_to_cbct=None, best_candidate=bad_pose)  # type: ignore[arg-type]
            )
        for leak in ("PatientName", "Nguyen_Van_A", "0912-345-678", "850HU"):
            assert leak not in str(exc_bc.value)

    for bad_base in (np.eye(4, dtype=bool), bool_nested, _FakeBoolArr(), bool_mv, overflow_mat):
        with pytest.raises((reg.RegistrationError, frames.FrameError)):
            reg_step.manual_transform(bad_base, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])  # type: ignore[arg-type]

    # P2-2: p2v_diagnostics observability_ratio <= 1.0, information_matrix, and center_lps_mm
    for bad_p2v in (
        _make_p2v(observability_ratio=1e200),
        _make_p2v(observability_ratio=1.05),
        _make_p2v(information_matrix=np.eye(6, dtype=bool)),
        _make_p2v(information_matrix=-np.eye(6)),
        _make_p2v(information_matrix=np.ones((4, 4))),
        _make_p2v(information_matrix=[[phi_secret] * 6] * 6),
        _make_p2v(center_lps_mm=np.array([True, False, False])),
        _make_p2v(center_lps_mm=np.array([1e200, 0.0, 0.0])),
        _make_p2v(center_lps_mm=[phi_secret, 0.0, 0.0]),
    ):
        with pytest.raises(reg.RegistrationError) as exc_nf:
            reg_step.p2v_diagnostics(bad_p2v)
        assert "Nguyen_Van_A" not in str(exc_nf.value)

    # P2-2: dual_scan_diagnostics non-emitted seconds field
    for bad_sec in (
        "not_a_dict",
        {phi_secret: 0.1},
        {"total": True},
        {"total": -0.1},
        {"total": float("nan")},
        {"total": 10**400},
    ):
        with pytest.raises(reg.RegistrationError) as exc_sec:
            reg_step.dual_scan_diagnostics(replace(good_prop, seconds=bad_sec))  # type: ignore[arg-type]
        assert "Nguyen_Van_A" not in str(exc_sec.value)


def test_audit_v2161_p1_1_draft_pdf_str_subclass_non_str_and_phi_key_zero_echo(tmp_path: Path):
    class _LyingF06Str(str):
        def __str__(self) -> str:
            return "850 HU Misch D2"

    class _SneakyF06Obj:
        def __str__(self) -> str:
            return "850 HU Misch D2"

    b_real = _synth_real_bundle(tmp_path / "real", pathway="mandible")
    for bad_ref in (_LyingF06Str("CAT-SAFE"), _LyingF06Str("")):
        sess = ShellSession(pathway="mandible", workflow_mode="demo")
        sess.load_real_bundle(b_real)
        sess.draft_implant_pose = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0, catalog_ref=bad_ref)
        out_dir = tmp_path / f"out_{len(bad_ref)}"
        out_dir.mkdir()
        with pytest.raises(WorkflowGateError):
            sess.export_draft_report(out_dir)
        assert list(out_dir.iterdir()) == []

    sneaky_pdf = tmp_path / "sneaky.pdf"
    with pytest.raises(WorkflowGateError):
        shell_logic._render_draft_pdf(
            [{"title": "T", "notes": [], "items": [{"label": "L", "value": _SneakyF06Obj()}]}],
            "SYNTH-1",
            sneaky_pdf,
        )
    assert not sneaky_pdf.exists()

    # Mixed PHI+F06 dict key MUST fail closed (early ReportPDFError PHI gate or WorkflowGateError) with zero echo
    phi_key_pdf = tmp_path / "phi_key.pdf"
    with pytest.raises((WorkflowGateError, ReportPDFError)) as exc_key:
        shell_logic._render_draft_pdf(
            [{"title": "T", "notes": [], "items": [], "PatientName_Nguyen_Van_A_density": 1}],
            "SYNTH-1",
            phi_key_pdf,
        )
    assert "PatientName" not in str(exc_key.value)
    assert "Nguyen_Van_A" not in str(exc_key.value)
    assert not phi_key_pdf.exists()

    # Pure non-PHI F06 dict key MUST strictly raise WorkflowGateError with zero echo and zero PDFs
    f06_key_pdf = tmp_path / "f06_key.pdf"
    with pytest.raises(WorkflowGateError) as exc_f06_key:
        shell_logic._render_draft_pdf(
            [{"title": "T", "notes": [], "items": [], "Site46_Misch_D2_density": 1}],
            "SYNTH-1",
            f06_key_pdf,
        )
    assert "Site46_Misch_D2_density" not in str(exc_f06_key.value)
    assert "Site46" not in str(exc_f06_key.value)
    assert "Misch_D2" not in str(exc_f06_key.value)
    assert not f06_key_pdf.exists()

    # _reject_phi_in_sections executes BEFORE reject_quantitative_density
    phi_first_pdf = tmp_path / "phi_first.pdf"
    with pytest.raises(ReportPDFError) as exc_phi:
        shell_logic._render_draft_pdf(
            [{"title": "T", "notes": ["0912-345-678"], "items": [], "Misch_D2_density": 1}],
            "SYNTH-1",
            phi_first_pdf,
        )
    assert "0912" not in str(exc_phi.value)
    assert not phi_first_pdf.exists()


def test_audit_v2161_p1_2_combining_diacritic_ai_spoofs_and_lying_str_blocked(tmp_path: Path):
    class _LyingStr(str):
        def __str__(self) -> str:
            return "claude"

    b_mand = _synth_real_bundle(tmp_path / "mand", pathway="mandible")
    pose_std = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0, implant_kind="standard")
    sess_demo = ShellSession(pathway="mandible", workflow_mode="demo")
    sess_demo.demo_bundle = b_mand
    sess_demo.real_seed = pose_std.to_plan("standard")

    ai_spoofs = (
        "c\u0308laude",
        "ch\u0301atgpt",
        "g\u0301pt",
        "l\u0301lm",
        "b\u0301ot",
        "a\u0308i",
        "a\u0301.i\u0308.",
        "o\u03081-preview",
        "deskC\u0308odex6",
        _LyingStr("BAC-SI-TAI-MAY"),
    )
    for spoof in ai_spoofs:
        assert is_ai_actor(spoof) is True, repr(spoof)
        with pytest.raises(WorkflowGateError):
            assert_human_clinician(spoof)
        g = WorkflowGate()
        with pytest.raises(WorkflowGateError):
            g.approve_step(1, spoof)
        assert g.graph.a["case_intake"].state == "draft_ai"
        with pytest.raises(WorkflowGateError):
            chairside_export.require_export(sess_demo, spoof)

    for human_name in (
        "BS. Nguyễn Văn Ái",
        unicodedata.normalize("NFD", "BS. Nguyễn Văn Ái"),
        "BS Nguyễn Thị Ái",
        "BS. Lê Hoàng Hải",
        "Bác sĩ Trần Đại",
        "Dr. Claudette",
        "Dr. A1",
        DOCTOR,
    ):
        assert is_ai_actor(human_name) is False, repr(human_name)
        cleaned = assert_human_clinician(human_name)
        assert type(cleaned) is str and len(cleaned) > 0


def test_audit_v2161_p1_3_and_p2_3_decision_panel_locks_preview_editor_and_bool_steps(tmp_path: Path):
    approved = _approved_values()
    b_real = _synth_real_bundle(
        tmp_path / "real_ro", pathway="mandible", with_roots=True, root_collides=False, bl_dir_lps=(1.0, 0.0, 0.0)
    )
    pose = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0)
    sess = ShellSession(pathway="mandible", workflow_mode="audit")
    sess.load_real_bundle(b_real)
    sess.approved_values = lambda: approved
    sess.real_fdi_confirmed = sess.site_fdi = 36
    sess.real_seed = pose.to_plan()
    sess.real_missing = lambda _s: []
    sess.real_inputs["canal_points"] = lambda: 3
    _approve_all_steps(sess)

    guard_fn = sess._decision_approval_guard(sess.decision_inputs(), (None, None))
    assert guard_fn() is None

    # 1. Read-only patient_consultation MUST refuse bind_demo_decision_panel (no pose mutation, no EKB file)
    sess.switch_mode("patient_consultation")
    assert guard_fn() is not None
    bound_contexts: list[object] = []
    fake_panel = SimpleNamespace(bind_context=bound_contexts.append)
    kb_path = b_real.out_dir / "ekb_real_panel.jsonl"
    assert not kb_path.exists()
    assert sess.real_decision_pose is None
    assert sess.bind_demo_decision_panel(fake_panel, DOCTOR) is False
    assert bound_contexts == []
    assert sess.real_decision_pose is None
    assert not kb_path.exists()

    # 2. demo_mode + intake_blocked on phantom bundle MUST refuse bind_demo_decision_panel
    b_ph = _synth_phantom_bundle(tmp_path / "ph_blk")
    sess_ph_demo = ShellSession(pathway="mandible", workflow_mode="demo")
    sess_ph_demo.load_demo_bundle(b_ph)
    sess_ph_demo.gate.set_intake_blocked(["DICOM PHI violation"])
    assert sess_ph_demo.bind_demo_decision_panel(fake_panel, DOCTOR) is False
    assert bound_contexts == []

    # 3. Direct PlacementEditor(preview_only=False) MUST check gate.is_preview_mode in edit_blocker()
    ctx_ph = EditContext.from_bundle(b_ph)
    gate_prev = WorkflowGate("mandible")
    for idx in range(1, 7):
        gate_prev.approve_step(idx, DOCTOR)
    gate_prev.set_preview_mode(True)
    ed_direct = PlacementEditor(
        ctx_ph,
        gate_prev,
        EditPose.from_pose(b_ph.selected_implant),
        actor_provider=lambda: DOCTOR,
        step_available=lambda _: True,
        delay_ms=0,
        preview_only=False,
    )
    assert ed_direct.edit_blocker() is not None
    with pytest.raises(PlacementEditError):
        ed_direct.set_platform((13.0, 12.0, 4.0))
    assert gate_prev.graph.a["implant_candidates"].version == 1
    assert gate_prev.graph.a["implant_candidates"].state == "draft_ai"

    # 4. P2-3 & AUDIT_V2161R P3-2: bool step indices rejected across step_available, step_lock_reason & step_spec
    for mode in ("audit", "demo"):
        s_bool = ShellSession(workflow_mode=mode)
        for bad_step in (True, False):
            with pytest.raises(WorkflowGateError):
                s_bool.step_available(bad_step)  # type: ignore[arg-type]
            with pytest.raises(WorkflowGateError):
                s_bool.step_lock_reason(bad_step)  # type: ignore[arg-type]
            with pytest.raises(WorkflowGateError):
                s_bool.gate.step_spec(bad_step)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# AUDIT_V2161R.md Mandatory Regression Closures (0 P0 · 1 P1 · 3 P2 · 2 P3)
# ---------------------------------------------------------------------------


def test_audit_v2161r_p1_1_and_p3_2_phantom_export_xnav_research_positive_and_negative_paths(tmp_path: Path):
    from ivn.xnav_case_export import verify_xnav_research_package

    # 1. Positive-path phantom/demo XNav export + full Step 1..9 review-gate sequence (test_demo_scene.py:567-582)
    b_ph = _synth_phantom_bundle(tmp_path / "ph_xnav")
    sess = ShellSession(pathway="mandible", workflow_mode="audit")
    sess.load_demo_bundle(b_ph)
    out_dir = tmp_path / "xnav_out"
    out_dir.mkdir()
    with pytest.raises(WorkflowGateError):
        sess.export_xnav_research(out_dir, "bs_demo")
    for idx in range(1, 9):
        sess.gate.approve_step(idx, "bs_demo")
    with pytest.raises(WorkflowGateError):
        sess.export_xnav_research(out_dir, "bs_demo")
    sess.gate.approve_step(9, "bs_demo")
    with pytest.raises(WorkflowGateError):
        sess.export_xnav_research(out_dir, "ai")
    assert not any(out_dir.iterdir())
    out = sess.export_xnav_research(out_dir, DOCTOR)
    assert out and all(p.is_file() for p in out.values())
    assert all("RESEARCH_ONLY" in p.name for p in out.values())
    pkg_dir = next(iter(out.values())).parent
    verified = verify_xnav_research_package(pkg_dir)
    assert verified["passed"] is True
    assert verified["navident_checked"] is True

    b_ph_nocat = _synth_phantom_bundle(tmp_path / "ph_xnav_nocat")
    b_ph_nocat.selected_implant = replace(b_ph_nocat.selected_implant, catalog_ref=None)
    sess_nocat = ShellSession(pathway="mandible", workflow_mode="audit")
    sess_nocat.load_demo_bundle(b_ph_nocat)
    _approve_all_steps(sess_nocat)
    out_nocat = sess_nocat.export_xnav_research(tmp_path / "xnav_out_nocat", DOCTOR)
    assert out_nocat and all(p.is_file() for p in out_nocat.values())

    # 2. Missing selected_implant or non-plain-str catalog_ref fails closed with XNav-specific WorkflowGateError
    b_no_imp = _synth_phantom_bundle(tmp_path / "ph_no_imp")
    b_no_imp.selected_implant = None
    sess_no_imp = ShellSession(pathway="mandible", workflow_mode="audit")
    sess_no_imp.load_demo_bundle(b_no_imp)
    _approve_all_steps(sess_no_imp)
    empty_dir = tmp_path / "xnav_blocked"
    empty_dir.mkdir()
    with pytest.raises(WorkflowGateError, match="XNav") as exc_missing:
        sess_no_imp.export_xnav_research(empty_dir, DOCTOR)
    assert "PDF nháp" not in str(exc_missing.value)
    assert list(empty_dir.iterdir()) == []

    for bad_cat in (_EvilStr("SYN-4008"), 12345):
        b_bad_cat = _synth_phantom_bundle(tmp_path / f"ph_bad_cat_{type(bad_cat).__name__}")
        b_bad_cat.selected_implant = replace(b_bad_cat.selected_implant, catalog_ref=bad_cat)  # type: ignore[arg-type]
        sess_bad_cat = ShellSession(pathway="mandible", workflow_mode="audit")
        sess_bad_cat.load_demo_bundle(b_bad_cat)
        _approve_all_steps(sess_bad_cat)
        with pytest.raises(WorkflowGateError, match="XNav") as exc_cat:
            sess_bad_cat.export_xnav_research(empty_dir, DOCTOR)
        assert "PDF nháp" not in str(exc_cat.value)
        assert list(empty_dir.iterdir()) == []

    # 3. P3-2: step_lock_reason rejects bool even when real bundle is loaded
    b_real = _synth_real_bundle(tmp_path / "real_bool", pathway="mandible")
    sess_real = ShellSession(pathway="mandible", workflow_mode="audit")
    sess_real.load_real_bundle(b_real)
    for bad_step in (True, False):
        with pytest.raises(WorkflowGateError):
            sess_real.step_lock_reason(bad_step)  # type: ignore[arg-type]


def test_audit_v2161r_p2_1_safety_report_blocker_metric_types_and_clinician_canal_error(tmp_path: Path):
    approved = _approved_values()
    b_max = _synth_real_bundle(
        tmp_path / "max_p21", pathway="maxilla", with_roots=True, with_sinus=True,
        root_collides=False, sinus_collides=False, bl_dir_lps=(1.0, 0.0, 0.0),
    )
    ctx_max = EditContext.from_bundle(b_max, (), approved, preview_only=False)
    ok_row = (CheckRow("min_bone_wall_effective_mm", "Thành xương", 2.0, PASS, ">= 1.0", "", True),)

    # 1. Exact AUDIT_V2161R P2-1 forged metric-type bypasses MUST all block
    base_metrics = {
        "min_bone_wall_effective_mm": 2.0,
        "bone_containment_ratio": 0.95,
        "collision_sinus": False,
        "clearance_sinus_effective_mm": 3.0,
        "collision_root": False,
        "clearance_root_effective_mm": 3.0,
    }
    assert safety_report_blocker(SafetyReport(ok_row, PASS, dict(base_metrics), {}), ctx_max) is None

    for tampered in (
        {"bone_containment_ratio": False, "clearance_sinus_effective_mm": True},
        {"bone_containment_ratio": False},
        {"bone_containment_ratio": np.bool_(True)},
        {"bone_containment_ratio": "0.95"},
        {"bone_containment_ratio": 1.25},
        {"clearance_sinus_effective_mm": True},
        {"clearance_sinus_effective_mm": "safe"},
        {"clearance_root_effective_mm": True},
        {"clearance_root_effective_mm": "safe"},
        {"clearance_canal_effective_mm": True},
        {"clearance_canal_effective_mm": "safe"},
        {"collision_canal": 1},
        {"collision_canal": 0},
        {"collision_canal": "false"},
        {"collision_root": 1},
        {"collision_sinus": 1},
    ):
        forged = SafetyReport(ok_row, PASS, {**base_metrics, **tampered}, {})
        assert safety_report_blocker(forged, ctx_max) is not None, tampered
        assert safety_report_blocker(forged, None) is not None, tampered

    # Bad CheckRow.value type (bool/str on numeric row) also fails closed
    bad_row = (CheckRow("min_bone_wall_effective_mm", "Thành xương", True, PASS, ">= 1.0", "", True),)  # type: ignore[arg-type]
    assert safety_report_blocker(SafetyReport(bad_row, PASS, dict(base_metrics), {}), ctx_max) is not None

    # 2. Unconstrained EditContext with clinician_canal_error & WITHOUT mandibular_canal mask MUST block
    vol = Volume(
        data=np.zeros((24, 24, 24), dtype=np.float32), affine=np.eye(4), spacing=(1.0, 1.0, 1.0), series_uid="c0"
    )
    bone = np.zeros((24, 24, 24), dtype=bool)
    bone[2:21, 4:21, 4:21] = True
    ctx_no_canal_mask = EditContext(
        volume=vol,
        masks={"bone": LabelMap(bone, np.eye(4))},
        graft_bone=None,
        constraints=(),
        pathway="mandible",
        error_budget_mm=0.5,
        min_wall_mm=1.0,
        bl_dir_lps=(1.0, 0.0, 0.0),
        clinician_canal=None,
        clinician_canal_error="< 2 điểm kiểm soát",
    )
    pose = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0)
    rep_err = evaluate_pose(ctx_no_canal_mask, pose)
    blk_err = safety_report_blocker(rep_err, ctx_no_canal_mask)
    assert blk_err is not None and "ống thần kinh" in blk_err

    # Even against a forged PASS report with no canal rows, ctx.clinician_canal_error MUST block
    blk_forged_err = safety_report_blocker(SafetyReport(ok_row, PASS, dict(base_metrics), {}), ctx_no_canal_mask)
    assert blk_forged_err is not None and "ống thần kinh" in blk_forged_err

    # Valid clinician_canal present without mandibular_canal mask STILL requires measured canal metrics
    from ivn.canal import CanalPath

    ctx_with_path = replace(
        ctx_no_canal_mask,
        clinician_canal=CanalPath(
            points=np.array([[8.0, 12.0, 20.0], [16.0, 12.0, 20.0]], dtype=np.float64),
            radii_mm=np.array([1.0, 1.0], dtype=np.float64),
        ),
        clinician_canal_error=None,
    )
    blk_missing_path_metrics = safety_report_blocker(SafetyReport(ok_row, PASS, dict(base_metrics), {}), ctx_with_path)
    assert blk_missing_path_metrics is not None and "ống thần kinh" in blk_missing_path_metrics
    rep_path_ok = evaluate_pose(ctx_with_path, pose)
    assert safety_report_blocker(rep_path_ok, ctx_with_path) is None


def test_audit_v2161r_p2_2_reg_step_object_array_bool_manual_parameters_and_zero_echo():
    obj_bool_vec = np.empty(3, dtype=object)
    obj_bool_vec[:] = [np.array(True), 0.0, 0.0]
    obj_nested_vec = np.empty(3, dtype=object)
    obj_nested_vec[:] = [[False], 0.0, 0.0]
    obj_pose = np.empty((4, 4), dtype=object)
    for r_idx in range(4):
        for c_idx in range(4):
            obj_pose[r_idx, c_idx] = np.array(True) if (r_idx == 0 and c_idx == 0) else float(r_idx == c_idx)

    for bad_vec in (
        obj_bool_vec,
        obj_nested_vec,
        [True, 0.0, 0.0],
        np.array([False, False, True], dtype=bool),
        np.array([False, 0.0, 0.0], dtype=object),
    ):
        with pytest.raises(reg.RegistrationError):
            reg_step.manual_transform(np.eye(4), bad_vec, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])  # type: ignore[arg-type]
        with pytest.raises(reg.RegistrationError):
            reg_step.manual_transform(np.eye(4), [0.0, 0.0, 0.0], bad_vec, [0.0, 0.0, 0.0])  # type: ignore[arg-type]
        with pytest.raises(reg.RegistrationError):
            reg_step.manual_transform(np.eye(4), [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], bad_vec)  # type: ignore[arg-type]
        with pytest.raises(reg.RegistrationError):
            reg_step.manual_parameters(np.eye(4), np.eye(4), bad_vec)  # type: ignore[arg-type]

    with pytest.raises(reg.RegistrationError):
        reg_step.manual_transform(obj_pose, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(reg.RegistrationError):
        reg_step.manual_parameters(obj_pose, np.eye(4), [0.0, 0.0, 0.0])
    with pytest.raises(reg.RegistrationError):
        reg_step.manual_parameters(np.eye(4), obj_pose, [0.0, 0.0, 0.0])

    # Positive control: valid float manual_parameters round-trip still succeeds
    posed = reg_step.manual_transform(np.eye(4), [1.5, -2.0, 0.5], [3.0, -4.0, 5.0], [10.0, 20.0, 30.0])
    params = reg_step.manual_parameters(np.eye(4), posed, [10.0, 20.0, 30.0])
    assert np.allclose(params, [1.5, -2.0, 0.5, 3.0, -4.0, 5.0], atol=1e-9)

    # Zero-echo on volume_from_bundle frame, teeth_target_from_bundle pathway, manual_parameters pivot, and run_step mode
    phi_payload = "PatientName=Nguyen_Van_A_0912-345-678_850HU"
    preset = reg_step.load_registration_preset()
    phi_bundle = SimpleNamespace(
        volume_data=np.zeros((10, 10, 10), dtype=np.float32),
        volume_affine_lps=np.eye(4, dtype=float),
        meta={"frame": phi_payload, "spacing_mm": [1.0, 1.0, 1.0]},
        pathway=phi_payload,
        masks={"upper_teeth": np.ones((10, 10, 10), dtype=bool)},
        case_id="SYN-ZERO-ECHO",
    )
    with pytest.raises(reg.RegistrationError) as exc_vol:
        reg_step.volume_from_bundle(phi_bundle)
    with pytest.raises(reg.RegistrationError) as exc_teeth:
        reg_step.teeth_target_from_bundle(phi_bundle, preset)
    with pytest.raises(reg.RegistrationError) as exc_piv:
        reg_step.manual_parameters(np.eye(4), np.eye(4), [phi_payload, 0.0, 0.0])  # type: ignore[list-item]
    for err_msg in (str(exc_vol.value), str(exc_teeth.value), str(exc_piv.value)):
        for leak in ("PatientName", "Nguyen_Van_A", "0912-345-678", "850HU"):
            assert leak not in err_msg


def test_audit_v2161r_p2_3_and_p3_1_homoglyphs_versioned_ai_and_vietnamese_bot_nan_names(tmp_path: Path):
    b_mand = _synth_real_bundle(tmp_path / "mand_p23", pathway="mandible")
    pose_std = EditPose((12.0, 12.0, 4.0), (0.0, 0.0, 1.0), 4.0, 8.0, implant_kind="standard")
    sess_demo = ShellSession(pathway="mandible", workflow_mode="demo")
    sess_demo.demo_bundle = b_mand
    sess_demo.real_seed = pose_std.to_plan("standard")

    for spoof in (
        "a\u0308i2",
        "a\u0308i4o",
        "deskA\u0308i2",
        "\u0441laude",
        "g\u0440t",
        "\u0430i",
        "\u0430i2",
        "\u0430\u0301i",
        "\u03b1i",
        "\u03aci",
        "\u0430.\u0456.",
        "\u043e1-preview",
        "desk\u0421odex6",
        "\u0431\u043e\u0442",
        "\u0261pt",
        "bo\u0308t",
        "bo\u0308t2",
        "n\u0308an",
        "n\u0301an",
        "bot",
        "nan",
    ):
        assert is_ai_actor(spoof) is True, repr(spoof)
        with pytest.raises(WorkflowGateError):
            assert_human_clinician(spoof)
        with pytest.raises(WorkflowGateError):
            WorkflowGate().approve_step(1, spoof)
        with pytest.raises(WorkflowGateError):
            chairside_export.require_export(sess_demo, spoof)

    for human_name in (
        "BS. Nguyễn Thị Bột",
        unicodedata.normalize("NFD", "BS. Nguyễn Thị Bột"),
        "BS. NGUYỄN THỊ BỘT",
        "BS. Lê Văn Bớt",
        "BS. Trần Văn Nân",
        unicodedata.normalize("NFD", "BS. Trần Văn Nân"),
        "BS. TRẦN VĂN NÂN",
        "BS. Trần Văn Năn",
        "BS. Nguyễn Thị Nhàn",
        "BS_Bột_02",
        "BS. Nguyễn Văn Ái",
    ):
        assert is_ai_actor(human_name) is False, repr(human_name)
        cleaned = assert_human_clinician(human_name)
        assert type(cleaned) is str and len(cleaned) > 0


# ---------------------------------------------------------------------------
# Real demo bundle regression control (real_lower / real_upper)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_v2_161_real_demo_bundle_controls(case_key: str):
    if not real_sample.real_samples_available():
        pytest.skip("Real demo bundles unavailable in environment")
    bundle = real_sample.get_real_bundle(case_key)
    vol = reg_step.volume_from_bundle(bundle)
    assert vol.provenance == {"frame": "CBCT_LPS"}
    ctx = EditContext.from_bundle(bundle, (), None, preview_only=False)
    assert "bone" in ctx.masks
    pts, _nrm, _info = reg_step.teeth_target_from_bundle(bundle, reg_step.load_registration_preset())
    assert len(pts) > 1000
