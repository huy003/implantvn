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
    EditContext,
    EditPose,
    PlacementEditError,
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
    is_ai_actor,
)
from ivn import reg, reg_auto, reg_p2v  # noqa: E402
from ivn.bone_quality import CORTICAL_OPTIONS, DEFECT_OPTIONS, TRABECULAR_OPTIONS  # noqa: E402
from ivn.cost import CostError  # noqa: E402
from ivn.decision.model import Constraint  # noqa: E402
from ivn.geom.geometry import LabelMap, Volume  # noqa: E402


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
