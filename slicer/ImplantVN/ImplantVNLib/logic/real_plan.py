"""Ca THẬT, Bước 7–9 (A11-14): kế hoạch = vị trí implant do bác sĩ đặt (mốc L8) + số đo + ràng buộc ĐÃ DUYỆT.

Thuần Python. Không có đề xuất AI cho ca thật: ứng viên duy nhất là pose bác sĩ đặt/chỉnh; mọi số không tính
được là UNKNOWN; mọi báo cáo ghi nguồn duyệt của từng ngưỡng và nhãn ESTIMATED (mask AI nháp, đo bằng ivn.*).
"""
from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .implant_edit import EditContext, EditPose, evaluate_pose, load_catalog_for_bundle
from .real_unlock import PROVENANCE_LABEL_VI, constraints_from_approved
from .workflow_gate import WorkflowGateError, is_ai_actor

ESTIMATED_VI = "ESTIMATED (mask AI nháp do bác sĩ rà soát; không phải đo chứng nhận)"
RESEARCH_VI = "NGHIÊN CỨU – KHÔNG DÙNG LÂM SÀNG"


def current_pose(session: Any) -> EditPose:
    editor = session.plan_edit
    if editor is not None:
        return editor.current_pose
    if session.real_seed is None:
        raise WorkflowGateError("Chưa đặt nền và trục implant (mốc L8)")
    return EditPose.from_pose(session.real_seed)


def evaluate_current(session: Any):
    ctx = EditContext.from_bundle(session.demo_bundle, load_catalog_for_bundle(session.demo_bundle), session.approved_values())
    pose = current_pose(session)
    return ctx, pose, evaluate_pose(ctx, pose)


def build_real_decision_context(session: Any, actor: str) -> Any:
    """``DecisionSlotContext`` cho ca thật: 1 ứng viên (pose bác sĩ) + ràng buộc đã duyệt; người duyệt cấu hình = người duyệt T26."""
    from ivn.decision.engine import decide
    from ivn.decision.model import Candidate, DecisionConfig, Objective
    from ivn.knowledge.corrections import PlanTolerance
    from ivn.knowledge.store import KnowledgeBase
    from ..decision_panel import DecisionSlotContext
    from .demo_case import _find_repo_root

    bundle, approved = session.demo_bundle, session.approved_values()
    if session.site_fdi is None:
        raise WorkflowGateError("Cần FDI đã được bác sĩ xác nhận (Bước 2) trước khi lập quyết định")
    ctx, pose, report = evaluate_current(session)
    cons = constraints_from_approved(approved, bundle.pathway)
    approver = approved.provenance["decision.min_bone_wall_effective_mm"]["approved_by"]
    config = DecisionConfig(
        version="real-case-approved-values/1", approved_by=approver, constraints=cons,
        objectives=(Objective("min_bone_wall_effective_mm", "max", "Thành xương hiệu dụng (mục tiêu hình thức: 1 phương án do bác sĩ đặt)"),),
    )
    cand = Candidate(id="doctor-placed", plan=pose.to_plan(ctx.kind_for(pose.catalog_ref)), metrics=dict(report.metrics))
    result = decide([cand], config)
    out_dir = Path(bundle.out_dir) if str(bundle.out_dir) not in ("", ".") else Path(tempfile.mkdtemp(prefix="ivn_real_kb_"))
    kb_path = out_dir / "ekb_real_panel.jsonl"
    if kb_path.exists():
        kb_path.unlink()
    kb = KnowledgeBase(kb_path)
    rid = kb.record_proposal(case_ref=bundle.case_id, site_fdi=session.site_fdi, candidates=[cand], result=result, config=config)
    tol = PlanTolerance(position_mm=approved.get("plan_tolerance.position_mm"), angle_deg=approved.get("plan_tolerance.angle_deg"),
                        diameter_mm=0.0, length_mm=0.0, approved_by=approved.provenance["plan_tolerance.position_mm"]["approved_by"])
    session.real_decision_pose = pose
    return DecisionSlotContext(
        case_id=bundle.case_id, site_fdi=session.site_fdi, clinician_id=actor, decision_result_dict=result.to_dict(),
        candidates=[cand], decision_config=config, plan_tolerance=tol, knowledge_base=kb, proposal_record_id=rid,
        reviewers_config_path=_find_repo_root() / "config" / "reviewers.json", upstream_approved=True,
        review_graph=session.gate.graph,
    )


def _require_export(session: Any, actor: str, what: str) -> EditPose:
    if is_ai_actor(actor):
        raise WorkflowGateError(f"Cần mã bác sĩ để xuất {what}")
    miss = session.real_missing(9)
    if miss:
        raise WorkflowGateError(f"Ca mẫu thật chưa xuất được {what}: " + "; ".join(miss))
    if not session.gate.can_export_report():
        raise WorkflowGateError(f"Chưa duyệt toàn chuỗi (Bước 9): không xuất {what}")
    pose = current_pose(session)
    decided = getattr(session, "real_decision_pose", None)
    if decided is None or not decided.same_as(pose):
        raise WorkflowGateError("Vị trí implant khác với phương án đã chốt ở Bước 8: mở lại Bước 8 trước khi xuất")
    return pose


def _validate_sequence_for_pose(pose: EditPose, sequence: Any) -> Optional[str]:
    """Check detached ``DrillingSequence`` against *pose* (CBCT_LPS, mm). Return error or None."""
    import numpy as np

    from ivn.guide import GuideError
    from ivn.report_data import build_drill_protocol_table

    try:
        build_drill_protocol_table(sequence)
    except (GuideError, TypeError, ValueError) as exc:
        return str(exc)
    plan = sequence.plan
    if (
        abs(float(plan.diameter_mm) - float(pose.diameter_mm)) > 1e-9
        or abs(float(plan.length_mm) - float(pose.length_mm)) > 1e-9
    ):
        return "Trình tự khoan không khớp kích thước implant (Ø/L)"
    if not np.allclose(plan.platform_lps, pose.platform_lps, atol=1e-6, rtol=0.0):
        return "Trình tự khoan không khớp tọa độ platform_lps"
    if not np.allclose(plan.axis_lps, pose.axis_lps, atol=1e-7, rtol=0.0):
        return "Trình tự khoan không khớp trục axis_lps"
    if pose.catalog_ref is not None and plan.catalog_ref != pose.catalog_ref:
        return "Trình tự khoan không khớp mã catalog_ref"
    return None


def build_real_report_sections(
    session: Any,
    pose: EditPose,
    report: Any,
    approved: Any,
    *,
    drilling_sequence: Any = None,
    drill_protocol_blocked_reason: Optional[str] = None,
    drill_protocol_status_code: Optional[str] = None,
) -> List[Dict[str, Any]]:
    from ivn.report_data import (
        DRILL_CODE_INVALID_KIT,
        DRILL_CODE_MISSING_KIT,
        build_drill_protocol_section,
    )

    from .real_unlock import price_list_status, real_catalog_status

    b = session.demo_bundle
    price, _ = price_list_status()
    cat_items, _ = real_catalog_status()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if drilling_sequence is not None:
        if drill_protocol_blocked_reason is not None or drill_protocol_status_code is not None:
            drill_section = build_drill_protocol_section(
                None,
                blocked_reason=drill_protocol_blocked_reason or "Trạng thái bộ khoan mâu thuẫn.",
                status_code=drill_protocol_status_code or DRILL_CODE_INVALID_KIT,
                title="6. Bảng trình tự mũi khoan phẫu thuật (BLOCKED)",
                site_fdi=session.real_fdi_confirmed,
            )
        else:
            err = _validate_sequence_for_pose(pose, drilling_sequence)
            if err is not None:
                drill_section = build_drill_protocol_section(
                    None,
                    blocked_reason=err,
                    status_code=DRILL_CODE_INVALID_KIT,
                    title="6. Bảng trình tự mũi khoan phẫu thuật (BLOCKED)",
                    site_fdi=session.real_fdi_confirmed,
                )
            else:
                drill_section = build_drill_protocol_section(
                    drilling_sequence,
                    title="6. Bảng trình tự mũi khoan phẫu thuật (ESTIMATED · RESEARCH ONLY)",
                    site_fdi=session.real_fdi_confirmed,
                )
    else:
        drill_section = build_drill_protocol_section(
            None,
            blocked_reason=(
                drill_protocol_blocked_reason
                or "Chưa có bộ khoan (kit/catalog) hãng xác thực cho ca thật; không sinh bước khoan."
            ),
            status_code=drill_protocol_status_code or DRILL_CODE_MISSING_KIT,
            title="6. Bảng trình tự mũi khoan phẫu thuật (BLOCKED)",
            site_fdi=session.real_fdi_confirmed,
        )
    sections: List[Dict[str, Any]] = [
        {"id": "header", "title": "1. Hồ sơ ca THẬT & nhãn sử dụng", "notes": [b.disclaimer_vi, RESEARCH_VI, PROVENANCE_LABEL_VI],
         "items": [{"label": "Mã hồ sơ", "value": b.case_id}, {"label": "Đường hàm", "value": b.pathway},
                   {"label": "FDI (bác sĩ xác nhận)", "value": f"{session.real_fdi_confirmed} bởi {session.real_fdi_confirmed_by}"},
                   {"label": "Loại dữ liệu", "value": b.data_kind}, {"label": "Thời điểm xuất", "value": now},
                   {"label": "File giá trị đã duyệt (sha256[:16])", "value": approved.source_sha256_16 or "UNKNOWN"}],
         "tables": []},
        {"id": "provenance", "title": "2. Nguồn duyệt của từng ngưỡng", "notes": ["Chỉ liệt kê ngưỡng có đủ giá trị + người duyệt + ngày duyệt."],
         "items": [], "tables": [{"title": "Ngưỡng đã duyệt", "headers": ["Ngưỡng", "Giá trị", "Duyệt bởi", "Lúc"],
                                  "col_widths": [0.44, 0.12, 0.24, 0.20],
                                  "rows": [[k, f"{approved.values[k]:g}", approved.provenance[k]["approved_by"], approved.provenance[k]["approved_at"]]
                                           for k in approved.values]}]},
        {"id": "plan", "title": "3. Vị trí implant do bác sĩ đặt (mốc L8)", "notes": [ESTIMATED_VI],
         "items": [{"label": "Implant", "value": pose.summary_vi()},
                   {"label": "catalog_ref", "value": str(pose.catalog_ref or "UNKNOWN (ngoài catalog)")},
                   {"label": "Catalog thật", "value": f"{len(cat_items)} hàng"}], "tables": []},
        {"id": "safety", "title": "4. Kiểm tra an toàn (UNKNOWN khi không tính được)", "notes": [ESTIMATED_VI],
         "items": [{"label": f"Dòng {i + 1}", "value": line} for i, line in enumerate(report.lines_vi())], "tables": []},
        {"id": "cost", "title": "5. Chi phí", "notes": ["Không có bảng hạng mục cho ca thật: tổng chi phí = UNKNOWN."],
         "items": [{"label": "Bảng giá", "value": f"{price['version']} (hiệu lực {price['valid_from']}..{price['valid_to']})" if price else "UNKNOWN"}],
         "tables": []},
        drill_section,
    ]
    return sections


def export_real_report(
    session: Any,
    dest_dir: Path,
    actor: str,
    *,
    drilling_sequence: Any = None,
) -> Path:
    pose = _require_export(session, actor, "báo cáo PDF")
    from ivn.report_pdf import render_sections_pdf

    ctx, _p, report = evaluate_current(session)
    sections = build_real_report_sections(
        session,
        pose,
        report,
        session.approved_values(),
        drilling_sequence=drilling_sequence,
    )
    return render_sections_pdf(sections, session.demo_bundle.case_id, Path(dest_dir) / f"report_{session.demo_bundle.case_key}_APPROVED_VALUES.pdf")


def export_real_xnav(session: Any, dest_dir: Path, actor: str) -> Dict[str, Path]:
    pose = _require_export(session, actor, "XNav nghiên cứu")
    from ivn.xnav_case_export import export_xnav_research

    b = session.demo_bundle
    return export_xnav_research(
        Path(dest_dir) / f"XNav_RESEARCH_ONLY_{b.case_key}", case_id=b.case_id, site_fdi=int(session.site_fdi), volume=b.volume_data,
        implant_id="doctor-placed", platform_lps=pose.platform_lps, axis_lps=pose.axis_lps, diameter_mm=pose.diameter_mm,
        length_mm=pose.length_mm, catalog_ref=pose.catalog_ref, image_affine_lps=b.volume_affine_lps,
    )
