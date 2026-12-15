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


def _plan_matches_pose(pose: EditPose, plan: Any, *, allow_uncataloged_pose: bool = False) -> Optional[str]:
    """Compare *plan* against *pose* using ``EditPose.same_as`` Euclidean tolerances."""
    from .implant_edit import PlacementEditError

    try:
        plan_pose = EditPose.from_pose(plan)
    except (AttributeError, TypeError, ValueError, PlacementEditError):
        return "Kế hoạch bảng khoan không hợp lệ"
    if not allow_uncataloged_pose:
        if not isinstance(pose.catalog_ref, str) or not pose.catalog_ref.strip():
            return "Vị trí implant thiếu mã catalog_ref đã xác thực"
        if not pose.same_as(plan_pose):
            if pose.catalog_ref != plan_pose.catalog_ref:
                return "Trình tự khoan không khớp mã catalog_ref"
            return "Trình tự khoan không khớp vị trí, trục hoặc kích thước implant"
        return None
    if pose.catalog_ref is not None:
        if not pose.same_as(plan_pose):
            if pose.catalog_ref != plan_pose.catalog_ref:
                return "Trình tự khoan không khớp mã catalog_ref"
            return "Trình tự khoan không khớp vị trí, trục hoặc kích thước implant"
        return None
    if not pose.replaced(catalog_ref=plan_pose.catalog_ref).same_as(plan_pose):
        return "Trình tự khoan không khớp vị trí, trục hoặc kích thước implant"
    return None


def _validate_sequence_for_pose(
    pose: EditPose,
    sequence: Any,
    *,
    allow_uncataloged_pose: bool = False,
) -> Optional[str]:
    """Check detached ``DrillingSequence`` against *pose* (CBCT_LPS, mm). Return error or None."""
    from ivn.guide import GuideError
    from ivn.report_data import build_drill_protocol_table

    try:
        build_drill_protocol_table(sequence)
    except (GuideError, TypeError, ValueError) as exc:
        return str(exc)
    err = _plan_matches_pose(pose, sequence.plan, allow_uncataloged_pose=allow_uncataloged_pose)
    if err is not None:
        return err
    if sequence.kit.implant_ref != sequence.plan.catalog_ref:
        return "Trình tự khoan không khớp mã implant của bộ kit"
    return None


def _finite_float_equal(a: Any, b: Any, tol: float = 1e-9) -> bool:
    import math

    if isinstance(a, bool) or isinstance(b, bool):
        return False
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    fa, fb = float(a), float(b)
    return math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= tol


def _strict_positive_float_list(raw: Any) -> Optional[List[float]]:
    import math

    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    out: List[float] = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        fx = float(x)
        if not math.isfinite(fx) or fx <= 0.0:
            return None
        out.append(fx)
    return out


def _component_sleeve_ref(entry: Dict[str, Any]) -> Optional[str]:
    r1, r2 = entry.get("ref"), entry.get("catalog_ref")
    if r1 is not None and (not isinstance(r1, str) or not r1.strip()):
        return None
    if r2 is not None and (not isinstance(r2, str) or not r2.strip()):
        return None
    if r1 is not None and r2 is not None and r1.strip() != r2.strip():
        return None
    val = r1 if r1 is not None else r2
    return val.strip() if isinstance(val, str) and val.strip() else None


def _verify_real_catalog_match(pose: EditPose, sequence: Any) -> Optional[str]:
    """Bind *pose* and *sequence* completely to the clinic's verified real catalog JSON on disk.

    Fail closed unless the real catalog file explicitly verifies:
    - implant ref / diameter / length (and apex diameter if declared),
    - exact non-empty ``catalog_version`` key matching both ``kit`` and ``catalog_review``
      (never falling back to ``version``),
    - unique sleeve component ref and full sleeve geometry (inner/outer/height/offset/lip),
    - unique drill kit entry matching ``kit_ref``, ``implant_ref``, ``sleeve_ref``, trusted ``source``,
      ``drill_tip_length_mm``, strict element-wise ``available_drill_lengths_mm``, ``handpiece``,
      ``drill_stop``, and the complete ``drills`` list (ref, role, diameter_mm, working_length_mm).
    """
    import math

    from ivn.report_data import is_simulated_kit, is_untrusted_kit_source

    from .real_unlock import DEFAULT_CATALOG_NAME, ENV_CATALOG_FILE, real_catalog_status, resolve_side_file

    kit = getattr(sequence, "kit", None)
    sleeve = getattr(sequence, "sleeve", None)
    review = getattr(sequence, "catalog_review", None)
    if kit is None or sleeve is None or review is None or is_simulated_kit(kit):
        return "Bộ khoan mô phỏng, chưa xác thực hoặc thiếu dữ liệu bị cấm trong báo cáo chính thức"
    for field_name in ("kit_ref", "implant_ref", "sleeve_ref", "catalog_version", "source"):
        val = getattr(kit, field_name, None)
        if not isinstance(val, str) or not val.strip():
            return f"Bộ khoan thiếu thông tin nguồn gốc xác thực ({field_name})"
    if is_untrusted_kit_source(kit.source):
        return "Nguồn bộ khoan không được xác thực (simulated/unverified/unknown/off-catalog)"
    if not isinstance(pose.catalog_ref, str) or not pose.catalog_ref.strip():
        return "Vị trí implant thiếu mã catalog_ref thuộc catalog thật"
    cat_items, cat_err = real_catalog_status()
    if cat_err or not cat_items:
        return f"Thiếu catalog implant thật hợp lệ ({cat_err or 'rỗng'})"
    matched_items = [
        item
        for item in cat_items
        if str(getattr(item, "ref", "")) == pose.catalog_ref
        and _finite_float_equal(item.diameter_mm, pose.diameter_mm)
        and _finite_float_equal(item.length_mm, pose.length_mm)
    ]
    if len(matched_items) != 1:
        return "Mã và kích thước implant không khớp duy nhất một mục trong catalog thật của ca"
    matched = matched_items[0]
    if kit.implant_ref != pose.catalog_ref or sequence.plan.catalog_ref != pose.catalog_ref:
        return "Trình tự khoan không khớp mã implant trong catalog thật"
    if getattr(matched, "apex_diameter_mm", None) is not None:
        rev_imp = next((imp for imp in getattr(review, "implants", ()) if imp.ref == pose.catalog_ref), None)
        if rev_imp is None or not _finite_float_equal(rev_imp.apex_diameter_mm, matched.apex_diameter_mm):
            return "Đường kính chóp implant trong bản đối chiếu không khớp catalog thật"

    cat_path = resolve_side_file(ENV_CATALOG_FILE, DEFAULT_CATALOG_NAME, "catalogs")
    if not cat_path.is_file():
        return "Thiếu tệp catalog thật gắn với ca để đối chiếu bộ khoan"
    try:
        from ivn.catalog import load_catalog_metadata

        meta = load_catalog_metadata(cat_path)
    except Exception:  # noqa: BLE001
        return "Không đọc được metadata catalog implant thật của ca"

    # Require exact 'catalog_version' string key (matching ivn/catalog.py); never fall back to 'version'.
    meta_ver = meta.get("catalog_version")
    if not isinstance(meta_ver, str) or not meta_ver.strip() or meta_ver != meta_ver.strip():
        return "Catalog thật của ca thiếu trường catalog_version hợp lệ để đối chiếu bộ khoan"
    if kit.catalog_version != meta_ver or getattr(review, "catalog_version", None) != meta_ver:
        return "Phiên bản bộ khoan không khớp catalog_version của catalog thật"

    meta_comps = meta.get("components")
    if not isinstance(meta_comps, list) or not meta_comps or any(not isinstance(c, dict) for c in meta_comps):
        return "Catalog thật của ca thiếu khai báo ống dẫn (components) hợp lệ để đối chiếu hình học"
    matching_sleeves = [
        c
        for c in meta_comps
        if c.get("component") == "sleeve" and _component_sleeve_ref(c) == kit.sleeve_ref
    ]
    if not matching_sleeves:
        return "Mã sleeve bộ khoan không khớp catalog thật của ca"
    if len(matching_sleeves) > 1:
        return "Catalog thật có nhiều bản ghi trùng mã sleeve — từ chối chọn mơ hồ"
    matched_sleeve = matching_sleeves[0]
    for geom_key in ("inner_diameter_mm", "outer_diameter_mm", "height_mm", "offset_mm"):
        if not _finite_float_equal(matched_sleeve.get(geom_key), getattr(sleeve, geom_key, None)):
            return f"Hình học ống dẫn không khớp catalog thật ({geom_key})"
    cat_lip = matched_sleeve.get("lip")
    seq_lip = getattr(sleeve, "lip", None)
    if cat_lip is None:
        if seq_lip is not None:
            return "Ống dẫn trong trình tự có gờ (lip) nhưng catalog thật không khai báo lip"
    else:
        if (
            not isinstance(cat_lip, dict)
            or seq_lip is None
            or not _finite_float_equal(cat_lip.get("diameter_mm"), getattr(seq_lip, "diameter_mm", None))
            or not _finite_float_equal(cat_lip.get("height_mm"), getattr(seq_lip, "height_mm", None))
        ):
            return "Thông số gờ (lip) của ống dẫn không khớp catalog thật"

    meta_kits = meta.get("drill_kits")
    if not isinstance(meta_kits, list) or not meta_kits or any(not isinstance(k, dict) for k in meta_kits):
        return "Catalog thật của ca thiếu danh mục bộ khoan xác thực (drill_kits)"
    matching_kits = [
        k
        for k in meta_kits
        if isinstance(k.get("kit_ref"), str)
        and k["kit_ref"].strip() == kit.kit_ref
        and isinstance(k.get("implant_ref"), str)
        and k["implant_ref"].strip() == kit.implant_ref
        and isinstance(k.get("sleeve_ref"), str)
        and k["sleeve_ref"].strip() == kit.sleeve_ref
    ]
    if not matching_kits:
        return "Không tìm thấy bộ khoan khớp (kit_ref, implant_ref, sleeve_ref) trong catalog thật của ca"
    if len(matching_kits) > 1:
        return "Catalog thật có nhiều bản ghi trùng bộ khoan (kit_ref, implant_ref, sleeve_ref) — từ chối chọn mơ hồ"
    matched_kit = matching_kits[0]
    cat_source = matched_kit.get("source")
    if is_untrusted_kit_source(cat_source) or kit.source != str(cat_source).strip():
        return "Nguồn bộ khoan không khớp nguồn xác thực trong catalog thật của ca"
    if "catalog_version" in matched_kit:
        kit_ver = matched_kit.get("catalog_version")
        if not isinstance(kit_ver, str) or kit_ver != kit_ver.strip() or kit_ver != meta_ver:
            return "Phiên bản trong drill_kits không khớp catalog_version của catalog thật"
    if not _finite_float_equal(matched_kit.get("drill_tip_length_mm"), kit.drill_tip_length_mm):
        return "Chiều dài đầu mũi (drill_tip_length_mm) không khớp catalog thật"

    cat_lengths_raw = matched_kit.get("available_drill_lengths_mm")
    cat_lengths = _strict_positive_float_list(cat_lengths_raw) if isinstance(cat_lengths_raw, list) else None
    seq_lengths = _strict_positive_float_list(getattr(kit, "available_drill_lengths_mm", None))
    if (
        cat_lengths is None
        or seq_lengths is None
        or len(cat_lengths) != len(seq_lengths)
        or not all(_finite_float_equal(a, b) for a, b in zip(sorted(cat_lengths), sorted(seq_lengths)))
    ):
        return "Danh sách chiều dài mũi khả dụng không khớp catalog thật"

    cat_hp = matched_kit.get("handpiece")
    seq_hp = getattr(kit, "handpiece", None)
    if not isinstance(cat_hp, dict) or seq_hp is None:
        return "Thiếu đối chiếu tay khoan (handpiece) trong catalog thật"
    if (
        str(cat_hp.get("ref", "")).strip() != getattr(seq_hp, "ref", None)
        or str(cat_hp.get("kit_ref", "")).strip() != getattr(seq_hp, "kit_ref", None)
        or is_untrusted_kit_source(cat_hp.get("source"))
        or str(cat_hp.get("source", "")).strip() != getattr(seq_hp, "source", None)
        or not _finite_float_equal(cat_hp.get("short_mm"), getattr(seq_hp, "short_mm", None))
        or not _finite_float_equal(cat_hp.get("long_mm"), getattr(seq_hp, "long_mm", None))
    ):
        return "Thông số tay khoan (handpiece) không khớp catalog thật"

    cat_stop = matched_kit.get("drill_stop")
    seq_stop = getattr(kit, "drill_stop", None)
    if not isinstance(cat_stop, dict) or seq_stop is None:
        return "Thiếu đối chiếu cữ khoan (drill_stop) trong catalog thật"
    for skey in ("inner_diameter_mm", "outer_diameter_mm", "min_wall_mm", "opening_angle_deg"):
        if not _finite_float_equal(cat_stop.get(skey), getattr(seq_stop, skey, None)):
            return f"Thông số cữ khoan không khớp catalog thật ({skey})"

    cat_drills = matched_kit.get("drills")
    if not isinstance(cat_drills, list) or len(cat_drills) != len(kit.drills) or not cat_drills:
        return "Danh sách mũi khoan trong trình tự không khớp catalog thật"
    cat_rows_unsorted = []
    seen_drill_refs = set()
    for d in cat_drills:
        if not isinstance(d, dict):
            return "Khai báo danh sách mũi khoan trong catalog thật không hợp lệ"
        dref, drole = d.get("ref"), d.get("role")
        ddiam, dlen = d.get("diameter_mm"), d.get("working_length_mm")
        if (
            not isinstance(dref, str)
            or not dref.strip()
            or dref != dref.strip()
            or not isinstance(drole, str)
            or not drole.strip()
            or drole != drole.strip()
            or dref in seen_drill_refs
            or isinstance(ddiam, bool)
            or not isinstance(ddiam, (int, float))
            or not math.isfinite(float(ddiam))
            or float(ddiam) <= 0.0
            or isinstance(dlen, bool)
            or not isinstance(dlen, (int, float))
            or not math.isfinite(float(dlen))
            or float(dlen) <= 0.0
        ):
            return "Khai báo danh sách mũi khoan trong catalog thật không đầy đủ hoặc không hợp lệ"
        seen_drill_refs.add(dref)
        cat_rows_unsorted.append((dref, drole, float(ddiam), float(dlen)))
    cat_rows = sorted(cat_rows_unsorted)
    seq_rows = sorted(
        (d.ref, d.role, float(d.diameter_mm), float(d.working_length_mm)) for d in kit.drills
    )
    for (cr, crole, cd, cl), (sr, srole, sd, sl) in zip(cat_rows, seq_rows):
        if cr != sr or crole != srole or not _finite_float_equal(cd, sd) or not _finite_float_equal(cl, sl):
            return "Mũi khoan (mã, vai trò, đường kính hoặc chiều dài) không khớp catalog thật của ca"
    step_rows = sorted(
        (s.drill_ref, s.role, float(s.drill_diameter_mm), float(s.working_length_mm))
        for s in getattr(sequence, "steps", ())
    )
    if len(step_rows) != len(cat_rows):
        return "Số bước khoan không khớp danh sách mũi trong catalog thật"
    for (cr, crole, cd, cl), (sr, srole, sd, sl) in zip(cat_rows, step_rows):
        if cr != sr or crole != srole or not _finite_float_equal(cd, sd) or not _finite_float_equal(cl, sl):
            return "Bước khoan trong trình tự không khớp catalog thật của ca"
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
        DRILL_CODE_CONFLICT,
        DRILL_CODE_INVALID_KIT,
        DRILL_CODE_MISSING_KIT,
        DRILL_CODE_POSE_MISMATCH,
        DRILL_CODE_SIMULATED_FORBIDDEN,
        build_drill_protocol_section,
        is_simulated_kit,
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
                status_code=DRILL_CODE_CONFLICT,
                title=f"6. Bảng trình tự mũi khoan phẫu thuật (BLOCKED · {DRILL_CODE_CONFLICT})",
                site_fdi=session.real_fdi_confirmed,
            )
        elif is_simulated_kit(getattr(drilling_sequence, "kit", None)):
            drill_section = build_drill_protocol_section(
                None,
                status_code=DRILL_CODE_SIMULATED_FORBIDDEN,
                title=f"6. Bảng trình tự mũi khoan phẫu thuật (BLOCKED · {DRILL_CODE_SIMULATED_FORBIDDEN})",
                site_fdi=session.real_fdi_confirmed,
            )
        else:
            err = _validate_sequence_for_pose(pose, drilling_sequence, allow_uncataloged_pose=False)
            if err is not None:
                code = (
                    DRILL_CODE_POSE_MISMATCH
                    if ("vị trí" in err or "catalog_ref" in err)
                    else DRILL_CODE_INVALID_KIT
                )
                drill_section = build_drill_protocol_section(
                    None,
                    status_code=code,
                    title=f"6. Bảng trình tự mũi khoan phẫu thuật (BLOCKED · {code})",
                    site_fdi=session.real_fdi_confirmed,
                )
            else:
                cat_err = _verify_real_catalog_match(pose, drilling_sequence)
                if cat_err is not None:
                    drill_section = build_drill_protocol_section(
                        None,
                        status_code=DRILL_CODE_INVALID_KIT,
                        title=f"6. Bảng trình tự mũi khoan phẫu thuật (BLOCKED · {DRILL_CODE_INVALID_KIT})",
                        site_fdi=session.real_fdi_confirmed,
                    )
                else:
                    drill_section = build_drill_protocol_section(
                        drilling_sequence,
                        title="6. Bảng trình tự mũi khoan phẫu thuật (ESTIMATED · RESEARCH ONLY)",
                        site_fdi=session.real_fdi_confirmed,
                    )
    else:
        code = drill_protocol_status_code or DRILL_CODE_MISSING_KIT
        drill_section = build_drill_protocol_section(
            None,
            status_code=code,
            title=f"6. Bảng trình tự mũi khoan phẫu thuật (BLOCKED · {code})",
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
    from ivn.report_data import DRILL_STATUS_BLOCKED, is_simulated_kit

    if drilling_sequence is None:
        raise WorkflowGateError(
            "Không xuất báo cáo chính thức khi thiếu trình tự khoan từ bộ kit hãng đã đối chiếu (MISSING_KIT)"
        )
    if is_simulated_kit(getattr(drilling_sequence, "kit", None)):
        raise WorkflowGateError(
            "Từ chối xuất báo cáo chính thức với bộ khoan mô phỏng / synthetic (SIMULATED_KIT_FORBIDDEN)"
        )
    seq_err = _validate_sequence_for_pose(pose, drilling_sequence, allow_uncataloged_pose=False)
    if seq_err is not None:
        raise WorkflowGateError(f"Trình tự khoan không hợp lệ cho báo cáo chính thức: {seq_err}")
    cat_err = _verify_real_catalog_match(pose, drilling_sequence)
    if cat_err is not None:
        raise WorkflowGateError(f"Không đối chiếu được bảng khoan với catalog thật của ca: {cat_err}")

    from ivn.report_pdf import render_sections_pdf

    ctx, _p, report = evaluate_current(session)
    sections = build_real_report_sections(
        session,
        pose,
        report,
        session.approved_values(),
        drilling_sequence=drilling_sequence,
    )
    drill_sec = next((s for s in sections if s.get("id") == "drill_protocol"), None)
    if (
        drill_sec is None
        or drill_sec.get("blocked")
        or drill_sec.get("status") == DRILL_STATUS_BLOCKED
        or drill_sec.get("status_code") == "SIMULATED_KIT"
        or not drill_sec.get("tables")
    ):
        raise WorkflowGateError("Mục bảng trình tự khoan bị chặn: từ chối ghi báo cáo chính thức")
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
