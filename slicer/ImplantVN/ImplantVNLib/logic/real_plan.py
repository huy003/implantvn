"""Ca THẬT, Bước 7–9 (A11-14): kế hoạch = vị trí implant do bác sĩ đặt (mốc L8) + số đo + ràng buộc ĐÃ DUYỆT.

Thuần Python. Không có đề xuất AI cho ca thật: ứng viên duy nhất là pose bác sĩ đặt/chỉnh; mọi số không tính
được là UNKNOWN; mọi báo cáo ghi nguồn duyệt của từng ngưỡng và nhãn ESTIMATED (mask AI nháp, đo bằng ivn.*).
"""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from dataclasses import fields as _dc_fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .implant_edit import (
    EditPose,
    clinician_canal_for,
    edit_context_for_session,
    evaluate_pose,
    safety_report_blocker,
    sync_clinician_canal,
    sync_clinician_canal_checked,
    sync_clinician_sinus,
    sync_clinician_sinus_checked,
)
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
    """(ctx, pose, SafetyReport) của vị trí implant hiện tại — nguồn số DUY NHẤT cho Bước 8 và PDF.

    P1-1a: ctx dựng bằng ``edit_context_for_session`` (cùng hàm với editor Bước 7), luôn gắn ống tay Bước 3
    và lỗi ống (UNKNOWN), kể cả khi editor chưa được tạo. Editor đang mở được đồng bộ cùng nguồn ống trước.
    """
    pose = current_pose(session)
    sync_clinician_canal(session)
    sync_clinician_sinus(session)  # Wave20 R2: editor Bước 7 cùng nguồn xoang Bước 3
    ctx = edit_context_for_session(session, preview_only=False)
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
        version="real-case-approved-values-v1", approved_by=approver, constraints=cons,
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
    before_approve = None
    guard_factory = getattr(session, "_decision_approval_guard", None)
    if callable(guard_factory) and hasattr(session, "decision_inputs"):
        before_approve = guard_factory(session.decision_inputs(), clinician_canal_for(session))
    return DecisionSlotContext(
        case_id=bundle.case_id, site_fdi=session.site_fdi, clinician_id=actor, decision_result_dict=result.to_dict(),
        candidates=[cand], decision_config=config, plan_tolerance=tol, knowledge_base=kb, proposal_record_id=rid,
        reviewers_config_path=_find_repo_root() / "config" / "reviewers.json", upstream_approved=True,
        review_graph=session.gate.graph, before_approve=before_approve,
    )


def _require_export(session: Any, actor: str, what: str):
    """(pose, ctx, report) khi được xuất; FAIL / va chạm / thiếu số đo ống bắt buộc -> khóa xuất (P1-1b)."""
    if is_ai_actor(actor):
        raise WorkflowGateError(f"Cần mã bác sĩ để xuất {what}")
    _updated, fault = sync_clinician_canal_checked(session)
    if fault:
        raise WorkflowGateError(f"Không xuất {what}: {fault}")
    _s_updated, s_fault = sync_clinician_sinus_checked(session)
    if s_fault:
        raise WorkflowGateError(f"Không xuất {what}: {s_fault}")
    miss = session.real_missing(9)
    if miss:
        raise WorkflowGateError(f"Ca mẫu thật chưa xuất được {what}: " + "; ".join(miss))
    if not session.gate.can_export_report():
        raise WorkflowGateError(f"Chưa duyệt toàn chuỗi (Bước 9): không xuất {what}")
    pose = current_pose(session)
    decided = getattr(session, "real_decision_pose", None)
    if decided is None or not decided.same_as(pose):
        raise WorkflowGateError("Vị trí implant khác với phương án đã chốt ở Bước 8: mở lại Bước 8 trước khi xuất")
    ctx, _pose, report = evaluate_current(session)
    blocked = safety_report_blocker(report, ctx)
    if blocked:
        raise WorkflowGateError(f"Không xuất {what}: {blocked}")
    return pose, ctx, report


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


def _safe_finite_float(val: Any) -> Optional[float]:
    import math

    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return fv if math.isfinite(fv) else None


def _finite_float_equal(a: Any, b: Any, tol: float = 1e-9) -> bool:
    fa = _safe_finite_float(a)
    fb = _safe_finite_float(b)
    return fa is not None and fb is not None and abs(fa - fb) <= tol


def _strict_positive_float_list(raw: Any) -> Optional[List[float]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        return None
    out: List[float] = []
    for x in raw:
        fx = _safe_finite_float(x)
        if fx is None or fx <= 0.0:
            return None
        out.append(fx)
    return out


def _strict_identifier(val: Any) -> Optional[str]:
    if type(val) is not str or not val or val != val.strip():
        return None
    return val


def build_verified_drilling_sequence_for_session_impl(
    session: Any,
    *,
    selected_kit_ref: Optional[str] = None,
) -> Any:
    """Resolve a verified non-simulated vendor DrillingSequence from the active clinic catalog.

    Enforces the R-CAT1-13 export gate (``READY_FOR_L6`` + ``strict_provenance=True`` via
    ``real_catalog_guide_export_status``), unified multi-vendor ``CatalogRegistry`` / legacy
    single-file lookup (R-CAT3-5 / P3-4), declared drill order (``step_index`` +
    ``enforce_declared_order=True``, R-CAT1-6), and ``document_revision`` /
    ``document_pdf_sha256`` provenance binding (R-CAT1-14).

    Returns ``None`` (fail-closed -> ``MISSING_KIT``) whenever no real case/pose is active,
    no READY_FOR_L6 catalog with strict human-verified provenance is configured, no unique
    verified non-simulated protocol matches ``pose.catalog_ref``, or cross-verification
    against ``_verify_real_catalog_match`` fails. Never mutates ``ReviewGraph`` or falls
    back to simulated V2-03 kits.
    """
    if session is None:
        return None
    is_real_fn = getattr(session, "is_real_case", None)
    if not (callable(is_real_fn) and is_real_fn()):
        return None
    pose_fn = getattr(session, "current_real_pose", None)
    pose = pose_fn() if callable(pose_fn) else None
    if pose is None:
        return None
    catalog_ref = getattr(pose, "catalog_ref", None)
    if not isinstance(catalog_ref, str) or not catalog_ref.strip():
        return None
    catalog_ref = catalog_ref.strip()
    if selected_kit_ref is not None:
        if type(selected_kit_ref) is not str or not selected_kit_ref.strip() or selected_kit_ref != selected_kit_ref.strip():
            return None

    try:
        from dataclasses import asdict
        from ivn import real_setup
        from ivn.catalog import (
            ALLOWED_GUIDANCE_TYPES,
            HandpiecePreset,
            _SHA256_LOWER_RE,
            _protocol_fields,
            load_catalog,
            load_catalog_metadata,
            review_catalog,
            validate_commercial_catalog_bundle,
        )
        from ivn.drill_protocol import (
            DrillSpec,
            DrillStopSpec,
            ProtocolKitSpec,
            build_drilling_sequence,
        )
        from ivn.guide import LipSpec, SleeveSpec
        from ivn.real_setup import _check_clinic_catalog_guards
        from ivn.report_data import is_simulated_kit, is_untrusted_kit_source

        from .real_unlock import (
            _resolve_active_catalog_entry,
            real_catalog_guide_export_status,
        )

        cat_items_gate, cat_err = real_catalog_guide_export_status(kit_ref=selected_kit_ref)
        if cat_err or not cat_items_gate:
            return None

        cat_path, _source_kind, expected_sha256, path_err = _resolve_active_catalog_entry(
            kit_ref=selected_kit_ref
        )
        if path_err or cat_path is None or not cat_path.is_file():
            return None
        raw_bytes_before = real_setup._read_regular_file_bytes_no_symlink(
            cat_path, label="tệp catalog cục bộ"
        )
        if (
            expected_sha256 is not None
            and hashlib.sha256(raw_bytes_before).hexdigest() != expected_sha256
        ):
            return None
        bundle_report = validate_commercial_catalog_bundle(cat_path, strict_provenance=True)
        meta = load_catalog_metadata(cat_path)
        cat_items = tuple(load_catalog(cat_path))
        raw_bytes_after = real_setup._read_regular_file_bytes_no_symlink(
            cat_path, label="tệp catalog cục bộ"
        )
        if raw_bytes_before != raw_bytes_after:
            return None
        if not cat_items:
            return None
        matched_items = [
            item
            for item in cat_items
            if str(getattr(item, "ref", "")) == catalog_ref
            and math.isclose(float(item.diameter_mm), float(pose.diameter_mm), rel_tol=0.0, abs_tol=1e-6)
            and math.isclose(float(item.length_mm), float(pose.length_mm), rel_tol=0.0, abs_tol=1e-6)
        ]
        if len(matched_items) != 1:
            return None
        matched = matched_items[0]

        if not (
            bundle_report.get("valid") is True
            and bundle_report.get("status") == "READY_FOR_L6"
            and bundle_report.get("clinic_unlock_allowed") is True
        ):
            return None
        prov_summary = bundle_report.get("provenance_summary")
        if not isinstance(prov_summary, dict):
            return None
        doc_rev = _strict_identifier(prov_summary.get("revision"))
        doc_pdf_sha = prov_summary.get("pdf_sha256")
        if (
            doc_rev is None
            or type(doc_pdf_sha) is not str
            or _SHA256_LOWER_RE.fullmatch(doc_pdf_sha) is None
        ):
            return None

        raw_catalog = real_setup._parse_strict_json_bytes(raw_bytes_before)
        _check_clinic_catalog_guards(raw_catalog)
        if "drill_kits" in meta:
            return None
        meta_ver = _strict_identifier(meta.get("catalog_version"))
        if meta_ver is None:
            return None

        kit_source = _strict_identifier(meta.get("source_note"))
        if kit_source is None or is_untrusted_kit_source(kit_source):
            return None

        dk = meta.get("drill_kit")
        if not isinstance(dk, dict):
            return None
        kit_ref = _strict_identifier(dk.get("kit_ref"))
        if kit_ref is None:
            return None
        if selected_kit_ref is not None and kit_ref != selected_kit_ref:
            return None
        compat_refs = dk.get("compatible_implant_refs")
        if (
            not isinstance(compat_refs, list)
            or any(_strict_identifier(r) is None for r in compat_refs)
            or catalog_ref not in compat_refs
        ):
            return None

        meta_comps = meta.get("components")
        if not isinstance(meta_comps, list):
            return None
        comp_aliases = {"drill_sleeve": "sleeve", "model_pin": "pin"}
        sleeves_by_ref: Dict[str, Dict[str, Any]] = {}
        for comp in meta_comps:
            if not isinstance(comp, dict):
                return None
            raw_kind = _strict_identifier(comp.get("component"))
            if raw_kind is None:
                return None
            norm_kind = comp_aliases.get(raw_kind, raw_kind)
            if norm_kind != "sleeve":
                continue
            s_ref = _strict_identifier(comp.get("ref"))
            if s_ref is None or s_ref in sleeves_by_ref:
                return None
            sleeves_by_ref[s_ref] = comp

        proto_raw = dk.get("drill_protocol")
        if not isinstance(proto_raw, list) or not proto_raw:
            return None
        is_flat = all(
            isinstance(x, dict) and "steps" not in x and ("drill_ref" in x or "diameter_mm" in x)
            for x in proto_raw
        )
        if is_flat:
            if len(cat_items) != 1 or len(sleeves_by_ref) != 1:
                return None
            sleeve_ref = next(iter(sleeves_by_ref.keys()))
            proto_entry = None
            cat_drills = proto_raw
        else:
            matching_protos = [
                p
                for p in proto_raw
                if isinstance(p, dict)
                and _strict_identifier(p.get("implant_ref")) == catalog_ref
            ]
            if len(matching_protos) != 1:
                return None
            proto_entry = matching_protos[0]
            sleeve_ref = _strict_identifier(proto_entry.get("sleeve_ref"))
            cat_drills = proto_entry.get("steps")

        if sleeve_ref is None or sleeve_ref not in sleeves_by_ref:
            return None
        ms = sleeves_by_ref[sleeve_ref]
        cat_lip = ms.get("lip")
        lip = (
            LipSpec(float(cat_lip["diameter_mm"]), float(cat_lip["height_mm"]))
            if isinstance(cat_lip, dict)
            else None
        )
        sleeve = SleeveSpec(
            float(ms["inner_diameter_mm"]),
            float(ms["outer_diameter_mm"]),
            float(ms["height_mm"]),
            float(ms["offset_mm"]),
            lip=lip,
        )

        protocol_fields = _protocol_fields(dk, ms, proto_entry)
        cat_hp = dk.get("handpiece")
        cat_stop = dk.get("drill_stop")
        cat_lengths = dk.get("available_drill_lengths_mm")
        if (
            protocol_fields["guidance_type"] not in ALLOWED_GUIDANCE_TYPES
            or not isinstance(cat_hp, dict)
            or (protocol_fields["guidance_type"] == "c_stop" and not isinstance(cat_stop, dict))
            or (protocol_fields["guidance_type"] != "c_stop" and cat_stop is not None)
            or not isinstance(cat_drills, list)
            or len(cat_drills) < (2 if protocol_fields["allow_two_step_protocol"] is True else 3)
            or not isinstance(cat_lengths, list)
            or not cat_lengths
        ):
            return None
        hp_ref = _strict_identifier(cat_hp.get("ref"))
        hp_kit_ref = _strict_identifier(cat_hp.get("kit_ref"))
        hp_source = _strict_identifier(cat_hp.get("source"))
        if hp_ref is None or hp_kit_ref is None or hp_source is None or is_untrusted_kit_source(hp_source):
            return None
        hp = HandpiecePreset(
            hp_ref,
            hp_kit_ref,
            float(cat_hp["short_mm"]),
            float(cat_hp["long_mm"]),
            hp_source,
        )
        drill_stop = None if cat_stop is None else DrillStopSpec(
            float(cat_stop["inner_diameter_mm"]),
            float(cat_stop["outer_diameter_mm"]),
            float(cat_stop["min_wall_mm"]),
            float(cat_stop["opening_angle_deg"]),
        )
        drill_specs: List[DrillSpec] = []
        for st in cat_drills:
            if not isinstance(st, dict):
                return None
            raw_step_idx = st.get("step_index")
            if "step_index" in st and (type(raw_step_idx) is not int or raw_step_idx < 1):
                return None
            d_ref = _strict_identifier(st.get("drill_ref"))
            d_role = _strict_identifier(st.get("role"))
            if d_ref is None or d_role is None:
                return None
            drill_specs.append(
                DrillSpec(
                    d_ref,
                    d_role,
                    float(st["diameter_mm"]),
                    float(st["working_length_mm"]),
                    tip_length_mm=st.get("tip_length_mm"),
                    step_index=raw_step_idx if "step_index" in st else None,
                )
            )
        drills = tuple(drill_specs)
        kit = ProtocolKitSpec(
            float(dk["drill_tip_length_mm"]),
            tuple(float(x) for x in cat_lengths),
            kit_ref,
            tuple(compat_refs),
            hp,
            implant_ref=catalog_ref,
            sleeve_ref=sleeve_ref,
            source=kit_source,
            catalog_version=meta_ver,
            drills=drills,
            drill_stop=drill_stop,
            enforce_declared_order=True,
            document_revision=doc_rev,
            document_pdf_sha256=doc_pdf_sha,
            **protocol_fields,
        )
        if is_simulated_kit(kit):
            return None

        plan = pose.to_plan()
        apex_val = (
            float(matched.apex_diameter_mm)
            if getattr(matched, "apex_diameter_mm", None) is not None
            else float(matched.diameter_mm)
        )
        imp_saved = {
            "catalog_ref": catalog_ref,
            "component": "implant",
            "diameter_mm": float(matched.diameter_mm),
            "length_mm": float(matched.length_mm),
            "apex_diameter_mm": apex_val,
        }
        slv_saved = dict(catalog_ref=sleeve_ref, component="sleeve", **asdict(sleeve))
        saved_doc = {
            "schema_version": 11,
            "units": "mm",
            "catalog_version": meta_ver,
            "kit_ref": kit_ref,
            "handpiece": asdict(hp),
            "components": [imp_saved, slv_saved],
        }
        current_doc = {
            "units": "mm",
            "catalog_version": meta_ver,
            "items": [dict(imp_saved, ref=catalog_ref)],
            "components": [dict(slv_saved, ref=sleeve_ref)],
        }
        review = review_catalog(saved_doc, current_doc)
        seq = build_drilling_sequence(plan, sleeve, kit, review)
        if _verify_real_catalog_match(pose, seq) is not None:
            return None
        return seq
    except Exception:  # noqa: BLE001 - fail closed -> MISSING_KIT without crashing UI
        return None


def _verify_real_catalog_match(pose: EditPose, sequence: Any) -> Optional[str]:
    """Bind *pose* and *sequence* completely to the clinic's verified real catalog JSON on disk.

    Supports both unified multi-vendor ``CatalogRegistry`` and single-file catalogs.
    Fail closed unless the real catalog file explicitly verifies:
    - implant ref / diameter / length (and apex diameter if declared),
    - exact non-empty ``catalog_version`` key matching both ``kit`` and ``catalog_review``
      (never falling back to ``version``),
    - valid whole-catalog ``components`` indexed uniquely by ``(component, ref)`` (rejecting
      conflicting ``ref``/``catalog_ref`` aliases, invalid types, or duplicates) and full sleeve
      geometry (inner/outer/height/offset/lip),
    - canonical ``drill_kit`` / ``drill_protocol`` schema passing ``READY_FOR_L6`` +
      ``strict_provenance=True`` + ``enforce_declared_order=True`` + ``document_revision`` /
      ``document_pdf_sha256`` binding (never mixing ``drill_kit`` and ``drill_kits``), or pure
      legacy ``drill_kits`` schema (kept for V2-41/V2-65 compatibility), with TOCTOU byte and
      registry SHA-256 verification.
    """
    from ivn.catalog import (
        _COMPONENT_FIELDS,
        _SHA256_LOWER_RE,
        _json_strict_equal,
        _protocol_fields,
        load_catalog,
        load_catalog_metadata,
        validate_commercial_catalog_bundle,
    )
    from ivn import real_setup
    from ivn.guide import GuideError
    from ivn.report_data import is_simulated_kit, is_untrusted_kit_source

    from .real_unlock import _resolve_active_catalog_entry, real_catalog_status

    kit = getattr(sequence, "kit", None)
    sleeve = getattr(sequence, "sleeve", None)
    review = getattr(sequence, "catalog_review", None)
    if kit is None or sleeve is None or review is None or is_simulated_kit(kit):
        return "Bộ khoan mô phỏng, chưa xác thực hoặc thiếu dữ liệu bị cấm trong báo cáo chính thức"
    for field_name in ("kit_ref", "implant_ref", "sleeve_ref", "catalog_version", "source"):
        val = getattr(kit, field_name, None)
        if type(val) is not str or not val.strip():
            return f"Bộ khoan thiếu thông tin nguồn gốc xác thực ({field_name})"
    if is_untrusted_kit_source(kit.source):
        return "Nguồn bộ khoan không được xác thực (simulated/unverified/unknown/off-catalog)"
    if type(pose.catalog_ref) is not str or not pose.catalog_ref.strip():
        return "Vị trí implant thiếu mã catalog_ref thuộc catalog thật"

    cat_path, source_kind, expected_sha256, path_err = _resolve_active_catalog_entry()
    if path_err or cat_path is None:
        # Allow explicit kit_ref lookup in a valid multi-vendor registry even when active_kit_ref is unset.
        reg_path, reg_kind, reg_sha, reg_err = _resolve_active_catalog_entry(kit_ref=kit.kit_ref)
        if not reg_err and reg_path is not None and reg_kind == "registry":
            cat_path, source_kind, expected_sha256 = reg_path, reg_kind, reg_sha
        else:
            return f"Thiếu catalog implant thật hợp lệ ({path_err or 'rỗng'})"
    elif source_kind == "registry":
        reg_path, reg_kind, reg_sha, reg_err = _resolve_active_catalog_entry(kit_ref=kit.kit_ref)
        if reg_err or reg_path is None or reg_kind != "registry":
            return f"Không tìm thấy bộ khoan trong sổ đăng ký catalog cục bộ ({reg_err or 'rỗng'})"
        cat_path, expected_sha256 = reg_path, reg_sha

    if source_kind == "registry":
        cat_items_gate, cat_err = real_catalog_status(kit_ref=kit.kit_ref)
    else:
        cat_items_gate, cat_err = real_catalog_status()
    if cat_err or not cat_items_gate:
        return f"Thiếu catalog implant thật hợp lệ ({cat_err or 'rỗng'})"

    if not cat_path.is_file():
        return "Thiếu tệp catalog thật gắn với ca để đối chiếu bộ khoan"
    try:
        raw_bytes_before = real_setup._read_regular_file_bytes_no_symlink(cat_path, label="tệp catalog cục bộ")
        if (
            expected_sha256 is not None
            and hashlib.sha256(raw_bytes_before).hexdigest() != expected_sha256
        ):
            return "Tệp catalog thật đã thay đổi so với sổ đăng ký catalog cục bộ"
        meta = load_catalog_metadata(cat_path)
        cat_items = tuple(load_catalog(cat_path))
    except Exception:  # noqa: BLE001
        return "Không đọc được metadata catalog implant thật của ca"

    if (
        str(meta.get("catalog_kind", "")).strip().upper().startswith("SYNTHETIC")
        or meta.get("not_real_clinical_products")
        or meta.get("is_template")
    ):
        return "Catalog implant là SYNTHETIC/template, không dùng cho ca thật"
    if not cat_items:
        return "Thiếu catalog implant thật hợp lệ (rỗng)"

    if "drill_kit" in meta and "drill_kits" in meta:
        return "Catalog thật không được trộn đồng thời drill_kit và drill_kits"
    raw_drill_kit = meta.get("drill_kit")
    canonical_mode = ("drill_kit" in meta) or ("provenance" in meta)
    comp_aliases = {"drill_sleeve": "sleeve", "model_pin": "pin"} if canonical_mode else {}

    bundle_report: Optional[Dict[str, Any]] = None
    if canonical_mode:
        try:
            bundle_report = validate_commercial_catalog_bundle(cat_path, strict_provenance=True)
        except Exception:  # noqa: BLE001
            return "Không kiểm chứng được cổng xuất máng/khoan READY_FOR_L6 của catalog thật"
    try:
        raw_bytes_after = real_setup._read_regular_file_bytes_no_symlink(cat_path, label="tệp catalog cục bộ")
    except Exception:  # noqa: BLE001
        return "Không xác thực lại được tệp catalog thật của ca"
    if raw_bytes_before != raw_bytes_after:
        return "Tệp catalog thật đã thay đổi trong lúc đối chiếu"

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

    # Require exact 'catalog_version' string key (matching ivn/catalog.py); never fall back to 'version'.
    meta_ver = _strict_identifier(meta.get("catalog_version"))
    if meta_ver is None:
        return "Catalog thật của ca thiếu trường catalog_version hợp lệ để đối chiếu bộ khoan"
    if kit.catalog_version != meta_ver or getattr(review, "catalog_version", None) != meta_ver:
        return "Phiên bản bộ khoan không khớp catalog_version của catalog thật"

    # Validate ALL components across the catalog (matching ivn/catalog.py _index_catalog semantics):
    # reject any invalid/conflicting ref or catalog_ref alias and any duplicate (component, ref).
    meta_comps = meta.get("components")
    if not isinstance(meta_comps, list) or not meta_comps:
        return "Catalog thật của ca thiếu khai báo ống dẫn (components) hợp lệ để đối chiếu hình học"
    comp_lookup: Dict[tuple, Dict[str, Any]] = {}
    for entry in meta_comps:
        if not isinstance(entry, dict):
            return "Khai báo components trong catalog thật không hợp lệ"
        raw_kind = _strict_identifier(entry.get("component"))
        kind = comp_aliases.get(raw_kind, raw_kind) if raw_kind is not None else None
        if kind is None or kind not in _COMPONENT_FIELDS:
            return "Loại component trong catalog thật không hợp lệ"
        ref = _strict_identifier(entry.get("ref"))
        if ref is None:
            return "Bản ghi component trong catalog thật thiếu mã ref hợp lệ"
        if "catalog_ref" in entry:
            alias = _strict_identifier(entry.get("catalog_ref"))
            if alias is None or alias != ref:
                return "Bản ghi component trong catalog thật có ref và catalog_ref mâu thuẫn hoặc không hợp lệ"
        comp_key = (kind, ref)
        if comp_key in comp_lookup:
            return "Catalog thật có bản ghi components trùng (component, ref) — từ chối chọn mơ hồ"
        comp_lookup[comp_key] = entry
    matched_sleeve = comp_lookup.get(("sleeve", kit.sleeve_ref))
    if matched_sleeve is None:
        return "Mã sleeve bộ khoan không khớp catalog thật của ca"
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

    if canonical_mode:
        if isinstance(raw_drill_kit, dict) and "guidance_type" not in raw_drill_kit:
            return "MISSING_GUIDANCE_TYPE"
        if bundle_report is None or not (
            bundle_report.get("valid") is True
            and bundle_report.get("status") == "READY_FOR_L6"
            and bundle_report.get("clinic_unlock_allowed") is True
        ):
            return "Catalog thật chưa đạt cổng xuất máng/khoan READY_FOR_L6 và strict_provenance"
        if not isinstance(raw_drill_kit, dict):
            return "Catalog thật thiếu drill_kit hợp lệ để đạt cổng READY_FOR_L6"
        prov_summary = bundle_report.get("provenance_summary")
        if not isinstance(prov_summary, dict):
            return "Catalog thật thiếu provenance_summary đã xác thực"
        expected_rev = _strict_identifier(prov_summary.get("revision"))
        expected_sha = prov_summary.get("pdf_sha256")
        if (
            expected_rev is None
            or type(expected_sha) is not str
            or _SHA256_LOWER_RE.fullmatch(expected_sha) is None
        ):
            return "Thông tin phiên bản / SHA-256 PDF tài liệu hãng không hợp lệ"
        if (
            type(kit.document_revision) is not str
            or kit.document_revision != expected_rev
            or type(kit.document_pdf_sha256) is not str
            or kit.document_pdf_sha256 != expected_sha
        ):
            return "document_revision hoặc document_pdf_sha256 của trình tự không khớp provenance đã xác thực"
        if getattr(kit, "enforce_declared_order", False) is not True:
            return "Trình tự xuất từ catalog READY_FOR_L6 phải bật enforce_declared_order=True"

        dk_ref = _strict_identifier(raw_drill_kit.get("kit_ref"))
        if dk_ref is None or dk_ref != kit.kit_ref:
            return "Mã kit_ref không khớp drill_kit trong catalog thật của ca"
        if "catalog_version" in raw_drill_kit:
            dk_ver = _strict_identifier(raw_drill_kit.get("catalog_version"))
            if dk_ver is None or dk_ver != meta_ver:
                return "Phiên bản trong drill_kit không khớp catalog_version của catalog thật"
        compat_refs = raw_drill_kit.get("compatible_implant_refs")
        if (
            not isinstance(compat_refs, list)
            or any(_strict_identifier(r) is None for r in compat_refs)
            or kit.implant_ref not in compat_refs
        ):
            return "Mã implant không nằm trong compatible_implant_refs của drill_kit"
        cat_source = _strict_identifier(meta.get("source_note"))
        if cat_source is None or is_untrusted_kit_source(cat_source) or kit.source != cat_source:
            return "Nguồn bộ khoan không khớp source_note xác thực trong catalog thật của ca"
        if not _json_strict_equal(raw_drill_kit.get("drill_tip_length_mm"), kit.drill_tip_length_mm):
            return "Chiều dài đầu mũi (drill_tip_length_mm) không khớp catalog thật"

        cat_lengths_raw = raw_drill_kit.get("available_drill_lengths_mm")
        cat_lengths = _strict_positive_float_list(cat_lengths_raw) if isinstance(cat_lengths_raw, list) else None
        seq_lengths = _strict_positive_float_list(getattr(kit, "available_drill_lengths_mm", None))
        if (
            cat_lengths is None
            or seq_lengths is None
            or len(cat_lengths) != len(seq_lengths)
            or any(cat_lengths[i] >= cat_lengths[i + 1] for i in range(len(cat_lengths) - 1))
            or any(seq_lengths[i] >= seq_lengths[i + 1] for i in range(len(seq_lengths) - 1))
            or not all(_finite_float_equal(a, b) for a, b in zip(cat_lengths, seq_lengths))
        ):
            return "Danh sách chiều dài mũi khả dụng không khớp catalog thật"

        cat_hp = raw_drill_kit.get("handpiece")
        seq_hp = getattr(kit, "handpiece", None)
        if not isinstance(cat_hp, dict) or seq_hp is None:
            return "Thiếu đối chiếu tay khoan (handpiece) trong catalog thật"
        hp_ref = _strict_identifier(cat_hp.get("ref"))
        hp_kit_ref = _strict_identifier(cat_hp.get("kit_ref"))
        hp_source = _strict_identifier(cat_hp.get("source"))
        if (
            hp_ref is None
            or hp_kit_ref is None
            or hp_source is None
            or is_untrusted_kit_source(hp_source)
            or type(getattr(seq_hp, "ref", None)) is not str
            or hp_ref != seq_hp.ref
            or type(getattr(seq_hp, "kit_ref", None)) is not str
            or hp_kit_ref != seq_hp.kit_ref
            or type(getattr(seq_hp, "source", None)) is not str
            or hp_source != seq_hp.source
            or not _finite_float_equal(cat_hp.get("short_mm"), getattr(seq_hp, "short_mm", None))
            or not _finite_float_equal(cat_hp.get("long_mm"), getattr(seq_hp, "long_mm", None))
        ):
            return "Thông số tay khoan (handpiece) không khớp catalog thật"

        cat_stop = raw_drill_kit.get("drill_stop")
        seq_stop = getattr(kit, "drill_stop", None)
        if raw_drill_kit["guidance_type"] == "c_stop":
            if not isinstance(cat_stop, dict) or seq_stop is None:
                return "Thiếu đối chiếu cữ khoan (drill_stop) trong catalog thật"
            for skey in ("inner_diameter_mm", "outer_diameter_mm", "min_wall_mm", "opening_angle_deg"):
                if not _finite_float_equal(cat_stop.get(skey), getattr(seq_stop, skey, None)):
                    return f"Thông số cữ khoan không khớp catalog thật ({skey})"
        elif seq_stop is not None or cat_stop is not None:
            return "CONFLICTING_GUIDANCE_FIELDS"

        proto_raw = raw_drill_kit.get("drill_protocol")
        if not isinstance(proto_raw, list) or not proto_raw:
            return "Catalog thật thiếu danh sách drill_protocol hợp lệ"
        is_flat = all(
            isinstance(x, dict) and "steps" not in x and ("drill_ref" in x or "diameter_mm" in x)
            for x in proto_raw
        )
        if is_flat:
            sleeve_keys = [k for k in comp_lookup if k[0] == "sleeve"]
            if len(cat_items) != 1 or len(sleeve_keys) != 1 or sleeve_keys[0][1] != kit.sleeve_ref:
                return "Catalog nhiều implant/ống phải khai báo drill_protocol gắn tường minh implant_ref/sleeve_ref"
            proto_entry = None
            cat_drills = proto_raw
        else:
            matching_protos = [
                p
                for p in proto_raw
                if isinstance(p, dict)
                and _strict_identifier(p.get("implant_ref")) == kit.implant_ref
                and _strict_identifier(p.get("sleeve_ref")) == kit.sleeve_ref
            ]
            if len(matching_protos) != 1:
                return "Không tìm thấy duy nhất drill_protocol khớp (implant_ref, sleeve_ref) trong catalog thật"
            proto_entry = matching_protos[0]
            cat_drills = proto_entry.get("steps")

        fields = _protocol_fields(raw_drill_kit, matched_sleeve, proto_entry)
        if any(not _json_strict_equal(value, getattr(kit, key, None)) for key, value in fields.items()):
            return "Thông số dẫn hướng hoặc lý do dùng hai bước không khớp catalog thật"
        minimum = 2 if fields["allow_two_step_protocol"] is True else 3
        if not isinstance(cat_drills, list) or len(cat_drills) != len(kit.drills) or len(cat_drills) < minimum:
            return "Danh sách bước khoan trong trình tự không khớp drill_protocol của catalog thật"
        cat_rows = []
        seen_drill_refs = set()
        for idx, d in enumerate(cat_drills, start=1):
            if not isinstance(d, dict):
                return "Khai báo bước drill_protocol trong catalog thật không hợp lệ"
            raw_sidx = d.get("step_index")
            if not _json_strict_equal(d.get("tip_length_mm"), kit.drills[idx - 1].tip_length_mm):
                return "tip_length_mm không khớp catalog thật"
            if "step_index" in d and (type(raw_sidx) is not int or raw_sidx != idx):
                return "step_index trong drill_protocol không phải dãy liên tiếp 1..N"
            dref = _strict_identifier(d.get("drill_ref"))
            drole = _strict_identifier(d.get("role"))
            ddiam = _safe_finite_float(d.get("diameter_mm"))
            dlen = _safe_finite_float(d.get("working_length_mm"))
            if (
                dref is None
                or drole is None
                or dref in seen_drill_refs
                or ddiam is None
                or ddiam <= 0.0
                or dlen is None
                or dlen <= 0.0
            ):
                return "Khai báo bước drill_protocol trong catalog thật không đầy đủ hoặc không hợp lệ"
            seen_drill_refs.add(dref)
            cat_rows.append((raw_sidx if "step_index" in d else None, dref, drole, ddiam, dlen))
        if any(cat_rows[i][3] >= cat_rows[i + 1][3] for i in range(len(cat_rows) - 1)):
            return "Thứ tự đường kính mũi khoan trong drill_protocol không tăng nghiêm ngặt"
        seq_rows = []
        for d in kit.drills:
            sd = _safe_finite_float(d.diameter_mm)
            sl = _safe_finite_float(d.working_length_mm)
            sidx = getattr(d, "step_index", None)
            if (
                sd is None
                or sl is None
                or type(d.ref) is not str
                or type(d.role) is not str
                or (sidx is not None and type(sidx) is not int)
            ):
                return "Thông số mũi khoan trong trình tự không hợp lệ hoặc không hữu hạn"
            seq_rows.append((sidx, d.ref, d.role, sd, sl))
        for (cidx, cr, crole, cd, cl), (sidx, sr, srole, sd, sl) in zip(cat_rows, seq_rows):
            if (
                (cidx is not None and (type(sidx) is not int or sidx != cidx))
                or (cidx is None and sidx is not None)
                or cr != sr
                or crole != srole
                or not _finite_float_equal(cd, sd)
                or not _finite_float_equal(cl, sl)
            ):
                return "Mũi khoan (step_index, thứ tự, mã, vai trò, đường kính hoặc chiều dài) không khớp catalog thật của ca"
        step_rows = []
        for s in getattr(sequence, "steps", ()):
            sd = _safe_finite_float(s.drill_diameter_mm)
            sl = _safe_finite_float(s.working_length_mm)
            if (
                sd is None
                or sl is None
                or type(s.step_index) is not int
                or type(s.drill_ref) is not str
                or type(s.role) is not str
            ):
                return "Thông số bước khoan không hợp lệ hoặc không hữu hạn"
            step_rows.append((s.step_index, s.drill_ref, s.role, sd, sl))
        if len(step_rows) != len(cat_rows):
            return "Số bước khoan không khớp drill_protocol trong catalog thật"
        for idx, ((_cidx, cr, crole, cd, cl), (sidx, sr, srole, sd, sl)) in enumerate(
            zip(cat_rows, step_rows), start=1
        ):
            if (
                type(sidx) is not int
                or sidx != idx
                or cr != sr
                or crole != srole
                or not _finite_float_equal(cd, sd)
                or not _finite_float_equal(cl, sl)
            ):
                return "Bước khoan trong trình tự không khớp drill_protocol trong catalog thật của ca"
        try:
            sequence.validate()
        except (GuideError, ValueError, TypeError, ArithmeticError, AttributeError):
            return "Thông số dẫn hướng hoặc độ sâu từng bước không hợp lệ"
        return None

    if (kit.guidance_type != "c_stop" or kit.allow_two_step_protocol or kit.two_step_rationale is not None
            or any(d.tip_length_mm is not None for d in kit.drills)):
        return "Catalog cũ không xác thực thông số giao thức khoan mới"
    if getattr(kit, "document_revision", None) is not None or getattr(kit, "document_pdf_sha256", None) is not None:
        return "Catalog cũ không có provenance đã xác thực để đối chiếu document_revision / document_pdf_sha256"

    # Validate unique kit_ref across all drill_kits entries (legacy schema; kept for V2-41/V2-65 compatibility).
    meta_kits = meta.get("drill_kits")
    if not isinstance(meta_kits, list) or not meta_kits:
        return "Catalog thật của ca thiếu danh mục bộ khoan xác thực (drill_kits)"
    kit_lookup: Dict[str, Dict[str, Any]] = {}
    for kentry in meta_kits:
        if not isinstance(kentry, dict):
            return "Khai báo drill_kits trong catalog thật không hợp lệ"
        kref = _strict_identifier(kentry.get("kit_ref"))
        iref = _strict_identifier(kentry.get("implant_ref"))
        sref = _strict_identifier(kentry.get("sleeve_ref"))
        if kref is None or iref is None or sref is None:
            return "Bản ghi drill_kits trong catalog thật thiếu kit_ref, implant_ref hoặc sleeve_ref hợp lệ"
        if kref in kit_lookup:
            return "Catalog thật có nhiều bản ghi trùng mã kit_ref — từ chối chọn mơ hồ"
        kit_lookup[kref] = kentry
    matched_kit = kit_lookup.get(kit.kit_ref)
    if (
        matched_kit is None
        or matched_kit["implant_ref"] != kit.implant_ref
        or matched_kit["sleeve_ref"] != kit.sleeve_ref
    ):
        return "Không tìm thấy bộ khoan khớp (kit_ref, implant_ref, sleeve_ref) trong catalog thật của ca"
    if "guidance_type" not in matched_kit:
        return "MISSING_GUIDANCE_TYPE"
    if matched_kit["guidance_type"] != kit.guidance_type:
        return "INVALID_GUIDANCE_TYPE"
    cat_source = matched_kit.get("source")
    if is_untrusted_kit_source(cat_source) or kit.source != str(cat_source).strip():
        return "Nguồn bộ khoan không khớp nguồn xác thực trong catalog thật của ca"
    if "catalog_version" in matched_kit:
        kit_ver = _strict_identifier(matched_kit.get("catalog_version"))
        if kit_ver is None or kit_ver != meta_ver:
            return "Phiên bản trong drill_kits không khớp catalog_version của catalog thật"
    if not _finite_float_equal(matched_kit.get("drill_tip_length_mm"), kit.drill_tip_length_mm):
        return "Chiều dài đầu mũi (drill_tip_length_mm) không khớp catalog thật"

    # Require strictly increasing, duplicate-free available_drill_lengths_mm in exact on-disk order.
    cat_lengths_raw = matched_kit.get("available_drill_lengths_mm")
    cat_lengths = _strict_positive_float_list(cat_lengths_raw) if isinstance(cat_lengths_raw, list) else None
    seq_lengths = _strict_positive_float_list(getattr(kit, "available_drill_lengths_mm", None))
    if (
        cat_lengths is None
        or seq_lengths is None
        or len(cat_lengths) != len(seq_lengths)
        or any(cat_lengths[i] >= cat_lengths[i + 1] for i in range(len(cat_lengths) - 1))
        or any(seq_lengths[i] >= seq_lengths[i + 1] for i in range(len(seq_lengths) - 1))
        or not all(_finite_float_equal(a, b) for a, b in zip(cat_lengths, seq_lengths))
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

    # Require drills in exact canonical strictly-increasing-diameter order (no permutations, no duplicates).
    cat_drills = matched_kit.get("drills")
    if not isinstance(cat_drills, list) or len(cat_drills) != len(kit.drills) or not cat_drills:
        return "Danh sách mũi khoan trong trình tự không khớp catalog thật"
    cat_rows = []
    seen_drill_refs = set()
    for d in cat_drills:
        if not isinstance(d, dict):
            return "Khai báo danh sách mũi khoan trong catalog thật không hợp lệ"
        dref = _strict_identifier(d.get("ref"))
        drole = _strict_identifier(d.get("role"))
        ddiam = _safe_finite_float(d.get("diameter_mm"))
        dlen = _safe_finite_float(d.get("working_length_mm"))
        if (
            dref is None
            or drole is None
            or dref in seen_drill_refs
            or ddiam is None
            or ddiam <= 0.0
            or dlen is None
            or dlen <= 0.0
        ):
            return "Khai báo danh sách mũi khoan trong catalog thật không đầy đủ hoặc không hợp lệ"
        seen_drill_refs.add(dref)
        cat_rows.append((dref, drole, ddiam, dlen))
    if any(cat_rows[i][2] >= cat_rows[i + 1][2] for i in range(len(cat_rows) - 1)):
        return "Thứ tự đường kính mũi khoan trong catalog thật không tăng nghiêm ngặt"
    seq_rows = []
    for d in kit.drills:
        sd = _safe_finite_float(d.diameter_mm)
        sl = _safe_finite_float(d.working_length_mm)
        if sd is None or sl is None:
            return "Thông số mũi khoan trong trình tự không hữu hạn"
        seq_rows.append((d.ref, d.role, sd, sl))
    for (cr, crole, cd, cl), (sr, srole, sd, sl) in zip(cat_rows, seq_rows):
        if cr != sr or crole != srole or not _finite_float_equal(cd, sd) or not _finite_float_equal(cl, sl):
            return "Mũi khoan (thứ tự, mã, vai trò, đường kính hoặc chiều dài) không khớp catalog thật của ca"
    step_rows = []
    for s in getattr(sequence, "steps", ()):
        sd = _safe_finite_float(s.drill_diameter_mm)
        sl = _safe_finite_float(s.working_length_mm)
        if sd is None or sl is None:
            return "Thông số bước khoan không hữu hạn"
        step_rows.append((s.drill_ref, s.role, sd, sl))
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
    pose, _ctx, report = _require_export(session, actor, "báo cáo PDF")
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
    pose, _ctx, _report = _require_export(session, actor, "XNav nghiên cứu")
    from ivn.xnav_case_export import export_xnav_research

    b = session.demo_bundle
    return export_xnav_research(
        Path(dest_dir) / f"XNav_RESEARCH_ONLY_{b.case_key}", case_id=b.case_id, site_fdi=int(session.site_fdi), volume=b.volume_data,
        implant_id="doctor-placed", platform_lps=pose.platform_lps, axis_lps=pose.axis_lps, diameter_mm=pose.diameter_mm,
        length_mm=pose.length_mm, catalog_ref=pose.catalog_ref, image_affine_lps=b.volume_affine_lps,
    )


# ---------------------------------------------------------------------------
# V2-93: Tamper-proof, PHI-free multi-implant parallelism & papilla QC summary
# ---------------------------------------------------------------------------
def _summary_strict_real(value: Any, name: str) -> float:
    import numpy as np

    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Trường '{name}' không chấp nhận kiểu boolean")
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f"Trường '{name}' không chấp nhận số phức")
    if not (type(value) in (int, float) or isinstance(value, (np.integer, np.floating))):
        raise ValueError(f"Trường '{name}' phải là số thực hữu hạn")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"Trường '{name}' vượt phạm vi float64 hoặc không hợp lệ") from None
    if not math.isfinite(fv):
        raise ValueError(f"Trường '{name}' phải hữu hạn (từ chối NaN/Inf)")
    return fv


def _summary_strict_clean_str(value: Any, name: str, *, enforce_id_chars: bool = True) -> str:
    """Enforce exact plain ``str`` (reject EvilStr), control-char/PHI/path/F06 free, 0 PHI echo."""
    import unicodedata

    from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    from ivn.multi_implant import (
        _PAR_F06_DENSITY_RE,
        _PAR_PHI_DASH_MAP,
        _par_is_allowed_id_char,
        _par_phi_or_path_kind,
    )

    if type(value) is not str:
        raise ValueError(f"Trường '{name}' phải là chuỗi str thuần (từ chối lớp con/EvilStr)")
    if not value.strip() or value != value.strip() or len(value) > 256:
        raise ValueError(f"Trường '{name}' không được rỗng, có khoảng trắng đầu/cuối hoặc vượt độ dài")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"Trường '{name}' chứa ký tự điều khiển không hợp lệ")
    phi_kind = _par_phi_or_path_kind(value)
    if phi_kind is not None:
        raise ValueError(
            f"Từ chối trường '{name}': phát hiện dữ liệu nghi là PHI hoặc đường dẫn ({phi_kind}); không lặp lại giá trị"
        )
    norm_f06 = unicodedata.normalize("NFKC", "".join(ch for ch in value if unicodedata.category(ch) != "Cf"))
    norm_f06 = "".join(ch for ch in norm_f06 if unicodedata.category(ch) != "Cf").translate(_PAR_PHI_DASH_MAP)
    if _PAR_F06_DENSITY_RE.search(norm_f06):
        raise ValueError(
            f"Từ chối trường '{name}': chứa thuật ngữ mật độ định lượng bị cấm theo F06; không lặp lại giá trị"
        )
    try:
        reject_quantitative_density(value, _path=name)
    except BoneQualityError:
        raise ValueError(
            f"Từ chối trường '{name}': chứa thuật ngữ mật độ định lượng bị cấm theo F06; không lặp lại giá trị"
        ) from None
    if any(unicodedata.category(ch) == "Cf" for ch in value):
        raise ValueError(f"Từ chối trường '{name}': chứa ký tự định dạng ẩn không hợp lệ; không lặp lại giá trị")
    if enforce_id_chars and not all(_par_is_allowed_id_char(ch) for ch in value):
        raise ValueError(f"Từ chối trường '{name}': chứa ký tự ngoài danh mục mã kỹ thuật cho phép; không lặp lại giá trị")
    from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

    try:
        validate_clean_identifier(value, field_name=name, ascii_only=False, max_len=256)
    except PhiF06GuardError:
        raise ValueError(
            f"Từ chối trường '{name}': phát hiện dữ liệu PHI/DICOM/F06 bị cấm; không lặp lại giá trị"
        ) from None
    return value


def _summary_strict_vec3(value: Any, name: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise ValueError(f"Trường '{name}' phải là tuple đúng 3 số thực hữu hạn")
    return (
        _summary_strict_real(value[0], f"{name}[0]"),
        _summary_strict_real(value[1], f"{name}[1]"),
        _summary_strict_real(value[2], f"{name}[2]"),
    )


def multi_implant_parallelism_summary(report: Any) -> Dict[str, Any]:
    """Build a strictly read-only, tamper-proof, PHI-free, ``allow_nan=False`` UI/report summary
    from a ``MultiImplantParallelismReport``.

    Independently enforces exact runtime dataclass types (rejecting subclasses and ``object.__setattr__``
    attribute/method shadowing), scans all string IDs/reasons against PHI markers & file paths with
    zero PHI echo, rejects ``EvilStr`` / ``bool`` / ``np.bool_`` / ``NaN`` / ``Inf`` / overflow, and
    independently recomputes & cross-verifies every child pair item and top-level aggregate/status
    from ``report.implants`` and the caller-supplied thresholds. Never mutates ``ReviewGraph``.
    """
    from ivn.bone_quality import BoneQualityError, reject_quantitative_density
    from ivn.multi_implant import (
        COORD_MAX_MM,
        SIZE_MAX_MM,
        SIZE_MIN_MM,
        ImplantPairParallelismItem,
        ImplantParallelismInput,
        MultiImplantError,
        MultiImplantParallelismReport,
        _MAX_PARALLELISM_IMPLANTS,
        evaluate_multi_implant_parallelism_and_crestal_spacing,
    )

    if type(report) is not MultiImplantParallelismReport:
        raise ValueError(
            "report phải là đúng kiểu MultiImplantParallelismReport (từ chối lớp con hoặc đối tượng giả mạo)"
        )
    report_fields = {f.name for f in _dc_fields(MultiImplantParallelismReport)}
    raw_report_dict = object.__getattribute__(report, "__dict__")
    if set(raw_report_dict.keys()) != report_fields:
        raise ValueError("MultiImplantParallelismReport chứa thuộc tính lạ hoặc phương thức bị ghi đè")

    # 1. Governance metadata locks (never approved by AI).
    if type(report.label) is not str or report.label != "ESTIMATED":
        raise ValueError("report.label bắt buộc là 'ESTIMATED'")
    if type(report.review_status) is not str or report.review_status != "draft_ai":
        raise ValueError("report.review_status bắt buộc là 'draft_ai'")
    if type(report.requires_doctor_confirmation) is not bool or report.requires_doctor_confirmation is not True:
        raise ValueError("report.requires_doctor_confirmation bắt buộc là True")

    # 2. Validate exact types, __dict__ keys, PHI/EvilStr, and numeric finiteness on every child input.
    if type(report.implants) is not tuple or not (2 <= len(report.implants) <= _MAX_PARALLELISM_IMPLANTS):
        raise ValueError("report.implants phải là tuple gồm 2..64 ImplantParallelismInput")
    n = len(report.implants)
    imp_fields = {f.name for f in _dc_fields(ImplantParallelismInput)}
    validated_inputs: List[ImplantParallelismInput] = []
    seen_ids: set = set()
    for idx, imp in enumerate(report.implants):
        if type(imp) is not ImplantParallelismInput:
            raise ValueError(f"report.implants[{idx}] phải là đúng kiểu ImplantParallelismInput")
        if set(object.__getattribute__(imp, "__dict__").keys()) != imp_fields:
            raise ValueError(f"report.implants[{idx}] chứa thuộc tính lạ hoặc bị ghi đè")
        cid = _summary_strict_clean_str(imp.implant_id, f"implants[{idx}].implant_id")
        if cid in seen_ids:
            raise ValueError("report.implants chứa implant_id trùng lặp")
        seen_ids.add(cid)
        plat = _summary_strict_vec3(imp.platform_lps, f"implants[{idx}].platform_lps")
        if max(abs(plat[0]), abs(plat[1]), abs(plat[2])) > COORD_MAX_MM:
            raise ValueError(f"report.implants[{idx}].platform_lps vượt miền tọa độ hợp lệ")
        ax = _summary_strict_vec3(imp.axis_lps, f"implants[{idx}].axis_lps")
        ax_n = math.hypot(ax[0], ax[1], ax[2])
        if not math.isfinite(ax_n) or abs(ax_n - 1.0) > 1e-6:
            raise ValueError(f"report.implants[{idx}].axis_lps không phải vector đơn vị")
        diam = _summary_strict_real(imp.platform_diameter_mm, f"implants[{idx}].platform_diameter_mm")
        if not (SIZE_MIN_MM < diam <= SIZE_MAX_MM):
            raise ValueError(f"report.implants[{idx}].platform_diameter_mm ngoài miền kích thước hợp lệ")
        fdi_val = imp.site_fdi
        if fdi_val is not None and type(fdi_val) is not int:
            raise ValueError(f"report.implants[{idx}].site_fdi phải là int thuần hoặc None")
        validated_inputs.append(imp)

    # 3. Validate thresholds & top-level scalar/tuple types.
    t_straight = _summary_strict_real(report.max_straight_half_angle_deg, "max_straight_half_angle_deg")
    t_angled = _summary_strict_real(report.max_angled_half_angle_deg, "max_angled_half_angle_deg")
    t_edge = _summary_strict_real(report.min_inter_implant_edge_mm, "min_inter_implant_edge_mm")
    t_vstep: Optional[float] = (
        None
        if report.max_vertical_step_mm is None
        else _summary_strict_real(report.max_vertical_step_mm, "max_vertical_step_mm")
    )
    if not (0.0 <= t_straight <= t_angled < 90.0):
        raise ValueError("Ngưỡng góc trong report không hợp lệ")
    if not (0.0 <= t_edge <= COORD_MAX_MM):
        raise ValueError("Ngưỡng khoảng cách bờ implant trong report không hợp lệ")
    if t_vstep is not None and not (0.0 <= t_vstep <= COORD_MAX_MM):
        raise ValueError("Ngưỡng bước đứng platform trong report không hợp lệ")

    if type(report.implant_ids) is not tuple or len(report.implant_ids) != n:
        raise ValueError("report.implant_ids không hợp lệ")
    for idx, iid in enumerate(report.implant_ids):
        _summary_strict_clean_str(iid, f"implant_ids[{idx}]")

    draw_axis = _summary_strict_vec3(report.common_draw_axis_lps, "common_draw_axis_lps")
    draw_n = math.hypot(draw_axis[0], draw_axis[1], draw_axis[2])
    if not math.isfinite(draw_n) or abs(draw_n - 1.0) > 1e-6:
        raise ValueError("report.common_draw_axis_lps không phải vector đơn vị")

    if type(report.per_implant_divergence_deg) is not tuple or len(report.per_implant_divergence_deg) != n:
        raise ValueError("report.per_implant_divergence_deg không khớp số lượng implant")
    rep_divs = [
        _summary_strict_real(v, f"per_implant_divergence_deg[{i}]")
        for i, v in enumerate(report.per_implant_divergence_deg)
    ]
    rep_max_half = _summary_strict_real(report.max_half_angle_deg, "max_half_angle_deg")
    rep_max_pair = _summary_strict_real(report.max_pairwise_divergence_deg, "max_pairwise_divergence_deg")
    rep_min_edge = _summary_strict_real(report.min_platform_edge_clearance_mm, "min_platform_edge_clearance_mm")
    rep_max_vstep = _summary_strict_real(report.max_vertical_step_mm_measured, "max_vertical_step_mm_measured")

    if type(report.support_indices) is not tuple or not (1 <= len(report.support_indices) <= 3):
        raise ValueError("report.support_indices không hợp lệ")
    if any(type(si) is not int for si in report.support_indices):
        raise ValueError("report.support_indices chỉ chấp nhận int thuần")

    for str_field in ("status", "angle_status", "spacing_status"):
        _summary_strict_clean_str(getattr(report, str_field), str_field)
    if type(report.vertical_step_passed) is not bool or type(report.has_collision) is not bool:
        raise ValueError("Cờ boolean tổng hợp trong report không hợp lệ")
    if type(report.failure_reasons) is not tuple:
        raise ValueError("report.failure_reasons phải là tuple chuỗi")
    for r_idx, reason in enumerate(report.failure_reasons):
        _summary_strict_clean_str(reason, f"failure_reasons[{r_idx}]", enforce_id_chars=False)

    # 4. Validate every child ImplantPairParallelismItem strictly.
    expected_pair_count = n * (n - 1) // 2
    if type(report.pairs) is not tuple or len(report.pairs) != expected_pair_count:
        raise ValueError("report.pairs phải chứa đúng N*(N-1)/2 cặp ImplantPairParallelismItem")
    pair_fields = {f.name for f in _dc_fields(ImplantPairParallelismItem)}
    for idx, pair in enumerate(report.pairs):
        if type(pair) is not ImplantPairParallelismItem:
            raise ValueError(f"report.pairs[{idx}] phải là đúng kiểu ImplantPairParallelismItem")
        if set(object.__getattribute__(pair, "__dict__").keys()) != pair_fields:
            raise ValueError(f"report.pairs[{idx}] chứa thuộc tính lạ hoặc bị ghi đè")
        _summary_strict_clean_str(pair.implant_id_a, f"pairs[{idx}].implant_id_a")
        _summary_strict_clean_str(pair.implant_id_b, f"pairs[{idx}].implant_id_b")
        _summary_strict_clean_str(pair.spacing_status, f"pairs[{idx}].spacing_status")
        _summary_strict_real(pair.pairwise_divergence_deg, f"pairs[{idx}].pairwise_divergence_deg")
        _summary_strict_real(pair.platform_center_distance_mm, f"pairs[{idx}].platform_center_distance_mm")
        _summary_strict_real(pair.platform_edge_clearance_mm, f"pairs[{idx}].platform_edge_clearance_mm")
        _summary_strict_real(pair.vertical_step_mm, f"pairs[{idx}].vertical_step_mm")
        if (
            type(pair.collision) is not bool
            or type(pair.vertical_step_passed) is not bool
            or type(pair.passed) is not bool
        ):
            raise ValueError(f"report.pairs[{idx}] chứa cờ không phải bool thuần")

    # 5. Non-polymorphic structural validate + independent ground-truth recomputation & cross-check.
    try:
        MultiImplantParallelismReport.validate(report)
        expected = evaluate_multi_implant_parallelism_and_crestal_spacing(
            validated_inputs,
            max_straight_half_angle_deg=t_straight,
            max_angled_half_angle_deg=t_angled,
            min_inter_implant_edge_mm=t_edge,
            max_vertical_step_mm=t_vstep,
        )
    except MultiImplantError:
        raise ValueError("Báo cáo song song đa implant không vượt qua bước xác minh và tính lại độc lập") from None

    if report.implant_ids != expected.implant_ids:
        raise ValueError("report.implant_ids không khớp danh sách đã tính lại")
    if not all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
        for a, b in zip(draw_axis, expected.common_draw_axis_lps)
    ):
        raise ValueError("report.common_draw_axis_lps bị sai lệch so với nghiệm minimax độc lập")
    if not all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
        for a, b in zip(rep_divs, expected.per_implant_divergence_deg)
    ):
        raise ValueError("report.per_implant_divergence_deg không khớp giá trị tính lại")
    if (
        not math.isclose(rep_max_half, expected.max_half_angle_deg, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(rep_max_half, max(rep_divs), rel_tol=0.0, abs_tol=1e-9)
    ):
        raise ValueError("report.max_half_angle_deg mâu thuẫn với góc lệch từng implant")
    if (
        not math.isclose(rep_max_pair, expected.max_pairwise_divergence_deg, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(
            rep_max_pair, max(p.pairwise_divergence_deg for p in report.pairs), rel_tol=0.0, abs_tol=1e-9
        )
    ):
        raise ValueError("report.max_pairwise_divergence_deg mâu thuẫn với danh sách cặp")
    if (
        not math.isclose(rep_min_edge, expected.min_platform_edge_clearance_mm, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(
            rep_min_edge, min(p.platform_edge_clearance_mm for p in report.pairs), rel_tol=0.0, abs_tol=1e-9
        )
    ):
        raise ValueError("report.min_platform_edge_clearance_mm mâu thuẫn với danh sách cặp")
    if (
        not math.isclose(rep_max_vstep, expected.max_vertical_step_mm_measured, rel_tol=0.0, abs_tol=1e-9)
        or not math.isclose(
            rep_max_vstep, max(p.vertical_step_mm for p in report.pairs), rel_tol=0.0, abs_tol=1e-9
        )
    ):
        raise ValueError("report.max_vertical_step_mm_measured mâu thuẫn với danh sách cặp")
    if report.support_indices != expected.support_indices:
        raise ValueError("report.support_indices không khớp tập hỗ trợ minimax")

    for idx, (p, ep) in enumerate(zip(report.pairs, expected.pairs)):
        if p.implant_id_a != ep.implant_id_a or p.implant_id_b != ep.implant_id_b:
            raise ValueError(f"report.pairs[{idx}] sai cặp mã implant")
        if (
            not math.isclose(p.pairwise_divergence_deg, ep.pairwise_divergence_deg, rel_tol=0.0, abs_tol=1e-9)
            or not math.isclose(p.platform_center_distance_mm, ep.platform_center_distance_mm, rel_tol=0.0, abs_tol=1e-9)
            or not math.isclose(p.platform_edge_clearance_mm, ep.platform_edge_clearance_mm, rel_tol=0.0, abs_tol=1e-9)
            or not math.isclose(p.vertical_step_mm, ep.vertical_step_mm, rel_tol=0.0, abs_tol=1e-9)
        ):
            raise ValueError(f"report.pairs[{idx}] chứa số đo sai lệch so với tính toán độc lập")
        if (
            p.collision is not ep.collision
            or p.spacing_status != ep.spacing_status
            or p.vertical_step_passed is not ep.vertical_step_passed
            or p.passed is not ep.passed
        ):
            raise ValueError(f"report.pairs[{idx}] có trạng thái mâu thuẫn với kết quả tính lại")

    if (
        report.status != expected.status
        or report.angle_status != expected.angle_status
        or report.spacing_status != expected.spacing_status
        or report.vertical_step_passed is not expected.vertical_step_passed
        or report.has_collision is not expected.has_collision
        or report.failure_reasons != expected.failure_reasons
    ):
        raise ValueError("Trạng thái tổng hợp của report mâu thuẫn với kết quả xác minh độc lập")

    summary: Dict[str, Any] = {
        "label": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "frame": "CBCT_LPS",
        "units": {"distance": "mm", "angle": "deg"},
        "status": expected.status,
        "angle_status": expected.angle_status,
        "spacing_status": expected.spacing_status,
        "vertical_step_passed": bool(expected.vertical_step_passed),
        "has_collision": bool(expected.has_collision),
        "implant_count": len(expected.implants),
        "pair_count": len(expected.pairs),
        "implant_ids": list(expected.implant_ids),
        "common_draw_axis_lps": [float(c) for c in expected.common_draw_axis_lps],
        "per_implant_divergence_deg": [
            {"implant_id": imp_id, "divergence_deg": float(div)}
            for imp_id, div in zip(expected.implant_ids, expected.per_implant_divergence_deg)
        ],
        "max_half_angle_deg": float(expected.max_half_angle_deg),
        "max_pairwise_divergence_deg": float(expected.max_pairwise_divergence_deg),
        "min_platform_edge_clearance_mm": float(expected.min_platform_edge_clearance_mm),
        "max_vertical_step_mm_measured": float(expected.max_vertical_step_mm_measured),
        "thresholds": {
            "max_straight_half_angle_deg": float(expected.max_straight_half_angle_deg),
            "max_angled_half_angle_deg": float(expected.max_angled_half_angle_deg),
            "min_inter_implant_edge_mm": float(expected.min_inter_implant_edge_mm),
            "max_vertical_step_mm": (
                None if expected.max_vertical_step_mm is None else float(expected.max_vertical_step_mm)
            ),
        },
        "pairs": [
            {
                "implant_id_a": p.implant_id_a,
                "implant_id_b": p.implant_id_b,
                "pairwise_divergence_deg": float(p.pairwise_divergence_deg),
                "platform_center_distance_mm": float(p.platform_center_distance_mm),
                "platform_edge_clearance_mm": float(p.platform_edge_clearance_mm),
                "vertical_step_mm": float(p.vertical_step_mm),
                "collision": bool(p.collision),
                "spacing_status": p.spacing_status,
                "vertical_step_passed": bool(p.vertical_step_passed),
                "passed": bool(p.passed),
            }
            for p in expected.pairs
        ],
        "failure_reasons": list(expected.failure_reasons),
        "support_indices": [int(i) for i in expected.support_indices],
    }
    try:
        reject_quantitative_density(summary, _path="multi_implant_parallelism_summary")
        json.dumps(summary, allow_nan=False, ensure_ascii=False)
    except (BoneQualityError, TypeError, ValueError):
        raise ValueError("Tóm tắt song song đa implant không đạt yêu cầu JSON hữu hạn / F06") from None
    return summary
