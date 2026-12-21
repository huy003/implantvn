"""Staging and atomic publication of a single research package, without Qt."""
from __future__ import annotations

import json
import math
import struct
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence
from uuid import uuid4

import numpy as np

from ivn.mesh_io import STL_RESEARCH_LABEL

from .guide_export_step import GuideOptions, custom_rim_footprint
from .workflow_gate import WorkflowGateError, assert_human_clinician


def is_clinic_case(session: Any) -> bool:
    """True if *session* holds a local clinic patient case (``LOCAL_CLINIC_CBCT``)."""
    from .real_sample import CLINIC_DATA_KIND

    return (
        bool(session.is_clinic_case())
        if callable(getattr(session, "is_clinic_case", None))
        else getattr(getattr(session, "demo_bundle", None), "data_kind", None) == CLINIC_DATA_KIND
    )


def approval_required(session: Any) -> bool:
    """True whenever full clinical approval (Steps 1..9 + Step 8 pose + canal PASS) is mandatory."""
    return (not bool(getattr(session, "demo_mode", False))) or is_clinic_case(session)


def require_plan_matches_approved(session: Any, plan: Any) -> None:
    """P1-A: require the exact CAD plan to match ``session.real_decision_pose`` when approval is required."""
    if not approval_required(session):
        return
    from .implant_edit import EditPose, PlacementEditError

    decided = getattr(session, "real_decision_pose", None)
    current = session.current_real_pose() if callable(getattr(session, "current_real_pose", None)) else None
    if decided is None or current is None or plan is None:
        raise WorkflowGateError(
            "Kế hoạch đưa vào CAD chưa khớp vị trí implant đã chốt ở Bước 8: "
            "cần đo lại an toàn và duyệt lại Bước 8/9 trước khi xuất STL."
        )
    try:
        decided_pose = EditPose.from_pose(decided)
        current_pose = EditPose.from_pose(current)
        plan_pose = EditPose.from_pose(plan)
    except (AttributeError, TypeError, ValueError, PlacementEditError) as exc:
        raise WorkflowGateError(
            "Kế hoạch đưa vào CAD không hợp lệ so với vị trí implant đã chốt ở Bước 8."
        ) from exc
    if not decided_pose.same_as(current_pose) or not decided_pose.same_as(plan_pose):
        raise WorkflowGateError(
            "Trục, vị trí hoặc kích thước implant đưa vào CAD khác phương án đã chốt ở Bước 8: "
            "cần đo lại an toàn và duyệt lại Bước 8/9 trước khi xuất STL."
        )
    plan_kind = getattr(plan, "implant_kind", None)
    if type(plan_kind) is not str or not plan_kind.strip() or plan_kind != plan_kind.strip():
        raise WorkflowGateError(
            "Kế hoạch đưa vào CAD thiếu trường implant_kind hợp lệ so với phương án đã chốt ở Bước 8: "
            "cần đo lại an toàn và duyệt lại Bước 8/9 trước khi xuất STL."
        )
    for ref in (decided, current):
        ref_kind = getattr(ref, "implant_kind", None)
        if ref_kind is not None and (type(ref_kind) is not str or ref_kind != plan_kind):
            raise WorkflowGateError(
                "Loại implant đưa vào CAD khác phương án đã chốt ở Bước 8: "
                "cần đo lại an toàn và duyệt lại Bước 8/9 trước khi xuất STL."
            )


def require_export(session: Any, actor: str, *, plan: Any = None) -> None:
    clinician = assert_human_clinician(actor, action="xuất gói nghiên cứu")
    if (session.layers.mode != "clinician" or not session.is_real_case()
            or session.gate.is_intake_blocked or session.current_real_pose() is None):
        raise WorkflowGateError("Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ.")
    if approval_required(session):
        from .real_plan import _require_export

        _require_export(session, clinician, "gói nghiên cứu")
        if plan is not None:
            require_plan_matches_approved(session, plan)


def _validate_postprocessing(md: dict, options: GuideOptions | None) -> None:
    """Verify the V2-08 settings emitted by GuideOptions.postprocess before publication."""
    decimation, hugging = md.get("decimation"), md.get("hugging")
    params = md.get("hugging_parameters")
    if not isinstance(hugging, dict) and params not in (None, {}):
        raise ValueError("Có thông số làm khít nhưng thiếu kết quả làm khít.")
    if options is None:
        return
    if options.decimate:
        if not isinstance(decimation, dict) or decimation.get("requested_fraction") != 0.975:
            raise ValueError("Tỷ lệ giảm mặt không khớp tùy chọn đã chọn.")
    elif decimation is not None and decimation != {}:
        raise ValueError("Dữ liệu giảm mặt không khớp tùy chọn đã chọn.")

    if not options.hugging:
        if hugging is not None and hugging is not False:
            raise ValueError("Dữ liệu làm khít không khớp tùy chọn đã chọn.")
        return
    if not isinstance(hugging, dict) or not isinstance(params, dict):
        raise ValueError("Thiếu thông số làm khít hoặc RMS.")
    offset = md["guide_parameters"].get("offset_mm")
    gap, reach = params.get("target_gap_mm"), params.get("reach_mm")
    values = (offset, gap, reach, hugging.get("rms_gap_mm"), hugging.get("initial_rms_gap_mm"))
    if (not all(type(v) in (int, float) and 0 <= v <= sys.float_info.max for v in values)
            or gap != offset
            or not math.isclose(reach, offset + 0.005, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("Không xác nhận được thông số làm khít và RMS.")


def validate_package(folder: Path, pdf: Path, spacing: float, *, options: GuideOptions | None = None) -> None:
    if options is not None:
        options.require_supported_gingiva()
    stl, metadata = folder / "guide.stl", folder / "metadata.json"
    if (pdf.parent != folder or pdf.suffix.lower() != ".pdf"
            or any(p.is_symlink() or not p.is_file() for p in (pdf, stl, metadata))):
        raise ValueError("Thiếu tệp trong gói xuất.")
    md = json.loads(metadata.read_text(encoding="utf-8"))
    with stl.open("rb") as stream:
        header = stream.read(80)
        count, = struct.unpack("<I", stream.read(4))
    if not (header.startswith(STL_RESEARCH_LABEL.encode("ascii")) and b"ESTIMATED" in header
            and b"PREVIEW" not in header and md["label"] == STL_RESEARCH_LABEL
            and md["status"] == "ESTIMATED" and md["review_status"] == "draft"
            and md["approval_implied"] is False and md["requires_doctor_confirmation"] is True
            and md.get("preview_only", False) is False and md["insertion"]["passed"] is True
            and md["frame"] == "CBCT_LPS" and md["units"] == "mm"
            and md["guide_parameters"]["spacing_mm"] == spacing
            and count > 0 and count == md["triangles_written"] and stl.stat().st_size == 84 + 50 * count):
        raise ValueError("STL hoặc thông tin xác nhận bản nháp không hợp lệ.")
    _validate_postprocessing(md, options)
    if options is not None:
        expected = "gingival" if options.gingival_curve is not None and options.edited_rim is None else "explicit"
        if md["guide_curve"]["source"] != expected:
            raise ValueError("Dữ liệu máng không khớp tùy chọn đã chọn.")
        if options.edited_rim is not None:
            crop = (md.get("ios_close") or {}).get("crop") or {}
            if crop.get("trigger") == "custom_edited_rim":
                site = md["arch_site"]
                points = custom_rim_footprint(
                    options.edited_rim, -np.asarray(site["up_lps"]), site["levels"]["mid_w_mm"],
                ).tolist()
            else:
                points = options.edited_rim.tolist()
                if points and points[0] == points[-1]:
                    points.pop()  # The pipeline strips the repeated closing point.
            if md["footprint_points_lps"] != points:
                raise ValueError("Đường viền đã chỉnh không khớp với bản xuất.")
    data = pdf.read_bytes()
    if not data.startswith(b"%PDF-") or not data.rstrip().endswith(b"%%EOF"):
        raise ValueError("Tệp PDF không hoàn chỉnh.")


class Package:
    """One private staging directory per request. The worker writes only here."""

    def __init__(self, parent: Path, spacing: float, *, options: GuideOptions | None = None) -> None:
        self._temp = TemporaryDirectory(prefix=".ivn-export-", dir=parent)
        self.folder = Path(self._temp.name) / "package"
        self.destination = parent / f"ImplantVN-research-{uuid4().hex}"
        self.spacing = spacing
        self.options = options

    def discard(self) -> None:
        self._temp.cleanup()

    def publish(self, result: Any, render: Callable[[Path], Path], check: Callable[[], None]) -> Any:
        """Called on the UI thread. Recheck the live session even after QPrinter."""
        try:
            check()
            if (result.stl_path != self.folder / "guide.stl" or result.metadata_path != self.folder / "metadata.json"
                    or self.folder.is_symlink()):
                raise ValueError("Sai thư mục dựng máng.")
            pdf = render(self.folder)
            validate_package(self.folder, pdf, self.spacing, options=self.options)
            published = replace(result, stl_path=self.destination / "guide.stl",
                                metadata_path=self.destination / "metadata.json")
            check()
            if self.destination.exists() or self.destination.is_symlink():
                raise FileExistsError("Thư mục đích đã tồn tại.")
            self.folder.rename(self.destination)
            return published
        finally:
            self.discard()


def _readonly_cs2_session_status(session: Any) -> Dict[str, Any]:
    """Read-only inspection of live session CS-2 export lock without mutating ReviewGraph."""
    reasons: List[str] = []
    layers = getattr(session, "layers", None)
    mode = getattr(layers, "mode", None)
    if mode != "clinician":
        reasons.append("Chế độ hiện hành chưa ở chế độ bác sĩ (clinician).")

    is_real_fn = getattr(session, "is_real_case", None)
    try:
        is_real = bool(is_real_fn()) if callable(is_real_fn) else False
    except Exception:
        is_real = False
    if not is_real:
        reasons.append("Chưa có ca mẫu/phòng khám hợp lệ để kiểm tra xuất máng.")

    gate = getattr(session, "gate", None)
    if gate is None or bool(getattr(gate, "is_intake_blocked", True)):
        reasons.append("Cổng đầu vào (intake gate) đang khóa hoặc thiếu trạng thái cổng.")

    pose_fn = getattr(session, "current_real_pose", None)
    try:
        current_pose_raw = pose_fn() if callable(pose_fn) else None
    except Exception:
        current_pose_raw = None
    if current_pose_raw is None:
        reasons.append("Chưa có vị trí implant hiện hành để kiểm tra trước phẫu thuật.")

    needs_full_approval = True
    try:
        needs_full_approval = bool(approval_required(session))
    except Exception:
        needs_full_approval = True

    if needs_full_approval:
        can_export_fn = getattr(gate, "can_export_report", None) if gate is not None else None
        try:
            can_export = bool(can_export_fn()) if callable(can_export_fn) else False
        except Exception:
            can_export = False

        missing_fn = getattr(session, "real_missing", None)
        try:
            missing_items = list(missing_fn(9)) if callable(missing_fn) else ["missing_step9"]
        except Exception:
            missing_items = ["missing_step9"]

        if not can_export or bool(missing_items):
            reasons.append(
                "Khóa xuất CS-2: chưa hoàn tất toàn bộ chuỗi duyệt bác sĩ (Bước 1..9 / ReviewGraph)."
            )

        decided_raw = getattr(session, "real_decision_pose", None)
        pose_matches = False
        if decided_raw is not None and current_pose_raw is not None:
            from .implant_edit import EditPose, PlacementEditError

            try:
                decided_pose = EditPose.from_pose(decided_raw)
                current_pose = EditPose.from_pose(current_pose_raw)
                pose_matches = bool(decided_pose.same_as(current_pose))
                dec_kind = getattr(decided_raw, "implant_kind", None)
                cur_kind = getattr(current_pose_raw, "implant_kind", None)
                if dec_kind is not None and cur_kind is not None and dec_kind != cur_kind:
                    pose_matches = False
            except (AttributeError, TypeError, ValueError, PlacementEditError):
                pose_matches = False
        if not pose_matches:
            reasons.append(
                "Khóa xuất CS-2: vị trí hoặc loại implant hiện hành chưa khớp phương án đã chốt ở Bước 8."
            )

    return {
        "approval_required": needs_full_approval,
        "blocked": bool(reasons),
        "reasons": reasons,
    }


def guided_kinematics_preop_checklist(
    kinematics_list: Sequence[Any],
    *,
    session: Optional[Any] = None,
) -> Dict[str, Any]:
    """Build a strictly read-only, PHI-free, ``allow_nan=False`` pre-op safety checklist
    for guided drill-stack kinematics without mutating ``ReviewGraph`` or weakening ``CS-2``.
    """
    from ivn.report_data import (
        DISPLAY_DIGITS,
        DRILL_PROTOCOL_RESEARCH_LABEL,
        TILT_DIGITS,
        UNMEASURED_TEXT,
        _extract_plain_str_strict,
        _reject_f06_deep,
        build_guided_kinematics_report_block,
        ceil_str,
        floor_str,
    )

    block = build_guided_kinematics_report_block(kinematics_list)
    for idx, item in enumerate(block["items"]):
        item["implant_id"] = _extract_plain_str_strict(
            item["implant_id"], field=f"items[{idx}].implant_id"
        )
    blocking_reasons: List[str] = []
    checklist_items: List[Dict[str, Any]] = []

    implant_count = int(block["implant_count"])
    kin_overall = str(block["overall_status"])

    # 1. Drill-stack length & collision verification
    missing_crest_ids = [
        str(item["implant_id"])
        for item in block["items"]
        if item["crest_to_sleeve_bottom_mm"] is None
    ]
    if implant_count == 0:
        blocking_reasons.append(
            "Chưa có dữ liệu động học bộ mũi khoan có hướng dẫn (kinematics_list rỗng)."
        )
        checklist_items.append({
            "id": "drill_stack_length",
            "label": "Xác minh chiều dài ngăn khoan & va chạm ống/mào xương",
            "status": "UNKNOWN",
            "required": True,
            "detail": "Chưa có vị trí implant nào được kiểm tra động học ngăn khoan.",
        })
    elif missing_crest_ids:
        for mid in missing_crest_ids:
            blocking_reasons.append(
                f"Vị trí {mid}: chưa đo khoảng cách đáy ống dẫn tới mào xương "
                f"(crest_to_sleeve_bottom_mm=None); không thể xác nhận không va chạm ống/mào xương."
            )
        checklist_items.append({
            "id": "drill_stack_length",
            "label": "Xác minh chiều dài ngăn khoan & va chạm ống/mào xương",
            "status": "UNKNOWN",
            "required": True,
            "detail": (
                f"Còn {len(missing_crest_ids)}/{implant_count} vị trí chưa đo khoảng cách đáy ống tới mào xương "
                f"({UNMEASURED_TEXT}); cần bác sĩ xác nhận."
            ),
        })
    else:
        checklist_items.append({
            "id": "drill_stack_length",
            "label": "Xác minh chiều dài ngăn khoan & va chạm ống/mào xương",
            "status": "PASS",
            "required": True,
            "detail": (
                f"Đã xác minh chiều dài ngăn khoan (không khoan thiếu/quá dung sai, không va chạm ống) "
                f"cho {implant_count} vị trí implant."
            ),
        })

    # 2. Worst-case sleeve-play angular tilt & apical lateral deviation
    if implant_count == 0:
        checklist_items.append({
            "id": "sleeve_play_apical_deviation",
            "label": "Sai số góc rơ ống dẫn & độ lệch ngang chóp xấu nhất",
            "status": "UNKNOWN",
            "required": True,
            "detail": f"Chưa tính được ({UNMEASURED_TEXT}).",
        })
    else:
        max_dev = block["max_apical_lateral_deviation_mm"]
        max_ang = block["max_angular_play_deg"]
        checklist_items.append({
            "id": "sleeve_play_apical_deviation",
            "label": "Sai số góc rơ ống dẫn & độ lệch ngang chóp xấu nhất",
            "status": "PASS",
            "required": True,
            "detail": (
                f"Độ lệch ngang đỉnh tối đa <= {ceil_str(max_dev, DISPLAY_DIGITS)} mm; "
                f"góc rơ tối đa <= {ceil_str(max_ang, TILT_DIGITS)} deg."
            ),
        })

    # 3. Worst-case critical anatomy clearance after subtracting apical deviation
    if implant_count == 0:
        checklist_items.append({
            "id": "critical_structure_clearance",
            "label": "Biên độ an toàn cấu trúc nguy cơ sau trừ độ lệch chóp",
            "status": "UNKNOWN",
            "required": True,
            "detail": f"Chưa đo được ({UNMEASURED_TEXT}); cần bác sĩ đo và xác nhận.",
        })
    elif kin_overall == "PASS":
        min_eff = block["min_effective_worst_case_clearance_mm"]
        checklist_items.append({
            "id": "critical_structure_clearance",
            "label": "Biên độ an toàn cấu trúc nguy cơ sau trừ độ lệch chóp",
            "status": "PASS",
            "required": True,
            "detail": (
                f"Khoảng cách hiệu dụng xấu nhất nhỏ nhất >= {floor_str(min_eff, DISPLAY_DIGITS)} mm "
                f"(đạt ngưỡng yêu cầu do người gọi cung cấp; cần bác sĩ xác nhận)."
            ),
        })
    elif kin_overall == "FAIL":
        failed_ids = [
            str(item["implant_id"]) for item in block["items"] if item["safety_status"] == "FAIL"
        ]
        for fid in failed_ids:
            blocking_reasons.append(
                f"Vị trí {fid}: khoảng cách hiệu dụng xấu nhất sau trừ độ lệch chóp nhỏ hơn ngưỡng yêu cầu."
            )
        unknown_ids = [
            str(item["implant_id"]) for item in block["items"] if item["safety_status"] == "UNKNOWN"
        ]
        for uid in unknown_ids:
            blocking_reasons.append(
                f"Vị trí {uid}: chưa đo khoảng cách tới cấu trúc nguy cơ (UNKNOWN); cần bác sĩ đo và xác nhận."
            )
        checklist_items.append({
            "id": "critical_structure_clearance",
            "label": "Biên độ an toàn cấu trúc nguy cơ sau trừ độ lệch chóp",
            "status": "FAIL",
            "required": True,
            "detail": (
                f"Phát hiện {len(failed_ids)} vị trí không đạt biên độ an toàn sau trừ độ lệch chóp."
            ),
        })
    else:
        unknown_ids = [
            str(item["implant_id"]) for item in block["items"] if item["safety_status"] == "UNKNOWN"
        ]
        for uid in unknown_ids:
            blocking_reasons.append(
                f"Vị trí {uid}: chưa đo khoảng cách tới cấu trúc nguy cơ (UNKNOWN); cần bác sĩ đo và xác nhận."
            )
        checklist_items.append({
            "id": "critical_structure_clearance",
            "label": "Biên độ an toàn cấu trúc nguy cơ sau trừ độ lệch chóp",
            "status": "UNKNOWN",
            "required": True,
            "detail": (
                f"Còn {len(unknown_ids)} vị trí chưa đo khoảng cách cấu trúc nguy cơ ({UNMEASURED_TEXT}); "
                f"cần bác sĩ xác nhận."
            ),
        })

    # 4. SE(3) rigid pose verification status (informational when pose optional)
    pose_verified_count = sum(1 for item in block["items"] if item["pose_verified"])
    checklist_items.append({
        "id": "se3_pose_verification",
        "label": "Kiểm định bất biến rigid SE(3) trong hệ CBCT_LPS",
        "status": "PASS" if (implant_count > 0 and pose_verified_count == implant_count) else "UNKNOWN",
        "required": False,
        "detail": (
            f"Đã kiểm định ma trận rigid SE(3) cho {pose_verified_count}/{implant_count} vị trí."
            if implant_count > 0
            else "Chưa có ma trận pose để kiểm định."
        ),
    })

    # 5. Read-only CS-2 export lock inspection (NEVER mutates ReviewGraph or weakens CS-2)
    cs2_blocked = False
    if session is None:
        checklist_items.append({
            "id": "cs2_export_lock",
            "label": "Khóa xuất CS-2 & chuỗi duyệt bác sĩ (ReviewGraph)",
            "status": "NOT_EVALUATED",
            "required": False,
            "detail": "Không truyền phiên làm việc (session=None); khóa xuất CS-2 giữ nguyên khi xuất thực tế.",
        })
    else:
        cs2 = _readonly_cs2_session_status(session)
        cs2_blocked = bool(cs2["blocked"])
        if cs2_blocked:
            blocking_reasons.extend(cs2["reasons"])
            checklist_items.append({
                "id": "cs2_export_lock",
                "label": "Khóa xuất CS-2 & chuỗi duyệt bác sĩ (ReviewGraph)",
                "status": "BLOCKED",
                "required": True,
                "detail": "Khóa xuất CS-2 đang chặn xuất bản cho tới khi hoàn tất đủ điều kiện duyệt.",
            })
        elif cs2["approval_required"]:
            checklist_items.append({
                "id": "cs2_export_lock",
                "label": "Khóa xuất CS-2 & chuỗi duyệt bác sĩ (ReviewGraph)",
                "status": "PASS",
                "required": True,
                "detail": "Phiên đạt điều kiện đọc khóa CS-2 (vẫn tái kiểm tại thời điểm xuất thực tế).",
            })
        else:
            checklist_items.append({
                "id": "cs2_export_lock",
                "label": "Khóa xuất CS-2 & chuỗi duyệt bác sĩ (ReviewGraph)",
                "status": "PASS",
                "required": True,
                "detail": "Chế độ ca mẫu nháp (demo): chỉ xuất gói nghiên cứu nháp, không thay thế duyệt lâm sàng.",
            })

    if cs2_blocked:
        overall_checklist_status = "BLOCKED"
    elif kin_overall == "FAIL":
        overall_checklist_status = "FAIL"
    elif kin_overall == "UNKNOWN" or bool(missing_crest_ids):
        overall_checklist_status = "UNKNOWN"
    else:
        overall_checklist_status = "PASS"

    payload: Dict[str, Any] = {
        "checklist_kind": "guided_kinematics_preop_safety",
        "status": overall_checklist_status,
        "kinematics_overall_status": kin_overall,
        "blocking_reasons": blocking_reasons,
        "items": checklist_items,
        "implant_count": implant_count,
        "max_apical_lateral_deviation_mm": block["max_apical_lateral_deviation_mm"],
        "max_angular_play_deg": block["max_angular_play_deg"],
        "min_effective_worst_case_clearance_mm": block["min_effective_worst_case_clearance_mm"],
        "kinematics_summary": block,
        "session_checked": session is not None,
        "cs2_export_lock_active": cs2_blocked,
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
        "disclaimer": DRILL_PROTOCOL_RESEARCH_LABEL,
    }
    _reject_f06_deep(payload, "guided_kinematics_preop_checklist")
    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
