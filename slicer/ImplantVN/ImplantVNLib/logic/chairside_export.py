"""Staging and atomic publication of a single research package, without Qt."""
from __future__ import annotations

import json
import math
import struct
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable
from uuid import uuid4

from ivn.mesh_io import STL_RESEARCH_LABEL

from .guide_export_step import GuideOptions
from .workflow_gate import WorkflowGateError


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
    for ref in (decided, current):
        ref_kind = getattr(ref, "implant_kind", None)
        if ref_kind is not None and plan_kind is not None and ref_kind != plan_kind:
            raise WorkflowGateError(
                "Loại implant đưa vào CAD khác phương án đã chốt ở Bước 8: "
                "cần đo lại an toàn và duyệt lại Bước 8/9 trước khi xuất STL."
            )


def require_export(session: Any, actor: str, *, plan: Any = None) -> None:
    if (session.layers.mode != "clinician" or not session.is_real_case()
            or session.gate.is_intake_blocked or session.current_real_pose() is None):
        raise WorkflowGateError("Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ.")
    if approval_required(session):
        from .real_plan import _require_export

        _require_export(session, actor, "gói nghiên cứu")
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
