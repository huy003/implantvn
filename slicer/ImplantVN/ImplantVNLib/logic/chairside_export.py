"""Staging and atomic publication of a single research package, without Qt."""
from __future__ import annotations

import json
import math
import struct
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable
from uuid import uuid4

from ivn.mesh_io import STL_RESEARCH_LABEL

from .guide_export_step import GuideOptions
from .workflow_gate import WorkflowGateError


def require_export(session: Any, actor: str) -> None:
    if (session.layers.mode != "clinician" or not session.is_real_case()
            or session.gate.is_intake_blocked or session.current_real_pose() is None):
        raise WorkflowGateError("Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ.")
    if not session.demo_mode:
        from .real_plan import _require_export

        _require_export(session, actor, "gói nghiên cứu")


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
    if options is not None:
        expected = "gingival" if options.gingival_curve is not None and options.edited_rim is None else "explicit"
        if (md["guide_curve"]["source"] != expected
                or bool(md.get("decimation")) != options.decimate
                or bool(md.get("hugging")) != options.hugging):
            raise ValueError("Dữ liệu máng không khớp tùy chọn đã chọn.")
        if options.edited_rim is not None:
            points = options.edited_rim.tolist()
            if points and points[0] == points[-1]:
                points.pop()  # The pipeline strips the repeated closing point.
            if md["footprint_points_lps"] != points:
                raise ValueError("Đường viền đã chỉnh không khớp với bản xuất.")
        if options.hugging and (md["hugging_parameters"]["target_gap_mm"] != md["guide_parameters"]["offset_mm"]
                                or not math.isfinite(md["hugging"]["rms_gap_mm"])
                                or not math.isfinite(md["hugging"]["initial_rms_gap_mm"])):
            raise ValueError("Không xác nhận được thông số làm khít và RMS.")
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
