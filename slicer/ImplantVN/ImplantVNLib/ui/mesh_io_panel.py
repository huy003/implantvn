"""V2-46 (BSP-M8-01): Panel Qt nhập/xuất & bảng QC lưới đa định dạng STL / PLY / OBJ.

Hoạt động gắn gọn trong ngăn tùy chọn gập sẵn của shell 3D Slicer 5.8+ hoặc độc lập:
- Chọn tệp nhập/xuất ``.stl`` / ``.ply`` / ``.obj``.
- Hiển thị bảng QC đầy đủ (Euler, boundary edges, components, non-manifold edges & vertices/pinch,
  orientation, units, self-intersection, area, volume, kết luận CAD tách biệt).
- Chặn fail-closed với lưới suy biến, non-manifold, vỏ kín đảo hướng, cặp tự giao mới ở STL,
  STL chặt khi tắt SI, tọa độ không hữu hạn, định dạng lạ, symlink hoặc đường dẫn sai.
- Gắn chặt nguồn với ca hiện tại: nhập lỗi, đóng ca, đổi ca chưa refresh hoặc panel đã dispose
  đều xóa sạch trạng thái/bảng/node tạm/đường dẫn xuất và khóa nút xuất, KHÔNG tự rơi sang
  lưới khác trong bundle.
- Dùng tên sinh nội bộ, ẩn đường dẫn và tên tệp tùy ý khỏi thông báo sao chép được.
- Giữ nhãn ``ESTIMATED / RESEARCH ONLY`` và KHÔNG thay đổi ``ReviewGraph``.
"""
from __future__ import annotations

import io
import math
import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn import clinic_intake_hardening as cih
from ivn import phi_f06_guard

try:
    import qt  # type: ignore
except ImportError:
    qt = None  # type: ignore

try:
    import ctk  # type: ignore
except ImportError:
    ctk = None  # type: ignore

try:
    import slicer  # type: ignore
except ImportError:
    slicer = None  # type: ignore


def _qt_available() -> bool:
    return (
        qt is not None
        and hasattr(qt, "QGroupBox")
        and hasattr(qt, "QApplication")
        and qt.QApplication.instance() is not None
    )


def _slicer_scene_available() -> bool:
    return slicer is not None and getattr(slicer, "mrmlScene", None) is not None


from ..logic.mesh_io_step import (  # noqa: E402
    LABEL_VI,
    RESEARCH_LABEL,
    SUPPORTED_FORMATS,
    MeshExportResult,
    MeshIOStep,
    MeshIOStepError,
    MeshQCResult,
    mesh_from_mrml_model_node,
    mesh_to_mrml_model_node,
    sanitize_error_text,
)

IMPORT_FILTER = "Mesh Files (*.stl *.ply *.obj);;STL (*.stl);;PLY (*.ply);;OBJ (*.obj)"
EXPORT_FILTER = "STL (*.stl);;PLY (*.ply);;OBJ (*.obj)"
PREFLIGHT_SECTION_TITLE = "Kiểm tra tiền lâm sàng CBCT/IOS (Preflight)"
_PREFLIGHT_F06_LOCK_NOTE_VI = (
    "F06: Khóa GV_uncalibrated (chưa hiệu chuẩn HU — không suy diễn Misch D1–D4; "
    "cần bác sĩ xác nhận)."
)
_PREFLIGHT_VERDICT_LABELS_VI: Dict[str, str] = {
    "IDLE": "CHƯA KIỂM TRA",
    "PASS": "ĐẠT (PASS)",
    "WARN": "CẢNH BÁO (WARN)",
    "BLOCK": "CHẶN (BLOCK)",
}
_PREFLIGHT_VERDICT_STYLES: Dict[str, str] = {
    "IDLE": "background-color: #f1f5f9; color: #334155; font-weight: bold; padding: 4px; border: 1px solid #cbd5e1; border-radius: 3px;",
    "PASS": "background-color: #dcfce7; color: #166534; font-weight: bold; padding: 4px; border: 1px solid #86efac; border-radius: 3px;",
    "WARN": "background-color: #fef3c7; color: #92400e; font-weight: bold; padding: 4px; border: 1px solid #fcd34d; border-radius: 3px;",
    "BLOCK": "background-color: #fee2e2; color: #991b1b; font-weight: bold; padding: 4px; border: 1px solid #fca5a5; border-radius: 3px;",
}
_PREFLIGHT_CARD_STYLE = (
    "font-size: 11px; color: #1e293b; background-color: #f8fafc; "
    "padding: 5px; border: 1px solid #cbd5e1; border-radius: 3px;"
)
_F06_INFO_ONLY_WARNINGS = frozenset(
    {
        "F06_CBCT_GRAYSCALE_UNCALIBRATED",
        "PHANTOM_VERIFICATION_REQUIRED",
    }
)
_PREFLIGHT_REASON_VI: Dict[str, str] = {
    "INSUFFICIENT_SLICES": "Thiếu lát cắt DICOM (cần tối thiểu 2 lát hợp lệ để kiểm hình học 3D).",
    "NON_UNIFORM_SLICE_SPACING": "Bước lát cắt DICOM không đồng đều — cần kiểm tra lại series CBCT.",
    "MISSING_SLICE_GAP": "Phát hiện thiếu lát cắt / khoảng hở bước lát DICOM.",
    "DUPLICATE_SLICE_POSITION": "Phát hiện lát cắt DICOM trùng vị trí vật lý.",
    "GANTRY_TILT_UNSUPPORTED": "Phát hiện nghiêng gantry hoặc trượt (shear) vượt ngưỡng cho phép.",
    "INVALID_IOP": "Hướng lát ImageOrientationPatient không trực chuẩn hoặc suy biến.",
    "INVALID_PIXEL_SPACING": "PixelSpacing DICOM không hợp lệ (<= 0 hoặc thiếu).",
    "INVALID_RESCALE": "RescaleSlope/RescaleIntercept DICOM không hợp lệ.",
    "INCONSISTENT_SLICE_GEOMETRY": "Thông số hình học/series/modality không đồng nhất giữa các lát.",
    "MULTIFRAME_UNSUPPORTED": "Chưa hỗ trợ DICOM multi-frame / Enhanced CT trong kiểm preflight đơn khung.",
    "UNSUPPORTED_PIXEL_FORMAT": "Định dạng pixel DICOM không được hỗ trợ (cần ảnh xám 8/16-bit hợp lệ).",
    "PHI_FIELD_REJECTED": "Phát hiện trường định danh PHI, đường dẫn hoặc UID thô bị cấm — đã chặn fail-closed.",
    "SYMLINK_OR_REPARSE_POINT_REJECTED": "Từ chối truy cập qua symlink hoặc reparse point.",
    "UNSAFE_PATH_REJECTED": "Đường dẫn đầu vào không hợp lệ hoặc không phải tệp/thư mục thường.",
    "FILE_NOT_FOUND": "Không tìm thấy tệp hoặc thư mục đã chọn.",
    "FILE_ACCESS_DENIED": "Không có quyền truy cập tệp hoặc thư mục đã chọn.",
    "FILE_TOO_LARGE": "Kích thước tệp vượt giới hạn an toàn cho phép.",
    "FILE_READ_FAILED": "Lỗi đọc dữ liệu nhị phân tệp DICOM.",
    "PYDICOM_UNAVAILABLE": "Thiếu thư viện pydicom để đọc header DICOM từ thư mục.",
    "TOO_MANY_FILES": "Số tệp DICOM vượt ngưỡng quét an toàn của bảng preflight.",
    "SERIES_NOT_FOUND": "Không tìm thấy series đã chọn trong tập lát cắt.",
    "MULTIPLE_SERIES_SELECT_REQUIRED": "Phát hiện nhiều series DICOM — bác sĩ cần chọn tường minh một series.",
    "SUSPECT_UNIT_SCALE_NOT_MM": "Kích thước hộp bao lưới IOS ngoài miền mm hợp lệ (nghi sai đơn vị m/cm/inch/µm).",
    "REMOVED_AREA_RATIO_EXCEEDED": "Mảnh rời bị loại vượt tỷ lệ diện tích cho phép — nghi cung răng tách đôi.",
    "EMPTY_REPAIRED_MESH": "Không còn tam giác hợp lệ sau khi lọc phần tử lỗi/suy biến.",
    "NON_FINITE_GEOMETRY": "Tọa độ hoặc hình học chứa NaN / vô cực.",
    "INVALID_MESH_INPUT": "Dữ liệu lưới IOS đầu vào sai cấu trúc.",
    "INVALID_FACE_INDEX": "Chỉ số đỉnh tam giác nằm ngoài phạm vi.",
    "TOPOLOGY_CHECK_FAILED": "Không thể phân tích tô-pô lưới IOS.",
    "INVALID_SLICE_HEADER": "Header lát cắt DICOM thiếu trường bắt buộc hoặc sai kiểu.",
    "UNKNOWN_HEADER_FIELD": "Header lát cắt DICOM chứa trường ngoài danh mục cho phép.",
    "INVALID_PARAMETER": "Tham số kiểm preflight ngoài miền hợp lệ.",
    "F06_VIOLATION": "Vi phạm khóa an toàn F06 (chưa hiệu chuẩn HU).",
    "INVARIANT_VIOLATION": "Dữ liệu báo cáo preflight không đạt bất biến an toàn.",
    "MESH_LOAD_FAILED": "Không nạp được tệp lưới IOS (.stl / .ply / .obj) để kiểm preflight.",
    "INTAKE_ERROR": "Kiểm tra tiền lâm sàng thất bại (fail-closed).",
}
_PREFLIGHT_REPARSE_ATTR = int(getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400))
_PREFLIGHT_HEX64_RE = re.compile(r"\A[0-9a-fA-F]{64}\Z")
_PREFLIGHT_DOTTED_UID_RE = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+){3,}(?![A-Za-z0-9])")
_PREFLIGHT_HOST_PATH_RE = re.compile(
    r"(?:"
    r"file://[^\s\"']+"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|(?<![A-Za-z0-9_])[A-Za-z]:[/\\][^\s\"']*"
    r"|(?<!\w)~[/\\][^\s\"']*"
    r"|[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/][^\s\"']*"
    r")",
    re.IGNORECASE,
)
_PREFLIGHT_F06_CLAIM_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?\s*HU\b"
    r"|\bHU\s*[:=~]\s*[-+]?\d+(?:\.\d+)?"
    r"|\bHounsfield(?:\s+units?)?(?:\s*[:=~]?\s*[-+]?\d+(?:\.\d+)?)?\b"
    r"|\b(?:Misch(?:\s*[-:]?\s*D[1-4])?|Lekholm(?:\s*[-&/]\s*Zarb)?)\b"
    r")",
    re.IGNORECASE,
)
_PREFLIGHT_MAX_DICOM_SCAN_DEPTH = 3
_PREFLIGHT_MAX_DICOM_FILES = 2048
_BANNER_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_ERROR_STYLE = "background-color: #fee2e2; color: #991b1b; font-weight: bold; padding: 4px;"
_OK_STYLE = "background-color: #dcfce7; color: #166534; padding: 4px;"


def _qt_call_or_prop(obj: Any, attr: str, default: Any = None) -> Any:
    """Safely read a Qt member whether PythonQt exposes a property or callable method."""
    if obj is None:
        return default
    raw = getattr(obj, attr, default)
    if callable(raw):
        return raw()
    return raw


def _qt_read_checked(widget: Any, default: bool = False) -> bool:
    """Safely read a checkbox/toggle state across PyQt methods and PythonQt bool properties."""
    if widget is None:
        return default
    if hasattr(widget, "isChecked"):
        return bool(_qt_call_or_prop(widget, "isChecked", default))
    if hasattr(widget, "checked"):
        return bool(_qt_call_or_prop(widget, "checked", default))
    return default


def _qt_set_collapsed(box: Any, collapsed: bool) -> None:
    """Safely collapse/expand a ctkCollapsibleButton or checkable QGroupBox (no-op if unchanged)."""
    if box is None:
        return
    target = bool(collapsed)
    if hasattr(box, "setCollapsed") and callable(getattr(box, "setCollapsed")):
        cur = _qt_call_or_prop(box, "collapsed", None)
        if cur is None or bool(cur) != target:
            box.setCollapsed(target)
    elif hasattr(box, "collapsed"):
        try:
            if bool(box.collapsed) != target:
                box.collapsed = target
        except AttributeError:
            pass
    elif hasattr(box, "setChecked") and callable(getattr(box, "setChecked")):
        cur_chk = _qt_read_checked(box, target)
        if cur_chk != (not target):
            box.setChecked(not target)


def _qt_connect_signal(widget: Any, signal_name: str, slot: Callable[..., Any]) -> None:
    """Connect a Qt signal cleanly across PythonQt, PyQt, and minimal fake Qt widgets."""
    if widget is None:
        return
    sig = getattr(widget, signal_name, None)
    if sig is not None and callable(getattr(sig, "connect", None)):
        sig.connect(slot)
        return
    connect_fn = getattr(widget, "connect", None)
    if callable(connect_fn):
        sig_spec = {
            "clicked": "clicked()",
            "toggled": "toggled(bool)",
            "currentIndexChanged": "currentIndexChanged(int)",
        }.get(signal_name)
        if sig_spec:
            connect_fn(sig_spec, slot)


def _safe_reason_code(raw_code: Any) -> str:
    if type(raw_code) is not str:
        return "INTAKE_ERROR"
    try:
        return phi_f06_guard.validate_clean_identifier(
            raw_code,
            field_name="reason_code",
            ascii_only=True,
            max_len=64,
            allow_dicom_geometry_keys=False,
        )
    except phi_f06_guard.PhiF06GuardError:
        return "INTAKE_ERROR"


def _safe_hash_prefix(uid_hash: Any) -> str:
    if type(uid_hash) is str and _PREFLIGHT_HEX64_RE.fullmatch(uid_hash):
        return uid_hash[:12].lower()
    return ""


def sanitize_preflight_display_text(text: Any) -> str:
    """Sanitize dynamic preflight text using ``ivn.phi_f06_guard`` (zero PHI/path/UID echo)."""
    if text is None:
        return ""
    raw = str(text).replace("\r", " ").replace("\n", " ").strip()
    if not raw:
        return ""
    raw = _PREFLIGHT_HOST_PATH_RE.sub("<đường dẫn đã ẩn>", raw)
    raw = _PREFLIGHT_DOTTED_UID_RE.sub("<UID đã ẩn>", raw)
    raw = sanitize_error_text(raw)
    raw = _PREFLIGHT_F06_CLAIM_RE.sub("<F06 đã ẩn>", raw)
    if phi_f06_guard.has_explicit_phi_text(raw) or phi_f06_guard.has_dicom_numeric_tag(raw):
        return "<PHI đã ẩn>"
    return raw


def _safe_warning_codes(raw_codes: Sequence[Any]) -> Tuple[str, ...]:
    out: List[str] = []
    for code in raw_codes:
        if type(code) is not str:
            continue
        try:
            clean = phi_f06_guard.validate_clean_identifier(
                code,
                field_name="warning_code",
                ascii_only=True,
                max_len=64,
                allow_dicom_geometry_keys=False,
            )
        except phi_f06_guard.PhiF06GuardError:
            continue
        if clean not in out:
            out.append(clean)
    return tuple(out)


def _format_warning_vi_lines(codes: Sequence[str], texts_vi: Sequence[Any]) -> Tuple[str, ...]:
    lines: List[str] = []
    for idx, raw_vi in enumerate(texts_vi):
        code = codes[idx] if idx < len(codes) else ""
        if code in _F06_INFO_ONLY_WARNINGS:
            continue
        cleaned = sanitize_preflight_display_text(raw_vi)
        if not cleaned:
            continue
        line = f"• [{code}] {cleaned}" if code else f"• {cleaned}"
        if line not in lines:
            lines.append(line)
    return tuple(lines)


def _safe_candidate_line_vi(candidate: Any, *, selected_hash: Optional[str] = None) -> str:
    prefix = _safe_hash_prefix(getattr(candidate, "series_uid_hash", None)) or "không-hash"
    n_sl = int(getattr(candidate, "n_slices", 0))
    rows = int(getattr(candidate, "rows", 0))
    cols = int(getattr(candidate, "cols", 0))
    mod = _safe_reason_code(getattr(candidate, "modality", "UNKNOWN"))
    vfam = _safe_reason_code(getattr(candidate, "vendor_family", "unknown"))
    mb = float(getattr(candidate, "estimated_volume_bytes_f32", 0)) / (1024.0 * 1024.0)
    cand_tag = "3D" if bool(getattr(candidate, "is_3d_candidate", False)) else "non-3D"
    mark = "[Chọn] " if (selected_hash and getattr(candidate, "series_uid_hash", None) == selected_hash) else ""
    return f"{mark}{mod}/{vfam} · {n_sl} lát · {rows}×{cols} · {mb:.1f} MB · {cand_tag} · #{prefix}"


@dataclass(frozen=True)
class IntakePreflightVerdict:
    """Zero-PHI, read-only UI verdict summary for CBCT DICOM or IOS mesh preflight."""

    verdict: str
    kind: str
    headline_vi: str
    metrics_lines: Tuple[str, ...]
    warnings_vi: Tuple[str, ...]
    warning_codes: Tuple[str, ...]
    f06_note_vi: str
    reason_code: str = ""
    can_apply_repair: bool = False
    series_candidates: Tuple[Any, ...] = ()
    selected_series_uid_hash: Optional[str] = None

    def format_badge_text(self) -> str:
        lbl = _PREFLIGHT_VERDICT_LABELS_VI.get(self.verdict, "CHƯA KIỂM TRA")
        kind_tag = {"dicom": "CBCT/DICOM", "ios": "IOS/Lưới"}.get(self.kind, "Tiền lâm sàng")
        return f"Preflight {kind_tag}: {lbl}"

    def format_card_text(self) -> str:
        parts: List[str] = [self.headline_vi]
        parts.extend(self.metrics_lines)
        if self.warnings_vi:
            parts.append("Cảnh báo:")
            parts.extend(self.warnings_vi)
        if self.f06_note_vi:
            parts.append(self.f06_note_vi)
        parts.append("Trạng thái duyệt: draft_ai · ESTIMATED · cần bác sĩ xác nhận.")
        return "\n".join(parts)


def idle_preflight_verdict() -> IntakePreflightVerdict:
    return IntakePreflightVerdict(
        verdict="IDLE",
        kind="none",
        headline_vi="Chưa chạy kiểm tra tiền lâm sàng CBCT/IOS.",
        metrics_lines=(),
        warnings_vi=(),
        warning_codes=(),
        f06_note_vi=_PREFLIGHT_F06_LOCK_NOTE_VI,
    )


def format_intake_block_verdict(exc: Exception, *, kind: str = "none") -> IntakePreflightVerdict:
    """Convert a ``ClinicIntakeError`` or load error into a zero-PHI ``BLOCK`` verdict."""
    if isinstance(exc, cih.ClinicIntakeError):
        code = _safe_reason_code(exc.reason_code)
    else:
        code = "MESH_LOAD_FAILED" if kind == "ios" else "INTAKE_ERROR"
    detail_vi = _PREFLIGHT_REASON_VI.get(code)
    if detail_vi is None:
        detail_vi = sanitize_preflight_display_text(exc) or _PREFLIGHT_REASON_VI["INTAKE_ERROR"]
    safe_kind = kind if kind in ("dicom", "ios") else "none"
    return IntakePreflightVerdict(
        verdict="BLOCK",
        kind=safe_kind,
        headline_vi=f"BỊ CHẶN [{code}]: {detail_vi}",
        metrics_lines=(),
        warnings_vi=(),
        warning_codes=(code,),
        f06_note_vi=_PREFLIGHT_F06_LOCK_NOTE_VI,
        reason_code=code,
        can_apply_repair=False,
    )


def format_cbct_preflight_verdict(
    report: cih.CbctSeriesPreflightReport,
    *,
    series_candidates: Sequence[Any] = (),
) -> IntakePreflightVerdict:
    """Format a ``CbctSeriesPreflightReport`` into a zero-PHI UI verdict."""
    codes = _safe_warning_codes(report.warnings)
    actionable_codes = tuple(c for c in codes if c not in _F06_INFO_ONLY_WARNINGS)
    warnings_vi = _format_warning_vi_lines(codes, report.warnings_vi)
    verdict = "WARN" if actionable_codes else "PASS"

    sx, sy, sz = report.spacing_mm
    uid_prefix = _safe_hash_prefix(report.series_uid_hash)
    hdr_suffix = f" · series #{uid_prefix}" if uid_prefix else ""
    order_txt = (
        "đã sắp lại (đảo ngược)"
        if report.was_reversed
        else ("đã sắp lại theo Z vật lý" if report.was_reordered else "đúng thứ tự Z")
    )
    headline = (
        f"CBCT/DICOM {report.modality}/{report.vendor_family}: {report.n_slices} lát "
        f"({report.rows}×{report.cols}){hdr_suffix}"
    )
    metrics = (
        f"Spacing (LPS): {sx:.3f} × {sy:.3f} × {sz:.3f} mm (dz {report.min_dz_mm:.3f}–{report.max_dz_mm:.3f} mm)",
        f"Đều lát: jitter {report.spacing_rel_jitter * 100.0:.1f}% · gap ratio {report.max_gap_ratio:.3f} · bất đẳng hướng {report.anisotropy_ratio:.2f}×",
        f"Gantry tilt: {report.gantry_tilt_deg:.2f}° · shear cos {report.max_shear_cos:.4g}",
        f"Hướng (CBCT_LPS): sai số trực chuẩn {report.max_orthonormality_error:.2e} · thứ tự: {order_txt}",
        f"Rescale đầy đủ: {'Có' if report.rescale_present_all_slices else 'Thiếu'} · hiệu chuẩn: {report.intensity_calibration_status}",
    )
    return IntakePreflightVerdict(
        verdict=verdict,
        kind="dicom",
        headline_vi=headline,
        metrics_lines=metrics,
        warnings_vi=warnings_vi,
        warning_codes=codes,
        f06_note_vi=_PREFLIGHT_F06_LOCK_NOTE_VI,
        reason_code="",
        can_apply_repair=False,
        series_candidates=tuple(series_candidates),
        selected_series_uid_hash=report.series_uid_hash,
    )


def format_ios_preflight_verdict(
    report: cih.IosPreflightReport,
    *,
    applied: bool = False,
    is_preview: bool = True,
) -> IntakePreflightVerdict:
    """Format an ``IosPreflightReport`` into a zero-PHI UI verdict with before/after metrics."""
    codes = _safe_warning_codes(report.warnings)
    warnings_vi = _format_warning_vi_lines(codes, report.warnings_vi)
    verdict = "PASS" if report.status == "PASS" else "WARN"
    dx, dy, dz = report.bbox_size_mm
    if applied:
        mode_tag = "ĐÃ ÁP DỤNG BẢN SỬA (không phá hủy)"
    elif is_preview:
        mode_tag = "Xem trước sửa không phá hủy"
    else:
        mode_tag = "Kết quả kiểm preflight"
    si_txt = (
        "chưa kiểm / không xác định (None)"
        if report.self_intersection_count is None
        else str(int(report.self_intersection_count))
    )
    vol_txt = (
        "—"
        if report.signed_volume_mm3 is None
        else f"{report.signed_volume_mm3:.2f} mm³"
    )
    wt_txt = "Kín" if report.is_watertight else f"Hở ({report.n_boundary_loops} vòng biên, {report.n_boundary_edges} cạnh)"
    flip_txt = "Có (đã đảo chiều lưới kín)" if report.winding_flipped else "Không"
    metrics = (
        f"Đỉnh/Mặt: V {report.input_vertices}→{report.output_vertices} · F {report.input_faces}→{report.output_faces}",
        f"Hộp bao (mm): {dx:.2f} × {dy:.2f} × {dz:.2f} mm · Diện tích: {report.surface_area_mm2:.2f} mm²",
        f"Loại lỗi: NaN V={report.removed_nonfinite_vertices}, F={report.removed_nonfinite_faces} · suy biến={report.removed_degenerate_faces} (trùng={report.removed_repeated_vertex_faces}, S=0={report.removed_zero_area_faces})",
        f"Mảnh rời đã tách: {report.removed_fragments_count}/{report.n_components_initial} ({report.removed_area_ratio * 100.0:.2f}% diện tích)",
        f"Tô-pô: {wt_txt} · cạnh non-manifold={report.non_manifold_edges} · mâu thuẫn hướng={report.inconsistent_edges}",
        f"Tự giao: {si_txt} · đảo pháp tuyến={flip_txt} · V={vol_txt}",
    )
    return IntakePreflightVerdict(
        verdict=verdict,
        kind="ios",
        headline_vi=f"IOS/Lưới ({mode_tag}): {sanitize_preflight_display_text(report.status_vi)}",
        metrics_lines=metrics,
        warnings_vi=warnings_vi,
        warning_codes=codes,
        f06_note_vi="",
        reason_code="",
        can_apply_repair=True,
    )


def _is_macos_system_alias(parent: Path) -> bool:
    return sys.platform == "darwin" and parent.is_absolute() and str(parent) in ("/var", "/tmp", "/etc")


def _path_is_symlink_or_reparse(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    is_junc = getattr(path, "is_junction", None)
    if callable(is_junc):
        try:
            if bool(is_junc()):
                return True
        except OSError:
            return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    attrs = int(getattr(st, "st_file_attributes", 0) or 0)
    return bool(attrs & _PREFLIGHT_REPARSE_ATTR) or stat.S_ISLNK(st.st_mode)


def _assert_safe_dicom_dir(raw_dir: Any) -> Path:
    try:
        raw = os.fspath(raw_dir)
    except TypeError:
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn thư mục DICOM không hợp lệ") from None
    if isinstance(raw, bytes) or type(raw) is not str or not raw.strip() or "\x00" in raw:
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn thư mục DICOM rỗng hoặc sai kiểu")
    candidate = Path(raw)
    for node in (candidate, *candidate.parents):
        if node in (Path("."), Path("..")) or _is_macos_system_alias(node):
            continue
        if _path_is_symlink_or_reparse(node):
            raise cih.ClinicIntakeError(
                "SYMLINK_OR_REPARSE_POINT_REJECTED",
                "Từ chối quét thư mục DICOM chứa symlink hoặc reparse point",
            )
    try:
        st = os.lstat(candidate)
    except FileNotFoundError:
        raise cih.ClinicIntakeError("FILE_NOT_FOUND", "Không tìm thấy thư mục DICOM") from None
    except PermissionError:
        raise cih.ClinicIntakeError("FILE_ACCESS_DENIED", "Không có quyền truy cập thư mục DICOM") from None
    except OSError:
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Không truy cập được thư mục DICOM") from None
    if not stat.S_ISDIR(st.st_mode):
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn đã chọn không phải thư mục")
    return candidate


def preflight_dicom_headers(
    headers: Sequence[Any],
    *,
    selected_series_uid_hash: Optional[str] = None,
) -> Tuple[IntakePreflightVerdict, Optional[cih.CbctSeriesPreflightReport]]:
    """Run ``list_cbct_series_candidates`` + ``audit_cbct_dicom_series`` without silently auto-picking."""
    try:
        candidates = cih.list_cbct_series_candidates(headers)
        if len(candidates) >= 2 and selected_series_uid_hash is None:
            lines = tuple(_safe_candidate_line_vi(c) for c in candidates[:8])
            if len(candidates) > 8:
                lines = lines + (f"… và {len(candidates) - 8} series khác.",)
            verdict = IntakePreflightVerdict(
                verdict="WARN",
                kind="dicom",
                headline_vi=_PREFLIGHT_REASON_VI["MULTIPLE_SERIES_SELECT_REQUIRED"],
                metrics_lines=lines,
                warnings_vi=(),
                warning_codes=("MULTIPLE_SERIES_SELECT_REQUIRED",),
                f06_note_vi=_PREFLIGHT_F06_LOCK_NOTE_VI,
                reason_code="MULTIPLE_SERIES_SELECT_REQUIRED",
                can_apply_repair=False,
                series_candidates=candidates,
                selected_series_uid_hash=None,
            )
            return verdict, None
        eff_hash = selected_series_uid_hash
        if eff_hash is None and len(candidates) == 1:
            eff_hash = candidates[0].series_uid_hash
        report = cih.audit_cbct_dicom_series(headers, selected_series_uid_hash=eff_hash)
        return format_cbct_preflight_verdict(report, series_candidates=candidates), report
    except cih.ClinicIntakeError as exc:
        return format_intake_block_verdict(exc, kind="dicom"), None


def preflight_dicom_folder(
    folder_path: Any,
    *,
    selected_series_uid_hash: Optional[str] = None,
    max_slices: int = _PREFLIGHT_MAX_DICOM_FILES,
) -> Tuple[IntakePreflightVerdict, Optional[cih.CbctSeriesPreflightReport], List[cih.DicomSliceHeader]]:
    """Safely scan a local DICOM folder (no symlink follow, zero path/PHI echo, header-only read)."""
    headers: List[cih.DicomSliceHeader] = []
    try:
        root_dir = _assert_safe_dicom_dir(folder_path)
        try:
            import pydicom  # type: ignore
            from pydicom.errors import InvalidDicomError  # type: ignore
        except ImportError:
            raise cih.ClinicIntakeError("PYDICOM_UNAVAILABLE", "Chưa cài đặt pydicom") from None

        stack: List[Tuple[Path, int]] = [(root_dir, 0)]
        scanned_files = 0
        while stack:
            cur_dir, depth = stack.pop()
            try:
                with os.scandir(cur_dir) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except PermissionError:
                raise cih.ClinicIntakeError("FILE_ACCESS_DENIED", "Không có quyền đọc thư mục DICOM") from None
            except OSError:
                raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Không quét được thư mục DICOM") from None
            subdirs: List[Tuple[Path, int]] = []
            for entry in entries:
                entry_path = Path(entry.path)
                if _path_is_symlink_or_reparse(entry_path):
                    raise cih.ClinicIntakeError(
                        "SYMLINK_OR_REPARSE_POINT_REJECTED",
                        "Từ chối đọc symlink hoặc reparse point trong thư mục DICOM",
                    )
                if entry.is_dir(follow_symlinks=False):
                    if depth < _PREFLIGHT_MAX_DICOM_SCAN_DEPTH:
                        subdirs.append((entry_path, depth + 1))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                low_name = entry.name.lower()
                if low_name in ("dicomdir", ".ds_store", "thumbs.db", "desktop.ini"):
                    continue
                scanned_files += 1
                if scanned_files > max_slices:
                    raise cih.ClinicIntakeError("TOO_MANY_FILES", "Số tệp trong thư mục DICOM vượt giới hạn quét")
                raw_bytes = cih.read_dicom_bytes_safe(entry_path)
                try:
                    ds = pydicom.dcmread(io.BytesIO(raw_bytes), stop_before_pixels=True)
                except (InvalidDicomError, EOFError, ValueError, TypeError):
                    continue
                if ds.get("ImagePositionPatient", None) is None:
                    continue
                headers.append(cih.slice_header_from_pydicom(ds))
            stack.extend(reversed(subdirs))

        if not headers:
            raise cih.ClinicIntakeError("INSUFFICIENT_SLICES", "Không tìm thấy lát cắt DICOM hợp lệ trong thư mục")
        verdict, report = preflight_dicom_headers(
            headers,
            selected_series_uid_hash=selected_series_uid_hash,
        )
        return verdict, report, headers
    except cih.ClinicIntakeError as exc:
        return format_intake_block_verdict(exc, kind="dicom"), None, headers


def preflight_ios_mesh_arrays(
    vertices: Any,
    faces: Any,
    *,
    check_self_intersections: bool = True,
    is_preview: bool = True,
) -> Tuple[
    IntakePreflightVerdict,
    Optional[cih.IosPreflightReport],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """Run non-destructive IOS preflight/repair without mutating caller arrays."""
    try:
        report, rep_v, rep_f = cih.preflight_and_repair_ios_mesh(
            vertices,
            faces,
            check_self_intersections=bool(check_self_intersections),
        )
        verdict = format_ios_preflight_verdict(report, applied=False, is_preview=is_preview)
        return verdict, report, rep_v, rep_f
    except cih.ClinicIntakeError as exc:
        return format_intake_block_verdict(exc, kind="ios"), None, None, None
    except (ValueError, TypeError, OverflowError) as exc:
        return format_intake_block_verdict(exc, kind="ios"), None, None, None


def _assert_safe_ios_file(raw_path: Any) -> Path:
    """Reject symlinks, reparse points, directories, and non-regular IOS files with zero path echo."""
    try:
        raw = os.fspath(raw_path)
    except TypeError:
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn tệp lưới IOS không hợp lệ") from None
    if isinstance(raw, bytes) or type(raw) is not str or not raw.strip() or "\x00" in raw:
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn tệp lưới IOS rỗng hoặc sai kiểu")
    if raw.endswith(("/", "\\")):
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn đã chọn không phải tệp thường")
    candidate = Path(raw)
    to_check = [candidate]
    if not candidate.is_absolute():
        to_check.append(Path.cwd() / candidate)
    for base in to_check:
        for node in (base, *base.parents):
            if node in (Path("."), Path("..")) or _is_macos_system_alias(node):
                continue
            if _path_is_symlink_or_reparse(node):
                raise cih.ClinicIntakeError(
                    "SYMLINK_OR_REPARSE_POINT_REJECTED",
                    "Từ chối đọc tệp lưới IOS qua symlink hoặc reparse point",
                )
    try:
        st = os.lstat(candidate)
    except FileNotFoundError:
        raise cih.ClinicIntakeError("FILE_NOT_FOUND", "Không tìm thấy tệp lưới IOS") from None
    except PermissionError:
        raise cih.ClinicIntakeError("FILE_ACCESS_DENIED", "Không có quyền đọc tệp lưới IOS") from None
    except OSError:
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Không truy cập được tệp lưới IOS") from None
    if stat.S_ISLNK(st.st_mode) or (int(getattr(st, "st_file_attributes", 0) or 0) & _PREFLIGHT_REPARSE_ATTR):
        raise cih.ClinicIntakeError(
            "SYMLINK_OR_REPARSE_POINT_REJECTED",
            "Từ chối đọc tệp lưới IOS qua symlink hoặc reparse point",
        )
    if not stat.S_ISREG(st.st_mode):
        raise cih.ClinicIntakeError("UNSAFE_PATH_REJECTED", "Đường dẫn tệp lưới IOS không phải tệp thường")
    return candidate


def load_ios_mesh_for_preflight(path: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Load an IOS mesh file (non-strict so degenerate triangles reach repair) with zero path echo."""
    from ivn.mesh_io import MeshIOError, load_mesh

    safe_path = _assert_safe_ios_file(path)
    try:
        verts, faces = load_mesh(safe_path, strict=False)
    except MeshIOError as exc:
        low = str(exc).lower()
        if "symbolic link" in low:
            raise cih.ClinicIntakeError("SYMLINK_OR_REPARSE_POINT_REJECTED", "Từ chối symlink") from None
        if "not found" in low:
            raise cih.ClinicIntakeError("FILE_NOT_FOUND", "Không tìm thấy tệp lưới IOS") from None
        if "non-finite" in low or "nan or infinite" in low:
            raise cih.ClinicIntakeError("NON_FINITE_GEOMETRY", "Tệp lưới chứa tọa độ NaN/Inf") from None
        raise cih.ClinicIntakeError("MESH_LOAD_FAILED", "Không nạp được tệp lưới IOS") from None
    except PermissionError:
        raise cih.ClinicIntakeError("FILE_ACCESS_DENIED", "Không có quyền đọc tệp lưới IOS") from None
    except OSError:
        raise cih.ClinicIntakeError("MESH_LOAD_FAILED", "Lỗi đọc tệp lưới IOS") from None
    return np.array(verts, dtype=np.float64, copy=True), np.array(faces, dtype=np.int64, copy=True)


_BANNER_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_ERROR_STYLE = "background-color: #fee2e2; color: #991b1b; font-weight: bold; padding: 4px;"
_OK_STYLE = "background-color: #dcfce7; color: #166534; padding: 4px;"


def _session_case_token(session: Any) -> Optional[Tuple[Any, ...]]:
    """Định danh duy nhất của phiên ca hiện tại (đổi ngay khi đóng ca hoặc mở ca mới)."""
    if session is None:
        return None
    gate = getattr(session, "gate", None)
    bundle = getattr(session, "demo_bundle", None)
    return (
        id(gate),
        id(bundle) if bundle is not None else None,
        getattr(bundle, "case_key", None) if bundle is not None else None,
        getattr(bundle, "case_id", None) if bundle is not None else getattr(session, "case_id", ""),
    )


class MeshIOPanel:
    """Panel Qt gọn cho nhập/xuất & kiểm chứng QC lưới STL / PLY / OBJ."""

    @staticmethod
    def available(session: Any) -> bool:
        """Chỉ mở trong shell khi có ca đang mở ở chế độ bác sĩ và hồ sơ không bị khóa."""
        if session is None:
            return False
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        return (
            getattr(session, "demo_bundle", None) is not None
            and getattr(layers, "mode", None) == "clinician"
            and getattr(gate, "is_intake_blocked", None) is False
        )

    def __init__(
        self,
        session: Any = None,
        shell_refresh: Optional[Callable[[], None]] = None,
        parent: Any = None,
    ) -> None:
        self.session = session
        self._shell_refresh = shell_refresh
        self._parent = parent
        self.step = MeshIOStep()
        self.import_path_provider: Optional[Callable[[], Optional[str]]] = None
        self.export_path_provider: Optional[Callable[[], Optional[str]]] = None
        self.dicom_folder_provider: Optional[Callable[[], Optional[str]]] = None

        self._bound_case: Optional[Tuple[Any, ...]] = _session_case_token(session)
        self._source_case_token: Optional[Tuple[Any, ...]] = None
        self._source_invalidated: bool = False
        self._prefer_last_import: bool = False
        self._prefer_repaired_mesh: bool = False
        self._repaired_case_token: Optional[Tuple[Any, ...]] = None
        self._disposed: bool = False
        init_meshes = getattr(getattr(session, "demo_bundle", None), "meshes", None) or []
        self._selected_bundle_index: Optional[int] = 0 if init_meshes else None

        self.last_import: Optional[MeshQCResult] = None
        self.last_export: Optional[MeshExportResult] = None
        self.last_qc: Optional[MeshQCResult] = None
        self.last_error: Optional[str] = None
        self.last_preflight_verdict: Optional[IntakePreflightVerdict] = idle_preflight_verdict()
        self.last_cbct_preflight: Optional[cih.CbctSeriesPreflightReport] = None
        self.last_ios_preflight: Optional[cih.IosPreflightReport] = None
        self.last_repaired_mesh: Optional[Tuple[np.ndarray, np.ndarray]] = None
        self._preflight_preview: Optional[
            Tuple[cih.IosPreflightReport, np.ndarray, np.ndarray, Optional[Tuple[Any, ...]]]
        ] = None
        self._preflight_series_headers: Optional[List[cih.DicomSliceHeader]] = None
        self._preflight_series_candidates: Tuple[Any, ...] = ()
        self._preflight_selected_series_hash: Optional[str] = None
        self.preflight_expanded: bool = False
        self._imported_nodes: List[Any] = []
        self._qc_rows: List[Tuple[str, str]] = []
        self._strict_default: bool = True
        self._selfint_default: bool = True

        self.widget: Any = None
        self.banner_label: Any = None
        self.import_path_edit: Any = None
        self.import_browse_button: Any = None
        self.import_button: Any = None
        self.model_selector: Any = None
        self.bundle_mesh_combo: Any = None
        self.format_combo: Any = None
        self.export_path_edit: Any = None
        self.export_browse_button: Any = None
        self.export_button: Any = None
        self.inspect_button: Any = None
        self.strict_checkbox: Any = None
        self.selfint_checkbox: Any = None
        self.qc_table: Any = None
        self.status_label: Any = None
        self.preflight_box: Any = None
        self.preflight_toggle_button: Any = None
        self.preflight_body: Any = None
        self.preflight_badge_label: Any = None
        self.preflight_summary_label: Any = None
        self.preflight_dicom_button: Any = None
        self.preflight_series_combo: Any = None
        self.preflight_preview_repair_button: Any = None
        self.preflight_apply_repair_button: Any = None
        self.preflight_revert_repair_button: Any = None

        if _qt_available():
            self._build()
            self.refresh()

    def active(self) -> bool:
        """True nếu panel vẫn gắn đúng với ca ban đầu và chưa bị đóng/hủy."""
        if self._disposed:
            return False
        if self.session is None:
            return True
        return self.available(self.session) and _session_case_token(self.session) == self._bound_case

    def _build(self) -> None:
        box = qt.QGroupBox("Nhập / Xuất & QC lưới đa định dạng (STL / PLY / OBJ)", self._parent)
        lay = qt.QVBoxLayout(box)

        self.banner_label = qt.QLabel(LABEL_VI)
        self.banner_label.setTextFormat(qt.Qt.PlainText)
        self.banner_label.setWordWrap(True)
        self.banner_label.setStyleSheet(_BANNER_STYLE)
        lay.addWidget(self.banner_label)

        opts = qt.QHBoxLayout()
        self.strict_checkbox = qt.QCheckBox("QC chặt (chặn mặt suy biến / non-manifold)")
        self.strict_checkbox.setChecked(True)
        self.selfint_checkbox = qt.QCheckBox("Kiểm tự giao")
        self.selfint_checkbox.setChecked(True)
        opts.addWidget(self.strict_checkbox)
        opts.addWidget(self.selfint_checkbox)
        lay.addLayout(opts)

        imp_row = qt.QHBoxLayout()
        self.import_path_edit = qt.QLineEdit()
        self.import_path_edit.setPlaceholderText("Đường dẫn tệp nhập (.stl / .ply / .obj)")
        self.import_browse_button = qt.QPushButton("Chọn tệp…")
        self.import_browse_button.clicked.connect(lambda _c=False: self.on_browse_import())
        self.import_button = qt.QPushButton("Nhập lưới")
        self.import_button.clicked.connect(lambda _c=False: self.on_import_clicked())
        imp_row.addWidget(self.import_path_edit)
        imp_row.addWidget(self.import_browse_button)
        imp_row.addWidget(self.import_button)
        lay.addLayout(imp_row)

        form = qt.QFormLayout()
        if _slicer_scene_available() and hasattr(slicer, "qMRMLNodeComboBox"):
            combo = slicer.qMRMLNodeComboBox()
            combo.nodeTypes = ["vtkMRMLModelNode"]
            combo.noneEnabled = True
            combo.selectNodeUponCreation = False
            combo.addEnabled = False
            combo.removeEnabled = False
            combo.setMRMLScene(slicer.mrmlScene)
            combo.connect("currentNodeChanged(vtkMRMLNode*)", self._on_mrml_selection_changed)
            self.model_selector = combo
            form.addRow("Node MRML cần xuất/QC", combo)

        self.bundle_mesh_combo = qt.QComboBox()
        self.bundle_mesh_combo.currentIndexChanged.connect(self._on_bundle_selection_changed)
        form.addRow("Hoặc lưới ca hiện tại", self.bundle_mesh_combo)

        self.format_combo = qt.QComboBox()
        for ext in SUPPORTED_FORMATS:
            self.format_combo.addItem(ext.upper().lstrip("."), ext)
        form.addRow("Định dạng xuất", self.format_combo)
        lay.addLayout(form)

        exp_row = qt.QHBoxLayout()
        self.export_path_edit = qt.QLineEdit()
        self.export_path_edit.setPlaceholderText("Đường dẫn tệp xuất (.stl / .ply / .obj)")
        self.export_browse_button = qt.QPushButton("Lưu tới…")
        self.export_browse_button.clicked.connect(lambda _c=False: self.on_browse_export())
        self.export_button = qt.QPushButton("Xuất & Kiểm Roundtrip")
        self.export_button.clicked.connect(lambda _c=False: self.on_export_clicked())
        exp_row.addWidget(self.export_path_edit)
        exp_row.addWidget(self.export_browse_button)
        exp_row.addWidget(self.export_button)
        lay.addLayout(exp_row)

        self.inspect_button = qt.QPushButton("Kiểm QC lưới đang chọn")
        self.inspect_button.clicked.connect(lambda _c=False: self.on_inspect_clicked())
        lay.addWidget(self.inspect_button)

        self.qc_table = qt.QTableWidget(0, 2)
        self.qc_table.setHorizontalHeaderLabels(["Chỉ số QC", "Giá trị"])
        self.qc_table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.qc_table.horizontalHeader().setStretchLastSection(True)
        self.qc_table.setMinimumHeight(210)
        lay.addWidget(self.qc_table)

        self.status_label = qt.QLabel(f"Sẵn sàng · {RESEARCH_LABEL}")
        self.status_label.setTextFormat(qt.Qt.PlainText)
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)

        self._build_preflight_section(lay)

        self.widget = box

    def _build_preflight_section(self, parent_layout: Any) -> None:
        """Compact, default-collapsed, 374px-safe CBCT/IOS preflight & auto-repair card."""
        use_ctk = ctk is not None and hasattr(ctk, "ctkCollapsibleButton")
        if use_ctk:
            pf_box = ctk.ctkCollapsibleButton()
            pf_box.text = PREFLIGHT_SECTION_TITLE
            _qt_set_collapsed(pf_box, True)
            _qt_connect_signal(pf_box, "toggled", lambda checked=False: self.set_preflight_expanded(bool(checked)))
            body_lay = qt.QVBoxLayout(pf_box)
            self.preflight_box = pf_box
            self.preflight_body = pf_box
            parent_layout.addWidget(pf_box)
        else:
            pf_box = qt.QGroupBox(PREFLIGHT_SECTION_TITLE)
            if callable(getattr(pf_box, "setCheckable", None)):
                pf_box.setCheckable(True)
            _qt_set_collapsed(pf_box, True)
            _qt_connect_signal(pf_box, "toggled", lambda checked=False: self.set_preflight_expanded(bool(checked)))
            outer_lay = qt.QVBoxLayout(pf_box)
            body = qt.QWidget(pf_box) if hasattr(qt, "QWidget") else None
            if body is not None:
                body.setVisible(False)
                outer_lay.addWidget(body)
                body_lay = qt.QVBoxLayout(body)
                self.preflight_body = body
            else:
                body_lay = outer_lay
                self.preflight_body = pf_box
            self.preflight_box = pf_box
            parent_layout.addWidget(pf_box)

        self.preflight_badge_label = qt.QLabel()
        self.preflight_badge_label.setObjectName("ivnMeshIOPreflightBadge")
        self.preflight_badge_label.setTextFormat(qt.Qt.PlainText)
        self.preflight_badge_label.setWordWrap(True)
        body_lay.addWidget(self.preflight_badge_label)

        self.preflight_dicom_button = qt.QPushButton("Kiểm tra DICOM (CBCT)…")
        self.preflight_dicom_button.setObjectName("ivnMeshIOPreflightDicomBtn")
        _qt_connect_signal(self.preflight_dicom_button, "clicked", lambda _c=False: self.run_dicom_preflight())
        body_lay.addWidget(self.preflight_dicom_button)

        self.preflight_series_combo = qt.QComboBox()
        self.preflight_series_combo.setObjectName("ivnMeshIOPreflightSeriesCombo")
        self.preflight_series_combo.setVisible(False)
        _qt_connect_signal(self.preflight_series_combo, "currentIndexChanged", self._on_preflight_series_changed)
        body_lay.addWidget(self.preflight_series_combo)

        self.preflight_preview_repair_button = qt.QPushButton("Xem trước sửa lưới IOS (không phá hủy)")
        self.preflight_preview_repair_button.setObjectName("ivnMeshIOPreflightPreviewBtn")
        _qt_connect_signal(
            self.preflight_preview_repair_button,
            "clicked",
            lambda _c=False: self.on_preview_ios_repair_clicked(),
        )
        body_lay.addWidget(self.preflight_preview_repair_button)

        self.preflight_apply_repair_button = qt.QPushButton("Áp dụng bản sửa (không phá hủy)")
        self.preflight_apply_repair_button.setObjectName("ivnMeshIOPreflightApplyBtn")
        self.preflight_apply_repair_button.setEnabled(False)
        _qt_connect_signal(
            self.preflight_apply_repair_button,
            "clicked",
            lambda _c=False: self.on_apply_ios_repair_clicked(),
        )
        body_lay.addWidget(self.preflight_apply_repair_button)

        self.preflight_revert_repair_button = qt.QPushButton("Về bản gốc")
        self.preflight_revert_repair_button.setObjectName("ivnMeshIOPreflightRevertBtn")
        self.preflight_revert_repair_button.setEnabled(False)
        _qt_connect_signal(
            self.preflight_revert_repair_button,
            "clicked",
            lambda _c=False: self.on_revert_ios_repair_clicked(),
        )
        body_lay.addWidget(self.preflight_revert_repair_button)

        self.preflight_summary_label = qt.QLabel()
        self.preflight_summary_label.setObjectName("ivnMeshIOPreflightSummary")
        self.preflight_summary_label.setTextFormat(qt.Qt.PlainText)
        self.preflight_summary_label.setWordWrap(True)
        self.preflight_summary_label.setStyleSheet(_PREFLIGHT_CARD_STYLE)
        body_lay.addWidget(self.preflight_summary_label)

        self._render_preflight_view()

    # ------------------------------------------------------------------ helpers
    @property
    def strict_mode(self) -> bool:
        if self.strict_checkbox is not None:
            return bool(self.strict_checkbox.isChecked())
        return self._strict_default

    @strict_mode.setter
    def strict_mode(self, value: bool) -> None:
        self._strict_default = bool(value)
        if self.strict_checkbox is not None:
            self.strict_checkbox.setChecked(bool(value))

    @property
    def check_self_intersections(self) -> bool:
        if self.selfint_checkbox is not None:
            return bool(self.selfint_checkbox.isChecked())
        return self._selfint_default

    @check_self_intersections.setter
    def check_self_intersections(self, value: bool) -> None:
        self._selfint_default = bool(value)
        if self.selfint_checkbox is not None:
            self.selfint_checkbox.setChecked(bool(value))

    def qc_rows(self) -> List[Tuple[str, str]]:
        return list(self._qc_rows)

    def _on_mrml_selection_changed(self, node: Any = None) -> None:
        if self._disposed:
            return
        if node is not None:
            self._source_invalidated = False
            self._prefer_last_import = False
            self._clear_repair_state()
        self._sync_controls()

    def _on_bundle_selection_changed(self, index: int = -1) -> None:
        if self._disposed:
            return
        meshes = self._bundle_meshes()
        if isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(meshes):
            self._selected_bundle_index = int(index)
            self._source_invalidated = False
            self._prefer_last_import = False
            self._clear_repair_state()
        else:
            self._selected_bundle_index = None
        self._sync_controls()

    def _bundle_meshes(self) -> List[Any]:
        bundle = getattr(self.session, "demo_bundle", None) if self.session is not None else None
        return list(getattr(bundle, "meshes", None) or [])

    def select_bundle_mesh(self, index: int) -> bool:
        """Chọn tường minh lưới bundle của ca hiện tại; từ chối chỉ số ngoài biên (không rơi về 0)."""
        if self._disposed:
            return False
        if not self._sync_case_binding(allow_rebind=False):
            return False
        meshes = self._bundle_meshes()
        valid = isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(meshes)
        if not valid:
            self._selected_bundle_index = None
            self._source_invalidated = True
            self._prefer_last_import = False
            self._clear_repair_state()
            if self.bundle_mesh_combo is not None:
                if hasattr(self.bundle_mesh_combo, "blockSignals"):
                    self.bundle_mesh_combo.blockSignals(True)
                if hasattr(self.bundle_mesh_combo, "setCurrentIndex"):
                    self.bundle_mesh_combo.setCurrentIndex(-1)
                elif hasattr(self.bundle_mesh_combo, "currentIndex"):
                    try:
                        self.bundle_mesh_combo.currentIndex = -1
                    except AttributeError:
                        pass
                if hasattr(self.bundle_mesh_combo, "blockSignals"):
                    self.bundle_mesh_combo.blockSignals(False)
            self._set_status("CHẶN CHỌN NGUỒN (FAIL-CLOSED): Chỉ số lưới bundle không hợp lệ.", is_error=True)
            self._sync_controls()
            return False

        self._selected_bundle_index = int(index)
        if self.bundle_mesh_combo is not None:
            if hasattr(self.bundle_mesh_combo, "blockSignals"):
                self.bundle_mesh_combo.blockSignals(True)
            if hasattr(self.bundle_mesh_combo, "setCurrentIndex"):
                self.bundle_mesh_combo.setCurrentIndex(int(index))
            elif hasattr(self.bundle_mesh_combo, "currentIndex"):
                self.bundle_mesh_combo.currentIndex = int(index)
            if hasattr(self.bundle_mesh_combo, "blockSignals"):
                self.bundle_mesh_combo.blockSignals(False)
        self._source_invalidated = False
        self._prefer_last_import = False
        self._clear_repair_state()
        self._sync_controls()
        return True

    def _set_status(self, message: str, *, is_error: bool = False) -> None:
        safe = sanitize_error_text(message) if is_error else str(message)
        self.last_error = safe if is_error else None
        if self.status_label is not None:
            self.status_label.setText(safe)
            self.status_label.setStyleSheet(_ERROR_STYLE if is_error else _OK_STYLE)

    def _populate_qc_table(self, rows: List[Tuple[str, str]]) -> None:
        self._qc_rows = list(rows)
        if self.qc_table is None:
            return
        self.qc_table.setRowCount(len(rows))
        for row_idx, (key, val) in enumerate(rows):
            self.qc_table.setItem(row_idx, 0, qt.QTableWidgetItem(str(key)))
            self.qc_table.setItem(row_idx, 1, qt.QTableWidgetItem(str(val)))

    def _clear_repair_state(self) -> None:
        self._preflight_preview = None
        self.last_repaired_mesh = None
        self._prefer_repaired_mesh = False
        self._repaired_case_token = None
        self._render_preflight_view()

    def _clear_preflight_state(self) -> None:
        self.last_preflight_verdict = idle_preflight_verdict()
        self.last_cbct_preflight = None
        self.last_ios_preflight = None
        self.last_repaired_mesh = None
        self._preflight_preview = None
        self._preflight_series_headers = None
        self._preflight_series_candidates = ()
        self._preflight_selected_series_hash = None
        self._prefer_repaired_mesh = False
        self._repaired_case_token = None
        self._render_preflight_view()

    def _clear_after_failed_import(self) -> None:
        """Cô lập hoàn toàn nguồn sau lần nhập lỗi: xóa cache/node tạm/đường dẫn xuất & khóa xuất."""
        self.clear_imported_nodes()
        self.last_import = None
        self.last_export = None
        self.last_qc = None
        self._source_case_token = None
        self._source_invalidated = True
        self._prefer_last_import = False
        self._selected_bundle_index = None
        self._clear_preflight_state()
        self.step.clear()
        self._populate_qc_table([])
        if self.model_selector is not None and hasattr(self.model_selector, "setCurrentNode"):
            self.model_selector.blockSignals(True)
            self.model_selector.setCurrentNode(None)
            self.model_selector.blockSignals(False)
        if self.bundle_mesh_combo is not None:
            if hasattr(self.bundle_mesh_combo, "blockSignals"):
                self.bundle_mesh_combo.blockSignals(True)
            if hasattr(self.bundle_mesh_combo, "setCurrentIndex"):
                self.bundle_mesh_combo.setCurrentIndex(-1)
            elif hasattr(self.bundle_mesh_combo, "currentIndex"):
                try:
                    self.bundle_mesh_combo.currentIndex = -1
                except AttributeError:
                    pass
            if hasattr(self.bundle_mesh_combo, "blockSignals"):
                self.bundle_mesh_combo.blockSignals(False)
        if self.import_path_edit is not None:
            self.import_path_edit.clear()
        if self.export_path_edit is not None:
            self.export_path_edit.clear()

    def _clear_stale_qc_on_error(self, *, clear_export_path: bool = False) -> None:
        """Xóa QC/CAD cũ khi backend kiểm tra hoặc xuất thất bại (không giữ kết luận ĐẠT cũ)."""
        self.last_qc = None
        self.last_export = None
        self.step.last_export = None
        self.step.last_qc = None
        self._populate_qc_table([])
        if clear_export_path and self.export_path_edit is not None:
            self.export_path_edit.clear()

    def reset_for_case_change(self) -> None:
        """Xóa toàn bộ lựa chọn, cache, bảng QC, đường dẫn và node nhập tạm khi đóng/đổi ca."""
        self.clear_imported_nodes()
        self.last_import = None
        self.last_export = None
        self.last_qc = None
        self.last_error = None
        self._source_case_token = None
        self._source_invalidated = False
        self._prefer_last_import = False
        self._selected_bundle_index = None
        self._clear_preflight_state()
        self.step.clear()
        self._populate_qc_table([])
        if self.model_selector is not None and hasattr(self.model_selector, "setCurrentNode"):
            self.model_selector.blockSignals(True)
            self.model_selector.setCurrentNode(None)
            self.model_selector.blockSignals(False)
        if self.bundle_mesh_combo is not None:
            self.bundle_mesh_combo.blockSignals(True)
            self.bundle_mesh_combo.clear()
            self.bundle_mesh_combo.blockSignals(False)
        if self.import_path_edit is not None:
            self.import_path_edit.clear()
        if self.export_path_edit is not None:
            self.export_path_edit.clear()
        if self.status_label is not None:
            self.status_label.setText(f"Đã đặt lại theo ca hiện tại · {RESEARCH_LABEL}")
            self.status_label.setStyleSheet("")
        self._sync_controls()

    def _sync_case_binding(self, *, allow_rebind: bool = False) -> bool:
        """Kiểm tra gắn kết phiên ca. Trả False nếu ca đã đóng hoặc đổi ca mà chưa refresh."""
        if self.session is None:
            return True
        current_token = _session_case_token(self.session)
        has_case = getattr(self.session, "demo_bundle", None) is not None
        if not has_case:
            if current_token != self._bound_case or self.last_import is not None or self.last_qc is not None or self._qc_rows:
                if allow_rebind:
                    self._bound_case = current_token
                self.reset_for_case_change()
            self._source_invalidated = True
            self._sync_controls()
            return False
        if current_token != self._bound_case:
            self.reset_for_case_change()
            if not allow_rebind:
                # Đổi bundle trực tiếp trước khi refresh: KHÔNG tự gắn lại sang ca mới!
                self._source_invalidated = True
                self._sync_controls()
                return False
            self._bound_case = current_token
            return True
        return True

    def _has_valid_source(self) -> bool:
        if self._disposed or self._source_invalidated:
            return False
        if self.session is not None and getattr(self.session, "demo_bundle", None) is None:
            return False
        if self.model_selector is not None and self.model_selector.currentNode() is not None:
            return True
        if self._selected_bundle_mesh() is not None:
            return True
        if self.last_import is not None and (
            self.session is None or self._source_case_token == _session_case_token(self.session)
        ):
            return True
        return False

    def _sync_controls(self) -> None:
        has_src = self._has_valid_source()
        if self.export_button is not None:
            self.export_button.setEnabled(has_src)
        if self.inspect_button is not None:
            self.inspect_button.setEnabled(has_src)
        if self.import_button is not None:
            can_import = (not self._disposed) and (
                self.session is None or getattr(self.session, "demo_bundle", None) is not None
            )
            self.import_button.setEnabled(can_import)
        if self.preflight_dicom_button is not None:
            can_pf = (not self._disposed) and (
                self.session is None or getattr(self.session, "demo_bundle", None) is not None
            )
            self.preflight_dicom_button.setEnabled(can_pf)
        if self.preflight_preview_repair_button is not None:
            self.preflight_preview_repair_button.setEnabled(has_src)
        if self.preflight_apply_repair_button is not None:
            can_apply = (
                (not self._disposed)
                and (not self._source_invalidated)
                and (self._preflight_preview is not None)
                and (
                    self.session is None
                    or self._preflight_preview[3] == _session_case_token(self.session)
                )
            )
            self.preflight_apply_repair_button.setEnabled(can_apply)
        if self.preflight_revert_repair_button is not None:
            can_revert = (not self._disposed) and (self.last_repaired_mesh is not None)
            self.preflight_revert_repair_button.setEnabled(can_revert)

    def _selected_bundle_mesh(self) -> Optional[Any]:
        meshes = self._bundle_meshes()
        if not meshes:
            return None
        if self.bundle_mesh_combo is not None:
            idx = int(self.bundle_mesh_combo.currentIndex)
            if 0 <= idx < len(meshes):
                return meshes[idx]
            return None
        idx_opt = self._selected_bundle_index
        if idx_opt is not None and 0 <= idx_opt < len(meshes):
            return meshes[idx_opt]
        return None

    def _resolve_active_source(self) -> Tuple[Any, Any, str]:
        """Trả ``(vertices_lps, faces, internal_source_name)`` gắn đúng ca hiện tại; fail-closed nếu vô hiệu."""
        if self._disposed:
            raise MeshIOStepError("Panel đã bị hủy (disposed) — từ chối thao tác.")
        if not self._sync_case_binding(allow_rebind=False):
            raise MeshIOStepError("Ca đã đóng hoặc đổi ca chưa làm mới — nguồn lưới trước đó đã bị xóa.")
        if self._source_invalidated:
            raise MeshIOStepError("Nguồn lưới đã bị vô hiệu sau lần nhập lỗi — cần chọn lại nguồn trước khi xuất.")
        if (
            self._prefer_repaired_mesh
            and self.last_repaired_mesh is not None
            and (self.session is None or self._repaired_case_token == _session_case_token(self.session))
        ):
            rv, rf = self.last_repaired_mesh
            return rv, rf, "Mesh_Internal"
        if self.model_selector is not None:
            node = self.model_selector.currentNode()
            if node is not None:
                verts, faces = mesh_from_mrml_model_node(node)
                return verts, faces, "MRML_Model"
        elif self._prefer_last_import and self.last_import is not None:
            if self.session is None or self._source_case_token == _session_case_token(self.session):
                return self.last_import.vertices_lps, self.last_import.faces, self.last_import.source_name
        bundle_mesh = self._selected_bundle_mesh()
        if bundle_mesh is not None:
            return bundle_mesh.vertices_lps, bundle_mesh.faces, "Bundle_Mesh"
        if self.last_import is not None:
            if self.session is None or self._source_case_token == _session_case_token(self.session):
                return self.last_import.vertices_lps, self.last_import.faces, self.last_import.source_name
        raise MeshIOStepError("Chưa chọn node MRML hoặc lưới hợp lệ của ca hiện tại để kiểm tra/xuất.")

    # ------------------------------------------------------------------ slots
    def on_browse_import(self) -> Optional[str]:
        if self._disposed:
            return None
        chosen: Optional[str] = None
        if self.import_path_provider is not None:
            chosen = self.import_path_provider()
        elif _qt_available():
            chosen = qt.QFileDialog.getOpenFileName(self.widget, "Chọn tệp lưới (STL / PLY / OBJ)", "", IMPORT_FILTER)
        if chosen and self.import_path_edit is not None:
            self.import_path_edit.setText(str(chosen))
        return chosen

    def on_browse_export(self) -> Optional[str]:
        if self._disposed:
            return None
        chosen: Optional[str] = None
        if self.export_path_provider is not None:
            chosen = self.export_path_provider()
        elif _qt_available():
            chosen = qt.QFileDialog.getSaveFileName(self.widget, "Xuất tệp lưới (STL / PLY / OBJ)", "", EXPORT_FILTER)
        if chosen and self.export_path_edit is not None:
            self.export_path_edit.setText(str(chosen))
        return chosen

    def on_import_clicked(self, path: Optional[Any] = None) -> Optional[MeshQCResult]:
        """Nhập tệp STL/PLY/OBJ + QC fail-closed + nạp MRML float64 (không chạm ReviewGraph)."""
        if self._disposed:
            self._set_status("CHẶN NHẬP (FAIL-CLOSED): Panel đã bị hủy (disposed).", is_error=True)
            return None
        if not self._sync_case_binding(allow_rebind=False):
            self._clear_after_failed_import()
            self._set_status("CHẶN NHẬP (FAIL-CLOSED): Ca đã đóng hoặc đổi ca chưa làm mới.", is_error=True)
            self._sync_controls()
            return None

        raw_path = path
        if raw_path is None and self.import_path_edit is not None:
            raw_path = self.import_path_edit.text
        try:
            result = self.step.import_mesh(
                raw_path,
                strict=self.strict_mode,
                check_self_intersections=self.check_self_intersections,
            )
            if _slicer_scene_available():
                node_title = f"ImplantVN_{result.source_name}_ESTIMATED"
                node = mesh_to_mrml_model_node(
                    result.vertices_lps,
                    result.faces,
                    name=node_title,
                    save_with_scene=False,
                )
                self._imported_nodes.append(node)
                if self.model_selector is not None:
                    self.model_selector.blockSignals(True)
                    self.model_selector.setCurrentNode(node)
                    self.model_selector.blockSignals(False)
        except Exception as exc:
            self._clear_after_failed_import()
            self._set_status(f"CHẶN NHẬP (FAIL-CLOSED): {exc}", is_error=True)
            self._sync_controls()
            return None

        self.last_import = result
        self.last_qc = result
        self._source_case_token = _session_case_token(self.session)
        self._source_invalidated = False
        self._prefer_last_import = self.model_selector is None
        self._clear_repair_state()
        rows = result.qc_table_rows()
        if result.warnings:
            rows.append(("Cảnh báo", " | ".join(result.warnings)))
        self._populate_qc_table(rows)
        q = result.qc
        self._set_status(
            f"Đã nhập {result.source_name} ({(result.format_ext or '').upper()}) · "
            f"V={q['n_vertices']}, F={q['n_faces']}, Euler={q['euler_characteristic']}, "
            f"bnd={q['n_boundary_edges']}, comp={q['n_components']}, nmV={q['non_manifold_vertices']}, "
            f"area={q['surface_area_mm2']:.2f} mm² · CAD={'ĐẠT' if q['strict_cad_ok'] else 'CHƯA ĐẠT'} · "
            f"{RESEARCH_LABEL}",
            is_error=False,
        )
        self._sync_controls()
        if self._shell_refresh is not None:
            self._shell_refresh()
        return result

    def on_inspect_clicked(self) -> Optional[MeshQCResult]:
        """Chạy bảng QC trên node MRML hoặc lưới bước hiện tại."""
        if self._disposed:
            self._set_status("CHẶN QC (FAIL-CLOSED): Panel đã bị hủy (disposed).", is_error=True)
            return None
        try:
            verts, faces, name = self._resolve_active_source()
            result = self.step.inspect_mesh(
                verts,
                faces,
                source_name=name,
                strict=self.strict_mode,
                check_self_intersections=self.check_self_intersections,
            )
        except Exception as exc:
            self._clear_stale_qc_on_error()
            self._set_status(f"CHẶN QC (FAIL-CLOSED): {exc}", is_error=True)
            self._sync_controls()
            return None

        self.last_qc = result
        rows = result.qc_table_rows()
        if result.warnings:
            rows.append(("Cảnh báo", " | ".join(result.warnings)))
        self._populate_qc_table(rows)
        q = result.qc
        self._set_status(
            f"QC {result.source_name}: V={q['n_vertices']}, F={q['n_faces']}, "
            f"Euler={q['euler_characteristic']}, deg={q['degenerate_faces']}, "
            f"nmV={q['non_manifold_vertices']}, si={q['self_intersections']} · "
            f"CAD={'ĐẠT' if q['strict_cad_ok'] else 'CHƯA ĐẠT'} · {RESEARCH_LABEL}",
            is_error=False,
        )
        self._sync_controls()
        return result

    def on_export_clicked(
        self,
        output_path: Optional[Any] = None,
        *,
        vertices_lps: Any = None,
        faces: Any = None,
        source_name: Optional[str] = None,
    ) -> Optional[MeshExportResult]:
        """Xuất nguyên tử node MRML/lưới ca hiện tại ra STL/PLY/OBJ + đọc lại xác nhận tương đương."""
        if self._disposed:
            self._set_status("CHẶN XUẤT (FAIL-CLOSED): Panel đã bị hủy (disposed).", is_error=True)
            return None

        raw_out = output_path
        if raw_out is None and self.export_path_edit is not None:
            raw_out = self.export_path_edit.text

        try:
            if vertices_lps is not None and faces is not None:
                if self.session is not None and not self._sync_case_binding(allow_rebind=False):
                    raise MeshIOStepError("Ca đã đóng hoặc đổi ca chưa làm mới — không thể xuất lưới.")
                v_src, f_src, src_name = vertices_lps, faces, source_name or "Mesh_Internal"
            else:
                v_src, f_src, src_name = self._resolve_active_source()
            export_res = self.step.export_mesh(
                v_src,
                f_src,
                raw_out,
                source_name=src_name,
                strict=self.strict_mode,
                verify_roundtrip=True,
                check_self_intersections=self.check_self_intersections,
            )
        except Exception as exc:
            self._clear_stale_qc_on_error(clear_export_path=True)
            self._set_status(f"CHẶN XUẤT (FAIL-CLOSED): {exc}", is_error=True)
            self._sync_controls()
            return None

        self.last_export = export_res
        self.last_qc = export_res.reloaded
        eq = export_res.equivalence
        rows = export_res.reloaded.qc_table_rows()
        rows.append(
            (
                "Bảo toàn mã hóa",
                f"{'ĐẠT' if eq.encoding_preserved else 'KHÔNG ĐẠT'} ({export_res.format_ext.upper()}) · "
                f"encoding_diff={eq.encoding_diff_mm:.2e} mm · quant_diff={eq.max_vertex_diff_mm:.2e} mm",
            )
        )
        if not eq.self_intersections_checked:
            rt_geom_text = (
                f"CHƯA KIỂM TỰ GIAO (si=None) · Δarea={eq.area_abs_diff_mm2:.2e} mm²"
            )
        else:
            n_gained = len(eq.self_intersections_gained or ())
            n_lost = len(eq.self_intersections_lost or ())
            rt_geom_text = (
                f"{'ĐẠT' if eq.geometry_qc_preserved else 'KHÔNG ĐẠT'} · "
                f"Δarea={eq.area_abs_diff_mm2:.2e} mm² · gained={n_gained} · lost={n_lost}"
            )
        rows.append(("Roundtrip QC hình học", rt_geom_text))
        all_warnings = list(export_res.reloaded.warnings) + list(eq.notes)
        if all_warnings:
            rows.append(("Cảnh báo", " | ".join(all_warnings)))
        self._populate_qc_table(rows)
        q = export_res.reloaded.qc
        self._set_status(
            f"Đã xuất & xác minh {export_res.reloaded.source_name} ({export_res.format_ext.upper()}) · "
            f"V={q['n_vertices']}, F={q['n_faces']}, Euler={q['euler_characteristic']}, "
            f"area={q['surface_area_mm2']:.2f} mm² · CAD={'ĐẠT' if q['strict_cad_ok'] else 'CHƯA ĐẠT'} · "
            f"{RESEARCH_LABEL}",
            is_error=False,
        )
        self._sync_controls()
        if self._shell_refresh is not None:
            self._shell_refresh()
        return export_res

    # ------------------------------------------------- preflight (DoD #1 UI)
    def set_preflight_expanded(self, expanded: bool) -> None:
        self.preflight_expanded = bool(expanded)
        if self.preflight_box is not None:
            _qt_set_collapsed(self.preflight_box, not self.preflight_expanded)
        if self.preflight_body is not None and self.preflight_body is not self.preflight_box:
            if callable(getattr(self.preflight_body, "setVisible", None)):
                self.preflight_body.setVisible(self.preflight_expanded)

    def _render_preflight_view(self) -> None:
        verdict = self.last_preflight_verdict or idle_preflight_verdict()
        if self.preflight_badge_label is not None:
            if callable(getattr(self.preflight_badge_label, "setText", None)):
                self.preflight_badge_label.setText(verdict.format_badge_text())
            if callable(getattr(self.preflight_badge_label, "setStyleSheet", None)):
                self.preflight_badge_label.setStyleSheet(
                    _PREFLIGHT_VERDICT_STYLES.get(verdict.verdict, _PREFLIGHT_VERDICT_STYLES["IDLE"])
                )
        if self.preflight_summary_label is not None:
            if callable(getattr(self.preflight_summary_label, "setText", None)):
                self.preflight_summary_label.setText(verdict.format_card_text())
        combo = self.preflight_series_combo
        if combo is not None:
            cands = tuple(self._preflight_series_candidates or ())
            show_combo = len(cands) >= 2
            block_fn = getattr(combo, "blockSignals", None)
            if callable(block_fn):
                block_fn(True)
            try:
                if callable(getattr(combo, "clear", None)):
                    combo.clear()
                active_idx = -1
                if show_combo:
                    for idx, cand in enumerate(cands):
                        uh = getattr(cand, "series_uid_hash", None)
                        label = _safe_candidate_line_vi(cand, selected_hash=self._preflight_selected_series_hash)
                        if callable(getattr(combo, "addItem", None)):
                            combo.addItem(label, uh)
                        if uh and uh == self._preflight_selected_series_hash:
                            active_idx = idx
                if callable(getattr(combo, "setCurrentIndex", None)):
                    combo.setCurrentIndex(active_idx)
                if callable(getattr(combo, "setVisible", None)):
                    combo.setVisible(show_combo)
            finally:
                if callable(block_fn):
                    block_fn(False)

    def _on_preflight_series_changed(self, _index: int = -1) -> None:
        if self._disposed or self.preflight_series_combo is None:
            return
        uh = _qt_call_or_prop(self.preflight_series_combo, "currentData", None)
        if isinstance(uh, str) and uh and uh != self._preflight_selected_series_hash:
            self.select_preflight_series(uh)

    def select_preflight_series(self, series_uid_hash: str) -> Optional[IntakePreflightVerdict]:
        """Explicitly select a DICOM series candidate hash and re-audit."""
        if self._disposed or not self._preflight_series_headers:
            return None
        if not self._sync_case_binding(allow_rebind=False):
            return None
        valid_hashes = {getattr(c, "series_uid_hash", None) for c in self._preflight_series_candidates}
        if not isinstance(series_uid_hash, str) or series_uid_hash not in valid_hashes:
            return None
        self._preflight_selected_series_hash = series_uid_hash
        verdict, report = preflight_dicom_headers(
            self._preflight_series_headers,
            selected_series_uid_hash=series_uid_hash,
        )
        self.last_preflight_verdict = verdict
        self.last_cbct_preflight = report
        self.last_ios_preflight = None
        self._render_preflight_view()
        self._sync_controls()
        return verdict

    def run_dicom_headers_preflight(
        self,
        headers: Sequence[Any],
        *,
        selected_series_uid_hash: Optional[str] = None,
    ) -> IntakePreflightVerdict:
        """Audit pre-extracted zero-PHI DICOM slice headers inside the preflight card."""
        if self._disposed:
            verdict = format_intake_block_verdict(
                cih.ClinicIntakeError("INTAKE_ERROR", "Panel đã bị hủy (disposed)"),
                kind="dicom",
            )
            self.last_preflight_verdict = verdict
            self.last_cbct_preflight = None
            self._render_preflight_view()
            return verdict
        if not self._sync_case_binding(allow_rebind=False):
            verdict = format_intake_block_verdict(
                cih.ClinicIntakeError("INTAKE_ERROR", "Ca đã đóng hoặc đổi ca chưa làm mới"),
                kind="dicom",
            )
            self.last_preflight_verdict = verdict
            self.last_cbct_preflight = None
            self._render_preflight_view()
            return verdict
        verdict, report = preflight_dicom_headers(
            headers,
            selected_series_uid_hash=selected_series_uid_hash,
        )
        if verdict.verdict == "BLOCK":
            self._preflight_series_headers = None
            self._preflight_series_candidates = ()
            self._preflight_selected_series_hash = None
        else:
            self._preflight_series_headers = (
                list(headers)
                if isinstance(headers, Sequence) and not isinstance(headers, (str, bytes, bytearray))
                else None
            )
            self._preflight_series_candidates = verdict.series_candidates
            self._preflight_selected_series_hash = (
                report.series_uid_hash if report is not None else selected_series_uid_hash
            )
        self.last_preflight_verdict = verdict
        self.last_cbct_preflight = report
        self.last_ios_preflight = None
        self._render_preflight_view()
        self._sync_controls()
        return verdict

    def run_dicom_preflight(
        self,
        folder_path: Optional[Any] = None,
        *,
        selected_series_uid_hash: Optional[str] = None,
    ) -> Optional[IntakePreflightVerdict]:
        """Prompt or scan a DICOM folder safely (zero symlink/path/PHI echo)."""
        if self._disposed:
            return None
        if not self._sync_case_binding(allow_rebind=False):
            return None
        chosen = folder_path
        if chosen is None:
            if self.dicom_folder_provider is not None:
                chosen = self.dicom_folder_provider()
            elif _qt_available():
                chosen = qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục DICOM (CBCT)")
        if not chosen:
            return None
        verdict, report, headers = preflight_dicom_folder(
            chosen,
            selected_series_uid_hash=selected_series_uid_hash,
        )
        if verdict.verdict == "BLOCK":
            self._preflight_series_headers = None
            self._preflight_series_candidates = ()
            self._preflight_selected_series_hash = None
        else:
            self._preflight_series_headers = headers if headers else None
            self._preflight_series_candidates = verdict.series_candidates
            self._preflight_selected_series_hash = (
                report.series_uid_hash if report is not None else selected_series_uid_hash
            )
        self.last_preflight_verdict = verdict
        self.last_cbct_preflight = report
        self.last_ios_preflight = None
        self._render_preflight_view()
        self._sync_controls()
        return verdict

    def on_preview_ios_repair_clicked(
        self,
        *,
        vertices_lps: Any = None,
        faces: Any = None,
    ) -> Optional[IntakePreflightVerdict]:
        """Preview non-destructive IOS repair on the active mesh or supplied arrays."""
        if self._disposed:
            return None
        if not self._sync_case_binding(allow_rebind=False):
            verdict = format_intake_block_verdict(
                cih.ClinicIntakeError("INTAKE_ERROR", "Ca đã đóng hoặc đổi ca chưa làm mới"),
                kind="ios",
            )
            self._preflight_preview = None
            self.last_preflight_verdict = verdict
            self.last_ios_preflight = None
            self._render_preflight_view()
            self._sync_controls()
            return verdict
        try:
            if vertices_lps is not None and faces is not None:
                v_src, f_src = vertices_lps, faces
            else:
                v_src, f_src, _name = self._resolve_active_source()
        except Exception as exc:
            verdict = format_intake_block_verdict(exc, kind="ios")
            self._preflight_preview = None
            self.last_preflight_verdict = verdict
            self.last_ios_preflight = None
            self._render_preflight_view()
            self._sync_controls()
            return verdict

        verdict, report, rep_v, rep_f = preflight_ios_mesh_arrays(
            v_src,
            f_src,
            check_self_intersections=self.check_self_intersections,
            is_preview=True,
        )
        self.last_preflight_verdict = verdict
        self.last_cbct_preflight = None
        self.last_ios_preflight = report
        if report is not None and rep_v is not None and rep_f is not None:
            self._preflight_preview = (report, rep_v, rep_f, _session_case_token(self.session))
        else:
            self._preflight_preview = None
        self._render_preflight_view()
        self._sync_controls()
        return verdict

    def on_apply_ios_repair_clicked(self) -> bool:
        """Apply previewed repair non-destructively (new MRML node / separate buffer; original untouched)."""
        if self._disposed or self._source_invalidated:
            return False
        if not self._sync_case_binding(allow_rebind=False):
            return False
        preview = self._preflight_preview
        if preview is None:
            return False
        report, rep_v, rep_f, token = preview
        if self.session is not None and token != _session_case_token(self.session):
            self._clear_repair_state()
            return False

        v_copy = np.array(rep_v, dtype=np.float64, copy=True)
        f_copy = np.array(rep_f, dtype=np.int64, copy=True)
        if _slicer_scene_available():
            try:
                node = mesh_to_mrml_model_node(
                    v_copy,
                    f_copy,
                    name="ImplantVN_IOS_Repaired_ESTIMATED",
                    save_with_scene=False,
                )
                self._imported_nodes.append(node)
                if self.model_selector is not None:
                    block_fn = getattr(self.model_selector, "blockSignals", None)
                    if callable(block_fn):
                        block_fn(True)
                    try:
                        if callable(getattr(self.model_selector, "setCurrentNode", None)):
                            self.model_selector.setCurrentNode(node)
                    finally:
                        if callable(block_fn):
                            block_fn(False)
            except Exception as exc:
                self.last_preflight_verdict = format_intake_block_verdict(exc, kind="ios")
                self._render_preflight_view()
                self._sync_controls()
                return False

        self.last_repaired_mesh = (v_copy, f_copy)
        self._repaired_case_token = _session_case_token(self.session)
        self._prefer_repaired_mesh = self.model_selector is None
        self.last_ios_preflight = report
        self.last_preflight_verdict = format_ios_preflight_verdict(report, applied=True, is_preview=False)
        self._render_preflight_view()
        self._sync_controls()
        if self._shell_refresh is not None:
            self._shell_refresh()
        return True

    def on_revert_ios_repair_clicked(self) -> bool:
        """Drop the non-destructive repaired copy and return to the original mesh source."""
        if self._disposed:
            return False
        had_repair = self.last_repaired_mesh is not None or self._preflight_preview is not None
        self._clear_repair_state()
        if had_repair:
            self.last_preflight_verdict = idle_preflight_verdict()
            self.last_ios_preflight = None
            self._render_preflight_view()
        self._sync_controls()
        return had_repair

    def refresh(self) -> None:
        """Đồng bộ danh sách lưới từ ca hiện tại; tự xóa sạch nguồn cũ khi đóng hoặc đổi ca."""
        if self._disposed:
            return
        has_case = self._sync_case_binding(allow_rebind=True)
        if not has_case:
            return
        meshes = self._bundle_meshes()
        if self.bundle_mesh_combo is None:
            if not meshes:
                self._selected_bundle_index = None
            elif self._selected_bundle_index is None or not (0 <= self._selected_bundle_index < len(meshes)):
                self._selected_bundle_index = 0
            self._sync_controls()
            return
        prev_text = self.bundle_mesh_combo.currentText if self.bundle_mesh_combo.count else ""
        self.bundle_mesh_combo.blockSignals(True)
        self.bundle_mesh_combo.clear()
        for mesh in meshes:
            self.bundle_mesh_combo.addItem(str(mesh.name))
        if prev_text:
            idx = self.bundle_mesh_combo.findText(prev_text)
            if idx >= 0:
                self.bundle_mesh_combo.setCurrentIndex(idx)
        cur_idx = int(self.bundle_mesh_combo.currentIndex)
        self._selected_bundle_index = cur_idx if 0 <= cur_idx < len(meshes) else None
        self.bundle_mesh_combo.blockSignals(False)
        self._sync_controls()

    def clear_imported_nodes(self) -> None:
        """Chỉ gỡ các node MRML tạm do chính panel này tạo."""
        if _slicer_scene_available():
            for node in list(self._imported_nodes):
                if node is not None and slicer.mrmlScene.IsNodePresent(node):
                    slicer.mrmlScene.RemoveNode(node)
        self._imported_nodes.clear()

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self.reset_for_case_change()
        self._source_invalidated = True
        self._sync_controls()
        if self.model_selector is not None:
            if hasattr(self.model_selector, "setCurrentNode"):
                self.model_selector.setCurrentNode(None)
            if hasattr(self.model_selector, "setMRMLScene"):
                self.model_selector.setMRMLScene(None)
        if self.widget is not None:
            if hasattr(self.widget, "hide"):
                self.widget.hide()
            if hasattr(self.widget, "close"):
                self.widget.close()
            # Chỉ gọi deleteLater() khi widget thuộc quyền sở hữu của widget cha (tránh double-free PythonQt).
            if hasattr(self.widget, "parent") and self.widget.parent() is not None and hasattr(self.widget, "deleteLater"):
                self.widget.deleteLater()


__all__ = [
    "EXPORT_FILTER",
    "IMPORT_FILTER",
    "PREFLIGHT_SECTION_TITLE",
    "IntakePreflightVerdict",
    "MeshIOPanel",
    "format_cbct_preflight_verdict",
    "format_intake_block_verdict",
    "format_ios_preflight_verdict",
    "idle_preflight_verdict",
    "load_ios_mesh_for_preflight",
    "preflight_dicom_folder",
    "preflight_dicom_headers",
    "preflight_ios_mesh_arrays",
    "sanitize_preflight_display_text",
]
