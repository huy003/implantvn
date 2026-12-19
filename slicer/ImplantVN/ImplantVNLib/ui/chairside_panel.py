"""Compact Slicer navigation. A page selection is local to this view."""
from __future__ import annotations

import inspect
import logging
import math
import os
import re
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from typing import Any, Dict, Optional, Tuple

_LOGGER = logging.getLogger(__name__)
# Character-class path/PHI/F06 scrubbers (zero hardcoded host path literals; replaces raw local paths with safe basename or <dir>).
_PATH_SEG_WORD = r"[^\s/\\:*?\"<>|;]+"
_PATH_SEG_SPACED = rf"{_PATH_SEG_WORD}(?: +{_PATH_SEG_WORD}){{0,64}}"
_PATH_SEG_LAZY = rf"{_PATH_SEG_WORD}(?: +{_PATH_SEG_WORD}){{0,64}}?"
_ALLOWED_FILE_EXT_RE = r"(?:nii\.gz|stl|ply|obj|vtk|vtp|pdf|jsonl|json|dcm|nii|nrrd|npz|png|csv|txt|mrml)"
_SAFE_LEAF_FILE_RE = re.compile(
    rf"^(?!\.)[A-Za-z0-9][A-Za-z0-9._-]*\.{_ALLOWED_FILE_EXT_RE}\Z",
    re.IGNORECASE,
)
_FILE_EXT_RE = re.compile(
    rf"^(?!\.)[^\r\n/\\:*?\"<>|;]+\.{_ALLOWED_FILE_EXT_RE}\Z",
    re.IGNORECASE,
)
_SAFE_EXPORT_DIR_RE = re.compile(r"^(?:guide-(?:package|research|windows)-[0-9a-f]{6,32}|slice_\d{3,6})\Z")
_POSIX_KNOWN_ROOTS = (
    r"(?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc|System|data|root|Library|Applications)"
)
_QUOTED_PATH_START_RE = (
    r"(?:"
    r"file://"
    r"|\\\\[?.]\\"
    r"|//\?/"
    r"|[A-Za-z]:[\\/]"
    r"|\\\\[^\s/\\:*?\"<>|'\"]+\\"
    r"|//[^\s/\\:*?\"<>|'\"]+/"
    r"|~[/\\]"
    rf"|/{_POSIX_KNOWN_ROOTS}(?=[/\\'\"]|$)"
    r"|/[^/\s:*?\"<>|\"][^/:*?\"<>|\r\n]{0,120}/"
    r")"
)
_QUOTED_PATH_INNER_RE = re.compile(
    rf"^{_QUOTED_PATH_START_RE}[^\r\n]*\Z",
    re.IGNORECASE,
)
_DOUBLE_QUOTED_PATH_RE = re.compile(r'"([^"\r\n]{2,1024})"')
_SINGLE_QUOTED_PATH_RE = re.compile(
    rf"(?<![A-Za-z0-9_])'(?P<inner>{_QUOTED_PATH_START_RE}[^\r\n]{{0,1024}}?)'"
    r"(?=$|[\s,;:.)\]}!?|])"
    r"(?![^\r\n'\"]*[\\/][^\r\n'\"]*'(?:$|[\s,;:.)\]}!?|]))",
    re.IGNORECASE,
)
_UNQUOTED_PATH_PREFIX = (
    r"(?:"
    r"file:///[A-Za-z]:[\\/]"
    r"|file://[^\s/\\:*?\"<>|'\"()]+/"
    r"|file:///"
    r"|\\\\[?.]\\UNC\\[^\s/\\:*?\"<>|'\"]+\\"
    r"|\\\\[?.]\\[A-Za-z]:[\\/]"
    r"|//\?/UNC/[^\s/\\:*?\"<>|'\"]+/"
    r"|//\?/[A-Za-z]:/"
    r"|(?<![A-Za-z0-9_\\])[A-Za-z]:[\\/]"
    r"|\\\\[^\s/\\:*?\"<>|'\"]+\\"
    r"|(?<![:\w/])//[^\s/\\:*?\"<>|'\"]+/"
    r"|(?<![\w/\\])~[/\\]"
    rf"|(?<![\w/\\])/{_POSIX_KNOWN_ROOTS}[/\\]"
    r"|(?<![\w/\\])/(?![/\s])(?=[A-Za-z0-9_.\u00C0-\u024F\u1E00-\u1EFF][^/\\:*?\"<>|;\r\n]{0,120}/)"
    r")"
)
_UNQUOTED_HOST_PATH_RE = re.compile(
    rf"{_UNQUOTED_PATH_PREFIX}"
    rf"(?:"
    rf"(?:{_PATH_SEG_SPACED}[/\\])*{_PATH_SEG_LAZY}\.{_ALLOWED_FILE_EXT_RE}(?=$|[\s,;:)\]}}'\"|])"
    rf"|(?:{_PATH_SEG_SPACED}[/\\])+(?:{_PATH_SEG_SPACED})?"
    rf"|{_PATH_SEG_SPACED}"
    rf")",
    re.IGNORECASE,
)
_UI_HOST_PATH_RE = _UNQUOTED_HOST_PATH_RE
_DICOM_PHI_TAG_RE = re.compile(
    r"\(0010\s*,\s*[0-9A-Fa-f]{4}\)(?:\s*[A-Za-z_][A-Za-z0-9_ ]{0,32})?(?:\s*[:=]\s*[^\r\n;,)\]]+)?",
    re.IGNORECASE,
)
_DICOM_PHI_KV_RE = re.compile(
    r"\b(?:PatientName|PatientID|PatientBirthDate|PatientBirthTime|PatientAddress|"
    r"PatientTelephoneNumbers|OtherPatientIDs|OtherPatientNames|ReferringPhysicianName|"
    r"IssuerOfPatientID|PatientComments|Họ\s*(?:và\s*)?tên|Tên\s*bệnh\s*nhân|"
    r"Ngày\s*sinh|Số\s*điện\s*thoại|CCCD|CMND|SĐT|SDT)\s*[:=]\s*[^\r\n;,)\]]+",
    re.IGNORECASE,
)
_DICOM_PN_CARET_RE = re.compile(r"\b[A-Z]{2,}\^[A-Z]{1,}(?:\^[A-Z0-9]*){0,3}\b")
_UI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![A-Za-z0-9._%+-])"
)
_UI_PHONE_CCCD_RE = re.compile(
    r"(?<![\dA-Za-z._-])(?:"
    r"(?:\+?84|0)[1-9](?:[\s.-]?\d){8,9}"
    r"|\(0\d{1,3}\)\s*\d(?:[\s.-]?\d){6,9}"
    r"|\+[1-9](?:[\s.-]?\d){7,14}"
    r"|\d{9,15}"
    r")(?![\dA-Za-z])"
)
_UI_F06_HU_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?\s*HU\b"
    r"|\bHU\s*[:=~]\s*[-+]?\d+(?:\.\d+)?"
    r"|\bHounsfield(?:\s+units?)?(?:\s*[:=~]?\s*[-+]?\d+(?:\.\d+)?)?\b"
    r"|\b(?:Misch(?:\s*[-:]?\s*D[1-4])?|Lekholm(?:\s*[-&/]\s*Zarb)?)\b"
    r"|\b(?:xương\s+loại|loại\s+xương|bone\s+type|bone\s+class|density\s+class)\s*[:=]?\s*D[1-4]\b"
    r")",
    re.IGNORECASE,
)


def _replacement_for_raw_path(raw_path: str) -> str:
    cleaned = raw_path.strip()
    if not cleaned:
        return "<path>"
    if cleaned.endswith(("/", "\\")):
        return "<dir>"
    stripped = re.sub(r"^file://+", "", cleaned, flags=re.IGNORECASE)
    stripped = re.sub(r"^(?:\\\\[?.]\\UNC\\|//\?/UNC/)", r"\\\\", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"^(?:\\\\[?.]\\|//\?/)", "", stripped, flags=re.IGNORECASE)
    parts = [p for p in re.split(r"[/\\]+", stripped) if p and p not in ("~", ".") and not re.fullmatch(r"[A-Za-z]:", p)]
    if not parts:
        return "<dir>"
    leaf = parts[-1]
    if _SAFE_LEAF_FILE_RE.match(leaf) or _SAFE_EXPORT_DIR_RE.match(leaf):
        return leaf
    if _FILE_EXT_RE.match(leaf):
        return "<file>"
    return "<dir>"


def _sanitize_ui_status_text(text: str) -> str:
    """Strip host paths, DICOM/VN PHI markers, and F06 HU tokens from UI status text (zero PHI echo)."""
    if not text:
        return ""

    def _replace_double_quoted(match: re.Match[str]) -> str:
        inner = match.group(1)
        if not _QUOTED_PATH_INNER_RE.match(inner):
            return match.group(0)
        return f'"{_replacement_for_raw_path(inner)}"'

    def _replace_single_quoted(match: re.Match[str]) -> str:
        inner = match.group("inner")
        return f"'{_replacement_for_raw_path(inner)}'"

    def _replace_unquoted(match: re.Match[str]) -> str:
        full = match.group(0)
        raw = full.rstrip(".,;:]")
        while raw.endswith(")") and raw.count(")") > raw.count("("):
            raw = raw[:-1]
        raw = raw.rstrip(".,;:]")
        suffix = full[len(raw):]
        return _replacement_for_raw_path(raw) + suffix

    scrubbed = _DOUBLE_QUOTED_PATH_RE.sub(_replace_double_quoted, str(text))
    scrubbed = _SINGLE_QUOTED_PATH_RE.sub(_replace_single_quoted, scrubbed)
    scrubbed = _UNQUOTED_HOST_PATH_RE.sub(_replace_unquoted, scrubbed)
    scrubbed = _DICOM_PHI_TAG_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _DICOM_PHI_KV_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _DICOM_PN_CARET_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _UI_EMAIL_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _UI_PHONE_CCCD_RE.sub("<PHI đã ẩn>", scrubbed)
    scrubbed = _UI_F06_HU_RE.sub("<F06 đã ẩn>", scrubbed)
    return scrubbed

from ..logic.chairside_flow import (
    PAGE_STEPS, TITLES, case_line, next_action_vi, page_for_step, page_state, safety_feedback,
)
from ..logic.workflow_gate import STEPS
from .guide_export_panel import PREVIEW_LABEL

_READINESS_PATHWAYS: Dict[str, str] = {
    "mandible": "Hàm dưới",
    "maxilla": "Hàm trên",
    "both": "Hai hàm",
}

_SEG_STAGE_LABELS_VI: Dict[str, str] = {
    "preprocess": "Tiền xử lý CBCT",
    "predict": "Đang dự đoán AI",
    "export": "Xuất mặt nạ",
    "upsample": "Phóng lại kích thước gốc",
    "retry_not_on_device": "Giảm VRAM (--not_on_device)",
    "retry_cpu": "Chuyển sang CPU",
    "cancelling": "Đang hủy…",
}
_SEG_ALLOWED_DEVICES = frozenset({"auto", "cpu", "cuda", "mps"})


def _configured_seg_device_label() -> str:
    raw = os.environ.get("IVN_SEG_DEVICE", "").strip().lower()
    if raw in _SEG_ALLOWED_DEVICES:
        return f"Thiết bị AI: {raw}"
    return "Thiết bị AI: auto"


def format_seg_progress_vi(event: Any, *, elapsed_override_s: Optional[float] = None) -> str:
    """Format a strictly sanitized segmentation progress event for Qt display (zero raw text)."""
    from ivn.seg_runner import sanitize_progress_event

    clean = sanitize_progress_event(event)
    if clean is None:
        return ""
    stage_label = _SEG_STAGE_LABELS_VI.get(clean["stage"], "")
    if not stage_label:
        return ""
    parts = [stage_label]
    if clean["pct"] is not None:
        parts.append(f"{clean['pct']}%")
    if elapsed_override_s is None:
        elapsed = clean["elapsed_s"]
    elif isinstance(elapsed_override_s, bool) or not isinstance(elapsed_override_s, (int, float)):
        elapsed = clean["elapsed_s"]
    else:
        cand = float(elapsed_override_s)
        elapsed = max(0.0, cand) if math.isfinite(cand) else clean["elapsed_s"]
    parts.append(f"{int(elapsed)}s")
    return " · ".join(parts)


def _callable_accepts_kwarg(fn: Any, kwarg: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == kwarg and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


@dataclass(frozen=True)
class CaseReadinessSummary:
    """Strictly PHI-safe, read-only summary of CBCT/IOS intake & workflow readiness.

    Every string is assembled exclusively from closed allowlists and pure
    integer counts / voxel dimensions — never echoing paths, case IDs, mesh
    names, DICOM tags, or raw error strings, and never mutating ``ReviewGraph``.
    """

    case_loaded: bool
    mode: str
    mode_label_vi: str
    pathway_label_vi: str
    cbct_ready: bool
    cbct_status_vi: str
    ios_ready: bool
    ios_mesh_count: int
    ios_status_vi: str
    segmentation_state: str
    segmentation_status_vi: str
    registration_state: str
    registration_status_vi: str
    intake_blocked: bool
    readonly: bool
    suggested_action_id: str
    suggested_action_label_vi: str
    next_hint_vi: str

    def format_card_text(self) -> str:
        """Render a compact multi-line PHI-safe Vietnamese readiness card."""
        lines = [
            f"Chế độ: {self.mode_label_vi} · {self.pathway_label_vi}",
            f"CBCT: {self.cbct_status_vi}",
            f"IOS: {self.ios_status_vi}",
            f"Phân đoạn: {self.segmentation_status_vi}",
            f"Ghép tự động: {self.registration_status_vi}",
            f"Tiếp theo: {self.next_hint_vi}",
        ]
        return "\n".join(lines)


def _positive_grid_shape(bundle: Any) -> Optional[Tuple[int, int, int]]:
    """Extract a 3D positive integer grid shape without reading string metadata."""
    vol = getattr(bundle, "volume_data", None)
    shape = getattr(vol, "shape", None)
    if shape is not None and len(shape) == 3:
        dims = tuple(shape)
        if all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in dims):
            return (int(dims[0]), int(dims[1]), int(dims[2]))
    meta = getattr(bundle, "meta", None)
    if isinstance(meta, dict):
        dims_kji = meta.get("dims_kji")
        if isinstance(dims_kji, (list, tuple)) and len(dims_kji) == 3:
            if all(isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in dims_kji):
                return (int(dims_kji[0]), int(dims_kji[1]), int(dims_kji[2]))
    return None


def _is_ios_aligned(reg_panel: Any, ios_aligned: Optional[bool]) -> bool:
    if ios_aligned is not None:
        return bool(ios_aligned)
    if reg_panel is None:
        return False
    model = getattr(reg_panel, "_model", None)
    if model is None:
        return False
    get_parent = getattr(model, "GetParentTransformNode", None)
    if callable(get_parent):
        try:
            return get_parent() is not None
        except Exception:  # noqa: BLE001 - guard against disposed MRML node
            return False
    return False


def build_case_readiness_summary(
    session: Any,
    *,
    reg_panel: Any = None,
    seg_running: bool = False,
    ios_aligned: Optional[bool] = None,
) -> CaseReadinessSummary:
    """Compute a strictly PHI-safe ``CaseReadinessSummary`` without mutating state."""
    if session is not None:
        layers = getattr(session, "layers", None)
        readonly = layers is None or getattr(layers, "mode", None) != "clinician"
        gate = getattr(session, "gate", None)
        intake_blocked = bool(gate is None or getattr(gate, "is_intake_blocked", None) is not False)
    else:
        readonly = False
        intake_blocked = False

    bundle = getattr(session, "demo_bundle", None) if session is not None else None
    if session is None or bundle is None:
        return CaseReadinessSummary(
            case_loaded=False,
            mode="empty",
            mode_label_vi="Chưa mở ca",
            pathway_label_vi="Chưa xác định",
            cbct_ready=False,
            cbct_status_vi="Chưa nạp CBCT (DICOM/NRRD)",
            ios_ready=False,
            ios_mesh_count=0,
            ios_status_vi="Chưa có lưới IOS (STL/PLY)",
            segmentation_state="not_loaded",
            segmentation_status_vi="Chưa mở ca",
            registration_state="not_loaded",
            registration_status_vi="Chưa mở ca",
            intake_blocked=intake_blocked,
            readonly=readonly,
            suggested_action_id="readonly" if readonly else "open_case",
            suggested_action_label_vi="Chỉ xem (Tư vấn)" if readonly else "Mở ca mẫu / DICOM + IOS",
            next_hint_vi=(
                "Chế độ Tư vấn chỉ đọc: chuyển về chế độ Bác sĩ để mở ca."
                if readonly
                else "Chọn ca mẫu hoặc mở thư mục DICOM + IOS để bắt đầu."
            ),
        )

    is_clinic_fn = getattr(session, "is_clinic_case", None)
    is_clinic = (
        bool(is_clinic_fn())
        if callable(is_clinic_fn)
        else bool(
            getattr(bundle, "data_kind", None) == "LOCAL_CLINIC_CBCT"
            or getattr(bundle, "is_clinic", False)
        )
    )
    is_real_fn = getattr(session, "is_real_case", None)
    is_real = bool(is_real_fn()) if callable(is_real_fn) else bool(getattr(bundle, "is_real", False))
    demo_mode = bool(getattr(session, "demo_mode", getattr(session, "workflow_mode", "audit") == "demo"))

    if is_clinic:
        mode = "clinic"
        mode_label_vi = "Phòng khám (clinic · Trải nghiệm)" if demo_mode else "Phòng khám (clinic · Kiểm định)"
    elif demo_mode:
        mode = "demo"
        mode_label_vi = "Trải nghiệm (demo · chỉ nghiên cứu)"
    else:
        mode = "audit"
        mode_label_vi = "Kiểm định chặt (audit)"

    raw_pathway = getattr(bundle, "pathway", None)
    pathway_label_vi = _READINESS_PATHWAYS.get(raw_pathway, "Chưa xác định") if isinstance(raw_pathway, str) else "Chưa xác định"

    vol = getattr(bundle, "volume_data", None)
    dims = _positive_grid_shape(bundle)
    cbct_ready = vol is not None or dims is not None
    if cbct_ready and dims is not None:
        cbct_status_vi = f"Sẵn sàng (DICOM/NRRD · {dims[0]}×{dims[1]}×{dims[2]})"
    elif cbct_ready:
        cbct_status_vi = "Sẵn sàng (DICOM/NRRD)"
    else:
        cbct_status_vi = "Thiếu dữ liệu CBCT (DICOM/NRRD)"

    meshes = getattr(bundle, "meshes", None)
    ios_mesh_count = len(meshes) if isinstance(meshes, (list, tuple)) else 0
    ios_ready = ios_mesh_count > 0
    ios_status_vi = (
        f"Sẵn sàng (STL/PLY · {ios_mesh_count} lưới)"
        if ios_ready
        else "Chưa có lưới IOS (STL/PLY)"
    )

    masks = getattr(bundle, "masks", None)
    mask_count = sum(1 for v in masks.values() if v is not None) if isinstance(masks, dict) else 0
    if not is_real:
        seg_state = "not_applicable"
        seg_status_vi = "Không cần phân đoạn (ca phantom)"
    elif seg_running:
        seg_state = "running"
        seg_status_vi = "Đang phân đoạn CBCT tại máy…"
    elif mask_count > 0:
        seg_state = "ready"
        seg_status_vi = f"Đã có {mask_count} lớp (nháp AI · chưa duyệt)"
    else:
        seg_state = "missing"
        seg_status_vi = "Chưa có phân đoạn CBCT (cần DentalSegmentator)"

    step4_approved = False
    if gate is not None and callable(getattr(gate, "step_status", None)):
        try:
            step4_approved = getattr(gate.step_status(4), "state", None) == "approved"
        except Exception:  # noqa: BLE001
            step4_approved = False

    if not is_real:
        reg_state = "not_applicable"
        reg_status_vi = "Không áp dụng (ca phantom)"
    elif step4_approved:
        reg_state = "approved"
        reg_status_vi = "Đã duyệt khớp IOS–CBCT (Bước 4)"
    elif _is_ios_aligned(reg_panel, ios_aligned):
        reg_state = "aligned_draft"
        reg_status_vi = "Khớp tự động tạm (ESTIMATED · chưa duyệt)"
    elif not ios_ready:
        reg_state = "missing_ios"
        reg_status_vi = "Thiếu lưới IOS để ghép CBCT"
    else:
        reg_state = "pending"
        reg_status_vi = "Chưa ghép IOS–CBCT"

    if readonly:
        action_id = "readonly"
        action_label = "Chỉ xem (Tư vấn)"
        next_hint = "Chế độ Tư vấn chỉ đọc: chuyển sang chế độ Bác sĩ để thao tác."
    elif intake_blocked:
        action_id = "check_intake"
        action_label = "Kiểm tra QC đầu vào"
        next_hint = "Hồ sơ đang bị khóa QC đầu vào: kiểm tra lại CBCT/IOS trước khi tiếp tục."
    elif seg_state == "running":
        action_id = "wait_segmentation"
        action_label = "Đang phân đoạn CBCT…"
        next_hint = "Chờ DentalSegmentator hoàn tất phân đoạn tại máy."
    elif seg_state == "missing":
        action_id = "run_segmentation"
        action_label = "Chạy phân đoạn CBCT"
        next_hint = "Chạy phân đoạn CBCT tại máy (DentalSegmentator) trước khi đặt trụ."
    elif not demo_mode:
        next_unapproved: Optional[int] = None
        if gate is not None and callable(getattr(gate, "step_status", None)):
            try:
                for step_spec in STEPS:
                    if getattr(gate.step_status(step_spec.index), "state", None) != "approved":
                        next_unapproved = step_spec.index
                        break
            except Exception:  # noqa: BLE001
                next_unapproved = 1
        if next_unapproved is not None:
            action_id = "review_step"
            action_label = f"Rà soát Bước {next_unapproved}"
            next_hint = f"Kiểm định chặt: rà soát và tự duyệt Bước {next_unapproved} (không tự duyệt)."
        else:
            action_id = "export_ready"
            action_label = "Kiểm tra xuất báo cáo"
            next_hint = "Đã duyệt Bước 1–9: đối chiếu kit khoan và xuất báo cáo."
    elif is_real and reg_state == "pending":
        action_id = "review_registration"
        action_label = "Kiểm tra khớp IOS–CBCT"
        next_hint = "Bấm 'Kiểm tra khớp IOS–CBCT' để ghép tự động hoặc xác nhận khớp IOS–CBCT."
    else:
        action_id = "place_implant"
        action_label = "Đặt implant (Bước 2/4)"
        next_hint = "Dữ liệu cơ bản sẵn sàng: chuyển sang đặt implant và kiểm tra an toàn."

    return CaseReadinessSummary(
        case_loaded=True,
        mode=mode,
        mode_label_vi=mode_label_vi,
        pathway_label_vi=pathway_label_vi,
        cbct_ready=cbct_ready,
        cbct_status_vi=cbct_status_vi,
        ios_ready=ios_ready,
        ios_mesh_count=ios_mesh_count,
        ios_status_vi=ios_status_vi,
        segmentation_state=seg_state,
        segmentation_status_vi=seg_status_vi,
        registration_state=reg_state,
        registration_status_vi=reg_status_vi,
        intake_blocked=intake_blocked,
        readonly=readonly,
        suggested_action_id=action_id,
        suggested_action_label_vi=action_label,
        next_hint_vi=next_hint,
    )


def _label(layout, name):
    import qt

    label = qt.QLabel()
    label.setObjectName("ivn" + name)
    label.setWordWrap(True)
    label.setTextFormat(qt.Qt.PlainText)
    label.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
    layout.addWidget(label)
    return label


def _row(layout):
    import qt

    row = qt.QHBoxLayout()
    row.setSpacing(4)
    layout.addLayout(row)
    return row


def _button(layout, name, title, run=None):
    import qt

    button = qt.QPushButton(title)
    button.setObjectName("ivn" + name)
    button.setAccessibleName(title)
    button.setToolTip(title)
    button.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
    if run is not None:
        button.clicked.connect(lambda _checked=False: run())
    layout.addWidget(button)
    return button


def _section(layout):
    import qt

    box = qt.QWidget()
    inner = qt.QVBoxLayout(box)
    inner.setContentsMargins(0, 0, 0, 0)
    inner.setSpacing(4)
    layout.addWidget(box)
    return box, inner


def _move(widget, layout, index):
    if layout.indexOf(widget) < 0:
        layout.insertWidget(index, widget)
        widget.show()


class ChairsidePanel:
    def __init__(self, shell: Any, layout: Any) -> None:
        import qt

        self.shell = shell
        self.session = shell.session
        self.page = 1
        self.tool = None
        self._context = None
        self._repair = None
        self._quick_box = None
        self._seg_job = None
        self._seg_thread = None
        self._seg_cancelling_thread = None
        self._seg_cancelling = False
        self._seg_started_at: Optional[float] = None
        self._seg_progress_event: Optional[Dict[str, Any]] = None
        self._seg_progress_lock = Lock()
        self._quit_app = None
        self._quit_cb = self._on_app_about_to_quit
        app = qt.QCoreApplication.instance() if hasattr(qt, "QCoreApplication") else None
        if app is not None and hasattr(app, "aboutToQuit"):
            try:
                app.aboutToQuit.connect(self._quit_cb)
                self._quit_app = app
            except (RuntimeError, TypeError, AttributeError) as exc:
                _LOGGER.debug("ChairsidePanel: aboutToQuit connect skipped (%s)", type(exc).__name__)
                self._quit_app = None
        self._seg_timer = qt.QTimer(shell._advanced)
        self._seg_timer.setInterval(250)
        self._seg_timer.timeout.connect(self._finish_segmentation)
        self._syncing = False
        self.case = _label(layout, "CaseSummary")
        bar = _row(layout)
        self.back = _button(bar, "Back", "Lùi", self._back)
        self.undo = _button(bar, "Undo", "Hoàn tác", lambda: self._session_action("undo"))
        self.redo = _button(bar, "Redo", "Làm lại", lambda: self._session_action("redo"))
        self.save = _button(bar, "Save", "Lưu phiên", lambda: self._session_action("save"))
        self.open_session = _button(bar, "OpenSession", "Mở phiên", lambda: self._session_action("open"))
        self.change = _button(bar, "ChangeCase", "Đổi ca", self._change_case)
        for button, weight in (
            (self.back, 3),
            (self.undo, 5),
            (self.redo, 4),
            (self.save, 6),
            (self.open_session, 6),
            (self.change, 4),
        ):
            bar.setStretchFactor(button, weight)
            button.setStyleSheet("font-size: 11px; padding: 2px 1px;")
        self.advanced = _button(layout, "Advanced", "Nâng cao / Kiểm định")
        self.advanced.setCheckable(True)
        self.advanced.toggled.connect(self._toggle)
        self.nav, nav_layout = _section(layout)
        row = _row(nav_layout)
        self.pages = {}
        for i, title in enumerate(TITLES, 1):
            b = _button(row, f"Page{i}", str(i))
            b.setAccessibleName(f"{i}. {title}")
            b.setToolTip(title)
            b.setCheckable(True)
            b.toggled.connect(lambda checked, n=i: self._select(n, checked))
            self.pages[i] = b
        self.title = _label(nav_layout, "ChairsideTitle")
        self.title.setStyleSheet("font-size: 15px; font-weight: bold;")
        self.next_action = _label(nav_layout, "NextAction")
        self.next_action.setWordWrap(False)
        self.scroll = qt.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(qt.QFrame.NoFrame)
        self.scroll.setMinimumHeight(310)
        self.scroll.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Expanding)
        layout.addWidget(self.scroll, 1)
        content = qt.QWidget()
        self.scroll.setWidget(content)
        inner = qt.QVBoxLayout(content)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(5)
        self.body, body = _section(inner)
        self.summary = _label(body, "ChairsideSummary")
        self.intake, self.intake_layout = _section(body)
        self.open_clinic_button = _button(shell._case_picker.layout(), "OpenClinicCase",
                                          "Mở ca DICOM + IOS mới...", shell.open_clinic_case)
        self.segment = _button(self.intake_layout, "Segment", "Chạy lại phân đoạn", self._segment)
        self.seg_progress_bar = None
        if hasattr(qt, "QProgressBar"):
            bar_widget = qt.QProgressBar()
            bar_widget.setObjectName("ivnSegProgressBar")
            bar_widget.setRange(0, 100)
            bar_widget.setValue(0)
            bar_widget.setTextVisible(True)
            bar_widget.hide()
            self.intake_layout.addWidget(bar_widget)
            self.seg_progress_bar = bar_widget
        self.seg_progress_label = _label(self.intake_layout, "SegProgressLabel")
        self.seg_progress_label.hide()
        self.seg_device_label = _label(self.intake_layout, "SegDeviceLabel")
        self.seg_device_label.setText(_configured_seg_device_label())
        self.seg_device_label.hide()
        self.readiness_card = _label(self.intake_layout, "ReadinessCard")
        self.readiness_card.setStyleSheet(
            "font-size: 11px; padding: 4px 6px; border: 1px solid #334155; border-radius: 4px;"
        )
        self.readiness_action_btn = _button(
            self.intake_layout,
            "ReadinessAction",
            "Mở ca mẫu / DICOM + IOS",
            self.trigger_readiness_action,
        )
        self.readiness_action_btn.setStyleSheet("font-size: 11px; padding: 3px 6px;")
        self.implant, self.implant_layout = _section(body)
        edit = shell.implant_edit_panel
        edit.diameter_spin.setAccessibleName("Đường kính")
        edit.length_spin.setAccessibleName("Chiều dài")
        edit.catalog_combo.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.safety = _label(self.implant_layout, "Safety")
        controls = _row(self.implant_layout)
        self.follow = _button(controls, "Follow", "Bám trục")
        self.follow.setCheckable(True)
        self.follow.toggled.connect(shell.reslice_measure_panel.follow.setChecked)
        shell.reslice_measure_panel.follow.toggled.connect(self.follow.setChecked)
        self.restore = _button(controls, "Restore", "Về ban đầu", shell.implant_edit_panel.restore_btn.click)
        self.multi_implant_btn = _button(
            self.implant_layout,
            "MultiImplant",
            "Đa trụ / All-on-X",
            self._open_multi_implant,
        )
        self.multi_implant_btn.setToolTip("Mở bảng đa trụ / cầu / All-on-X tại Bước 7 (ESTIMATED).")
        self.use_pose = _button(self.implant_layout, "UsePose", "Dùng vị trí này làm mốc L8", self._use_pose)
        self.tools, tools = _section(body)
        self.tool_buttons = {}
        for group in ((2, 3, 4), (5, 6, 7, 8)):
            row = _row(tools)
            for n in group:
                label = {2: "Chọn răng", 3: "Giải phẫu", 4: "Kiểm khớp", 5: "Đo / L8",
                         6: "Mão", 7: "Tọa độ", 8: "So sánh"}[n]
                self.tool_buttons[n] = _button(row, f"Tool{n}", label, lambda i=n: self.open_tool(i))
        self.review, review = _section(body)
        self.review_text = _label(review, "ReviewSummary")
        self.approve = _button(review, "ReviewOne", "Duyệt mục đang xem", self._approve)
        self.message = _label(body, "ActionMessage")
        self.message.setStyleSheet("color:#78350f; background:#fef3c7; padding:5px;")
        self.repair = _button(body, "Repair", "Đến mục còn thiếu", self._fix)
        self.primary = _button(body, "Primary", "Tiếp", self._primary)
        self.primary.setStyleSheet("QPushButton:enabled {background:#155e75; color:white; font-weight:bold;"
                                   " padding:7px; border-radius:4px;} QPushButton:focus {border:2px solid #38bdf8;}")
        self.cancel_btn = _button(body, "Cancel", "Hủy tác vụ", self._cancel_clicked)
        self.quick_toggle = _button(body, "QuickTools", "Công cụ nhanh")
        self.quick_toggle.setCheckable(True)
        self.quick_tools, quick = _section(body)
        self.quick_tools.hide()
        self.quick_toggle.toggled.connect(self.quick_tools.setVisible)
        self.quick_drill = _button(quick, "QuickDrill", "Trình tự mũi khoan",
                                   lambda: self._open_quick(7, shell.guide_export_panel.drill_kit,
                                                            shell.guide_export_panel.drill_box))
        self.quick_window = _button(quick, "QuickWindow", "Cửa sổ kiểm tra",
                                    lambda: self._open_quick(7, shell.guide_window_panel.implant_combo))
        self.quick_print = _button(quick, "QuickPrint", "Mẫu in 3D",
                                   lambda: self._open_quick(6, shell.prosthetic_panel.wall_spin,
                                                            shell.prosthetic_panel.draft_box))
        self.inline, self.inline_layout = _section(inner)
        self.close_tool = _button(self.inline_layout, "CloseTool", "Trở về", self._back)
        self.inline_status = _label(self.inline_layout, "ToolMessage")
        inner.addWidget(shell._advanced)
        inner.addStretch(1)
        self.message.hide()
        self.repair.hide()

    def reset_scroll(self):
        scroll = getattr(self, "scroll", None)
        if scroll is None:
            return
        try:
            content_fn = getattr(scroll, "widget", None)
            content = content_fn() if callable(content_fn) else None
            layout_fn = getattr(content, "layout", None) if content is not None else None
            content_layout = layout_fn() if callable(layout_fn) else None
            activate_fn = getattr(content_layout, "activate", None) if content_layout is not None else None
            if callable(activate_fn):
                activate_fn()
            bar_fn = getattr(scroll, "verticalScrollBar", None)
            bar = bar_fn() if callable(bar_fn) else None
            set_val = getattr(bar, "setValue", None) if bar is not None else None
            if callable(set_val):
                set_val(0)
            set_pos = getattr(bar, "setSliderPosition", None) if bar is not None else None
            if callable(set_pos):
                set_pos(0)
        except (RuntimeError, ValueError, AttributeError) as exc:
            _LOGGER.debug("ChairsidePanel.reset_scroll skipped (%s)", type(exc).__name__)

    def _toggle(self, checked):
        self._close_quick()
        self.tool = None
        self.refresh()
        self.reset_scroll()

    def _select(self, page, checked):
        if self._syncing:
            return
        if checked:
            self.go(page)
        else:
            self.refresh()

    def technical_step(self, step):
        self._close_quick()
        self.tool = None
        self.page = page_for_step(step)
        self.show_message("")
        self.reset_scroll()

    def show_message(self, text):
        text = str(text or "")
        if text.startswith(("Đang mở Bước", "Đã nạp ca", "Chế độ Trải nghiệm: xem tự do")):
            text = ""
        else:
            text = _sanitize_ui_status_text(text)
        self.message.setText(text)
        self.message.setVisible(bool(text))
        self.inline_status.setText(text)
        self.inline_status.setVisible(bool(text))
        self.repair.hide()
        self._repair = None

    def _block(self, text, repair=None):
        self.show_message(text)
        self._repair = repair
        if repair is not None:
            label = "Mở ca" if repair == 1 else self.tool_buttons[repair].text
            self.repair.setText(f"Đến mục cần sửa · {label}")
            self.repair.show()
            self.repair.setFocus()

    def _fix(self):
        if self._repair == 1:
            self._change_case()
        elif self._repair is not None:
            self.open_tool(self._repair)

    def _change_case(self):
        self.advanced.setChecked(False)
        self.go(1)
        self.shell._demo_case_combo.setFocus()

    def _back(self):
        if self.advanced.checked:
            self.advanced.setChecked(False)
        else:
            self.go(self.page if self.tool else max(1, self.page - 1))

    def _undo_target(self):
        edit = self.shell.implant_edit_panel
        if edit.editor is not None and (edit.editor.preview_only or edit.editor.pending):
            return edit.undo_btn
        return self.shell.session_panel._buttons["undo"]

    def _session_target(self, action):
        s, shell = self.session, self.shell
        if shell._loading or shell._closing or s.layers.mode != "clinician":
            return None
        panel = shell.session_panel
        if action == "open":
            target = panel._buttons.get("open")
            return target if (target is not None and target.enabled) else None
        if s.demo_bundle is None or s.gate.is_intake_blocked is not False:
            return None
        if action == "undo":
            target = self._undo_target()
        elif action == "save" and s.is_clinic_case():
            # The local-reference action is separate from portable bundle export.
            target = panel._clinic_save
            if target is None or target.isHidden():
                return None
        else:
            target = panel._buttons[action]
        return target if target.enabled else None

    def _session_action(self, action):
        target = self._session_target(action)
        if target is not None:
            target.click()

    def trigger_session_action(self, action: str) -> bool:
        """Invoke guarded undo/redo/save/open action; returns ``True`` only when executed."""
        if action not in ("undo", "redo", "save", "open"):
            return False
        target = self._session_target(action)
        if target is None:
            return False
        target.click()
        return True

    def _open_multi_implant(self) -> bool:
        """Quick button on Chairside Page 2: open Step 7 Multi-Implant / All-on-X drawer (S2-X4)."""
        s, shell = self.session, self.shell
        if getattr(shell, "_loading", False) or getattr(shell, "_closing", False):
            return False
        if s.demo_bundle is None or s.layers.mode != "clinician" or s.gate.is_intake_blocked is not False:
            self.show_message("Đa trụ / All-on-X chỉ khả dụng khi đã nạp ca ở chế độ bác sĩ.")
            return False
        if not self.advanced.checked:
            self.open_tool(7)
            if self.tool != 7 or s.current_step != 7:
                return False
        else:
            shell._on_select_step(7)
            if s.current_step != 7:
                return False
        edit_panel = getattr(shell, "implant_edit_panel", None)
        if edit_panel is None:
            return False
        open_multi_fn = getattr(edit_panel, "open_multi", None)
        if callable(open_multi_fn):
            opened = bool(open_multi_fn())
            if not opened:
                self.show_message("Đa trụ / All-on-X đang khóa tại bước hiện tại.")
            return opened
        box = getattr(edit_panel, "multi_box", None)
        if box is not None and getattr(box, "enabled", False):
            box.collapsed = False
            return True
        self.show_message("Đa trụ / All-on-X cần đang ở Bước 7 và đủ điều kiện chỉnh trụ.")
        return False

    def case_readiness_summary(self) -> CaseReadinessSummary:
        """Return a strictly PHI-safe readiness summary without mutating ``ReviewGraph``."""
        shell = getattr(self, "shell", None)
        reg_panel = getattr(shell, "reg_panel", None) if shell is not None else None
        return build_case_readiness_summary(
            getattr(self, "session", None),
            reg_panel=reg_panel,
            seg_running=bool(getattr(self, "_seg_job", None)),
        )

    def trigger_readiness_action(self) -> bool:
        """Navigate to the suggested next step safely (never auto-approves or mutates ReviewGraph)."""
        summary = self.case_readiness_summary()
        shell = getattr(self, "shell", None)
        if summary.readonly or getattr(shell, "_loading", False) or getattr(shell, "_closing", False):
            return False
        aid = summary.suggested_action_id
        if aid == "open_case":
            self._change_case()
            return True
        if aid == "run_segmentation":
            self._segment()
            return True
        if aid == "review_registration":
            self.open_tool(4)
            return True
        if aid == "place_implant":
            self.go(2)
            return True
        if aid == "review_step":
            state = page_state(self.session, self.page)
            target_step = state.next_step or 1
            self.open_tool(target_step)
            return True
        if aid == "export_ready":
            self.go(4)
            return True
        if aid == "check_intake":
            self.go(1)
            return True
        return False

    def _close_quick(self):
        self.quick_toggle.setChecked(False)
        if self._quick_box is not None:
            self._quick_box.collapsed = True
            self._quick_box = None

    def _open_quick(self, step, focus, box=None):
        """Use the existing guarded inline step, returning to the originating page."""
        import qt

        origin = self.page
        if (origin not in (3, 4) or self.tool is not None or self.advanced.checked
                or not self.quick_toggle.checked or not self.quick_toggle.enabled
                or self.session.gate.is_intake_blocked is not False):
            return
        self.open_tool(step)
        if self.tool != step or self.session.current_step != step:
            return
        self.page = origin
        self._quick_box = box
        if box is not None:
            box.collapsed = False
        self.refresh()
        focus.setFocus()

        def reveal():
            if self.tool == step and self.page == origin and not self.shell._closing:
                self.scroll.ensureWidgetVisible(focus)

        # Wait for the stacked widget and the expanded CTK section to be laid out.
        qt.QTimer.singleShot(0, reveal)

    def _use_pose(self):
        s = self.session
        editor = self.shell.implant_edit_panel.editor
        if (editor is None or not editor.preview_only or s.layers.mode != "clinician" or not s.demo_mode
                or not s.step_available(5) or s.current_step != 7
                or getattr(s.gate, "is_intake_blocked", None) is not False):
            return
        try:
            editor.flush()
            if not editor.is_edited or editor.current_pose.platform_lps == editor.ai_pose.platform_lps:
                raise ValueError("Cần đặt trụ trên ảnh trước khi xác nhận.")
            p = editor.current_pose
            s.set_real_implant_seed(p.platform_lps, p.axis_lps, p.diameter_mm, p.length_mm, self.shell._actor_id())
            self.shell.refresh()
            self.show_message("Đã đặt mốc L8. Kế hoạch vẫn cần rà soát.")
        except Exception as exc:
            self._block(str(exc), 5)

    def open_tool(self, step):
        page = 2 if step == 2 and self.page == 2 else page_for_step(step)
        self.go(page, step)

    def open_drill_protocol(self) -> bool:
        """1-click Bảng khoan entry point: open/focus Step 7 drill protocol safely."""
        shell = self.shell
        begin_busy = getattr(shell, "_begin_sync_busy", None)
        end_busy = getattr(shell, "_end_sync_busy", None)
        if callable(begin_busy):
            begin_busy("Đang mở bảng khoan & trình tự mũi khoan…")
        try:
            return self._open_drill_protocol_impl()
        finally:
            if callable(end_busy):
                end_busy()

    def _open_drill_protocol_impl(self) -> bool:
        """Inner body of open_drill_protocol guarded by refcounted sync busy feedback."""
        s, shell = self.session, self.shell
        if getattr(shell, "_loading", False) or getattr(shell, "_closing", False):
            return False
        if s is None or getattr(s, "demo_bundle", None) is None:
            msg = "Chưa mở ca: hãy mở ca mẫu hoặc ca phòng khám trước khi xem Bảng khoan."
            self.show_message(msg)
            if callable(getattr(shell, "_set_status", None)):
                shell._set_status(msg)
            return False
        if s.layers.mode != "clinician" or s.gate.is_intake_blocked is not False:
            msg = "Bảng khoan chỉ khả dụng ở chế độ bác sĩ khi hồ sơ không bị khóa QC."
            self.show_message(msg)
            if callable(getattr(shell, "_set_status", None)):
                shell._set_status(msg)
            return False
        advanced = getattr(self, "advanced", None)
        adv_checked = getattr(advanced, "checked", False)
        is_advanced = bool(adv_checked() if callable(adv_checked) else adv_checked)
        if is_advanced:
            if s.current_step != 7:
                shell._on_select_step(7)
            if s.current_step != 7:
                return False
        else:
            origin = self.page
            self.open_tool(7)
            if self.tool != 7 or s.current_step != 7:
                return False
            self.page = origin
        guide = getattr(shell, "guide_export_panel", None)
        if guide is None:
            self.refresh()
            return True
        drill_avail_fn = getattr(guide, "_drill_available", None)
        can_drill = bool(drill_avail_fn()) if callable(drill_avail_fn) else False
        drill_box = getattr(guide, "drill_box", None)
        drill_kit = getattr(guide, "drill_kit", None)
        if not can_drill:
            if is_advanced and getattr(self, "_quick_box", None) is drill_box:
                self._quick_box = None
            msg = (
                "Đã mở Bước 7 · Bảng khoan: ca phòng khám / kiểm định cần bộ kit hãng đã đối chiếu "
                "(không tự kích hoạt kit mô phỏng V2-03)."
            )
            self.show_message(msg)
            if callable(getattr(shell, "_set_status", None)):
                shell._set_status(msg)
            self.refresh()
            return True
        if drill_box is not None:
            if not is_advanced:
                self._quick_box = drill_box
            elif getattr(self, "_quick_box", None) is drill_box:
                self._quick_box = None
            drill_box.collapsed = False
            set_vis = getattr(drill_box, "setVisible", None)
            if callable(set_vis):
                set_vis(True)
            refresh_drill = getattr(guide, "_refresh_drill", None)
            if callable(refresh_drill) and getattr(guide, "drill_panel", None) is None:
                refresh_drill()
        self.refresh()
        if is_advanced and drill_box is not None:
            drill_box.collapsed = False
            set_vis = getattr(drill_box, "setVisible", None)
            if callable(set_vis):
                set_vis(True)
        dp = getattr(guide, "drill_panel", None)
        drill_table = getattr(dp, "table", None) if dp is not None else None
        reveal_target = drill_table if drill_table is not None else (drill_kit if drill_kit is not None else drill_box)
        focus_target = drill_kit if drill_kit is not None else reveal_target
        if focus_target is not None and callable(getattr(focus_target, "setFocus", None)):
            focus_target.setFocus()
        try:
            import qt

            def _is_widget_visible(w):
                vis = getattr(w, "visible", None)
                if vis is None:
                    vis_fn = getattr(w, "isVisible", None)
                    return bool(vis_fn()) if callable(vis_fn) else True
                return bool(vis() if callable(vis) else vis)

            def _iter_scroll_areas():
                found = []
                if is_advanced and reveal_target is not None:
                    parent_fn = getattr(reveal_target, "parentWidget", None)
                    node = parent_fn() if callable(parent_fn) else None
                    seen = set()
                    for _ in range(64):
                        if node is None or id(node) in seen:
                            break
                        seen.add(id(node))
                        if callable(getattr(node, "ensureWidgetVisible", None)) and _is_widget_visible(node):
                            found.append(node)
                        parent_fn = getattr(node, "parentWidget", None)
                        node = parent_fn() if callable(parent_fn) else None
                if not found:
                    fallback = getattr(self, "scroll", None)
                    if fallback is not None:
                        found.append(fallback)
                return found

            def _scroll_bar_int(bar, name, default=0):
                attr = getattr(bar, name, default)
                try:
                    return int(attr() if callable(attr) else attr)
                except (TypeError, ValueError):
                    return int(default)

            def _activate_chain_layouts(target):
                node = target
                seen = set()
                for _ in range(16):
                    if node is None or id(node) in seen:
                        break
                    seen.add(id(node))
                    lay_fn = getattr(node, "layout", None)
                    lay = lay_fn() if callable(lay_fn) else None
                    if lay is not None and callable(getattr(lay, "activate", None)):
                        try:
                            lay.activate()
                        except (RuntimeError, TypeError, ValueError):
                            _LOGGER.debug("ChairsidePanel.open_drill_protocol: layout.activate skipped")
                    parent_fn = getattr(node, "parentWidget", None)
                    node = parent_fn() if callable(parent_fn) else None

            def _activate_and_reveal(scroller, target):
                if scroller is None or target is None or not callable(getattr(scroller, "ensureWidgetVisible", None)):
                    return
                widget_fn = getattr(scroller, "widget", None)
                inner_w = widget_fn() if callable(widget_fn) else None
                layout_fn = getattr(inner_w, "layout", None) if inner_w is not None else None
                inner_lay = layout_fn() if callable(layout_fn) else None
                if inner_lay is not None and callable(getattr(inner_lay, "activate", None)):
                    inner_lay.activate()
                if target is drill_table:
                    try:
                        scroller.ensureWidgetVisible(target, 0, 12)
                    except TypeError:
                        scroller.ensureWidgetVisible(target)
                    map_fn = getattr(target, "mapTo", None)
                    vbar_fn = getattr(scroller, "verticalScrollBar", None)
                    vbar = vbar_fn() if callable(vbar_fn) else None
                    if inner_w is not None and callable(map_fn) and vbar is not None:
                        try:
                            pos = map_fn(inner_w, qt.QPoint(0, 0))
                            tbl_h = _scroll_bar_int(target, "height", -1)
                            vp_fn = getattr(scroller, "viewport", None)
                            vp = vp_fn() if callable(vp_fn) else None
                            vp_h = _scroll_bar_int(vp, "height", 0) if vp is not None else 0
                            if pos is not None and tbl_h >= 0 and vp_h > 0 and callable(getattr(vbar, "setValue", None)):
                                top_y = _scroll_bar_int(pos, "y", 0)
                                bottom_y = top_y + tbl_h + 12
                                cur_v = _scroll_bar_int(vbar, "value", 0)
                                if tbl_h + 24 > vp_h:
                                    want_v = max(0, top_y - 12)
                                else:
                                    want_v = cur_v
                                    if bottom_y - vp_h > want_v:
                                        want_v = bottom_y - vp_h
                                    if top_y - 12 < want_v:
                                        want_v = max(0, top_y - 12)
                                lo_v = _scroll_bar_int(vbar, "minimum", 0)
                                hi_v = _scroll_bar_int(vbar, "maximum", want_v)
                                if hi_v >= lo_v:
                                    want_v = max(lo_v, min(want_v, hi_v))
                                vbar.setValue(want_v)
                        except (AttributeError, RuntimeError, TypeError, ValueError):
                            _LOGGER.debug("ChairsidePanel.open_drill_protocol: table rect scroll skipped")
                else:
                    scroller.ensureWidgetVisible(target)

            def reveal():
                if getattr(shell, "_closing", False) or getattr(guide, "_disposed", False):
                    return
                if drill_box is not None and bool(getattr(drill_box, "collapsed", False)):
                    return
                if reveal_target is drill_table and not _is_widget_visible(drill_table):
                    return
                if reveal_target is drill_table:
                    _activate_chain_layouts(drill_table)
                    app_cls = getattr(qt, "QApplication", None)
                    proc = getattr(app_cls, "processEvents", None) if app_cls is not None else None
                    if callable(proc):
                        try:
                            proc()
                        except (RuntimeError, TypeError, ValueError):
                            _LOGGER.debug("ChairsidePanel.open_drill_protocol: processEvents skipped")
                for scroller in _iter_scroll_areas():
                    _activate_and_reveal(scroller, reveal_target)

            if reveal_target is drill_table:
                reveal()
            if hasattr(qt, "QTimer") and hasattr(qt.QTimer, "singleShot"):
                qt.QTimer.singleShot(0, reveal)
                if reveal_target is drill_table:
                    qt.QTimer.singleShot(150, reveal)
        except (ImportError, RuntimeError, AttributeError) as exc:
            _LOGGER.debug(
                "ChairsidePanel.open_drill_protocol: QTimer reveal skipped (%s)",
                type(exc).__name__,
            )
        return True

    def go(self, page, tool=None):
        """One guarded selection, including the two views of the same S7."""
        s, shell = self.session, self.shell
        try:
            if shell._loading or shell._closing:
                return
            state = page_state(s, page, tool)
            if not state.available:
                self._block(state.blocked, state.repair)
                return
            edit = shell.implant_edit_panel.editor
            if edit is not None and edit.pending:
                edit.flush()
            self._close_quick()
            self.show_message("")
            if state.step != s.current_step or state.step == 8:
                shell._on_select_step(state.step, chairside=True)
            if s.current_step != state.step:
                return
            self.page, self.tool = page, tool
            self.reset_scroll()
        except Exception as exc:
            self._block(f"Không mở được trang. {exc}")
        finally:
            self.refresh()

    def _approve(self):
        s = self.session
        step = s.current_step
        if s.demo_mode or step == 8 or s.demo_bundle is None or s.layers.mode != "clinician":
            return
        self.shell._on_approve_step(step)
        if s.gate.step_status(step).state == "approved":
            self.primary.setFocus()

    def _primary(self):
        shell, s = self.shell, self.session
        guide = shell.guide_export_panel
        if s.layers.mode != "clinician" or shell._closing or shell._loading:
            return
        try:
            self.show_message("")
            if s.demo_bundle is None:
                shell._load_btn.click()
                return
            if not s.demo_mode:
                step = page_state(s, self.page).next_step
                if step is not None and self.page != 3:
                    if step == 9 and self.page == 2:
                        self.go(3)
                    elif step == s.current_step:
                        self.open_tool(step)
                    else:
                        self.go(page_for_step(step), step)
                    return
            if self.page == 1:
                self.go(2)
            elif self.page == 2:
                self.go(3)
            elif self.page == 3:
                if not s.demo_mode or self._preview_ready():
                    self.go(4)
                else:
                    problem = self._guide_problem()
                    if problem:
                        self._block(*problem)
                    else:
                        guide.preview_button.click()
            elif not s.is_real_case():
                shell.pdf_export_button.click()
            elif s.demo_mode and not self._preview_ready():
                self.go(3)
            else:
                if s.plan_edit is not None:
                    s.plan_edit.flush()
                guide.start_package(shell._actor_id())
        except Exception as exc:
            self._block(f"Không thể tiếp tục. {exc}")
        finally:
            self.refresh()

    def _preview_ready(self):
        g = self.shell.guide_export_panel
        return (g.last_preview is not None and g.preview_node is not None
                and g.preview_node.GetScene() is not None and g._preview_inputs is not None
                and g._preview_inputs == g._preview_key())

    def _guide_problem(self):
        s, g = self.session, self.shell.guide_export_panel
        if not s.is_real_case():
            return "Xem trước tự động chỉ dành cho ca mẫu thật.", 1
        if s.current_real_pose() is None:
            return "Đặt implant trước khi tạo máng.", 7
        if g._export_key()[5]:
            return "Đã chọn dữ liệu thủ công. Xem và xuất riêng trong Nâng cao.", 7
        if g._preview_key() is None:
            return "Cần ghép IOS với CBCT của hàm đang mở.", 4
        return None

    def prepare_masks(self):
        """Only start on a successful load. A refresh must never retry inference."""
        if self.session.needs_clinic_segmentation() or (
                self.session.is_real_case() and self.session.demo_mode and not self.session.demo_bundle.masks
                and not self.advanced.checked):
            self._segment()

    def _get_seg_progress_event(self) -> Optional[Dict[str, Any]]:
        lock = getattr(self, "_seg_progress_lock", None)
        if lock is None:
            return getattr(self, "_seg_progress_event", None)
        with lock:
            ev = getattr(self, "_seg_progress_event", None)
            return dict(ev) if isinstance(ev, dict) else None

    def _set_seg_progress_event(self, event: Optional[Dict[str, Any]]) -> None:
        lock = getattr(self, "_seg_progress_lock", None)
        if lock is None:
            lock = Lock()
            self._seg_progress_lock = lock
        with lock:
            self._seg_progress_event = dict(event) if isinstance(event, dict) else None

    def _update_seg_progress_ui(self) -> None:
        bar = getattr(self, "seg_progress_bar", None)
        lbl = getattr(self, "seg_progress_label", None)
        dev_lbl = getattr(self, "seg_device_label", None)
        cancel_btn = getattr(self, "cancel_btn", None)
        active = bool(getattr(self, "_seg_job", None))
        cancelling = bool(getattr(self, "_seg_cancelling", False))
        show_progress = active or cancelling

        if not show_progress:
            if bar is not None:
                bar.setVisible(False)
            if lbl is not None:
                lbl.setText("")
                lbl.setVisible(False)
            if dev_lbl is not None:
                dev_lbl.setVisible(False)
            if cancel_btn is not None:
                cancel_btn.setText("Hủy tác vụ")
                cancel_btn.setEnabled(True)
            return

        if dev_lbl is not None:
            dev_lbl.setText(_configured_seg_device_label())
            dev_lbl.setVisible(True)

        started = getattr(self, "_seg_started_at", None)
        elapsed_s = max(0.0, time.monotonic() - started) if isinstance(started, (int, float)) else 0.0
        event = self._get_seg_progress_event()
        if cancelling:
            event = {"stage": "cancelling", "pct": None, "elapsed_s": elapsed_s}
        else:
            from ivn.seg_runner import sanitize_progress_event

            event = sanitize_progress_event(event)
            if event is None:
                event = {"stage": "preprocess", "pct": None, "elapsed_s": elapsed_s}

        pct = event.get("pct") if isinstance(event, dict) else None
        if bar is not None:
            if pct is None:
                bar.setRange(0, 0)
            else:
                bar.setRange(0, 100)
                bar.setValue(int(pct))
            bar.setVisible(True)
        if lbl is not None:
            lbl.setText(format_seg_progress_vi(event, elapsed_override_s=elapsed_s))
            lbl.setVisible(True)
        if cancel_btn is not None:
            if cancelling:
                cancel_btn.setText("Đang hủy…")
                cancel_btn.setEnabled(False)
                cancel_btn.setVisible(True)
            else:
                cancel_btn.setText("Hủy tác vụ")
                cancel_btn.setEnabled(True)

    def _segment(self):
        from ivn.seg_runner import sanitize_progress_event
        from ..logic.clinic_case_import import segment_clinic_case
        from ..logic.real_segmentation import run_real_segmentation

        s, bundle = self.session, self.session.demo_bundle
        if (self._seg_job or getattr(self, "_seg_cancelling", False)
                or not (s.demo_mode or s.is_clinic_case()) or s.layers.mode != "clinician"
                or not s.is_real_case() or bundle.masks):
            return
        flag = Event()
        job: Future = Future()
        home = Path(os.environ.get("IVN_SEG_HOME", Path.home() / "ImplantVN_seg"))
        run, source = ((segment_clinic_case, bundle) if s.is_clinic_case()
                       else (run_real_segmentation, bundle.case_key))
        accepts_progress = _callable_accepts_kwarg(run, "progress_cb")

        def _on_progress(event: Any) -> None:
            clean = sanitize_progress_event(event)
            if clean is not None:
                self._set_seg_progress_event(clean)

        self._set_seg_progress_event(None)
        self._seg_cancelling = False
        self._seg_cancelling_thread = None
        self._seg_started_at = time.monotonic()

        def _worker():
            if not job.set_running_or_notify_cancel():
                return
            try:
                if accepts_progress:
                    result = run(
                        source,
                        seg_home=home,
                        cancel_requested=flag.is_set,
                        progress_cb=_on_progress,
                    )
                else:
                    result = run(source, seg_home=home, cancel_requested=flag.is_set)
            except BaseException as exc:  # noqa: BLE001
                job.set_exception(exc)
            else:
                job.set_result(result)

        # Daemon thread avoids concurrent.futures atexit join hanging Slicer shutdown.
        thread = Thread(target=_worker, name="ivn-seg-worker", daemon=True)
        self._seg_job = (job, flag, bundle)
        self._seg_thread = thread
        thread.start()
        if s.is_clinic_case():
            self.shell._set_status("Đang phân đoạn CBCT tại máy bằng DentalSegmentator…")
        self._update_seg_progress_ui()
        self._seg_timer.start()
        self.refresh()

    def _finish_segmentation(self):
        if not self._seg_job:
            cancelling_thread = getattr(self, "_seg_cancelling_thread", None)
            if getattr(self, "_seg_cancelling", False):
                if cancelling_thread is not None and cancelling_thread.is_alive():
                    self._update_seg_progress_ui()
                    return
                self._seg_cancelling_thread = None
                self._seg_cancelling = False
                self._seg_started_at = None
                self._set_seg_progress_event(None)
                if getattr(self, "_seg_timer", None) is not None:
                    self._seg_timer.stop()
                self._update_seg_progress_ui()
                if hasattr(self, "message"):
                    self.show_message("Đã hủy tác vụ.")
                self.refresh()
            return
        if not self._seg_job[0].done():
            self._update_seg_progress_ui()
            return
        job, flag, bundle = self._seg_job
        self._seg_timer.stop()
        self._seg_job = None
        self._seg_thread = None
        self._seg_cancelling_thread = None
        self._seg_cancelling = False
        self._seg_started_at = None
        self._set_seg_progress_event(None)
        self._update_seg_progress_ui()
        if flag.is_set() or self.session.demo_bundle is not bundle or self.session.layers.mode != "clinician":
            self.refresh()
            return
        try:
            result = job.result()
            if self.session.is_clinic_case():
                if (not result.masks or result.case_key != bundle.case_key or result.pathway != bundle.pathway
                        or result.source_hashes != bundle.source_hashes):
                    raise ValueError("Phân đoạn sai ca hoặc hàm.")
                self.shell.install_clinic_case(result)
            elif self.session.demo_mode:
                self.shell.select_demo_case(bundle.case_key)
                self.shell.load_selected_demo()
        except Exception as exc:
            if self.session.is_clinic_case():
                from ivn.seg_runner import HOST_OOM_MESSAGE_VI, SegmentationHostOutOfMemory
                from ..logic.clinic_case_import import ClinicImportError
                from ..logic.real_segmentation import SegmentationUnavailable

                detail = "Phân đoạn thất bại. Kiểm tra DentalSegmentator tại máy và thử lại."
                if isinstance(exc, SegmentationHostOutOfMemory):
                    detail = HOST_OOM_MESSAGE_VI
                elif isinstance(exc, SegmentationUnavailable):
                    detail = "Kiểm tra cài đặt nnU-Net và trọng số DentalSegmentator tại máy."
                elif isinstance(exc, ClinicImportError):
                    detail = _sanitize_ui_status_text(str(exc))
                self.shell._set_status(_sanitize_ui_status_text("Chưa có phân đoạn. " + detail))
            else:
                from ivn.seg_runner import sanitize_diagnostic_text

                safe_detail = sanitize_diagnostic_text(str(exc))
                self._block(f"Kiểm tra DentalSegmentator tại máy và thử lại. {safe_detail}")
        self.refresh()

    def _on_app_about_to_quit(self):
        self.cancel(wait_seconds=2.5)

    def dispose(self):
        self.cancel(wait_seconds=2.5)
        app = getattr(self, "_quit_app", None)
        cb = getattr(self, "_quit_cb", None)
        self._quit_app = None
        if app is not None and cb is not None and hasattr(app, "aboutToQuit"):
            try:
                app.aboutToQuit.disconnect(cb)
            except (RuntimeError, TypeError, AttributeError) as exc:
                _LOGGER.warning(
                    "ChairsidePanel.dispose: disconnect aboutToQuit failed (%s)",
                    type(exc).__name__,
                )
                self._last_dispose_error = type(exc).__name__

    def cancel(self, *, wait_seconds: float = 0.0, user_initiated: bool = False):
        thread = getattr(self, "_seg_thread", None) or getattr(self, "_seg_cancelling_thread", None)
        self._seg_thread = None
        if self._seg_job:
            job, flag, _ = self._seg_job
            self._seg_job = None
            if getattr(self, "_seg_timer", None) is not None:
                self._seg_timer.stop()
            flag.set()
            job.cancel()
        if wait_seconds > 0 and thread is not None and thread.is_alive():
            thread.join(timeout=wait_seconds)
        if thread is not None and thread.is_alive():
            self._seg_cancelling_thread = thread
        else:
            self._seg_cancelling_thread = None
            self._seg_cancelling = False
            self._seg_started_at = None
            self._set_seg_progress_event(None)
        guide = self.shell.guide_export_panel
        guide.cancel_package()
        if guide._preview_future is not None:
            guide._clear_preview()
            guide.status.clear()
        reg_panel = getattr(self.shell, "reg_panel", None)
        cancel_auto = getattr(reg_panel, "cancel_auto", None)
        if callable(cancel_auto):
            try:
                cancel_auto(user_initiated=user_initiated)
            except TypeError:
                cancel_auto()

    def _cancel_clicked(self):
        self.cancel(user_initiated=True)
        cancelling_thread = getattr(self, "_seg_cancelling_thread", None)
        if cancelling_thread is not None and cancelling_thread.is_alive():
            self._seg_cancelling = True
            self._update_seg_progress_ui()
            if getattr(self, "_seg_timer", None) is not None:
                self._seg_timer.start()
            self.show_message("Đang hủy tác vụ phân đoạn…")
        else:
            self._seg_cancelling = False
            self._update_seg_progress_ui()
            self.show_message("Đã hủy tác vụ.")
        self.shell.refresh()

    def before_load(self):
        self.cancel()
        if hasattr(self, "quick_toggle"):
            self._close_quick()
        self.shell.implant_edit_panel._clear_autoplan()
        self.show_message("Đang kiểm tra dữ liệu và chuẩn bị ảnh chồng IOS…")
        self.body.setEnabled(False)

    def _summary(self):
        shell, s = self.shell, self.session
        b = s.demo_bundle
        if b is None:
            return "Mở ca DICOM + IOS hoặc chọn ca mẫu. Chỉ dùng cho nghiên cứu nội bộ."
        if self.page == 1:
            if not s.is_real_case():
                return "Ca phantom · kiểm tra quy trình trên dữ liệu tổng hợp."
            if self._seg_job:
                return "Đang phân đoạn tại máy…"
            if not b.masks:
                return "Chưa có phân đoạn. Kiểm tra DentalSegmentator tại máy."
            if shell.reg_panel._model is not None and shell.reg_panel._model.GetParentTransformNode() is not None:
                proposal = getattr(shell.reg_panel, "last_proposal", None)
                metrics = getattr(proposal, "metrics", None)
                parts = []
                if isinstance(metrics, dict):
                    rms = metrics.get("surface_rms_mm")
                    overlap = metrics.get("overlap_fraction")
                    if isinstance(rms, (int, float)) and not isinstance(rms, bool) and math.isfinite(float(rms)):
                        parts.append(f"RMS {float(rms):.2f} mm")
                    if isinstance(overlap, (int, float)) and not isinstance(overlap, bool) and math.isfinite(float(overlap)):
                        parts.append(f"phủ {float(overlap) * 100.0:.0f}%")
                metric_note = f" ({' · '.join(parts)})" if parts else ""
                return f"CBCT và IOS · Khớp tạm{metric_note}, cần kiểm tra. Chưa xác nhận sai số độc lập."
            return "Chưa ghép IOS. " + _sanitize_ui_status_text(str(shell.reg_panel._status.text).split("\n")[0])
        if self.page == 2:
            hint = getattr(b, "fdi_suggestion", {}).get("suggested_fdi")
            suggestion = f"Gợi ý FDI {hint}, chưa xác nhận. " if hint and not s.real_fdi_confirmed else ""
            if s.is_real_case() and s.demo_mode and not s.real_seed:
                return suggestion + "Kéo trụ trên ảnh hoặc đổi cỡ. Tâm ảnh chỉ dùng minh họa."
            return suggestion + "Kiểm tra vị trí, trục và cỡ trụ."
        pose = s.current_real_pose()
        guide = shell.guide_export_panel
        lines = ["Từ vị trí trụ hiện tại" if guide._auto_mode() else "Chưa có vị trí hoặc đang dùng đường viền thủ công"]
        if pose:
            lines.append(pose.summary_vi())
        lines.append("Kit chưa xác nhận · Chỉ dùng nghiên cứu.")
        if self.page == 3:
            if s.demo_mode:
                lines.append(PREVIEW_LABEL)
            else:
                lines.append("Kiểm định không dùng bản xem thử Trải nghiệm.")
        else:
            version = s.gate.graph.a["implant_candidates"].version
            lines.append(f"Trụ v{version} · STL nghiên cứu, metadata và PDF " + ("nháp" if s.demo_mode else "qua kiểm định"))
        if guide.status.text:
            lines.append(_sanitize_ui_status_text(str(guide.status.text)))
        return "\n".join(lines)

    def refresh(self):
        if self._syncing or self.shell._closing or self.shell._loading:
            return
        self._syncing = True
        try:
            self._sync()
        finally:
            self._syncing = False

    def _sync(self):
        s, shell = self.session, self.shell
        step = s.current_step
        readonly = s.layers.mode != "clinician"
        bundle = getattr(s, "demo_bundle", None)
        context = (id(s.gate), id(bundle), s.workflow_mode, s.layers.mode)
        need_reset_scroll = False
        if context != self._context:
            self.cancel()
            self.technical_step(step)
            self._context = context
            need_reset_scroll = True
        if step not in PAGE_STEPS[self.page - 1] and step != self.tool:
            self.technical_step(step)
            need_reset_scroll = True
        if self.tool is not None and self.page in (3, 4) and (
                s.gate.is_intake_blocked is not False or not s.step_available(self.tool)):
            self.technical_step(step)
            need_reset_scroll = True
        expanded = self.advanced.checked
        inline = self.tool is not None and not expanded
        compact = not inline and not expanded
        view_mode = (expanded, inline, self.page, self.tool, step)
        if view_mode != getattr(self, "_last_view_mode", None):
            self._last_view_mode = view_mode
            need_reset_scroll = True
        self.case.setText("Tư vấn · chỉ đọc" if readonly else case_line(s))
        self.body.setVisible(compact and not readonly)
        self.body.setEnabled(not readonly and not shell._loading)
        self.nav.setVisible(not expanded and not readonly)
        self.inline.setVisible(inline and not readonly)
        shell._advanced.setVisible(expanded)
        self.change.setEnabled(not readonly and not shell._loading)
        self.back.setEnabled(expanded or inline or self.page > 1)
        for action, button in (
            ("undo", self.undo),
            ("redo", self.redo),
            ("save", self.save),
            ("open", self.open_session),
        ):
            button.setEnabled(self._session_target(action) is not None)
        self.next_action.setVisible(compact and not readonly)
        if readonly:
            self.show_message("")
        for i, button in self.pages.items():
            button.setChecked(i == self.page)
            button.setStyleSheet("font-weight:bold; color:white; background:#155e75;" if button.checked else "")
        self.title.setText(f"{self.page}/4 · {TITLES[self.page-1]}")
        if inline:
            _move(shell._step_stack, self.inline_layout, 2)
            self.close_tool.setText("Trở về · " + TITLES[self.page-1])
        else:
            _move(shell._step_stack, shell._flow_layout, len(STEPS) + 1)
        _move(shell._case_picker, shell._advanced.layout() if expanded else self.intake_layout, 2 if expanded else 0)
        self.intake.setVisible(self.page == 1)
        edit = shell.implant_edit_panel
        sizing = compact and self.page == 2 and step == 7 and edit.editor is not None
        self.implant.setVisible(sizing)
        _move(edit.size_box, self.implant_layout if sizing else edit.size_home, 1 if sizing else 3)
        for widget in (edit.catalog_title, edit.catalog_combo):
            widget.setVisible(not sizing or edit.catalog_combo.count > 1)
        if not compact or readonly:
            if need_reset_scroll:
                self.reset_scroll()
            return
        self.summary.setText(self._summary())
        if sizing:
            level, text = safety_feedback(edit.editor, s)
            color = {"fail": "#991b1b", "wait": "#92400e", "pass": "#166534"}[level]
            self.safety.setStyleSheet(f"background:{color};color:white;padding:5px;")
            self.safety.setText(text)
            self.restore.setEnabled(edit.restore_btn.enabled)
            self.use_pose.setVisible(edit.editor.preview_only and edit.editor.is_edited
                                     and edit.editor.current_pose.platform_lps != edit.editor.ai_pose.platform_lps)
        loaded = s.demo_bundle is not None
        self.tools.setVisible(loaded and self.page < 3)
        for i, button in self.tool_buttons.items():
            button.setVisible(i in PAGE_STEPS[self.page - 1] or (i == 2 and self.page == 2))
        self.segment.setVisible((s.demo_mode or s.is_clinic_case()) and s.is_real_case()
                                and not s.demo_bundle.masks and not self._seg_job)
        readiness_card = getattr(self, "readiness_card", None)
        readiness_btn = getattr(self, "readiness_action_btn", None)
        if readiness_card is not None or readiness_btn is not None:
            readiness = self.case_readiness_summary()
            if readiness_card is not None:
                readiness_card.setText(readiness.format_card_text())
            if readiness_btn is not None:
                readiness_btn.setText(readiness.suggested_action_label_vi)
                readiness_btn.setToolTip(readiness.next_hint_vi)
                can_act = (
                    not readiness.readonly
                    and readiness.suggested_action_id not in ("readonly", "wait_segmentation")
                )
                readiness_btn.setEnabled(can_act)
        self.review.setVisible(loaded and not s.demo_mode and self.page != 3)
        status = s.gate.step_status(step)
        if not s.demo_mode:
            versions = ", ".join(f"v{s.gate.graph.a[a].version}" for a in status.artifacts)
            self.review_text.setText(f"{step}. {status.title_vi} · {versions}\n{status.state_label_vi} {status.provenance_badge}")
            self.approve.setVisible(step != 8 and status.state != "approved")
            self.approve.setEnabled(s.step_available_strict(step))
        guide = shell.guide_export_panel
        reg_busy = bool(getattr(getattr(shell, "reg_panel", None), "auto_busy", False))
        busy = bool(
            self._seg_job
            or getattr(self, "_seg_cancelling", False)
            or guide._preview_future
            or guide._package_job
            or reg_busy
        )
        preview_ready = self.page >= 3 and s.demo_mode and self._preview_ready()
        self.next_action.setText(next_action_vi(s, self.page, preview_ready=preview_ready, busy=busy))
        show_quick = loaded and self.page in (3, 4)
        self.quick_toggle.setVisible(show_quick)
        can_open = show_quick and not busy and s.gate.is_intake_blocked is False
        self.quick_toggle.setEnabled(can_open)
        if not can_open:
            self.quick_toggle.setChecked(False)
        self.quick_drill.setEnabled(can_open and guide._drill_available() and s.step_available(7))
        self.quick_window.setEnabled(can_open and s.step_available(7))
        self.quick_print.setEnabled(can_open and s.is_real_case() and s.step_available(6))
        self.cancel_btn.setVisible(busy)
        self._update_seg_progress_ui()
        self.primary.setEnabled(
            not busy
            and getattr(s.gate, "is_intake_blocked", None) is False
            and not s.needs_clinic_segmentation()
        )
        self.primary.setVisible(loaded)
        title = ("Đặt implant", "Tạo máng", "Xem trước và kiểm tra", "Xuất gói nháp")[self.page - 1]
        if not s.demo_mode:
            todo = page_state(s, self.page).next_step
            if self.page == 3:
                title = "Kiểm tra quyền xuất"
            elif todo and not (todo == 9 and self.page == 2):
                title = f"Mở mục {todo} để kiểm tra"
            elif self.page == 4:
                title = "Xuất gói nghiên cứu" if s.is_real_case() else "Xuất báo cáo PDF"
        elif self.page == 3:
            title = "Kiểm tra gói xuất" if preview_ready else "Tạo máng xem trước"
        elif self.page == 4:
            if not s.is_real_case():
                title = "Kiểm tra quyền xuất PDF"
            elif not preview_ready:
                title = "Xem lại máng trước khi xuất"
        self.primary.setText(title)
        self.primary.setAccessibleName(title)
        if need_reset_scroll:
            self.reset_scroll()
