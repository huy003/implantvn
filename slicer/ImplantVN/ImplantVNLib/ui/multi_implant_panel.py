"""Step 7 research drawer. Only the UI thread owns widgets and MRML nodes."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import math
import re
from threading import Event
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier
from ivn.review import ReviewGraph

from ..logic import bar_framework_step as bar_step
from ..logic import mua_drawpath_step as mua_step
from ..logic import multi_implant_step as multi
from ..logic import overdenture_locator_step as locator_step
from ..logic import papilla_platform_step as papilla_step
from ..logic import passive_fit_step as passive_step
from ..logic.guide_export_step import mesh_from_model_node, points_from_markups_node
from ..logic.implant_edit import EditPose, PlacementEditor, SlicerImplantScene
from ..logic.mrml_bridge import model_node_from_mesh_lps
from ..logic.multi_implant_step import MAX_MULTI_SITES
from ..logic.real_sample import is_real_key
from .implant_edit import bundle_drafts_token, set_mpr_projection_visible, tune_mpr_interaction_ring
from .scroll_reveal import reveal_widget_in_scroll

_LOG = logging.getLogger(__name__)
_PAPILLA_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="papilla-qc")
_ALLONX_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="allonx-qc")

MODE_FIXED_BRIDGE = "fixed_bridge"
MODE_ALLONX_BAR_MUA = "allonx_bar_mua"
MODE_OVERDENTURE_LOCATOR = "overdenture_locator"
PROSTHETIC_MODES: Tuple[Tuple[str, str], ...] = (
    (MODE_FIXED_BRIDGE, "Cầu cố định"),
    (MODE_ALLONX_BAR_MUA, "All-on-X Bar + MUA"),
    (MODE_OVERDENTURE_LOCATOR, "Overdenture Locator"),
)
ALLONX_QC_KEYS: Tuple[str, ...] = (
    "passive_fit",
    "mua_drawpath",
    "bar_framework",
    "overdenture_locator",
    "provisional_pickup",
)

_BUSY_TEXT_VI = "Đang tính..."
_QUIET_MARKUPS_KEYS = frozenset({"axis", "samples", "centers"})
_GLYPH_SCALE_MARKUPS_KEYS = frozenset({"axis", "buccal", "samples", "centers"})
_MARKUP_GLYPH_SIZE_MM = 1.2
_MARKUP_GLYPH_SCALE_PCT = 1.0
_MARKUP_OPACITY = 0.75

_MRML_NODE_LABELS_VI: Dict[str, str] = {
    "axis": "Mốc hướng lắp (3 điểm)",
    "buccal": "Mốc hướng má ngoài (2 điểm)",
    "centers": "Tâm từng đơn vị mão",
    "samples": "Điểm thành trong Ti-base",
    "gingiva": "Lưới nướu",
    "opposing": "Lưới hàm đối",
    "left": "Răng kề đầu",
    "right": "Răng kề cuối",
}
_MRML_ROLE_FALLBACK_VI: Dict[str, str] = {
    "axis": "Điểm đánh dấu",
    "buccal": "Điểm đánh dấu",
    "centers": "Điểm đánh dấu",
    "samples": "Điểm đánh dấu",
    "gingiva": "Lưới mô hình",
    "opposing": "Lưới mô hình",
    "left": "Lưới mô hình",
    "right": "Lưới mô hình",
}
_RICH_TEXT_OR_PATH_RE = re.compile(
    r"[<>\\/:]|&(?:lt|gt|amp|quot|#\d+|#x[0-9a-fA-F]+);",
    re.IGNORECASE,
)


def _plain_text_str(value: Any) -> str:
    if isinstance(value, str):
        return str.__str__(value)
    return ""


def _safe_index_label(role_fallback: str, index: Optional[int]) -> str:
    base = role_fallback or "Dữ liệu mô hình"
    if isinstance(index, int) and not isinstance(index, bool) and index > 0:
        return f"{base} #{index}"
    return base


def _is_safe_mrml_display_name(raw: str) -> bool:
    if not raw or len(raw) > 64:
        return False
    if _RICH_TEXT_OR_PATH_RE.search(raw):
        return False
    if any(ch in raw for ch in ("\r", "\n", "\t", "\x00")):
        return False
    try:
        cleaned = validate_clean_identifier(
            raw,
            field_name="mrml_node_name",
            ascii_only=False,
            max_len=64,
            allow_iso_utc=False,
            allow_dicom_geometry_keys=False,
        )
    except (PhiF06GuardError, ValueError, TypeError):
        return False
    return cleaned == raw


def format_mrml_node_label_vi(
    node_name: Any,
    *,
    fallback: str = "",
    slot_key: Optional[str] = None,
    safe_index: Optional[int] = None,
) -> str:
    """Return a plain-text, PHI/F06-safe Vietnamese display label for a MRML node name.

    Only emits either an allowlisted Vietnamese role label or a plain-text name
    explicitly validated by ``ivn.phi_f06_guard.validate_clean_identifier``. Any
    rejected/suspicious string (PHI, DICOM tag, HU claim, path, rich text/HTML)
    falls back to a safe Vietnamese role label plus optional deterministic index.
    """
    raw = _plain_text_str(node_name).strip()
    role_fallback = _MRML_ROLE_FALLBACK_VI.get(slot_key or "", "") or fallback or "Chưa chọn"
    if not raw:
        return fallback or "Chưa chọn"
    mapped = _MRML_NODE_LABELS_VI.get(raw)
    if mapped is not None:
        return mapped
    if _is_safe_mrml_display_name(raw):
        return raw
    return _safe_index_label(role_fallback, safe_index)


def _resolve_index_node_uid(index: Any, combo_box: Any, qt_mod: Any) -> str:
    """Extract MRML node ID from a popup ``QModelIndex`` using Slicer/Qt roles or ``nodeFromIndex``."""
    if index is not None:
        data_fn = getattr(index, "data", None)
        if callable(data_fn):
            roles: List[Any] = []
            try:
                import slicer  # type: ignore[import-not-found]

                scene_model = getattr(slicer, "qMRMLSceneModel", None)
                uid_role = getattr(scene_model, "UIDRole", None) if scene_model is not None else None
                if uid_role is not None:
                    roles.append(uid_role)
            except ImportError as exc:
                _LOG.debug("MultiImplantPanel._resolve_index_node_uid slicer unavailable (%s)", type(exc).__name__)
            qt_ns = getattr(qt_mod, "Qt", None)
            user_role = getattr(qt_ns, "UserRole", None) if qt_ns is not None else None
            if user_role is not None:
                try:
                    uid_role_fallback = int(user_role) + 1
                    if uid_role_fallback not in roles:
                        roles.append(uid_role_fallback)
                except (TypeError, ValueError) as exc:
                    _LOG.debug("MultiImplantPanel._resolve_index_node_uid UserRole+1 skipped (%s)", type(exc).__name__)
                if user_role not in roles:
                    roles.append(user_role)
            for role in roles:
                try:
                    val = data_fn(role)
                    if isinstance(val, str) and val.strip():
                        return str.__str__(val).strip()
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOG.debug("MultiImplantPanel._resolve_index_node_uid data(role) skipped (%s)", type(exc).__name__)
    if combo_box is not None and index is not None:
        node_fn = getattr(combo_box, "nodeFromIndex", None)
        if callable(node_fn):
            try:
                row_attr = getattr(index, "row", None)
                raw_row = row_attr() if callable(row_attr) else row_attr
                if raw_row is not None and not isinstance(raw_row, bool):
                    row_idx = int(raw_row)
                    if row_idx >= 0:
                        node = node_fn(row_idx)
                        get_id = getattr(node, "GetID", None) if node is not None else None
                        if callable(get_id):
                            nid = get_id()
                            if isinstance(nid, str) and nid.strip():
                                return str.__str__(nid).strip()
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOG.debug("MultiImplantPanel._resolve_index_node_uid nodeFromIndex skipped (%s)", type(exc).__name__)
    return ""


def _make_mrml_vi_delegate(
    qt_mod: Any,
    *,
    slot_key: Optional[str] = None,
    combo_box: Any = None,
    index_for_uid: Any = None,
) -> Any:
    """Build a read-only ``QStyledItemDelegate`` sanitizing MRML names with shared node indices."""
    base_cls = getattr(qt_mod, "QStyledItemDelegate", None)
    if base_cls is None:
        return None
    role_fallback = _MRML_ROLE_FALLBACK_VI.get(slot_key or "", "Dữ liệu mô hình")
    try:
        class _VietnameseNodeDelegate(base_cls):  # type: ignore[misc,valid-type]
            def _label_for(self, raw_value: Any, index: Any = None) -> str:
                raw = _plain_text_str(raw_value).strip()
                if not raw:
                    return "Chưa chọn"
                mapped = _MRML_NODE_LABELS_VI.get(raw)
                if mapped is not None:
                    return mapped
                if _is_safe_mrml_display_name(raw):
                    return raw
                safe_idx: Optional[int] = None
                if callable(index_for_uid):
                    uid = _resolve_index_node_uid(index, combo_box, qt_mod)
                    if uid:
                        safe_idx = index_for_uid(slot_key, uid)
                return _safe_index_label(role_fallback, safe_idx)

            def initStyleOption(self, option: Any, index: Any) -> None:  # noqa: N802
                try:
                    super().initStyleOption(option, index)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOG.debug("MultiImplantPanel.initStyleOption super skipped (%s)", type(exc).__name__)
                raw_text = getattr(option, "text", None)
                if not raw_text and index is not None and callable(getattr(index, "data", None)):
                    qt_ns = getattr(qt_mod, "Qt", None)
                    disp_role = getattr(qt_ns, "DisplayRole", 0) if qt_ns is not None else 0
                    try:
                        raw_text = index.data(disp_role)
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        raw_text = ""
                if hasattr(option, "text"):
                    option.text = self._label_for(raw_text, index=index)

            def displayText(self, value: Any, locale: Any) -> str:  # noqa: N802
                try:
                    base_txt = super().displayText(value, locale)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    base_txt = _plain_text_str(value)
                return self._label_for(base_txt, index=None)

        return _VietnameseNodeDelegate()
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOG.debug("MultiImplantPanel._make_mrml_vi_delegate skipped (%s)", type(exc).__name__)
        return None


def _inner_qcombobox(box: Any, qt_mod: Any) -> Any:
    combo_fn = getattr(box, "comboBox", None)
    if callable(combo_fn):
        try:
            inner = combo_fn()
            if inner is not None:
                return inner
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOG.debug("MultiImplantPanel._inner_qcombobox comboBox skipped (%s)", type(exc).__name__)
    qcombo_cls = getattr(qt_mod, "QComboBox", None)
    find_child = getattr(box, "findChild", None)
    if qcombo_cls is not None and callable(find_child):
        try:
            return find_child(qcombo_cls)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOG.debug("MultiImplantPanel._inner_qcombobox findChild skipped (%s)", type(exc).__name__)
    return None


def _widget_text(lbl: Any) -> str:
    val = getattr(lbl, "text", "")
    return str((val() if callable(val) else val) or "")


def _scale_down_markup_glyphs(node: Any, key: str) -> None:
    """Scale down 2D MPR markup glyph circles without altering label visibility."""
    if key not in _GLYPH_SCALE_MARKUPS_KEYS or node is None:
        return
    get_disp = getattr(node, "GetDisplayNode", None)
    disp = get_disp() if callable(get_disp) else None
    if disp is None:
        return
    if (
        hasattr(disp, "SetUseGlyphScale")
        and callable(disp.SetUseGlyphScale)
        and hasattr(disp, "SetGlyphSize")
        and callable(disp.SetGlyphSize)
    ):
        disp.SetUseGlyphScale(False)
        disp.SetGlyphSize(_MARKUP_GLYPH_SIZE_MM)
    elif hasattr(disp, "SetGlyphScale") and callable(disp.SetGlyphScale):
        disp.SetGlyphScale(_MARKUP_GLYPH_SCALE_PCT)
    if hasattr(disp, "SetSliceProjection") and callable(disp.SetSliceProjection):
        disp.SetSliceProjection(False)
    if hasattr(disp, "SetOpacity") and callable(disp.SetOpacity):
        disp.SetOpacity(_MARKUP_OPACITY)


def _quiet_markups_display(node: Any, key: str) -> None:
    """Hide overlapping 2D/3D text callouts and scale down MPR glyph rings on auxiliary markups."""
    if key not in _QUIET_MARKUPS_KEYS or node is None:
        return
    get_disp = getattr(node, "GetDisplayNode", None)
    disp = get_disp() if callable(get_disp) else None
    if disp is None:
        return
    if hasattr(disp, "SetTextScale") and callable(disp.SetTextScale):
        disp.SetTextScale(0.0)
    if hasattr(disp, "SetPropertiesLabelVisibility") and callable(disp.SetPropertiesLabelVisibility):
        disp.SetPropertiesLabelVisibility(False)
    if hasattr(disp, "SetPointLabelsVisibility") and callable(disp.SetPointLabelsVisibility):
        disp.SetPointLabelsVisibility(False)
    _scale_down_markup_glyphs(node, key)


_TOKEN_VI_MAP: Tuple[Tuple[str, str], ...] = (
    ("PLATFORM_SINK_TOO_SHALLOW", "Độ chìm bệ implant chưa đạt mức tối thiểu"),
    ("PLATFORM_SINK_TOO_DEEP", "bệ implant đặt quá sâu dưới mào xương"),
    ("TISSUE_LEVEL_COLLAR_SUBMERGED", "Chiều cao phần cổ trụ trên mào xương chưa đủ"),
    ("PLATFORM_SWITCH_OFFSET_INSUFFICIENT", "độ lùi chuyển bệ chưa đủ"),
    ("INTER_IMPLANT_CRESTAL_SPACING_VIOLATION", "hai cổ trụ đặt quá gần nhau dễ tiêu gai nướu"),
    ("IMPLANT_TO_TOOTH_SPACING_VIOLATION", "cổ trụ quá sát chân răng tự nhiên kề cận"),
    ("PAPILLA_CONTACT_TO_CREST_EXCEEDED", "khoảng cách điểm tiếp xúc tới mào xương vượt ngưỡng"),
    ("BUCCAL_COLLAR_WALL_TOO_THIN", "vách xương mặt ngoài cổ trụ quá mỏng"),
    ("BUCCAL_COLLAR_WALL_UNAVAILABLE", "chưa đo được vách xương mặt ngoài cổ trụ"),
    ("BUCCAL_DIRECTION_UNVERIFIED", "chưa xác minh hướng má ngoài"),
    ("CROSS_QUADRANT_MIDLINE_UNVERIFIED", "chưa xác minh cặp trụ qua đường giữa"),
    ("BONE_GRID_PRECISION_BAND", "sai số nằm trong dải bước lưới xương AI"),
    ("PAPILLA_EVIDENCE_UNAVAILABLE", "chưa có dữ liệu đánh giá gai nướu"),
    ("PAPILLA_EVIDENCE_UNVERIFIED", "bằng chứng gai nướu chưa được xác minh"),
    ("NO_CRESTAL_BONE_OVERLAP", "chưa chồng lấp với bề mặt mào xương"),
    ("MESH_TOPOLOGY_INVALID", "lưới bề mặt không hợp lệ"),
    ("INSUFFICIENT_SITES_FOR_PASSIVE_FIT", "chưa đủ số trụ để đánh giá độ khít thụ động"),
    ("DRAW_PATH_DEVIATION_EXCEEDED", "góc lệch so với hướng rút chung vượt ngưỡng"),
    ("DRAW_PATH_DIVERGENCE_EXCEEDED", "độ phân kỳ trụ vượt giới hạn lắp chung"),
    ("PAIRWISE_MUA_DIVERGENCE_EXCEEDED", "góc lệch giữa hai trụ MUA vượt ngưỡng"),
    ("PAIRWISE_DIVERGENCE_EXCEEDED", "góc phân kỳ giữa hai trụ vượt giới hạn"),
    ("NO_VALID_MUA_CORRECTION", "không tìm được cấu hình góc MUA hợp lệ"),
    ("PLATFORM_SPACING_BELOW_MIN", "khoảng cách giữa hai bệ trụ quá nhỏ"),
    ("COINCIDENT_PLATFORMS", "hai bệ implant trùng vị trí"),
    ("INSUFFICIENT_MUA_SITES", "chưa đủ số trụ MUA để kiểm tra"),
    ("MUA_PLATFORM_COLLISION_OR_CROWDING", "hai bệ MUA quá sát hoặc giao nhau"),
    ("DRIVER_ACCESS_CONFLICT", "lối đưa đầu vặn bị cản trở"),
    ("PLATFORM_HEIGHT_STEP_EXCEEDED", "chênh lệch chiều cao giữa các bệ vượt ngưỡng"),
    ("ARCH_SPAN_INSUFFICIENT", "nhịp cung hàm chưa đủ để bố trí trụ"),
    ("CROSS_SECTION_AREA_TOO_SMALL", "diện tích mặt cắt ngang thanh khung quá nhỏ"),
    ("SECTION_MODULUS_TOO_SMALL", "mô-men kháng uốn thanh khung quá nhỏ"),
    ("INTER_IMPLANT_SPAN_EXCEEDED", "nhịp nối giữa hai trụ vượt giới hạn uốn"),
    ("CANTILEVER_SPAN_EXCEEDED", "chiều dài cánh vươn vượt giới hạn"),
    ("CANTILEVER_RATIO_EXCEEDED", "tỷ lệ cánh vươn vượt giới hạn an toàn"),
    ("BENDING_STRESS_SAFETY_VIOLATION", "ứng suất uốn vượt hệ số an toàn"),
    ("SHEFFIELD_PASSIVE_GAP_EXCEEDED", "khe hở kiểm thử thụ động vượt dung sai"),
    ("COPING_COLLAR_WALL_TOO_THIN", "thành vòng chụp nối quá mỏng"),
    ("BEAM_DEFLECTION_EXCEEDED", "độ võng thanh khung vượt giới hạn"),
    ("INSUFFICIENT_ATTACHMENTS", "chưa đủ số trụ gắn hàm phủ"),
    ("MISSING_BILATERAL_RETENTION", "thiếu neo giữ cân xứng hai bên cung hàm"),
    ("INDIVIDUAL_DIVERGENCE_EXCEEDED", "độ nghiêng một trụ vượt khả năng chụp giữ"),
    ("INTER_ATTACHMENT_SPAN_OUT_OF_RANGE", "khoảng cách giữa hai đầu nối ngoài phạm vi"),
    ("HINGE_LINE_ASYMMETRY_EXCEEDED", "đường bản lề hàm phủ bị lệch hai bên"),
    ("INSUFFICIENT_HOUSING_VERTICAL_SPACE", "không gian đứng không đủ chứa nắp chụp giữ"),
    ("HOUSING_FLANGE_WALL_TOO_THIN", "thành nền nhựa quanh nắp chụp giữ quá mỏng"),
    ("BRIDGE_CONNECTOR_AREA_TOO_SMALL", "diện tích cầu nối quá nhỏ"),
    ("BRIDGE_SECTION_MODULUS_TOO_SMALL", "mô-men kháng uốn cầu nối quá nhỏ"),
    ("BRIDGE_HEIGHT_TOO_SMALL", "chiều cao cầu nối quá nhỏ"),
    ("CONNECTOR_AREA_BELOW_MIN", "diện tích cầu nối dưới ngưỡng"),
    ("CONNECTOR_HEIGHT_BELOW_MIN", "chiều cao cầu nối dưới ngưỡng"),
    ("SECTION_MODULUS_BELOW_MIN", "mô-men kháng uốn cầu nối dưới ngưỡng"),
    ("PONTIC_SOFT_TISSUE_OVERCOMPRESSION", "nhịp cầu đè nướu quá mức"),
    ("ivn_estimated_no_bsr_formula", "ước lượng ImplantVN"),
    ("bsr_observed", "tham khảo kỹ thuật"),
    ("bone_level", "ngang xương"),
    ("tissue_level", "ngang nướu"),
    ("draft_ai", "bản nháp chưa duyệt"),
    ("sim-kit", "bộ khoan mô phỏng"),
    ("sim-K", "bộ khoan mô phỏng"),
    ("sim-I", "implant mô phỏng"),
    ("sim-S", "ống dẫn mô phỏng"),
)


def _empty_allonx_bundles() -> Dict[str, Optional[Dict[str, Any]]]:
    return {key: None for key in ALLONX_QC_KEYS}


def _set_scene_mpr_projection(scene: Any, visible: bool) -> None:
    set_mpr_projection_visible(scene, visible)


_BRIDGE_TIBASE_VIOLATION_VI: Dict[str, str] = {
    "connector_area_below_min": "diện tích cầu nối dưới ngưỡng",
    "section_modulus_below_min": "mô-men kháng uốn cầu nối dưới ngưỡng",
    "occluso_gingival_height_below_min": "chiều cao cầu nối dưới ngưỡng",
    "pontic_compression_exceeds_limit": "độ nén nhịp cầu lên nướu vượt ngưỡng",
    "pontic_ridge_lap_overhang": "đáy nhịp cầu dạng yên ngựa gây đọng thức ăn",
    "axial_seating_gap": "khe hở ngồi dọc trục trên bệ Ti-base",
    "socket_radial_interference": "cản trở hướng kính trong ổ Ti-base",
    "chimney_radial_perforation": "thủng thành bên ống khói Ti-base",
    "radial_wall_below_min": "bề dày thành bên Ti-base dưới ngưỡng",
    "chimney_occlusal_perforation": "thủng mặt nhai ống khói Ti-base",
    "occlusal_cap_below_min": "bề dày nắp mặt nhai Ti-base dưới ngưỡng",
}
_BRIDGE_PREFIX_RE = re.compile(r"\bbridge:([^:,\s]+):([a-z0-9_]+)\b")
_TIBASE_PREFIX_RE = re.compile(r"\btibase:([^:,\s]+):([a-z0-9_]+)\b")


def _replace_prefixed_violation(match: Any, prefix_vi: str) -> str:
    item_id = match.group(1)
    code = match.group(2)
    desc = _BRIDGE_TIBASE_VIOLATION_VI.get(code, code)
    return f"{prefix_vi} {item_id}: {desc}"


_MI_DRAFT_PASS_STYLE = "background-color: #115e59; color: #f0fdfa; border-left: 4px solid #2dd4bf; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_MI_FAIL_STYLE = "background-color: #7f1d1d; color: #fef2f2; border-left: 4px solid #f87171; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_MI_UNKNOWN_STYLE = "background-color: #78350f; color: #fffbeb; border-left: 4px solid #f59e0b; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_OPPOSING_GHOST_OPACITY = 0.16
_OPPOSING_GHOST_COLOR = (0.74, 0.78, 0.84)
_OPPOSING_GHOST_NAME_VI = "Bao giới hạn hàm đối (NHÁP)"
_GINGIVA_GHOST_OPACITY = 0.22
_GINGIVA_GHOST_COLOR = (0.90, 0.65, 0.68)
_BRIDGE_PREVIEW_OPACITY = 0.62
_BRIDGE_PREVIEW_BONE_OPACITY = 0.25
_BRIDGE_BONE_SEGMENT_IDS = ("ivn_bone", "ivn_mandible", "ivn_maxilla")
_BRIDGE_LEGEND_VI = (
    "Chú giải 3D: Khung mờ xám = Bao giới hạn hàm đối (NHÁP) · "
    "Cầu đỏ/vàng = Cầu ảo (NHÁP) · Trụ = Implant đa trụ"
)
_BRIDGE_BLOCKED_COLOR = (0.92, 0.34, 0.28)
_BRIDGE_OK_COLOR = (1.0, 0.83, 0.48)


def _mi_qc_pill_style(status_or_text: str) -> str:
    s = str(status_or_text or "").upper()
    if not s.strip():
        return ""
    if "FAIL" in s or "BLOCKED" in s or "KHÔNG ĐẠT" in s or "CHẶN" in s:
        return _MI_FAIL_STYLE
    if "UNKNOWN" in s or "QC_UNAVAILABLE" in s or "CHƯA" in s:
        return _MI_UNKNOWN_STYLE
    if "PASS" in s or "ĐẠT" in s:
        return _MI_DRAFT_PASS_STYLE
    return _MI_UNKNOWN_STYLE


def _apply_mi_pill_style(label: Any, text: str, *, explicit_status: Optional[str] = None) -> None:
    if label is None or not callable(getattr(label, "setStyleSheet", None)):
        return
    clean = str(text or "").strip()
    if not clean:
        label.setStyleSheet("")
        return
    if clean == _BUSY_TEXT_VI or clean.startswith("Đang "):
        label.setStyleSheet(_MI_UNKNOWN_STYLE)
        return
    label.setStyleSheet(_mi_qc_pill_style(explicit_status if explicit_status is not None else clean))


def _autofit_report_height(report_widget: Any, text: str) -> None:
    if report_widget is None:
        return
    clean = str(text or "")
    if not clean.strip():
        if hasattr(report_widget, "setMinimumHeight") and callable(report_widget.setMinimumHeight):
            report_widget.setMinimumHeight(72)
        return
    doc_lines = sum(max(1, (len(p) + 41) // 42) for p in clean.splitlines())
    doc_fn = getattr(report_widget, "document", None)
    if callable(doc_fn):
        try:
            doc = doc_fn()
            bc = doc.blockCount() if doc is not None and callable(getattr(doc, "blockCount", None)) else 0
            if bc > 0:
                doc_lines = max(doc_lines, int(bc))
        except (AttributeError, RuntimeError, TypeError, ValueError):
            pass
    target_h = min(420, max(72, doc_lines * 18 + 20))
    if hasattr(report_widget, "setMinimumHeight") and callable(report_widget.setMinimumHeight):
        report_widget.setMinimumHeight(target_h)
    if hasattr(report_widget, "setMaximumHeight") and callable(report_widget.setMaximumHeight):
        report_widget.setMaximumHeight(420)
    if hasattr(report_widget, "updateGeometry") and callable(report_widget.updateGeometry):
        report_widget.updateGeometry()


def _format_clinician_vi_text(text: str) -> str:
    out = str(text or "")
    out = _BRIDGE_PREFIX_RE.sub(lambda m: _replace_prefixed_violation(m, "cầu"), out)
    out = _TIBASE_PREFIX_RE.sub(lambda m: _replace_prefixed_violation(m, "mão Ti-base"), out)
    for code, desc in _BRIDGE_TIBASE_VIOLATION_VI.items():
        if code in out:
            out = out.replace(code, desc)
    for raw_tok, vi_tok in _TOKEN_VI_MAP:
        out = out.replace(raw_tok, vi_tok)
    out = out.replace("trụ ngang xương (ngang xương)", "trụ ngang xương")
    out = out.replace("trụ ngang nướu (ngang nướu)", "trụ ngang nướu")
    out = out.replace("ngang xương (ngang xương)", "ngang xương")
    out = out.replace("ngang nướu (ngang nướu)", "ngang nướu")
    for metric_tok, metric_vi in (
        ("A_min ", "Tiết diện nhỏ nhất "),
        ("Z_min ", "Mô-men kháng uốn nhỏ nhất "),
        ("h_min ", "Chiều cao nối nhỏ nhất "),
    ):
        if metric_tok in out:
            out = out.replace(metric_tok, metric_vi)
    return out


def _format_papilla_label_vi(text: str) -> str:
    """Format multi-line papilla/platform QC text into scannable bulleted Vietnamese sections."""
    clean = _format_clinician_vi_text(text)
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return clean
    out: List[str] = [lines[0]]
    for ln in lines[1:]:
        if ln.startswith("Giả định và giới hạn:"):
            body = ln[len("Giả định và giới hạn:"):].strip().rstrip(".")
            out.append("Giả định:")
            items = [part.strip() for part in body.split(";") if part.strip()]
            for item in items:
                out.append(f"• {item}")
        elif ln == "Giả định:" or ln.startswith("• "):
            out.append(ln)
        elif " · " in ln:
            parts = [part.strip() for part in ln.split(" · ") if part.strip()]
            for part in parts:
                out.append(f"• {part}")
        else:
            out.append(f"• {ln}")
    return "\n".join(out)


def _split_assumptions_vi(text: str) -> Tuple[str, str]:
    """Split a formatted QC label into ``(headline_and_metrics, assumptions_bullets)``."""
    raw = str(text or "")
    for marker in ("\nGiả định:\n", "\nGiả định: "):
        idx = raw.find(marker)
        if idx >= 0:
            head = raw[:idx].strip()
            tail = raw[idx + len(marker):].strip()
            return head, tail
    return raw, ""


def _style_collapsible_drawer(box: Any) -> None:
    """Ensure nested ctkCollapsibleButton headers have >=24 px height and clean vertical padding."""
    if box is None:
        return
    if hasattr(box, "setMinimumHeight") and callable(box.setMinimumHeight):
        box.setMinimumHeight(24)
    if hasattr(box, "setStyleSheet") and callable(box.setStyleSheet):
        box.setStyleSheet("ctkCollapsibleButton { min-height: 24px; padding-top: 3px; padding-bottom: 3px; }")


def _to_plain_json_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 10:
        raise ValueError("nested_too_deep")
    if value is None or type(value) is bool or type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("non_finite_float")
        return float(value)
    if type(value) is str:
        return str(value)
    if isinstance(value, dict):
        return {str(k): _to_plain_json_value(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_plain_json_value(item, depth=depth + 1) for item in value]
    if hasattr(value, "item") and callable(value.item):
        scalar = value.item()
        if type(scalar) in (bool, int, float, str):
            return _to_plain_json_value(scalar, depth=depth + 1)
    raise ValueError(f"unsupported_type:{type(value).__name__}")


def _sanitize_allonx_diag(adapter_key: str, bundle: Any) -> Dict[str, Any]:
    """Convert an adapter outcome into a plain JSON-safe dict passing ``_audit_input_tree``."""
    fallback = {
        "diagnostics_kind": f"{adapter_key}_qc",
        "status": "UNKNOWN",
        "passed": False,
        "evidence_tier": "ESTIMATED",
        "review_mode": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
    }
    if not isinstance(bundle, dict):
        return fallback
    raw_status = bundle.get("status")
    status = raw_status if raw_status in ("PASS", "FAIL", "UNKNOWN") else "UNKNOWN"
    passed = bool(bundle.get("passed", False)) and status == "PASS"
    raw_diag = bundle.get("diagnostics")
    if not isinstance(raw_diag, dict):
        return fallback
    try:
        clean = _to_plain_json_value(raw_diag)
        if not isinstance(clean, dict):
            return fallback
        clean["status"] = status
        clean["passed"] = passed
        if "overall_status" in clean:
            clean["overall_status"] = status
        adapter_reasons = bundle.get("adapter_reasons") or ()
        if isinstance(adapter_reasons, (list, tuple)):
            clean["adapter_reasons"] = [str(r) for r in adapter_reasons if type(r) is str]
        from .case_qc_dashboard import _audit_input_tree

        _audit_input_tree(clean, field_name=adapter_key)
        return clean
    except Exception:
        return fallback


def _run_papilla_worker(
    sites,
    bone_labelmap,
    buccal_dir_lps,
    cancel_event,
    case_tag="step7_multi_implant",
):
    """Background worker: computes PapillaPlatformQC only (never touches MRML or ReviewGraph)."""
    if cancel_event is not None and cancel_event.is_set():
        return None
    return papilla_step.evaluate_multi_implant_papilla_platform_qc(
        sites,
        bone_labelmap=bone_labelmap,
        buccal_dir_lps=buccal_dir_lps,
        case_tag=case_tag,
        review_graph=None,
        include_diagnostics=False,
        cancel_event=cancel_event,
    )


def _run_allonx_worker(
    sites_snapshot: Tuple[Tuple[int, EditPose], ...],
    mode: str,
    cantilever_pair: Tuple[float, float],
    cancel_event: Optional[Event],
) -> Optional[Dict[str, Any]]:
    """Background worker for Wave 25/26 multi-unit/All-on-X QC adapters.

    Receives ONLY plain ``(int, EditPose)`` tuples + scalars (ZERO MRML nodes, ZERO ReviewGraph).
    """
    if cancel_event is not None and cancel_event.is_set():
        return None
    n = len(sites_snapshot)
    if n < 2:
        return {}
    out: Dict[str, Any] = {}

    def _cancelled() -> bool:
        return cancel_event is not None and cancel_event.is_set()

    # #206 Passive-fit & MUA angle compensation — auto on >=2 sites in every mode.
    if not _cancelled():
        try:
            out["passive_fit"] = passive_step.evaluate_multi_implant_passive_fit_qc(
                sites_snapshot,
                case_tag="step7_passive_fit_qc",
                review_graph=None,
            )
        except Exception:
            out["passive_fit"] = {"error": "QC_UNAVAILABLE"}

    # #207 MUA draw-path & screw-access — All-on-X / MUA mode, >=2 sites.
    if mode == MODE_ALLONX_BAR_MUA and not _cancelled():
        try:
            out["mua_drawpath"] = mua_step.evaluate_multi_implant_mua_drawpath_qc(
                sites_snapshot,
                case_tag="step7_mua_drawpath_qc",
                review_graph=None,
            )
        except Exception:
            out["mua_drawpath"] = {"error": "QC_UNAVAILABLE"}

    # #203 All-on-X Bar framework — All-on-X Bar + MUA mode, >=3 sites.
    if mode == MODE_ALLONX_BAR_MUA and n >= 3 and not _cancelled():
        try:
            out["bar_framework"] = bar_step.evaluate_multi_implant_bar_framework_qc(
                sites_snapshot,
                cantilever_extensions_mm=(float(cantilever_pair[0]), float(cantilever_pair[1])),
                case_tag="step7_bar_qc",
                review_graph=None,
            )
        except Exception:
            out["bar_framework"] = {"error": "QC_UNAVAILABLE"}

    # #208 Overdenture Locator — Locator mode, 2..4 sites.
    if mode == MODE_OVERDENTURE_LOCATOR and 2 <= n <= 4 and not _cancelled():
        try:
            out["overdenture_locator"] = locator_step.evaluate_multi_implant_overdenture_locator_qc(
                sites_snapshot,
                case_tag="step7_overdenture_locator_qc",
                review_graph=None,
            )
        except Exception:
            out["overdenture_locator"] = {"error": "QC_UNAVAILABLE"}

    if _cancelled():
        return None
    return out


# Visible examples from the V2-21 bench / bsr_observed preset (always visibly editable).
_LIMITS = (
    ("surface", "Khe trụ tối thiểu", 2), ("angle", "Phân kỳ tối đa (°)", 15),
    ("correction", "Lệch trục tối đa (°)", 8), ("sleeve", "Khe sleeve tối thiểu", .2),
    ("canal", "Khe ống tối thiểu", 1), ("sinus", "Khe xoang tối thiểu", 1),
    ("bone", "Thành xương tối thiểu", 1), ("budget", "Ngân sách sai số", .2),
)
_CAD = (
    ("bl", "Má – lưỡi", 6), ("md", "Gần – xa", 5.5), ("height", "Cao mão", None),
    ("width", "Rộng nối", 3), ("link_height", "Cao nối", 3.5),
    ("gingival", "Khe nướu tối thiểu", .1), ("occlusal", "Khe đối tối thiểu", .1),
    ("proximal", "Khe bên tối thiểu", .1), ("cement", "Khe xi măng", .08),
    ("wall", "Thành tối thiểu", 1.05), ("margin", "Khe viền tối đa", .35),
    ("contact", "Dải tiếp xúc từ 0 đến", .25), ("region", "Vùng khớp cắn", .6),
    ("cluster", "Bán kính cụm", .25), ("spacing", "Bước lưới SDF", .35),
)


class MultiImplantPanel:
    _papilla_future = None
    _papilla_cancel = None
    _papilla_prev_label_text = None
    papilla_qc_bundle = None
    papilla_qc_error = None
    papilla_label = None
    _allonx_future = None
    _allonx_cancel = None
    _allonx_prev_label_text = None
    _allonx_generation = 0
    _allonx_submitted_gen = None
    allonx_qc_bundles = None
    allonx_label = None
    last_limits_status = None
    limits_preset_source = "bsr_observed"
    _restoring = False

    def __init__(self, owner):
        import ctk
        import qt
        import slicer

        self.owner = owner
        self.session = owner.session
        self.editor = owner.editor
        self.bundle = self.session.demo_bundle
        self.mode = self.session.workflow_mode
        self.primary_pose = self.editor.current_pose
        self.step = multi.MultiImplantStep()
        self.preview_node = None
        self._papilla_future = None
        self._papilla_cancel = None
        self._papilla_prev_label_text = None
        self.papilla_qc_bundle = None
        self.papilla_qc_error = None
        self._allonx_future = None
        self._allonx_cancel = None
        self._allonx_prev_label_text = None
        self._allonx_generation = 0
        self._allonx_submitted_gen = None
        self.allonx_qc_bundles = _empty_allonx_bundles()
        self._allonx_raw_bundles: Dict[str, Any] = {}
        self.last_limits_status = None
        self._limits_preset = multi.load_multi_limits_bsr_preset()
        self.limits_preset_source = str(self._limits_preset.get("preset_source", "bsr_observed"))
        self._observers = []
        self._disposed = False
        self._visible = True
        self._restoring = False
        self.editors = {}
        self.sleeves = {}
        self._kit_refs = {}
        self.catalog = None
        self.fields = {}
        self.nodes = {}
        self._node_display_labels: Dict[str, str] = {}
        self._node_combo_delegates: Dict[str, Any] = {}
        self._node_safe_indices: Dict[Tuple[str, str], int] = {}
        self._combo_node_observers: Dict[str, Tuple[Any, int, str]] = {}
        self._syncing_combo_display: bool = False
        self._qt = qt
        self.widget = qt.QWidget()
        layout = qt.QVBoxLayout(self.widget)
        self.timer = qt.QTimer(self.widget)
        self.timer.setInterval(75)
        self.timer.timeout.connect(self._finish)

        def note(parent, text):
            label = qt.QLabel(text)
            label.setWordWrap(True)
            label.setTextFormat(qt.Qt.PlainText)
            parent.addWidget(label)
            return label

        def combo(parent):
            box = qt.QComboBox()
            box.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(12)
            parent.addWidget(box)
            return box

        def button(parent, title, action):
            btn = qt.QPushButton(title)
            if hasattr(btn, "setMinimumHeight") and callable(btn.setMinimumHeight):
                btn.setMinimumHeight(28)
            btn.clicked.connect(lambda _checked=False: self._guard(action))
            parent.addWidget(btn)
            return btn

        def node(parent, key, label, kind="Model"):
            note(parent, label)
            box = slicer.qMRMLNodeComboBox()
            box.nodeTypes = [f"vtkMRML{kind}Node"]
            box.selectNodeUponCreation = box.addEnabled = box.removeEnabled = False
            if hasattr(box, "renameEnabled"):
                box.renameEnabled = False
            box.noneEnabled = True
            if hasattr(box, "noneDisplay"):
                box.noneDisplay = "Chưa chọn"
            box.setMRMLScene(slicer.mrmlScene)
            box.setCurrentNode(None)
            if callable(getattr(box, "setMinimumHeight", None)):
                box.setMinimumHeight(28)
            sp_cls = getattr(qt, "QSizePolicy", None)
            if sp_cls is not None and callable(getattr(box, "setSizePolicy", None)):
                h_pol = getattr(sp_cls, "Expanding", getattr(sp_cls, "Preferred", None))
                v_pol = getattr(sp_cls, "Fixed", None)
                if h_pol is not None and v_pol is not None:
                    box.setSizePolicy(h_pol, v_pol)
            self._configure_mrml_combo_vi(qt, box, key)
            if key in _GLYPH_SCALE_MARKUPS_KEYS:
                box.connect(
                    "currentNodeChanged(vtkMRMLNode*)",
                    lambda selected=None, _k=key, _b=box: self._on_aux_node_changed(_k, selected, _b),
                )
            else:
                box.connect(
                    "currentNodeChanged(vtkMRMLNode*)",
                    lambda selected=None, _k=key, _b=box: self._on_model_node_changed(_k, selected, _b),
                )
            parent.addWidget(box)
            self.nodes[key] = box

        def inputs(parent, title, fields):
            group = ctk.ctkCollapsibleButton()
            group.text = title
            group.collapsed = True
            _style_collapsible_drawer(group)
            parent.addWidget(group)
            form = qt.QFormLayout(group)
            if hasattr(form, "setContentsMargins") and callable(form.setContentsMargins):
                form.setContentsMargins(8, 8, 8, 8)
            if hasattr(form, "setVerticalSpacing") and callable(form.setVerticalSpacing):
                form.setVerticalSpacing(6)
            for key, label, _ in fields:
                field = qt.QLineEdit()
                field.setPlaceholderText("Để trống = UNKNOWN")
                field.setMaximumWidth(100)
                field.textChanged.connect(self.invalidate)
                form.addRow(label, field)
                self.fields[key] = field

        coord_note = note(
            layout,
            "Nháp ESTIMATED · tọa độ 3D (mm) · Không dùng điều trị. "
            f"Hỗ trợ tối đa {MAX_MULTI_SITES} trụ. Danh sách trụ được giữ lại khi chuyển bước trong cùng ca.",
        )
        if coord_note is not None and callable(getattr(coord_note, "setToolTip", None)):
            coord_note.setToolTip("Hệ tọa độ chuẩn CBCT_LPS (mm)")
        self.kit = combo(layout)
        self.kit.addItem("Chọn kit…", "")
        self.kit.addItem("Catalog tại máy", "local")
        if self.session.demo_mode and (is_real_key(self.bundle.case_key) or not self.session.is_real_case()):
            self.kit.addItem("sim-kit · MÔ PHỎNG V2-21", "simulation")
        self.kit.currentIndexChanged.connect(lambda _: self._guard(self._kit_changed))
        self.implant = combo(layout)
        self.sleeve = combo(layout)
        self.implant.currentIndexChanged.connect(self.invalidate)
        self.sleeve.currentIndexChanged.connect(self.invalidate)

        note(layout, "Chế độ phục hình đa trụ:")
        self.prosthetic_mode = combo(layout)
        for mode_id, mode_label in PROSTHETIC_MODES:
            self.prosthetic_mode.addItem(mode_label, mode_id)
        self.prosthetic_mode.currentIndexChanged.connect(lambda _: self._guard(self._on_mode_changed))

        self.cantilever_container = qt.QWidget()
        cant_row = qt.QHBoxLayout(self.cantilever_container)
        cant_row.setContentsMargins(0, 0, 0, 0)
        cant_row.addWidget(qt.QLabel("Cantilever T (mm):"))
        self.cantilever_left_spin = qt.QDoubleSpinBox()
        self.cantilever_left_spin.setRange(0.0, 30.0)
        self.cantilever_left_spin.setSingleStep(0.5)
        self.cantilever_left_spin.setDecimals(1)
        self.cantilever_left_spin.setValue(0.0)
        self.cantilever_left_spin.setMaximumWidth(80)
        self.cantilever_left_spin.valueChanged.connect(lambda _v=0.0: self.invalidate())
        cant_row.addWidget(self.cantilever_left_spin)
        cant_row.addWidget(qt.QLabel("Cantilever P (mm):"))
        self.cantilever_right_spin = qt.QDoubleSpinBox()
        self.cantilever_right_spin.setRange(0.0, 30.0)
        self.cantilever_right_spin.setSingleStep(0.5)
        self.cantilever_right_spin.setDecimals(1)
        self.cantilever_right_spin.setValue(0.0)
        self.cantilever_right_spin.setMaximumWidth(80)
        self.cantilever_right_spin.valueChanged.connect(lambda _v=0.0: self.invalidate())
        cant_row.addWidget(self.cantilever_right_spin)
        self.cantilever_container.hide()
        layout.addWidget(self.cantilever_container)

        row = qt.QHBoxLayout()
        layout.addLayout(row)
        self.fdi = combo(row)
        for fdi in multi.arch(self.bundle.pathway):
            self.fdi.addItem(f"R{fdi}", fdi)
        self.add_button = button(row, "Thêm từ trụ chính", self._add)
        self.listing = qt.QListWidget()
        self.listing.setMaximumHeight(135)
        self.listing.currentRowChanged.connect(self._handles)
        layout.addWidget(self.listing)
        self.drag_selected = qt.QCheckBox("Dùng tay kéo cho trụ đang chọn")
        self.drag_selected.setChecked(True)
        self.drag_selected.toggled.connect(lambda _: self._handles(self.listing.currentRow))
        layout.addWidget(self.drag_selected)
        self.remove_button = button(layout, "Xóa trụ đang chọn", self._remove)
        self.order = note(layout, "Chọn một hàng để kéo trụ đó trong 3D/MPR.")

        note(layout, "Hướng lắp chung:")
        self.axis_mode = combo(layout)
        self.axis_mode.addItem("Hướng lắp tự động (trục trung bình · ESTIMATED)", "auto")
        self.axis_mode.addItem("3 mốc hướng lắp thủ công (Markups)", "markups")
        self.axis_mode.currentIndexChanged.connect(lambda _: self.invalidate())
        node(layout, "axis", "3 mốc hướng lắp (tùy chọn khi dùng chế độ thủ công)", "MarkupsFiducial")
        node(
            layout,
            "buccal",
            "2 mốc hướng má ngoài (gốc → phía má, tùy chọn — để trống = chưa kiểm vách má)",
            "MarkupsFiducial",
        )
        inputs(layout, "Giới hạn đánh giá (mm, °) · gợi ý ESTIMATED", _LIMITS)
        self.evaluate_button = button(layout, "Đánh giá các trụ", lambda: self._run(False))
        self.bridge_box = ctk.ctkCollapsibleButton()
        self.bridge_box.text = "Cầu ảo và kiểm va chạm"
        self.bridge_box.collapsed = True
        _style_collapsible_drawer(self.bridge_box)
        layout.addWidget(self.bridge_box)
        cad = qt.QVBoxLayout(self.bridge_box)
        if hasattr(cad, "setContentsMargins") and callable(cad.setContentsMargins):
            cad.setContentsMargins(8, 6, 8, 10)
        if hasattr(cad, "setSpacing") and callable(cad.setSpacing):
            cad.setSpacing(6)
        note(cad, "Mão ảo cùng cỡ (2–6 trụ), kể cả nhịp giữa trụ. Dùng các lưới kín đã đăng ký "
             "với CBCT. Chỉ để trống răng kề khi không có răng bên đó.")
        node(cad, "centers", "Tâm từng đơn vị theo thứ tự trên", "MarkupsFiducial")
        node(cad, "samples", "Điểm thành trong Ti-base từng trụ", "MarkupsFiducial")
        for key, label in (("gingiva", "Nướu"), ("opposing", "Hàm đối"),
                           ("left", "Răng kề đầu"), ("right", "Răng kề cuối")):
            node(cad, key, label)
        inputs(cad, "Cỡ mão, nối và khe (mm)", _CAD)
        self.confirm = qt.QCheckBox("Xác nhận mốc và cỡ mão ảo cho bản nháp")
        self.confirm.toggled.connect(lambda _: self._guard(self._confirmation_changed))
        cad.addWidget(self.confirm)
        self.preview_button = button(cad, "Xem trước cầu phục hình (ESTIMATED)", lambda: self._run(True))
        if hasattr(self.preview_button, "setMinimumHeight") and callable(self.preview_button.setMinimumHeight):
            self.preview_button.setMinimumHeight(30)
        self.cancel_button = button(layout, "Hủy / xóa kết quả", self.invalidate)
        self.status = note(layout, "")
        self.preview_legend = note(layout, "")
        if hasattr(self.preview_legend, "setVisible") and callable(self.preview_legend.setVisible):
            self.preview_legend.setVisible(False)
        self.allonx_label = note(layout, "")
        self.papilla_label = note(layout, "")
        self.papilla_assumptions_box = ctk.ctkCollapsibleButton()
        self.papilla_assumptions_box.text = "Chi tiết giả định"
        self.papilla_assumptions_box.collapsed = True
        _style_collapsible_drawer(self.papilla_assumptions_box)
        if hasattr(self.papilla_assumptions_box, "setVisible") and callable(self.papilla_assumptions_box.setVisible):
            self.papilla_assumptions_box.setVisible(False)
        assump_lay = qt.QVBoxLayout(self.papilla_assumptions_box)
        if hasattr(assump_lay, "setContentsMargins") and callable(assump_lay.setContentsMargins):
            assump_lay.setContentsMargins(8, 4, 8, 6)
        self.papilla_assumptions_label = note(assump_lay, "")
        layout.addWidget(self.papilla_assumptions_box)
        self.report = qt.QPlainTextEdit()
        self.report.setReadOnly(True)
        if hasattr(qt, "Qt") and hasattr(qt.Qt, "ScrollBarAsNeeded") and hasattr(self.report, "setVerticalScrollBarPolicy"):
            self.report.setVerticalScrollBarPolicy(qt.Qt.ScrollBarAsNeeded)
        self.report.setMinimumHeight(72)
        self.report.setMaximumHeight(420)
        layout.addWidget(self.report)

        self._prefill_limits_from_preset()
        saved_drafts = getattr(self.session, "multi_implant_drafts", None)
        expected_tok = bundle_drafts_token(self.bundle)
        owner_bundle = getattr(self.session, "_multi_implant_drafts_bundle", None)
        owner_tok = getattr(self.session, "_multi_implant_drafts_token", None)
        if saved_drafts:
            if owner_bundle is self.bundle and owner_tok == expected_tok:
                try:
                    self.restore_drafts(saved_drafts)
                except Exception as exc:
                    _LOG.warning("MultiImplantPanel: failed to restore saved drafts (%s)", type(exc).__name__)
            else:
                # P1-1 fail-closed: never restore drafts from another bundle / unbound session!
                self.session.multi_implant_drafts = ()
                self.session._multi_implant_drafts_bundle = self.bundle
                self.session._multi_implant_drafts_token = expected_tok
        self._sync()

    def _prefill_limits_from_preset(self):
        preset_vals = getattr(self, "_limits_preset", None)
        if not isinstance(preset_vals, dict):
            preset_vals = multi.load_multi_limits_bsr_preset()
            self._limits_preset = preset_vals
        vals = preset_vals.get("values", {})
        for key, _, fallback in _LIMITS:
            field = getattr(self, "fields", {}).get(key)
            if field is not None:
                val = vals.get(key, fallback)
                block = getattr(field, "blockSignals", None)
                if callable(block):
                    block(True)
                try:
                    field.setText("" if val is None else str(val))
                finally:
                    if callable(block):
                        block(False)

    def _selected_mode(self) -> str:
        box = getattr(self, "prosthetic_mode", None)
        if box is None:
            return MODE_FIXED_BRIDGE
        data = getattr(box, "currentData", MODE_FIXED_BRIDGE)
        if callable(data):
            data = data()
        return data if data in (MODE_FIXED_BRIDGE, MODE_ALLONX_BAR_MUA, MODE_OVERDENTURE_LOCATOR) else MODE_FIXED_BRIDGE

    def _cantilever_pair(self) -> Tuple[float, float]:
        left = getattr(self, "cantilever_left_spin", None)
        right = getattr(self, "cantilever_right_spin", None)
        l_val = float(left.value) if left is not None else 0.0
        r_val = float(right.value) if right is not None else 0.0
        return (l_val, r_val)

    def _on_mode_changed(self):
        mode = self._selected_mode()
        container = getattr(self, "cantilever_container", None)
        if container is not None:
            container.setVisible(mode == MODE_ALLONX_BAR_MUA)
        self.invalidate()

    def same_context(self):
        s = self.session
        return (not self._disposed and s.demo_bundle is self.bundle and self.owner.editor is self.editor
                and self.editor.gate is s.gate and s.current_step == 7 and s.workflow_mode == self.mode
                and s.layers.mode == "clinician"
                and getattr(s.gate, "is_intake_blocked", None) is False
                and self.editor.edit_blocker() is None)

    def active(self):
        return self.same_context() and not self.owner.multi_box.collapsed

    def rebind_editor(self, editor):
        """Rebind primary editor strictly on Demo preview step-return (same bundle, preview_only)."""
        if self._disposed or editor is None:
            return
        if not bool(getattr(editor, "preview_only", False)) or not bool(getattr(self.session, "demo_mode", False)):
            return
        if getattr(self.session, "demo_bundle", None) is not self.bundle:
            return
        if self.editor is not editor:
            self.editor = editor
            self.primary_pose = editor.current_pose
            for ed in self.editors.values():
                ed.ctx = editor.ctx
            self.invalidate()

    def show_drafts(self, visible):
        visible = bool(visible)
        if not visible:
            self._allonx_generation = getattr(self, "_allonx_generation", 0) + 1
            if self._visible:
                self.invalidate()
            else:
                self._cancel_allonx()
                self._cancel_papilla()
        if self._visible == visible:
            if not visible:
                row = self.listing.currentRow if getattr(self, "listing", None) is not None else -1
                self._handles(row)
            return
        self._visible = visible
        for editor in self.editors.values():
            editor.scene.set_model_visible(visible)
            _set_scene_mpr_projection(editor.scene, visible)
        row = self.listing.currentRow if getattr(self, "listing", None) is not None else -1
        self._handles(row)

    def _sync_session_drafts(self):
        if getattr(self, "_restoring", False):
            return
        session = getattr(self, "session", None)
        if session is None or getattr(session, "demo_bundle", None) is not getattr(self, "bundle", None):
            return
        catalog = getattr(self, "catalog", None)
        default_kit = ""
        if isinstance(catalog, dict) and isinstance(catalog.get("drill_kit"), dict):
            default_kit = str(catalog["drill_kit"].get("kit_ref", ""))
        kit_refs = getattr(self, "_kit_refs", {})
        sleeves = getattr(self, "sleeves", {})
        session.multi_implant_drafts = tuple(
            (
                int(fdi),
                ed.current_pose,
                str(kit_refs.get(fdi, default_kit)),
                str(sleeves.get(fdi, "")),
            )
            for fdi, ed in getattr(self, "editors", {}).items()
        )
        session._multi_implant_drafts_bundle = self.bundle
        session._multi_implant_drafts_token = bundle_drafts_token(self.bundle)

    def _guard(self, action):
        if not self.active():
            return
        try:
            action()
        except Exception as exc:
            self.invalidate()
            self.status.setText(f"BLOCKED · {exc}")

    def _catalog_ready(self):
        """Add needs a catalog with at least one implant and one sleeve component."""
        catalog = self.catalog
        if not isinstance(catalog, dict):
            return False
        items = catalog.get("items")
        components = catalog.get("components")
        if not isinstance(items, (list, tuple)) or not isinstance(components, (list, tuple)):
            return False
        return bool(
            items
            and all(isinstance(item, dict) for item in items)
            and any(isinstance(c, dict) and c.get("component") == "sleeve" for c in components)
        )

    def _sync(self):
        idle = (
            self.step.future is None
            and getattr(self, "_papilla_future", None) is None
            and getattr(self, "_allonx_future", None) is None
        )
        count = len(self.editors)
        self.add_button.setEnabled(count < MAX_MULTI_SITES and self._catalog_ready())
        self.remove_button.setEnabled(count > 0)
        self.evaluate_button.setEnabled(idle and count >= 2)
        self.preview_button.setEnabled(idle and 2 <= count <= 6 and self.confirm.checked)
        bundles = getattr(self, "allonx_qc_bundles", None)
        has_allonx = isinstance(bundles, dict) and any(v is not None for v in bundles.values())
        self.cancel_button.setEnabled(
            not idle
            or self.step.result is not None
            or getattr(self, "papilla_qc_bundle", None) is not None
            or getattr(self, "papilla_qc_error", None) is not None
            or has_allonx
            or getattr(self, "last_limits_status", None) is not None
        )

    def _confirmation_changed(self):
        if self.confirm.checked:
            for box in self.nodes.values():
                node = box.currentNode()
                if node is not None:
                    self._watch(node)
            self._sync()
        else:
            self.invalidate()

    def _kit_changed(self):
        self._clear_rows()
        self.catalog = None
        self.implant.clear()
        self.sleeve.clear()
        simulated = self.kit.currentData == "simulation"
        self._prefill_limits_from_preset()
        for key, _, example in _CAD:
            self.fields[key].setText(str(example) if simulated and example is not None else "")
        if not self.kit.currentData:
            self._sync()
            return
        self.catalog = multi.simulation_catalog() if simulated else multi.local_catalog()
        for item in self.catalog["items"]:
            self.implant.addItem(f"{item['ref']} · Ø{item['diameter_mm']} × {item['length_mm']} mm", item["ref"])
        for sleeve in self.catalog["components"]:
            if sleeve["component"] == "sleeve":
                self.sleeve.addItem(f"Sleeve {sleeve['ref']} · Ø{sleeve['outer_diameter_mm']} mm", sleeve["ref"])
        self.status.setText("Kit " + self.catalog["drill_kit"]["kit_ref"] + " · " + self.catalog["catalog_version"])
        self._sync()

    def _create_site_editor(self, fdi: int, pose: EditPose, kit_ref: str, sleeve_ref: str) -> None:
        import qt

        scene = SlicerImplantScene(None, None, pose)
        self.editors[fdi] = PlacementEditor(
            self.editor.ctx, self.session.gate, pose, scene=scene, preview_only=True,
            actor_provider=lambda: "", timer_factory=qt.QTimer, step_available=lambda _: self.active(),
            on_change=lambda f=fdi: self._moved(f))
        self.sleeves[fdi] = sleeve_ref
        self._kit_refs[fdi] = kit_ref
        scene.model_node.SetName(f"R{fdi} · ESTIMATED")
        scene.model_node.GetDisplayNode().SetColor(.95, .62, .15)
        tune_mpr_interaction_ring(scene, show_slice_ring=False)
        _set_scene_mpr_projection(scene, self._visible)
        scene.set_model_visible(self._visible)

    def _add(self):
        fdi = self.fdi.currentData
        if fdi in self.editors or len(self.editors) >= MAX_MULTI_SITES:
            raise ValueError(f"Chọn FDI chưa có trong danh sách, tối đa {MAX_MULTI_SITES} trụ")
        self.invalidate()
        item = next(i for i in self.catalog["items"] if i["ref"] == self.implant.currentData)
        pose = self.editor.current_pose.replaced(catalog_ref=item["ref"], diameter_mm=item["diameter_mm"],
                                                 length_mm=item["length_mm"])
        kit_ref = self.catalog["drill_kit"]["kit_ref"]
        self._create_site_editor(int(fdi), pose, kit_ref, str(self.sleeve.currentData))
        self.listing.addItem(self._label(int(fdi)))
        self.listing.setCurrentRow(len(self.editors) - 1)
        self._update_order()
        self._sync_session_drafts()

    def restore_drafts(self, rows: Sequence[Tuple[int, EditPose, str, str]]) -> None:
        """Repopulate secondary implant sites from saved session rows with observer suppression."""
        if self._disposed:
            return
        rows_tuple = tuple(rows or ())
        if len(rows_tuple) > MAX_MULTI_SITES:
            raise ValueError(f"Tối đa {MAX_MULTI_SITES} trụ")
        prev_restoring = getattr(self, "_restoring", False)
        self._restoring = True
        try:
            self._reset_result()
            while self.editors:
                self.editors.popitem()[1].dispose()
            self.sleeves.clear()
            self._kit_refs.clear()
            if getattr(self, "listing", None) is not None:
                self.listing.blockSignals(True)
                self.listing.clear()
            try:
                for entry in rows_tuple:
                    fdi, pose, kit_ref, sleeve_ref = entry
                    fdi_int = int(fdi)
                    pose_obj = pose if isinstance(pose, EditPose) else EditPose.from_pose(pose)
                    self._create_site_editor(fdi_int, pose_obj, str(kit_ref or ""), str(sleeve_ref or ""))
                    if getattr(self, "listing", None) is not None:
                        self.listing.addItem(self._label(fdi_int))
                if getattr(self, "listing", None) is not None and self.editors:
                    self.listing.setCurrentRow(len(self.editors) - 1)
            finally:
                if getattr(self, "listing", None) is not None:
                    self.listing.blockSignals(False)
            self._update_order()
        finally:
            self._restoring = prev_restoring
        self._sync_session_drafts()

    def _label(self, fdi):
        pose = self.editors[fdi].current_pose
        xyz = ", ".join(f"{n:.2f}" for n in pose.platform_lps)
        kit_ref = self._kit_refs.get(fdi)
        if not kit_ref and isinstance(self.catalog, dict) and isinstance(self.catalog.get("drill_kit"), dict):
            kit_ref = self.catalog["drill_kit"].get("kit_ref", "")
        kit_str = kit_ref or "draft"
        return (f"R{fdi} · {pose.catalog_ref or 'custom'} · {self.sleeves.get(fdi, '')} · {kit_str}"
                f"\nLPS ({xyz})")

    def _update_order(self):
        if len(self.editors) >= 2:
            teeth = multi.span(self.bundle.pathway, self.editors)
            self.order.setText("Thứ tự tâm mão · " + " → ".join(f"R{n}" for n in teeth))
        else:
            self.order.setText("Chọn một hàng để kéo trụ đó trong 3D/MPR.")
        row = self.listing.currentRow if getattr(self, "listing", None) is not None else -1
        self._handles(row)
        self._sync()

    def _handles(self, row):
        drag_box = getattr(self, "drag_selected", None)
        selected = self.active() and row >= 0 and bool(getattr(drag_box, "checked", False))
        handles_chk = getattr(getattr(self, "owner", None), "handles_check", None)
        enabled = bool(getattr(handles_chk, "checked", True))
        for index, ed in enumerate(self.editors.values()):
            ed.scene.set_handles_visible(enabled and selected and index == row)
            tune_mpr_interaction_ring(ed.scene, show_slice_ring=False)
        owner = getattr(self, "owner", None)
        if owner is not None and owner.editor is self.editor and self.editor is not None and self.editor.scene is not None:
            self.editor.scene.set_handles_visible(enabled and not selected and owner._handles_allowed(self.editor))
            tune_mpr_interaction_ring(self.editor.scene, show_slice_ring=False)

    def _moved(self, fdi):
        if getattr(self, "_restoring", False):
            return
        if fdi in self.editors:
            self.invalidate()
            if getattr(self, "listing", None) is not None:
                self.listing.item(tuple(self.editors).index(fdi)).setText(self._label(fdi))
            self._sync_session_drafts()

    def _remove(self):
        row = self.listing.currentRow
        if row >= 0:
            self.invalidate()
            fdi = tuple(self.editors)[row]
            self.editors.pop(fdi).dispose()
            self.sleeves.pop(fdi, None)
            self._kit_refs.pop(fdi, None)
            self.listing.takeItem(row)
            self._update_order()
            self._sync_session_drafts()

    def _clear_rows(self):
        self.invalidate()
        while self.editors:
            self.editors.popitem()[1].dispose()
        self.sleeves.clear()
        getattr(self, "_kit_refs", {}).clear()
        if getattr(self, "listing", None) is not None:
            self.listing.clear()
        self._update_order()
        self._sync_session_drafts()

    def _watch(self, node):
        if node is None or node.GetScene() is None or node is self.preview_node:
            raise ValueError("Chọn đầy đủ mốc và lưới của ca đang mở")
        if any(watched is node for watched, _ in self._observers):
            return node
        for name in ("PointModifiedEvent", "PointAddedEvent", "PointRemovedEvent",
                     "PointPositionDefinedEvent", "PointPositionUndefinedEvent",
                     "MeshModifiedEvent", "TransformModifiedEvent"):
            event = getattr(node, name, None)
            if event is not None:
                self._observers.append((node, node.AddObserver(event, self.invalidate)))
        return node

    def _configure_mrml_combo_vi(self, qt_mod: Any, box: Any, key: str) -> None:
        inner = _inner_qcombobox(box, qt_mod)
        if inner is None:
            return
        delegate = _make_mrml_vi_delegate(
            qt_mod,
            slot_key=key,
            combo_box=box,
            index_for_uid=self._safe_index_for_node_id,
        )
        if delegate is not None:
            view_fn = getattr(inner, "view", None)
            view = view_fn() if callable(view_fn) else None
            set_del = getattr(view, "setItemDelegate", None) if view is not None else None
            if callable(set_del):
                try:
                    set_del(delegate)
                    self._node_combo_delegates[key] = delegate
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOG.debug("MultiImplantPanel: popup delegate skipped (%s)", type(exc).__name__)
        if hasattr(inner, "setEditable") and hasattr(inner, "lineEdit"):
            try:
                inner.setEditable(True)
                if callable(getattr(inner, "setMinimumHeight", None)):
                    inner.setMinimumHeight(26)
                le = inner.lineEdit()
                if le is not None and hasattr(le, "setReadOnly"):
                    le.setReadOnly(True)
                    if callable(getattr(le, "setMinimumHeight", None)):
                        le.setMinimumHeight(24)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOG.debug("MultiImplantPanel: read-only combo lineEdit skipped (%s)", type(exc).__name__)

    @staticmethod
    def _mrml_node_id(node: Any) -> str:
        if node is None:
            return ""
        get_id = getattr(node, "GetID", None)
        if callable(get_id):
            try:
                nid = get_id()
                if isinstance(nid, str):
                    return str.__str__(nid)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOG.debug("MultiImplantPanel._mrml_node_id skipped (%s)", type(exc).__name__)
        return f"obj:{id(node)}"

    def _safe_index_for_node_id(self, key: str, node_id: str) -> int:
        idx_map = getattr(self, "_node_safe_indices", None)
        if not isinstance(idx_map, dict):
            idx_map = {}
            self._node_safe_indices = idx_map
        nid = str.__str__(node_id) if isinstance(node_id, str) else ""
        role_key = _MRML_ROLE_FALLBACK_VI.get(key or "", "Dữ liệu mô hình")
        token = (role_key, nid)
        existing = idx_map.get(token)
        if existing is not None:
            return existing
        count = sum(1 for rk, _ in idx_map if rk == role_key) + 1
        idx_map[token] = count
        return count

    def _safe_index_for_node(self, key: str, node: Any) -> int:
        return self._safe_index_for_node_id(key, self._mrml_node_id(node))

    def _detach_combo_node_observer(self, key: str) -> None:
        obs_map = getattr(self, "_combo_node_observers", None)
        if not isinstance(obs_map, dict):
            return
        entry = obs_map.pop(key, None)
        if entry is None:
            return
        old_node, tag, _old_id = entry
        remove_fn = getattr(old_node, "RemoveObserver", None)
        if callable(remove_fn):
            try:
                remove_fn(tag)
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOG.debug("MultiImplantPanel: RemoveObserver skipped (%s)", type(exc).__name__)

    def _clear_combo_node_observers(self) -> None:
        obs_map = getattr(self, "_combo_node_observers", None)
        if not isinstance(obs_map, dict):
            return
        for key in list(obs_map.keys()):
            self._detach_combo_node_observer(key)

    def _attach_combo_node_observer(self, key: str, node: Any) -> None:
        obs_map = getattr(self, "_combo_node_observers", None)
        if not isinstance(obs_map, dict):
            obs_map = {}
            self._combo_node_observers = obs_map
        node_id = self._mrml_node_id(node)
        existing = obs_map.get(key)
        if existing is not None and existing[0] is node and existing[2] == node_id:
            return
        self._detach_combo_node_observer(key)
        if node is None:
            return
        add_fn = getattr(node, "AddObserver", None)
        if not callable(add_fn):
            return
        event: Any = None
        try:
            import vtk  # type: ignore[import-not-found]

            vtk_cmd = getattr(vtk, "vtkCommand", None)
            event = getattr(vtk_cmd, "ModifiedEvent", None) if vtk_cmd is not None else None
        except ImportError:
            event = None
        if event is None:
            event = getattr(node, "ModifiedEvent", None)
        if event is None:
            event = "ModifiedEvent"
        try:
            tag = add_fn(event, lambda *_a, _k=key, _nid=node_id: self._on_selected_node_modified(_k, _nid))
            obs_map[key] = (node, tag, node_id)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOG.debug("MultiImplantPanel: AddObserver ModifiedEvent skipped (%s)", type(exc).__name__)

    def _on_selected_node_modified(self, key: str, expected_node_id: str) -> None:
        if getattr(self, "_disposed", False) or getattr(self, "_syncing_combo_display", False):
            return
        nodes = getattr(self, "nodes", None)
        box = nodes.get(key) if isinstance(nodes, dict) else None
        if box is None:
            return
        cur_node = box.currentNode() if callable(getattr(box, "currentNode", None)) else None
        if cur_node is None or self._mrml_node_id(cur_node) != expected_node_id:
            return
        self._sync_mrml_combo_display_vi(key, cur_node, box)

    def _sync_mrml_combo_display_vi(self, key: str, node: Any, box: Any) -> None:
        if getattr(self, "_syncing_combo_display", False):
            return
        self._syncing_combo_display = True
        try:
            fallback = _MRML_NODE_LABELS_VI.get(key, "Chưa chọn")
            expected_id = self._mrml_node_id(node) if node is not None else ""
            if node is not None:
                self._attach_combo_node_observer(key, node)
                get_name = getattr(node, "GetName", None)
                try:
                    raw_name = get_name() if callable(get_name) else ""
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    raw_name = ""
                safe_idx = self._safe_index_for_node(key, node)
                label_vi = format_mrml_node_label_vi(
                    raw_name,
                    fallback="Chưa chọn",
                    slot_key=key,
                    safe_index=safe_idx,
                )
            else:
                self._detach_combo_node_observer(key)
                label_vi = "Chưa chọn"

            labels = getattr(self, "_node_display_labels", None)
            if isinstance(labels, dict):
                labels[key] = label_vi
            if box is not None and hasattr(box, "setToolTip") and callable(box.setToolTip):
                box.setToolTip(label_vi if node is not None else f"Chưa chọn ({fallback})")
            qt_mod = getattr(self, "_qt", None)
            if box is None or qt_mod is None:
                return
            inner = _inner_qcombobox(box, qt_mod)
            if inner is None or not hasattr(inner, "lineEdit"):
                return

            def _apply_text() -> None:
                if getattr(self, "_disposed", False):
                    return
                if expected_id and callable(getattr(box, "currentNode", None)):
                    try:
                        live_node = box.currentNode()
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        return
                    if live_node is None or self._mrml_node_id(live_node) != expected_id:
                        return
                elif not expected_id and callable(getattr(box, "currentNode", None)):
                    try:
                        if box.currentNode() is not None:
                            return
                    except (AttributeError, RuntimeError, TypeError, ValueError):
                        return
                try:
                    le = inner.lineEdit()
                    if le is None or not hasattr(le, "setText"):
                        return
                    block = getattr(le, "blockSignals", None)
                    if callable(block):
                        block(True)
                    try:
                        le.setText(label_vi)
                    finally:
                        if callable(block):
                            block(False)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOG.debug("MultiImplantPanel: combo display text update skipped (%s)", type(exc).__name__)

            _apply_text()
            qtimer = getattr(qt_mod, "QTimer", None)
            single_shot = getattr(qtimer, "singleShot", None) if qtimer is not None else None
            if callable(single_shot):
                try:
                    single_shot(0, _apply_text)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOG.debug("MultiImplantPanel: combo display deferred update skipped (%s)", type(exc).__name__)
        finally:
            self._syncing_combo_display = False

    def _on_model_node_changed(self, key: str, selected: Any = None, box: Any = None) -> None:
        node = selected if selected is not None else (
            box.currentNode() if box is not None and callable(getattr(box, "currentNode", None)) else None
        )
        self._sync_mrml_combo_display_vi(key, node, box)
        self.invalidate()

    def _on_aux_node_changed(self, key: str, selected: Any = None, box: Any = None) -> None:
        node = selected if selected is not None else (
            box.currentNode() if box is not None and callable(getattr(box, "currentNode", None)) else None
        )
        _quiet_markups_display(node, key)
        _scale_down_markup_glyphs(node, key)
        self._sync_mrml_combo_display_vi(key, node, box)
        self.invalidate()

    def _points(self, key, minimum):
        node = self._watch(self.nodes[key].currentNode())
        _quiet_markups_display(node, key)
        _scale_down_markup_glyphs(node, key)
        points = points_from_markups_node(node, minimum=minimum)
        if len(points) != node.GetNumberOfControlPoints():
            raise ValueError("Còn mốc chưa đặt")
        return points

    def _mesh(self, key):
        return mesh_from_model_node(self._watch(self.nodes[key].currentNode()))

    def _resolve_insertion_frame(self, rows):
        axis_mode_box = getattr(self, "axis_mode", None)
        axis_mode = "auto"
        if axis_mode_box is not None:
            raw_mode = getattr(axis_mode_box, "currentData", "auto")
            axis_mode = raw_mode() if callable(raw_mode) else raw_mode
        axis_box = getattr(self, "nodes", {}).get("axis")
        axis_node = axis_box.currentNode() if axis_box is not None else None
        if axis_mode == "markups" or axis_node is not None:
            return multi.insertion_frame(self._points("axis", 3))
        return multi.auto_insertion_frame([r.pose for r in rows])

    def _run(self, preview):
        if preview and not self.confirm.checked:
            raise ValueError("Cần xác nhận mão ảo")
        self._reset_result()
        if self.kit.currentData == "local" and self.catalog != multi.local_catalog():
            raise ValueError("Catalog đã đổi. Chọn lại kit và vị trí trụ.")
        limit_labels = {key: label for key, label, _ in _LIMITS}
        raw_limits = {key: self.fields[key].text for key, _, _ in _LIMITS}
        parsed_limits, missing_limits = multi.parse_multi_limit_fields(raw_limits, limit_labels)
        if missing_limits and preview:
            missing_names = ", ".join(limit_labels[k] for k in missing_limits)
            raise ValueError(f"Thiếu giới hạn đánh giá ({missing_names}) · An toàn UNKNOWN")

        values: Dict[str, Any] = {}
        if not missing_limits:
            values.update({k: float(v) for k, v in parsed_limits.items() if v is not None})
        if preview:
            for key, label, _ in _CAD:
                try:
                    values[key] = float(str(self.fields[key].text).replace(",", "."))
                    if not math.isfinite(values[key]):
                        raise ValueError
                except ValueError:
                    raise ValueError(f"Kiểm tra ô {label}") from None

        kit_ref = self.catalog["drill_kit"]["kit_ref"] if isinstance(self.catalog, dict) else ""
        rows = tuple(multi.Draft(fdi, ed.current_pose, self._kit_refs.get(fdi, kit_ref), self.sleeves[fdi])
                     for fdi, ed in self.editors.items())
        ctx = self.editor.ctx
        if missing_limits:
            # Rule 5 / Opus §C.14: never coerce empty limit fields to 0.
            self.last_limits_status = "UNKNOWN"
            missing_names = ", ".join(limit_labels[k] for k in missing_limits)
            msg = f"UNKNOWN · Thiếu giới hạn đánh giá ({missing_names}) — không tự gán 0."
            self.status.setText(msg)
            self.report.setPlainText(msg)
            self._submitted_canal = None
        else:
            self.last_limits_status = None
            frame = self._resolve_insertion_frame(rows)
            wax = None
            if preview:
                wax = multi.WaxUp(self._points("centers", 2), self._points("samples", 2),
                                  self._mesh("gingiva"), self._mesh("opposing"),
                                  tuple(self._mesh(k) for k in ("left", "right") if self.nodes[k].currentNode()),
                                  bool(self.confirm.checked))
            request = multi.AssessmentRequest.for_session(
                self.session, self.bundle, ctx, rows, self.catalog, frame, values, wax)
            self._submitted_canal = (request.clinician_canal, request.clinician_canal_error)
            self.step.start(request)
            self.status.setText("Đang đánh giá · An toàn UNKNOWN")

        self._start_papilla_qc(ctx)
        self._start_allonx_qc()
        if (
            self.step.future is not None
            or getattr(self, "_papilla_future", None) is not None
            or getattr(self, "_allonx_future", None) is not None
        ):
            self.timer.start()
        self._sync()

    def _start_papilla_qc(self, ctx):
        """Submit optional decoupled papilla & crestal platform QC after primary timer starts."""
        try:
            sites = tuple((int(fdi), ed.current_pose) for fdi, ed in self.editors.items())
            if not sites:
                raise ValueError("no_sites")
            buccal_dir = None
            buccal_box = getattr(self, "nodes", {}).get("buccal")
            if buccal_box is not None and buccal_box.currentNode() is not None:
                pts = self._points("buccal", 2)
                if len(pts) != 2:
                    raise ValueError("buccal_points_must_be_2")
                buccal_dir = tuple(float(c) for c in (pts[1] - pts[0]))
            bone_lm = multi.anatomy(self.bundle, ctx).bone
            if bone_lm is None:
                raise ValueError("missing_bone_labelmap")
            cancel_event = Event()
            self._papilla_cancel = cancel_event
            self.papilla_qc_bundle = None
            self.papilla_qc_error = None
            self._papilla_future = _PAPILLA_EXECUTOR.submit(
                _run_papilla_worker,
                sites,
                bone_lm,
                buccal_dir,
                cancel_event,
                "step7_multi_implant",
            )
            pap_lbl = getattr(self, "papilla_label", None)
            if pap_lbl is not None and callable(getattr(pap_lbl, "setText", None)):
                if getattr(self, "_papilla_prev_label_text", None) is None:
                    self._papilla_prev_label_text = _widget_text(pap_lbl)
                pap_lbl.setText(_BUSY_TEXT_VI)
        except Exception:
            self._papilla_future = None
            self._papilla_cancel = None
            self._papilla_prev_label_text = None
            self.papilla_qc_bundle = None
            self.papilla_qc_error = "QC_UNAVAILABLE"
            if getattr(self, "papilla_label", None) is not None:
                self.papilla_label.setText(
                    papilla_step.format_papilla_platform_qc_status(
                        None, error_code="QC_UNAVAILABLE"
                    )
                )

    def _restore_papilla_busy_label(self) -> None:
        prev = getattr(self, "_papilla_prev_label_text", None)
        self._papilla_prev_label_text = None
        lbl = getattr(self, "papilla_label", None)
        if lbl is None or not callable(getattr(lbl, "setText", None)):
            return
        if prev is not None:
            lbl.setText(prev)
        elif _widget_text(lbl) == _BUSY_TEXT_VI:
            lbl.setText("")

    def _restore_allonx_busy_label(self) -> None:
        prev = getattr(self, "_allonx_prev_label_text", None)
        self._allonx_prev_label_text = None
        lbl = getattr(self, "allonx_label", None)
        if lbl is None or not callable(getattr(lbl, "setText", None)):
            return
        if prev is not None:
            lbl.setText(prev)
        elif _widget_text(lbl) == _BUSY_TEXT_VI:
            lbl.setText("")

    def _clear_busy_label_only(self, label_attr: str, prev_attr: str) -> None:
        setattr(self, prev_attr, None)
        lbl = getattr(self, label_attr, None)
        if lbl is not None and callable(getattr(lbl, "setText", None)) and _widget_text(lbl) == _BUSY_TEXT_VI:
            lbl.setText("")

    def _start_allonx_qc(self):
        """Submit decoupled Wave 25/26 multi-unit / All-on-X QC on background worker (zero MRML/ReviewGraph)."""
        self._cancel_allonx()
        sites = tuple((int(fdi), ed.current_pose) for fdi, ed in getattr(self, "editors", {}).items())
        if len(sites) < 2:
            return
        mode = self._selected_mode()
        cantilever_pair = self._cantilever_pair()
        cancel_event = Event()
        self._allonx_cancel = cancel_event
        self._allonx_submitted_gen = getattr(self, "_allonx_generation", 0)
        self.allonx_qc_bundles = _empty_allonx_bundles()
        self._allonx_raw_bundles = {}
        try:
            self._allonx_future = _ALLONX_EXECUTOR.submit(
                _run_allonx_worker,
                sites,
                mode,
                cantilever_pair,
                cancel_event,
            )
            allonx_lbl = getattr(self, "allonx_label", None)
            if allonx_lbl is not None and callable(getattr(allonx_lbl, "setText", None)):
                if getattr(self, "_allonx_prev_label_text", None) is None:
                    self._allonx_prev_label_text = _widget_text(allonx_lbl)
                allonx_lbl.setText(_BUSY_TEXT_VI)
        except Exception:
            self._allonx_future = None
            self._allonx_cancel = None
            self._allonx_submitted_gen = None
            self._allonx_prev_label_text = None
            if getattr(self, "allonx_label", None) is not None:
                self.allonx_label.setText("QC đa trụ / All-on-X: UNKNOWN (chưa tính được)")

    def _cancel_allonx(self):
        self._allonx_generation = getattr(self, "_allonx_generation", 0) + 1
        self._allonx_submitted_gen = None
        cancel_ev = getattr(self, "_allonx_cancel", None)
        self._allonx_cancel = None
        if cancel_ev is not None:
            cancel_ev.set()
        af = getattr(self, "_allonx_future", None)
        self._allonx_future = None
        if af is not None:
            af.cancel()
        self._allonx_prev_label_text = None
        self.allonx_qc_bundles = _empty_allonx_bundles()
        self._allonx_raw_bundles = {}
        if getattr(self, "allonx_label", None) is not None:
            self.allonx_label.setText("")
            _apply_mi_pill_style(self.allonx_label, "")

    def _stop_timer_if_idle(self):
        step_future = getattr(getattr(self, "step", None), "future", None)
        if (
            step_future is None
            and getattr(self, "_papilla_future", None) is None
            and getattr(self, "_allonx_future", None) is None
        ):
            timer = getattr(self, "timer", None)
            if timer is not None:
                timer.stop()

    def _apply_papilla_to_report_and_preview(self):
        bundle = getattr(self, "papilla_qc_bundle", None)
        err = getattr(self, "papilla_qc_error", None)
        if bundle is not None:
            pap_text = _format_papilla_label_vi(papilla_step.format_papilla_platform_qc_status(bundle))
            raw_status = bundle.get("status") if isinstance(bundle, dict) else None
            pap_status = raw_status if raw_status in ("PASS", "FAIL", "UNKNOWN") else "UNKNOWN"
        elif err is not None:
            pap_text = papilla_step.format_papilla_platform_qc_status(None, error_code=err)
            pap_status = "UNKNOWN"
        else:
            return
        report = getattr(self, "report", None)
        if report is not None:
            to_plain = getattr(report, "toPlainText", None)
            cur = to_plain() if callable(to_plain) else getattr(report, "plainText", "")
            if cur is None:
                cur = ""
            if pap_text not in cur:
                new_txt = (cur + "\n" + pap_text) if cur else pap_text
                report.setPlainText(new_txt)
                _autofit_report_height(report, new_txt)
        preview_node = getattr(self, "preview_node", None)
        if preview_node is not None:
            try:
                preview_node.SetAttribute("ImplantVN.PapillaPlatformQCStatus", pap_status)
            except Exception as exc:
                _LOG.warning("MultiImplantPanel: failed to tag preview_node papilla status (%s)", type(exc).__name__)

    def _format_allonx_summary(self, raw_results: Dict[str, Any]) -> Tuple[str, str]:
        """Return ``(badge_text_vi, detail_report_vi)`` with clinician-friendly Vietnamese labels."""
        formatters = (
            ("passive_fit", "Thụ động/MUA", passive_step.format_passive_fit_qc_status),
            ("mua_drawpath", "Trục lắp MUA", mua_step.format_mua_drawpath_qc_status),
            ("bar_framework", "Khung thanh Bar", bar_step.format_bar_framework_qc_status),
            ("overdenture_locator", "Hàm phủ Locator", locator_step.format_overdenture_locator_qc_status),
        )
        badge_parts = []
        detail_lines = []
        for key, label_vi, fmt in formatters:
            if key not in raw_results:
                continue
            item = raw_results[key]
            if isinstance(item, dict) and "error" in item:
                badge_parts.append(f"{label_vi}: UNKNOWN")
                detail_lines.append(_format_clinician_vi_text(fmt(None, error_code="QC_UNAVAILABLE")))
            elif isinstance(item, dict):
                st = item.get("status")
                st_clean = st if st in ("PASS", "FAIL", "UNKNOWN") else "UNKNOWN"
                badge_parts.append(f"{label_vi}: {st_clean}")
                detail_lines.append(_format_clinician_vi_text(fmt(item)))
        if not badge_parts:
            return "", ""
        badge = "QC đa trụ (ESTIMATED · cần bác sĩ xác nhận): " + " · ".join(badge_parts)
        return badge, "\n".join(detail_lines)

    def _apply_allonx_to_report(self):
        raw_results = getattr(self, "_allonx_raw_bundles", None)
        if not isinstance(raw_results, dict) or not raw_results:
            return
        badge, detail = self._format_allonx_summary(raw_results)
        if getattr(self, "allonx_label", None) is not None:
            self.allonx_label.setText(badge)
            _apply_mi_pill_style(self.allonx_label, badge)
        report = getattr(self, "report", None)
        if report is not None and detail:
            to_plain = getattr(report, "toPlainText", None)
            cur = to_plain() if callable(to_plain) else getattr(report, "plainText", "")
            if cur is None:
                cur = ""
            if detail not in cur:
                new_txt = (cur + "\n" + detail) if cur else detail
                report.setPlainText(new_txt)
                _autofit_report_height(report, new_txt)

    def _cancel_papilla(self):
        cancel_ev = getattr(self, "_papilla_cancel", None)
        self._papilla_cancel = None
        if cancel_ev is not None:
            cancel_ev.set()
        pf = getattr(self, "_papilla_future", None)
        self._papilla_future = None
        if pf is not None:
            pf.cancel()
        self._papilla_prev_label_text = None
        self.papilla_qc_bundle = None
        self.papilla_qc_error = None
        if getattr(self, "papilla_label", None) is not None:
            self.papilla_label.setText("")
            _apply_mi_pill_style(self.papilla_label, "")
        self._set_papilla_assumptions("")

    def _finish(self):
        if not self.active() or self.primary_pose != self.editor.current_pose:
            self.invalidate()
            return
        submitted = getattr(self, "_submitted_canal", None)
        if submitted is not None:
            live_path, live_error = multi.resolve_clinician_canal(
                getattr(self.bundle, "pathway", ""),
                session=self.session,
                ctx=getattr(self.editor, "ctx", None),
            )
            if live_path is not submitted[0] or live_error != submitted[1]:
                self.invalidate()
                return
        self._guard(self._publish)
        if getattr(self, "_papilla_future", None) is not None:
            self._guard(self._publish_papilla)
        if getattr(self, "_allonx_future", None) is not None:
            self._guard(self._publish_allonx)

    def _publish_allonx(self):
        """Collect decoupled Wave 25/26 All-on-X QC on UI thread only; drop stale/disposed results."""
        af = getattr(self, "_allonx_future", None)
        if af is None or not af.done():
            return
        self._allonx_future = None
        cancel_ev = getattr(self, "_allonx_cancel", None)
        self._allonx_cancel = None
        submitted_gen = getattr(self, "_allonx_submitted_gen", None)
        self._allonx_submitted_gen = None
        if (
            getattr(self, "_disposed", False)
            or (cancel_ev is not None and cancel_ev.is_set())
            or submitted_gen != getattr(self, "_allonx_generation", 0)
        ):
            self._clear_busy_label_only("allonx_label", "_allonx_prev_label_text")
            self._stop_timer_if_idle()
            return
        try:
            raw_results = af.result()
        except Exception:
            self._allonx_prev_label_text = None
            if getattr(self, "allonx_label", None) is not None:
                self.allonx_label.setText("QC đa trụ / All-on-X: UNKNOWN (chưa tính được)")
            self._stop_timer_if_idle()
            return
        if (
            getattr(self, "_disposed", False)
            or submitted_gen != getattr(self, "_allonx_generation", 0)
        ):
            self._clear_busy_label_only("allonx_label", "_allonx_prev_label_text")
            self._stop_timer_if_idle()
            return
        if not isinstance(raw_results, dict) or not raw_results:
            self._restore_allonx_busy_label()
            self._stop_timer_if_idle()
            if hasattr(self, "editors") and hasattr(self, "add_button"):
                self._sync()
            return
        self._allonx_prev_label_text = None
        bundles = _empty_allonx_bundles()
        for key in ("passive_fit", "mua_drawpath", "bar_framework", "overdenture_locator"):
            if key in raw_results:
                item = raw_results[key]
                bundles[key] = _sanitize_allonx_diag(key, None if isinstance(item, dict) and "error" in item else item)
        self.allonx_qc_bundles = bundles
        self._allonx_raw_bundles = raw_results
        self._apply_allonx_to_report()
        self._clear_busy_label_only("allonx_label", "_allonx_prev_label_text")
        self._stop_timer_if_idle()
        if hasattr(self, "editors") and hasattr(self, "add_button"):
            self._sync()
        reveal_widget_in_scroll(
            getattr(self, "allonx_label", None),
            guard=lambda: (not self._disposed and bool(self.active())) if hasattr(self, "_disposed") else False,
        )

    def _set_report_text(self, text: str) -> None:
        report = getattr(self, "report", None)
        if report is None:
            return
        report.setPlainText(text)
        _autofit_report_height(report, text)

    def _ghost_opposing_node(self) -> None:
        """Render opposing arch as a soft labeled wireframe envelope and keep implants visible."""
        nodes = getattr(self, "nodes", None)
        opp_box = nodes.get("opposing") if isinstance(nodes, dict) else None
        opp_node = opp_box.currentNode() if opp_box is not None and callable(getattr(opp_box, "currentNode", None)) else None
        if opp_node is not None:
            saved = getattr(self, "_ghosted_opposing", None)
            if saved is None or saved[0] is not opp_node:
                self._restore_opposing_node()
                get_disp = getattr(opp_node, "GetDisplayNode", None)
                disp = get_disp() if callable(get_disp) else None
                if disp is not None:
                    prev_opacity = None
                    if callable(getattr(disp, "GetOpacity", None)):
                        try:
                            prev_opacity = float(disp.GetOpacity())
                        except (TypeError, ValueError):
                            prev_opacity = None
                    prev_color = None
                    if callable(getattr(disp, "GetColor", None)):
                        try:
                            c = disp.GetColor()
                            if c is not None and len(c) == 3:
                                prev_color = (float(c[0]), float(c[1]), float(c[2]))
                        except (TypeError, ValueError):
                            prev_color = None
                    prev_repr = None
                    if callable(getattr(disp, "GetRepresentation", None)):
                        try:
                            prev_repr = int(disp.GetRepresentation())
                        except (TypeError, ValueError):
                            prev_repr = None
                    prev_bf = None
                    if callable(getattr(disp, "GetBackfaceCulling", None)):
                        try:
                            prev_bf = bool(disp.GetBackfaceCulling())
                        except (TypeError, ValueError):
                            prev_bf = None
                    if callable(getattr(disp, "SetOpacity", None)):
                        disp.SetOpacity(_OPPOSING_GHOST_OPACITY)
                    if callable(getattr(disp, "SetColor", None)):
                        disp.SetColor(*_OPPOSING_GHOST_COLOR)
                    if callable(getattr(disp, "SetRepresentation", None)):
                        disp.SetRepresentation(1)  # VTK wireframe cage for antagonist envelope
                    if callable(getattr(disp, "SetBackfaceCulling", None)):
                        disp.SetBackfaceCulling(True)
                    # Do NOT rename the user-owned opposing MRML node in place so
                    # registration provenance (mrml:<id>:<name>) and saved .mrb scenes
                    # never pick up a temporary draft label.
                    if callable(getattr(opp_node, "SetAttribute", None)):
                        opp_node.SetAttribute("ImplantVN.LegendVi", _OPPOSING_GHOST_NAME_VI)
                    self._ghosted_opposing = (opp_node, prev_opacity, prev_color, prev_repr, prev_bf)
        self._ghost_gingiva_and_bone()

    def _ghost_gingiva_and_bone(self) -> None:
        """Make gingiva model and bone segment translucent so multi-unit implant cylinders show in 3D."""
        nodes = getattr(self, "nodes", None)
        gin_box = nodes.get("gingiva") if isinstance(nodes, dict) else None
        gin_node = gin_box.currentNode() if gin_box is not None and callable(getattr(gin_box, "currentNode", None)) else None
        if gin_node is not None and getattr(self, "_ghosted_gingiva", None) is None:
            get_disp = getattr(gin_node, "GetDisplayNode", None)
            disp = get_disp() if callable(get_disp) else None
            if disp is not None:
                prev_op = None
                if callable(getattr(disp, "GetOpacity", None)):
                    try:
                        prev_op = float(disp.GetOpacity())
                    except (TypeError, ValueError):
                        prev_op = None
                prev_col = None
                if callable(getattr(disp, "GetColor", None)):
                    try:
                        c = disp.GetColor()
                        if c is not None and len(c) == 3:
                            prev_col = (float(c[0]), float(c[1]), float(c[2]))
                    except (TypeError, ValueError):
                        prev_col = None
                if callable(getattr(disp, "SetOpacity", None)):
                    disp.SetOpacity(_GINGIVA_GHOST_OPACITY)
                if callable(getattr(disp, "SetColor", None)):
                    disp.SetColor(*_GINGIVA_GHOST_COLOR)
                self._ghosted_gingiva = (gin_node, prev_op, prev_col)

        if getattr(self, "_saved_bone_opacities", None) is None:
            session = getattr(self, "session", None)
            scene = getattr(session, "demo_scene", None) if session is not None else None
            seg_node = getattr(scene, "segmentation_node", None) if scene is not None else None
            get_sdisp = getattr(seg_node, "GetDisplayNode", None) if seg_node is not None else None
            sdisp = get_sdisp() if callable(get_sdisp) else None
            get_op3d = getattr(sdisp, "GetSegmentOpacity3D", None) if sdisp is not None else None
            set_op3d = getattr(sdisp, "SetSegmentOpacity3D", None) if sdisp is not None else None
            if sdisp is not None and callable(set_op3d):
                seg = seg_node.GetSegmentation() if callable(getattr(seg_node, "GetSegmentation", None)) else None
                saved_map: List[Tuple[str, Optional[float]]] = []
                for sid in _BRIDGE_BONE_SEGMENT_IDS:
                    if seg is not None and callable(getattr(seg, "GetSegment", None)) and seg.GetSegment(sid) is None:
                        continue
                    prev_b = None
                    if callable(get_op3d):
                        try:
                            prev_b = float(get_op3d(sid))
                        except (RuntimeError, TypeError, ValueError) as exc:
                            _LOG.debug("MultiImplantPanel: GetSegmentOpacity3D(%s) skipped (%s)", sid, type(exc).__name__)
                    try:
                        set_op3d(sid, _BRIDGE_PREVIEW_BONE_OPACITY)
                        saved_map.append((sid, prev_b))
                    except (RuntimeError, TypeError, ValueError) as exc:
                        _LOG.debug("MultiImplantPanel: SetSegmentOpacity3D(%s) skipped (%s)", sid, type(exc).__name__)
                if saved_map:
                    self._saved_bone_opacities = (sdisp, saved_map)

    def _restore_opposing_node(self) -> None:
        saved = getattr(self, "_ghosted_opposing", None)
        self._ghosted_opposing = None
        if saved is not None:
            opp_node, prev_opacity, prev_color = saved[0], saved[1], saved[2]
            prev_repr = saved[3] if len(saved) > 3 else None
            prev_bf = saved[4] if len(saved) > 4 else None
            if opp_node is not None:
                get_scene = getattr(opp_node, "GetScene", None)
                if not (callable(get_scene) and get_scene() is None):
                    get_disp = getattr(opp_node, "GetDisplayNode", None)
                    disp = get_disp() if callable(get_disp) else None
                    if disp is not None:
                        if prev_opacity is not None and callable(getattr(disp, "SetOpacity", None)):
                            disp.SetOpacity(prev_opacity)
                        if prev_color is not None and callable(getattr(disp, "SetColor", None)):
                            disp.SetColor(*prev_color)
                        if prev_repr is not None and callable(getattr(disp, "SetRepresentation", None)):
                            disp.SetRepresentation(prev_repr)
                        if prev_bf is not None and callable(getattr(disp, "SetBackfaceCulling", None)):
                            disp.SetBackfaceCulling(prev_bf)
                    if callable(getattr(opp_node, "RemoveAttribute", None)):
                        opp_node.RemoveAttribute("ImplantVN.LegendVi")

        saved_g = getattr(self, "_ghosted_gingiva", None)
        self._ghosted_gingiva = None
        if saved_g is not None:
            gin_node, prev_gop, prev_gcol = saved_g
            if gin_node is not None:
                get_scene = getattr(gin_node, "GetScene", None)
                if not (callable(get_scene) and get_scene() is None):
                    get_disp = getattr(gin_node, "GetDisplayNode", None)
                    gdisp = get_disp() if callable(get_disp) else None
                    if gdisp is not None:
                        if prev_gop is not None and callable(getattr(gdisp, "SetOpacity", None)):
                            gdisp.SetOpacity(prev_gop)
                        if prev_gcol is not None and callable(getattr(gdisp, "SetColor", None)):
                            gdisp.SetColor(*prev_gcol)

        saved_b = getattr(self, "_saved_bone_opacities", None)
        self._saved_bone_opacities = None
        if saved_b is not None:
            sdisp, items = saved_b
            set_op3d = getattr(sdisp, "SetSegmentOpacity3D", None) if sdisp is not None else None
            if callable(set_op3d):
                for sid, prev_val in items:
                    if prev_val is None:
                        continue
                    try:
                        set_op3d(sid, float(prev_val))
                    except (RuntimeError, TypeError, ValueError) as exc:
                        _LOG.debug("MultiImplantPanel: restore bone opacity(%s) skipped (%s)", sid, type(exc).__name__)

    def _set_papilla_assumptions(self, text: str) -> None:
        box = getattr(self, "papilla_assumptions_box", None)
        lbl = getattr(self, "papilla_assumptions_label", None)
        clean = str(text or "").strip()
        if lbl is not None and callable(getattr(lbl, "setText", None)):
            lbl.setText(clean)
        if box is not None:
            if hasattr(box, "setVisible") and callable(box.setVisible):
                box.setVisible(bool(clean))
            if not clean and hasattr(box, "collapsed"):
                box.collapsed = True

    def _publish_papilla(self):
        """Collect decoupled papilla QC result on UI thread; safe no-op on bare instances."""
        pf = getattr(self, "_papilla_future", None)
        if pf is None or not pf.done():
            return
        self._papilla_future = None
        cancel_ev = getattr(self, "_papilla_cancel", None)
        self._papilla_cancel = None
        if cancel_ev is not None and cancel_ev.is_set():
            self._clear_busy_label_only("papilla_label", "_papilla_prev_label_text")
            self._set_papilla_assumptions("")
            self._stop_timer_if_idle()
            return
        try:
            worker_bundle = pf.result()
            if worker_bundle is None:
                self._restore_papilla_busy_label()
                self._stop_timer_if_idle()
                return
            session = getattr(self, "session", None)
            rg = getattr(getattr(session, "gate", None), "graph", None)
            rg_clean = rg if type(rg) is ReviewGraph else None
            bundle = papilla_step.attach_papilla_platform_qc_diagnostics(
                worker_bundle,
                case_tag="step7_multi_implant",
                review_graph=rg_clean,
            )
            pap_text = _format_papilla_label_vi(papilla_step.format_papilla_platform_qc_status(bundle))
            self.papilla_qc_bundle = bundle
            self.papilla_qc_error = None
        except Exception:
            self.papilla_qc_bundle = None
            self.papilla_qc_error = "QC_UNAVAILABLE"
            pap_text = papilla_step.format_papilla_platform_qc_status(
                None, error_code="QC_UNAVAILABLE"
            )
        self._papilla_prev_label_text = None
        pap_summary, pap_assumptions = _split_assumptions_vi(pap_text)
        if getattr(self, "papilla_label", None) is not None:
            self.papilla_label.setText(pap_summary)
            _apply_mi_pill_style(self.papilla_label, pap_summary)
        self._set_papilla_assumptions(pap_assumptions)
        if getattr(getattr(self, "step", None), "result", None) is not None:
            self._apply_papilla_to_report_and_preview()
        self._stop_timer_if_idle()
        if hasattr(self, "editors") and hasattr(self, "add_button"):
            self._sync()
        if self.papilla_qc_error is None:
            reveal_widget_in_scroll(
                getattr(self, "papilla_label", None),
                guard=lambda: (not self._disposed and bool(self.active())) if hasattr(self, "_disposed") else False,
            )

    def _publish(self):
        result = self.step.collect()
        if result is None:
            return
        self._stop_timer_if_idle()
        if self.kit.currentData == "local" and self.catalog != multi.local_catalog():
            raise ValueError("Catalog đã đổi")
        bridge = result.bridge
        bridge_qc = getattr(result, "bridge_qc", None)
        bridge_qc_error = getattr(result, "bridge_qc_error", None)
        qc_status: Optional[str] = None
        if bridge_qc is not None or bridge_qc_error is not None:
            if bridge_qc:
                for item in bridge_qc:
                    if (
                        item.status != "ESTIMATED"
                        or item.review_status != "draft_ai"
                        or item.requires_doctor_confirmation is not True
                    ):
                        raise ValueError("QC cầu thiếu nhãn ESTIMATED/draft_ai hoặc xác nhận bác sĩ")
            summary = multi.bridge_and_tibase_biomechanics_summary(bridge_qc=bridge_qc or None)
            if bridge_qc_error is not None or summary["overall_status"] == "UNKNOWN":
                qc_status = "UNKNOWN"
            else:
                qc_status = str(summary["bridge_status"])
        if bridge is not None:
            if not result.path.compatible or bridge.status != "ESTIMATED" or not bridge.requires_doctor_confirmation:
                raise ValueError("Cầu thiếu nhãn nghiên cứu hoặc hướng lắp không hợp lệ")
            is_blocked_or_fail = bool(result.blocked) or qc_status in ("FAIL", "BLOCKED")
            bridge_color = _BRIDGE_BLOCKED_COLOR if is_blocked_or_fail else _BRIDGE_OK_COLOR
            self.preview_node = model_node_from_mesh_lps(
                bridge.vertices_lps,
                bridge.faces,
                name="Cầu ảo · ESTIMATED",
                color_rgb=bridge_color,
                opacity=_BRIDGE_PREVIEW_OPACITY,
            )
            self.preview_node.SetSaveWithScene(False)
            self.preview_node.SetAttribute("ImplantVN.Status", "ESTIMATED")
            self.preview_node.SetAttribute("ImplantVN.Blocked", str(result.blocked))
            if qc_status is not None:
                self.preview_node.SetAttribute("ImplantVN.BridgeQCStatus", qc_status)
                preset_src = getattr(result, "bridge_qc_preset_source", None)
                if preset_src is not None:
                    self.preview_node.SetAttribute("ImplantVN.PresetSource", str(preset_src))
            self._ghost_opposing_node()
            legend_lbl = getattr(self, "preview_legend", None)
            if legend_lbl is not None and callable(getattr(legend_lbl, "setText", None)):
                legend_lbl.setText(_BRIDGE_LEGEND_VI)
                if callable(getattr(legend_lbl, "setVisible", None)):
                    legend_lbl.setVisible(True)
        report_txt = _format_clinician_vi_text(multi.describe(result))
        self._set_report_text(report_txt)
        qc_suffix = ""
        if qc_status == "UNKNOWN":
            qc_suffix = " · QC cầu: UNKNOWN (không chứng nhận được)"
        elif qc_status is not None:
            qc_suffix = f" · QC cầu: {qc_status}"
        status_txt = _format_clinician_vi_text(
            ("BLOCKED · " if result.blocked else "")
            + "ESTIMATED · Chỉ xem hình học, chưa duyệt."
            + qc_suffix
        )
        self.status.setText(status_txt)
        status_code = "BLOCKED" if result.blocked else (qc_status or "UNKNOWN")
        _apply_mi_pill_style(self.status, status_txt, explicit_status=status_code)
        if (
            getattr(self, "papilla_qc_bundle", None) is not None
            or getattr(self, "papilla_qc_error", None) is not None
        ):
            self._apply_papilla_to_report_and_preview()
        if getattr(self, "_allonx_raw_bundles", None):
            self._apply_allonx_to_report()
        self._sync()
        reveal_widget_in_scroll(
            getattr(self, "status", None),
            guard=lambda: (not self._disposed and bool(self.active())) if hasattr(self, "_disposed") else False,
        )

    def _reset_result(self):
        self.timer.stop()
        self._cancel_papilla()
        self._cancel_allonx()
        self.last_limits_status = None
        self.step.invalidate()
        self._restore_opposing_node()
        for node, tag in self._observers:
            node.RemoveObserver(tag)
        self._observers.clear()
        old, self.preview_node = self.preview_node, None
        if old is not None and old.GetScene() is not None:
            SlicerImplantScene._remove_owned_node(old)
        if getattr(self, "report", None) is not None:
            self.report.clear()
            _autofit_report_height(self.report, "")
        if getattr(self, "status", None) is not None:
            self.status.clear()
            _apply_mi_pill_style(self.status, "")
        legend_lbl = getattr(self, "preview_legend", None)
        if legend_lbl is not None:
            if callable(getattr(legend_lbl, "setText", None)):
                legend_lbl.setText("")
            if callable(getattr(legend_lbl, "setVisible", None)):
                legend_lbl.setVisible(False)

    def invalidate(self, *_):
        if self._disposed:
            return
        self._reset_result()
        self.confirm.blockSignals(True)
        self.confirm.setChecked(False)
        self.confirm.blockSignals(False)
        self._sync()

    def dispose(self):
        if getattr(self, "_disposed", False):
            return
        self._cancel_papilla()
        self._cancel_allonx()
        self._restore_opposing_node()
        self._clear_combo_node_observers()
        self._clear_rows()
        delegates = getattr(self, "_node_combo_delegates", None)
        if isinstance(delegates, dict):
            delegates.clear()
        self._disposed = True
        self.step.dispose()
        self.widget.hide()
        self.widget.deleteLater()
