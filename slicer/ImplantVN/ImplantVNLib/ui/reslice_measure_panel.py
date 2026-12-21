"""Step 5 controls for implant-axis views, manual rulers, 3D clinical tools, and bone morphology.

DoD #9 clean-room wiring backed strictly by ``ivn.clinical_measurements`` in ``CBCT_LPS`` (mm):
- 3D Euclidean Ruler, view-independent ``atan2`` Angle Protractor, Alveolar Ridge Caliper
  (``ESTIMATED``, clinician confirmation required), Hazard Proximity Probe (IAN / sinus / tooth),
  and bounded Undo/Redo history with zero-echo non-PHI ``dibix.measurements.v1`` JSON export.
- Preset defaults displayed transparently for clinician confirmation (``canal_bsr_observed.json``
  observed example radius ``1.25 mm`` noted in tooltip; ``socket_engagement_qc_ivn.json`` ``1.5 mm``
  bone plate; ``CImplantValidator`` observed ``2.0 mm`` nerve safety margin).
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import replace
from typing import Any, Callable, Sequence

_LOGGER = logging.getLogger(__name__)

import numpy as np

from ivn.bone_quality import (
    BoneQualityError,
    ConcentricGvProfile,
    FIXED_INDICATORS,
    GRAY_VALUE_LABEL,
    UNCALIBRATED_GV_UNIT,
    implant_concentric_gv_profile,
    implant_gray_profile,
)
from ivn.clinical_measurements import (
    DEFAULT_APICAL_SAFETY_MARGIN_MM,
    DEFAULT_MIN_BONE_PLATE_MM,
    DEFAULT_SAFETY_MARGIN_MM,
    AngleProtractorMeasurement,
    ClinicalMeasurement,
    ClinicalMeasurementError,
    HazardDistanceProbe,
    LinearRulerMeasurement,
    MeasurementAnnotationSet,
    RidgeCrossSectionCaliper,
    measure_3d_distance,
    measure_3point_angle,
    measure_point_to_hazard_curve,
    measure_ridge_caliper,
)
from ivn.frames import FrameError, lps_to_ras_points, ras_to_lps_points

from ..logic.reslice import build_implant_frame
from ..logic.reslice_measure_step import (
    RAW_INTENSITY_LABEL,
    ResliceMeasureError,
    ResliceMeasureStep,
    defined_markup_points_lps,
    implant_mpr,
    measure_angle_deg,
    measure_distance_mm,
    mpr_angle_from_handle_deg,
    register_reslice_measure_step,
    sample_raw_intensity,
    volume_affine_lps,
    wrap_signed_angle_deg,
)
from ..logic.workflow_gate import WorkflowGateError, is_ai_actor

_VIEW_NAMES = {"long_mesiodistal": "Yellow", "long_buccolingual": "Green", "cross_axial": "Red"}
_STANDARD_SLICE_ORIENTATIONS: tuple[tuple[str, str], ...] = (
    ("Red", "SetOrientationToAxial"),
    ("Green", "SetOrientationToCoronal"),
    ("Yellow", "SetOrientationToSagittal"),
)


def _humanize_mpr_warning(text: str) -> str:
    """Remove raw parameter identifiers from clinician-facing Vietnamese MPR status text."""
    return (
        str(text or "")
        .replace(" (bl_dir_lps)", "")
        .replace("(bl_dir_lps)", "")
        .replace("bl_dir_lps", "hướng ngoài–trong")
    )


def _qt_int_prop(obj: Any, name: str, default: int = 0) -> int:
    attr = getattr(obj, name, default)
    try:
        return int(attr() if callable(attr) else attr)
    except (TypeError, ValueError):
        return int(default)


def _qt_is_visible(widget: Any) -> bool:
    vis = getattr(widget, "visible", None)
    if vis is None:
        vis_fn = getattr(widget, "isVisible", None)
        return bool(vis_fn()) if callable(vis_fn) else True
    return bool(vis() if callable(vis) else vis)


def _reveal_gv_profile_in_scroll_areas(
    qt_mod: Any,
    profile_widget: Any,
    *,
    bottom_widget: Any = None,
    extra_bottom_px: int = 12,
    guard: Callable[[], bool] | None = None,
) -> None:
    if profile_widget is None or qt_mod is None:
        return

    def _reveal() -> None:
        if guard is not None and not guard():
            return
        if not _qt_is_visible(profile_widget):
            return
        node = profile_widget
        seen_lay: set[int] = set()
        for _ in range(16):
            if node is None or id(node) in seen_lay:
                break
            seen_lay.add(id(node))
            if callable(getattr(node, "updateGeometry", None)):
                try:
                    node.updateGeometry()
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ResliceMeasurePanel: updateGeometry skipped (%s)", type(exc).__name__)
            lay_fn = getattr(node, "layout", None)
            lay = lay_fn() if callable(lay_fn) else None
            if lay is not None and callable(getattr(lay, "activate", None)):
                try:
                    lay.activate()
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ResliceMeasurePanel: layout.activate skipped (%s)", type(exc).__name__)
            parent_fn = getattr(node, "parentWidget", None)
            node = parent_fn() if callable(parent_fn) else None

        scroll_areas: list[Any] = []
        parent_fn = getattr(profile_widget, "parentWidget", None)
        node = parent_fn() if callable(parent_fn) else None
        seen_s: set[int] = set()
        for _ in range(64):
            if node is None or id(node) in seen_s:
                break
            seen_s.add(id(node))
            if callable(getattr(node, "ensureWidgetVisible", None)) and _qt_is_visible(node):
                scroll_areas.append(node)
            parent_fn = getattr(node, "parentWidget", None)
            node = parent_fn() if callable(parent_fn) else None

        qpoint_cls = getattr(qt_mod, "QPoint", None)
        for scroller in scroll_areas:
            widget_fn = getattr(scroller, "widget", None)
            inner_w = widget_fn() if callable(widget_fn) else None
            lay_fn = getattr(inner_w, "layout", None) if inner_w is not None else None
            inner_lay = lay_fn() if callable(lay_fn) else None
            if inner_lay is not None and callable(getattr(inner_lay, "activate", None)):
                try:
                    inner_lay.activate()
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ResliceMeasurePanel: inner layout.activate skipped (%s)", type(exc).__name__)
            try:
                scroller.ensureWidgetVisible(profile_widget, 0, extra_bottom_px)
            except TypeError:
                scroller.ensureWidgetVisible(profile_widget)
            map_fn = getattr(profile_widget, "mapTo", None)
            vbar_fn = getattr(scroller, "verticalScrollBar", None)
            vbar = vbar_fn() if callable(vbar_fn) else None
            if inner_w is not None and qpoint_cls is not None and callable(map_fn) and vbar is not None:
                try:
                    pos = map_fn(inner_w, qpoint_cls(0, 0))
                    prof_h = max(
                        _qt_int_prop(profile_widget, "height", -1),
                        _qt_int_prop(profile_widget, "minimumHeight", 0),
                    )
                    vp_fn = getattr(scroller, "viewport", None)
                    vp = vp_fn() if callable(vp_fn) else None
                    vp_h = _qt_int_prop(vp, "height", 0) if vp is not None else 0
                    if pos is not None and prof_h >= 0 and vp_h > 0 and callable(getattr(vbar, "setValue", None)):
                        top_y = _qt_int_prop(pos, "y", 0)
                        span_bottom = top_y + prof_h
                        if bottom_widget is not None and _qt_is_visible(bottom_widget):
                            b_map = getattr(bottom_widget, "mapTo", None)
                            if callable(b_map):
                                b_pos = b_map(inner_w, qpoint_cls(0, 0))
                                b_h = max(
                                    _qt_int_prop(bottom_widget, "height", 0),
                                    _qt_int_prop(bottom_widget, "minimumHeight", 0),
                                )
                                if b_pos is not None and b_h > 0:
                                    span_bottom = max(span_bottom, _qt_int_prop(b_pos, "y", 0) + b_h)
                        span_h = span_bottom - top_y
                        cur_v = _qt_int_prop(vbar, "value", 0)
                        if span_h + 2 * extra_bottom_px > vp_h:
                            want_v = max(0, top_y - extra_bottom_px)
                        else:
                            want_v = cur_v
                            if span_bottom + extra_bottom_px - vp_h > want_v:
                                want_v = span_bottom + extra_bottom_px - vp_h
                            if top_y - extra_bottom_px < want_v:
                                want_v = max(0, top_y - extra_bottom_px)
                        lo_v = _qt_int_prop(vbar, "minimum", 0)
                        hi_v = _qt_int_prop(vbar, "maximum", want_v)
                        if hi_v >= lo_v:
                            want_v = max(lo_v, min(want_v, hi_v))
                        vbar.setValue(want_v)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ResliceMeasurePanel: scroll reveal skipped (%s)", type(exc).__name__)

    _reveal()
    qtimer = getattr(qt_mod, "QTimer", None)
    single_shot = getattr(qtimer, "singleShot", None) if qtimer is not None else None
    if callable(single_shot):
        single_shot(0, _reveal)


def reset_slice_orientations_to_standard(nodes_by_name: dict[str, Any] | None = None) -> list[str]:
    """Reset Red/Green/Yellow slice nodes to Axial/Coronal/Sagittal before fit_views()."""
    if nodes_by_name is None:
        try:
            import slicer  # type: ignore

            app = getattr(slicer, "app", None)
            lm = app.layoutManager() if app is not None and callable(getattr(app, "layoutManager", None)) else None
        except ImportError:
            return []
        if lm is None:
            return []
        nodes_by_name = {}
        for name, _setter in _STANDARD_SLICE_ORIENTATIONS:
            sw = lm.sliceWidget(name) if callable(getattr(lm, "sliceWidget", None)) else None
            node = sw.mrmlSliceNode() if sw is not None and callable(getattr(sw, "mrmlSliceNode", None)) else None
            if node is not None:
                nodes_by_name[name] = node
    reset_names: list[str] = []
    for name, setter_name in _STANDARD_SLICE_ORIENTATIONS:
        node = nodes_by_name.get(name)
        if node is None:
            continue
        setter = getattr(node, setter_name, None)
        if callable(setter):
            setter()
            upd = getattr(node, "UpdateMatrices", None)
            if callable(upd):
                upd()
            reset_names.append(name)
    return reset_names
_RULERS = {
    "distance": ("vtkMRMLMarkupsLineNode", 2, "Đo khoảng cách thẳng giữa 2 điểm bề mặt (mm)"),
    "angle": ("vtkMRMLMarkupsFiducialNode", 4, "Đặt 4 điểm theo thứ tự hai đoạn 1→2 và 3→4"),
    "gray": ("vtkMRMLMarkupsFiducialNode", 1, "Đọc giá trị xám tại 1 điểm (GV)"),
}
_OPTIONS = {
    "cortical": ("Vỏ xương", {
        "thick": "Dày", "moderate": "Vừa", "thin": "Mỏng", "not_assessable": "Chưa đánh giá được",
    }),
    "trabecular": ("Bè xương (quan sát)", {
        "dense_visual": "Dày", "moderate_visual": "Vừa", "sparse_visual": "Thưa",
        "not_assessable": "Chưa đánh giá được",
    }),
    "defect": ("Hình thái khuyết xương", {
        "none_observed": "Chưa thấy", "buccal_concavity": "Lõm mặt ngoài",
        "crestal_narrowing": "Hẹp mào xương", "fenestration_suspected": "Nghi khuyết cửa sổ",
        "dehiscence_suspected": "Nghi hở xương", "other_qualitative": "Khác (ghi chú)",
    }),
}
_GEOMETRY_ERRORS = (ValueError, FrameError, np.linalg.LinAlgError)
GV_PROFILE_TABLE_HEADERS_VI: tuple[str, ...] = (
    "Độ sâu (mm)",
    "Tâm r=0 (GV)",
    "Giữa 0.6R (GV)",
    "Vỏ 1.0R (GV)",
    "Tương đối (GV chưa hiệu chuẩn)",
)
_EMPTY_CONCENTRIC_SUMMARY_VI = f"{UNCALIBRATED_GV_UNIT} · 3 lớp đồng tâm (chưa lấy mẫu)"
_EMPTY_MEASUREMENT_SUMMARY_VI = "Chưa có phép đo 3D nào (CBCT_LPS, mm)."
_EMPTY_TOOLS_BANNER_VI = (
    "Hệ tọa độ CBCT_LPS (mm) · Giá trị đo chỉ hỗ trợ lập kế hoạch nháp, "
    "KHÔNG tự động duyệt hồ sơ lâm sàng."
)
_HAZARD_KIND_OPTIONS: tuple[tuple[str, str], ...] = (
    ("IAN", "Ống thần kinh IAN"),
    ("SINUS", "Xoang hàm"),
    ("TOOTH", "Răng kế cận"),
)
_SAFETY_BAND_VI: dict[str, str] = {
    "SAFE": "AN TOÀN",
    "CAUTION": "THẬN TRỌNG",
    "DANGER_BREACH": "NGUY HIỂM / XÂM PHẠM",
}
_TOOL_MARKUPS: dict[str, tuple[str, int, str]] = {
    "ruler3d": ("vtkMRMLMarkupsLineNode", 2, "Đặt 2 điểm P1→P2 trên cảnh 3D (mm)"),
    "angle3d": ("vtkMRMLMarkupsFiducialNode", 3, "Đặt 3 điểm A→Đỉnh B→C (đo góc atan2)"),
    "caliper": ("vtkMRMLMarkupsFiducialNode", 4, "Đặt 4 mốc: Mào→Ngoài→Trong→Đáy xương"),
    "hazard_curve": ("vtkMRMLMarkupsCurveNode", 0, "Đặt ≥2 điểm dọc IAN/xoang/răng"),
}
_POLYLINE_SPLIT_RE = re.compile(r"[,\s;]+")
_SIDE_PANEL_INNER_PX = 342
_MAX_POLYLINE_POINTS = 100_000
_MAX_SPIN_RADIUS_MM = 50.0
_TOOL_COORD_ATTRS: tuple[str, ...] = (
    "ruler3d_p1",
    "ruler3d_p2",
    "angle3d_pa",
    "angle3d_vertex",
    "angle3d_pc",
    "caliper_crest",
    "caliper_buccal",
    "caliper_lingual",
    "caliper_floor",
    "caliper_up",
    "hazard_point",
)
_EMPTY_COORD_HINT_VI = "hãy chấm mốc 3D hoặc nhập đầy đủ tọa độ X, Y, Z (CBCT_LPS, mm)."
_TOOLS_TITLE_VI = "Công cụ đo 3D & Lịch sử (CBCT_LPS, mm)"
_TOOLS_TOGGLE_OPEN_VI = "▸ Mở công cụ đo 3D & Lịch sử"
_TOOLS_TOGGLE_CLOSE_VI = "▾ Thu gọn công cụ đo 3D & Lịch sử"


# ---------------------------------------------------------------------------
# PythonQt property-vs-method safety helpers (Slicer 5.8 + PyQt + mocks)
# ---------------------------------------------------------------------------
def _qt_read_value(widget: Any, default: float = 0.0) -> float:
    if widget is None:
        return default
    raw = getattr(widget, "value", None)
    if callable(raw):
        raw = raw()
    if raw is None or isinstance(raw, (bool, np.bool_)):
        return float("nan")
    try:
        out = float(raw)
    except OverflowError:
        return float("inf")
    except (TypeError, ValueError):
        return float("nan")
    return out


def _qt_set_value(widget: Any, value: float) -> None:
    if widget is not None and hasattr(widget, "setValue"):
        widget.setValue(float(value))


def _qt_read_checked(widget: Any) -> bool:
    if widget is None:
        return False
    is_chk = getattr(widget, "isChecked", None)
    if callable(is_chk):
        return bool(is_chk())
    raw = getattr(widget, "checked", False)
    if callable(raw):
        raw = raw()
    return bool(raw)


def _qt_set_checked(widget: Any, checked: bool) -> None:
    if widget is None:
        return
    blk = getattr(widget, "blockSignals", None)
    prev = blk(True) if callable(blk) else None
    try:
        if hasattr(widget, "setChecked"):
            widget.setChecked(bool(checked))
    finally:
        if callable(blk):
            blk(bool(prev) if isinstance(prev, (bool, np.bool_)) else False)


def _qt_read_text(widget: Any) -> str:
    if widget is None:
        return ""
    to_plain = getattr(widget, "toPlainText", None)
    if callable(to_plain):
        return str(to_plain())
    raw = getattr(widget, "text", "")
    if callable(raw):
        return str(raw())
    return str(raw)


def _qt_set_text(widget: Any, text: str) -> None:
    if widget is None:
        return
    val = str(text)
    if hasattr(widget, "setPlainText"):
        widget.setPlainText(val)
    elif hasattr(widget, "setText"):
        widget.setText(val)


def _qt_clear_widget(widget: Any) -> None:
    if widget is None:
        return
    if hasattr(widget, "clear"):
        widget.clear()
    elif hasattr(widget, "setPlainText"):
        widget.setPlainText("")
    elif hasattr(widget, "setText"):
        widget.setText("")


def _qt_combo_data(combo: Any, default: Any = None) -> Any:
    if combo is None:
        return default
    raw = getattr(combo, "currentData", None)
    if callable(raw):
        try:
            raw = raw()
        except TypeError:
            idx = _qt_combo_index(combo)
            item_fn = getattr(combo, "itemData", None)
            raw = item_fn(idx) if callable(item_fn) and idx >= 0 else None
    elif raw is None:
        idx = _qt_combo_index(combo)
        item_fn = getattr(combo, "itemData", None)
        if callable(item_fn) and idx >= 0:
            raw = item_fn(idx)
    return default if raw is None else raw


def _qt_combo_index(combo: Any) -> int:
    if combo is None:
        return -1
    raw = getattr(combo, "currentIndex", -1)
    if callable(raw):
        raw = raw()
    if isinstance(raw, (bool, np.bool_)):
        return -1
    if type(raw) is int:
        return raw
    if isinstance(raw, np.integer):
        return int(raw)
    return -1


def _qt_configure_label(label: Any, qt_mod: Any) -> None:
    qt_ns = getattr(qt_mod, "Qt", None)
    plain = getattr(qt_ns, "PlainText", None)
    if plain is not None and hasattr(label, "setTextFormat"):
        label.setTextFormat(plain)
    if hasattr(label, "setWordWrap"):
        label.setWordWrap(True)
    if hasattr(label, "setMaximumWidth"):
        label.setMaximumWidth(_SIDE_PANEL_INNER_PX)


def _qt_configure_wrapped_edit(edit: Any, qt_mod: Any, *, max_height: int) -> None:
    if hasattr(edit, "setMaximumHeight"):
        edit.setMaximumHeight(max_height)
    if hasattr(edit, "setMaximumWidth"):
        edit.setMaximumWidth(_SIDE_PANEL_INNER_PX)
    plain_cls = getattr(qt_mod, "QPlainTextEdit", None)
    wrap_mode = getattr(plain_cls, "WidgetWidth", None)
    if wrap_mode is not None and hasattr(edit, "setLineWrapMode"):
        edit.setLineWrapMode(wrap_mode)


def _fmt_lps_point(pt: Sequence[float]) -> str:
    return ", ".join(f"{0.0 if float(v) == 0.0 else float(v):.6f}" for v in pt)


def _qt_configure_form_wrap(layout: Any, qt_mod: Any) -> None:
    form_cls = getattr(qt_mod, "QFormLayout", None)
    wrap_policy = getattr(form_cls, "WrapAllRows", None)
    if wrap_policy is None:
        wrap_policy = getattr(form_cls, "WrapLongRows", None)
    if wrap_policy is not None and hasattr(layout, "setRowWrapPolicy"):
        layout.setRowWrapPolicy(wrap_policy)


def _qt_configure_combo(combo: Any, qt_mod: Any) -> None:
    if combo is None:
        return
    combo_cls = getattr(qt_mod, "QComboBox", None)
    policy = getattr(combo_cls, "AdjustToMinimumContentsLengthWithIcon", None)
    if policy is not None and hasattr(combo, "setSizeAdjustPolicy"):
        combo.setSizeAdjustPolicy(policy)
    if hasattr(combo, "setMinimumContentsLength"):
        combo.setMinimumContentsLength(12)
    if hasattr(combo, "setMinimumWidth"):
        combo.setMinimumWidth(0)
    if hasattr(combo, "setMaximumWidth"):
        combo.setMaximumWidth(_SIDE_PANEL_INNER_PX)


def _qt_set_tooltip(widget: Any, text: str) -> None:
    if widget is not None and hasattr(widget, "setToolTip"):
        widget.setToolTip(text)


def _qt_set_enabled(widget: Any, enabled: bool) -> None:
    if widget is not None and hasattr(widget, "setEnabled"):
        widget.setEnabled(bool(enabled))


def _qt_make_spin(
    qt_mod: Any,
    *,
    low: float = -10000.0,
    high: float = 10000.0,
    value: float = 0.0,
    decimals: int = 3,
    step: float = 0.5,
    suffix: str = "",
    tooltip: str = "",
) -> Any:
    spin = qt_mod.QDoubleSpinBox()
    if hasattr(spin, "setDecimals"):
        spin.setDecimals(decimals)
    if hasattr(spin, "setRange"):
        spin.setRange(low, high)
    if hasattr(spin, "setSingleStep"):
        spin.setSingleStep(step)
    if suffix and hasattr(spin, "setSuffix"):
        spin.setSuffix(suffix)
    if hasattr(spin, "setKeyboardTracking"):
        spin.setKeyboardTracking(False)
    if hasattr(spin, "setMinimumWidth"):
        spin.setMinimumWidth(0)
    if tooltip:
        _qt_set_tooltip(spin, tooltip)
    _qt_set_value(spin, value)
    return spin


def _qt_make_row_widget(qt_mod: Any, widgets: Sequence[Any]) -> Any | None:
    qwidget_cls = getattr(qt_mod, "QWidget", None)
    hbox_cls = getattr(qt_mod, "QHBoxLayout", None)
    if qwidget_cls is None or hbox_cls is None:
        return None
    holder = qwidget_cls()
    row_layout = hbox_cls(holder)
    if hasattr(row_layout, "setContentsMargins"):
        row_layout.setContentsMargins(0, 0, 0, 0)
    if hasattr(row_layout, "setSpacing"):
        row_layout.setSpacing(4)
    for w in widgets:
        if hasattr(row_layout, "addWidget"):
            row_layout.addWidget(w)
    if hasattr(holder, "setMaximumWidth"):
        holder.setMaximumWidth(_SIDE_PANEL_INNER_PX)
    return holder


def _qt_add_pair(layout: Any, qt_mod: Any, first: Any, second: Any) -> None:
    for w in (first, second):
        if w is not None and hasattr(w, "setMinimumWidth"):
            w.setMinimumWidth(0)
    holder = _qt_make_row_widget(qt_mod, (first, second))
    if holder is not None:
        layout.addRow(holder)
    else:
        layout.addRow(first)
        layout.addRow(second)


def _qt_add_coord_row(
    layout: Any,
    qt_mod: Any,
    title: str,
    *,
    placeholders: tuple[str, str, str] = ("X mm", "Y mm", "Z mm"),
    axis_labels: tuple[str, str, str] = ("X", "Y", "Z"),
    tooltip_suffix: str = "LPS, mm",
) -> tuple[Any, Any, Any]:
    edits = (
        _qt_make_text_input(qt_mod, placeholders[0]),
        _qt_make_text_input(qt_mod, placeholders[1]),
        _qt_make_text_input(qt_mod, placeholders[2]),
    )
    for edit, axis in zip(edits, axis_labels):
        _qt_set_tooltip(edit, f"{title} — {axis} ({tooltip_suffix})")
    holder = _qt_make_row_widget(qt_mod, edits)
    if holder is not None:
        layout.addRow(title, holder)
    else:
        for axis, edit in zip(axis_labels, edits):
            layout.addRow(f"{title} {axis}", edit)
    return edits


def _parse_coord_scalar(raw_text: str, field_label: str, axis: str) -> float:
    """Parse one finite LPS coordinate scalar without echoing invalid user text."""
    stripped = raw_text.strip()
    if not stripped:
        raise ClinicalMeasurementError(f"{field_label}: chưa có tọa độ {axis} — {_EMPTY_COORD_HINT_VI}")
    if "_" in stripped:
        raise ClinicalMeasurementError(f"{field_label}: tọa độ {axis} không phải số hợp lệ.")
    try:
        val = float(stripped)
    except ValueError:
        raise ClinicalMeasurementError(f"{field_label}: tọa độ {axis} không phải số hợp lệ.") from None
    if not math.isfinite(val):
        raise ClinicalMeasurementError(f"{field_label}: tọa độ {axis} phải là số hữu hạn.")
    return 0.0 if val == 0.0 else val


def _qt_make_text_input(qt_mod: Any, placeholder: str = "") -> Any:
    line_cls = getattr(qt_mod, "QLineEdit", None)
    if line_cls is not None:
        edit = line_cls()
        if placeholder and hasattr(edit, "setPlaceholderText"):
            edit.setPlaceholderText(placeholder)
        if hasattr(edit, "setMinimumWidth"):
            edit.setMinimumWidth(0)
        if hasattr(edit, "setMaximumWidth"):
            edit.setMaximumWidth(_SIDE_PANEL_INNER_PX)
        return edit
    edit = qt_mod.QPlainTextEdit()
    if placeholder and hasattr(edit, "setPlaceholderText"):
        edit.setPlaceholderText(placeholder)
    _qt_configure_wrapped_edit(edit, qt_mod, max_height=38)
    return edit


def _parse_polyline_text(raw_text: str) -> tuple[tuple[float, float, float], ...]:
    """Parse one ``x, y, z`` CBCT_LPS point per non-blank line without echoing invalid text."""
    points: list[tuple[float, float, float]] = []
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        if len(points) >= _MAX_POLYLINE_POINTS:
            raise ClinicalMeasurementError(
                f"polyline_lps: vượt quá giới hạn {_MAX_POLYLINE_POINTS} điểm"
            )
        tokens = [tok for tok in _POLYLINE_SPLIT_RE.split(stripped) if tok]
        if len(tokens) != 3:
            raise ClinicalMeasurementError(
                f"polyline_lps: dòng {line_no} phải có đúng 3 tọa độ x, y, z (LPS mm)"
            )
        coords: list[float] = []
        for tok in tokens:
            if "_" in tok:
                raise ClinicalMeasurementError(
                    f"polyline_lps: dòng {line_no} chứa giá trị không phải số"
                )
            try:
                val = float(tok)
            except ValueError:
                raise ClinicalMeasurementError(
                    f"polyline_lps: dòng {line_no} chứa giá trị không phải số"
                ) from None
            if not math.isfinite(val):
                raise ClinicalMeasurementError(
                    f"polyline_lps: dòng {line_no} phải là số hữu hạn"
                )
            coords.append(val)
        points.append((coords[0], coords[1], coords[2]))
    if len(points) < 2:
        raise ClinicalMeasurementError("polyline_lps: cần ít nhất 2 điểm (mỗi dòng x, y, z)")
    return tuple(points)


def format_clinical_measurement_line(item: ClinicalMeasurement) -> str:
    """Format a single ``ivn.clinical_measurements`` record in concise Vietnamese (F06-clean)."""
    mid = item.measurement_id or "nháp"
    if isinstance(item, LinearRulerMeasurement):
        base = f"[{mid}] Thước 3D · {item.label}: {item.distance_mm:.3f} mm"
        if item.vertical_mm is not None and item.horizontal_mm is not None:
            return f"{base} (dọc {item.vertical_mm:.3f}, ngang {item.horizontal_mm:.3f} mm)"
        return base
    if isinstance(item, AngleProtractorMeasurement):
        return (
            f"[{mid}] Góc atan2 · {item.label}: {item.angle_deg:.2f}° "
            f"(cạnh {item.leg_a_mm:.3f} / {item.leg_c_mm:.3f} mm)"
        )
    if isinstance(item, RidgeCrossSectionCaliper):
        d_txt = (
            f"{item.recommended_max_diameter_mm:.3f} mm"
            if item.recommended_max_diameter_mm is not None
            else "không đủ biên"
        )
        l_txt = (
            f"{item.recommended_max_length_mm:.3f} mm"
            if item.recommended_max_length_mm is not None
            else "không đủ cao"
        )
        return (
            f"[{mid}] Sống hàm (ESTIMATED) · {item.label}: "
            f"rộng {item.ridge_width_mm:.3f} mm, cao {item.vertical_height_mm:.3f} mm, "
            f"Ø max {d_txt}, L max {l_txt} · cần bác sĩ duyệt"
        )
    if isinstance(item, HazardDistanceProbe):
        band_vi = _SAFETY_BAND_VI.get(item.safety_band, item.safety_band)
        breach = " · XUYÊN VÙNG" if item.penetrates_hazard else ""
        return (
            f"[{mid}] Cảnh báo ({band_vi}{breach}) · {item.label}: "
            f"hở bề mặt {item.surface_clearance_mm:.3f} mm "
            f"(tâm {item.center_distance_mm:.3f}, R {item.hazard_radius_mm:.3f} mm)"
        )
    return f"[{mid}] Phép đo · {item.label}"


def format_measurement_summary(store: MeasurementAnnotationSet) -> str:
    """Format the full measurement annotation list for the wrap-safe summary widget."""
    if not store.items:
        return _EMPTY_MEASUREMENT_SUMMARY_VI
    return "\n".join(format_clinical_measurement_line(item) for item in store.items)


def _relative_gv_bar(value: float, gv_min: float, gv_max: float, width: int = 5) -> str:
    """Relative visual bar scaled strictly within the sampled uncalibrated GV span."""
    span = gv_max - gv_min
    if not np.isfinite(span) or span <= 1e-12:
        filled = max(1, width // 2)
    else:
        ratio = max(0.0, min(1.0, (value - gv_min) / span))
        filled = int(round(ratio * width))
    return ("█" * filled) + ("░" * (width - filled))


def format_concentric_gv_summary(profile: ConcentricGvProfile) -> str:
    """Vietnamese F06-compliant summary for the 11-depth x 3-layer uncalibrated GV profile."""
    return (
        f"{profile.unit_label} · {len(profile.depths_mm)} mức sâu × 3 lớp đồng tâm "
        f"(r=0, r={profile.mid_radius_mm:.2f} mm, r={profile.outer_radius_mm:.2f} mm) · "
        f"dải tương đối {profile.gv_min:.1f}..{profile.gv_max:.1f} GV · "
        "chỉ tham khảo hình thái, cần bác sĩ duyệt"
    )


def format_concentric_gv_rows(profile: ConcentricGvProfile) -> list[dict[str, str]]:
    """Format 11 depths x 3 concentric layers into F06-compliant Vietnamese table rows."""
    gv_min, gv_max = profile.gv_min, profile.gv_max
    rows: list[dict[str, str]] = []
    n_rows = len(profile.depths_mm)
    for idx, (depth, c_gv, m_gv, o_gv) in enumerate(
        zip(profile.depths_mm, profile.axis_gv, profile.mid_ring_gv, profile.outer_ring_gv)
    ):
        depth_str = f"{depth:.2f} (chóp)" if idx == n_rows - 1 else f"{depth:.2f}"
        bar_str = (
            f"T:{_relative_gv_bar(c_gv, gv_min, gv_max)} "
            f"G:{_relative_gv_bar(m_gv, gv_min, gv_max)} "
            f"V:{_relative_gv_bar(o_gv, gv_min, gv_max)}"
        )
        rows.append({
            "depth_mm": depth_str,
            "axis_gv": f"{c_gv:.1f}",
            "mid_ring_gv": f"{m_gv:.1f}",
            "outer_ring_gv": f"{o_gv:.1f}",
            "bar_vi": bar_str,
        })
    return rows


class ResliceMeasurePanel:
    def __init__(
        self, step: ResliceMeasureStep, actor_provider: Callable[[], str],
        on_saved: Callable[[], None] | None = None,
    ) -> None:
        import qt  # type: ignore

        self.step = step
        self._actor = actor_provider
        self._on_saved = on_saved
        self._views: list[tuple[Any, Any, Any, Any, str]] = []
        self._rulers: dict[str, Any] = {}
        self._ruler_tags: dict[str, list[Any]] = {}
        self._tool_markups: dict[str, Any] = {}
        self._tool_markup_tags: dict[str, list[Any]] = {}
        self._last_markup_pts: dict[str, tuple[tuple[float, float, float], ...]] = {}
        self._tools_body: Any = None
        self._tools_toggle_button: Any = None
        self._tools_collapsed_state = True
        self._measurement_set = MeasurementAnnotationSet()
        self._measure_item_ids: list[str] = []
        self._last_concentric_profile: ConcentricGvProfile | None = None
        self._preview_editor: Callable[[], Any] | None = None
        self._preview_transform = self._preview_tag = None
        self._mpr_key = self._profile_key = None
        self._rotation_handle = None
        self._rotation_handle_display = None
        self._rotation_handle_tags = []
        self._rotation_basis = None
        self._rotation_drag = None
        self._positioning_handle = False
        self._disposed = False
        self.widget = qt.QGroupBox("MPR implant và đo xương")
        layout = qt.QFormLayout(self.widget)
        _qt_configure_form_wrap(layout, qt)

        self.follow = qt.QCheckBox("Bám theo trục implant (gần–xa / ngoài–trong)")
        if hasattr(self.follow, "setToolTip") and callable(self.follow.setToolTip):
            self.follow.setToolTip("Bám theo implant (gần–xa, ngoài–trong, ngang trục)")
        self.follow.toggled.connect(self._follow_toggled)
        layout.addRow(self.follow)
        self.angle = qt.QDoubleSpinBox()
        self.angle.setRange(-180.0, 180.0)
        self.angle.setSuffix(" °")
        self.angle.valueChanged.connect(self._sync_mpr)
        layout.addRow("Góc xoay quanh trục", self.angle)
        slider_cls = getattr(qt, "QSlider", None)
        self.angle_slider = slider_cls(qt.Qt.Horizontal) if slider_cls is not None else None
        if self.angle_slider is not None:
            self.angle_slider.setRange(-1800, 1800)
            self.angle_slider.setTracking(False)
            self.angle_slider.valueChanged.connect(self._angle_slider_changed)
            layout.addRow("Điều chỉnh góc lát", self.angle_slider)
        self.rotation_handle_toggle = qt.QCheckBox("Tay nắm xoay lát BL/MD trên Red")
        self.rotation_handle_toggle.toggled.connect(self._sync_mpr)
        layout.addRow(self.rotation_handle_toggle)
        self.depth = qt.QDoubleSpinBox()
        self.depth.setSuffix(" mm")
        self.depth.setKeyboardTracking(False)
        self.depth.valueChanged.connect(self._sync_mpr)
        layout.addRow("Độ sâu lát ngang từ platform", self.depth)
        self.mpr_status = qt.QLabel()
        self.mpr_status.setWordWrap(True)
        layout.addRow(self.mpr_status)

        self._ruler_buttons: dict[str, Any] = {}
        self._ruler_labels = {}
        for key, (_, _, prompt) in _RULERS.items():
            button = qt.QPushButton(prompt)
            button.clicked.connect(lambda _checked=False, kind=key: self._place_ruler(kind))
            self._ruler_buttons[key] = button
            layout.addRow(button)
            label = self._ruler_labels[key] = qt.QLabel()
            label.setWordWrap(True)
            layout.addRow(label)
        clear = qt.QPushButton("Xóa điểm đo")
        clear.clicked.connect(self._clear_rulers)
        self.clear_button = clear
        layout.addRow(clear)

        self.profile_button = qt.QPushButton("Lấy mẫu GV dọc trục và quanh chóp implant")
        self.profile_button.clicked.connect(self._sample_profile)
        layout.addRow(self.profile_button)
        self.profile = qt.QPlainTextEdit()
        self.profile.setReadOnly(True)
        self.profile.setPlaceholderText(GRAY_VALUE_LABEL)
        if hasattr(qt, "Qt") and hasattr(qt.Qt, "ScrollBarAsNeeded") and hasattr(self.profile, "setVerticalScrollBarPolicy"):
            self.profile.setVerticalScrollBarPolicy(qt.Qt.ScrollBarAsNeeded)
        self.profile.setMinimumHeight(96)
        self.profile.setMaximumHeight(420)
        layout.addRow(self.profile)

        self.gv_profile_summary = qt.QLabel(_EMPTY_CONCENTRIC_SUMMARY_VI)
        self.gv_profile_summary.setTextFormat(qt.Qt.PlainText)
        self.gv_profile_summary.setWordWrap(True)
        layout.addRow(self.gv_profile_summary)
        self.gv_profile_table = qt.QTableWidget(0, len(GV_PROFILE_TABLE_HEADERS_VI))
        self.gv_profile_table.setHorizontalHeaderLabels(list(GV_PROFILE_TABLE_HEADERS_VI))
        self.gv_profile_table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.gv_profile_table.setSelectionMode(qt.QAbstractItemView.NoSelection)
        self.gv_profile_table.setAlternatingRowColors(True)
        v_header = self.gv_profile_table.verticalHeader()
        if v_header is not None:
            v_header.setVisible(False)
        self.gv_profile_table.setMinimumHeight(140)
        self.gv_profile_table.setMaximumHeight(230)
        layout.addRow(self.gv_profile_table)

        form = qt.QGroupBox("Chất lượng xương định tính")
        form_layout = qt.QFormLayout(form)
        _qt_configure_form_wrap(form_layout, qt)
        self._choices = {}
        for key, (title, options) in _OPTIONS.items():
            combo = self._choices[key] = qt.QComboBox()
            combo.addItem("Chọn đánh giá", None)
            for value, label in options.items():
                combo.addItem(label, value)
            form_layout.addRow(title, combo)
        self.notes = qt.QPlainTextEdit()
        self.notes.setMaximumHeight(80)
        form_layout.addRow("Ghi chú", self.notes)
        fixed = qt.QLabel("\n".join(FIXED_INDICATORS.values()))
        fixed.setWordWrap(True)
        form_layout.addRow(fixed)
        sign = qt.QPushButton("Ký và ghi đánh giá định tính")
        sign.clicked.connect(self._save_assessment)
        self.sign_button = sign
        form_layout.addRow(sign)
        self.assessment_status = qt.QLabel()
        self.assessment_status.setTextFormat(qt.Qt.PlainText)
        self.assessment_status.setWordWrap(True)
        form_layout.addRow(self.assessment_status)
        layout.addRow(form)
        self._build_3d_tools_section(qt, layout)
        self._refresh_measurement_views()
        self._set_controls_enabled(self._edit_block_reason() is None)

    def _tools_collapsed(self) -> bool:
        tg = getattr(self, "tools_group", None)
        if tg is not None and hasattr(tg, "collapsed"):
            return bool(getattr(tg, "collapsed"))
        return bool(getattr(self, "_tools_collapsed_state", True))

    def _set_tools_collapsed(self, collapsed: bool) -> None:
        flag = bool(collapsed)
        self._tools_collapsed_state = flag
        tg = getattr(self, "tools_group", None)
        if tg is not None and hasattr(tg, "collapsed"):
            tg.collapsed = flag
            return
        body = getattr(self, "_tools_body", None)
        if body is not None and hasattr(body, "setVisible"):
            body.setVisible(not flag)
        toggle = getattr(self, "_tools_toggle_button", None)
        if toggle is not None:
            _qt_set_checked(toggle, not flag)
            _qt_set_text(toggle, _TOOLS_TOGGLE_OPEN_VI if flag else _TOOLS_TOGGLE_CLOSE_VI)

    def _build_3d_tools_section(self, qt: Any, parent_layout: Any) -> None:
        ctk_cls = None
        try:
            import ctk  # type: ignore

            ctk_cls = getattr(ctk, "ctkCollapsibleButton", None)
        except ImportError:
            ctk_cls = None
        if ctk_cls is not None:
            tools_group = ctk_cls()
            tools_group.text = _TOOLS_TITLE_VI
            tools_group.collapsed = True
            self.tools_group = tools_group
            self._tools_body = None
            self._tools_toggle_button = None
            self._tools_collapsed_state = True
            tools_layout = qt.QFormLayout(tools_group)
            _qt_configure_form_wrap(tools_layout, qt)
        else:
            tools_group = qt.QGroupBox(_TOOLS_TITLE_VI)
            self.tools_group = tools_group
            qwidget_cls = getattr(qt, "QWidget", None)
            if qwidget_cls is not None:
                outer_layout = qt.QFormLayout(tools_group)
                _qt_configure_form_wrap(outer_layout, qt)
                toggle_btn = qt.QPushButton(_TOOLS_TOGGLE_OPEN_VI)
                if hasattr(toggle_btn, "setCheckable"):
                    toggle_btn.setCheckable(True)
                if hasattr(toggle_btn, "setMinimumWidth"):
                    toggle_btn.setMinimumWidth(0)
                toggle_btn.clicked.connect(lambda _c=False: self._set_tools_collapsed(not self._tools_collapsed()))
                tools_body = qwidget_cls()
                tools_layout = qt.QFormLayout(tools_body)
                _qt_configure_form_wrap(tools_layout, qt)
                outer_layout.addRow(toggle_btn)
                outer_layout.addRow(tools_body)
                self._tools_toggle_button = toggle_btn
                self._tools_body = tools_body
                self._set_tools_collapsed(True)
            else:
                self._tools_toggle_button = None
                self._tools_body = None
                self._tools_collapsed_state = True
                tools_layout = qt.QFormLayout(tools_group)
                _qt_configure_form_wrap(tools_layout, qt)

        banner = qt.QLabel(_EMPTY_TOOLS_BANNER_VI)
        _qt_configure_label(banner, qt)
        tools_layout.addRow(banner)
        self.tools_banner = banner

        self.measure_label_input = _qt_make_text_input(qt, "Nhãn đo (tùy chọn, không PHI)")
        tools_layout.addRow("Nhãn đo", self.measure_label_input)

        # (a) 3D Linear Ruler
        r_box = qt.QGroupBox("1. Thước đo 3D (mm)")
        r_lay = qt.QFormLayout(r_box)
        _qt_configure_form_wrap(r_lay, qt)
        self.ruler3d_p1 = _qt_add_coord_row(r_lay, qt, "P1 (X,Y,Z mm)")
        self.ruler3d_p2 = _qt_add_coord_row(r_lay, qt, "P2 (X,Y,Z mm)")
        self.ruler3d_button = qt.QPushButton("Đo thước 3D")
        self.ruler3d_button.clicked.connect(lambda _c=False: self.add_3d_ruler())
        self.ruler3d_pick_button = qt.QPushButton("Chấm 2 điểm 3D")
        self.ruler3d_pick_button.clicked.connect(lambda _c=False: self._place_tool_markup("ruler3d"))
        _qt_add_pair(r_lay, qt, self.ruler3d_button, self.ruler3d_pick_button)
        self.ruler3d_result = qt.QLabel("Chưa đo thước 3D.")
        _qt_configure_label(self.ruler3d_result, qt)
        r_lay.addRow(self.ruler3d_result)
        tools_layout.addRow(r_box)

        # (b) 3-point atan2 Angle Protractor
        a_box = qt.QGroupBox("2. Đo góc atan2 (độ)")
        a_lay = qt.QFormLayout(a_box)
        _qt_configure_form_wrap(a_lay, qt)
        self.angle3d_pa = _qt_add_coord_row(a_lay, qt, "A (X,Y,Z mm)")
        self.angle3d_vertex = _qt_add_coord_row(a_lay, qt, "Đỉnh B (mm)")
        self.angle3d_pc = _qt_add_coord_row(a_lay, qt, "C (X,Y,Z mm)")
        self.angle3d_button = qt.QPushButton("Đo góc atan2")
        self.angle3d_button.clicked.connect(lambda _c=False: self.add_3point_angle())
        self.angle3d_pick_button = qt.QPushButton("Chấm 3 điểm 3D")
        self.angle3d_pick_button.clicked.connect(lambda _c=False: self._place_tool_markup("angle3d"))
        _qt_add_pair(a_lay, qt, self.angle3d_button, self.angle3d_pick_button)
        self.angle3d_result = qt.QLabel("Chưa đo góc 3 điểm.")
        _qt_configure_label(self.angle3d_result, qt)
        a_lay.addRow(self.angle3d_result)
        tools_layout.addRow(a_box)

        # (c) Alveolar Ridge Caliper
        c_box = qt.QGroupBox("3. Đo bề rộng sống hàm (mm · ESTIMATED)")
        c_lay = qt.QFormLayout(c_box)
        _qt_configure_form_wrap(c_lay, qt)
        self.caliper_crest = _qt_add_coord_row(c_lay, qt, "Mào (X,Y,Z mm)")
        self.caliper_buccal = _qt_add_coord_row(c_lay, qt, "Ngoài (mm)")
        self.caliper_lingual = _qt_add_coord_row(c_lay, qt, "Trong (mm)")
        self.caliper_floor = _qt_add_coord_row(c_lay, qt, "Đáy/IAN (mm)")
        self.caliper_up = _qt_add_coord_row(
            c_lay,
            qt,
            "Trục lên",
            placeholders=("Ux", "Uy", "Uz"),
            axis_labels=("Ux", "Uy", "Uz"),
            tooltip_suffix="hướng đơn vị CBCT_LPS, ví dụ 0, 0, 1",
        )
        self.caliper_plate_spin = _qt_make_spin(
            qt,
            low=0.001,
            high=20.0,
            value=DEFAULT_MIN_BONE_PLATE_MM,
            decimals=3,
            step=0.1,
            suffix=" mm",
            tooltip="Ước lượng bản xương (socket_engagement_qc_ivn.json: 1.5 mm) · cần bác sĩ xác nhận",
        )
        c_lay.addRow("Bản xương tối thiểu", self.caliper_plate_spin)
        self.caliper_apical_spin = _qt_make_spin(
            qt,
            low=0.001,
            high=20.0,
            value=DEFAULT_APICAL_SAFETY_MARGIN_MM,
            decimals=3,
            step=0.1,
            suffix=" mm",
            tooltip="Biên an toàn chóp quan sát (CImplantValidator BSR: 2.0 mm) · cần bác sĩ xác nhận",
        )
        c_lay.addRow("An toàn chóp", self.caliper_apical_spin)
        self.caliper_button = qt.QPushButton("Đo sống hàm")
        self.caliper_button.clicked.connect(lambda _c=False: self.add_ridge_caliper())
        self.caliper_pick_button = qt.QPushButton("Chấm 4 mốc 3D")
        self.caliper_pick_button.clicked.connect(lambda _c=False: self._place_tool_markup("caliper"))
        _qt_add_pair(c_lay, qt, self.caliper_button, self.caliper_pick_button)
        self.caliper_result = qt.QLabel("Chưa đo sống hàm. Kết quả là ESTIMATED, cần bác sĩ duyệt.")
        _qt_configure_label(self.caliper_result, qt)
        c_lay.addRow(self.caliper_result)
        tools_layout.addRow(c_box)

        # (d) Hazard Proximity Probe (IAN / Sinus / Tooth)
        h_box = qt.QGroupBox("4. Cảnh báo khoảng cách (IAN / xoang / răng)")
        h_lay = qt.QFormLayout(h_box)
        _qt_configure_form_wrap(h_lay, qt)
        self.hazard_kind_combo = qt.QComboBox()
        _qt_configure_combo(self.hazard_kind_combo, qt)
        for code, label_vi in _HAZARD_KIND_OPTIONS:
            self.hazard_kind_combo.addItem(label_vi, code)
        h_lay.addRow("Cấu trúc", self.hazard_kind_combo)
        self.hazard_point = _qt_add_coord_row(h_lay, qt, "Điểm dò (mm)")
        self.hazard_from_pose_button = qt.QPushButton("Lấy chóp implant")
        self.hazard_from_pose_button.clicked.connect(lambda _c=False: self.fill_hazard_point_from_pose())
        h_lay.addRow(self.hazard_from_pose_button)
        self.hazard_curve_edit = qt.QPlainTextEdit()
        if hasattr(self.hazard_curve_edit, "setPlaceholderText"):
            self.hazard_curve_edit.setPlaceholderText("Mỗi dòng 1 điểm LPS (mm): x, y, z")
        _qt_configure_wrapped_edit(self.hazard_curve_edit, qt, max_height=76)
        h_lay.addRow("Đường cong", self.hazard_curve_edit)
        self.hazard_load_canal_button = qt.QPushButton("Nạp IAN đang vẽ")
        self.hazard_load_canal_button.clicked.connect(lambda _c=False: self.load_hazard_curve_from_canal())
        self.hazard_pick_curve_button = qt.QPushButton("Chấm đường cong")
        self.hazard_pick_curve_button.clicked.connect(
            lambda _c=False: self._place_tool_markup("hazard_curve")
        )
        _qt_add_pair(h_lay, qt, self.hazard_load_canal_button, self.hazard_pick_curve_button)
        self.hazard_radius_spin = _qt_make_spin(
            qt,
            low=0.0,
            high=_MAX_SPIN_RADIUS_MM,
            value=0.0,
            decimals=3,
            step=0.05,
            suffix=" mm",
            tooltip="Mặc định 0.0 (đường tâm). Ví dụ thủ công BSR (canal_bsr_observed.json): 1.25 mm · cần bác sĩ xác nhận",
        )
        h_lay.addRow("Bán kính vùng", self.hazard_radius_spin)
        self.hazard_margin_spin = _qt_make_spin(
            qt,
            low=0.001,
            high=_MAX_SPIN_RADIUS_MM,
            value=DEFAULT_SAFETY_MARGIN_MM,
            decimals=3,
            step=0.1,
            suffix=" mm",
            tooltip="Biên an toàn quan sát (CImplantValidator BSR: 2.0 mm) · cần bác sĩ xác nhận",
        )
        h_lay.addRow("Biên an toàn", self.hazard_margin_spin)
        self.hazard_button = qt.QPushButton("Kiểm khoảng cách")
        self.hazard_button.clicked.connect(lambda _c=False: self.add_hazard_probe())
        h_lay.addRow(self.hazard_button)
        self.hazard_result = qt.QLabel("Chưa kiểm khoảng cách tới cấu trúc nguy hiểm.")
        _qt_configure_label(self.hazard_result, qt)
        h_lay.addRow(self.hazard_result)
        tools_layout.addRow(h_box)

        # (e) Undo/Redo History + Summary List + Copy-Safe Non-PHI JSON Export
        u_box = qt.QGroupBox("5. Hoàn tác / Làm lại & Xuất JSON không PHI")
        u_lay = qt.QFormLayout(u_box)
        _qt_configure_form_wrap(u_lay, qt)
        self.history_status = qt.QLabel("Tổng: 0 mục · Hoàn tác: 0 · Làm lại: 0")
        _qt_configure_label(self.history_status, qt)
        u_lay.addRow(self.history_status)
        self.undo_measure_button = qt.QPushButton("Hoàn tác")
        self.undo_measure_button.clicked.connect(lambda _c=False: self.undo_measurement())
        self.redo_measure_button = qt.QPushButton("Làm lại")
        self.redo_measure_button.clicked.connect(lambda _c=False: self.redo_measurement())
        _qt_add_pair(u_lay, qt, self.undo_measure_button, self.redo_measure_button)

        self.measure_summary_view = qt.QPlainTextEdit()
        self.measure_summary_view.setReadOnly(True)
        _qt_configure_wrapped_edit(self.measure_summary_view, qt, max_height=140)
        u_lay.addRow(self.measure_summary_view)

        self.measure_item_combo = qt.QComboBox()
        _qt_configure_combo(self.measure_item_combo, qt)
        u_lay.addRow("Mục đang chọn", self.measure_item_combo)
        self.measure_rename_input = _qt_make_text_input(qt, "Nhãn mới (không PHI)")
        u_lay.addRow("Nhãn mới", self.measure_rename_input)
        self.rename_measure_button = qt.QPushButton("Đổi nhãn")
        self.rename_measure_button.clicked.connect(lambda _c=False: self.rename_selected_measurement())
        self.remove_measure_button = qt.QPushButton("Xóa mục")
        self.remove_measure_button.clicked.connect(lambda _c=False: self.remove_selected_measurement())
        _qt_add_pair(u_lay, qt, self.rename_measure_button, self.remove_measure_button)
        self.clear_measure_button = qt.QPushButton("Xóa tất cả phép đo")
        self.clear_measure_button.clicked.connect(lambda _c=False: self.clear_measurements())
        u_lay.addRow(self.clear_measure_button)

        self.export_json_button = qt.QPushButton("Xuất JSON không PHI")
        self.export_json_button.clicked.connect(lambda _c=False: self.export_measurements_json())
        u_lay.addRow(self.export_json_button)
        self.measure_json_view = qt.QPlainTextEdit()
        self.measure_json_view.setReadOnly(True)
        if hasattr(self.measure_json_view, "setPlaceholderText"):
            self.measure_json_view.setPlaceholderText("JSON dibix.measurements.v1 (không PHI)")
        _qt_configure_wrapped_edit(self.measure_json_view, qt, max_height=120)
        u_lay.addRow(self.measure_json_view)

        self.tools_status = qt.QLabel("")
        _qt_configure_label(self.tools_status, qt)
        u_lay.addRow(self.tools_status)
        tools_layout.addRow(u_box)

        parent_layout.addRow(tools_group)

    def _edit_block_reason(self) -> str | None:
        step = getattr(self, "step", None)
        sess = getattr(step, "session", None)
        if sess is None:
            return "BLOCKED: Thiếu phiên làm việc hợp lệ cho Bước 5."
        layers = getattr(sess, "layers", None)
        if getattr(layers, "mode", None) != "clinician":
            return "BLOCKED: Chế độ Tư vấn chỉ đọc — không chỉnh sửa hoặc ký Bước 5."
        gate = getattr(sess, "gate", None)
        if getattr(gate, "is_intake_blocked", None) is not False:
            return "BLOCKED: Hồ sơ đang bị khóa QC đầu vào — không chỉnh sửa hoặc ký Bước 5."
        step_avail = getattr(sess, "step_available", None)
        if callable(step_avail) and step_avail(5) is not True:
            return "BLOCKED: Bước 5 chưa mở khóa — cần duyệt các bước trước."
        actor_fn = getattr(self, "_actor", None)
        actor = actor_fn() if callable(actor_fn) else None
        if is_ai_actor(actor):
            return "BLOCKED: AI/agent hoặc người dùng chưa định danh không được thao tác Bước 5."
        return None

    def _ensure_measurement_store(self) -> MeasurementAnnotationSet:
        store = getattr(self, "_measurement_set", None)
        if store is None:
            store = MeasurementAnnotationSet()
            self._measurement_set = store
        return store

    def _set_controls_enabled(self, enabled: bool) -> None:
        controls = [
            getattr(self, "follow", None),
            getattr(self, "angle", None),
            getattr(self, "angle_slider", None),
            getattr(self, "rotation_handle_toggle", None),
            getattr(self, "depth", None),
            *getattr(self, "_ruler_buttons", {}).values(),
            getattr(self, "clear_button", None),
            getattr(self, "profile_button", None),
            *getattr(self, "_choices", {}).values(),
            getattr(self, "notes", None),
            getattr(self, "sign_button", None),
            getattr(self, "measure_label_input", None),
            *getattr(self, "ruler3d_p1", ()),
            *getattr(self, "ruler3d_p2", ()),
            getattr(self, "ruler3d_button", None),
            getattr(self, "ruler3d_pick_button", None),
            *getattr(self, "angle3d_pa", ()),
            *getattr(self, "angle3d_vertex", ()),
            *getattr(self, "angle3d_pc", ()),
            getattr(self, "angle3d_button", None),
            getattr(self, "angle3d_pick_button", None),
            *getattr(self, "caliper_crest", ()),
            *getattr(self, "caliper_buccal", ()),
            *getattr(self, "caliper_lingual", ()),
            *getattr(self, "caliper_floor", ()),
            *getattr(self, "caliper_up", ()),
            getattr(self, "caliper_plate_spin", None),
            getattr(self, "caliper_apical_spin", None),
            getattr(self, "caliper_button", None),
            getattr(self, "caliper_pick_button", None),
            getattr(self, "hazard_kind_combo", None),
            *getattr(self, "hazard_point", ()),
            getattr(self, "hazard_from_pose_button", None),
            getattr(self, "hazard_curve_edit", None),
            getattr(self, "hazard_load_canal_button", None),
            getattr(self, "hazard_pick_curve_button", None),
            getattr(self, "hazard_radius_spin", None),
            getattr(self, "hazard_margin_spin", None),
            getattr(self, "hazard_button", None),
            getattr(self, "measure_item_combo", None),
            getattr(self, "measure_rename_input", None),
        ]
        for ctrl in controls:
            _qt_set_enabled(ctrl, enabled)
        if not enabled:
            self._drop_rotation_handle()
        store = self._ensure_measurement_store()
        has_items = len(store.items) > 0
        _qt_set_enabled(getattr(self, "undo_measure_button", None), enabled and store.can_undo)
        _qt_set_enabled(getattr(self, "redo_measure_button", None), enabled and store.can_redo)
        _qt_set_enabled(getattr(self, "rename_measure_button", None), enabled and has_items)
        _qt_set_enabled(getattr(self, "remove_measure_button", None), enabled and has_items)
        _qt_set_enabled(getattr(self, "clear_measure_button", None), enabled and has_items)
        _qt_set_enabled(getattr(self, "export_json_button", None), enabled and has_items)

    def refresh(self) -> None:
        if self.step.sync_case():
            _qt_set_checked(self.follow, False)
            self._restore_views(reset_standard=True)
            self._drop_rulers_internal()
            self._drop_tool_markups_internal()
            self._reset_measurements_internal()
            self.angle.setValue(0.0)
            self.depth.setValue(0.0)
            for combo in self._choices.values():
                combo.setCurrentIndex(0)
            self.notes.clear()
            self.assessment_status.clear()
            self.mpr_status.clear()
            self._clear_concentric_profile()
        editable = self._edit_block_reason() is None
        if not editable and _qt_read_checked(getattr(self, "follow", None)):
            _qt_set_checked(self.follow, False)
            self._restore_views()
            self.mpr_status.clear()
        self._refresh_measurement_views()
        self._set_controls_enabled(editable)
        self.step.bind_editor(self._on_implant_changed)
        editor = self._preview_editor() if self._preview_editor else None
        self._bind_preview(getattr(getattr(editor, "scene", None), "transform_node", None))
        self._on_implant_changed()

    def _bind_preview(self, transform: Any) -> None:
        # The demo editor is intentionally never stored in session.plan_edit.
        if transform is self._preview_transform:
            return
        if self._preview_transform is not None:
            self._preview_transform.RemoveObserver(self._preview_tag)
        self._preview_transform, self._preview_tag = transform, None
        self._mpr_key = None  # the editor may have recentered the views
        if transform is not None:
            self._preview_tag = transform.AddObserver(
                transform.TransformModifiedEvent, lambda *_: self._on_implant_changed(), -1.0)

    def _on_implant_changed(self) -> None:
        try:
            pose = self.step.pose()
            key = (tuple(pose.platform_lps), tuple(pose.axis_lps), pose.length_mm,
                   pose.diameter_mm, self.step.volume_node)
        except _GEOMETRY_ERRORS:
            key = None
        if key != self._profile_key:
            self.profile.clear()
            self._autofit_profile_height("")
            self._clear_concentric_profile()
            self._profile_key = key
        self._sync_mpr()

    def _angle_slider_changed(self, value: int) -> None:
        if self._disposed or self.angle_slider is None or self._edit_block_reason() is not None:
            return
        self.angle.blockSignals(True)
        try:
            self.angle.setValue(float(value) / 10.0)
        finally:
            self.angle.blockSignals(False)
        self._sync_mpr()

    def _follow_toggled(self, checked: bool) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            if checked:
                _qt_set_checked(getattr(self, "follow", None), False)
            mpr_status = getattr(self, "mpr_status", None)
            if mpr_status is not None and hasattr(mpr_status, "setText"):
                mpr_status.setText(reason)
            return
        if checked:
            self._sync_mpr()
        else:
            self._restore_views()
            self.mpr_status.clear()

    @staticmethod
    def _slice_widgets() -> dict[str, Any]:
        import slicer  # type: ignore

        manager = slicer.app.layoutManager()
        names = set(manager.sliceViewNames()) if manager is not None else set()
        if not set(_VIEW_NAMES.values()).issubset(names):
            raise ResliceMeasureError("Chọn bố cục có ba lát cắt Red, Yellow và Green")
        widgets = {key: manager.sliceWidget(name) for key, name in _VIEW_NAMES.items()}
        if any(widget is None for widget in widgets.values()):
            raise ResliceMeasureError("Chọn bố cục có ba lát cắt Red, Yellow và Green")
        return widgets

    def _sync_mpr(self, *_args: Any) -> None:
        if getattr(self, "_disposed", False):
            return
        angle_val = _qt_read_value(self.angle, 0.0)
        slider = getattr(self, "angle_slider", None)
        if slider is not None and math.isfinite(angle_val):
            slider.blockSignals(True)
            try:
                slider.setValue(round(wrap_signed_angle_deg(angle_val) * 10.0))
            finally:
                slider.blockSignals(False)
        if not _qt_read_checked(self.follow) or self._edit_block_reason() is not None:
            self._drop_rotation_handle()
            return
        try:
            angle_val = wrap_signed_angle_deg(angle_val)
            pose = self.step.pose()
            self.depth.blockSignals(True)
            try:
                self.depth.setRange(0.0, pose.length_mm)
            finally:
                self.depth.blockSignals(False)
            bl, warning = self.step.bl_direction()
            widgets = self._slice_widgets()
            nodes = {key: widget.mrmlSliceNode() for key, widget in widgets.items()}
            volume = self.step.volume_node
            depth_val = _qt_read_value(self.depth, 0.0)
            handle_enabled = _qt_read_checked(getattr(self, "rotation_handle_toggle", None))
            key = (tuple(pose.platform_lps), tuple(pose.axis_lps), tuple(bl) if bl is not None else None,
                   angle_val, depth_val, volume, tuple(nodes.values()), handle_enabled)
            handle = getattr(self, "_rotation_handle", None)
            if key == self._mpr_key and (
                not handle_enabled or (handle is not None and handle.GetScene() is not None)
            ):
                return
            planes = implant_mpr(pose.platform_lps, pose.axis_lps, bl,
                                 angle_deg=angle_val, depth_mm=depth_val)
            if not self._views or tuple(row[0] for row in self._views) != tuple(nodes.values()):
                self._restore_views()
                self._capture_views(widgets)
            if handle_enabled:
                # BP!140ed3f00/140ed45e0: project rotation in a fixed plane.
                # Keep Red in its unrotated implant frame while the line is enabled
                # so the cursor and the displayed handle share one stable projector.
                reference = implant_mpr(pose.platform_lps, pose.axis_lps, bl, depth_mm=depth_val)
                planes = replace(planes, Slice_AxialImplant=reference.Slice_AxialImplant)
            else:
                self._drop_rotation_handle()
            self.step.apply_mpr(planes, nodes)
            for _, _, composite, _, volume_id in self._views:
                if composite.GetBackgroundVolumeID() != volume_id:
                    composite.SetBackgroundVolumeID(volume_id)
            self._mpr_key = key
            if handle_enabled:
                self._position_rotation_handle(nodes["cross_axial"], planes.frame, reference.frame)
            self.mpr_status.setText(_humanize_mpr_warning(warning or planes.frame.warning or ""))
        except _GEOMETRY_ERRORS as exc:
            self._restore_views()
            self.mpr_status.setText(_humanize_mpr_warning(str(exc)))

    def _position_rotation_handle(self, red_node: Any, frame: Any, basis: Any) -> None:
        """BP!140e16cd0: place symmetric endpoints about the fixed axial centre."""
        import slicer  # type: ignore

        node = self._rotation_handle
        if node is None or node.GetScene() is None:
            self._drop_rotation_handle()
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "Xoay lát BL/MD")
            self._rotation_handle = node
            node.SetSaveWithScene(False)
            node.CreateDefaultDisplayNodes()
            display = node.GetDisplayNode()
            self._rotation_handle_display = display
            display.SetSaveWithScene(False)
            display.AddViewNodeID(red_node.GetID())
            display.SetPointLabelsVisibility(False)
            display.SetPropertiesLabelVisibility(False)
            display.SetHandlesInteractive(False)
        self._rotation_basis = basis
        half_length = 0.25 * min(red_node.GetFieldOfView()[:2])
        if not math.isfinite(half_length) or half_length <= 0:
            raise ResliceMeasureError("Kích thước lát ngang không hợp lệ")
        center = np.asarray(frame.center_lps)
        offset = half_length * np.asarray(frame.u_bl_lps)
        points = lps_to_ras_points([center - offset, center + offset])
        self._positioning_handle = True
        try:
            if node.GetNumberOfControlPoints() != 2:
                node.SetFixedNumberOfControlPoints(False)
                node.RemoveAllControlPoints()
                for point in points:
                    node.AddControlPointWorld(point.tolist())
                node.SetFixedNumberOfControlPoints(True)
            else:
                for index, point in enumerate(points):
                    node.SetNthControlPointPositionWorld(index, *point)
        finally:
            self._positioning_handle = False
        if not self._rotation_handle_tags:
            for event, callback in (
                (node.PointStartInteractionEvent, self._start_rotation_drag),
                (node.PointModifiedEvent, self._update_rotation_drag),
                (node.PointEndInteractionEvent, self._end_rotation_drag),
            ):
                self._rotation_handle_tags.append(node.AddObserver(event, callback))

    def _rotation_point_angle(self, index: int) -> float:
        if self._rotation_handle.GetNumberOfDefinedControlPoints() != 2:
            raise ResliceMeasureError("Cần hai đầu tay nắm xoay lát ngang")
        point = [0.0, 0.0, 0.0]
        self._rotation_handle.GetNthControlPointPositionWorld(index, point)
        basis = self._rotation_basis
        direction = ras_to_lps_points(point)[0] - np.asarray(basis.center_lps)
        u = float(direction @ np.asarray(basis.u_bl_lps))
        v = float(direction @ np.asarray(basis.v_md_lps))
        if not np.isfinite([u, v]).all() or math.hypot(u, v) < 1e-9:
            raise ResliceMeasureError("Tay nắm phải khác tâm lát ngang")
        return math.degrees(math.atan2(v, u))

    def _start_rotation_drag(self, *_args: Any) -> None:
        self._rotation_drag = None
        if self._disposed or self._edit_block_reason() is not None:
            self._restore_views()
            return
        try:
            index = self._rotation_handle.GetDisplayNode().GetActiveControlPoint()
            if index in (0, 1):
                delta = wrap_signed_angle_deg(_qt_read_value(self.angle)) - self._rotation_point_angle(index)
                self._rotation_drag = (index, delta)
        except _GEOMETRY_ERRORS as exc:
            self.mpr_status.setText(str(exc))

    def _update_rotation_drag(self, *_args: Any) -> None:
        if self._positioning_handle or self._rotation_drag is None:
            return
        if self._disposed or self._edit_block_reason() is not None:
            self._restore_views()
            return
        index, delta = self._rotation_drag
        try:
            angle = mpr_angle_from_handle_deg(self._rotation_point_angle(index), delta)
        except _GEOMETRY_ERRORS as exc:
            self.mpr_status.setText(str(exc))
            return
        self.angle.blockSignals(True)
        try:
            self.angle.setValue(angle)
        finally:
            self.angle.blockSignals(False)
        self._mpr_key = None
        self._sync_mpr()

    def _end_rotation_drag(self, *_args: Any) -> None:
        self._rotation_drag = None
        self._mpr_key = None
        self._sync_mpr()

    def _drop_rotation_handle(self) -> None:
        node = getattr(self, "_rotation_handle", None)
        display = getattr(self, "_rotation_handle_display", None)
        self._rotation_handle = None
        self._rotation_handle_display = None
        self._rotation_drag = None
        self._rotation_basis = None
        if node is not None:
            for tag in self._rotation_handle_tags:
                node.RemoveObserver(tag)
            self._rotation_handle_tags.clear()
            scene = node.GetScene()
            if scene is not None:
                scene.RemoveNode(node)
        if display is not None and display.GetScene() is not None:
            display.GetScene().RemoveNode(display)

    def _capture_views(self, widgets: dict[str, Any]) -> None:
        import vtk  # type: ignore

        volume = self.step.volume_node
        if volume is None:
            raise ResliceMeasureError("Chưa có volume CBCT hợp lệ")
        for widget in widgets.values():
            node, composite = widget.mrmlSliceNode(), widget.mrmlSliceCompositeNode()
            old = vtk.vtkMatrix4x4()
            old.DeepCopy(node.GetSliceToRAS())
            self._views.append((node, old, composite, composite.GetBackgroundVolumeID(), volume.GetID()))

    def _restore_views(self, *, reset_standard: bool = False) -> None:
        self._drop_rotation_handle()
        if reset_standard:
            # Case switch/reopen: discard stale oblique SliceToRAS and restore Axial/Coronal/Sagittal.
            if self._views:
                self.step.session.last_reslice = None
            self._views.clear()
            self._mpr_key = None
            reset_slice_orientations_to_standard()
            return
        for node, matrix, composite, background, volume_id in self._views:
            if composite.GetBackgroundVolumeID() == volume_id:
                node.GetSliceToRAS().DeepCopy(matrix)
                node.UpdateMatrices()
                composite.SetBackgroundVolumeID(background)
        if self._views:
            self.step.session.last_reslice = None
        self._views.clear()
        self._mpr_key = None

    def _place_ruler(self, kind: str) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            label = getattr(self, "_ruler_labels", {}).get(kind)
            if label is not None and hasattr(label, "setText"):
                label.setText(reason)
            return

        import slicer  # type: ignore

        label = self._ruler_labels[kind]
        cls, count, prompt = _RULERS[kind]
        try:
            volume_affine_lps(self.step.volume_node)
        except _GEOMETRY_ERRORS as exc:
            label.setText(str(exc))
            return
        node = self._rulers.get(kind)
        if node is None or node.GetScene() is None:
            node = slicer.mrmlScene.AddNewNodeByClass(cls, "ImplantVN " + prompt)
            self._rulers[kind] = node
            node.CreateDefaultDisplayNodes()
            # Slicer 5.8 lines have two fixed endpoints and no point-count setters.
            if kind != "distance":
                node.SetMaximumNumberOfControlPoints(count)
                node.SetRequiredNumberOfControlPoints(count)
            node.SetControlPointLabelFormat("%d")
            ruler_tags = getattr(self, "_ruler_tags", None)
            if ruler_tags is None:
                ruler_tags = {}
                self._ruler_tags = ruler_tags
            tags = ruler_tags.setdefault(kind, [])
            for event in (node.PointModifiedEvent, node.PointPositionDefinedEvent, node.PointPositionUndefinedEvent):
                tags.append(node.AddObserver(event, lambda *_, ruler=kind: self._read_ruler(ruler)))
        node.RemoveAllControlPoints()
        node.SetLastUsedControlPointNumber(0)
        self._ensure_last_markup_pts().pop(f"legacy_{kind}", None)
        markups = slicer.modules.markups.logic()
        markups.SetActiveList(node)
        label.setText(prompt if markups.StartPlaceMode(True) else "Không mở được chế độ đặt điểm đo")

    def _read_ruler(self, kind: str) -> None:
        import slicer  # type: ignore

        node = self._rulers[kind]
        _, count, prompt = _RULERS[kind]
        if node.GetNumberOfDefinedControlPoints() != count:
            self._ruler_labels[kind].setText(prompt)
            return
        self._stop_placing_ruler(slicer, node)
        try:
            volume = self.step.volume_node
            affine = volume_affine_lps(volume)
            points = defined_markup_points_lps(node, count)
            if kind == "gray":
                reading = sample_raw_intensity(
                    slicer.util.arrayFromVolume(volume), affine, points[0], (0, 0, 1), (0,),
                )
                text = f"{reading.raw_intensity[0]:g} {GRAY_VALUE_LABEL}"
            elif kind == "distance":
                text = f"Khoảng cách thẳng giữa hai điểm đã chọn · {measure_distance_mm(*points):.3f} mm"
                if self._edit_block_reason() is None and len(points) == 2:
                    pts_key = tuple((float(p[0]), float(p[1]), float(p[2])) for p in points)
                    last_map = self._ensure_last_markup_pts()
                    if last_map.get("legacy_distance") != pts_key:
                        try:
                            record = measure_3d_distance(pts_key[0], pts_key[1], label="Thước 2 điểm")
                            self._ensure_measurement_store().add(record)
                            last_map["legacy_distance"] = pts_key
                            self._refresh_measurement_views(clear_json=True)
                            self._set_controls_enabled(True)
                        except ClinicalMeasurementError as exc:
                            _qt_set_text(getattr(self, "tools_status", None), str(exc))
            else:
                text = f"{measure_angle_deg(*points):.2f} °"
        except _GEOMETRY_ERRORS as exc:
            text = str(exc)
        self._ruler_labels[kind].setText(text)

    @staticmethod
    def _stop_placing_ruler(slicer: Any, node: Any) -> None:
        app_logic = slicer.app.applicationLogic()
        if app_logic.GetSelectionNode().GetActivePlaceNodeID() == node.GetID():
            app_logic.GetInteractionNode().SwitchToViewTransformMode()

    def _drop_rulers_internal(self) -> None:
        ruler_tags = getattr(self, "_ruler_tags", None)
        rulers = getattr(self, "_rulers", None)
        if rulers:
            import slicer  # type: ignore

            for kind, node in rulers.items():
                if ruler_tags and kind in ruler_tags:
                    for tag in ruler_tags[kind]:
                        if tag is not None and hasattr(node, "RemoveObserver"):
                            node.RemoveObserver(tag)
                scene = node.GetScene()
                if scene is not None:
                    self._stop_placing_ruler(slicer, node)
                    scene.RemoveNode(node)
            rulers.clear()
        if ruler_tags is not None:
            ruler_tags.clear()
        self._ensure_last_markup_pts().pop("legacy_distance", None)
        for label in getattr(self, "_ruler_labels", {}).values():
            if label is not None and hasattr(label, "clear"):
                label.clear()

    def _clear_rulers(self, *_args: Any) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            for label in getattr(self, "_ruler_labels", {}).values():
                if label is not None and hasattr(label, "setText"):
                    label.setText(reason)
            return
        self._drop_rulers_internal()

    def _autofit_profile_height(self, text: str) -> None:
        profile = getattr(self, "profile", None)
        if profile is None:
            return
        clean = str(text or "")
        doc_lines = 0
        if clean:
            for para in clean.splitlines():
                doc_lines += max(1, (len(para) + 41) // 42)
        else:
            doc_lines = 3
        doc_fn = getattr(profile, "document", None)
        if callable(doc_fn):
            try:
                doc = doc_fn()
                bc = doc.blockCount() if doc is not None and callable(getattr(doc, "blockCount", None)) else 0
                if bc > 0 and clean:
                    doc_lines = max(doc_lines, int(bc))
            except (AttributeError, RuntimeError, TypeError, ValueError):
                _LOGGER.debug("ResliceMeasurePanel: profile document sizing skipped")
        target_h = min(420, max(96, doc_lines * 18 + 20))
        if hasattr(profile, "setMinimumHeight") and callable(profile.setMinimumHeight):
            profile.setMinimumHeight(target_h)
        if hasattr(profile, "setMaximumHeight") and callable(profile.setMaximumHeight):
            profile.setMaximumHeight(420)
        if hasattr(profile, "updateGeometry") and callable(profile.updateGeometry):
            profile.updateGeometry()

    def _clear_concentric_profile(self, message: str = "") -> None:
        self._last_concentric_profile = None
        table = getattr(self, "gv_profile_table", None)
        if table is not None:
            table.setRowCount(0)
        summary = getattr(self, "gv_profile_summary", None)
        if summary is not None:
            summary.setText(message or _EMPTY_CONCENTRIC_SUMMARY_VI)

    def _render_concentric_profile(self, profile: ConcentricGvProfile) -> None:
        self._last_concentric_profile = profile
        summary = getattr(self, "gv_profile_summary", None)
        if summary is not None:
            summary.setText(format_concentric_gv_summary(profile))
        table = getattr(self, "gv_profile_table", None)
        if table is None:
            return
        import qt  # type: ignore

        rows = format_concentric_gv_rows(profile)
        table.setRowCount(len(rows))
        keys = ("depth_mm", "axis_gv", "mid_ring_gv", "outer_ring_gv", "bar_vi")
        for r_idx, row in enumerate(rows):
            for c_idx, key in enumerate(keys):
                table.setItem(r_idx, c_idx, qt.QTableWidgetItem(row[key]))

    def _sample_profile(self, *_args: Any) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            prof = getattr(self, "profile", None)
            if prof is not None and hasattr(prof, "setPlainText"):
                prof.setPlainText(reason)
            self._clear_concentric_profile(f"{UNCALIBRATED_GV_UNIT} · {reason}")
            return

        import slicer  # type: ignore

        try:
            pose = self.step.pose()
            volume = self.step.volume_node
            affine = volume_affine_lps(volume)
            data = slicer.util.arrayFromVolume(volume)
            frame = build_implant_frame(pose.platform_lps, pose.axis_lps)
            report = implant_gray_profile(
                frame.T_lps, pose.length_mm, pose.diameter_mm,
                lambda start, axis, depths: sample_raw_intensity(
                    data, affine, start, axis, depths,
                ).raw_intensity,
            )
            lines = [GRAY_VALUE_LABEL, RAW_INTENSITY_LABEL,
                     f"Độ sâu (mm) | Trục (GV) | TB 4 điểm vòng r = {report.ring_radius_mm:.2f} mm (GV)"]
            for depth, center, ring in zip(report.depths_mm, report.axis_gv, report.ring_mean_gv):
                lines.append(f"{depth:.2f} | {center:g} | {ring:g}")
            lines[-1] += "  (chóp)"
            joined_profile = "\n".join(lines)
            self.profile.setPlainText(joined_profile)
            self._autofit_profile_height(joined_profile)
            if hasattr(self.profile, "updateGeometry") and callable(self.profile.updateGeometry):
                self.profile.updateGeometry()
        except ResliceMeasureError as exc:
            message = str(exc)
            if self._profile_key is None:
                message += ". Đặt trục implant ở Bước 7 rồi quay lại lấy mẫu."
            self.profile.setPlainText(message)
            self._autofit_profile_height(message)
            self._clear_concentric_profile(f"{UNCALIBRATED_GV_UNIT} · {message}")
            self._reveal_profile_readout()
            return
        except (*_GEOMETRY_ERRORS, BoneQualityError) as exc:
            exc_msg = str(exc)
            self.profile.setPlainText(exc_msg)
            self._autofit_profile_height(exc_msg)
            self._clear_concentric_profile(f"{UNCALIBRATED_GV_UNIT} · {exc}")
            self._reveal_profile_readout()
            return

        try:
            concentric = implant_concentric_gv_profile(
                data, affine, frame.T_lps, pose.length_mm, pose.diameter_mm,
            )
        except (*_GEOMETRY_ERRORS, BoneQualityError) as exc:
            self._clear_concentric_profile(f"{UNCALIBRATED_GV_UNIT} · Chưa lấy mẫu đủ 3 lớp: {exc}")
            self._reveal_profile_readout()
            return
        self._render_concentric_profile(concentric)
        self._reveal_profile_readout()

    def _reveal_profile_readout(self) -> None:
        profile_widget = getattr(self, "profile", None)
        if profile_widget is None:
            return
        try:
            import qt  # type: ignore
        except ImportError:
            return
        table = getattr(self, "gv_profile_table", None)
        row_cnt_fn = getattr(table, "rowCount", 0) if table is not None else 0
        has_rows = False
        try:
            has_rows = int(row_cnt_fn() if callable(row_cnt_fn) else row_cnt_fn) > 0
        except (TypeError, ValueError):
            has_rows = False
        _reveal_gv_profile_in_scroll_areas(
            qt,
            profile_widget,
            bottom_widget=table if has_rows else None,
            extra_bottom_px=12,
            guard=lambda: not bool(getattr(self, "_disposed", False)),
        )

    def _save_assessment(self, *_args: Any) -> None:
        reason = self._edit_block_reason()
        if reason is not None:
            st = getattr(self, "assessment_status", None)
            if st is not None and hasattr(st, "setText"):
                st.setText(reason)
            return
        payload = {key: _qt_combo_data(combo, None) for key, combo in self._choices.items()}
        payload["notes"] = _qt_read_text(self.notes)
        try:
            signed = self.step.save_assessment(payload, actor=self._actor())
        except (BoneQualityError, WorkflowGateError, ResliceMeasureError) as exc:
            self.assessment_status.setText(str(exc))
            return
        self.assessment_status.setText(f"Đã ký bởi {signed.assessment.assessor}. Cần bác sĩ xác nhận.")
        if self._on_saved is not None:
            self._on_saved()

    def _ensure_last_markup_pts(self) -> dict[str, tuple[tuple[float, float, float], ...]]:
        last_map = getattr(self, "_last_markup_pts", None)
        if last_map is None:
            last_map = {}
            self._last_markup_pts = last_map
        return last_map

    def _reset_measurements_internal(self) -> None:
        self._measurement_set = MeasurementAnnotationSet()
        self._measure_item_ids = []
        self._ensure_last_markup_pts().clear()
        for attr in _TOOL_COORD_ATTRS:
            self._clear_point_inputs(getattr(self, attr, None))
        _qt_set_value(getattr(self, "caliper_plate_spin", None), DEFAULT_MIN_BONE_PLATE_MM)
        _qt_set_value(getattr(self, "caliper_apical_spin", None), DEFAULT_APICAL_SAFETY_MARGIN_MM)
        _qt_set_value(getattr(self, "hazard_radius_spin", None), 0.0)
        _qt_set_value(getattr(self, "hazard_margin_spin", None), DEFAULT_SAFETY_MARGIN_MM)
        kind_combo = getattr(self, "hazard_kind_combo", None)
        if kind_combo is not None and hasattr(kind_combo, "setCurrentIndex"):
            kind_combo.setCurrentIndex(0)
        for attr, default_txt in (
            ("ruler3d_result", "Chưa đo thước 3D."),
            ("angle3d_result", "Chưa đo góc 3 điểm."),
            ("caliper_result", "Chưa đo sống hàm. Kết quả là ESTIMATED, cần bác sĩ duyệt."),
            ("hazard_result", "Chưa kiểm khoảng cách tới cấu trúc nguy hiểm."),
            ("tools_status", ""),
        ):
            _qt_set_text(getattr(self, attr, None), default_txt)
        for attr in ("measure_label_input", "measure_rename_input", "hazard_curve_edit", "measure_json_view"):
            _qt_clear_widget(getattr(self, attr, None))
        self._set_tools_collapsed(True)
        self._refresh_measurement_views(clear_json=True)

    def _drop_tool_markups_internal(self) -> None:
        tags_map = getattr(self, "_tool_markup_tags", None)
        nodes_map = getattr(self, "_tool_markups", None)
        if nodes_map:
            import slicer  # type: ignore

            for key, node in nodes_map.items():
                if tags_map and key in tags_map:
                    for tag in tags_map[key]:
                        if tag is not None and hasattr(node, "RemoveObserver"):
                            node.RemoveObserver(tag)
                scene = node.GetScene()
                if scene is not None:
                    self._stop_placing_ruler(slicer, node)
                    scene.RemoveNode(node)
            nodes_map.clear()
        if tags_map is not None:
            tags_map.clear()
        last_map = self._ensure_last_markup_pts()
        for key in list(last_map.keys()):
            if key != "legacy_distance":
                last_map.pop(key, None)

    def _tool_label(self, default_label: str) -> str:
        raw = _qt_read_text(getattr(self, "measure_label_input", None)).strip()
        return raw if raw else default_label

    @staticmethod
    def _read_point_inputs(
        edits: Any,
        field_label: str,
        *,
        axis_labels: tuple[str, str, str] = ("X", "Y", "Z"),
    ) -> tuple[float, float, float]:
        if not edits or len(edits) != 3:
            raise ClinicalMeasurementError(f"{field_label}: chưa có tọa độ — {_EMPTY_COORD_HINT_VI}")
        raw_vals = tuple(_qt_read_text(edit) for edit in edits)
        if not any(v.strip() for v in raw_vals):
            raise ClinicalMeasurementError(f"{field_label}: chưa có tọa độ — {_EMPTY_COORD_HINT_VI}")
        return (
            _parse_coord_scalar(raw_vals[0], field_label, axis_labels[0]),
            _parse_coord_scalar(raw_vals[1], field_label, axis_labels[1]),
            _parse_coord_scalar(raw_vals[2], field_label, axis_labels[2]),
        )

    @staticmethod
    def _set_point_inputs(edits: Any, pt: Sequence[float]) -> None:
        if not edits or len(edits) != 3:
            return
        for edit, coord in zip(edits, pt):
            fv = float(coord)
            _qt_set_text(edit, f"{0.0 if fv == 0.0 else fv:.6f}")

    @staticmethod
    def _clear_point_inputs(edits: Any) -> None:
        if not edits:
            return
        for edit in edits:
            _qt_clear_widget(edit)

    def _refresh_measurement_views(self, *, clear_json: bool = False) -> None:
        store = self._ensure_measurement_store()
        hist = getattr(self, "history_status", None)
        _qt_set_text(
            hist,
            f"Tổng: {len(store.items)} mục · Hoàn tác: {store.undo_depth} · Làm lại: {store.redo_depth}",
        )
        summary = getattr(self, "measure_summary_view", None)
        _qt_set_text(summary, format_measurement_summary(store))

        combo = getattr(self, "measure_item_combo", None)
        prev_id = self._selected_measurement_id()
        self._measure_item_ids = [str(m.measurement_id or "") for m in store.items]
        if combo is not None:
            blk = getattr(combo, "blockSignals", None)
            prev_blk = blk(True) if callable(blk) else None
            try:
                if hasattr(combo, "clear"):
                    combo.clear()
                if hasattr(combo, "removeItem") and hasattr(combo, "count"):
                    cnt_attr = combo.count
                    cnt_raw = cnt_attr() if callable(cnt_attr) else cnt_attr
                    if type(cnt_raw) is int:
                        for _ in range(max(0, cnt_raw)):
                            combo.removeItem(0)
                for item in store.items:
                    mid = str(item.measurement_id or "")
                    combo.addItem(f"{mid} · {item.label}", mid)
                if prev_id and prev_id in self._measure_item_ids:
                    idx = self._measure_item_ids.index(prev_id)
                    if hasattr(combo, "setCurrentIndex"):
                        combo.setCurrentIndex(idx)
                elif self._measure_item_ids and hasattr(combo, "setCurrentIndex"):
                    combo.setCurrentIndex(0)
            finally:
                if callable(blk):
                    blk(bool(prev_blk) if isinstance(prev_blk, (bool, np.bool_)) else False)

        if clear_json:
            _qt_clear_widget(getattr(self, "measure_json_view", None))

    def _selected_measurement_id(self) -> str | None:
        combo = getattr(self, "measure_item_combo", None)
        ids = getattr(self, "_measure_item_ids", [])
        if combo is None or not ids:
            return None
        data = _qt_combo_data(combo, default=None)
        if type(data) is str and data and data in ids:
            return data
        idx = _qt_combo_index(combo)
        if 0 <= idx < len(ids) and ids[idx]:
            return ids[idx]
        return None

    def _report_tool_block(self, target_attr: str, reason: str) -> None:
        _qt_set_text(getattr(self, target_attr, None), reason)
        _qt_set_text(getattr(self, "tools_status", None), reason)

    def _place_tool_markup(self, tool_key: str) -> None:
        reason = self._edit_block_reason()
        target_map = {
            "ruler3d": "ruler3d_result",
            "angle3d": "angle3d_result",
            "caliper": "caliper_result",
            "hazard_curve": "hazard_result",
        }
        target_attr = target_map.get(tool_key, "tools_status")
        if reason is not None:
            self._report_tool_block(target_attr, reason)
            return

        import slicer  # type: ignore

        cls_name, count, prompt = _TOOL_MARKUPS[tool_key]
        try:
            volume_affine_lps(self.step.volume_node)
        except _GEOMETRY_ERRORS as exc:
            _qt_set_text(getattr(self, target_attr, None), str(exc))
            return

        nodes_map = getattr(self, "_tool_markups", None)
        if nodes_map is None:
            nodes_map = {}
            self._tool_markups = nodes_map
        tags_map = getattr(self, "_tool_markup_tags", None)
        if tags_map is None:
            tags_map = {}
            self._tool_markup_tags = tags_map

        node = nodes_map.get(tool_key)
        if node is None or node.GetScene() is None:
            node = slicer.mrmlScene.AddNewNodeByClass(cls_name, "ImplantVN " + prompt)
            nodes_map[tool_key] = node
            node.CreateDefaultDisplayNodes()
            if tool_key not in ("ruler3d", "hazard_curve") and count > 0:
                if hasattr(node, "SetMaximumNumberOfControlPoints"):
                    node.SetMaximumNumberOfControlPoints(count)
                if hasattr(node, "SetRequiredNumberOfControlPoints"):
                    node.SetRequiredNumberOfControlPoints(count)
            if hasattr(node, "SetControlPointLabelFormat"):
                node.SetControlPointLabelFormat("%d")
            tags = tags_map.setdefault(tool_key, [])
            for event in (
                node.PointModifiedEvent,
                node.PointPositionDefinedEvent,
                node.PointPositionUndefinedEvent,
            ):
                tags.append(
                    node.AddObserver(event, lambda *_, key=tool_key: self._read_tool_markup(key))
                )
        node.RemoveAllControlPoints()
        if hasattr(node, "SetLastUsedControlPointNumber"):
            node.SetLastUsedControlPointNumber(0)
        self._ensure_last_markup_pts().pop(tool_key, None)
        markups = slicer.modules.markups.logic()
        markups.SetActiveList(node)
        # Keep placement persistent for all multi-point markups (2/3/4/N); _read_tool_markup stops it.
        started = markups.StartPlaceMode(True)
        _qt_set_text(
            getattr(self, target_attr, None),
            prompt if started else "Không mở được chế độ đặt điểm đo 3D",
        )

    def _read_tool_markup(self, tool_key: str) -> None:
        if self._edit_block_reason() is not None:
            return
        nodes_map = getattr(self, "_tool_markups", None)
        if not nodes_map or tool_key not in nodes_map:
            return

        import slicer  # type: ignore

        node = nodes_map[tool_key]
        _, expected_count, prompt = _TOOL_MARKUPS[tool_key]
        defined = int(node.GetNumberOfDefinedControlPoints())
        target_attr = {
            "ruler3d": "ruler3d_result",
            "angle3d": "angle3d_result",
            "caliper": "caliper_result",
            "hazard_curve": "hazard_result",
        }.get(tool_key, "tools_status")
        if tool_key == "hazard_curve":
            total = int(node.GetNumberOfControlPoints()) if hasattr(node, "GetNumberOfControlPoints") else defined
            if defined < 2 or defined != total:
                _qt_set_text(getattr(self, "hazard_result", None), prompt)
                return
            try:
                pts = defined_markup_points_lps(node, defined)
            except _GEOMETRY_ERRORS as exc:
                _qt_set_text(getattr(self, "hazard_result", None), str(exc))
                _qt_set_text(getattr(self, "tools_status", None), str(exc))
                return
            text = "\n".join(_fmt_lps_point(p) for p in pts)
            _qt_set_text(getattr(self, "hazard_curve_edit", None), text)
            _qt_set_text(getattr(self, "hazard_result", None), f"Đã nạp {len(pts)} điểm LPS.")
            return

        if defined != expected_count:
            _qt_set_text(getattr(self, target_attr, None), prompt)
            return

        self._stop_placing_ruler(slicer, node)
        try:
            pts = defined_markup_points_lps(node, expected_count)
        except _GEOMETRY_ERRORS as exc:
            _qt_set_text(getattr(self, target_attr, None), str(exc))
            _qt_set_text(getattr(self, "tools_status", None), str(exc))
            return

        pts_exact = tuple((float(p[0]), float(p[1]), float(p[2])) for p in pts)
        last_map = self._ensure_last_markup_pts()
        if last_map.get(tool_key) == pts_exact:
            return
        last_map[tool_key] = pts_exact

        if tool_key == "ruler3d":
            self._set_point_inputs(getattr(self, "ruler3d_p1", None), pts_exact[0])
            self._set_point_inputs(getattr(self, "ruler3d_p2", None), pts_exact[1])
            created = self.add_3d_ruler(p1_lps=pts_exact[0], p2_lps=pts_exact[1])
            if created is None:
                last_map.pop(tool_key, None)
        elif tool_key == "angle3d":
            self._set_point_inputs(getattr(self, "angle3d_pa", None), pts_exact[0])
            self._set_point_inputs(getattr(self, "angle3d_vertex", None), pts_exact[1])
            self._set_point_inputs(getattr(self, "angle3d_pc", None), pts_exact[2])
            created = self.add_3point_angle(p_a_lps=pts_exact[0], vertex_lps=pts_exact[1], p_c_lps=pts_exact[2])
            if created is None:
                last_map.pop(tool_key, None)
        elif tool_key == "caliper":
            self._set_point_inputs(getattr(self, "caliper_crest", None), pts_exact[0])
            self._set_point_inputs(getattr(self, "caliper_buccal", None), pts_exact[1])
            self._set_point_inputs(getattr(self, "caliper_lingual", None), pts_exact[2])
            self._set_point_inputs(getattr(self, "caliper_floor", None), pts_exact[3])
            created = self.add_ridge_caliper(
                crest_lps=pts_exact[0],
                buccal_lps=pts_exact[1],
                lingual_lps=pts_exact[2],
                floor_lps=pts_exact[3],
            )
            if created is None:
                last_map.pop(tool_key, None)

    def add_3d_ruler(
        self,
        *,
        p1_lps: Sequence[float] | None = None,
        p2_lps: Sequence[float] | None = None,
    ) -> LinearRulerMeasurement | None:
        reason = self._edit_block_reason()
        if reason is not None:
            self._report_tool_block("ruler3d_result", reason)
            return None
        label = self._tool_label("Thước đo 3D")
        try:
            p1 = p1_lps if p1_lps is not None else self._read_point_inputs(getattr(self, "ruler3d_p1", None), "P1")
            p2 = p2_lps if p2_lps is not None else self._read_point_inputs(getattr(self, "ruler3d_p2", None), "P2")
            record = measure_3d_distance(p1, p2, label=label)
            stored = self._ensure_measurement_store().add(record)
        except ClinicalMeasurementError as exc:
            _qt_set_text(getattr(self, "ruler3d_result", None), f"Lỗi thước 3D: {exc}")
            _qt_set_text(getattr(self, "tools_status", None), str(exc))
            return None
        assert isinstance(stored, LinearRulerMeasurement)
        _qt_set_text(
            getattr(self, "ruler3d_result", None),
            f"[{stored.measurement_id}] Khoảng cách 3D: {stored.distance_mm:.3f} mm (CBCT_LPS)",
        )
        _qt_set_text(getattr(self, "tools_status", None), f"Đã lưu thước 3D {stored.measurement_id}.")
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return stored

    def add_3point_angle(
        self,
        *,
        p_a_lps: Sequence[float] | None = None,
        vertex_lps: Sequence[float] | None = None,
        p_c_lps: Sequence[float] | None = None,
    ) -> AngleProtractorMeasurement | None:
        reason = self._edit_block_reason()
        if reason is not None:
            self._report_tool_block("angle3d_result", reason)
            return None
        label = self._tool_label("Góc atan2")
        try:
            pa = p_a_lps if p_a_lps is not None else self._read_point_inputs(getattr(self, "angle3d_pa", None), "A")
            vx = (
                vertex_lps
                if vertex_lps is not None
                else self._read_point_inputs(getattr(self, "angle3d_vertex", None), "Đỉnh B")
            )
            pc = p_c_lps if p_c_lps is not None else self._read_point_inputs(getattr(self, "angle3d_pc", None), "C")
            record = measure_3point_angle(pa, vx, pc, label=label)
            stored = self._ensure_measurement_store().add(record)
        except ClinicalMeasurementError as exc:
            _qt_set_text(getattr(self, "angle3d_result", None), f"Lỗi đo góc: {exc}")
            _qt_set_text(getattr(self, "tools_status", None), str(exc))
            return None
        assert isinstance(stored, AngleProtractorMeasurement)
        _qt_set_text(
            getattr(self, "angle3d_result", None),
            f"[{stored.measurement_id}] Góc atan2: {stored.angle_deg:.2f}° "
            f"(cạnh BA {stored.leg_a_mm:.3f} mm, BC {stored.leg_c_mm:.3f} mm)",
        )
        _qt_set_text(getattr(self, "tools_status", None), f"Đã lưu góc {stored.measurement_id}.")
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return stored

    def add_ridge_caliper(
        self,
        *,
        crest_lps: Sequence[float] | None = None,
        buccal_lps: Sequence[float] | None = None,
        lingual_lps: Sequence[float] | None = None,
        floor_lps: Sequence[float] | None = None,
        occlusal_up_lps: Sequence[float] | None = None,
    ) -> RidgeCrossSectionCaliper | None:
        reason = self._edit_block_reason()
        if reason is not None:
            self._report_tool_block("caliper_result", reason)
            return None
        plate = _qt_read_value(getattr(self, "caliper_plate_spin", None), DEFAULT_MIN_BONE_PLATE_MM)
        apical = _qt_read_value(getattr(self, "caliper_apical_spin", None), DEFAULT_APICAL_SAFETY_MARGIN_MM)
        label = self._tool_label("Sống hàm")
        try:
            crest = (
                crest_lps
                if crest_lps is not None
                else self._read_point_inputs(getattr(self, "caliper_crest", None), "Mào")
            )
            buccal = (
                buccal_lps
                if buccal_lps is not None
                else self._read_point_inputs(getattr(self, "caliper_buccal", None), "Ngoài")
            )
            lingual = (
                lingual_lps
                if lingual_lps is not None
                else self._read_point_inputs(getattr(self, "caliper_lingual", None), "Trong")
            )
            floor = (
                floor_lps
                if floor_lps is not None
                else self._read_point_inputs(getattr(self, "caliper_floor", None), "Đáy/IAN")
            )
            up = (
                occlusal_up_lps
                if occlusal_up_lps is not None
                else self._read_point_inputs(
                    getattr(self, "caliper_up", None),
                    "Trục lên",
                    axis_labels=("Ux", "Uy", "Uz"),
                )
            )
            record = measure_ridge_caliper(
                crest,
                buccal,
                lingual,
                floor,
                up,
                label=label,
                min_bone_plate_mm=plate,
                apical_safety_margin_mm=apical,
            )
            stored = self._ensure_measurement_store().add(record)
        except ClinicalMeasurementError as exc:
            _qt_set_text(getattr(self, "caliper_result", None), f"Lỗi đo sống hàm: {exc}")
            _qt_set_text(getattr(self, "tools_status", None), str(exc))
            return None
        assert isinstance(stored, RidgeCrossSectionCaliper)
        d_txt = (
            f"{stored.recommended_max_diameter_mm:.3f} mm"
            if stored.recommended_max_diameter_mm is not None
            else "không đủ biên xương"
        )
        l_txt = (
            f"{stored.recommended_max_length_mm:.3f} mm"
            if stored.recommended_max_length_mm is not None
            else "không đủ chiều cao"
        )
        _qt_set_text(
            getattr(self, "caliper_result", None),
            f"[{stored.measurement_id}] ESTIMATED · rộng {stored.ridge_width_mm:.3f} mm · "
            f"cao {stored.vertical_height_mm:.3f} mm · Ø max {d_txt} · L max {l_txt} · "
            "cần bác sĩ duyệt",
        )
        _qt_set_text(getattr(self, "tools_status", None), f"Đã lưu sống hàm {stored.measurement_id}.")
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return stored

    def fill_hazard_point_from_pose(self) -> bool:
        reason = self._edit_block_reason()
        if reason is not None:
            self._report_tool_block("hazard_result", reason)
            return False
        try:
            pose = self.step.pose()
            frame = build_implant_frame(pose.platform_lps, pose.axis_lps)
            apex = np.asarray(frame.platform_lps, dtype=float) + float(pose.length_mm) * np.asarray(
                frame.axis_lps, dtype=float
            )
            if not np.all(np.isfinite(apex)):
                raise ResliceMeasureError("Tọa độ chóp implant không hữu hạn")
        except _GEOMETRY_ERRORS as exc:
            _qt_set_text(getattr(self, "hazard_result", None), str(exc))
            return False
        self._set_point_inputs(getattr(self, "hazard_point", None), tuple(float(v) for v in apex))
        _qt_set_text(
            getattr(self, "hazard_result", None),
            f"Đã nạp chóp implant LPS: ({apex[0]:.3f}, {apex[1]:.3f}, {apex[2]:.3f}) mm.",
        )
        return True

    def load_hazard_curve_from_canal(self) -> bool:
        reason = self._edit_block_reason()
        if reason is not None:
            self._report_tool_block("hazard_result", reason)
            return False
        try:
            from ..logic.implant_edit import clinician_canal_for

            canal_path, canal_err = clinician_canal_for(getattr(self.step, "session", None))
        except (ImportError, ValueError, RuntimeError):
            _qt_set_text(getattr(self, "hazard_result", None), "Không đọc được ống thần kinh IAN từ phiên.")
            return False
        if canal_err or canal_path is None:
            _qt_set_text(
                getattr(self, "hazard_result", None),
                "Chưa có đường cong IAN hợp lệ do bác sĩ vẽ ở Bước 3 (chưa nạp đường cong mới).",
            )
            return False
        pts = getattr(canal_path, "points", None)
        if pts is None:
            _qt_set_text(getattr(self, "hazard_result", None), "Đường cong IAN thiếu tọa độ điểm.")
            return False
        try:
            raw_arr = np.asarray(pts)
        except (TypeError, ValueError):
            _qt_set_text(getattr(self, "hazard_result", None), "Đường cong IAN không hợp lệ.")
            return False
        if raw_arr.dtype.kind not in "iuf":
            _qt_set_text(getattr(self, "hazard_result", None), "Đường cong IAN phải có tọa độ số thực.")
            return False
        arr = np.asarray(raw_arr, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
            _qt_set_text(getattr(self, "hazard_result", None), "Đường cong IAN không hợp lệ.")
            return False

        radii = getattr(canal_path, "radii_mm", None)
        new_radius = 0.0
        radius_note = "đặt bán kính 0.000 mm, cần bác sĩ xác nhận bán kính."
        if radii is not None:
            try:
                raw_rad = np.asarray(radii)
            except (TypeError, ValueError):
                _qt_set_text(getattr(self, "hazard_result", None), "Bán kính IAN không hợp lệ.")
                return False
            if raw_rad.dtype.kind not in "iuf" or raw_rad.size == 0:
                _qt_set_text(getattr(self, "hazard_result", None), "Bán kính IAN không hợp lệ.")
                return False
            rad_arr = np.asarray(raw_rad, dtype=float)
            if not np.all(np.isfinite(rad_arr)) or float(np.min(rad_arr)) < 0.0:
                _qt_set_text(getattr(self, "hazard_result", None), "Bán kính IAN phải hữu hạn và >= 0.")
                return False
            max_r = float(np.max(rad_arr))
            if max_r > _MAX_SPIN_RADIUS_MM:
                _qt_set_text(
                    getattr(self, "hazard_result", None),
                    f"Bán kính IAN vượt giới hạn hiển thị {_MAX_SPIN_RADIUS_MM:g} mm.",
                )
                return False
            new_radius = max_r
            if float(np.min(rad_arr)) < max_r:
                radius_note = f"dùng bán kính lớn nhất {max_r:.3f} mm (bảo thủ), cần bác sĩ xác nhận."
            else:
                radius_note = f"bán kính {max_r:.3f} mm, cần bác sĩ xác nhận."

        lines = [_fmt_lps_point(row) for row in arr]
        _qt_set_text(getattr(self, "hazard_curve_edit", None), "\n".join(lines))
        _qt_set_value(getattr(self, "hazard_radius_spin", None), new_radius)
        _qt_set_text(
            getattr(self, "hazard_result", None),
            f"Đã nạp {arr.shape[0]} điểm IAN (CBCT_LPS, mm) · {radius_note}",
        )
        return True

    def add_hazard_probe(self) -> HazardDistanceProbe | None:
        reason = self._edit_block_reason()
        if reason is not None:
            self._report_tool_block("hazard_result", reason)
            return None
        curve_raw = _qt_read_text(getattr(self, "hazard_curve_edit", None))
        radius = _qt_read_value(getattr(self, "hazard_radius_spin", None), 0.0)
        margin = _qt_read_value(getattr(self, "hazard_margin_spin", None), DEFAULT_SAFETY_MARGIN_MM)
        kind_code = str(_qt_combo_data(getattr(self, "hazard_kind_combo", None), "IAN"))
        default_label = {
            "IAN": "Cảnh báo IAN",
            "SINUS": "Cảnh báo xoang hàm",
            "TOOTH": "Cảnh báo răng kế cận",
        }.get(kind_code, "Cảnh báo cấu trúc")
        label = self._tool_label(default_label)
        try:
            pt = self._read_point_inputs(getattr(self, "hazard_point", None), "Điểm dò")
            polyline = _parse_polyline_text(curve_raw)
            record = measure_point_to_hazard_curve(
                pt,
                polyline,
                hazard_radius_mm=radius,
                safety_margin_mm=margin,
                label=label,
            )
            stored = self._ensure_measurement_store().add(record)
        except ClinicalMeasurementError as exc:
            _qt_set_text(getattr(self, "hazard_result", None), f"Lỗi cảnh báo: {exc}")
            _qt_set_text(getattr(self, "tools_status", None), str(exc))
            return None
        assert isinstance(stored, HazardDistanceProbe)
        band_vi = _SAFETY_BAND_VI.get(stored.safety_band, stored.safety_band)
        breach_txt = " · XUYÊN VÀO VÙNG NGUY HIỂM" if stored.penetrates_hazard else ""
        cp = stored.closest_lps
        _qt_set_text(
            getattr(self, "hazard_result", None),
            f"[{stored.measurement_id}] {band_vi}{breach_txt} · hở bề mặt {stored.surface_clearance_mm:.3f} mm "
            f"(tâm {stored.center_distance_mm:.3f} mm, đoạn #{stored.closest_segment_index}, "
            f"gần nhất {cp[0]:.3f}, {cp[1]:.3f}, {cp[2]:.3f})",
        )
        _qt_set_text(getattr(self, "tools_status", None), f"Đã lưu cảnh báo {stored.measurement_id}.")
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return stored

    def apply_measurement_pose_transform(self, transform_4x4: Any) -> bool:
        """Rigidly transform all stored annotations in CBCT_LPS via ``ivn.frames`` (undoable)."""
        reason = self._edit_block_reason()
        if reason is not None:
            _qt_set_text(getattr(self, "tools_status", None), reason)
            return False
        store = self._ensure_measurement_store()
        before_depth = store.undo_depth
        try:
            store.transform_se3(transform_4x4)
        except ClinicalMeasurementError as exc:
            _qt_set_text(getattr(self, "tools_status", None), f"Lỗi biến đổi SE(3): {exc}")
            return False
        changed = store.undo_depth != before_depth
        if changed:
            _qt_set_text(getattr(self, "tools_status", None), "Đã áp biến đổi cứng SE(3) cho các phép đo.")
            self._refresh_measurement_views(clear_json=True)
            self._set_controls_enabled(True)
        return changed

    def undo_measurement(self) -> bool:
        reason = self._edit_block_reason()
        if reason is not None:
            _qt_set_text(getattr(self, "tools_status", None), reason)
            return False
        ok = self._ensure_measurement_store().undo()
        if ok:
            self._ensure_last_markup_pts().clear()
        _qt_set_text(
            getattr(self, "tools_status", None),
            "Đã hoàn tác 1 bước đo 3D." if ok else "Không còn bước đo nào để hoàn tác.",
        )
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return ok

    def redo_measurement(self) -> bool:
        reason = self._edit_block_reason()
        if reason is not None:
            _qt_set_text(getattr(self, "tools_status", None), reason)
            return False
        ok = self._ensure_measurement_store().redo()
        if ok:
            self._ensure_last_markup_pts().clear()
        _qt_set_text(
            getattr(self, "tools_status", None),
            "Đã làm lại 1 bước đo 3D." if ok else "Không còn bước đo nào để làm lại.",
        )
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return ok

    def rename_selected_measurement(self, new_label: str | None = None) -> bool:
        reason = self._edit_block_reason()
        if reason is not None:
            _qt_set_text(getattr(self, "tools_status", None), reason)
            return False
        mid = self._selected_measurement_id()
        if not mid:
            _qt_set_text(getattr(self, "tools_status", None), "Chưa chọn phép đo để đổi nhãn.")
            return False
        label = (
            new_label
            if new_label is not None
            else _qt_read_text(getattr(self, "measure_rename_input", None))
        )
        try:
            self._ensure_measurement_store().rename(mid, label)
        except ClinicalMeasurementError as exc:
            _qt_set_text(getattr(self, "tools_status", None), f"Lỗi đổi nhãn: {exc}")
            return False
        _qt_clear_widget(getattr(self, "measure_rename_input", None))
        _qt_set_text(getattr(self, "tools_status", None), f"Đã đổi nhãn {mid}.")
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return True

    def remove_selected_measurement(self) -> bool:
        reason = self._edit_block_reason()
        if reason is not None:
            _qt_set_text(getattr(self, "tools_status", None), reason)
            return False
        mid = self._selected_measurement_id()
        if not mid:
            _qt_set_text(getattr(self, "tools_status", None), "Chưa chọn phép đo để xóa.")
            return False
        try:
            self._ensure_measurement_store().remove(mid)
        except ClinicalMeasurementError as exc:
            _qt_set_text(getattr(self, "tools_status", None), f"Lỗi xóa phép đo: {exc}")
            return False
        _qt_set_text(getattr(self, "tools_status", None), f"Đã xóa phép đo {mid}.")
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return True

    def clear_measurements(self) -> int:
        reason = self._edit_block_reason()
        if reason is not None:
            _qt_set_text(getattr(self, "tools_status", None), reason)
            return 0
        count = self._ensure_measurement_store().clear()
        if count:
            self._ensure_last_markup_pts().clear()
        _qt_set_text(
            getattr(self, "tools_status", None),
            f"Đã xóa {count} phép đo (có thể Hoàn tác)." if count else "Danh sách phép đo đang trống.",
        )
        self._refresh_measurement_views(clear_json=True)
        self._set_controls_enabled(True)
        return count

    def export_measurements_json(self) -> str | None:
        reason = self._edit_block_reason()
        if reason is not None:
            _qt_set_text(getattr(self, "tools_status", None), reason)
            return None
        store = self._ensure_measurement_store()
        if not store.items:
            _qt_clear_widget(getattr(self, "measure_json_view", None))
            _qt_set_text(
                getattr(self, "tools_status", None),
                "Chưa có phép đo nào để xuất JSON — hãy chấm mốc 3D hoặc nhập tọa độ LPS trước.",
            )
            return None
        try:
            raw_json = store.to_json(indent=2)
        except ClinicalMeasurementError as exc:
            _qt_clear_widget(getattr(self, "measure_json_view", None))
            _qt_set_text(getattr(self, "tools_status", None), f"Lỗi xuất JSON không PHI: {exc}")
            return None
        _qt_set_text(getattr(self, "measure_json_view", None), raw_json)
        copied = False
        try:
            import qt  # type: ignore

            app_cls = getattr(qt, "QApplication", None)
            instance_fn = getattr(app_cls, "instance", None)
            has_app = (not callable(instance_fn)) or (instance_fn() is not None)
            clipboard_fn = getattr(app_cls, "clipboard", None)
            if has_app and callable(clipboard_fn):
                clip = clipboard_fn()
                if clip is not None and hasattr(clip, "setText"):
                    clip.setText(raw_json)
                    copied = True
        except (ImportError, RuntimeError):
            copied = False
        msg = (
            "Đã xuất & sao chép JSON không PHI (dibix.measurements.v1)."
            if copied
            else "Đã xuất JSON không PHI (dibix.measurements.v1) — chọn và sao chép trong khung."
        )
        _qt_set_text(getattr(self, "tools_status", None), msg)
        return raw_json

    def dispose(self) -> None:
        self._disposed = True
        self.step.unbind_editor()
        self._bind_preview(None)
        self._restore_views()
        self._drop_rulers_internal()
        self._drop_tool_markups_internal()
        self._clear_concentric_profile()


def attach_reslice_measure_panel(
    shell: Any, layout: Any, *, pose_provider: Callable[[], Any] | None = None,
) -> ResliceMeasurePanel:
    """Add to the Step 5 layout; call refresh after editor refresh, dispose on cleanup."""
    def preview_editor():
        session = shell.session
        if session.demo_mode and session.is_real_case() and session.real_seed is None:
            panel = shell.implant_edit_panel
            if panel is not None and panel._bundle_ref is session.demo_bundle:
                return panel.editor
        return None

    def pose():
        editor = preview_editor()
        if editor is not None:
            return editor.current_pose
        if shell.session.demo_mode and shell.session.is_real_case():
            return shell.session.current_real_pose()
        return pose_provider() if pose_provider else None

    step = register_reslice_measure_step(shell.session, pose_provider=pose)
    panel = ResliceMeasurePanel(step, shell._actor_id, shell.refresh)
    panel._preview_editor = preview_editor
    layout.addWidget(panel.widget)
    return panel
