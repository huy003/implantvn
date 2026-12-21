"""A11-05: panel Qt "Cửa sổ kiểm tra máng" (thuần trình bày; mọi phép tính ở logic.guide_window_step / ivn.guide_window).

Nút "Thêm cửa sổ", spin box X/Y/Z, "Áp kích thước", "Xóa cửa sổ", "Tự sinh cửa sổ (mỗi 3 răng)", "Dựng máng nháp";
nhãn ESTIMATED / bsr_observed / cần bác sĩ duyệt luôn hiển thị. Không có nút duyệt: máng chỉ là nháp.
"""
from __future__ import annotations

from copy import deepcopy
import logging
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from uuid import uuid4

from ivn.guide import GuideError
from ivn.guide_fit_calibrator import (
    DEFAULT_BORE_DELTAS_MM,
    DEFAULT_REFERENCE_BAR_MM,
    CalibrationCoupon,
    GuideFitCalibratorError,
    PrinterCalibrationProfile,
    compute_printer_calibration_profile,
    export_calibration_coupon_stl,
    generate_sleeve_fit_coupon,
    generate_tooth_offset_gauge,
    load_printer_calibration_profile,
    save_printer_calibration_profile,
)
from ivn.guide_pipeline import GuidePipelineSettings, default_arch_site_params
from ivn.phi_f06_guard import PhiF06GuardError
from ..logic import chairside_export
from ..logic.guide_export_step import points_from_markups_node
from ..logic.implant_edit import EditPose, PlacementEditError
from ..logic.workflow_gate import WorkflowGateError, is_ai_actor

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QGroupBox")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ..logic.guide_window_step import (GuideBuildContext, GuideWindowStep, GuideWindowStepError,
                                       simulated_window_stop, synthetic_demo_context)
from .chairside_panel import _sanitize_ui_status_text

_LOGGER = logging.getLogger(__name__)
_LABEL_STYLE = "background-color: #92400e; color: #ffffff; font-weight: bold; padding: 4px;"
_LAB_SECTION_TITLE = "Hiệu chuẩn khe hở máy in 3D (Lab Offset)"
_LAB_BADGE_VI = (
    "LAB_MEASURED | draft_lab | Không tự bịa số đo | Chưa duyệt lâm sàng"
)
_COUPON_TYPE_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("sleeve_fit_coupon", "Mẫu thử lỗ ống"),
    ("tooth_offset_gauge", "Thước khe răng & thanh chuẩn"),
)


# --- PythonQt property-vs-method safe helpers (Slicer PythonQt + PyQt + stubs) ---
def _qt_call_or_prop(widget: Any, name: str, default: Any = None) -> Any:
    if widget is None:
        return default
    attr = getattr(widget, name, default)
    if callable(attr):
        try:
            return attr()
        except TypeError:
            return default
    return attr


def _qt_text(widget: Any) -> str:
    if widget is None:
        return ""
    if hasattr(widget, "toPlainText"):
        raw = _qt_call_or_prop(widget, "toPlainText", "")
        return "" if raw is None else str(raw)
    raw = _qt_call_or_prop(widget, "text", "")
    return "" if raw is None else str(raw)


def _qt_set_text(widget: Any, text: str) -> None:
    if widget is None:
        return
    clean = str(text)
    if hasattr(widget, "setPlainText"):
        widget.setPlainText(clean)
    elif hasattr(widget, "setText"):
        widget.setText(clean)


def _qt_value(widget: Any, default: Any = 0.0) -> Any:
    return _qt_call_or_prop(widget, "value", default)


def _qt_set_value(widget: Any, value: Any) -> None:
    if widget is not None and hasattr(widget, "setValue"):
        widget.setValue(value)


def _qt_checked(widget: Any) -> bool:
    if widget is None:
        return False
    is_chk = getattr(widget, "isChecked", None)
    if callable(is_chk):
        return bool(is_chk())
    return bool(_qt_call_or_prop(widget, "checked", False))


def _qt_set_checked(widget: Any, flag: bool) -> None:
    if widget is not None and hasattr(widget, "setChecked"):
        widget.setChecked(bool(flag))


def _qt_combo_index(combo: Any) -> int:
    if combo is None:
        return -1
    raw = _qt_call_or_prop(combo, "currentIndex", -1)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return -1


def _qt_combo_data(combo: Any, default: Any = None) -> Any:
    if combo is None:
        return default
    raw = getattr(combo, "currentData", None)
    if callable(raw):
        try:
            val = raw()
            if val is not None:
                return val
        except TypeError:
            val = None
    elif raw is not None:
        return raw
    idx = _qt_combo_index(combo)
    item_data = getattr(combo, "itemData", None)
    if callable(item_data) and idx >= 0:
        val = item_data(idx)
        return default if val is None else val
    return default


def _qt_set_combo_data(combo: Any, target_data: Any) -> bool:
    if combo is None or not hasattr(combo, "count") or not hasattr(combo, "itemData"):
        return False
    count = int(_qt_call_or_prop(combo, "count", 0))
    for idx in range(count):
        if combo.itemData(idx) == target_data:
            if hasattr(combo, "setCurrentIndex"):
                combo.setCurrentIndex(idx)
            return True
    return False


def _qt_set_enabled(widget: Any, flag: bool) -> None:
    if widget is not None and hasattr(widget, "setEnabled"):
        widget.setEnabled(bool(flag))


def _qt_set_visible(widget: Any, flag: bool) -> None:
    if widget is not None and hasattr(widget, "setVisible"):
        widget.setVisible(bool(flag))


def _qt_set_word_wrap(label: Any) -> None:
    if label is not None and hasattr(label, "setWordWrap"):
        label.setWordWrap(True)


def _qt_set_plain_text_format(label: Any) -> None:
    if label is None or not hasattr(label, "setTextFormat") or qt is None:
        return
    qt_cls = getattr(qt, "Qt", None)
    plain = getattr(qt_cls, "PlainText", None) if qt_cls is not None else None
    if plain is not None:
        label.setTextFormat(plain)


def _qt_set_wrap_all_rows(form: Any) -> None:
    if form is None or not callable(getattr(form, "setRowWrapPolicy", None)) or qt is None:
        return
    qform_cls = getattr(qt, "QFormLayout", None)
    wrap_val = getattr(qform_cls, "WrapAllRows", None) if qform_cls is not None else None
    if wrap_val is not None:
        form.setRowWrapPolicy(wrap_val)


def _qt_set_compact_margins(layout: Any) -> None:
    if layout is not None and hasattr(layout, "setContentsMargins"):
        layout.setContentsMargins(6, 6, 6, 6)
    if layout is not None and hasattr(layout, "setSpacing"):
        layout.setSpacing(4)


def _qt_set_combo_compact(combo: Any) -> None:
    if combo is None or qt is None:
        return
    qcombo_cls = getattr(qt, "QComboBox", None)
    policy = (
        getattr(qcombo_cls, "AdjustToMinimumContentsLengthWithIcon", None)
        if qcombo_cls is not None
        else None
    )
    if policy is not None and hasattr(combo, "setSizeAdjustPolicy"):
        combo.setSizeAdjustPolicy(policy)
    if hasattr(combo, "setMinimumContentsLength"):
        combo.setMinimumContentsLength(12)


def _qt_set_editor_compact(editor: Any, min_height: int = 96) -> None:
    if editor is None:
        return
    if hasattr(editor, "setReadOnly"):
        editor.setReadOnly(True)
    if hasattr(editor, "setMinimumHeight"):
        editor.setMinimumHeight(min_height)
    if qt is not None and hasattr(editor, "setLineWrapMode"):
        qedit_cls = getattr(qt, "QPlainTextEdit", None)
        wrap = getattr(qedit_cls, "WidgetWidth", None) if qedit_cls is not None else None
        if wrap is not None:
            editor.setLineWrapMode(wrap)


def _qt_block_signals(widget: Any, flag: bool) -> None:
    if widget is not None and hasattr(widget, "blockSignals"):
        widget.blockSignals(bool(flag))


def _qt_connect_signal(
    widget: Any,
    attr_name: str,
    qt_sig: str,
    callback: Callable[..., Any],
    registry: List[Tuple[Any, str, Callable[..., Any]]],
) -> None:
    if widget is None:
        return
    sig_obj = getattr(widget, attr_name, None)
    if sig_obj is not None and hasattr(sig_obj, "connect"):
        sig_obj.connect(callback)
        registry.append((sig_obj, "", callback))
        return
    if hasattr(widget, "connect"):
        try:
            widget.connect(qt_sig, callback)
            registry.append((widget, qt_sig, callback))
        except (TypeError, RuntimeError, ValueError):
            _LOGGER.debug("GuideWindowPanel: connect skipped for %s", qt_sig)


def _qt_disconnect_all(registry: List[Tuple[Any, str, Callable[..., Any]]]) -> None:
    for obj, qt_sig, callback in registry:
        try:
            if qt_sig:
                obj.disconnect(qt_sig, callback)
            else:
                obj.disconnect(callback)
        except (AttributeError, RuntimeError, TypeError, ValueError):
            _LOGGER.debug("GuideWindowPanel: disconnect skipped")
    registry.clear()


def _qt_extract_dialog_path(result: Any) -> str:
    if result is None:
        return ""
    if isinstance(result, (tuple, list)):
        return str(result[0] or "") if result else ""
    return str(result)


def _make_collapsible_section(
    parent_layout: Any,
    title: str,
    signal_registry: List[Tuple[Any, str, Callable[..., Any]]],
    *,
    collapsed: bool = True,
) -> Tuple[Any, Any, Any]:
    """Create a 374px-safe collapsible section using CTK when present or Qt fallback."""
    ctk_mod: Any = None
    try:
        import ctk as _ctk  # type: ignore

        if hasattr(_ctk, "ctkCollapsibleButton"):
            ctk_mod = _ctk
    except ImportError:
        ctk_mod = None

    if ctk_mod is not None:
        box = ctk_mod.ctkCollapsibleButton()
        if callable(getattr(box, "setText", None)):
            box.setText(title)
        elif hasattr(box, "text"):
            box.text = title
        if callable(getattr(box, "setCollapsed", None)):
            box.setCollapsed(bool(collapsed))
        elif hasattr(box, "collapsed"):
            box.collapsed = bool(collapsed)
        body_layout = qt.QVBoxLayout(box)
        _qt_set_compact_margins(body_layout)
        parent_layout.addWidget(box)
        return box, box, body_layout

    outer = qt.QGroupBox("")
    outer_layout = qt.QVBoxLayout(outer)
    _qt_set_compact_margins(outer_layout)
    marker = "▸" if collapsed else "▾"
    toggle_btn = qt.QPushButton(f"{marker} {title}")
    if hasattr(toggle_btn, "setCheckable"):
        toggle_btn.setCheckable(True)
    _qt_set_checked(toggle_btn, not collapsed)
    outer_layout.addWidget(toggle_btn)
    body = qt.QWidget() if hasattr(qt, "QWidget") else qt.QGroupBox("")
    body_layout = qt.QVBoxLayout(body)
    _qt_set_compact_margins(body_layout)
    _qt_set_visible(body, not collapsed)
    outer_layout.addWidget(body)

    def _sync_toggle(*args: Any) -> None:
        expanded = bool(args[0]) if (args and type(args[0]) is bool) else _qt_checked(toggle_btn)
        _qt_set_visible(body, expanded)
        _qt_set_text(toggle_btn, f"{'▾' if expanded else '▸'} {title}")

    if hasattr(toggle_btn, "toggled") and hasattr(toggle_btn.toggled, "connect"):
        _qt_connect_signal(toggle_btn, "toggled", "toggled(bool)", _sync_toggle, signal_registry)
    else:
        _qt_connect_signal(toggle_btn, "clicked", "clicked(bool)", _sync_toggle, signal_registry)
    parent_layout.addWidget(outer)
    return outer, toggle_btn, body_layout


def _make_line_edit(placeholder: str) -> Any:
    if hasattr(qt, "QLineEdit"):
        edit = qt.QLineEdit()
        if hasattr(edit, "setPlaceholderText"):
            edit.setPlaceholderText(placeholder)
        return edit
    edit = qt.QPlainTextEdit()
    if hasattr(edit, "setMaximumHeight"):
        edit.setMaximumHeight(28)
    return edit


# --- Strict parsing, safe atomic JSON I/O & Vietnamese formatters ---
def _parse_decimal_text(raw: str, label_vi: str, *, required: bool = True) -> Optional[float]:
    text = str(raw or "").strip()
    if not text:
        if required:
            raise GuideFitCalibratorError(f"Chưa nhập {label_vi}.")
        return None
    if "," in text and "." in text:
        raise GuideFitCalibratorError(f"Giá trị {label_vi} không hợp lệ (không trộn dấu ',' và '.').")
    if "," in text:
        if text.count(",") > 1:
            raise GuideFitCalibratorError(f"Giá trị {label_vi} không hợp lệ.")
        text = text.replace(",", ".")
    if "_" in text or not text.isascii():
        raise GuideFitCalibratorError(f"Giá trị {label_vi} không hợp lệ.")
    low = text.lower()
    if low in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "true", "false"):
        raise GuideFitCalibratorError(f"Giá trị {label_vi} phải là số thực hữu hạn.")
    try:
        value = float(text)
    except ValueError:
        raise GuideFitCalibratorError(f"Giá trị {label_vi} không phải số hợp lệ.") from None
    if not math.isfinite(value):
        raise GuideFitCalibratorError(f"Giá trị {label_vi} phải là số thực hữu hạn.")
    return 0.0 if value == 0.0 else value


def _format_coupon_lines(coupon: CalibrationCoupon) -> List[str]:
    dims = coupon.dimensions_mm
    lines = [
        _LAB_BADGE_VI,
        f"Mẫu hiệu chuẩn: {coupon.coupon_type} (khung {coupon.frame}, {coupon.units})",
        (
            f"Kích thước: {dims[0]:.2f}×{dims[1]:.2f}×{dims[2]:.2f} mm | "
            f"V={coupon.signed_volume_mm3:.2f} mm³ (sai số={coupon.volume_relative_error:.2e})"
        ),
        (
            f"Topology kín: genus={coupon.genus}, chi={coupon.euler_characteristic}, "
            f"V={coupon.n_vertices}, F={coupon.n_faces}, self-int={coupon.self_intersection_count}"
        ),
        "Giá trị CAD (mm): " + ", ".join(f"{val:.2f}" for val in coupon.features_mm),
    ]
    if coupon.coupon_type == "sleeve_fit_coupon":
        lines.append("Độ lệch đường kính từng lỗ (1..K): " + ", ".join(f"{d:+.2f}" for d in coupon.deltas_mm))
    elif coupon.reference_bar_mm is not None:
        lines.append(f"Thanh chuẩn đo thước kẹp X/Y/Z: {coupon.reference_bar_mm:.2f} mm")
    lines.append("Xuất STL để in thử, đo bằng thước kẹp thật rồi nhập lại kết quả.")
    return lines


def _format_profile_lines(profile: PrinterCalibrationProfile, *, is_draft: bool) -> List[str]:
    tag = "Bản nháp (chưa lưu tệp)" if is_draft else "Hồ sơ đã lưu/mở"
    hole_info = (
        f"lỗ #{profile.best_fit_hole_number}"
        if profile.best_fit_hole_number is not None
        else "đo thước kẹp"
    )
    lines = [
        _LAB_BADGE_VI,
        f"{tag}: {_sanitize_ui_status_text(profile.profile_id)} (approved={profile.approved})",
        (
            f"Máy/Nhựa: {_sanitize_ui_status_text(profile.printer_model)} | "
            f"{_sanitize_ui_status_text(profile.resin_name)}"
            + (
                f" (lô {_sanitize_ui_status_text(profile.resin_lot_id)})"
                if profile.resin_lot_id
                else ""
            )
            + f" | lớp {profile.layer_height_um:.0f} µm"
        ),
        (
            f"Bù tỷ lệ: X={profile.x_scale_compensation:.4f}, Y={profile.y_scale_compensation:.4f}, "
            f"XY={profile.xy_scale_compensation:.4f}, Z={profile.z_scale_compensation:.4f}"
        ),
        (
            f"Co ngót: XY={profile.xy_shrinkage_percent:+.2f}%, Z={profile.z_shrinkage_percent:+.2f}%, "
            f"lệch X-Y={profile.xy_anisotropy_percent:.2f}%"
        ),
        (
            f"Khe ống khuyến nghị: {profile.recommended_sleeve_clearance_mm:+.3f} mm đường kính "
            f"({profile.recommended_sleeve_radial_clearance_mm:+.3f} mm bán kính, {hole_info})"
        ),
        f"Tooth offset khuyến nghị: {profile.recommended_tooth_offset_mm:.3f} mm",
        _sanitize_ui_status_text(profile.expiration_reminder_vi),
    ]
    for gline in profile.lab_guidance_vi:
        lines.append(f"  • {_sanitize_ui_status_text(gline)}")
    return lines


class GuideWindowPanel:
    """Widget cửa sổ máng; ``context_provider`` trả ``GuideBuildContext`` (mặc định: phantom tổng hợp)."""

    def __init__(self, context_provider: Optional[Callable[[], GuideBuildContext]] = None,
                 step: Optional[GuideWindowStep] = None,
                 on_change: Optional[Callable[[], None]] = None,
                 guide_provider: Optional[Callable[[], Any]] = None,
                 lab_output_path_provider: Optional[Callable[[], Any]] = None,
                 lab_profile_save_path_provider: Optional[Callable[[], Any]] = None,
                 lab_profile_load_path_provider: Optional[Callable[[], Any]] = None) -> None:
        self.on_change = on_change
        self.context_provider = context_provider or synthetic_demo_context
        # The existing shell constructs this panel before its guide panel and
        # supplies only its bound CAD change callback. Resolve the peer lazily.
        host = getattr(on_change, "__self__", None)
        self._host = host
        self._signals, self._observers = [], []
        self._local_signals: List[Tuple[Any, str, Callable[..., Any]]] = []
        self.drill_stop_check = self.stop_kit = None
        self.guide_provider = guide_provider or (lambda: getattr(host, "guide_export_panel", None))
        self.output_dir_provider = None
        self.lab_output_path_provider = lab_output_path_provider
        self.lab_profile_save_path_provider = lab_profile_save_path_provider
        self.lab_profile_load_path_provider = lab_profile_load_path_provider
        self._draft = self._preview_key = self._job = None
        self._build_plan = self._target = self._temp = None
        self.last_directory = None
        self._lab_last_coupon: Optional[CalibrationCoupon] = None
        self._lab_last_export: Optional[Dict[str, Any]] = None
        self._lab_draft_profile: Optional[PrinterCalibrationProfile] = None
        self._lab_inputs_dirty: bool = False
        self._lab_profiles: Dict[str, PrinterCalibrationProfile] = {}
        self._active_calibration_profile: Optional[PrinterCalibrationProfile] = None
        self.step = step
        self.widget: Any = None
        self.size_spins: List[Any] = []
        self.window_combo: Any = None
        self.info_text: Any = None
        self.status_label: Any = None
        self.add_btn: Any = None
        self.apply_btn: Any = None
        self.remove_btn: Any = None
        self.auto_btn: Any = None
        self.build_btn: Any = None
        self.export_btn = self.reference_line = None
        # 3D-Printer Guide Fit Calibrator widgets (DoD #12)
        self.lab_box: Any = None
        self.lab_toggle: Any = None
        self.lab_status_label: Any = None
        self.lab_coupon_type_combo: Any = None
        self.lab_sleeve_od_spin: Any = None
        self.lab_nominal_gap_spin: Any = None
        self.lab_bar_mm_spin: Any = None
        self.lab_gen_coupon_btn: Any = None
        self.lab_export_stl_btn: Any = None
        self.lab_printer_edit: Any = None
        self.lab_resin_edit: Any = None
        self.lab_resin_lot_edit: Any = None
        self.lab_layer_um_edit: Any = None
        self.lab_meas_x_edit: Any = None
        self.lab_meas_y_edit: Any = None
        self.lab_meas_z_edit: Any = None
        self.lab_bore_index_combo: Any = None
        self.lab_meas_bore_edit: Any = None
        self.lab_best_tooth_gap_edit: Any = None
        self.lab_profile_combo: Any = None
        self.lab_compute_btn: Any = None
        self.lab_save_profile_btn: Any = None
        self.lab_load_profile_btn: Any = None
        self.lab_reset_btn: Any = None
        self.lab_summary_text: Any = None
        if _HAS_QT:
            self._build()

    def _ensure_step(self) -> GuideWindowStep:
        if self.step is None:
            self.step = GuideWindowStep()
        return self.step

    def _build(self) -> None:
        import slicer
        box = qt.QGroupBox("Cửa sổ kiểm tra máng · NHÁP")
        lay = qt.QVBoxLayout(box)
        self.status_label = qt.QLabel("ESTIMATED | bsr_observed | cần bác sĩ duyệt | RESEARCH ONLY")
        self.status_label.setStyleSheet(_LABEL_STYLE)
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        form = qt.QFormLayout()
        lay.addLayout(form)
        self.implant_combo, self.tooth_combo = qt.QComboBox(), qt.QComboBox()
        for combo in (self.implant_combo, self.tooth_combo):
            combo.addItem("Chọn FDI", 0)
            for q in range(1, 5):
                for n in range(1, 9):
                    combo.addItem(str(10*q + n), 10*q + n)
        form.addRow("Implant", self.implant_combo)
        form.addRow("Răng đối chứng", self.tooth_combo)
        self.reference_line = slicer.qMRMLNodeComboBox()
        self.reference_line.nodeTypes = ["vtkMRMLMarkupsLineNode"]
        self.reference_line.noneEnabled = True
        self.reference_line.addEnabled = self.reference_line.removeEnabled = False
        self.reference_line.selectNodeUponCreation = False
        self.reference_line.setMRMLScene(slicer.mrmlScene)
        form.addRow("Trục rộng qua tâm", self.reference_line)
        self.mark_btn = qt.QPushButton("Chấm hai mốc trên răng đối chứng")
        self.mark_btn.clicked.connect(self._mark)
        lay.addWidget(self.mark_btn)
        self.every_spin = qt.QSpinBox()
        self.every_spin.setRange(1, 16)
        self.every_spin.setValue(int(self._ensure_step().preset.value("guide.window.auto_every_x_tooth")))
        form.addRow("Tự sinh mỗi (răng)", self.every_spin)

        def mm_spin(minimum, value):
            sp = qt.QDoubleSpinBox()
            sp.setDecimals(2)
            sp.setRange(minimum, 1000.0)
            sp.setSingleStep(0.1)
            sp.setSuffix(" mm")
            sp.setValue(value)
            return sp

        for name, value in zip(("Rộng X", "Cao Y", "Sâu Z"), self.step.default_size()):
            sp = mm_spin(0.1, value)
            self.size_spins.append(sp)
            form.addRow(name, sp)
        self.clearance_spin = mm_spin(0., 0.)
        self.wall_spin = mm_spin(0.01, self.step.preset.value("guide.sw_tube_wall_mm"))
        margin = default_arch_site_params().arch_margin_mm
        self.arch_margin_spin = mm_spin(margin, margin)
        self.arch_margin_spin.setToolTip("Kéo dài vùng đỡ theo cung từ mỗi bên khe implant. Dựng lại vùng cắt IOS.")
        form.addRow("Vùng đỡ mỗi bên", self.arch_margin_spin)
        form.addRow("Cách mép sleeve ≥", self.clearance_spin)
        form.addRow("Thành tối thiểu", self.wall_spin)
        self.drill_stop_check = qt.QCheckBox("Tạo hốc cữ khoan trên ống liền")
        self.stop_kit = qt.QComboBox()
        self.stop_kit.addItems(["Chưa chọn kit", "Mô phỏng V2-42 · Ø4 × 10 mm · 3 mũi dài 30 mm"])
        self.stop_kit.setToolTip("Chỉ dành cho ca mẫu. Ống liền có offset theo IOS. Cữ tháo rời, STL chỉ chứa hốc.")
        form.addRow(self.drill_stop_check)
        form.addRow("Kit cữ cửa sổ", self.stop_kit)
        self.drill_stop_check.connect("toggled(bool)", self._preview_input_changed)
        self.stop_kit.connect("currentIndexChanged(int)", self._preview_input_changed)
        self.wall_spin.setToolTip("Giá trị thử theo thành ống BSR. Luôn kiểm thêm cận độ dày thân máng.")
        self.window_combo = qt.QComboBox()
        self.window_combo.currentIndexChanged.connect(lambda _i: self._on_select())
        lay.addWidget(self.window_combo)
        btns = qt.QGridLayout()
        self.add_btn = qt.QPushButton("Thêm cửa sổ")
        self.apply_btn = qt.QPushButton("Áp kích thước")
        self.remove_btn = qt.QPushButton("Xóa cửa sổ")
        self.auto_btn = qt.QPushButton("Tự sinh theo FDI")
        self.build_btn = qt.QPushButton("Xem trước 3D")
        self.export_btn = qt.QPushButton("Xuất và đo STL")
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(lambda _c=False: self.on_export())
        self._timer = qt.QTimer(box)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        for spin in (self.clearance_spin, self.wall_spin, self.arch_margin_spin, *self.size_spins):
            spin.connect("valueChanged(double)", self._preview_input_changed)
        self.tooth_combo.connect("currentIndexChanged(int)", self._preview_input_changed)
        self.every_spin.connect("valueChanged(int)", self._preview_input_changed)
        self.implant_combo.connect("currentIndexChanged(int)", self._preview_input_changed)
        self.reference_line.connect("currentNodeChanged(vtkMRMLNode*)", self._preview_input_changed)
        self.add_btn.clicked.connect(lambda _c=False: self.on_add())
        self.apply_btn.clicked.connect(lambda _c=False: self.on_apply_size())
        self.remove_btn.clicked.connect(lambda _c=False: self.on_remove())
        self.auto_btn.clicked.connect(lambda _c=False: self.on_auto())
        self.build_btn.clicked.connect(lambda _c=False: self.on_build())
        for i, b in enumerate((self.add_btn, self.apply_btn, self.remove_btn, self.auto_btn,
                               self.build_btn, self.export_btn)):
            btns.addWidget(b, i // 2, i % 2)
        lay.addLayout(btns)
        self.info_text = qt.QPlainTextEdit()
        _qt_set_editor_compact(self.info_text, min_height=110)
        lay.addWidget(self.info_text)
        self._build_lab_calibration_section(lay)
        self.widget = box
        box.connect("destroyed(QObject*)", self.dispose)
        self.refresh()

    def _build_lab_calibration_section(self, parent_layout: Any) -> None:
        box, toggle, body_layout = _make_collapsible_section(
            parent_layout,
            _LAB_SECTION_TITLE,
            self._local_signals,
            collapsed=True,
        )
        self.lab_box = box
        self.lab_toggle = toggle

        self.lab_status_label = qt.QLabel(_LAB_BADGE_VI)
        self.lab_status_label.setStyleSheet(_LABEL_STYLE)
        _qt_set_plain_text_format(self.lab_status_label)
        _qt_set_word_wrap(self.lab_status_label)
        body_layout.addWidget(self.lab_status_label)

        form = qt.QFormLayout()
        _qt_set_wrap_all_rows(form)
        _qt_set_compact_margins(form)
        body_layout.addLayout(form)

        self.lab_coupon_type_combo = qt.QComboBox()
        _qt_set_combo_compact(self.lab_coupon_type_combo)
        for key, label in _COUPON_TYPE_ITEMS:
            self.lab_coupon_type_combo.addItem(label, key)
        form.addRow("Loại mẫu in hiệu chuẩn", self.lab_coupon_type_combo)

        def _dspin(minimum: float, maximum: float, value: float, step: float, decimals: int, suffix: str) -> Any:
            sp = qt.QDoubleSpinBox()
            sp.setDecimals(decimals)
            sp.setRange(minimum, maximum)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(value)
            return sp

        self.lab_sleeve_od_spin = _dspin(1.0, 20.0, 5.0, 0.05, 2, " mm")
        form.addRow("OD ống dẫn danh nghĩa", self.lab_sleeve_od_spin)

        self.lab_nominal_gap_spin = _dspin(0.05, 0.40, 0.15, 0.01, 2, " mm")
        form.addRow("Khe răng danh nghĩa", self.lab_nominal_gap_spin)

        self.lab_bar_mm_spin = _dspin(10.0, 200.0, DEFAULT_REFERENCE_BAR_MM, 1.0, 2, " mm")
        form.addRow("Thanh chuẩn X/Y/Z", self.lab_bar_mm_spin)

        coupon_grid = qt.QGridLayout()
        _qt_set_compact_margins(coupon_grid)
        self.lab_gen_coupon_btn = qt.QPushButton("Tạo mẫu hiệu chuẩn")
        self.lab_export_stl_btn = qt.QPushButton("Xuất STL mẫu in")
        coupon_grid.addWidget(self.lab_gen_coupon_btn, 0, 0)
        coupon_grid.addWidget(self.lab_export_stl_btn, 0, 1)
        body_layout.addLayout(coupon_grid)

        meas_form = qt.QFormLayout()
        _qt_set_wrap_all_rows(meas_form)
        _qt_set_compact_margins(meas_form)
        body_layout.addLayout(meas_form)

        # ALL caliper & resin inputs intentionally start EMPTY (never fabricate lab readings).
        self.lab_printer_edit = _make_line_edit("VD: Phrozen Sonic Mini 8K")
        self.lab_resin_edit = _make_line_edit("VD: NextDent SG")
        self.lab_resin_lot_edit = _make_line_edit("Mã lô nhựa (tùy chọn)")
        self.lab_layer_um_edit = _make_line_edit("Độ dày lớp µm (10–200)")
        self.lab_meas_x_edit = _make_line_edit("Đo X thực tế (mm)")
        self.lab_meas_y_edit = _make_line_edit("Đo Y thực tế (mm)")
        self.lab_meas_z_edit = _make_line_edit("Đo Z thực tế (mm)")
        self.lab_bore_index_combo = qt.QComboBox()
        _qt_set_combo_compact(self.lab_bore_index_combo)
        self.lab_bore_index_combo.addItem("Chưa chọn lỗ vừa", None)
        for idx, delta in enumerate(DEFAULT_BORE_DELTAS_MM):
            self.lab_bore_index_combo.addItem(f"Lỗ #{idx + 1} ({delta:+.2f} mm)", idx)
        self.lab_meas_bore_edit = _make_line_edit("Đường kính lỗ đo (mm, tùy chọn)")
        self.lab_best_tooth_gap_edit = _make_line_edit("Khe răng vừa nhất (mm)")

        meas_form.addRow("Máy in 3D", self.lab_printer_edit)
        meas_form.addRow("Loại nhựa (Resin)", self.lab_resin_edit)
        meas_form.addRow("Lô nhựa (Lot ID)", self.lab_resin_lot_edit)
        meas_form.addRow("Độ dày lớp (µm)", self.lab_layer_um_edit)
        meas_form.addRow("Đo X thước kẹp (mm)", self.lab_meas_x_edit)
        meas_form.addRow("Đo Y thước kẹp (mm)", self.lab_meas_y_edit)
        meas_form.addRow("Đo Z thước kẹp (mm)", self.lab_meas_z_edit)
        meas_form.addRow("Lỗ ống vừa nhất", self.lab_bore_index_combo)
        meas_form.addRow("Đo đường kính lỗ (mm)", self.lab_meas_bore_edit)
        meas_form.addRow("Khe mặt răng vừa nhất", self.lab_best_tooth_gap_edit)

        self.lab_profile_combo = qt.QComboBox()
        _qt_set_combo_compact(self.lab_profile_combo)
        self.lab_profile_combo.addItem("Chưa chọn hồ sơ (bsr_observed)", "")
        meas_form.addRow("Hồ sơ nhựa đang dùng", self.lab_profile_combo)

        lab_grid = qt.QGridLayout()
        _qt_set_compact_margins(lab_grid)
        self.lab_compute_btn = qt.QPushButton("Tính hồ sơ hiệu chuẩn")
        self.lab_save_profile_btn = qt.QPushButton("Lưu hồ sơ máy in")
        self.lab_load_profile_btn = qt.QPushButton("Mở hồ sơ máy in")
        self.lab_reset_btn = qt.QPushButton("Xóa kết quả đo")
        for idx, btn in enumerate(
            (
                self.lab_compute_btn,
                self.lab_save_profile_btn,
                self.lab_load_profile_btn,
                self.lab_reset_btn,
            )
        ):
            lab_grid.addWidget(btn, idx // 2, idx % 2)
        body_layout.addLayout(lab_grid)

        self.lab_summary_text = qt.QPlainTextEdit()
        _qt_set_editor_compact(self.lab_summary_text, min_height=96)
        _qt_set_text(
            self.lab_summary_text,
            "Chưa có số đo thước kẹp thực tế. Tạo và in mẫu hiệu chuẩn, đo X/Y/Z và độ khít "
            "rồi nhập tay để tính hồ sơ offset máy in/nhựa.",
        )
        body_layout.addWidget(self.lab_summary_text)

        _qt_connect_signal(
            self.lab_coupon_type_combo, "currentIndexChanged", "currentIndexChanged(int)",
            self._invalidate_lab_coupon, self._local_signals,
        )
        for spin in (self.lab_sleeve_od_spin, self.lab_nominal_gap_spin, self.lab_bar_mm_spin):
            _qt_connect_signal(
                spin, "valueChanged", "valueChanged(double)",
                self._on_lab_nominal_changed, self._local_signals,
            )
        for edit in (
            self.lab_printer_edit,
            self.lab_resin_edit,
            self.lab_resin_lot_edit,
            self.lab_layer_um_edit,
            self.lab_meas_x_edit,
            self.lab_meas_y_edit,
            self.lab_meas_z_edit,
            self.lab_meas_bore_edit,
            self.lab_best_tooth_gap_edit,
        ):
            if hasattr(edit, "textChanged"):
                _qt_connect_signal(
                    edit, "textChanged", "textChanged(QString)",
                    self._invalidate_lab_draft_profile, self._local_signals,
                )
        _qt_connect_signal(
            self.lab_bore_index_combo, "currentIndexChanged", "currentIndexChanged(int)",
            self._invalidate_lab_draft_profile, self._local_signals,
        )
        _qt_connect_signal(
            self.lab_profile_combo, "currentIndexChanged", "currentIndexChanged(int)",
            lambda _i=0: self.on_select_calibration_profile(), self._local_signals,
        )
        _qt_connect_signal(
            self.lab_gen_coupon_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_generate_calibration_coupon(), self._local_signals,
        )
        _qt_connect_signal(
            self.lab_export_stl_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_export_calibration_coupon_stl(), self._local_signals,
        )
        _qt_connect_signal(
            self.lab_compute_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_compute_calibration_profile(), self._local_signals,
        )
        _qt_connect_signal(
            self.lab_save_profile_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_save_calibration_profile(), self._local_signals,
        )
        _qt_connect_signal(
            self.lab_load_profile_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_load_calibration_profile(), self._local_signals,
        )
        _qt_connect_signal(
            self.lab_reset_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_reset_lab_measurements(), self._local_signals,
        )
        self._sync_lab_buttons()

    # --- hành động (gọi được cả khi không có Qt: trả thông điệp) ---------
    def _selected_id(self) -> Optional[int]:
        st = self._ensure_step()
        if self.window_combo is None:
            return st.windows[-1].window_id if st.windows else None
        idx = _qt_combo_index(self.window_combo)
        if idx < 0:
            return st.windows[-1].window_id if st.windows else None
        return st.windows[idx].window_id if 0 <= idx < len(st.windows) else None

    def active_window_drafts(self) -> Tuple[Any, ...]:
        """Return detached copies of active draft inspection windows for GuideExportPanel."""
        st = getattr(self, "step", None)
        if st is None:
            return ()
        wins = getattr(st, "windows", None)
        return tuple(deepcopy(wins)) if wins else ()

    def _sync_guide_peer(self) -> None:
        provider = getattr(self, "guide_provider", None)
        if not callable(provider):
            return
        try:
            guide = provider()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("GuideWindowPanel._sync_guide_peer: guide_provider failed (%s)", type(exc).__name__)
            return
        if guide is not None and getattr(guide, "window_panel", None) is not self:
            try:
                guide.window_panel = self
            except (AttributeError, RuntimeError, TypeError) as exc:
                _LOGGER.debug("GuideWindowPanel._sync_guide_peer: attach window_panel skipped (%s)", type(exc).__name__)

    def _changed(self) -> None:
        # Successful window edits already invalidate the step and remove its node.
        self._discard_preview()
        self._sync_guide_peer()
        if self.on_change is not None:
            self.on_change()
        else:
            provider = getattr(self, "guide_provider", None)
            guide = provider() if callable(provider) else None
            refresh_fn = getattr(guide, "refresh", None)
            if callable(refresh_fn):
                refresh_fn()

    def _report(self, msg: str) -> str:
        if self.info_text is not None:
            self.refresh(extra=msg)
        return msg

    def _live(self):
        guide = self.guide_provider()
        if guide is None:
            return None
        session = getattr(guide, "session", None)
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        if (
            session is None
            or getattr(session, "demo_bundle", None) is None
            or getattr(layers, "mode", None) != "clinician"
            or getattr(gate, "is_intake_blocked", None) is not False
        ):
            raise GuideWindowStepError("Nạp ca và mở chế độ bác sĩ trước khi chỉnh máng")
        if is_ai_actor(self._actor(guide)):
            raise WorkflowGateError("AI/agent hoặc người dùng chưa định danh không được chỉnh cửa sổ hoặc dựng máng")
        is_real = getattr(session, "is_real_case", None)
        if not (callable(is_real) and is_real() is True):
            self._require_window_gate(guide, None)
            return None
        step_avail = getattr(session, "step_available", None)
        if callable(step_avail) and step_avail(7) is not True:
            raise WorkflowGateError("Bước 7 chưa mở khóa — cần duyệt các bước trước.")
        if session.current_real_pose() is None:
            raise GuideWindowStepError("Đặt implant ở Bước 7 trước khi tạo cửa sổ")
        return guide

    def _mark(self):
        import slicer
        try:
            guide = self._live()
            if guide is None:
                raise GuideWindowStepError("Chọn IOS đã ghép")
            line = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", "IVN_WindowAxis")
            line.SetSaveWithScene(False)
            self.reference_line.setCurrentNode(line)
            guide._place.setCurrentNode(line)
            guide._place.setPlaceModePersistency(False)
            guide._place.setPlaceModeEnabled(True)
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            self._report(_sanitize_ui_status_text(str(exc)))

    def _implant(self, guide):
        fdi = int(_qt_combo_data(self.implant_combo, 0) or 0)
        confirmed = guide.session.real_fdi_confirmed
        jaw = guide.session.demo_bundle.pathway
        if (not fdi or (confirmed is not None and fdi != confirmed)
                or (fdi < 30) != (jaw == "maxilla")):
            raise GuideWindowStepError("Chọn FDI implant đúng hàm và khớp vị trí đã xác nhận")
        return fdi

    def _reference(self, guide):
        node = self.reference_line.currentNode()
        if node is None or node.GetNumberOfControlPoints() != 2:
            raise GuideWindowStepError("Chấm hai mốc qua tâm cửa sổ trên răng đối chứng")
        return self.step.reference(self._implant(guide), int(_qt_combo_data(self.tooth_combo, 0) or 0),
                                   points_from_markups_node(node, minimum=2),
                                   guide.session.current_real_pose().axis_lps)

    def on_add(self) -> str:
        st = self._ensure_step()
        try:
            guide = self._live()
            ctx = self._reference(guide) if guide else self.context_provider()
            if ctx.teeth:
                tooth = ctx.teeth[0]
                center = tuple(0.5 * (a + b) for a, b in zip(tooth.mesial_lps, tooth.distal_lps))
            else:
                center = ctx.footprint.origin_lps
            d = st.add_window(center, x_axis_lps=tooth.distal_lps - tooth.mesial_lps if guide else ctx.window_x_axis_lps,
                              up_axis_lps=ctx.insertion_axis_lps, fdi=tooth.fdi if guide else None,
                              size_mm=[float(_qt_value(sp)) for sp in self.size_spins] or None)
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            return self._report(_sanitize_ui_status_text(f"LỖI: {exc}"))
        self._changed()
        return self._report(f"Đã thêm cửa sổ #{d.window_id}. Xem trước để kiểm tra.")

    def on_apply_size(self) -> str:
        st = self._ensure_step()
        try:
            self._live()
            wid = self._selected_id()
            if wid is None:
                return self._report("Chưa có cửa sổ")
            st.set_size(wid, [float(_qt_value(sp)) for sp in self.size_spins])
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            return self._report(_sanitize_ui_status_text(f"LỖI: {exc}"))
        self._changed()
        return self._report(f"Đã đổi kích thước cửa sổ #{wid}")

    def on_remove(self) -> str:
        st = self._ensure_step()
        try:
            self._live()
            wid = self._selected_id()
            if wid is None:
                return self._report("Chưa có cửa sổ")
            st.remove_window(wid)
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            return self._report(_sanitize_ui_status_text(f"LỖI: {exc}"))
        self._changed()
        return self._report(f"Đã xóa cửa sổ #{wid}")

    def on_auto(self) -> str:
        st = self._ensure_step()
        try:
            guide = self._live()
            ctx = self._reference(guide) if guide else self.context_provider()
            implant = self._implant(guide) if guide else (int(_qt_combo_data(self.implant_combo, 0) or 0) if self.widget else 47)
            out = st.auto_generate(ctx, implant_fdi=(implant,), every_x_tooth=int(_qt_value(self.every_spin)) if self.widget else None)
        except (GuideError, GuideWindowStepError, WorkflowGateError) as exc:
            return self._report(_sanitize_ui_status_text(f"LỖI: {exc}"))
        self._changed()
        return self._report(f"Tự sinh {len(out)} cửa sổ theo FDI (ESTIMATED, cần bác sĩ kiểm tra)")

    @staticmethod
    def _actor(guide: Any) -> str:
        fn = getattr(guide, "_export_actor", None)
        if callable(fn):
            return str(fn())
        provider = getattr(guide, "actor_provider", None)
        return str(provider()) if callable(provider) else ""

    @staticmethod
    def _current_plan(guide: Any) -> Any:
        pose = guide.session.current_real_pose()
        if pose is None or not callable(getattr(pose, "to_plan", None)):
            raise WorkflowGateError("Thiếu vị trí implant hợp lệ ở Bước 7 trước khi dựng hoặc xuất STL")
        return pose.to_plan()

    @staticmethod
    def _require_same_plan(plan_a: Any, plan_b: Any) -> None:
        if plan_a is None or plan_b is None:
            raise WorkflowGateError("Thiếu kế hoạch implant khi kiểm tra xuất STL")
        try:
            pose_a = EditPose.from_pose(plan_a)
            pose_b = EditPose.from_pose(plan_b)
        except (AttributeError, TypeError, ValueError, PlacementEditError) as exc:
            raise WorkflowGateError("Kế hoạch implant không hợp lệ khi kiểm tra xuất STL") from exc
        if not pose_a.same_as(pose_b):
            raise WorkflowGateError("Vị trí hoặc kích thước implant đã thay đổi so với bản xem trước")
        ka = getattr(plan_a, "implant_kind", None)
        kb = getattr(plan_b, "implant_kind", None)
        if ka is not None and kb is not None and ka != kb:
            raise WorkflowGateError("Loại implant đã thay đổi so với bản xem trước")

    def _require_window_gate(self, guide: Any, plan: Any) -> None:
        session = getattr(guide, "session", None)
        if session is None:
            raise WorkflowGateError("Thiếu phiên làm việc để kiểm tra cổng duyệt xuất STL")
        if chairside_export.approval_required(session):
            req_multi = getattr(guide, "_require_multi_sleeve_allowed", None)
            if callable(req_multi):
                req_multi(primary_plan=plan)
            else:
                drafts = getattr(session, "multi_implant_drafts", ()) or ()
                if isinstance(drafts, (tuple, list)) and len(drafts) > 1:
                    raise WorkflowGateError("BLOCKED: trụ phụ chưa được duyệt Bước 8")
        actor = self._actor(guide)
        chairside_export.require_export(session, actor, plan=plan)
        if chairside_export.approval_required(session):
            chairside_export.require_plan_matches_approved(session, plan)

    def _window_edit_block_reason(self) -> Optional[str]:
        guide = self.guide_provider()
        if guide is None:
            return None
        session = getattr(guide, "session", None)
        if session is None:
            return "Thiếu phiên làm việc hợp lệ trước khi chỉnh hoặc dựng máng."
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        if (
            getattr(session, "demo_bundle", None) is None
            or getattr(layers, "mode", None) != "clinician"
            or getattr(gate, "is_intake_blocked", None) is not False
        ):
            return "Cần chế độ bác sĩ và hồ sơ không bị khóa QC trước khi chỉnh hoặc dựng máng."
        if is_ai_actor(self._actor(guide)):
            return "AI/agent hoặc người dùng chưa định danh không được chỉnh cửa sổ hoặc dựng máng."
        is_real = getattr(session, "is_real_case", None)
        if not (callable(is_real) and is_real() is True):
            return "Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ."
        step_avail = getattr(session, "step_available", None)
        if callable(step_avail) and step_avail(7) is not True:
            return "Bước 7 chưa mở khóa — cần duyệt các bước trước."
        pose_fn = getattr(session, "current_real_pose", None)
        if (pose_fn() if callable(pose_fn) else None) is None:
            return "Đặt implant ở Bước 7 trước khi tạo hoặc chỉnh cửa sổ."
        return None

    def _approval_block_reason(self) -> Optional[str]:
        guide = self.guide_provider()
        if guide is None:
            return None
        session = getattr(guide, "session", None)
        if session is None:
            return "Thiếu phiên làm việc hợp lệ trước khi chỉnh hoặc dựng máng."
        layers = getattr(session, "layers", None)
        gate = getattr(session, "gate", None)
        if (
            getattr(session, "demo_bundle", None) is None
            or getattr(layers, "mode", None) != "clinician"
            or getattr(gate, "is_intake_blocked", None) is not False
        ):
            return "Cần chế độ bác sĩ và hồ sơ không bị khóa QC trước khi dựng/xuất máng."
        if is_ai_actor(self._actor(guide)):
            return "AI/agent hoặc người dùng chưa định danh không được dựng hoặc xuất máng."
        is_real = getattr(session, "is_real_case", None)
        if not (callable(is_real) and is_real() is True):
            if chairside_export.approval_required(session):
                can_export = getattr(gate, "can_export_report", None)
                if not (callable(can_export) and can_export() is True):
                    return "Chưa duyệt đủ Bước 8/9: cần đo an toàn và duyệt đủ Bước 8/9 trước khi dựng hoặc xuất STL."
            return "Cần ca mẫu, vị trí implant hiện hành và chế độ bác sĩ trước khi dựng hoặc xuất máng có cửa sổ."
        pose_fn = getattr(session, "current_real_pose", None)
        pose = pose_fn() if callable(pose_fn) else None
        if pose is None:
            return "Chưa có vị trí implant ở Bước 7 trước khi dựng hoặc xuất STL."
        if not chairside_export.approval_required(session):
            return None
        clinic_approved = getattr(guide, "_clinic_preview_approved", None)
        if callable(clinic_approved) and clinic_approved() is not True:
            return "Ca phòng khám chưa duyệt Bước 8/9: cần đo an toàn và duyệt đủ Bước 8/9 trước khi dựng hoặc xuất STL."
        can_export = getattr(gate, "can_export_report", None)
        if not (callable(can_export) and can_export() is True):
            return "Chưa duyệt đủ Bước 8/9: cần đo an toàn và duyệt đủ Bước 8/9 trước khi dựng hoặc xuất STL."
        try:
            plan = pose.to_plan() if callable(getattr(pose, "to_plan", None)) else pose
            chairside_export.require_plan_matches_approved(session, plan)
        except WorkflowGateError as exc:
            return _sanitize_ui_status_text(str(exc))
        return None

    def _sync(self) -> Optional[str]:
        edit_reason = self._window_edit_block_reason()
        reason = self._approval_block_reason()
        busy = self._job is not None
        can_edit = not busy and edit_reason is None
        for btn_name in ("mark_btn", "add_btn", "apply_btn", "remove_btn", "auto_btn"):
            btn = getattr(self, btn_name, None)
            if btn is not None and hasattr(btn, "setEnabled"):
                btn.setEnabled(can_edit)
        if self.build_btn is not None:
            self.build_btn.setEnabled(can_edit and reason is None)
        if self.export_btn is not None:
            self.export_btn.setEnabled(can_edit and reason is None and self._draft is not None)
        return reason or edit_reason

    def on_build(self) -> str:
        st = self._ensure_step()
        if self._job is not None:
            return "Đang dựng máng"
        self._clear()
        try:
            guide = self._live()
            if guide:
                plan = self._current_plan(guide)
                self._require_window_gate(guide, plan)
                if not st.windows:
                    raise GuideWindowStepError("Cần ít nhất một cửa sổ")
                if not guide._auto_mode() or guide._using_suggestion():
                    raise GuideWindowStepError("Cần IOS đã ghép và viền tự động theo pose ở Bước 7")
                if guide._insertion_error:
                    raise GuideWindowStepError(guide._insertion_error)
                teeth, jaw = guide._teeth_and_jaw(guide.session.demo_bundle, plan)
                settings = GuidePipelineSettings(jaw, guide._opt("undercut", 0.5), guide._opt("eps", 0.05),
                                                 guide._opt("spacing", 0.23), 1e-6, 1., thin_opening=True)
                mesh = tuple(a.copy() for a in guide._registered_mesh())
                stop = None
                if self.drill_stop_check is not None and _qt_checked(self.drill_stop_check):
                    if (
                        self.stop_kit is None
                        or _qt_combo_index(self.stop_kit) != 1
                        or chairside_export.approval_required(guide.session)
                        or not guide._drill_available()
                    ):
                        raise GuideWindowStepError("Cần chọn kit cữ hợp lệ cho ca mẫu")
                    stop = simulated_window_stop(plan, mesh[0], teeth, settings.spacing_mm)
                self._preview_key = self._key(guide)
                self._build_plan = plan
                self._watch_inputs(guide)
                self._job = guide._executor.submit(st.prepare_inspection, mesh, plan, teeth, settings, guide._options(),
                                                   deepcopy(st.windows), self._implant(guide),
                                                   float(_qt_value(self.clearance_spin)), float(_qt_value(self.wall_spin)),
                                                   float(_qt_value(self.arch_margin_spin)), stop)
                if getattr(self, "_timer", None) is not None:
                    self._timer.start()
                if self.build_btn is not None:
                    self.build_btn.setEnabled(False)
                return self._report("Đang dựng máng có cửa sổ…")
            context = self.context_provider()
            if self.drill_stop_check is not None and _qt_checked(self.drill_stop_check) and context.drill_stop is None:
                raise GuideWindowStepError("Thiếu kit cữ trong dữ liệu dựng máng")
            res = st.build(context, minimum_clearance_mm=float(_qt_value(self.clearance_spin))
                           if self.widget else 0.)
            st.show_in_scene(res)
        except Exception as exc:
            return self._fail(exc)
        return self._report("Đã dựng máng NHÁP (chưa duyệt)")

    def _key(self, guide):
        return (guide._export_key(), self.step.revision, self._implant(guide),
                float(_qt_value(self.clearance_spin)), float(_qt_value(self.wall_spin)), float(_qt_value(self.arch_margin_spin)),
                _qt_checked(self.drill_stop_check) if self.drill_stop_check is not None else False,
                _qt_combo_index(self.stop_kit) if self.stop_kit is not None else None)

    def _watch_inputs(self, guide):
        """Watch only while a draft or job exists. The editor can drag and undo
        within one event loop turn, so a timer alone cannot catch both events.
        """
        self._unwatch()

        def connect(widget, signature):
            widget.connect(signature, self._preview_input_changed)
            self._signals.append((widget, signature))

        for field, _ in guide.fields.values():
            connect(field, "textChanged(QString)")
        for spin in (*guide.direction_spins, *guide.margins):
            connect(spin, "valueChanged(double)")
        for combo in (guide.insertion_mode, guide.opening_side,
                      getattr(self._host, "_mode_combo", None), getattr(self._host, "_workflow_combo", None)):
            if combo is not None:
                connect(combo, "currentIndexChanged(int)")
        for toggle in (guide.decimate_check, guide.hugging_check):
            connect(toggle, "toggled(bool)")
        for picker in (guide.direction, guide.ios, guide.rim, guide.implant_axis, guide.window, guide.gingival_marks):
            connect(picker, "currentNodeChanged(vtkMRMLNode*)")

        def observe(node, event, callback):
            if node is not None and hasattr(node, event):
                self._observers.append((node, node.AddObserver(getattr(node, event), callback)))

        editor = getattr(getattr(self._host, "implant_edit_panel", None), "editor", None)
        scene = getattr(editor, "scene", None)
        observe(getattr(scene, "transform_node", None), "TransformModifiedEvent", self._preview_input_changed)
        observe(getattr(scene, "model_node", None), "MeshModifiedEvent", self._check_preview)
        for node in (self.reference_line.currentNode(), guide.direction.currentNode(), guide.gingival_marks.currentNode()):
            for event in ("PointModifiedEvent", "PointAddedEvent", "PointRemovedEvent", "PointPositionUndefinedEvent",
                          "PointPositionDefinedEvent", "TransformModifiedEvent"):
                observe(node, event, self._preview_input_changed)
        model = guide.ios_provider() if guide.ios_provider else None
        for event in ("MeshModifiedEvent", "TransformModifiedEvent"):
            observe(model, event, self._check_preview)

    def _unwatch(self, *_args):
        for node, tag in self._observers:
            try:
                node.RemoveObserver(tag)
            except (RuntimeError, ValueError, TypeError):
                pass
        self._observers.clear()
        for widget, signature in self._signals:
            try:
                widget.disconnect(signature, self._preview_input_changed)
            except (RuntimeError, ValueError, TypeError):
                pass
        self._signals.clear()

    def _check_preview(self, *_args):
        if self._preview_key is None:
            return
        try:
            guide = self._live()
            if guide is not None and self._preview_key == self._key(guide) and self._approval_block_reason() is None:
                return
        except (GuideError, WorkflowGateError, RuntimeError, ValueError, TypeError):
            pass
        self._preview_input_changed()

    def _preview_input_changed(self, *_args: Any) -> None:
        if (self._preview_key is not None or self._draft is not None
                or (self.step is not None and self.step.preview_node is not None)):
            self._clear()
            # Do not rebuild the window selector or overwrite pending size edits.
            self._show_summary("Thông số đã đổi. Cần xem trước lại.")

    def _discard_preview(self):
        self._draft = self._preview_key = self._build_plan = self._target = self.last_directory = None
        if self._job is None and getattr(self, "_temp", None) is not None:
            self._temp.cleanup()
            self._temp = None
        self._unwatch()
        if self.export_btn is not None:
            try:
                self.export_btn.setEnabled(False)
            except (RuntimeError, ValueError, TypeError):
                pass
        if self.widget is not None and self._job is None and getattr(self, "_timer", None) is not None:
            try:
                self._timer.stop()
            except (RuntimeError, ValueError, TypeError):
                pass

    def dispose(self, *_args: Any) -> None:
        """Idempotently stop timer/worker, clean `.ivn-windows-*` staging, and detach all observers."""
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                _LOGGER.debug("GuideWindowPanel.dispose: stop timer skipped (%s)", type(exc).__name__)
        job, self._job = getattr(self, "_job", None), None
        extra_future = getattr(self, "_future", None)
        if hasattr(self, "_future"):
            self._future = None
        temp, self._temp = getattr(self, "_temp", None), None
        for fut in (job, extra_future):
            if fut is None:
                continue
            try:
                cancelled = bool(fut.cancel())
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("GuideWindowPanel.dispose: cancel future failed (%s)", type(exc).__name__)
                cancelled = False
            if temp is not None:
                is_done = False
                done_fn = getattr(fut, "done", None)
                if callable(done_fn):
                    try:
                        is_done = bool(done_fn())
                    except Exception as exc:  # noqa: BLE001
                        _LOGGER.debug("GuideWindowPanel.dispose: future.done() failed (%s)", type(exc).__name__)
                        is_done = False
                if cancelled or is_done:
                    try:
                        temp.cleanup()
                    except OSError as exc:
                        _LOGGER.debug("GuideWindowPanel.dispose: temp cleanup skipped (%s)", type(exc).__name__)
                    temp = None
                elif callable(getattr(fut, "add_done_callback", None)):
                    folder = temp
                    temp = None
                    try:
                        fut.add_done_callback(lambda _done, d=folder: d.cleanup())
                    except Exception as exc:  # noqa: BLE001
                        _LOGGER.debug("GuideWindowPanel.dispose: add_done_callback failed (%s)", type(exc).__name__)
                        try:
                            folder.cleanup()
                        except OSError as cleanup_exc:
                            _LOGGER.debug(
                                "GuideWindowPanel.dispose: fallback folder cleanup skipped (%s)",
                                type(cleanup_exc).__name__,
                            )
        if temp is not None:
            try:
                temp.cleanup()
            except OSError as exc:
                _LOGGER.debug("GuideWindowPanel.dispose: residual temp cleanup skipped (%s)", type(exc).__name__)
        self._discard_preview()
        _qt_disconnect_all(self._local_signals)
        self._stack_pin_plan = None
        self._stack_assembly = None
        self._stack_anti_rotation_proof = None
        self._stack_last_export = None
        self._lab_last_coupon = None
        self._lab_last_export = None
        self._lab_draft_profile = None
        self._lab_inputs_dirty = False
        if self.step is not None:
            try:
                self.step.invalidate()
            except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
                _LOGGER.debug("GuideWindowPanel.dispose: step.invalidate skipped (%s)", type(exc).__name__)
        self._build_plan = None
        self._target = None
        self._temp = None
        provider = getattr(self, "guide_provider", None)
        if callable(provider):
            try:
                guide = provider()
                if guide is not None and getattr(guide, "window_panel", None) is self:
                    guide.window_panel = None
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("GuideWindowPanel.dispose: detach window_panel skipped (%s)", type(exc).__name__)

    def _clear(self):
        self._discard_preview()
        self._ensure_step().invalidate()

    def _fail(self, exc):
        self._clear()
        safe_exc = _sanitize_ui_status_text(str(exc))
        self._ensure_step().last_error = safe_exc
        self._sync()
        return self._report(f"Không thể tạo máng có cửa sổ: {safe_exc}")

    def on_export(self) -> str:
        if self._job is not None:
            return "Đang xử lý"
        try:
            guide = self._live()
            if guide and chairside_export.is_clinic_case(guide.session):
                self._require_window_gate(guide, self._current_plan(guide))
            if self._draft is None or not guide or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Cần xem trước với các thông số hiện tại")
            plan = self._current_plan(guide)
            self._require_window_gate(guide, plan)
            if self._build_plan is None:
                if chairside_export.approval_required(guide.session):
                    raise WorkflowGateError("Thiếu kế hoạch đã kiểm duyệt khi dựng xem trước. Cần xem trước lại.")
            else:
                self._require_window_gate(guide, self._build_plan)
                self._require_same_plan(plan, self._build_plan)
            folder = (self.output_dir_provider() if self.output_dir_provider else
                      qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu STL nghiên cứu"))
            if not folder:
                return "Đã hủy"
            guide = self._live()
            if self._draft is None or not guide or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Dữ liệu đã thay đổi")
            live_plan = self._current_plan(guide)
            self._require_window_gate(guide, live_plan)
            self._require_same_plan(live_plan, plan)
            if self._build_plan is None:
                if chairside_export.approval_required(guide.session):
                    raise WorkflowGateError("Thiếu kế hoạch đã kiểm duyệt khi dựng xem trước. Cần xem trước lại.")
                self._build_plan = live_plan
            else:
                self._require_window_gate(guide, self._build_plan)
                self._require_same_plan(live_plan, self._build_plan)
            self._temp = TemporaryDirectory(prefix=".ivn-windows-", dir=folder)
            self._target = Path(folder) / f"guide-windows-{uuid4().hex}"
            self._job = guide._executor.submit(self._draft.write, Path(self._temp.name) / "inspection")
            if getattr(self, "_timer", None) is not None:
                self._timer.start()
            if self.export_btn is not None:
                self.export_btn.setEnabled(False)
            if self.build_btn is not None:
                self.build_btn.setEnabled(False)
            return self._report("Đang đo lỗ, độ dày và kiểm tra STL…")
        except Exception as exc:
            return self._fail(exc)

    def _poll(self):
        if self._job is not None and not self._job.done():
            return
        job, self._job = self._job, None
        if job is None and self._preview_key is None and self._draft is None:
            return
        try:
            guide = self._live()
            if guide is None or self._preview_key != self._key(guide):
                raise GuideWindowStepError("Đã đổi ca, pose hoặc thông số. Cần xem trước lại.")
            if job is None:
                return
            live_plan = self._current_plan(guide)
            self._require_window_gate(guide, live_plan)
            if self._build_plan is None:
                if chairside_export.approval_required(guide.session):
                    raise WorkflowGateError("Thiếu kế hoạch đã kiểm duyệt khi dựng máng. Cần xem trước lại.")
            else:
                self._require_window_gate(guide, self._build_plan)
                self._require_same_plan(live_plan, self._build_plan)
            result = job.result()
            st = self._ensure_step()
            if self._draft is None:
                self._draft = result
                st.last_result = result.prepared.guide
                st.show_in_scene()
                self._report("Đã xem trước máng nháp. Xuất và đo STL để kiểm tra lỗ xuyên.")
            else:
                guide = self._live()
                if guide is None or self._preview_key != self._key(guide):
                    raise GuideWindowStepError("Đã đổi ca, pose hoặc thông số. Cần xem trước lại.")
                live_plan = self._current_plan(guide)
                self._require_window_gate(guide, live_plan)
                if self._build_plan is None:
                    if chairside_export.approval_required(guide.session):
                        raise WorkflowGateError("Thiếu kế hoạch đã kiểm duyệt khi xuất STL.")
                else:
                    self._require_window_gate(guide, self._build_plan)
                    self._require_same_plan(live_plan, self._build_plan)
                if self._target is None or self._temp is None:
                    raise GuideWindowStepError("Thiếu thư mục tạm hoặc đích xuất STL")
                if self._target.exists() or self._target.is_symlink():
                    raise GuideWindowStepError("Thư mục xuất đã tồn tại")
                target = self._target
                (Path(self._temp.name) / "inspection").rename(target)
                self._target = None
                self.last_directory = target
                st.last_export = result
                self._report(f"Đã xuất bản nghiên cứu {target.name}")
            self._sync()
        except Exception as exc:
            self._fail(exc)
        finally:
            if job is not None:
                if getattr(self, "_temp", None) is not None:
                    self._temp.cleanup()
                    self._temp = None
                self._target = None
                self._sync()

    def _on_select(self) -> None:
        st = self._ensure_step()
        wid = self._selected_id()
        if wid is None or not self.size_spins:
            return
        for w in st.windows:
            if w.window_id == wid:
                for sp, v in zip(self.size_spins, w.size_mm):
                    sp.blockSignals(True)
                    sp.setValue(v)
                    sp.blockSignals(False)

    def refresh(self, extra: str = "") -> None:
        self._sync_guide_peer()
        self._check_preview()
        reason = self._sync()
        if self.widget is None:
            return
        st = self._ensure_step()
        self.window_combo.blockSignals(True)
        self.window_combo.clear()
        for w in st.windows:
            self.window_combo.addItem(f"Cửa sổ #{w.window_id} ({w.source}, FDI {w.fdi or '—'})")
        if st.windows:
            self.window_combo.setCurrentIndex(len(st.windows) - 1)
        self.window_combo.blockSignals(False)
        if not st.windows:
            for sp, v in zip(self.size_spins, st.default_size()):
                sp.setValue(v)
        self._on_select()
        self._show_summary(extra, gate_reason=reason)
        self._sync_lab_buttons()

    def _show_summary(self, extra: str, *, gate_reason: Optional[str] = None) -> None:
        if self.info_text is None:
            return
        lines = self._ensure_step().summary_lines()
        if gate_reason is None:
            gate_reason = self._approval_block_reason()
        if gate_reason and gate_reason not in extra:
            lines.append(gate_reason)
        if extra:
            lines.append(extra)
        self.info_text.setPlainText("\n".join(lines))

    # --- 3D-Printer Guide Fit Calibrator (DoD #12, ivn.guide_fit_calibrator) ---
    def active_calibration_profile(self) -> Optional[PrinterCalibrationProfile]:
        return self._active_calibration_profile

    def active_calibration_coupon(self) -> Optional[CalibrationCoupon]:
        return self._lab_last_coupon

    def _lab_report(self, status_msg: str, lines: Sequence[str]) -> str:
        safe_status = _sanitize_ui_status_text(status_msg)
        safe_lines = [_sanitize_ui_status_text(line) for line in lines]
        _qt_set_text(self.lab_status_label, safe_status)
        _qt_set_text(self.lab_summary_text, "\n".join(safe_lines))
        return safe_status

    def _invalidate_lab_coupon(self, *_args: Any) -> None:
        self._lab_last_coupon = None
        self._lab_last_export = None
        self._sync_lab_buttons()

    def _invalidate_lab_draft_profile(self, *_args: Any) -> None:
        self._lab_draft_profile = None
        self._lab_inputs_dirty = True
        self._sync_lab_buttons()

    def _on_lab_nominal_changed(self, *_args: Any) -> None:
        self._lab_last_coupon = None
        self._lab_last_export = None
        self._lab_draft_profile = None
        self._lab_inputs_dirty = True
        self._sync_lab_buttons()

    def _sync_lab_buttons(self) -> None:
        _qt_set_enabled(self.lab_export_stl_btn, self._lab_last_coupon is not None)
        can_save = (self._lab_draft_profile is not None) or (
            self._active_calibration_profile is not None and not self._lab_inputs_dirty
        )
        _qt_set_enabled(self.lab_save_profile_btn, can_save)

    @staticmethod
    def _lab_profile_key(profile: PrinterCalibrationProfile) -> str:
        if profile.resin_lot_id:
            return f"{profile.profile_id}::{profile.resin_lot_id}"
        return profile.profile_id

    @staticmethod
    def _lab_profile_label(profile: PrinterCalibrationProfile) -> str:
        printer = _sanitize_ui_status_text(profile.printer_model)
        resin = _sanitize_ui_status_text(profile.resin_name)
        lot = f" · lô {_sanitize_ui_status_text(profile.resin_lot_id)}" if profile.resin_lot_id else ""
        return f"{printer} · {resin}{lot} ({profile.layer_height_um:.0f} µm)"

    def _refresh_lab_profile_combo(self, selected_key: str = "") -> None:
        combo = self.lab_profile_combo
        if combo is None:
            return
        _qt_block_signals(combo, True)
        combo.clear()
        combo.addItem("Chưa chọn hồ sơ (bsr_observed)", "")
        for pkey, prof in sorted(self._lab_profiles.items()):
            combo.addItem(self._lab_profile_label(prof), pkey)
        if selected_key:
            _qt_set_combo_data(combo, selected_key)
        elif hasattr(combo, "setCurrentIndex"):
            combo.setCurrentIndex(0)
        _qt_block_signals(combo, False)

    def on_generate_calibration_coupon(self) -> str:
        coupon_type = str(_qt_combo_data(self.lab_coupon_type_combo, "sleeve_fit_coupon"))
        sleeve_od = (
            float(_qt_value(self.lab_sleeve_od_spin, 5.0))
            if self.lab_sleeve_od_spin is not None
            else 5.0
        )
        nom_gap = (
            float(_qt_value(self.lab_nominal_gap_spin, 0.15))
            if self.lab_nominal_gap_spin is not None
            else 0.15
        )
        bar_mm = (
            float(_qt_value(self.lab_bar_mm_spin, DEFAULT_REFERENCE_BAR_MM))
            if self.lab_bar_mm_spin is not None
            else DEFAULT_REFERENCE_BAR_MM
        )
        try:
            if coupon_type == "sleeve_fit_coupon":
                coupon = generate_sleeve_fit_coupon(sleeve_od, bore_deltas_mm=DEFAULT_BORE_DELTAS_MM)
            elif coupon_type == "tooth_offset_gauge":
                coupon = generate_tooth_offset_gauge(
                    nominal_gap_mm=nom_gap,
                    reference_bar_mm=bar_mm,
                )
            else:
                raise GuideFitCalibratorError("Loại mẫu hiệu chuẩn không hợp lệ.")
        except (GuideFitCalibratorError, TypeError, ValueError) as exc:
            self._lab_last_coupon = None
            self._lab_last_export = None
            self._sync_lab_buttons()
            return self._lab_report(
                f"LỖI tạo mẫu hiệu chuẩn: {exc}",
                [_LAB_BADGE_VI, f"Không thể tạo mẫu hiệu chuẩn: {exc}"],
            )
        self._lab_last_coupon = coupon
        self._lab_last_export = None
        self._sync_lab_buttons()
        return self._lab_report(
            f"Đã tạo mẫu {coupon.coupon_type} (genus={coupon.genus}, kín nước)",
            _format_coupon_lines(coupon),
        )

    def on_export_calibration_coupon_stl(self, out_path: Optional[Any] = None) -> str:
        coupon = self._lab_last_coupon
        if coupon is None:
            return self._lab_report(
                "Chưa có mẫu hiệu chuẩn để xuất STL",
                [_LAB_BADGE_VI, "Hãy bấm 'Tạo mẫu hiệu chuẩn' trước khi xuất STL."],
            )
        target = out_path
        if target is None:
            if callable(self.lab_output_path_provider):
                target = self.lab_output_path_provider()
            elif qt is not None and hasattr(qt, "QFileDialog") and hasattr(qt.QFileDialog, "getSaveFileName"):
                default_name = f"{coupon.coupon_type}.stl"
                target = _qt_extract_dialog_path(
                    qt.QFileDialog.getSaveFileName(
                        self.widget,
                        "Lưu STL mẫu hiệu chuẩn máy in 3D (zero PHI)",
                        default_name,
                        "STL (*.stl)",
                    )
                )
        if not target:
            return self._lab_report(_LAB_BADGE_VI, ["Đã hủy xuất STL mẫu hiệu chuẩn."])
        try:
            meta = export_calibration_coupon_stl(coupon, target)
        except (GuideFitCalibratorError, TypeError, ValueError) as exc:
            return self._lab_report(
                f"LỖI xuất STL mẫu: {exc}",
                [_LAB_BADGE_VI, f"Không thể xuất STL mẫu hiệu chuẩn: {exc}"],
            )
        self._lab_last_export = meta
        return self._lab_report(
            f"Đã xuất STL {meta['file_name']} (zero PHI)",
            [
                _LAB_BADGE_VI,
                f"Tệp: {meta['file_name']} ({meta['byte_size']} byte, {meta['n_faces']} mặt)",
                f"SHA-256: {meta['sha256']}",
                f"Header: {meta['header']}",
                "Bước tiếp: In mẫu, rửa IPA/ủ UV chuẩn, đo bằng thước kẹp rồi nhập số đo thật.",
            ],
        )

    def on_compute_calibration_profile(self) -> str:
        try:
            printer_model = _qt_text(self.lab_printer_edit).strip()
            resin_name = _qt_text(self.lab_resin_edit).strip()
            if not printer_model:
                raise GuideFitCalibratorError("Chưa nhập tên máy in 3D.")
            if not resin_name:
                raise GuideFitCalibratorError("Chưa nhập tên loại nhựa (resin).")
            lot_raw = _qt_text(self.lab_resin_lot_edit).strip()
            resin_lot_id = lot_raw if lot_raw else None

            layer_um = _parse_decimal_text(_qt_text(self.lab_layer_um_edit), "độ dày lớp (µm)")
            meas_x = _parse_decimal_text(_qt_text(self.lab_meas_x_edit), "đo X thực tế (mm)")
            meas_y = _parse_decimal_text(_qt_text(self.lab_meas_y_edit), "đo Y thực tế (mm)")
            meas_z = _parse_decimal_text(_qt_text(self.lab_meas_z_edit), "đo Z thực tế (mm)")
            best_gap = _parse_decimal_text(_qt_text(self.lab_best_tooth_gap_edit), "khe răng vừa nhất (mm)")
            meas_bore = _parse_decimal_text(
                _qt_text(self.lab_meas_bore_edit),
                "đường kính lỗ đo được (mm)",
                required=False,
            )
            bore_idx_raw = _qt_combo_data(self.lab_bore_index_combo, None)
            bore_idx: Optional[int] = None
            if bore_idx_raw is not None and bore_idx_raw != "":
                if type(bore_idx_raw) is int:
                    bore_idx = bore_idx_raw
                elif isinstance(bore_idx_raw, str):
                    stripped_idx = bore_idx_raw.strip()
                    digits = stripped_idx[1:] if stripped_idx.startswith("-") else stripped_idx
                    if not (digits and digits.isascii() and digits.isdigit()):
                        raise GuideFitCalibratorError("Chỉ số lỗ vừa nhất không hợp lệ.")
                    bore_idx = int(stripped_idx)
                else:
                    raise GuideFitCalibratorError("Chỉ số lỗ vừa nhất không hợp lệ.")
            if bore_idx is None and meas_bore is None:
                raise GuideFitCalibratorError(
                    "Chưa chọn lỗ ống vừa nhất hoặc nhập đường kính lỗ đo thực tế. "
                    "Hệ thống không tự bịa kết quả lab."
                )

            sleeve_od = (
                float(_qt_value(self.lab_sleeve_od_spin, 5.0))
                if self.lab_sleeve_od_spin is not None
                else 5.0
            )
            bar_mm = (
                float(_qt_value(self.lab_bar_mm_spin, DEFAULT_REFERENCE_BAR_MM))
                if self.lab_bar_mm_spin is not None
                else DEFAULT_REFERENCE_BAR_MM
            )
            assert layer_um is not None and meas_x is not None and meas_y is not None
            assert meas_z is not None and best_gap is not None
            profile = compute_printer_calibration_profile(
                printer_model=printer_model,
                resin_name=resin_name,
                layer_height_um=layer_um,
                nominal_sleeve_od_mm=sleeve_od,
                measured_x_mm=meas_x,
                measured_y_mm=meas_y,
                measured_z_mm=meas_z,
                best_tooth_gap_mm=best_gap,
                nominal_bar_mm=bar_mm,
                best_fit_bore_index=bore_idx,
                bore_deltas_mm=DEFAULT_BORE_DELTAS_MM,
                measured_bore_diameter_mm=meas_bore,
                resin_lot_id=resin_lot_id,
            )
        except (GuideFitCalibratorError, TypeError, ValueError) as exc:
            self._lab_draft_profile = None
            self._lab_inputs_dirty = True
            self._sync_lab_buttons()
            return self._lab_report(
                f"Chưa tính được hồ sơ: {exc}",
                [_LAB_BADGE_VI, f"Từ chối tính hồ sơ hiệu chuẩn: {exc}"],
            )
        self._lab_draft_profile = profile
        self._lab_inputs_dirty = False
        self._sync_lab_buttons()
        return self._lab_report(
            f"Đã tính nháp hồ sơ: {profile.profile_id} (chưa lưu tệp, chưa duyệt)",
            _format_profile_lines(profile, is_draft=True),
        )

    def on_save_calibration_profile(self, out_path: Optional[Any] = None) -> str:
        if self._lab_draft_profile is None and self._lab_inputs_dirty:
            return self._lab_report(
                "Chưa tính lại hồ sơ hiệu chuẩn sau khi sửa số đo",
                [
                    _LAB_BADGE_VI,
                    "Thông số đo đã thay đổi — hãy bấm 'Tính hồ sơ hiệu chuẩn' trước khi lưu "
                    "(không tự lưu lại hồ sơ cũ).",
                ],
            )
        profile = self._lab_draft_profile or self._active_calibration_profile
        if profile is None:
            return self._lab_report(
                "Chưa có hồ sơ hiệu chuẩn để lưu",
                [_LAB_BADGE_VI, "Hãy nhập số đo thực tế và bấm 'Tính hồ sơ hiệu chuẩn' trước."],
            )
        target = out_path
        if target is None:
            if callable(self.lab_profile_save_path_provider):
                target = self.lab_profile_save_path_provider()
            elif qt is not None and hasattr(qt, "QFileDialog") and hasattr(qt.QFileDialog, "getSaveFileName"):
                target = _qt_extract_dialog_path(
                    qt.QFileDialog.getSaveFileName(
                        self.widget,
                        "Lưu hồ sơ hiệu chuẩn máy in 3D (JSON — zero PHI)",
                        f"{profile.profile_id}.json",
                        "JSON (*.json)",
                    )
                )
        if not target:
            return self._lab_report(_LAB_BADGE_VI, ["Đã hủy lưu hồ sơ máy in."])
        try:
            meta = save_printer_calibration_profile(profile, target)
        except (GuideFitCalibratorError, TypeError, ValueError) as exc:
            return self._lab_report(
                f"LỖI lưu hồ sơ máy in: {exc}",
                [_LAB_BADGE_VI, f"Không thể lưu hồ sơ hiệu chuẩn: {exc}"],
            )
        slot_key = self._lab_profile_key(profile)
        self._lab_profiles[slot_key] = profile
        self._active_calibration_profile = profile
        self._lab_draft_profile = None
        self._lab_inputs_dirty = False
        self._refresh_lab_profile_combo(slot_key)
        self._sync_lab_buttons()
        lines = [
            f"Đã lưu hồ sơ: {meta['file_name']} ({meta['byte_size']} byte)",
            f"SHA-256: {meta['sha256']}",
        ] + _format_profile_lines(profile, is_draft=False)
        return self._lab_report(
            f"Đã lưu hồ sơ {meta['file_name']} (approved=False)",
            lines,
        )

    def on_load_calibration_profile(self, in_path: Optional[Any] = None) -> str:
        source = in_path
        if source is None:
            if callable(self.lab_profile_load_path_provider):
                source = self.lab_profile_load_path_provider()
            elif qt is not None and hasattr(qt, "QFileDialog") and hasattr(qt.QFileDialog, "getOpenFileName"):
                source = _qt_extract_dialog_path(
                    qt.QFileDialog.getOpenFileName(
                        self.widget,
                        "Mở hồ sơ hiệu chuẩn máy in 3D (JSON)",
                        "",
                        "JSON (*.json)",
                    )
                )
        if not source:
            return self._lab_report(_LAB_BADGE_VI, ["Đã hủy mở hồ sơ máy in."])
        try:
            profile = load_printer_calibration_profile(source)
        except (GuideFitCalibratorError, TypeError, ValueError) as exc:
            return self._lab_report(
                f"LỖI mở hồ sơ máy in: {exc}",
                [_LAB_BADGE_VI, f"Không thể mở hồ sơ hiệu chuẩn: {exc}"],
            )
        slot_key = self._lab_profile_key(profile)
        self._lab_profiles[slot_key] = profile
        self._active_calibration_profile = profile
        self._lab_draft_profile = None
        self._lab_inputs_dirty = False
        self._refresh_lab_profile_combo(slot_key)
        self._sync_lab_buttons()
        return self._lab_report(
            f"Đã chọn hồ sơ {profile.profile_id} (draft_lab, chưa duyệt)",
            _format_profile_lines(profile, is_draft=False),
        )

    def on_select_calibration_profile(self, profile_id: Optional[str] = None) -> str:
        selected = (
            str(profile_id)
            if profile_id is not None
            else str(_qt_combo_data(self.lab_profile_combo, "") or "")
        )
        if not selected:
            self._active_calibration_profile = None
            self._sync_lab_buttons()
            return self._lab_report(
                _LAB_BADGE_VI,
                ["Chưa chọn hồ sơ máy in. Dùng tham số bsr_observed cho đến khi nạp/chọn hồ sơ lab."],
            )
        resolved_key = selected
        prof = self._lab_profiles.get(selected)
        if prof is None:
            matches = [(k, p) for k, p in self._lab_profiles.items() if p.profile_id == selected]
            if len(matches) == 1:
                resolved_key, prof = matches[0]
            elif len(matches) > 1:
                self._active_calibration_profile = None
                self._sync_lab_buttons()
                return self._lab_report(
                    "Có nhiều hồ sơ trùng mã (khác lô nhựa)",
                    [_LAB_BADGE_VI, "Hãy chọn đúng lô nhựa trực tiếp từ danh sách hồ sơ máy in."],
                )
        if prof is None:
            self._active_calibration_profile = None
            self._sync_lab_buttons()
            return self._lab_report(
                "Không tìm thấy hồ sơ hiệu chuẩn đã chọn",
                [_LAB_BADGE_VI, "Hồ sơ không tồn tại trong danh sách đang mở."],
            )
        self._active_calibration_profile = prof
        if self.lab_profile_combo is not None:
            _qt_block_signals(self.lab_profile_combo, True)
            _qt_set_combo_data(self.lab_profile_combo, resolved_key)
            _qt_block_signals(self.lab_profile_combo, False)
        self._sync_lab_buttons()
        return self._lab_report(
            f"Đang dùng hồ sơ {prof.profile_id} (approved=False)",
            _format_profile_lines(prof, is_draft=False),
        )

    def on_reset_lab_measurements(self) -> str:
        for edit in (
            self.lab_printer_edit,
            self.lab_resin_edit,
            self.lab_resin_lot_edit,
            self.lab_layer_um_edit,
            self.lab_meas_x_edit,
            self.lab_meas_y_edit,
            self.lab_meas_z_edit,
            self.lab_meas_bore_edit,
            self.lab_best_tooth_gap_edit,
        ):
            if edit is not None:
                _qt_block_signals(edit, True)
                _qt_set_text(edit, "")
                _qt_block_signals(edit, False)
        if self.lab_bore_index_combo is not None:
            _qt_block_signals(self.lab_bore_index_combo, True)
            if hasattr(self.lab_bore_index_combo, "setCurrentIndex"):
                self.lab_bore_index_combo.setCurrentIndex(0)
            _qt_block_signals(self.lab_bore_index_combo, False)
        self._lab_draft_profile = None
        self._lab_inputs_dirty = False
        self._sync_lab_buttons()
        return self._lab_report(
            _LAB_BADGE_VI,
            ["Đã xóa các ô đo thước kẹp tạm. Các hồ sơ đã lưu ra tệp không bị ảnh hưởng."],
        )
