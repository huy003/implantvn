"""A11-05: panel Qt "Cửa sổ kiểm tra máng" (thuần trình bày; mọi phép tính ở logic.guide_window_step / ivn.guide_window).

Nút "Thêm cửa sổ", spin box X/Y/Z, "Áp kích thước", "Xóa cửa sổ", "Tự sinh cửa sổ (mỗi 3 răng)", "Dựng máng nháp";
nhãn ESTIMATED / bsr_observed / cần bác sĩ duyệt luôn hiển thị. Không có nút duyệt: máng chỉ là nháp.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import logging
import math
import os
from pathlib import Path, PurePath
import stat
import sys
from tempfile import TemporaryDirectory
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from uuid import uuid4

from ivn.atomic_io import atomic_replace_with_retry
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
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_nested_payload
from ivn.stackable_guide_cad import (
    AntiRotationKeyProof,
    FixationPinPlanResult,
    StackableGuideAssembly,
    StackableGuideCADError,
    StackableGuideDesignConfig,
    design_stackable_guide_assembly,
    plan_fixation_anchor_pins,
    verify_anti_rotation_key,
)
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
_STACKABLE_SECTION_TITLE = "Máng phẫu thuật xếp tầng (Stackable Guide CAD)"
_LAB_SECTION_TITLE = "Hiệu chuẩn khe hở máy in 3D (Lab Offset)"
_STACKABLE_BADGE_VI = (
    "ESTIMATED | bsr_observed | Bản nháp tham khảo — cần bác sĩ xác nhận | RESEARCH ONLY"
)
_LAB_BADGE_VI = (
    "LAB_MEASURED | draft_lab | Không tự bịa số đo | Chưa duyệt lâm sàng"
)
_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400
_REDUCTION_Z_UNSET = -501.0
_REDUCTION_Z_UNSET_CUTOFF = -500.5

_SUPPORT_MODE_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("bone_supported", "Tựa xương (bone_supported)"),
    ("mucosa_supported", "Tựa niêm mạc (mucosa_supported)"),
    ("bone_mucosa_hybrid", "Lai xương–niêm mạc"),
)
_COUPLING_KIND_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("magnet_socket", "Hốc nam châm (magnet_socket)"),
    ("vertical_pin", "Chốt dọc (vertical_pin)"),
    ("dovetail_slot", "Rãnh đuôi én (dovetail_slot)"),
)
_COUPON_TYPE_ITEMS: Tuple[Tuple[str, str], ...] = (
    ("sleeve_fit_coupon", "Mẫu thử lỗ ống"),
    ("tooth_offset_gauge", "Thước khe răng & thanh chuẩn"),
)
_REASON_VI: Dict[str, str] = {
    "INFEASIBLE": "Không tìm được bộ chốt khả thi",
    "INSUFFICIENT_CORRIDOR_SPACE": "Không đủ hành lang đặt ≥3 chốt",
    "IMPLANT_CLEARANCE_BLOCKED": "Chốt bị vướng khoảng an toàn implant",
    "HAZARD_CLEARANCE_BLOCKED": "Chốt bị vướng mốc nguy hiểm (IAN/xoang/rễ)",
    "INTER_PIN_SPACING_BLOCKED": "Khoảng cách giữa các chốt quá hẹp",
    "TRIPOD_SPAN_INSUFFICIENT": "Độ trải chốt (tripod span) chưa đủ",
    "TRIPOD_AREA_INSUFFICIENT": "Diện tích tam giác chốt chưa đủ",
    "PIN_PLAN_INFEASIBLE": "Đề xuất chốt cố định không khả thi",
    "INTERLOCK_CLEARANCE_OUT_OF_RANGE": "Khe lắp ghép ngoài ngưỡng 0,05–0,15 mm",
    "INTERLOCK_LAYOUT_INFEASIBLE": "Không bố trí được khớp khóa tầng hợp lệ",
    "SLEEVE_TO_LUG_COLLISION": "Va chạm ống dẫn implant và vấu khóa tầng",
    "SLEEVE_TO_PIN_SLEEVE_COLLISION": "Va chạm ống dẫn implant và ống chốt",
    "SLEEVE_TO_SLEEVE_COLLISION": "Va chạm giữa hai ống dẫn implant",
    "SOCKET_TO_PIN_SLEEVE_COLLISION": "Va chạm hốc khóa tầng và ống chốt",
    "ANTI_ROTATION_KEY_FAILED": "Khóa chống xoay không đạt",
    "STACK_HEIGHT_BUDGET_EXCEEDED": "Tổng chiều cao chồng vượt giới hạn",
    "BONE_REDUCTION_CLEARANCE_VIOLATION": "Vi phạm khoảng hở mặt cắt hạ xương",
    "STACKABLE_QC_FAILED": "Kiểm định chéo stackable_guide_qc KHÔNG ĐẠT",
    "FIXATION_PIN_QC_FAILED": "Kiểm định chéo fixation_pin_qc KHÔNG ĐẠT",
    "REQUESTED_PIN_COUNT_REDUCED": "Số chốt giảm so với yêu cầu",
    "COLLINEAR_PIN_TRIPOD": "Các chốt gần thẳng hàng",
    "DISCONNECTED_SLEEVE_HOUSING": "Cảnh báo ống dẫn có thể tách khỏi nền",
}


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


def _is_os_root_symlink(path: Path) -> bool:
    if not path.is_absolute() or len(path.parts) != 2:
        return False
    if sys.platform == "darwin":
        return path.parts[1] in ("var", "tmp", "etc")
    if sys.platform.startswith("linux"):
        return path.parts[1] in ("bin", "sbin", "lib", "lib64")
    return False


def _is_symlink_or_reparse_point(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
    except OSError:
        return True
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    if int(getattr(st, "st_file_attributes", 0) or 0) & _FILE_ATTRIBUTE_REPARSE_POINT:
        return True
    if int(getattr(st, "st_reparse_tag", 0) or 0) != 0:
        return True
    return False


def _has_symlink_or_reparse_in_chain(path: Path) -> bool:
    raw_path = Path(os.fspath(path))
    base = Path(raw_path.anchor) if raw_path.is_absolute() else Path(os.getcwd())
    for ancestor in [base] + list(base.parents):
        if _is_os_root_symlink(ancestor):
            continue
        if _is_symlink_or_reparse_point(ancestor):
            return True
    cur = base
    start_parts = raw_path.parts[1:] if raw_path.is_absolute() else raw_path.parts
    for part in start_parts:
        if part in ("", "."):
            continue
        cur = cur / part
        if _is_os_root_symlink(cur):
            continue
        if _is_symlink_or_reparse_point(cur):
            return True
    abs_path = Path(os.path.abspath(os.fspath(raw_path)))
    for cur_abs in [abs_path] + list(abs_path.parents):
        if _is_os_root_symlink(cur_abs):
            continue
        if _is_symlink_or_reparse_point(cur_abs):
            return True
    return False


def _write_json_atomic(payload: Dict[str, Any], out_path: Union[str, os.PathLike, PurePath]) -> Dict[str, Any]:
    if isinstance(out_path, Path):
        raw_str = str(out_path)
        target = out_path
    elif isinstance(out_path, PurePath):
        raw_str = str(out_path)
        if os.name != "nt" and "\\" in raw_str:
            raise StackableGuideCADError("Đường dẫn không được chứa dấu '\\' trên hệ POSIX.")
        target = Path(raw_str) if os.name == "nt" else Path(out_path.as_posix())
    elif isinstance(out_path, (str, os.PathLike)):
        raw_str = os.fspath(out_path)
        if not isinstance(raw_str, str):
            raise StackableGuideCADError("Đường dẫn lưu tệp không hợp lệ.")
        target = Path(raw_str)
    else:
        raise StackableGuideCADError("Đường dẫn lưu tệp không hợp lệ.")

    if not raw_str.strip() or any(ord(ch) < 32 for ch in raw_str):
        raise StackableGuideCADError("Đường dẫn lưu tệp trống hoặc chứa ký tự không hợp lệ.")
    if os.name != "nt" and "\\" in raw_str:
        raise StackableGuideCADError("Đường dẫn không được chứa dấu '\\' trên hệ POSIX.")
    if target.suffix.lower() != ".json":
        raise StackableGuideCADError("Tệp bản nháp phải có phần mở rộng .json.")
    if _has_symlink_or_reparse_in_chain(target):
        raise StackableGuideCADError("Không ghi vào symlink hoặc reparse point.")
    if not target.parent.exists() or not target.parent.is_dir():
        raise StackableGuideCADError("Thư mục lưu không tồn tại.")
    if target.exists() and not target.is_file():
        raise StackableGuideCADError("Đích lưu không phải tệp thường.")

    try:
        validate_clean_nested_payload(payload, allow_iso_utc=True)
    except PhiF06GuardError as exc:
        raise StackableGuideCADError(str(exc)) from None

    encoded = (
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    sha256_hex = hashlib.sha256(encoded).hexdigest()
    try:
        with TemporaryDirectory(prefix=".ivn-stack-", dir=target.parent) as tmp_dir:
            staged = Path(tmp_dir) / "stackable_draft.json"
            with staged.open("wb") as fh:
                fh.write(encoded)
                fh.flush()
                os.fsync(fh.fileno())
            if _has_symlink_or_reparse_in_chain(target):
                raise StackableGuideCADError("Không ghi vào symlink hoặc reparse point.")
            atomic_replace_with_retry(staged, target)
    except StackableGuideCADError:
        raise
    except OSError:
        raise StackableGuideCADError("Không thể ghi tệp JSON bản nháp.") from None

    return {
        "file_name": target.name,
        "sha256": sha256_hex,
        "byte_size": int(len(encoded)),
    }


def _extract_stackable_context_value(ctx: Any, key: str, default: Any = None) -> Any:
    if isinstance(ctx, dict):
        return ctx.get(key, default)
    return getattr(ctx, key, default)


def _format_code_vi(code: str) -> str:
    clean = _sanitize_ui_status_text(str(code))
    label = _REASON_VI.get(clean)
    return f"{label} ({clean})" if label else clean


def _format_opt_mm(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{float(value):.{digits}f} mm"


def _format_pin_plan_lines(plan: FixationPinPlanResult) -> List[str]:
    lines = [
        _STACKABLE_BADGE_VI,
        f"Chốt cố định: {plan.status} ({plan.n_pins}/{plan.requested_pin_count} chốt) | draft_ai=True",
        (
            f"Khoảng hở min: implant={_format_opt_mm(plan.min_implant_clearance_mm)}, "
            f"nguy hiểm={_format_opt_mm(plan.min_hazard_clearance_mm)}, "
            f"giữa chốt={_format_opt_mm(plan.min_inter_pin_clearance_mm)}"
        ),
        (
            f"Phân bố tripod: span={_format_opt_mm(plan.tripod_span_mm)}, "
            f"area={'—' if plan.tripod_area_mm2 is None else f'{plan.tripod_area_mm2:.1f} mm²'}"
        ),
    ]
    for pin in plan.pins:
        lines.append(
            f"  • {_sanitize_ui_status_text(pin.pin_id)} ({_sanitize_ui_status_text(pin.station_label)}): "
            f"Ø{pin.pin_diameter_mm:.2f}×{pin.pin_length_mm:.1f} mm, "
            f"cách imp={_format_opt_mm(pin.min_implant_clearance_mm)}"
        )
    if plan.failure_reasons:
        lines.append("Lỗi: " + "; ".join(_format_code_vi(r) for r in plan.failure_reasons))
    if plan.warnings:
        lines.append("Cảnh báo: " + "; ".join(_format_code_vi(w) for w in plan.warnings))
    lines.append("Cần bác sĩ kiểm tra quỹ đạo chốt trên CBCT trước khi khoan/in.")
    return lines


def _format_anti_rotation_lines(proof: AntiRotationKeyProof) -> List[str]:
    verdict = "ĐẠT" if proof.anti_rotation_verified else "KHÔNG ĐẠT"
    lines = [
        f"Khóa chống xoay: {verdict} ({proof.n_interlocks} khớp, key kích thước={'có' if proof.has_size_index_key else 'không'})",
        (
            f"  • Xoay 180°: {'ĐÃ CHẶN' if proof.rotation_180_blocked else 'KHÔNG CHẶN'} "
            f"(lệch={proof.rotation_180_min_max_mismatch_mm:.3f} mm, tol={proof.tolerance_mm:.3f} mm)"
        ),
        (
            f"  • Phản chiếu gương: {'ĐÃ CHẶN' if proof.mirror_reflection_blocked else 'KHÔNG CHẶN'} "
            f"(lệch={proof.mirror_min_max_mismatch_mm:.3f} mm)"
        ),
    ]
    if proof.unblocked_rotation_angles_deg:
        angs = ", ".join(f"{a:.0f}°" for a in proof.unblocked_rotation_angles_deg)
        lines.append(f"  • Góc chưa chặn: {angs}")
    return lines


def _format_assembly_lines(asm: StackableGuideAssembly) -> List[str]:
    verdict = "ĐẠT QC BẢN NHÁP" if asm.passed else "KHÔNG ĐẠT QC — KHÔNG DÙNG SẢN XUẤT"
    lines = [
        _STACKABLE_BADGE_VI,
        f"Lắp ghép xếp tầng [{_sanitize_ui_status_text(asm.assembly_id)}]: {asm.status} — {verdict}",
        (
            f"Khe lắp ghép (bán kính): {asm.interlock_seating_clearance_mm:.3f} mm "
            f"({'trong ngưỡng' if asm.interlock_clearance_in_spec else 'NGOÀI NGƯỠNG'}) | "
            f"Cao chồng: {asm.total_stack_height_mm:.2f}/{asm.max_total_stack_height_mm:.1f} mm"
        ),
    ]
    if asm.base_foundation_tier is not None:
        base = asm.base_foundation_tier
        lines.append(
            f"Tầng 1 (Nền): {base.support_mode}, {len(base.fixation_pins)} chốt, "
            f"{len(base.interlock_sockets)} socket ({base.interlock_sockets[0].coupling_kind if base.interlock_sockets else '—'}), "
            f"dày={base.wall_thickness_mm:.2f} mm"
        )
    if asm.bone_reduction_tier is not None and asm.bone_reduction_tier.enabled:
        red = asm.bone_reduction_tier
        lines.append(
            f"Tầng 2 (Hạ xương): Z={red.reduction_plane_z_mm:.2f} mm, "
            f"cửa cắt={red.cut_window_height_mm:.2f} mm, "
            f"hở platform min={red.min_platform_reduction_clearance_mm:.2f} mm"
        )
    else:
        lines.append("Tầng 2 (Hạ xương): Tắt")
    if asm.implant_drilling_tier is not None:
        drill = asm.implant_drilling_tier
        lines.append(
            f"Tầng 3 (Khoan): {len(drill.implant_sleeves)} sleeve, "
            f"min sleeve–lug={drill.min_sleeve_to_lug_clearance_mm:.2f} mm, "
            f"min sleeve–pin={drill.min_sleeve_to_pin_sleeve_clearance_mm:.2f} mm, "
            f"min sleeve–sleeve={_format_opt_mm(drill.min_sleeve_to_sleeve_clearance_mm)}"
        )
    if asm.prosthetic_pickup_tier is not None and asm.prosthetic_pickup_tier.enabled:
        pk = asm.prosthetic_pickup_tier
        lines.append(
            f"Tầng 4 (Pickup): {len(pk.pickup_ports)} port, {len(pk.occlusal_stop_pins)} chốt cắn VDO"
        )
    else:
        lines.append("Tầng 4 (Pickup): Tắt")
    if asm.anti_rotation_proof is not None:
        lines.extend(_format_anti_rotation_lines(asm.anti_rotation_proof))
    sg_qc = asm.stackable_guide_qc_status or "CHƯA CHẠY"
    pin_qc = (
        "Chưa kiểm (thiếu lưới xương)"
        if asm.fixation_pin_qc_status == "NOT_RUN_NO_BONE_MESH"
        else asm.fixation_pin_qc_status
    )
    lines.append(f"QC chéo: stackable_guide_qc={sg_qc} | fixation_pin_qc={pin_qc}")
    if asm.failure_reasons:
        lines.append("Lỗi: " + "; ".join(_format_code_vi(r) for r in asm.failure_reasons))
    if asm.warnings:
        lines.append("Cảnh báo: " + "; ".join(_format_code_vi(w) for w in asm.warnings))
    lines.append("draft_ai=True | clinician_approval_required=True | chưa phê duyệt lâm sàng.")
    return lines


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
                 stackable_context_provider: Optional[Callable[[], Any]] = None,
                 stackable_export_path_provider: Optional[Callable[[], Any]] = None,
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
        self.stackable_context_provider = stackable_context_provider
        self.stackable_export_path_provider = stackable_export_path_provider
        self.lab_output_path_provider = lab_output_path_provider
        self.lab_profile_save_path_provider = lab_profile_save_path_provider
        self.lab_profile_load_path_provider = lab_profile_load_path_provider
        self._draft = self._preview_key = self._job = None
        self._build_plan = self._target = self._temp = None
        self.last_directory = None
        self._stack_pin_plan: Optional[FixationPinPlanResult] = None
        self._stack_assembly: Optional[StackableGuideAssembly] = None
        self._stack_anti_rotation_proof: Optional[AntiRotationKeyProof] = None
        self._stack_last_export: Optional[Dict[str, Any]] = None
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
        # Stackable Surgical Guide CAD widgets (DoD #5)
        self.stack_box: Any = None
        self.stack_toggle: Any = None
        self.stack_status_label: Any = None
        self.stack_support_combo: Any = None
        self.stack_coupling_combo: Any = None
        self.stack_pin_count_spin: Any = None
        self.stack_pin_diam_spin: Any = None
        self.stack_interlock_clr_spin: Any = None
        self.stack_base_wall_spin: Any = None
        self.stack_reduction_check: Any = None
        self.stack_reduction_z_spin: Any = None
        self.stack_pickup_check: Any = None
        self.stack_max_height_spin: Any = None
        self.stack_confirm_check: Any = None
        self.stack_plan_pins_btn: Any = None
        self.stack_build_btn: Any = None
        self.stack_verify_key_btn: Any = None
        self.stack_export_json_btn: Any = None
        self.stack_summary_text: Any = None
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
        self._build_stackable_section(lay)
        self._build_lab_calibration_section(lay)
        self.widget = box
        box.connect("destroyed(QObject*)", self.dispose)
        self.refresh()

    def _build_stackable_section(self, parent_layout: Any) -> None:
        box, toggle, body_layout = _make_collapsible_section(
            parent_layout,
            _STACKABLE_SECTION_TITLE,
            self._local_signals,
            collapsed=True,
        )
        self.stack_box = box
        self.stack_toggle = toggle

        self.stack_status_label = qt.QLabel(_STACKABLE_BADGE_VI)
        self.stack_status_label.setStyleSheet(_LABEL_STYLE)
        _qt_set_plain_text_format(self.stack_status_label)
        _qt_set_word_wrap(self.stack_status_label)
        body_layout.addWidget(self.stack_status_label)

        form = qt.QFormLayout()
        _qt_set_wrap_all_rows(form)
        _qt_set_compact_margins(form)
        body_layout.addLayout(form)

        self.stack_support_combo = qt.QComboBox()
        _qt_set_combo_compact(self.stack_support_combo)
        for key, label in _SUPPORT_MODE_ITEMS:
            self.stack_support_combo.addItem(label, key)
        form.addRow("Chế độ tựa (Support)", self.stack_support_combo)

        self.stack_coupling_combo = qt.QComboBox()
        _qt_set_combo_compact(self.stack_coupling_combo)
        for key, label in _COUPLING_KIND_ITEMS:
            self.stack_coupling_combo.addItem(label, key)
        form.addRow("Khớp khóa tầng", self.stack_coupling_combo)

        self.stack_pin_count_spin = qt.QSpinBox()
        self.stack_pin_count_spin.setRange(3, 8)
        self.stack_pin_count_spin.setValue(3)
        form.addRow("Số chốt cố định", self.stack_pin_count_spin)

        def _dspin(minimum: float, maximum: float, value: float, step: float, decimals: int, suffix: str) -> Any:
            sp = qt.QDoubleSpinBox()
            sp.setDecimals(decimals)
            sp.setRange(minimum, maximum)
            sp.setSingleStep(step)
            sp.setSuffix(suffix)
            sp.setValue(value)
            return sp

        defaults = StackableGuideDesignConfig()
        self.stack_pin_diam_spin = _dspin(1.0, 6.0, defaults.pin_diameter_mm, 0.1, 2, " mm")
        form.addRow("Đường kính chốt", self.stack_pin_diam_spin)

        self.stack_interlock_clr_spin = _dspin(0.01, 0.50, defaults.interlock_clearance_mm, 0.01, 2, " mm")
        if hasattr(self.stack_interlock_clr_spin, "setToolTip"):
            self.stack_interlock_clr_spin.setToolTip(
                "Khe lắp ghép theo bán kính (0,10 mm tương đương 0,20 mm đường kính BSR; chuẩn thụ động 0,05–0,15 mm)."
            )
        form.addRow("Khe lắp ghép (bán kính)", self.stack_interlock_clr_spin)

        self.stack_base_wall_spin = _dspin(1.0, 8.0, defaults.base_wall_thickness_mm, 0.1, 2, " mm")
        form.addRow("Bề dày nền Tầng 1", self.stack_base_wall_spin)

        self.stack_reduction_check = qt.QCheckBox("Bật Tầng 2: Hạ xương (Osteotomy)")
        _qt_set_checked(self.stack_reduction_check, False)
        form.addRow(self.stack_reduction_check)

        self.stack_reduction_z_spin = _dspin(_REDUCTION_Z_UNSET, 500.0, _REDUCTION_Z_UNSET, 0.5, 2, " mm")
        if hasattr(self.stack_reduction_z_spin, "setSpecialValueText"):
            self.stack_reduction_z_spin.setSpecialValueText("Chưa nhập")
        if hasattr(self.stack_reduction_z_spin, "setToolTip"):
            self.stack_reduction_z_spin.setToolTip(
                "Bắt buộc nhập cao độ Z (LPS) hoặc dùng reduction_plane_origin_lps/reduction_plane_z "
                "của dữ liệu ca. Trạng thái 'Chưa nhập' sẽ từ chối chạy thay vì tự dùng 0,0 mm."
            )
        _qt_set_enabled(self.stack_reduction_z_spin, False)
        form.addRow("Mặt cắt hạ xương (Z LPS)", self.stack_reduction_z_spin)

        self.stack_pickup_check = qt.QCheckBox("Bật Tầng 4: Chuyển phục hình (Pickup)")
        _qt_set_checked(self.stack_pickup_check, False)
        form.addRow(self.stack_pickup_check)

        self.stack_max_height_spin = _dspin(10.0, 80.0, defaults.max_total_stack_height_mm, 1.0, 1, " mm")
        form.addRow("Chiều cao chồng tối đa", self.stack_max_height_spin)

        self.stack_confirm_check = qt.QCheckBox("Bác sĩ đã xem cảnh báo QC bản nháp")
        _qt_set_checked(self.stack_confirm_check, False)
        if hasattr(self.stack_confirm_check, "setToolTip"):
            self.stack_confirm_check.setToolTip(
                "Không tạo phê duyệt lâm sàng (approved=False). Chỉ cho phép lưu tệp bản nháp tham khảo."
            )
        body_layout.addWidget(self.stack_confirm_check)

        grid = qt.QGridLayout()
        _qt_set_compact_margins(grid)
        self.stack_plan_pins_btn = qt.QPushButton("Đề xuất chốt cố định")
        self.stack_build_btn = qt.QPushButton("Tính lắp ghép && QC")
        self.stack_verify_key_btn = qt.QPushButton("Kiểm khóa chống xoay")
        self.stack_export_json_btn = qt.QPushButton("Lưu bản nháp JSON")
        for idx, btn in enumerate(
            (
                self.stack_plan_pins_btn,
                self.stack_build_btn,
                self.stack_verify_key_btn,
                self.stack_export_json_btn,
            )
        ):
            grid.addWidget(btn, idx // 2, idx % 2)
        body_layout.addLayout(grid)

        self.stack_summary_text = qt.QPlainTextEdit()
        _qt_set_editor_compact(self.stack_summary_text, min_height=96)
        _qt_set_text(
            self.stack_summary_text,
            "Chưa chạy tính toán máng xếp tầng. Cung cấp dữ liệu cung hàm/implant/mốc nguy hiểm "
            "rồi bấm 'Đề xuất chốt cố định' hoặc 'Tính lắp ghép & QC'.",
        )
        body_layout.addWidget(self.stack_summary_text)

        for combo in (self.stack_support_combo, self.stack_coupling_combo):
            _qt_connect_signal(
                combo, "currentIndexChanged", "currentIndexChanged(int)",
                self._invalidate_stackable_draft, self._local_signals,
            )
        _qt_connect_signal(
            self.stack_pin_count_spin, "valueChanged", "valueChanged(int)",
            self._invalidate_stackable_draft, self._local_signals,
        )
        for spin in (
            self.stack_pin_diam_spin,
            self.stack_interlock_clr_spin,
            self.stack_base_wall_spin,
            self.stack_reduction_z_spin,
            self.stack_max_height_spin,
        ):
            _qt_connect_signal(
                spin, "valueChanged", "valueChanged(double)",
                self._invalidate_stackable_draft, self._local_signals,
            )
        _qt_connect_signal(
            self.stack_reduction_check, "toggled", "toggled(bool)",
            self._on_stack_reduction_toggled, self._local_signals,
        )
        _qt_connect_signal(
            self.stack_pickup_check, "toggled", "toggled(bool)",
            self._invalidate_stackable_draft, self._local_signals,
        )
        _qt_connect_signal(
            self.stack_confirm_check, "toggled", "toggled(bool)",
            self._sync_stackable_buttons, self._local_signals,
        )
        _qt_connect_signal(
            self.stack_plan_pins_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_plan_fixation_pins(), self._local_signals,
        )
        _qt_connect_signal(
            self.stack_build_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_design_stackable_guide(), self._local_signals,
        )
        _qt_connect_signal(
            self.stack_verify_key_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_verify_anti_rotation(), self._local_signals,
        )
        _qt_connect_signal(
            self.stack_export_json_btn, "clicked", "clicked(bool)",
            lambda _c=False: self.on_export_stackable_draft(), self._local_signals,
        )
        self._sync_stackable_buttons()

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
        self._sync_stackable_buttons()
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

    # --- Stackable Surgical Guide CAD (DoD #5, ivn.stackable_guide_cad) ---
    def active_stackable_draft(self) -> Optional[StackableGuideAssembly]:
        return self._stack_assembly

    def active_pin_plan_draft(self) -> Optional[FixationPinPlanResult]:
        return self._stack_pin_plan

    def _stack_report(self, status_msg: str, lines: Sequence[str]) -> str:
        safe_status = _sanitize_ui_status_text(status_msg)
        safe_lines = [_sanitize_ui_status_text(line) for line in lines]
        _qt_set_text(self.stack_status_label, safe_status)
        _qt_set_text(self.stack_summary_text, "\n".join(safe_lines))
        return safe_status

    def _on_stack_reduction_toggled(self, *_args: Any) -> None:
        _qt_set_enabled(self.stack_reduction_z_spin, _qt_checked(self.stack_reduction_check))
        self._invalidate_stackable_draft()

    def _invalidate_stackable_draft(self, *_args: Any) -> None:
        had_draft = (
            self._stack_pin_plan is not None
            or self._stack_assembly is not None
            or self._stack_anti_rotation_proof is not None
        )
        self._stack_pin_plan = None
        self._stack_assembly = None
        self._stack_anti_rotation_proof = None
        self._stack_last_export = None
        if self.stack_confirm_check is not None:
            _qt_block_signals(self.stack_confirm_check, True)
            _qt_set_checked(self.stack_confirm_check, False)
            _qt_block_signals(self.stack_confirm_check, False)
        self._sync_stackable_buttons()
        if had_draft:
            self._stack_report(
                _STACKABLE_BADGE_VI,
                ["Thông số xếp tầng đã thay đổi. Cần tính toán lại trước khi xác nhận/lưu."],
            )

    def _stackable_export_block_reason(self) -> Optional[str]:
        guide_provider = getattr(self, "guide_provider", None)
        if not callable(guide_provider):
            return None
        try:
            guide = guide_provider()
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return "Không xác định được phiên làm việc để kiểm tra quyền lưu bản nháp."
        if guide is None:
            return None
        if is_ai_actor(self._actor(guide)):
            return "AI/agent hoặc người dùng chưa định danh không được lưu bản nháp máng xếp tầng."
        session = getattr(guide, "session", None)
        if session is not None:
            layers = getattr(session, "layers", None)
            gate = getattr(session, "gate", None)
            if (
                (layers is not None and getattr(layers, "mode", None) != "clinician")
                or (gate is not None and getattr(gate, "is_intake_blocked", None) is True)
            ):
                return "Cần mở chế độ bác sĩ và hồ sơ không bị khóa QC trước khi lưu bản nháp máng xếp tầng."
        return None

    def _sync_stackable_buttons(self, *_args: Any) -> None:
        has_asm = self._stack_assembly is not None
        has_base = (
            has_asm
            and self._stack_assembly is not None
            and self._stack_assembly.base_foundation_tier is not None
            and self._stack_assembly.implant_drilling_tier is not None
        )
        confirmed = _qt_checked(self.stack_confirm_check)
        export_allowed = has_asm and confirmed and (self._stackable_export_block_reason() is None)
        _qt_set_enabled(self.stack_reduction_z_spin, _qt_checked(self.stack_reduction_check))
        _qt_set_enabled(self.stack_verify_key_btn, has_base)
        _qt_set_enabled(self.stack_export_json_btn, export_allowed)

    def _read_stackable_config(self) -> Tuple[StackableGuideDesignConfig, int, bool, Optional[float], bool]:
        defaults = StackableGuideDesignConfig()
        support_mode = str(_qt_combo_data(self.stack_support_combo, defaults.support_mode))
        coupling_kind = str(_qt_combo_data(self.stack_coupling_combo, defaults.coupling_kind))
        pin_count = int(_qt_value(self.stack_pin_count_spin, 3)) if self.stack_pin_count_spin is not None else 3
        pin_diam = (
            float(_qt_value(self.stack_pin_diam_spin, defaults.pin_diameter_mm))
            if self.stack_pin_diam_spin is not None
            else defaults.pin_diameter_mm
        )
        interlock_clr = (
            float(_qt_value(self.stack_interlock_clr_spin, defaults.interlock_clearance_mm))
            if self.stack_interlock_clr_spin is not None
            else defaults.interlock_clearance_mm
        )
        base_wall = (
            float(_qt_value(self.stack_base_wall_spin, defaults.base_wall_thickness_mm))
            if self.stack_base_wall_spin is not None
            else defaults.base_wall_thickness_mm
        )
        max_height = (
            float(_qt_value(self.stack_max_height_spin, defaults.max_total_stack_height_mm))
            if self.stack_max_height_spin is not None
            else defaults.max_total_stack_height_mm
        )
        inc_reduction = _qt_checked(self.stack_reduction_check)
        red_z: Optional[float] = None
        if self.stack_reduction_z_spin is not None:
            raw_z = float(_qt_value(self.stack_reduction_z_spin, _REDUCTION_Z_UNSET))
            if math.isfinite(raw_z) and raw_z > _REDUCTION_Z_UNSET_CUTOFF:
                red_z = 0.0 if raw_z == 0.0 else raw_z
        inc_pickup = _qt_checked(self.stack_pickup_check)
        cfg = StackableGuideDesignConfig(
            preset_source="bsr_observed",
            support_mode=support_mode,
            coupling_kind=coupling_kind,
            pin_diameter_mm=pin_diam,
            interlock_clearance_mm=interlock_clr,
            base_wall_thickness_mm=base_wall,
            max_total_stack_height_mm=max_height,
        )
        return cfg, pin_count, inc_reduction, red_z, inc_pickup

    def _resolve_stackable_context(self, context: Optional[Any]) -> Any:
        if context is not None:
            return context
        provider = self.stackable_context_provider
        if callable(provider):
            return provider()
        return None

    def on_plan_fixation_pins(self, context: Optional[Any] = None) -> str:
        ctx = self._resolve_stackable_context(context)
        if ctx is None:
            self._stack_pin_plan = None
            self._sync_stackable_buttons()
            return self._stack_report(
                "Thiếu dữ liệu cung hàm cho chốt cố định",
                [
                    _STACKABLE_BADGE_VI,
                    "Thiếu dữ liệu cung hàm, pháp tuyến mặt ngoài (buccal), pháp tuyến mặt nhai "
                    "và danh sách implant. Hệ thống không tự bịa dữ liệu bệnh nhân.",
                ],
            )
        try:
            cfg, pin_count, _inc_red, _red_z, _inc_pk = self._read_stackable_config()
            arch = _extract_stackable_context_value(ctx, "arch_centerline_lps")
            buccal = _extract_stackable_context_value(ctx, "buccal_normals_lps")
            occlusal = _extract_stackable_context_value(ctx, "occlusal_normal_lps")
            implants = _extract_stackable_context_value(ctx, "planned_implants")
            if arch is None or buccal is None or occlusal is None or implants is None:
                raise StackableGuideCADError(
                    "Thiếu arch_centerline_lps, buccal_normals_lps, occlusal_normal_lps hoặc planned_implants."
                )
            pin_sleeve_id = cfg.pin_diameter_mm + 2.0 * cfg.pin_sleeve_clearance_mm
            pin_sleeve_od = pin_sleeve_id + 2.0 * cfg.pin_sleeve_wall_mm
            plan = plan_fixation_anchor_pins(
                arch,
                buccal,
                occlusal,
                implants,
                _extract_stackable_context_value(ctx, "hazard_points_lps", ()),
                requested_pin_count=pin_count,
                pin_diameter_mm=cfg.pin_diameter_mm,
                pin_length_mm=cfg.pin_length_mm,
                buccal_surface_offset_mm=cfg.buccal_surface_offset_mm,
                sleeve_to_bone_offset_mm=cfg.pin_sleeve_to_bone_offset_mm,
                drill_tip_overextend_mm=cfg.pin_drill_tip_overextend_mm,
                min_implant_clearance_mm=cfg.min_pin_implant_clearance_mm,
                min_hazard_clearance_mm=cfg.min_pin_hazard_clearance_mm,
                min_inter_pin_clearance_mm=cfg.min_inter_pin_clearance_mm,
                min_inter_pin_entry_spacing_mm=max(
                    cfg.min_inter_pin_clearance_mm + cfg.pin_diameter_mm, pin_sleeve_od, 5.0
                ),
                min_tripod_span_mm=cfg.min_anchor_tripod_span_mm,
                min_tripod_area_mm2=cfg.min_anchor_tripod_area_mm2,
                hazard_radii_mm=_extract_stackable_context_value(ctx, "hazard_radii_mm", 0.0),
                hazard_polylines=_extract_stackable_context_value(ctx, "hazard_polylines", ()),
                candidate_apical_offsets_mm=cfg.candidate_apical_offsets_mm,
                case_id=str(_extract_stackable_context_value(ctx, "case_id", "PIN-PLAN")),
            )
        except (StackableGuideCADError, TypeError, ValueError) as exc:
            self._stack_pin_plan = None
            self._sync_stackable_buttons()
            return self._stack_report(
                f"LỖI đề xuất chốt: {exc}",
                [_STACKABLE_BADGE_VI, f"Không thể đề xuất chốt cố định: {exc}"],
            )
        self._stack_pin_plan = plan
        self._sync_stackable_buttons()
        badge = "FEASIBLE (NHÁP)" if plan.feasible else "INFEASIBLE — KHÔNG ĐẠT"
        return self._stack_report(
            f"Chốt cố định: {badge} | ESTIMATED | chưa duyệt",
            _format_pin_plan_lines(plan),
        )

    def on_design_stackable_guide(self, context: Optional[Any] = None) -> str:
        ctx = self._resolve_stackable_context(context)
        if ctx is None:
            self._stack_assembly = None
            self._stack_anti_rotation_proof = None
            self._sync_stackable_buttons()
            return self._stack_report(
                "Thiếu dữ liệu cung hàm cho máng xếp tầng",
                [
                    _STACKABLE_BADGE_VI,
                    "Thiếu dữ liệu cung hàm, pháp tuyến mặt ngoài (buccal), pháp tuyến mặt nhai "
                    "và danh sách implant. Hệ thống không tự bịa dữ liệu bệnh nhân.",
                ],
            )
        try:
            cfg, pin_count, inc_red, red_z, inc_pk = self._read_stackable_config()
            arch = _extract_stackable_context_value(ctx, "arch_centerline_lps")
            buccal = _extract_stackable_context_value(ctx, "buccal_normals_lps")
            occlusal = _extract_stackable_context_value(ctx, "occlusal_normal_lps")
            implants = _extract_stackable_context_value(ctx, "planned_implants")
            if arch is None or buccal is None or occlusal is None or implants is None:
                raise StackableGuideCADError(
                    "Thiếu arch_centerline_lps, buccal_normals_lps, occlusal_normal_lps hoặc planned_implants."
                )
            ctx_red_origin = _extract_stackable_context_value(ctx, "reduction_plane_origin_lps", None)
            ctx_red_z = _extract_stackable_context_value(ctx, "reduction_plane_z", None)
            if self.stack_reduction_check is None:
                ctx_inc_red = _extract_stackable_context_value(ctx, "include_bone_reduction_tier", None)
                inc_red = (
                    (ctx_red_origin is not None or ctx_red_z is not None)
                    if ctx_inc_red is None
                    else bool(ctx_inc_red)
                )
            if self.stack_pickup_check is None:
                ctx_inc_pk = _extract_stackable_context_value(ctx, "include_prosthetic_pickup_tier", None)
                if ctx_inc_pk is not None:
                    inc_pk = bool(ctx_inc_pk)
            arg_red_origin: Optional[Any] = None
            arg_red_z: Optional[float] = None
            if inc_red:
                if red_z is not None:
                    arg_red_z = red_z
                elif ctx_red_origin is not None:
                    arg_red_origin = ctx_red_origin
                elif ctx_red_z is not None:
                    if type(ctx_red_z) is bool:
                        raise StackableGuideCADError("reduction_plane_z không hợp lệ (không được là bool).")
                    parsed_ctx_z = float(ctx_red_z)
                    if not math.isfinite(parsed_ctx_z):
                        raise StackableGuideCADError("reduction_plane_z phải là số thực hữu hạn.")
                    arg_red_z = 0.0 if parsed_ctx_z == 0.0 else parsed_ctx_z
                else:
                    raise StackableGuideCADError(
                        "Chưa nhập cao độ mặt cắt hạ xương (Z LPS) và thiếu "
                        "reduction_plane_origin_lps/reduction_plane_z. Hệ thống không tự dùng tọa độ mặc định."
                    )
            explicit_plan = _extract_stackable_context_value(ctx, "fixation_pin_plan", None)
            assembly = design_stackable_guide_assembly(
                arch,
                buccal,
                occlusal,
                implants,
                _extract_stackable_context_value(ctx, "hazard_points_lps", ()),
                seating_axis_lps=_extract_stackable_context_value(ctx, "seating_axis_lps", None),
                reduction_plane_z=arg_red_z,
                reduction_plane_origin_lps=arg_red_origin,
                include_bone_reduction_tier=inc_red,
                include_prosthetic_pickup_tier=inc_pk,
                fixation_pin_plan=explicit_plan,
                requested_pin_count=pin_count,
                config=cfg,
                hazard_radii_mm=_extract_stackable_context_value(ctx, "hazard_radii_mm", 0.0),
                hazard_polylines=_extract_stackable_context_value(ctx, "hazard_polylines", ()),
                bone_vertices_lps=_extract_stackable_context_value(ctx, "bone_vertices_lps", None),
                bone_faces=_extract_stackable_context_value(ctx, "bone_faces", None),
                fixation_pin_thresholds=_extract_stackable_context_value(
                    ctx, "fixation_pin_thresholds", None
                ),
                assembly_id=str(_extract_stackable_context_value(ctx, "assembly_id", "STK-FULL-ARCH")),
            )
        except (StackableGuideCADError, TypeError, ValueError) as exc:
            self._stack_assembly = None
            self._stack_anti_rotation_proof = None
            self._stack_last_export = None
            self._sync_stackable_buttons()
            return self._stack_report(
                f"LỖI máng xếp tầng: {exc}",
                [_STACKABLE_BADGE_VI, f"Không thể tính lắp ghép máng xếp tầng: {exc}"],
            )
        self._stack_assembly = assembly
        self._stack_pin_plan = assembly.pin_plan
        self._stack_anti_rotation_proof = assembly.anti_rotation_proof
        self._stack_last_export = None
        if self.stack_confirm_check is not None:
            _qt_block_signals(self.stack_confirm_check, True)
            _qt_set_checked(self.stack_confirm_check, False)
            _qt_block_signals(self.stack_confirm_check, False)
        self._sync_stackable_buttons()
        verdict = "ĐẠT QC NHÁP" if assembly.passed else "KHÔNG ĐẠT QC"
        return self._stack_report(
            f"Máng xếp tầng: {assembly.status} ({verdict}) | draft_ai | chưa duyệt",
            _format_assembly_lines(assembly),
        )

    def on_verify_anti_rotation(self) -> str:
        asm = self._stack_assembly
        if asm is None or asm.base_foundation_tier is None or asm.implant_drilling_tier is None:
            self._stack_anti_rotation_proof = None
            self._sync_stackable_buttons()
            return self._stack_report(
                "Chưa có Tầng nền/khoan để kiểm khóa chống xoay",
                [
                    _STACKABLE_BADGE_VI,
                    "Chưa có Tầng nền (Base Foundation) và Tầng khoan hợp lệ. "
                    "Hãy chạy 'Tính lắp ghép & QC' trước.",
                ],
            )
        try:
            sockets = asm.base_foundation_tier.interlock_sockets
            lugs_by_sock = {lg.socket_id: lg for lg in asm.implant_drilling_tier.mating_lugs}
            if len(sockets) < 3 or any(s.socket_id not in lugs_by_sock for s in sockets):
                raise StackableGuideCADError("Thiếu cặp socket–lug tương ứng để kiểm khóa chống xoay.")
            proof = verify_anti_rotation_key(
                [s.socket_center_lps for s in sockets],
                [s.socket_inner_diameter_mm for s in sockets],
                [lugs_by_sock[s.socket_id].lug_diameter_mm for s in sockets],
                asm.seating_axis_lps,
                tolerance_mm=asm.interlock_seating_clearance_mm,
                socket_ids=[s.socket_id for s in sockets],
            )
        except (StackableGuideCADError, TypeError, ValueError) as exc:
            self._stack_anti_rotation_proof = None
            self._sync_stackable_buttons()
            return self._stack_report(
                f"LỖI kiểm khóa chống xoay: {exc}",
                [_STACKABLE_BADGE_VI, f"Không thể kiểm khóa chống xoay: {exc}"],
            )
        self._stack_anti_rotation_proof = proof
        verdict = "ĐẠT" if proof.anti_rotation_verified else "KHÔNG ĐẠT"
        lines = [_STACKABLE_BADGE_VI] + _format_anti_rotation_lines(proof)
        lines.append("draft_ai=True | chỉ kiểm tra tham khảo, cần bác sĩ xác nhận.")
        return self._stack_report(f"Khóa chống xoay: {verdict} | draft_ai", lines)

    def on_export_stackable_draft(self, out_path: Optional[Any] = None) -> str:
        asm = self._stack_assembly
        if asm is None:
            return self._stack_report(
                "Chưa có bản nháp máng xếp tầng để lưu",
                [_STACKABLE_BADGE_VI, "Hãy chạy 'Tính lắp ghép & QC' trước khi lưu JSON."],
            )
        block_reason = self._stackable_export_block_reason()
        if block_reason is not None:
            return self._stack_report(
                "Từ chối lưu bản nháp (chưa đủ quyền hoặc hồ sơ bị khóa)",
                [_STACKABLE_BADGE_VI, block_reason],
            )
        if not _qt_checked(self.stack_confirm_check):
            return self._stack_report(
                "Chưa xác nhận đọc cảnh báo QC bản nháp",
                [
                    _STACKABLE_BADGE_VI,
                    "Vui lòng tích 'Bác sĩ đã xem cảnh báo QC bản nháp' trước khi lưu JSON tham khảo.",
                ],
            )
        target = out_path
        if target is None:
            if callable(self.stackable_export_path_provider):
                target = self.stackable_export_path_provider()
            elif qt is not None and hasattr(qt, "QFileDialog") and hasattr(qt.QFileDialog, "getSaveFileName"):
                target = _qt_extract_dialog_path(
                    qt.QFileDialog.getSaveFileName(
                        self.widget,
                        "Lưu bản nháp máng xếp tầng (JSON — RESEARCH ONLY)",
                        "stackable_guide_draft.json",
                        "JSON (*.json)",
                    )
                )
        if not target:
            return self._stack_report(_STACKABLE_BADGE_VI, ["Đã hủy lưu bản nháp JSON."])
        try:
            payload = asm.to_dict()
            payload["approved"] = False
            payload["draft_ai"] = True
            payload["clinician_approval_required"] = True
            payload["requires_doctor_confirmation"] = True
            payload["not_for_clinical_use"] = True
            if self._stack_anti_rotation_proof is not None:
                payload["anti_rotation_proof_checked"] = self._stack_anti_rotation_proof.to_dict()
            meta = _write_json_atomic(payload, target)
        except (StackableGuideCADError, PhiF06GuardError, TypeError, ValueError) as exc:
            return self._stack_report(
                f"LỖI lưu bản nháp JSON: {exc}",
                [_STACKABLE_BADGE_VI, f"Không thể lưu bản nháp JSON: {exc}"],
            )
        self._stack_last_export = meta
        qc_note = (
            "chưa duyệt lâm sàng"
            if asm.passed
            else "KHÔNG ĐẠT QC — KHÔNG DÙNG SẢN XUẤT"
        )
        lines = [
            _STACKABLE_BADGE_VI,
            f"Tệp: {meta['file_name']} ({meta['byte_size']} byte)",
            f"SHA-256: {meta['sha256']}",
            "Trạng thái trong tệp: approved=False, draft_ai=True, not_for_clinical_use=True.",
        ]
        if not asm.passed:
            lines.append("CẢNH BÁO: Bản nháp này KHÔNG ĐẠT QC (status=FAIL), chỉ dùng rà soát kỹ thuật.")
        return self._stack_report(
            f"Đã lưu bản nháp {meta['file_name']} ({qc_note})",
            lines,
        )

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
