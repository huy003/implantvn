"""Slicer Step 7 controls for drawing and exporting a research guide."""
from __future__ import annotations

from copy import deepcopy
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np

from ivn import frames
from ivn.decision.model import DecisionError, ImplantPlan
from ivn.gingiva_inflate import load_gingiva_preset
from ivn.guide import GuideError, SleeveSpec
from ivn.guide_body import SleeveSeatSpec, WindowSpec
from ivn.ios_crop import provenance_text
from ivn.guide_pipeline import (GuidePipelineError, GuidePipelineSettings, POSE_LABEL, PREVIEW_SPACING_MM,
                                SleeveInput, default_arch_site_params, export_guide_preview, run_guide_from_pose)
from ivn.guide_window import PRESET_PATH, load_guide_preset, window_matrix
from ivn.mesh_qc import MeshError
from ivn.review import ReviewGraph as _REVIEW_GRAPH_CLS

from ..logic.guide_export_step import (
    STATUS_TEXT,
    GuideOptions,
    bind_curve_surface_constraint,
    build_irrigation_site_stackups,
    checked_direction,
    closed_rim_after_drag,
    extract_active_implant_plans,
    format_sleeve_diagnostic,
    gingival_suggestion,
    guide_rim_from_markups_node,
    insert_rim_control_point,
    ios_gingiva_face_labels,
    inspect_pose_sleeve_offset,
    measure_pose_insertion,
    mesh_from_model_node,
    points_from_markups_node,
    prepare_pose,
    publish_undercut_heatmap_node,
    registered_ios_key,
    register_guide_export_step,
    run_pose_with_options,
    simulated_drill_inputs,
    stamp_secondary_implants_unapproved,
)
from ..logic.guide_sleeve_qc_step import (
    evaluate_guide_result_sleeve_qc,
    format_guide_sleeve_qc_status,
    sleeve_bore_fit_diagnostics,
)
from ..logic.guide_print_support_step import (
    evaluate_guide_result_print_support_qc,
    format_guide_print_support_qc_status,
    guide_print_support_diagnostics,
)
from ..logic.guide_export_package_step import (
    evaluate_guide_result_export_package_qc,
    format_guide_export_package_qc_status,
    guide_export_package_diagnostics,
)
from ..logic.irrigation_drill_stackup_step import (
    evaluate_guide_result_irrigation_stackup_qc,
    format_irrigation_drill_stackup_qc_status,
    irrigation_drill_stackup_diagnostics,
)
from ..logic.guide_sterilization_step import (
    evaluate_guide_result_sterilization_qc,
    format_guide_sterilization_qc_status,
    guide_sterilization_diagnostics,
)
from ..logic.guide_shrinkage_step import (
    evaluate_guide_result_shrinkage_qc,
    format_guide_shrinkage_qc_status,
    guide_resin_shrinkage_diagnostics,
)
from ..logic.chairside_export import (
    Package,
    _readonly_cs2_session_status,
    approval_required,
    is_clinic_case,
    require_export,
    require_plan_matches_approved,
)
from ..logic.real_sample import REAL_DATA_KIND, is_real_key
from ..logic.workflow_gate import WorkflowGateError
from .drill_protocol_panel import DrillProtocolPanel, _find_drill_role_column, format_drill_role_vi
from .scroll_reveal import reveal_widget_in_scroll

EXPORT_BUTTON_TEXT = "Xuất máng (RESEARCH ONLY)"
# Qt 5 clamps NaN and infinities to a spin box endpoint. Reserve both
# endpoints as invalid. LPS directions can be rescaled without changing tilt.
_COMPONENT_BOUND = 1000.
_INSERTION_BUSY_STATUS = "Đang tính hướng lắp và đo vùng lẹm trên vùng phủ máng nháp…"
PREVIEW_LABEL = f"XEM TRƯỚC NHÁP ({PREVIEW_SPACING_MM:g}mm) — KHÔNG DÙNG IN STL"
AUTO_NOTE = ("Không chọn đường viền/model: dùng vị trí implant bác sĩ đặt/kéo ở Bước 7 (ESTIMATED) + ghép IOS-CBCT tự động; "
             "footprint, sleeve, crop IOS lấy từ preset ivn_default (ESTIMATED, cần bác sĩ xác nhận). Không ngụ ý duyệt.")
SLEEVE_QC_SYNC_STATIC_NOTE = "QC khít sleeve: chạy ở Xem trước/Gói"
PRINT_SUPPORT_QC_SYNC_STATIC_NOTE = "QC hướng in và chân đỡ: chạy ở Gói xuất STL"
EXPORT_PACKAGE_QC_SYNC_STATIC_NOTE = "QC gói xuất STL và BOM: chạy ở Xem trước/Gói"
IRRIGATION_STACKUP_QC_SYNC_STATIC_NOTE = "QC tưới nguội và dung sai mũi khoan: chạy ở Xem trước/Gói"
MULTI_SLEEVE_CS2_BLOCK_MSG = "BLOCKED: trụ phụ chưa được duyệt Bước 8"
MISSING_KIT_STATUS_TEXT = "MISSING_KIT · Chưa có kit hãng xác thực trong catalog (trình tự khoan bị khóa)."
_DEMO_DRILL_WARNING_TEXT = (
    "ESTIMATED · Bộ mô phỏng V2-03 cho trụ Ø4 × 10 mm. "
    "Ống mẫu độc lập với ống trên máng. Cần bác sĩ xác nhận."
)
_VENDOR_DRILL_WARNING_TEXT = (
    "ESTIMATED · Trình tự mũi khoan từ catalog hãng (chỉ đọc · không mô phỏng cữ 3D). "
    "Cần bác sĩ xác nhận."
)


@dataclass(frozen=True)
class _GuideWorkerPayload:
    """Internal background-worker bundle carrying guide result plus advisory QC outcomes."""

    result: Any
    sleeve_qc: Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]] = None
    print_qc: Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]] = None
    extra_qc: Optional[Dict[str, Tuple[Optional[str], Optional[Dict[str, Any]]]]] = None
    selected_site_params: Any = None


def _clean_plain_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fv):
        return None
    return 0.0 if fv == 0.0 else fv


def _clean_reason_list(reasons: Any) -> list:
    if not isinstance(reasons, (list, tuple)):
        return []
    return [str(r) for r in reasons if type(r) is str and r.strip()]


def _first_status_line(text: str) -> str:
    for line in str(text).splitlines():
        clean = line.strip()
        if clean:
            return clean
    return ""


def _sanitize_status(text: str) -> str:
    from .chairside_panel import _sanitize_ui_status_text

    return _sanitize_ui_status_text(text)


_GUIDE_DRAFT_PASS_STYLE = "background-color: #115e59; color: #f0fdfa; border-left: 4px solid #2dd4bf; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_GUIDE_FAIL_STYLE = "background-color: #7f1d1d; color: #fef2f2; border-left: 4px solid #f87171; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_GUIDE_UNKNOWN_STYLE = "background-color: #78350f; color: #fffbeb; border-left: 4px solid #f59e0b; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_STEP6_DRAFT_NODE_NAMES = (
    "ImplantVN_crown_DRAFT",
    "ImplantVN_print_DRAFT",
    "ImplantVN_CrownContact_DRAFT",
    "ImplantVN_CrownOnTiBase_DRAFT",
    "ImplantVN_PrintModel_DRAFT",
    "ImplantVN_CrownBottom_DRAFT",
)


def _guide_qc_pill_style(status_or_text: str) -> str:
    s = str(status_or_text or "").upper()
    if not s.strip():
        return ""
    if "FAIL" in s or "BLOCKED" in s or "KHÔNG ĐẠT" in s or "COLLISION" in s or "CONTACT" in s:
        return _GUIDE_FAIL_STYLE
    if "UNKNOWN" in s or "QC_UNAVAILABLE" in s or "WARNING" in s or "CHƯA" in s or "ĐANG " in s:
        return _GUIDE_UNKNOWN_STYLE
    if "PASS" in s or "ĐẠT" in s or "AN TOÀN" in s or "CLEAR" in s:
        return _GUIDE_DRAFT_PASS_STYLE
    return _GUIDE_UNKNOWN_STYLE


def _set_guide_qc_label(label: Any, text: str, *, explicit_status: Optional[str] = None) -> None:
    if label is None:
        return
    clean = str(text or "")
    if hasattr(label, "setText") and callable(label.setText):
        label.setText(clean)
    if hasattr(label, "setStyleSheet") and callable(label.setStyleSheet):
        if not clean.strip() or clean in (
            SLEEVE_QC_SYNC_STATIC_NOTE,
            PRINT_SUPPORT_QC_SYNC_STATIC_NOTE,
            EXPORT_PACKAGE_QC_SYNC_STATIC_NOTE,
            IRRIGATION_STACKUP_QC_SYNC_STATIC_NOTE,
        ):
            label.setStyleSheet("")
        else:
            label.setStyleSheet(_guide_qc_pill_style(explicit_status if explicit_status is not None else clean))


def _humanize_guide_ui_text(text: str) -> str:
    """Replace internal engineering/preset identifiers with clean Vietnamese UI wording."""
    return (
        str(text or "")
        .replace(" (sim-K)", " (chỉ mô phỏng)")
        .replace("sim-K", "bộ mô phỏng")
        .replace("sim-I", "trụ mô phỏng")
        .replace("sim-S", "ống dẫn mô phỏng")
        .replace("sdf/flying_edges", "lưới SDF/mặt đẳng trị")
        .replace(" (sleeve_clearance_mm)", "")
        .replace("sleeve_clearance_mm", "khe hở ống dẫn")
        .replace(" (single_unsplinted)", "")
        .replace("single_unsplinted", "một trụ đơn lẻ không nẹp")
        .replace("ivn_estimated_no_bsr_formula", "ngưỡng ước tính nội bộ")
        .replace("bsr_observed", "ngưỡng tham khảo kỹ thuật")
        .replace("tự động BSR", "tự động theo chuẩn")
        .replace("cữ tham khảo BSR", "cữ tham khảo kỹ thuật")
        .replace("(CLEAR)", "(An toàn)")
        .replace("UNVERIFIED", "Chưa kiểm chứng")
    )


def _candidate_arch_site_params() -> Tuple[Any, ...]:
    """Multi-tooth occlusal seating span candidates in descending clinical extent (never mutates defaults)."""
    base = default_arch_site_params()
    return (
        replace(base, arch_margin_mm=16.0, band_half_width_mm=8.5),
        replace(base, arch_margin_mm=14.0, band_half_width_mm=7.0),
        replace(base, arch_margin_mm=13.0, band_half_width_mm=8.0),
        base,
    )


def _site_params_from_metadata(metadata: Any) -> Any:
    """Recover immutable ArchSiteParams from serialized guide metadata if valid."""
    if not isinstance(metadata, dict):
        return None
    sp = metadata.get("site_params")
    if not isinstance(sp, dict):
        return None
    margin = _clean_plain_float(sp.get("arch_margin_mm"))
    band = _clean_plain_float(sp.get("band_half_width_mm"))
    if margin is None or band is None or margin <= 0.0 or band <= 0.0:
        return None
    return replace(default_arch_site_params(), arch_margin_mm=margin, band_half_width_mm=band)


def _format_footprint_span_line(site_params: Any) -> str:
    """Human-readable Vietnamese line showing the chosen guide footprint span."""
    if site_params is None:
        return ""
    margin = _clean_plain_float(getattr(site_params, "arch_margin_mm", None))
    band = _clean_plain_float(getattr(site_params, "band_half_width_mm", None))
    if margin is None or band is None:
        return ""
    return f"Biên độ máng: ±{margin:.1f} / ±{band:.1f} mm"


def _is_ios_registration_error(message: Any) -> bool:
    low = str(message or "").lower()
    return (
        "không có đỉnh ios quanh" in low
        or "chưa có model ios đã ghép cbct" in low
        or "cần kiểm tra lại lưới và phép ghép ios" in low
        or "ghép ios–cbct ở bước 4" in low
    )


def _format_step7_blocked_status(exc: Any) -> str:
    raw = str(exc or "").strip()
    if raw.startswith("BLOCKED · Cần ghép IOS–CBCT ở Bước 4"):
        return _sanitize_status(raw)
    if _is_ios_registration_error(raw):
        detail = raw
        if detail.startswith("BLOCKED"):
            for sep in (":", "·", "—", "-"):
                idx = detail.find(sep)
                if 7 <= idx <= 10:
                    detail = detail[idx + 1:].strip()
                    break
        return _sanitize_status(f"BLOCKED · Cần ghép IOS–CBCT ở Bước 4 ({detail})")
    if raw.startswith("BLOCKED"):
        return _sanitize_status(raw)
    return _sanitize_status(f"BLOCKED · {raw}")


def _enforce_input_row_height(
    widget: Any,
    qt_mod: Any,
    min_px: int = 26,
    *,
    expand_horiz: bool = False,
) -> None:
    if widget is None:
        return
    if callable(getattr(widget, "setMinimumHeight", None)):
        widget.setMinimumHeight(int(min_px))
    sp = getattr(qt_mod, "QSizePolicy", None)
    if sp is not None and callable(getattr(widget, "setSizePolicy", None)):
        horiz = getattr(sp, "Expanding" if expand_horiz else "Ignored", None)
        vert = getattr(sp, "Minimum", getattr(sp, "Fixed", None))
        if horiz is not None and vert is not None:
            widget.setSizePolicy(horiz, vert)


@dataclass(frozen=True, eq=False, repr=False)
class _Identity:
    """Keep the input alive for the key's lifetime without comparing NumPy arrays."""

    value: Any

    def __eq__(self, other):
        return isinstance(other, _Identity) and self.value is other.value


class GuideExportPanel:
    _disposed = False
    _insertion_job = None
    _insertion_error = None
    _package_job = None
    _package_plan: Any = None
    _suggestion_job = None
    _preview_inputs: Any = None
    _preview_plan: Any = None
    _preview_site_params: Any = None
    preview_node: Any = None
    last_preview: Any = None
    undercut_heatmap_node: Any = None
    last_sleeve_check: Any = None
    last_sleeve_fit_qc: Any = None
    last_sleeve_fit_diagnostics: Any = None
    sleeve_fit_qc_error: Optional[str] = None
    _sleeve_fit_qc_preset_path: Any = None
    last_print_support_qc: Any = None
    last_print_support_diagnostics: Any = None
    print_support_qc_error: Optional[str] = None
    _print_support_qc_preset_path: Any = None
    print_support_qc_status: Any = None
    last_export_package_qc: Any = None
    last_export_package_diagnostics: Any = None
    export_package_qc_error: Optional[str] = None
    _export_package_qc_preset_path: Any = None
    export_package_qc_status: Any = None
    last_irrigation_stackup_qc: Any = None
    last_irrigation_stackup_diagnostics: Any = None
    irrigation_stackup_qc_error: Optional[str] = None
    _irrigation_stackup_qc_preset_path: Any = None
    irrigation_stackup_qc_status: Any = None
    last_sterilization_qc: Any = None
    last_sterilization_diagnostics: Any = None
    sterilization_qc_error: Optional[str] = None
    _sterilization_qc_preset_path: Any = None
    sterilization_qc_banner: Any = None
    last_shrinkage_qc: Any = None
    last_shrinkage_diagnostics: Any = None
    shrinkage_qc_error: Optional[str] = None
    _shrinkage_qc_preset_path: Any = None
    shrinkage_qc_banner: Any = None
    drill_panel = None
    drill_status: Any = None
    _drill_warning: Any = None
    window_panel: Any = None
    window_panel_provider: Any = None
    actor_provider: Any = None
    drilling_sequence_provider: Any = None

    def __init__(
        self,
        session: Any,
        ios_provider: Any = None,
        pose_provider: Any = None,
        actor_provider: Any = None,
        drilling_sequence_provider: Any = None,
        window_panel_provider: Any = None,
    ) -> None:
        import ctk
        import qt
        import slicer

        self.session = session
        self.ios_provider = ios_provider          # A11-20: () -> model IOS đã ghép (reg_panel._model)
        self.pose_provider = pose_provider        # A11-20: () -> EditPose hiện tại của editor Bước 7 (kể cả bản xem thử ESTIMATED)
        self.actor_provider = actor_provider      # CS-2: () -> mã bác sĩ hiện hành để kiểm cổng trước khi xuất STL
        self.drilling_sequence_provider = drilling_sequence_provider  # P1-01: () -> verified vendor DrillingSequence for PDF/package export
        self.window_panel_provider = window_panel_provider
        self.window_panel = None
        self.output_dir_provider = None           # A11-20: () -> thư mục (probe/test không mở hộp thoại)
        self._context = None
        self._preview_dir: Any = None
        self.last_preview: Any = None
        self.preview_node: Any = None
        self._preview_future: Any = None
        self._executor = ThreadPoolExecutor(max_workers=1)
        self._preview_inputs: Any = None
        self._preview_plan: Any = None
        self._preview_site_params: Any = None
        self._package_job = None
        self._package_plan: Any = None
        self._observers = []
        self._watched = ()
        self.on_change = None
        self.on_busy_changed: Optional[Callable[[bool, Optional[str]], None]] = None
        self._preview_stage_lock = Lock()
        self._preview_stage_gen: int = 0
        self._preview_stage_text: str = ""
        self._preview_stage_shown: str = ""
        self._revision = 0
        self._suggested_rim = None
        self._suggestion = None
        self._suggestion_job = None
        self._owned_rim_nodes: list = []
        self._insertion_key: Any = None
        self.last_insertion = None
        self.undercut_heatmap_node = None
        self.last_sleeve_check = None
        self._sync_busy_indicator_epoch: int = 0
        self.last_sleeve_fit_qc = None
        self.last_sleeve_fit_diagnostics = None
        self.sleeve_fit_qc_error = None
        self._sleeve_fit_qc_preset_path = None
        self.last_print_support_qc = None
        self.last_print_support_diagnostics = None
        self.print_support_qc_error = None
        self._print_support_qc_preset_path = None
        self.last_export_package_qc = None
        self.last_export_package_diagnostics = None
        self.export_package_qc_error = None
        self._export_package_qc_preset_path = None
        self.last_irrigation_stackup_qc = None
        self.last_irrigation_stackup_diagnostics = None
        self.irrigation_stackup_qc_error = None
        self._irrigation_stackup_qc_preset_path = None
        self.last_sterilization_qc = None
        self.last_sterilization_diagnostics = None
        self.sterilization_qc_error = None
        self._sterilization_qc_preset_path = None
        self.last_shrinkage_qc = None
        self.last_shrinkage_diagnostics = None
        self.shrinkage_qc_error = None
        self._shrinkage_qc_preset_path = None
        self.step = register_guide_export_step(session)
        self.widget = qt.QGroupBox("Máng hướng dẫn")
        _enforce_input_row_height(self.widget, qt, min_px=0, expand_horiz=False)
        layout = qt.QVBoxLayout(self.widget)
        banner = qt.QLabel(STATUS_TEXT)
        banner.setWordWrap(True)
        layout.addWidget(banner)
        note = qt.QLabel(AUTO_NOTE)
        note.setWordWrap(True)
        layout.addWidget(note)
        form = qt.QFormLayout()
        if callable(getattr(form, "setRowWrapPolicy", None)) and hasattr(qt, "QFormLayout") and hasattr(qt.QFormLayout, "WrapAllRows"):
            form.setRowWrapPolicy(qt.QFormLayout.WrapAllRows)
        layout.addLayout(form)

        def picker(label: str, node_type: str, rows=form) -> Any:
            combo = slicer.qMRMLNodeComboBox()
            combo.nodeTypes = [node_type]
            combo.noneEnabled = True
            if hasattr(combo, "noneDisplay"):
                combo.noneDisplay = "Chưa chọn (không dùng)"
            combo.selectNodeUponCreation = False
            combo.addEnabled = False
            combo.removeEnabled = False
            combo.setMRMLScene(slicer.mrmlScene)
            _enforce_input_row_height(combo, qt, min_px=26)
            rows.addRow(label, combo)
            return combo

        self.ios = picker("Model IOS đã đăng ký", "vtkMRMLModelNode")
        self.rim = picker("Đường viền máng", "vtkMRMLMarkupsCurveNode")
        place = slicer.qSlicerMarkupsPlaceWidget()
        place.setMRMLScene(slicer.mrmlScene)
        place.setButtonsVisible(False)
        place.setParent(self.widget)
        place.hide()
        self._place = place
        self.rim.connect("currentNodeChanged(vtkMRMLNode*)", place.setCurrentNode)
        self.rim.connect("currentNodeChanged(vtkMRMLNode*)", self._cancel_rim_insert)
        self.rim.connect("currentNodeChanged(vtkMRMLNode*)", self._observe_rim_drag)
        rim_row = qt.QHBoxLayout()
        draw = qt.QPushButton("Chấm đường viền trên IOS")
        draw.clicked.connect(self._draw_rim)
        self.draw_rim_button = draw
        self.clear_rim_button = qt.QPushButton("Xóa đường viền")
        self.clear_rim_button.clicked.connect(self._clear_rim)
        rim_row.addWidget(draw)
        rim_row.addWidget(self.clear_rim_button)
        form.addRow(rim_row)
        self.implant_axis = picker("Trục implant thủ công (platform đến chóp)", "vtkMRMLMarkupsLineNode")
        self.window = picker("Cửa sổ (đường qua tâm, kích thước tham khảo)", "vtkMRMLMarkupsLineNode")

        site_defaults = default_arch_site_params()
        preset_defaults = load_guide_preset()
        outer_default = (
            site_defaults.sleeve_seat_mm
            + float(preset_defaults.value("guide.tube_gap_g_mm"))
            + 2.0 * float(preset_defaults.value("guide.lip_width_mm"))
            + 2.0 * float(preset_defaults.value("guide.sw_tube_wall_mm"))
        )
        field_placeholders = {
            "implant_diameter": f"Mặc định nháp: {site_defaults.implant_diameter_mm:.1f} mm",
            "seat": f"Mặc định nháp: {site_defaults.sleeve_seat_mm:.1f} mm",
            "channel": f"Mặc định nháp: {site_defaults.sleeve_channel_mm:.1f} mm",
            "outer": f"Mặc định nháp: {outer_default:.1f} mm",
            "height": f"Mặc định nháp: {site_defaults.sleeve_height_mm:.1f} mm",
            "offset": f"Tự động (mô mềm + {site_defaults.sleeve_occlusal_gap_mm:.1f} mm)",
            "shoulder": f"Mặc định nháp: {site_defaults.seat_shoulder_mm:.1f} mm",
            "undercut": "Mặc định nháp: 0.5",
            "eps": "Gợi ý BSR: 0.001 mm (trống: 0.05 mm)",
            "spacing": f"Mặc định nháp: 0.23 mm (xem trước {PREVIEW_SPACING_MM:g} mm)",
        }
        self.fields = {}
        for key, label in (
            ("implant_diameter", "Đường kính implant khi dùng trục thủ công (mm)"),
            ("seat", "Đường kính hốc sleeve (mm)"),
            ("channel", "Đường kính kênh khoan (mm)"),
            ("outer", "Đường kính ngoài thân giữ sleeve (mm)"),
            ("height", "Chiều cao sleeve (mm)"),
            ("offset", "Offset từ platform đến đáy sleeve (mm)"),
            ("shoulder", "Khoảng cách từ đáy sleeve đến vai hốc (mm)"),
            ("undercut", "Tỷ lệ undercut tối đa (0–1)"),
            ("eps", "Epsilon tia (mm, tham khảo kỹ thuật)"),
            ("spacing", "Bước lưới CAD (mm)"),
        ):
            field = qt.QLineEdit()
            if hasattr(field, "setPlaceholderText") and callable(field.setPlaceholderText):
                field.setPlaceholderText(field_placeholders[key])
            _enforce_input_row_height(field, qt, min_px=26, expand_horiz=True)
            form.addRow(label, field)
            self.fields[key] = (field, label)
        # Splint CUndercutsRemovedModel, R-H §1.4: avoid ray self-hits.
        self.fields["eps"][0].setText("0.001")
        self.opening_side = qt.QComboBox()
        self.opening_side.addItems(["Chọn phía mở hốc", "Về phía miệng (coronal)", "Về phía chóp (apical)"])
        _enforce_input_row_height(self.opening_side, qt, min_px=26)
        form.addRow("Phía mở hốc", self.opening_side)

        self.insertion_box = ctk.ctkCollapsibleButton()
        self.insertion_box.text = "Hướng lắp máng && vùng lẹm (Undercut · NHÁP)"
        layout.addWidget(self.insertion_box)
        directions = qt.QFormLayout(self.insertion_box)
        if callable(getattr(directions, "setRowWrapPolicy", None)) and hasattr(qt, "QFormLayout") and hasattr(qt.QFormLayout, "WrapAllRows"):
            directions.setRowWrapPolicy(qt.QFormLayout.WrapAllRows)
        self.insertion_mode = qt.QComboBox()
        self.insertion_mode.addItems(["Tự động theo trục implant", "Theo đường tham chiếu", "Tùy chỉnh hướng 3D"])
        _enforce_input_row_height(self.insertion_mode, qt, min_px=26)
        directions.addRow("Hướng từ miệng vào mô", self.insertion_mode)
        self.direction = picker("Đường tham chiếu", "vtkMRMLMarkupsLineNode", directions)
        self.direction_spins = (qt.QDoubleSpinBox(), qt.QDoubleSpinBox(), qt.QDoubleSpinBox())
        self.direction_vector_row = qt.QWidget() if hasattr(qt, "QWidget") and callable(qt.QWidget) else None
        if self.direction_vector_row is not None:
            vec_form = qt.QFormLayout(self.direction_vector_row)
            if callable(getattr(vec_form, "setContentsMargins", None)):
                vec_form.setContentsMargins(0, 0, 0, 0)
            if callable(getattr(vec_form, "setSpacing", None)):
                vec_form.setSpacing(4)
            target_form = vec_form
        else:
            target_form = directions
        for axis_label, spin in zip(("X", "Y", "Z"), self.direction_spins):
            spin.setDecimals(3)
            spin.setRange(-_COMPONENT_BOUND, _COMPONENT_BOUND)
            spin.setToolTip("Nhập thành phần hướng từ −1000 đến 1000 (không gồm hai đầu). Có thể thu nhỏ cả vector.")
            spin.setSingleStep(.01)
            _enforce_input_row_height(spin, qt, min_px=26, expand_horiz=True)
            spin.connect("valueChanged(double)", self._input_changed)
            target_form.addRow(axis_label, spin)
        if self.direction_vector_row is not None:
            directions.addRow(self.direction_vector_row)
            if callable(getattr(self.direction_vector_row, "setVisible", None)):
                self.direction_vector_row.setVisible(False)
        self.insertion_button = qt.QPushButton("Kiểm hướng lắp && vùng lẹm")
        if callable(getattr(self.insertion_button, "setMinimumHeight", None)):
            self.insertion_button.setMinimumHeight(26)
        self.insertion_button.clicked.connect(self._check_insertion)
        directions.addRow(self.insertion_button)
        self.insertion_status = qt.QLabel()
        self.insertion_status.setTextFormat(qt.Qt.PlainText)
        self.insertion_status.setWordWrap(True)
        directions.addRow(self.insertion_status)
        self.undercut_heatmap_check = qt.QCheckBox("Hiển thị bản đồ màu góc lẹm 3D (NHÁP)")
        self.undercut_heatmap_check.setChecked(True)
        self.undercut_heatmap_check.connect("toggled(bool)", self._sync_undercut_heatmap)
        directions.addRow(self.undercut_heatmap_check)
        self.sleeve_check_button = qt.QPushButton("Kiểm tra sleeve offset && khe hở ống dẫn")
        if callable(getattr(self.sleeve_check_button, "setMinimumHeight", None)):
            self.sleeve_check_button.setMinimumHeight(26)
        self.sleeve_check_button.clicked.connect(self._on_check_sleeve_offset)
        directions.addRow(self.sleeve_check_button)
        self.sleeve_check_status = qt.QLabel()
        self.sleeve_check_status.setTextFormat(qt.Qt.PlainText)
        self.sleeve_check_status.setWordWrap(True)
        directions.addRow(self.sleeve_check_status)
        self._insertion_timer = qt.QTimer(self.widget)
        self._insertion_timer.setInterval(100)
        self._insertion_timer.timeout.connect(self._finish_insertion)
        self.insertion_mode.connect("currentIndexChanged(int)", self._input_changed)

        self.drill_status = qt.QLabel("")
        self.drill_status.setTextFormat(qt.Qt.PlainText)
        self.drill_status.setWordWrap(True)
        self.drill_status.setVisible(False)
        layout.addWidget(self.drill_status)

        self.drill_box = ctk.ctkCollapsibleButton()
        self.drill_box.text = "Trình tự mũi khoan && Cữ 3D · NHÁP"
        self.drill_box.collapsed = True
        layout.addWidget(self.drill_box)
        drill_layout = qt.QVBoxLayout(self.drill_box)
        warning = qt.QLabel(_DEMO_DRILL_WARNING_TEXT)
        warning.setWordWrap(True)
        self._drill_warning = warning
        drill_layout.addWidget(warning)
        self.drill_kit = qt.QComboBox()
        self.drill_kit.addItems(["Mô phỏng V2-03 (chỉ mô phỏng)", "Chưa chọn kit"])
        _enforce_input_row_height(self.drill_kit, qt, min_px=26)
        drill_layout.addWidget(self.drill_kit)
        self.drill_kit.connect("currentIndexChanged(int)", self._refresh_drill)
        self.drill_box.toggled.connect(self._refresh_drill)
        self.widget.connect("destroyed(QObject*)", self._dispose_drill)

        self.advanced = ctk.ctkCollapsibleButton()
        self.advanced.text = "Nâng cao · Đường nướu và bề mặt"
        self.advanced.collapsed = True
        layout.addWidget(self.advanced)
        details = qt.QFormLayout(self.advanced)
        details.setRowWrapPolicy(qt.QFormLayout.WrapAllRows)
        hint = qt.QLabel("Theo vị trí trụ hiện tại, chấm lần lượt má rồi lưỡi trên IOS đã ghép "
                         "(ít nhất hai cặp dọc cung). Kéo đường gợi ý để sửa. "
                         "Bỏ chọn đường viền máng để trở về đường tự động.")
        hint.setWordWrap(True)
        details.addRow(hint)
        rim_actions = qt.QHBoxLayout()
        self.open_rim_button = qt.QPushButton("Vẽ đường mở")
        self.open_rim_button.clicked.connect(lambda: self._draw_rim(open_curve=True))
        self.insert_rim_button = qt.QPushButton("Chèn điểm trên đoạn")
        self.insert_rim_button.clicked.connect(self._start_rim_insert)
        self.undo_rim_button = qt.QPushButton("Hoàn tác khép biên")
        self.undo_rim_button.clicked.connect(self._undo_rim_closure)
        for button in (self.open_rim_button, self.insert_rim_button, self.undo_rim_button):
            rim_actions.addWidget(button)
        details.addRow(rim_actions)
        self.gingiva_amount = qt.QComboBox()
        for amount in load_gingiva_preset()["inflation"]["amounts_mm"]:
            self.gingiva_amount.addItem(f"{amount:g}".replace(".", ",") + " mm")
        self.gingiva_amount.setToolTip(
            "ESTIMATED · Cần bác sĩ xác nhận. Mức đệm khác 0 sẽ chặn dựng máng đến khi hoàn tất tích hợp.")
        self.gingiva_amount.connect("currentIndexChanged(int)", self._input_changed)
        details.addRow("Đệm mô mềm nướu (0–0,8 mm · bsr_observed)", self.gingiva_amount)
        self.gingival_marks = picker("Mốc nướu má – lưỡi", "vtkMRMLMarkupsFiducialNode", details)
        mark = qt.QPushButton("Chấm mốc nướu trên IOS")
        mark.clicked.connect(self._draw_marks)
        details.addRow(mark)
        self.margins = (qt.QDoubleSpinBox(), qt.QDoubleSpinBox())
        for side, spin in zip(("má", "lưỡi"), self.margins):
            spin.setSuffix(" mm")
            spin.setSingleStep(.1)
            _enforce_input_row_height(spin, qt, min_px=26, expand_horiz=True)
            details.addRow(f"Mở rộng phía {side}", spin)
            spin.connect("valueChanged(double)", self._input_changed)
        self.gingival_button = qt.QPushButton("Gợi ý đường nướu")
        self.gingival_button.clicked.connect(self._suggest_gingival)
        details.addRow(self.gingival_button)
        self.decimate_check = qt.QCheckBox("Giảm mặt · giữ 97,5 %")
        self.hugging_check = qt.QCheckBox("Làm khít · tầm kéo = khe + 0,005 mm")
        for toggle in (self.decimate_check, self.hugging_check):
            details.addRow(toggle)
            toggle.connect("toggled(bool)", self._input_changed)

        self.export_button = qt.QPushButton(EXPORT_BUTTON_TEXT)
        if callable(getattr(self.export_button, "setToolTip", None)):
            self.export_button.setToolTip(EXPORT_BUTTON_TEXT)
        self.export_button.clicked.connect(self._on_export_clicked)
        self.preview_button = qt.QPushButton("Xem trước nhanh (nháp)")
        if callable(getattr(self.preview_button, "setToolTip", None)):
            self.preview_button.setToolTip("Xem trước nhanh máng phẫu thuật (bản nháp, không dùng in STL)")
        self.preview_button.clicked.connect(self._on_preview_clicked)
        buttons = qt.QVBoxLayout()
        if callable(getattr(buttons, "setSpacing", None)):
            buttons.setSpacing(4)
        for button in (self.preview_button, self.export_button):
            if callable(getattr(button, "setMinimumHeight", None)):
                button.setMinimumHeight(28)
            button.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Fixed)
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self._preview_timer = qt.QTimer(self.widget)
        self._preview_timer.setInterval(75)
        self._preview_timer.timeout.connect(self._finish_preview)
        self._package_timer = qt.QTimer(self.widget)
        self._package_timer.setInterval(100)
        self._package_timer.timeout.connect(self._finish_package)
        self._suggestion_timer = qt.QTimer(self.widget)
        self._suggestion_timer.setInterval(100)
        self._suggestion_timer.timeout.connect(self._finish_suggestion)
        self.status = qt.QLabel("")
        self.status.setWordWrap(True)
        self.status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.status)
        self.sleeve_fit_qc_status = qt.QLabel("")
        self.sleeve_fit_qc_status.setWordWrap(True)
        self.sleeve_fit_qc_status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.sleeve_fit_qc_status)
        self.print_support_qc_status = qt.QLabel("")
        self.print_support_qc_status.setWordWrap(True)
        self.print_support_qc_status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.print_support_qc_status)
        self.export_package_qc_status = qt.QLabel("")
        self.export_package_qc_status.setWordWrap(True)
        self.export_package_qc_status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.export_package_qc_status)
        self.irrigation_stackup_qc_status = qt.QLabel("")
        self.irrigation_stackup_qc_status.setWordWrap(True)
        self.irrigation_stackup_qc_status.setTextFormat(qt.Qt.PlainText)
        layout.addWidget(self.irrigation_stackup_qc_status)
        self.sterilization_qc_banner = qt.QLabel("")
        self.sterilization_qc_banner.setWordWrap(True)
        self.sterilization_qc_banner.setTextFormat(qt.Qt.PlainText)
        self.sterilization_qc_banner.setVisible(False)
        layout.addWidget(self.sterilization_qc_banner)
        self.shrinkage_qc_banner = qt.QLabel("")
        self.shrinkage_qc_banner.setWordWrap(True)
        self.shrinkage_qc_banner.setTextFormat(qt.Qt.PlainText)
        self.shrinkage_qc_banner.setVisible(False)
        layout.addWidget(self.shrinkage_qc_banner)
        for field, _ in self.fields.values():
            field.connect("textChanged(QString)", self._input_changed)
        self.opening_side.connect("currentIndexChanged(int)", self._input_changed)
        for picker_widget in (self.ios, self.rim, self.implant_axis, self.direction, self.window, self.gingival_marks):
            picker_widget.connect("currentNodeChanged(vtkMRMLNode*)", self._input_changed)
        self.refresh()

    def _input_changed(self, *_args: Any) -> None:
        if self._disposed:
            return
        self.refresh()
        if getattr(self, "on_change", None):
            self.on_change()

    def _drill_box_layout(self) -> Any:
        box = getattr(self, "drill_box", None)
        lay_fn = getattr(box, "layout", None) if box is not None else None
        return lay_fn() if callable(lay_fn) else None

    @staticmethod
    def _detach_drill_widget(w: Any, layout: Any = None) -> None:
        if w is None:
            return
        if layout is not None and callable(getattr(layout, "removeWidget", None)):
            layout.removeWidget(w)
        if callable(getattr(w, "hide", None)):
            w.hide()
        if callable(getattr(w, "setVisible", None)):
            w.setVisible(False)
        if callable(getattr(w, "setParent", None)):
            w.setParent(None)

    @staticmethod
    def _is_drill_panel_widget(w: Any) -> bool:
        if w is None:
            return False
        raw = getattr(w, "objectName", "")
        name = raw() if callable(raw) else raw
        return str(name or "") == "DrillProtocolPanelWidget"

    def _sweep_orphan_drill_widgets(self, keep: Any = None) -> None:
        layout = self._drill_box_layout()
        if layout is None:
            return
        count_fn = getattr(layout, "count", None)
        item_at_fn = getattr(layout, "itemAt", None)
        if not (callable(count_fn) and callable(item_at_fn)):
            return
        raw_count = count_fn()
        if isinstance(raw_count, bool) or not isinstance(raw_count, int):
            return
        strays = []
        for idx in range(raw_count - 1, -1, -1):
            item = item_at_fn(idx)
            w_fn = getattr(item, "widget", None) if item is not None else None
            w = w_fn() if callable(w_fn) else None
            if w is None or w is keep:
                continue
            if self._is_drill_panel_widget(w):
                strays.append(w)
        for w in strays:
            self._detach_drill_widget(w, layout)
            if callable(getattr(w, "deleteLater", None)):
                w.deleteLater()
        if strays and callable(getattr(layout, "activate", None)):
            layout.activate()

    def _dispose_drill(self, *_args):
        layout = self._drill_box_layout()
        panel, self.drill_panel = self.drill_panel, None
        if panel is not None:
            w = getattr(panel, "widget", None)
            if w is not None:
                self._detach_drill_widget(w, layout)
            panel.dispose()
        self._sweep_orphan_drill_widgets(keep=None)
        if layout is not None and callable(getattr(layout, "activate", None)):
            layout.activate()

    def _clinician_allowed(self) -> bool:
        gate = getattr(self.session, "gate", None)
        layers = getattr(self.session, "layers", None)
        return getattr(gate, "is_intake_blocked", None) is False and getattr(layers, "mode", None) == "clinician"

    def _verified_vendor_drill_sequence(self) -> Any:
        provider = getattr(self, "drilling_sequence_provider", None)
        if not callable(provider):
            return None
        try:
            seq = provider()
        except Exception:  # noqa: BLE001 - fail closed
            return None
        if seq is None:
            return None
        from ivn.drill_protocol import DrillingSequence
        from ivn.report_data import is_simulated_kit

        if not isinstance(seq, DrillingSequence):
            return None
        if is_simulated_kit(getattr(seq, "kit", None)):
            return None
        try:
            seq.validate()
        except Exception:  # noqa: BLE001 - fail closed
            return None
        return seq

    def _drill_available(self) -> bool:
        s = self.session
        if not self._clinician_allowed():
            return False
        if bool(getattr(s, "demo_mode", False)) and not is_clinic_case(s):
            return (
                bool(s.is_real_case())
                and is_real_key(getattr(s.demo_bundle, "case_key", None))
                and getattr(s.demo_bundle, "data_kind", None) == REAL_DATA_KIND
            )
        return self._verified_vendor_drill_sequence() is not None

    @staticmethod
    def _render_vendor_drill_readonly(panel: Any, sequence: Any) -> None:
        """Render a verified vendor DrillingSequence read-only in DrillProtocolPanel (no collar sim)."""
        import qt
        from ivn.report_data import build_drill_protocol_table
        from ..logic.drill_sequence_qc_step import (
            evaluate_drilling_sequence_with_preset,
            format_drill_sequence_qc_status,
        )

        panel.clear()
        data = build_drill_protocol_table(sequence)
        panel.table.setColumnCount(len(data["headers"]))
        panel.table.setHorizontalHeaderLabels(data["headers"])
        role_col = _find_drill_role_column(data["headers"])
        panel.table.setRowCount(len(data["rows"]))
        for row_idx, values in enumerate(data["rows"]):
            for col_idx, value in enumerate(values):
                cell_text = str(value)
                tip_text: Optional[str] = None
                if role_col is not None and col_idx == role_col:
                    cell_text, tip_text = format_drill_role_vi(value)
                item = qt.QTableWidgetItem(cell_text)
                if tip_text is not None and hasattr(item, "setToolTip") and callable(item.setToolTip):
                    item.setToolTip(tip_text)
                panel.table.setItem(row_idx, col_idx, item)
        if hasattr(panel.table, "resizeColumnsToContents"):
            panel.table.resizeColumnsToContents()
        # Keep panel.sequence / panel._opening None so row clicks never trigger simulated 3D collar mesh.
        panel.sequence = None
        panel._opening = None
        panel.vendor_sequence = sequence
        try:
            qc, diag, preset = evaluate_drilling_sequence_with_preset(
                sequence, preset_path=getattr(panel, "_qc_preset_path", None),
            )
        except Exception:  # noqa: BLE001 - advisory QC fails closed without dropping read-only table
            panel.sequence_qc = None
            panel.sequence_qc_diagnostics = None
            panel.sequence_qc_error = "QC_UNAVAILABLE"
            qc_line = format_drill_sequence_qc_status(None, None, None)
        else:
            panel.sequence_qc = qc
            panel.sequence_qc_diagnostics = diag
            panel.sequence_qc_error = None
            qc_line = format_drill_sequence_qc_status(qc, diag, preset)
        panel.status.setText(
            _sanitize_status(
                f'{data["title"]}\nChế độ chỉ đọc (catalog hãng · không mô phỏng cữ 3D). '
                f'Nguồn {data["source"]}\n{qc_line}'
            )
        )

    def _cached_teeth_and_jaw(self, bundle: Any, plan: Any) -> tuple:
        """Cache extracted CBCT teeth surface cloud per immutable mask identity to eliminate ~0.9s UI stalls."""
        jaw = {"mandible": "lower", "maxilla": "upper"}.get(getattr(bundle, "pathway", None))
        if jaw is not None and getattr(plan, "catalog_ref", None) is None:
            masks = getattr(bundle, "masks", None) or {}
            mask = masks.get(f"{jaw}_teeth")
            aff = getattr(bundle, "volume_affine_lps", None)
            seg_meta = getattr(bundle, "seg_meta", None) or {}
            mask_sha = seg_meta.get("mask_sha256")
            if mask is not None and aff is not None and mask_sha:
                try:
                    aff_bytes = np.asarray(aff, dtype=np.float64).tobytes()
                    m_arr = getattr(mask, "data", mask)
                    cache_key = (id(bundle), jaw, str(mask_sha), id(mask), tuple(np.asarray(m_arr).shape), aff_bytes)
                    cached = getattr(self, "_teeth_jaw_cache", None)
                    if cached is not None and cached[0] == cache_key:
                        return cached[1]
                    res = self._teeth_and_jaw(bundle, plan)
                    self._teeth_jaw_cache = (cache_key, res)
                    return res
                except Exception as exc:  # noqa: BLE001 - fall back to uncached path on unexpected types
                    logging.getLogger(__name__).debug("GuideExportPanel: teeth/jaw cache fallback (%s)", type(exc).__name__)
        return self._teeth_and_jaw(bundle, plan)

    def _refresh_drill(self, *_args):
        if self._disposed or self.drill_box.collapsed or self.session.current_step != 7:
            self._dispose_drill()
            return
        if self.drill_panel is None or getattr(self.drill_panel, "widget", None) is None:
            if self.drill_panel is not None:
                self._dispose_drill()
            else:
                self._sweep_orphan_drill_widgets(keep=None)
            self.drill_panel = DrillProtocolPanel(self.drill_box)
            self.drill_box.layout().addWidget(self.drill_panel.widget)
        self._sweep_orphan_drill_widgets(keep=getattr(self.drill_panel, "widget", None))
        panel = self.drill_panel
        panel.clear()
        try:
            s = self.session
            if approval_required(s):
                if not self._clinician_allowed():
                    raise GuidePipelineError("Cần chế độ bác sĩ và hồ sơ không bị khóa QC.")
                seq = self._verified_vendor_drill_sequence()
                if seq is None:
                    raise GuidePipelineError(MISSING_KIT_STATUS_TEXT)
                self._render_vendor_drill_readonly(panel, seq)
                return
            if not self._drill_available() or self.drill_kit.currentIndex != 0:
                raise GuidePipelineError("Cần ca mẫu và kit mô phỏng V2-03.")
            pose = s.current_real_pose()
            if pose is None or self.implant_axis.currentNode() is not None:
                raise GuidePipelineError("Cần vị trí implant ở Bước 7.")
            plan = pose.to_plan()
            teeth, jaw = self._cached_teeth_and_jaw(s.demo_bundle, plan)
            demo, sleeve, kit, review, opening = simulated_drill_inputs(plan, teeth, jaw)
            panel.refresh(demo, sleeve, kit, review, opening_direction_lps=opening, defer_preview=True)
        except Exception as exc:  # No partial table or collar on missing catalog/preset data.
            panel.clear(_sanitize_status(str(exc)))

    def _direction_key(self):
        if not hasattr(self, "insertion_mode"):
            return (0, None)
        mode = self.insertion_mode.currentIndex
        if mode == 1:
            line = self.direction.currentNode()
            return mode, line.GetMTime() if line is not None else None, self._node_key(line)
        return mode, tuple(spin.value for spin in self.direction_spins) if mode == 2 else None

    def _direction_override(self):
        if not hasattr(self, "insertion_mode") or self.insertion_mode.currentIndex == 0:
            return None
        if self.insertion_mode.currentIndex == 1:
            node = self.direction.currentNode()
            if node is None or node.GetNumberOfControlPoints() != 2:
                raise GuidePipelineError("Chọn đường tham chiếu có hai điểm.")
            a, b = points_from_markups_node(node, minimum=2)
            vector = b - a
        elif self.insertion_mode.currentIndex == 2:
            vector = tuple(spin.value for spin in self.direction_spins)
            if not all(-_COMPONENT_BOUND < c < _COMPONENT_BOUND for c in vector):
                raise GuidePipelineError("Thành phần vector không hữu hạn hoặc chạm giới hạn ô nhập.")
        else:
            raise GuidePipelineError("Chọn chế độ hướng lắp.")
        bundle = self.session.demo_bundle
        if bundle is None:
            raise GuidePipelineError("Cần nạp ca để kiểm tra hướng lắp.")
        return checked_direction(vector, bundle.pathway, self._implant_plan().axis_lps)

    def _clear_undercut_heatmap(self) -> None:
        node, self.undercut_heatmap_node = getattr(self, "undercut_heatmap_node", None), None
        if node is not None and hasattr(node, "GetScene") and node.GetScene() is not None:
            node.GetScene().RemoveNode(node)

    def _sync_undercut_heatmap(self, *_args: Any) -> None:
        if self._disposed:
            return
        self._clear_undercut_heatmap()
        toggle = getattr(self, "undercut_heatmap_check", None)
        if toggle is not None and not bool(toggle.checked):
            return
        estimate = getattr(self, "last_insertion", None)
        if (
            estimate is None
            or estimate.status != "ESTIMATED"
            or getattr(estimate, "undercut_scalars", None) is None
            or getattr(estimate, "closed_vertices_lps", None) is None
            or getattr(estimate, "closed_faces", None) is None
        ):
            return
        try:
            import slicer
        except Exception:  # noqa: BLE001
            return
        if getattr(slicer, "mrmlScene", None) is None:
            return
        try:
            self.undercut_heatmap_node = publish_undercut_heatmap_node(
                estimate.closed_vertices_lps,
                estimate.closed_faces,
                estimate.undercut_scalars,
            )
        except Exception:  # noqa: BLE001 - diagnostic overlay failure must never corrupt workflow state
            self.undercut_heatmap_node = None

    def _manual_offset_override(self) -> Optional[float]:
        fields = getattr(self, "fields", None)
        if not isinstance(fields, dict) or "offset" not in fields:
            return None
        text = fields["offset"][0].text.strip()
        return None if not text else self._value("offset")

    def _bump_preview_stage_gen(self) -> int:
        lock = getattr(self, "_preview_stage_lock", None)
        if lock is None:
            lock = Lock()
            self._preview_stage_lock = lock
        with lock:
            new_gen = int(getattr(self, "_preview_stage_gen", 0)) + 1
            self._preview_stage_gen = new_gen
            self._preview_stage_text = ""
            return new_gen

    def _set_preview_stage(self, stage_text: str, *, gen: Optional[int] = None) -> None:
        lock = getattr(self, "_preview_stage_lock", None)
        if lock is None:
            lock = Lock()
            self._preview_stage_lock = lock
        with lock:
            cur_gen = int(getattr(self, "_preview_stage_gen", 0))
            if gen is not None and int(gen) != cur_gen:
                return
            self._preview_stage_text = str(stage_text or "")

    def _get_preview_stage(self) -> str:
        lock = getattr(self, "_preview_stage_lock", None)
        if lock is None:
            return str(getattr(self, "_preview_stage_text", "") or "")
        with lock:
            return str(getattr(self, "_preview_stage_text", "") or "")

    def _on_check_sleeve_offset(self) -> Any:
        """Diagnostic-only Step 7 sleeve offset_mm & sleeve_clearance_mm check (zero CS-2 / ReviewGraph effect)."""
        if (
            self._disposed
            or self._insertion_job
            or self._preview_future
            or getattr(self, "_package_job", None)
            or getattr(self, "_suggestion_job", None)
            or not self._clinician_allowed()
        ):
            return None
        if hasattr(self, "_place"):
            self._place.setPlaceModeEnabled(False)
        self.refresh()
        busy_msg = "Đang kiểm tra sleeve offset & khe hở ống dẫn…"
        busy_cb = getattr(self, "on_busy_changed", None)
        busy_started = False
        cursor_overridden = False
        any_indicator = False
        qt_mod_for_cursor = None
        if hasattr(self, "sleeve_check_status"):
            _set_guide_qc_label(self.sleeve_check_status, busy_msg, explicit_status="UNKNOWN")
            repaint_lbl = getattr(self.sleeve_check_status, "repaint", None)
            if callable(repaint_lbl):
                try:
                    repaint_lbl()
                    any_indicator = True
                except (RuntimeError, TypeError, ValueError) as exc:
                    logging.getLogger(__name__).debug(
                        "GuideExportPanel._on_check_sleeve_offset: repaint skipped (%s)", type(exc).__name__
                    )
        if callable(busy_cb):
            try:
                busy_cb(True, busy_msg)
                busy_started = True
                any_indicator = True
            except Exception as exc:  # noqa: BLE001 - UI busy indicator must never break diagnostics
                logging.getLogger(__name__).debug(
                    "GuideExportPanel._on_check_sleeve_offset: busy_cb(True) skipped (%s)", type(exc).__name__
                )
        else:
            import sys

            qt_mod_for_cursor = sys.modules.get("qt")
            app = getattr(qt_mod_for_cursor, "QApplication", None) if qt_mod_for_cursor is not None else None
            set_cursor = getattr(app, "setOverrideCursor", None) if app is not None else None
            wait_cursor = (
                getattr(getattr(qt_mod_for_cursor, "Qt", None), "WaitCursor", None)
                if qt_mod_for_cursor is not None
                else None
            )
            if callable(set_cursor) and wait_cursor is not None:
                cursor_arg = wait_cursor
                qcursor_cls = getattr(qt_mod_for_cursor, "QCursor", None)
                if callable(qcursor_cls):
                    try:
                        cursor_arg = qcursor_cls(wait_cursor)
                    except (RuntimeError, TypeError, ValueError):
                        cursor_arg = wait_cursor
                try:
                    set_cursor(cursor_arg)
                    cursor_overridden = True
                    any_indicator = True
                except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                    logging.getLogger(__name__).debug(
                        "GuideExportPanel._on_check_sleeve_offset: setOverrideCursor skipped (%s)", type(exc).__name__
                    )
            proc = getattr(app, "processEvents", None) if app is not None else None
            if callable(proc):
                ev_loop = getattr(qt_mod_for_cursor, "QEventLoop", None)
                flags = getattr(ev_loop, "ExcludeUserInputEvents", None) if ev_loop is not None else None
                try:
                    if flags is not None:
                        proc(flags)
                    else:
                        proc()
                except (RuntimeError, TypeError, ValueError) as exc:
                    logging.getLogger(__name__).debug(
                        "GuideExportPanel._on_check_sleeve_offset: processEvents skipped (%s)", type(exc).__name__
                    )
        if any_indicator:
            self._sync_busy_indicator_epoch = int(getattr(self, "_sync_busy_indicator_epoch", 0)) + 1
        try:
            mesh = self._registered_mesh()
            plan = self._implant_plan()
            est = getattr(self, "last_insertion", None)
            closed_mesh = (
                (est.closed_vertices_lps, est.closed_faces)
                if est is not None
                and getattr(est, "closed_vertices_lps", None) is not None
                and getattr(est, "closed_faces", None) is not None
                else None
            )
            diag = inspect_pose_sleeve_offset(
                mesh,
                plan,
                offset_override_mm=self._manual_offset_override(),
                closed_mesh=closed_mesh,
                strict=True,
            )
            self.last_sleeve_check = diag
            if hasattr(self, "sleeve_check_status"):
                _set_guide_qc_label(
                    self.sleeve_check_status,
                    _humanize_guide_ui_text(format_sleeve_diagnostic(diag)),
                    explicit_status=getattr(diag, "clearance_status", "UNKNOWN"),
                )
            return diag
        except (DecisionError, GuideError, MeshError, WorkflowGateError, frames.FrameError, ValueError, RuntimeError, TypeError) as exc:
            self.last_sleeve_check = None
            if hasattr(self, "sleeve_check_status"):
                _set_guide_qc_label(self.sleeve_check_status, _format_step7_blocked_status(exc), explicit_status="BLOCKED")
            return None
        finally:
            if cursor_overridden and qt_mod_for_cursor is not None:
                app = getattr(qt_mod_for_cursor, "QApplication", None)
                restore_cursor = getattr(app, "restoreOverrideCursor", None) if app is not None else None
                if callable(restore_cursor):
                    try:
                        restore_cursor()
                    except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                        logging.getLogger(__name__).debug(
                            "GuideExportPanel._on_check_sleeve_offset: restoreOverrideCursor skipped (%s)",
                            type(exc).__name__,
                        )
            if busy_started and callable(busy_cb):
                try:
                    busy_cb(False, None)
                except Exception as exc:  # noqa: BLE001 - never mask original outcome or leave bar stuck
                    logging.getLogger(__name__).debug(
                        "GuideExportPanel._on_check_sleeve_offset: busy_cb(False) skipped (%s)", type(exc).__name__
                    )
            reveal_widget_in_scroll(
                getattr(self, "sleeve_check_status", None),
                guard=lambda: not getattr(self, "_disposed", False),
            )

    def _clear_insertion_busy_status(self) -> None:
        status_lbl = getattr(self, "status", None)
        if status_lbl is None or not hasattr(status_lbl, "setText"):
            return
        raw = getattr(status_lbl, "text", "")
        cur = raw() if callable(raw) else raw
        if str(cur or "") == _INSERTION_BUSY_STATUS:
            status_lbl.setText("")

    def _cancel_insertion(self):
        if self._insertion_job is not None:
            self._insertion_timer.stop()
            self._insertion_job[0].cancel()
            self._insertion_job = None
        self._clear_insertion_busy_status()
        self._clear_undercut_heatmap()
        self.last_insertion = self._insertion_error = None
        self.last_sleeve_check = None

    def _reset_insertion(self):
        self._cancel_insertion()
        try:
            # The fitted occlusal normal is available in prepare_pose only.
            # Do not rebuild the teeth surface on each spin-box change.
            self._direction_override()
        except (DecisionError, GuideError, WorkflowGateError, frames.FrameError, ValueError, RuntimeError, TypeError) as exc:
            self._insertion_error = _sanitize_status(str(exc)) or "Hướng lắp không hợp lệ."
        context = getattr(self, "_context", None)
        missing_ios = context is not None and len(context) > 3 and context[3] is None
        if hasattr(self, "insertion_status"):
            source = {0: "Hướng tự động theo mặt nhai quanh trục implant.",
                      1: "Hướng theo đường tham chiếu.",
                      2: "Hướng theo vector LPS đã nhập."}
            mode = getattr(getattr(self, "insertion_mode", None), "currentIndex", 0)
            if self._insertion_error:
                text = f"BLOCKED · {self._insertion_error}"
            elif missing_ios:
                text = f"Cần ghép IOS–CBCT ở Bước 4 trước khi đo vùng lẹm. {source.get(mode, '')}"
            else:
                text = f"Chưa đo vùng lẹm trên IOS đã ghép. {source.get(mode, '')}"
            _set_guide_qc_label(self.insertion_status, text, explicit_status="BLOCKED" if self._insertion_error else "")
            if hasattr(self.insertion_status, "setToolTip") and callable(self.insertion_status.setToolTip):
                self.insertion_status.setToolTip("")
        if hasattr(self, "sleeve_check_status"):
            if missing_ios:
                _set_guide_qc_label(
                    self.sleeve_check_status,
                    "Cần ghép IOS–CBCT ở Bước 4 trước khi kiểm tra sleeve offset & khe hở ống dẫn.",
                    explicit_status="",
                )
            else:
                _set_guide_qc_label(
                    self.sleeve_check_status,
                    "Chưa kiểm tra trực tiếp độ lệch sleeve và khe hở ống dẫn (ESTIMATED).",
                    explicit_status="",
                )

    @staticmethod
    def _measure_insertion(bundle, plan, mesh, max_fraction, eps, sleeve_offset_mm=None):
        teeth, jaw = GuideExportPanel._teeth_and_jaw(bundle, plan)
        return measure_pose_insertion(
            mesh, plan, teeth, jaw, bundle.guide_options, max_fraction, eps,
            sleeve_offset_mm=sleeve_offset_mm,
        )

    def _check_insertion(self):
        if (self._disposed or self._insertion_job or self._preview_future or self._package_job
                or self._suggestion_job or not self._clinician_allowed()):
            return
        self._place.setPlaceModeEnabled(False)
        self.refresh()
        self._reset_insertion()
        try:
            if self._insertion_error:
                raise GuidePipelineError(self._insertion_error)
            if not self._insertion_mode_allowed() or self.session.current_real_pose() is None:
                raise GuidePipelineError("Cần pose Bước 7 và IOS ghép tự động, bỏ chọn dữ liệu thủ công.")
            mesh = tuple(a.copy() for a in self._registered_mesh())
            offset_override = self._manual_offset_override()
            future = self._executor.submit(
                self._measure_insertion,
                self._snapshot(for_insertion=True),
                self._implant_plan(),
                mesh,
                self._opt("undercut", .5),
                self._opt("eps", .05),
                offset_override,
            )
            self._insertion_job = future, self._revision, self._export_key()
            self.insertion_status.setText("Đang đo vùng lẹm trên vùng phủ máng nháp…")
            if hasattr(self, "status") and hasattr(self.status, "setText"):
                self.status.setText(_INSERTION_BUSY_STATUS)
            self._insertion_timer.start()
        except Exception as exc:
            self._block_insertion(str(exc))
        self._input_changed()

    def _block_insertion(self, reason):
        self._clear_undercut_heatmap()
        self.last_insertion = None
        self.last_sleeve_check = None
        safe_reason = _sanitize_status(str(reason))
        self._insertion_error = safe_reason
        self._reset()
        _set_guide_qc_label(self.insertion_status, _format_step7_blocked_status(safe_reason), explicit_status="BLOCKED")

    def _finish_insertion(self):
        job = self._insertion_job
        if job is None or not job[0].done():
            return
        self._insertion_job = None
        self._insertion_timer.stop()
        self._clear_insertion_busy_status()
        try:
            if job[1:] != (self._revision, self._export_key()):
                return
            estimate = self.last_insertion = job[0].result()
            self.last_sleeve_check = getattr(estimate, "sleeve_diagnostic", None)
            check = estimate.check
            vector = ", ".join(f"{c:.5f}" for c in check.direction)
            extra = ""
            scalars = getattr(estimate, "undercut_scalars", None)
            if scalars is not None and scalars.undercut_angle_deg is not None:
                ang = np.asarray(scalars.undercut_angle_deg, dtype=np.float64)
                finite_ang = ang[np.isfinite(ang)]
                max_ang = float(finite_ang.max()) if finite_ang.size else 0.0
                extra = f"\nGóc lẹm đỉnh tối đa {max_ang:.1f}°"
                if scalars.depth_mm is not None:
                    dep = np.asarray(scalars.depth_mm, dtype=np.float64)
                    under_dep = dep[scalars.is_undercut]
                    if under_dep.size == 0:
                        dep_txt = "0.000 mm"
                    elif np.any(np.isnan(under_dep)):
                        finite_dep = under_dep[np.isfinite(under_dep)]
                        hi_txt = f"{float(finite_dep.max()):.3f}" if finite_dep.size else ">=cận"
                        dep_txt = f"{hi_txt} mm (có đỉnh vượt cận quét)"
                    else:
                        dep_txt = f"{float(under_dep.max()):.3f} mm"
                    extra += f" · độ sâu lẹm tối đa {dep_txt}"
                if scalars.above_limit is not None and scalars.depth_limit_mm is not None:
                    n_above = int(np.sum(scalars.above_limit))
                    extra += f" ({n_above} đỉnh vượt khe {scalars.depth_limit_mm:g} mm)"
                extra += "."
            message = (f"ESTIMATED · Vùng lẹm cần block-out {check.fraction:.3%} "
                       f"({check.undercut_area_mm2:.2f}/{check.region_area_mm2:.2f} mm²), "
                       f"giới hạn {check.max_fraction:.3%}.{extra}\n"
                       "Hướng lắp trục máng: đã chọn (di chuột xem tọa độ trục hướng lắp) · Cần bác sĩ xác nhận.")
            if hasattr(self.insertion_status, "setToolTip") and callable(self.insertion_status.setToolTip):
                self.insertion_status.setToolTip(f"Vector hướng lắp LPS (đơn vị): ({vector})")
            if hasattr(self, "sleeve_check_status") and self.last_sleeve_check is not None:
                _set_guide_qc_label(
                    self.sleeve_check_status,
                    _humanize_guide_ui_text(format_sleeve_diagnostic(self.last_sleeve_check)),
                    explicit_status=getattr(self.last_sleeve_check, "clearance_status", "UNKNOWN"),
                )
            if not check.passed:
                self._block_insertion(message)
            else:
                _set_guide_qc_label(self.insertion_status, message, explicit_status="PASS")
                self._sync_undercut_heatmap()
            reveal_widget_in_scroll(
                getattr(self, "insertion_status", None),
                guard=lambda: not getattr(self, "_disposed", False),
            )
        except Exception as exc:
            if hasattr(self.insertion_status, "setToolTip") and callable(self.insertion_status.setToolTip):
                self.insertion_status.setToolTip("")
            self._block_insertion(str(exc))
        finally:
            self._input_changed()

    def _watch(self, nodes: tuple) -> None:
        if nodes == self._watched:
            return
        for node, tag in self._observers:
            node.RemoveObserver(tag)
        self._watched = nodes
        self._observers = []
        for node in nodes:
            for attr in ("PointModifiedEvent", "PointAddedEvent", "PointRemovedEvent",
                         "PointPositionDefinedEvent", "PointPositionUndefinedEvent",
                         "MeshModifiedEvent", "TransformModifiedEvent"):
                event = getattr(node, attr, None)
                if event is not None:
                    self._observers.append((node, node.AddObserver(event, self._geometry_changed)))

    def _reset_case_options(self):
        """Detach the previous case's markups without deleting a clinician's edits."""
        # Set before changing controls, whose signals can re-enter refresh().
        self._option_bundle = self.session.demo_bundle
        self._cancel_rim_insert()
        self._discard_rim_undo()
        self._observe_rim_drag(None)
        for node in tuple(getattr(self, "_owned_rim_nodes", ())):
            if self.rim.currentNode() is node:
                self.rim.setCurrentNode(None)
            self._remove_owned_rim_node(node)
        self._cancel_suggestion()
        if hasattr(self, "gingiva_amount"):
            self.gingiva_amount.setCurrentIndex(0)
        if hasattr(self, "insertion_mode"):
            self.drill_box.collapsed = True
            self.drill_kit.setCurrentIndex(0)
            self.insertion_mode.setCurrentIndex(0)
            self.direction.setCurrentNode(None)
            for spin in self.direction_spins:
                spin.setValue(0.)
            if hasattr(self, "undercut_heatmap_check"):
                self.undercut_heatmap_check.setChecked(True)
            self._clear_undercut_heatmap()
        draft = self._suggested_rim
        if draft is not None and draft.GetScene() is not None:
            if self._using_suggestion():
                self.rim.setCurrentNode(None)
            if self._rim_edited():
                draft.SetDisplayVisibility(False)
            else:
                draft.GetScene().RemoveNode(draft)
        self._suggested_rim = self._suggestion = None
        self.gingival_marks.setCurrentNode(None)
        for spin in self.margins:
            spin.setValue(0.)
        self.decimate_check.setChecked(False)
        self.hugging_check.setChecked(False)
        self.advanced.collapsed = True

    def _geometry_changed(self, *_args: Any) -> None:
        # Re-read world coordinates. The registration panel also emits events
        # when reapplying an unchanged transform during a shell refresh.
        if self._export_key() != self._context:
            self._input_changed()

    @property
    def last_result(self) -> Any:
        return self.step.last_result

    @last_result.setter
    def last_result(self, result: Any) -> None:
        self.step.last_result = result

    @staticmethod
    def _has_valid_polydata(model: Any) -> bool:
        if model is None:
            return False
        get_pd = getattr(model, "GetPolyData", None)
        pd = get_pd() if callable(get_pd) else None
        if pd is None:
            return False
        get_npts = getattr(pd, "GetNumberOfPoints", None)
        if not callable(get_npts):
            return False
        try:
            return int(get_npts()) >= 3
        except (TypeError, ValueError):
            return False

    def _resolve_curve_surface_node(self) -> Any:
        manual = self.ios.currentNode() if hasattr(self, "ios") else None
        if manual is not None:
            return manual if self._has_valid_polydata(manual) else None
        model = self.ios_provider() if self.ios_provider is not None else None
        if model is None or not self._has_valid_polydata(model):
            return None
        get_pt = getattr(model, "GetParentTransformNode", None)
        parent_tx = get_pt() if callable(get_pt) else None
        if parent_tx is None:
            return None
        reg = getattr(self.session, "registration_panel", None)
        if reg is not None:
            from ..logic.reg_step import auto_mesh_index

            bundle = self.session.demo_bundle
            expected = auto_mesh_index(bundle)
            get_scene = getattr(model, "GetScene", None)
            if (
                reg._bundle is not bundle
                or reg._model is not model
                or (callable(get_scene) and get_scene() is None)
                or parent_tx is not reg._transform_node
                or reg._preview_pose is None
                or (expected >= 0 and expected != reg._mesh_index - 1)
            ):
                return None
        return model

    def _is_owned_rim_node(self, node: Any) -> bool:
        if node is None:
            return False
        if node is getattr(self, "_suggested_rim", None):
            return True
        if node is getattr(self, "_suggestion_node", None):
            return True
        return any(owned is node for owned in getattr(self, "_owned_rim_nodes", ()))

    def _custom_rim_ready(self) -> bool:
        rim_picker = getattr(self, "rim", None)
        node = rim_picker.currentNode() if rim_picker is not None else None
        if node is None or self._using_suggestion():
            return False
        if callable(getattr(node, "GetCurveClosed", None)) and not node.GetCurveClosed():
            return False
        get_n = getattr(node, "GetNumberOfControlPoints", None)
        if not callable(get_n):
            return False
        try:
            n_pts = int(get_n())
        except (TypeError, ValueError):
            return False
        if n_pts < 3:
            return False
        get_def = getattr(node, "GetNumberOfDefinedControlPoints", None)
        if callable(get_def):
            try:
                if int(get_def()) != n_pts:
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _insertion_mode_allowed(self) -> bool:
        """A registered IOS and the session pose can use the shared ROI path with a closed rim."""
        if self._auto_mode():
            return True
        if not self._custom_rim_ready():
            return False
        for picker in (self.ios, self.implant_axis, getattr(self, "window", None)):
            if picker is not None and picker.currentNode() is not None:
                return False
        if not self.session.is_real_case():
            return False
        if self.session.plan_edit is not None or getattr(self.session, "real_seed", None) is not None:
            return True
        return self.pose_provider is not None and self.pose_provider() is not None

    def _draw_rim(self, *, open_curve: bool = False) -> None:
        import slicer

        if not self._clinician_allowed():
            return
        self._cancel_rim_insert()
        node = self.rim.currentNode()
        if node is None:
            class_name = "vtkMRMLMarkupsCurveNode" if open_curve else "vtkMRMLMarkupsClosedCurveNode"
            node = slicer.mrmlScene.AddNewNodeByClass(class_name, "IVN_GuideFootprint")
            if open_curve:
                node.SetNumberOfPointsPerInterpolatingSegment(
                    load_gingiva_preset()["curve"]["subsegments_per_control_span"])
            if callable(getattr(node, "SetSaveWithScene", None)):
                node.SetSaveWithScene(False)
            if not hasattr(self, "_owned_rim_nodes"):
                self._owned_rim_nodes = []
            if not any(owned is node for owned in self._owned_rim_nodes):
                self._owned_rim_nodes.append(node)
            self.rim.setCurrentNode(node)
        surface_node = self._resolve_curve_surface_node()
        constrained = bind_curve_surface_constraint(node, surface_node)
        self._place.setCurrentNode(node)
        self._place.setPlaceModePersistency(True)
        self._place.setPlaceModeEnabled(True)
        if not constrained and hasattr(self, "status") and hasattr(self.status, "setText"):
            self.status.setText("Chưa có IOS đã ghép — đang chấm đường viền tuyến tính tự do.")

    def _observe_rim_drag(self, node: Any) -> None:
        self._rim_drag = None
        for previous, tag in getattr(self, "_rim_drag_observers", ()):
            previous.RemoveObserver(tag)
        self._rim_drag_observers = []
        get_closed = getattr(node, "GetCurveClosed", None)
        if not getattr(self, "_disposed", False) and callable(get_closed) and not get_closed():
            for event, callback in (("PointStartInteractionEvent", self._rim_drag_start),
                                    ("PointEndInteractionEvent", self._rim_drag_end)):
                event_id = getattr(node, event, None)
                if event_id is not None:
                    self._rim_drag_observers.append((node, node.AddObserver(event_id, callback)))

    def _rim_drag_start(self, node: Any, _event: Any) -> None:
        self._rim_drag = None
        if node is not self.rim.currentNode() or not self._clinician_allowed():
            return
        minimum = load_gingiva_preset()["curve"]["minimum_close_points"]
        count = node.GetNumberOfDefinedControlPoints()
        if count >= minimum and count == node.GetNumberOfControlPoints():
            self._rim_drag = node, points_from_markups_node(node, minimum=minimum)

    def _rim_drag_end(self, node: Any, _event: Any) -> None:
        drag, self._rim_drag = getattr(self, "_rim_drag", None), None
        if drag is None or drag[0] is not node or node is not self.rim.currentNode() or not self._clinician_allowed():
            return
        import qt

        # Let the Markups widget finish its interaction before changing the selected node.
        qt.QTimer.singleShot(0, lambda: self._finish_rim_drag(node, drag[1]))

    def _finish_rim_drag(self, node: Any, before: np.ndarray) -> None:
        import vtk

        if self._disposed or node is not self.rim.currentNode() or not self._clinician_allowed():
            return
        try:
            points = closed_rim_after_drag(node, before)
            if points is None:
                return
            self._discard_rim_undo()
            self._place.setPlaceModeEnabled(False)
            # CAD!180187110 sets a flag; Slicer 5.8 fixes closed state by MRML class.
            closed = node.GetScene().AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", "IVN_GuideFootprint")
            closed.SetSaveWithScene(False)
            closed.SetAttribute("ImplantVN.GuideRimSnapped", "1")
            closed.SetNumberOfPointsPerInterpolatingSegment(
                load_gingiva_preset()["curve"]["subsegments_per_control_span"])
            for i, point in enumerate(frames.lps_to_ras_points(points)):
                closed.AddControlPointWorld(vtk.vtkVector3d(*point), node.GetNthControlPointLabel(i))
            bind_curve_surface_constraint(closed, self._resolve_curve_surface_node())
            if not hasattr(self, "_owned_rim_nodes"):
                self._owned_rim_nodes = []
            self._owned_rim_nodes.append(closed)
            self._rim_undo = (closed, node, self._node_key(closed),
                              node.GetDisplayVisibility(), node.GetHideFromEditors())
            self.rim.setCurrentNode(closed)
            node.SetDisplayVisibility(False)
            node.SetHideFromEditors(True)
        except GuideError as exc:
            self.status.setText(_sanitize_status(str(exc)))

    def _discard_rim_undo(self) -> None:
        undo, self._rim_undo = getattr(self, "_rim_undo", None), None
        if undo is not None:
            _, opened, _, visible, hidden = undo
            if self._is_owned_rim_node(opened):
                self._remove_owned_rim_node(opened)
            else:
                opened.SetDisplayVisibility(visible)
                opened.SetHideFromEditors(hidden)

    def _can_undo_rim(self) -> bool:
        undo = getattr(self, "_rim_undo", None)
        node = self.rim.currentNode()
        return (undo is not None and node is undo[0] and undo[1].GetScene() is not None
                and self._node_key(node) == undo[2])

    def _undo_rim_closure(self) -> None:
        if not self._clinician_allowed() or not self._can_undo_rim():
            return
        self._cancel_rim_insert()
        closed, opened, _, visible, hidden = self._rim_undo
        self._rim_undo = None
        opened.SetDisplayVisibility(visible)
        opened.SetHideFromEditors(hidden)
        self.rim.setCurrentNode(opened)
        self._remove_owned_rim_node(closed)

    def _start_rim_insert(self) -> None:
        import qt
        import slicer

        node = self.rim.currentNode()
        if not self._clinician_allowed() or node is None or node.GetNumberOfDefinedControlPoints() < 2:
            return
        self._cancel_rim_insert()
        probe = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "IVN_GuideRimPick")
        probe.SetSaveWithScene(False)
        self._rim_insert_probe = probe

        def placed(caller, _event):
            if caller.GetNumberOfDefinedControlPoints() == 1:
                qt.QTimer.singleShot(0, lambda: self._finish_rim_insert(node, caller))

        probe.AddObserver(probe.PointPositionDefinedEvent, placed)
        self._place.setCurrentNode(probe)
        self._place.setPlaceModePersistency(False)
        self._place.setPlaceModeEnabled(True)

    def _cancel_rim_insert(self, *_args: Any) -> None:
        probe, self._rim_insert_probe = getattr(self, "_rim_insert_probe", None), None
        if probe is not None and probe.GetScene() is not None:
            self._place.setPlaceModeEnabled(False)
            self._place.setCurrentNode(self.rim.currentNode())
            probe.GetScene().RemoveNode(probe)

    def _finish_rim_insert(self, node: Any, probe: Any) -> None:
        if probe is not getattr(self, "_rim_insert_probe", None):
            return
        try:
            if node is not self.rim.currentNode() or not self._clinician_allowed():
                return
            point, = points_from_markups_node(probe, minimum=1)
            if not insert_rim_control_point(node, point):
                self.status.setText("Chọn điểm cách đoạn tối đa 1 mm và ngoài vùng chọn điểm điều khiển.")
        except GuideError as exc:
            self.status.setText(_sanitize_status(str(exc)))
        finally:
            self._cancel_rim_insert()

    def _gingiva_amount_mm(self) -> float:
        combo = getattr(self, "gingiva_amount", None)
        return (load_gingiva_preset()["inflation"]["amounts_mm"][combo.currentIndex]
                if combo is not None and combo.currentIndex >= 0 else 0.0)

    def _remove_owned_rim_node(self, node: Any) -> None:
        """Teardown one owned rim node strictly in steps 3..5 after placement is disabled/detached."""
        bind_curve_surface_constraint(node, None)
        remove_pts = getattr(node, "RemoveAllControlPoints", None)
        if callable(remove_pts):
            remove_pts()
        if hasattr(self, "_owned_rim_nodes"):
            self._owned_rim_nodes = [owned for owned in self._owned_rim_nodes if owned is not node]
        if node is getattr(self, "_suggested_rim", None):
            self._suggested_rim = None
            self._suggestion = None
        if node is getattr(self, "_suggestion_node", None):
            self._suggestion_node = None
        scene = None
        get_scene = getattr(node, "GetScene", None)
        if callable(get_scene):
            cand = get_scene()
            if cand is not None and callable(getattr(cand, "RemoveNode", None)):
                scene = cand
        if scene is None:
            try:
                import slicer as _slicer

                cand = getattr(_slicer, "mrmlScene", None)
                if cand is not None and callable(getattr(cand, "RemoveNode", None)):
                    scene = cand
            except Exception:  # noqa: BLE001 - pure-Python tests may lack Slicer module
                scene = None
        if scene is not None:
            scene.RemoveNode(node)

    def _clear_rim(self) -> None:
        self._cancel_rim_insert()
        self._discard_rim_undo()
        if hasattr(self, "_place"):
            self._place.setPlaceModeEnabled(False)
        node = self.rim.currentNode() if hasattr(self, "rim") else None
        is_owned = node is not None and self._is_owned_rim_node(node)
        if hasattr(self, "_place") and callable(getattr(self._place, "setCurrentNode", None)):
            self._place.setCurrentNode(None)
        if hasattr(self, "rim"):
            self.rim.setCurrentNode(None)
        if is_owned:
            self._remove_owned_rim_node(node)
        self._insertion_key = None
        self._input_changed()

    def _draw_marks(self) -> None:
        self._cancel_rim_insert()
        import slicer

        if not self._clinician_allowed():
            return
        node = self.gingival_marks.currentNode()
        if node is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "IVN_GingivalPairs")
            self.gingival_marks.setCurrentNode(node)
        self._place.setCurrentNode(node)
        self._place.setPlaceModePersistency(True)
        self._place.setPlaceModeEnabled(True)

    def _site_fdi(self):
        confirmed = getattr(self.session, "real_fdi_confirmed", None)
        if confirmed is None and self.session.demo_mode:
            return (getattr(self.session.demo_bundle, "fdi_suggestion", None) or {}).get("suggested_fdi")
        return confirmed

    def _landmark_key(self):
        marks = self.gingival_marks.currentNode() if hasattr(self, "gingival_marks") else None
        return self._node_key(marks), tuple(s.value for s in getattr(self, "margins", ()))

    def _processing_flags(self):
        return (bool(self.decimate_check.checked) if hasattr(self, "decimate_check") else False,
                bool(self.hugging_check.checked) if hasattr(self, "hugging_check") else False)

    def _bundle_key(self):
        bundle = self.session.demo_bundle
        return (_Identity(bundle), getattr(bundle, "case_id", None), getattr(bundle, "case_key", None),
                getattr(bundle, "bundle_id", None))

    def _suggestion_key(self):
        source = (self._bundle_key(), self.session.current_real_pose(),
                  registered_ios_key(self.ios_provider() if self.ios_provider else None),
                  self._site_fdi(), self.session.demo_mode, self.session.demo_bundle.pathway)
        return source, self._landmark_key()

    def _using_suggestion(self):
        node = getattr(self, "_suggested_rim", None)
        return node is not None and self.rim.currentNode() is node

    @staticmethod
    def _make_suggestion(bundle, plan, mesh, points, fdi, margins):
        teeth, jaw = GuideExportPanel._teeth_and_jaw(bundle, plan)
        closed = prepare_pose(mesh, plan, teeth, jaw, load_guide_preset())
        return gingival_suggestion(mesh, closed, points, fdi, jaw, margins)

    def _suggest_gingival(self) -> None:
        if (not self._clinician_allowed()
                or self._suggestion_job is not None or self._preview_future or self._package_job):
            return
        self._place.setPlaceModeEnabled(False)
        self.refresh()
        try:
            rim = self.rim.currentNode()
            if rim is not None and (not self._using_suggestion() or self._rim_edited()):
                raise GuidePipelineError("Giữ đường viền sửa tay. Bỏ chọn đường viền để tạo gợi ý mới.")
            if not self._auto_mode() or self.session.current_real_pose() is None:
                raise GuidePipelineError("Cần vị trí trụ hiện tại và IOS ghép tự động để gợi ý.")
            node = self.gingival_marks.currentNode()
            if node is None or node.GetNumberOfDefinedControlPoints() != node.GetNumberOfControlPoints():
                raise GuidePipelineError("Thiếu cặp mốc nướu má – lưỡi trên IOS.")
            points = points_from_markups_node(node, minimum=4)
            if len(points) % 2 or self._site_fdi() is None:
                raise GuidePipelineError("Cần đủ cặp má – lưỡi và vị trí FDI.")
            mesh = tuple(a.copy() for a in self._registered_mesh())
            future = self._executor.submit(self._make_suggestion, self._snapshot(for_suggestion=True),
                                           self._implant_plan(), mesh, points, self._site_fdi(),
                                           tuple(s.value for s in self.margins))
            self._suggestion_job = future, self._revision, self._export_key()
            self._suggestion_timer.start()
            self.refresh()
            self.status.setText("Đang kiểm tra mốc nướu và vùng IOS…")
        except (GuideError, MeshError, ValueError, RuntimeError) as exc:
            self.status.setText(_sanitize_status(f"Không tạo gợi ý. {exc}"))
        if self.on_change:
            self.on_change()

    def _cancel_suggestion(self):
        if getattr(self, "_suggestion_job", None) is not None:
            self._suggestion_timer.stop()
            self._suggestion_job[0].cancel()
            self._suggestion_job = None

    def _finish_suggestion(self):
        import slicer
        import vtk

        job = self._suggestion_job
        if job is None or not job[0].done():
            return
        self._suggestion_job = None
        self._suggestion_timer.stop()
        try:
            if job[1:] != (self._revision, self._export_key()):
                return
            curve, ring = job[0].result()
            rim = self.rim.currentNode()
            draft = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", "IVN_Gingival_ESTIMATED")
            draft.SetSaveWithScene(False)
            draft.SetCurveTypeToLinear()
            for point in frames.lps_to_ras_points(ring):
                draft.AddControlPointWorld(vtk.vtkVector3d(*point))
            previous = self._suggested_rim
            self._suggestion = (self._suggestion_key(), curve, self._node_key(draft))
            self._suggested_rim = draft
            self.rim.setCurrentNode(draft)
            if previous is rim and previous is not None:
                slicer.mrmlScene.RemoveNode(previous)
            self.status.setText(f"Đường nướu FDI {curve.site_fdi} · ESTIMATED · Kiểm tra và kéo điểm để sửa.")
        except Exception as exc:  # Surface worker failure on the UI thread, without a fallback rim.
            self.status.setText(_sanitize_status(f"Không tạo gợi ý. {exc}"))
        finally:
            self.refresh()
            if self.on_change:
                self.on_change()

    def _rim_edited(self):
        return self._node_key(self._suggested_rim) != self._suggestion[2]

    def _options(self, *, include_custom_rim: bool = False) -> GuideOptions:
        curve = edited = None
        if self._using_suggestion():
            (source, landmarks), curve, _ = self._suggestion
            current_source, current_landmarks = self._suggestion_key()
            changed_by_hand = self._rim_edited()
            if source != current_source or (not changed_by_hand and landmarks != current_landmarks):
                raise GuidePipelineError("Đầu vào đường nướu đã đổi. Kiểm tra lại đường viền trước khi dựng.")
            if changed_by_hand:
                edited = guide_rim_from_markups_node(self._suggested_rim)
                edited.setflags(write=False)
        elif include_custom_rim and self._custom_rim_ready():
            rim_node = self.rim.currentNode()
            pts = guide_rim_from_markups_node(rim_node)
            if not np.all(np.isfinite(pts)):
                raise GuidePipelineError("Đường viền tự vẽ có tọa độ không hữu hạn.")
            if len(pts) != rim_node.GetNumberOfControlPoints():
                raise GuidePipelineError("Đường viền tự vẽ có điểm chưa đặt.")
            pts.setflags(write=False)
            edited = pts
        amount = self._gingiva_amount_mm()
        labels = ios_gingiva_face_labels(self._resolve_curve_surface_node()) if amount > 0.0 else None
        if labels is not None:
            labels.setflags(write=False)
        return GuideOptions(*self._processing_flags(), curve, edited, self._direction_override(),
                            gingiva_amount_mm=amount, gingiva_labels=labels)

    def _value(self, key: str) -> float:
        field, label = self.fields[key]
        try:
            return float(field.text.strip().replace(",", "."))
        except ValueError as exc:
            raise GuidePipelineError(f"Nhập {label}") from exc

    def _implant_plan(self) -> ImplantPlan:
        from ..logic.implant_edit import EditPose

        if self.implant_axis.currentNode() is not None:
            platform, apex = points_from_markups_node(self.implant_axis.currentNode(), minimum=2)
            axis = apex - platform
            return ImplantPlan(
                "custom", self._value("implant_diameter"), float(np.linalg.norm(axis)),
                tuple(platform), tuple(axis), "unspecified",
            )
        if self.session.plan_edit is not None:
            return self.session.plan_edit.current_pose.to_plan()
        edit_pose = self.pose_provider() if self.pose_provider is not None else None
        if edit_pose is not None:
            return edit_pose.to_plan()
        pose = getattr(self.session.demo_bundle, "selected_implant", None)
        if pose is None:
            raise GuidePipelineError("Chọn trục implant thủ công hoặc dùng vị trí implant ở Bước 7")
        return EditPose.from_pose(pose).to_plan()

    def _auto_mode(self) -> bool:
        """Không chọn model/đường viền/trục thủ công và phiên có pose implant bác sĩ (editor Bước 7 hoặc mốc L8) -> đường tự động (A11-20)."""
        if any(picker.currentNode() is not None for picker in
               (self.ios, None if self._using_suggestion() else self.rim, self.implant_axis,
                getattr(self, "window", None)) if picker is not None):
            return False
        if not self.session.is_real_case():
            return False
        if self.session.plan_edit is not None or getattr(self.session, "real_seed", None) is not None:
            return True
        return self.pose_provider is not None and self.pose_provider() is not None

    def _opt(self, key: str, default: float) -> float:
        field, _label = self.fields[key]
        text = field.text.strip()
        return default if not text else self._value(key)

    def _registered_mesh(self) -> tuple:
        model = self.ios_provider() if self.ios_provider is not None else None
        if model is None or model.GetParentTransformNode() is None:
            raise GuidePipelineError("Chưa có model IOS đã ghép CBCT (chạy ghép IOS ở Bước 4): máng cần IOS trong hệ CBCT")
        reg = getattr(self.session, "registration_panel", None)
        if reg is not None:
            from ..logic.reg_step import auto_mesh_index

            bundle = self.session.demo_bundle
            expected = auto_mesh_index(bundle)
            if (reg._bundle is not bundle or reg._model is not model or model.GetScene() is None
                    or model.GetParentTransformNode() is not reg._transform_node or reg._preview_pose is None
                    or (expected >= 0 and expected != reg._mesh_index - 1)):
                raise GuidePipelineError("Cần kiểm tra lại lưới và phép ghép IOS của hàm đang mở.")
        return mesh_from_model_node(model)

    def _raw_multi_implant_drafts(self) -> Tuple[Any, ...]:
        raw = getattr(self.session, "multi_implant_drafts", ())
        if not raw or isinstance(raw, (str, bytes, dict)):
            return ()
        try:
            return tuple(raw)
        except TypeError:
            return ()

    def _active_implant_plans(self, primary_plan: Optional[ImplantPlan] = None) -> Tuple[ImplantPlan, ...]:
        primary = primary_plan if primary_plan is not None else self._implant_plan()
        return extract_active_implant_plans(primary, self._raw_multi_implant_drafts())

    def _has_multi_sleeve(self, *, primary_plan: Optional[ImplantPlan] = None) -> bool:
        raw_drafts = self._raw_multi_implant_drafts()
        if not raw_drafts:
            return False
        if len(raw_drafts) > 1:
            return True
        try:
            plans = self._active_implant_plans(primary_plan)
            return len(plans) > 1
        except Exception:  # noqa: BLE001 - fail closed when drafts exist
            return True

    def _require_multi_sleeve_allowed(self, *, primary_plan: Optional[ImplantPlan] = None) -> None:
        """Opus CS-2 hard guard: multi-sleeve guides are strictly forbidden when approval is required."""
        if approval_required(self.session) and self._has_multi_sleeve(primary_plan=primary_plan):
            raise WorkflowGateError(MULTI_SLEEVE_CS2_BLOCK_MSG)

    def _active_window_drafts(self) -> Tuple[Any, ...]:
        """Defensively collect active draft inspection windows from GuideWindowPanel without breaking _auto_mode."""
        panel = None
        provider = getattr(self, "window_panel_provider", None)
        if callable(provider):
            try:
                panel = provider()
            except Exception:  # noqa: BLE001
                panel = None
        if panel is None:
            panel = getattr(self, "window_panel", None)
        if panel is None:
            panel = getattr(self.session, "guide_window_panel", None)
        if panel is None:
            host_cb = getattr(self, "on_change", None)
            host_obj = getattr(host_cb, "__self__", None)
            shell_obj = getattr(host_obj, "shell", None) if host_obj is not None else None
            panel = getattr(shell_obj, "guide_window_panel", None) if shell_obj is not None else None
        if panel is not None:
            getter = getattr(panel, "active_window_drafts", None)
            if callable(getter):
                try:
                    wins = getter()
                    return tuple(wins) if wins else ()
                except Exception:  # noqa: BLE001
                    return ()
            step = getattr(panel, "step", None)
            wins = getattr(step, "windows", None) if step is not None else None
            return tuple(deepcopy(wins)) if wins else ()
        win_step = getattr(self.session, "guide_window_step", None)
        wins = getattr(win_step, "windows", None) if win_step is not None else None
        return tuple(deepcopy(wins)) if wins else ()

    def _secondary_drafts_key(self) -> Tuple[Any, ...]:
        key_items = []
        for entry in self._raw_multi_implant_drafts():
            if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                fdi = entry[0]
                pose = entry[1]
                kit_ref = entry[2] if len(entry) > 2 else ""
                sleeve_ref = entry[3] if len(entry) > 3 else ""
            else:
                fdi = getattr(entry, "fdi", None)
                pose = getattr(entry, "pose", None)
                kit_ref = getattr(entry, "kit_ref", "")
                sleeve_ref = getattr(entry, "sleeve_ref", "")
            key_items.append((fdi, pose, kit_ref, sleeve_ref))
        return tuple(key_items)

    def _window_drafts_key(self) -> Tuple[Any, ...]:
        wins = self._active_window_drafts()
        return tuple(
            (
                getattr(w, "window_id", None),
                getattr(w, "center_lps", None),
                getattr(w, "x_axis_lps", None),
                getattr(w, "up_axis_lps", None),
                getattr(w, "size_mm", None),
                getattr(w, "fdi", None),
            )
            for w in wins
        )

    def _snapshot(
        self,
        *,
        for_suggestion: bool = False,
        for_insertion: bool = False,
        for_preview: bool = False,
        for_export: bool = False,
        primary_plan: Optional[ImplantPlan] = None,
    ) -> Any:
        bundle = self.session.demo_bundle
        jaw = {"mandible": "lower", "maxilla": "upper"}.get(bundle.pathway)
        mask = f"{jaw}_teeth"
        masks = {mask: bundle.masks[mask].copy()} if mask in bundle.masks else {}
        extra_plans: Tuple[ImplantPlan, ...] = ()
        window_drafts: Tuple[Any, ...] = ()
        if not for_suggestion:
            if primary_plan is not None:
                all_plans = self._active_implant_plans(primary_plan)
                extra_plans = all_plans[1:]
            else:
                try:
                    all_plans = self._active_implant_plans()
                    extra_plans = all_plans[1:]
                except Exception:  # noqa: BLE001
                    extra_plans = ()
            window_drafts = self._active_window_drafts()
        return SimpleNamespace(
            pathway=bundle.pathway,
            masks=masks,
            guide_options=None if for_suggestion else self._options(
                include_custom_rim=for_insertion or for_preview or for_export),
            volume_affine_lps=bundle.volume_affine_lps.copy(),
            extra_plans=extra_plans,
            window_drafts=window_drafts,
        )

    @staticmethod
    def _teeth_and_jaw(bundle, plan):
        from ..logic import reg_step

        if getattr(plan, "catalog_ref", None) is not None:
            raise GuidePipelineError("Cần đối chiếu catalog, sleeve và kit đã lưu. Không thay bằng bộ minh họa.")
        jaw = {"mandible": "lower", "maxilla": "upper"}.get(getattr(bundle, "pathway", None))
        if jaw is None:
            raise GuidePipelineError("UNKNOWN — Bác sĩ cần xác nhận hàm trên hoặc hàm dưới trước khi dựng máng")
        try:
            teeth, _normals, _info = reg_step.teeth_target_from_bundle(bundle, reg_step.load_registration_preset())
        except Exception as exc:  # noqa: BLE001 - fail closed: không có răng CBCT thì không dựng khung nhai
            raise GuidePipelineError(f"Không lấy được bề mặt răng CBCT — {exc}") from exc
        return teeth, jaw

    @staticmethod
    def _run_from_pose(bundle: Any, plan: ImplantPlan, mesh: tuple, output_dir: Path, undercut: float,
                       eps: float, spacing: float, *, preset_path: Any = None, publish: bool = False,
                       options: Any = None, pinned_site_params: Any = None,
                       selected_site_params_out: Optional[list] = None) -> Any:
        # Only detached inputs cross the thread boundary.
        options = options or getattr(bundle, "guide_options", None)
        if options is not None:
            options.require_supported_gingiva()
        teeth, jaw = GuideExportPanel._teeth_and_jaw(bundle, plan)
        ref_up = (0.0, 0.0, 1.0 if jaw == "lower" else -1.0)
        extra_plans = tuple(getattr(bundle, "extra_plans", ()) or ())
        window_drafts = tuple(getattr(bundle, "window_drafts", ()) or ())
        manual_rim = bool(options and (options.gingival_curve is not None or options.edited_rim is not None))
        use_options_path = bool((options and options.active) or extra_plans or window_drafts)
        if pinned_site_params is not None:
            candidates: Tuple[Any, ...] = (pinned_site_params,)
        elif extra_plans or window_drafts or manual_rim:
            candidates = (default_arch_site_params(),)
        else:
            candidates = _candidate_arch_site_params()
        last_exc: Optional[Exception] = None
        parent_dir = output_dir.parent if (output_dir is not None and output_dir.parent.exists()) else None
        with TemporaryDirectory(prefix=".ivn-span-", dir=parent_dir) as span_root:
            for idx, cand_prm in enumerate(candidates):
                attempt_dir = Path(span_root) / f"attempt_{idx}"
                try:
                    if use_options_path:
                        settings = GuidePipelineSettings(jaw, undercut, eps, spacing, 1e-6, 1., thin_opening=True)
                        res = run_pose_with_options(
                            mesh,
                            plan,
                            teeth,
                            settings,
                            attempt_dir,
                            preset_path,
                            publish,
                            options or GuideOptions(),
                            reference_up_lps=ref_up,
                            extra_plans=extra_plans,
                            windows=window_drafts,
                            preview=(not publish and spacing >= PREVIEW_SPACING_MM),
                            site_params=cand_prm,
                        )
                    else:
                        res = run_guide_from_pose(
                            *mesh, platform_lps=plan.platform_lps, axis_lps=plan.axis_lps, diameter_mm=plan.diameter_mm,
                            length_mm=plan.length_mm, teeth_points_lps=teeth, jaw=jaw, output_dir=attempt_dir,
                            max_undercut_fraction=undercut, insertion_eps_mm=eps, spacing_mm=spacing,
                            site_params=cand_prm, guide_preset_path=preset_path,
                            reference_up_lps=ref_up, prepare_only=not publish,
                        )
                    if publish and attempt_dir.exists():
                        if output_dir.exists() or output_dir.is_symlink():
                            raise GuidePipelineError("Thư mục xuất đã tồn tại")
                        output_dir.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(attempt_dir), str(output_dir))
                        stl_p = getattr(res, "stl_path", None)
                        md_p = getattr(res, "metadata_path", None)
                        if stl_p is not None or md_p is not None:
                            updates = {}
                            if stl_p is not None and Path(stl_p).parent == attempt_dir:
                                updates["stl_path"] = output_dir / Path(stl_p).name
                            if md_p is not None and Path(md_p).parent == attempt_dir:
                                updates["metadata_path"] = output_dir / Path(md_p).name
                            if updates:
                                res = replace(res, **updates)
                    if selected_site_params_out is not None:
                        selected_site_params_out.append(cand_prm)
                    return res
                except (GuidePipelineError, GuideError) as exc:
                    last_exc = exc
                    if pinned_site_params is not None:
                        span_txt = _format_footprint_span_line(pinned_site_params) or "đã xem trước"
                        raise GuidePipelineError(
                            f"Không dựng được máng đúng {span_txt} — không tự thu hẹp phạm vi so với xem trước. ({exc})"
                        ) from exc
                    if idx + 1 >= len(candidates):
                        raise
            if last_exc is not None:
                raise last_exc
            raise GuidePipelineError("Không dựng được máng từ vị trí implant")

    def _run_preview(self, bundle: Any, plan: ImplantPlan, mesh: tuple, output_dir: Path,
                     undercut: float, eps: float, *,
                     selected_site_params_out: Optional[list] = None) -> Any:
        started = perf_counter()
        if output_dir.exists() or output_dir.is_symlink():
            raise GuidePipelineError("Thư mục xem thử đã tồn tại")

        # Khe BSR 0,2 mm nhỏ hơn cận sai số của lưới 0,38 mm (~0,33 mm).
        # Dùng một voxel khe hở để dựng hình xem thử qua cùng cổng kiểm tra thân máng.
        preset = json.loads(PRESET_PATH.read_text(encoding="utf-8"))
        preset["values"]["guide.offset_mm"].update(
            value=PREVIEW_SPACING_MM, source="ImplantVN preview only: one voxel, not a BSR offset",
        )
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ivn-preview-", dir=output_dir.parent) as folder:
            path = Path(folder) / "guide_preview_draft.json"
            path.write_text(json.dumps(preset, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            if selected_site_params_out is not None:
                result = self._run_from_pose(
                    bundle, plan, mesh, Path(folder) / "build", undercut, eps, PREVIEW_SPACING_MM,
                    preset_path=path, selected_site_params_out=selected_site_params_out)
            else:
                result = self._run_from_pose(
                    bundle, plan, mesh, Path(folder) / "build", undercut, eps, PREVIEW_SPACING_MM,
                    preset_path=path)
            # Discard files from an eager adapter if it wrote directly to the requested
            # destination. Only the prepared geometry is used for the atomic publication.
            if (getattr(result, "stl_path", None) == output_dir / "guide.stl"
                    and result.metadata_path == output_dir / "metadata.json" and not output_dir.is_symlink()):
                for artifact in (result.stl_path, result.metadata_path):
                    artifact.rename(Path(folder) / artifact.name)
                output_dir.rmdir()
            preview_res = export_guide_preview(
                output_dir, result, label=PREVIEW_LABEL,
                offset_source=preset["values"]["guide.offset_mm"]["source"], started=started,
            )
            if getattr(bundle, "extra_plans", ()):
                preview_res = stamp_secondary_implants_unapproved(preview_res)
            return preview_res

    @staticmethod
    def _compute_sleeve_qc_worker(
        result: Any,
        *,
        preset_path: Any = None,
        case_tag: str = "guide_step7",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Run Step 7 sleeve pocket/collar QC on a background worker (never passes ReviewGraph)."""
        try:
            bundle = evaluate_guide_result_sleeve_qc(
                result,
                preset_path=preset_path,
                case_tag=case_tag,
                review_graph=None,
            )
            return None, bundle
        except Exception:  # noqa: BLE001 - fail closed with zero echo on worker thread
            return "QC_UNAVAILABLE", None

    @staticmethod
    def _unpack_worker_result(
        raw: Any,
    ) -> Tuple[Any, Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]]]:
        if (
            type(raw) is tuple
            and len(raw) == 2
            and type(raw[1]) is tuple
            and len(raw[1]) == 2
            and (raw[1][0] is None or type(raw[1][0]) is str)
            and (raw[1][1] is None or isinstance(raw[1][1], dict))
        ):
            return raw[0], raw[1]
        return raw, None

    def _run_preview_with_qc(
        self,
        *args: Any,
        qc_preset_path: Any = None,
        selected_site_params_out: Optional[list] = None,
    ) -> Tuple[Any, Tuple[Optional[str], Optional[Dict[str, Any]]]]:
        if selected_site_params_out is not None:
            result = self._run_preview(*args, selected_site_params_out=selected_site_params_out)
        else:
            result = self._run_preview(*args)
        qc_outcome = self._compute_sleeve_qc_worker(
            result,
            preset_path=qc_preset_path,
            case_tag="guide_step7_preview",
        )
        return result, qc_outcome

    def _run_package_with_qc(
        self,
        bundle: Any,
        plan: ImplantPlan,
        mesh: tuple,
        output_dir: Path,
        undercut: float,
        eps: float,
        spacing: float,
        *,
        publish: bool = True,
        qc_preset_path: Any = None,
        pinned_site_params: Any = None,
        selected_site_params_out: Optional[list] = None,
    ) -> Tuple[Any, Tuple[Optional[str], Optional[Dict[str, Any]]]]:
        result = self._run_from_pose(
            bundle, plan, mesh, output_dir, undercut, eps, spacing, publish=publish,
            pinned_site_params=pinned_site_params,
            selected_site_params_out=selected_site_params_out,
        )
        qc_outcome = self._compute_sleeve_qc_worker(
            result,
            preset_path=qc_preset_path,
            case_tag="guide_step7_package",
        )
        return result, qc_outcome

    @staticmethod
    def _compute_print_support_qc_worker(
        result: Any,
        *,
        preset_path: Any = None,
        case_tag: str = "guide_step7_package_print",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Run Step 7 print-orientation & support QC on a background worker (never passes ReviewGraph)."""
        try:
            bundle = evaluate_guide_result_print_support_qc(
                result,
                preset_path=preset_path,
                case_tag=case_tag,
                review_graph=None,
            )
            return None, bundle
        except Exception:  # noqa: BLE001 - fail closed with zero echo on worker thread
            return "QC_UNAVAILABLE", None

    @staticmethod
    def _is_qc_outcome(value: Any) -> bool:
        return (
            type(value) is tuple
            and len(value) == 2
            and (value[0] is None or type(value[0]) is str)
            and (value[1] is None or isinstance(value[1], dict))
        )

    @classmethod
    def _unpack_all_worker_results(
        cls,
        raw: Any,
    ) -> Tuple[
        Any,
        Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
    ]:
        if (
            type(raw) is tuple
            and len(raw) == 3
            and cls._is_qc_outcome(raw[1])
            and cls._is_qc_outcome(raw[2])
        ):
            return raw[0], raw[1], raw[2]
        result, sleeve_qc_outcome = cls._unpack_worker_result(raw)
        return result, sleeve_qc_outcome, None

    def _run_package_with_all_qc(
        self,
        bundle: Any,
        plan: ImplantPlan,
        mesh: tuple,
        output_dir: Path,
        undercut: float,
        eps: float,
        spacing: float,
        *,
        publish: bool = True,
        qc_preset_path: Any = None,
        print_qc_preset_path: Any = None,
        pinned_site_params: Any = None,
        selected_site_params_out: Optional[list] = None,
    ) -> Tuple[
        Any,
        Tuple[Optional[str], Optional[Dict[str, Any]]],
        Tuple[Optional[str], Optional[Dict[str, Any]]],
    ]:
        result, sleeve_qc_outcome = self._run_package_with_qc(
            bundle,
            plan,
            mesh,
            output_dir,
            undercut,
            eps,
            spacing,
            publish=publish,
            qc_preset_path=qc_preset_path,
            pinned_site_params=pinned_site_params,
            selected_site_params_out=selected_site_params_out,
        )
        print_qc_outcome = self._compute_print_support_qc_worker(
            result,
            preset_path=print_qc_preset_path,
            case_tag="guide_step7_package_print",
        )
        return result, sleeve_qc_outcome, print_qc_outcome

    def _clear_sleeve_fit_qc(self, *, text: str = "") -> None:
        self.last_sleeve_fit_qc = None
        self.last_sleeve_fit_diagnostics = None
        self.sleeve_fit_qc_error = None
        if hasattr(self, "sleeve_fit_qc_status"):
            _set_guide_qc_label(self.sleeve_fit_qc_status, text)

    def _live_review_graph(self) -> Optional[Any]:
        gate = getattr(getattr(self, "session", None), "gate", None)
        graph = getattr(gate, "graph", None)
        return graph if type(graph) is _REVIEW_GRAPH_CLS else None

    def _apply_sleeve_fit_qc_outcome(
        self,
        qc_outcome: Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        *,
        case_tag: str,
    ) -> None:
        """Commit worker QC outcome on the UI thread with read-only ReviewGraph diagnostics."""
        if qc_outcome is None:
            self._clear_sleeve_fit_qc()
            return
        err_code, bundle = qc_outcome
        if err_code is not None or bundle is None:
            self.last_sleeve_fit_qc = None
            self.last_sleeve_fit_diagnostics = None
            self.sleeve_fit_qc_error = "QC_UNAVAILABLE"
            if hasattr(self, "sleeve_fit_qc_status"):
                _set_guide_qc_label(
                    self.sleeve_fit_qc_status,
                    format_guide_sleeve_qc_status(None, error_code="QC_UNAVAILABLE"),
                    explicit_status="UNKNOWN",
                )
            return
        try:
            qc_items = bundle.get("qc_items")
            diag_ui = sleeve_bore_fit_diagnostics(
                qc_items,
                case_tag=case_tag,
                review_graph=self._live_review_graph(),
            )
            bundle_ui = dict(bundle)
            bundle_ui["diagnostics"] = diag_ui
            status_text = _humanize_guide_ui_text(format_guide_sleeve_qc_status(bundle_ui))
            self.last_sleeve_fit_qc = qc_items
            self.last_sleeve_fit_diagnostics = diag_ui
            self.sleeve_fit_qc_error = None
            if hasattr(self, "sleeve_fit_qc_status"):
                st_code = str(diag_ui.get("overall_status") or diag_ui.get("status") or status_text)
                _set_guide_qc_label(self.sleeve_fit_qc_status, status_text, explicit_status=st_code)
        except Exception:  # noqa: BLE001 - fail closed with zero echo on UI thread
            self.last_sleeve_fit_qc = None
            self.last_sleeve_fit_diagnostics = None
            self.sleeve_fit_qc_error = "QC_UNAVAILABLE"
            if hasattr(self, "sleeve_fit_qc_status"):
                _set_guide_qc_label(
                    self.sleeve_fit_qc_status,
                    format_guide_sleeve_qc_status(None, error_code="QC_UNAVAILABLE"),
                    explicit_status="UNKNOWN",
                )

    def _clear_print_support_qc(self, *, text: str = "") -> None:
        self.last_print_support_qc = None
        self.last_print_support_diagnostics = None
        self.print_support_qc_error = None
        if self.print_support_qc_status is not None:
            _set_guide_qc_label(self.print_support_qc_status, text)

    def _apply_print_support_qc_outcome(
        self,
        qc_outcome: Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        *,
        case_tag: str,
    ) -> None:
        """Commit worker print-support QC outcome on UI thread (advisory only, read-only ReviewGraph)."""
        if qc_outcome is None:
            self._clear_print_support_qc()
            return
        err_code, bundle = qc_outcome
        if err_code is not None or bundle is None:
            self.last_print_support_qc = None
            self.last_print_support_diagnostics = None
            self.print_support_qc_error = "QC_UNAVAILABLE"
            if self.print_support_qc_status is not None:
                _set_guide_qc_label(
                    self.print_support_qc_status,
                    format_guide_print_support_qc_status(None, error_code="QC_UNAVAILABLE"),
                    explicit_status="UNKNOWN",
                )
            return
        try:
            qc_obj = bundle.get("qc")
            diag_ui = guide_print_support_diagnostics(
                qc_obj,
                case_tag=case_tag,
                review_graph=self._live_review_graph(),
            )
            bundle_ui = dict(bundle)
            bundle_ui["diagnostics"] = diag_ui
            status_text = _humanize_guide_ui_text(format_guide_print_support_qc_status(bundle_ui))
            self.last_print_support_qc = qc_obj
            self.last_print_support_diagnostics = diag_ui
            self.print_support_qc_error = None
            if self.print_support_qc_status is not None:
                st_code = str(diag_ui.get("overall_status") or diag_ui.get("status") or status_text)
                _set_guide_qc_label(self.print_support_qc_status, status_text, explicit_status=st_code)
        except Exception:  # noqa: BLE001 - fail closed with zero echo on UI thread
            self.last_print_support_qc = None
            self.last_print_support_diagnostics = None
            self.print_support_qc_error = "QC_UNAVAILABLE"
            if self.print_support_qc_status is not None:
                _set_guide_qc_label(
                    self.print_support_qc_status,
                    format_guide_print_support_qc_status(None, error_code="QC_UNAVAILABLE"),
                    explicit_status="UNKNOWN",
                )

    @staticmethod
    def _compute_export_package_qc_worker(
        result: Any,
        *,
        preset_path: Any = None,
        case_tag: str = "guide_step7_pkg",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Run #204 export-package & BOM QC on background worker (never passes ReviewGraph)."""
        try:
            bundle = evaluate_guide_result_export_package_qc(
                result,
                preset_path=preset_path,
                case_tag=case_tag,
                review_graph=None,
            )
            return None, bundle
        except Exception:  # noqa: BLE001 - fail closed with zero echo on worker thread
            return "QC_UNAVAILABLE", None

    @staticmethod
    def _compute_irrigation_stackup_qc_worker(
        result: Any,
        plans: Sequence[ImplantPlan] = (),
        *,
        drilling_sequence: Any = None,
        preset_path: Any = None,
        case_tag: str = "guide_step7_stackup",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Run #213 irrigation vent & drill stackup QC on background worker (never passes ReviewGraph)."""
        try:
            site_stackups = build_irrigation_site_stackups(
                result, plans, drilling_sequence=drilling_sequence,
            )
            bundle = evaluate_guide_result_irrigation_stackup_qc(
                result,
                site_stackups,
                kit_stackup_verified=False,
                preset_path=preset_path,
                case_tag=case_tag,
                review_graph=None,
            )
            return None, bundle
        except Exception:  # noqa: BLE001 - fail closed with zero echo on worker thread
            return "QC_UNAVAILABLE", None

    @staticmethod
    def _compute_sterilization_qc_worker(
        result: Any,
        *,
        preset_path: Any = None,
        case_tag: str = "guide_step7_steril",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Run #210 sterilization & warpage QC silently on background worker (never passes ReviewGraph)."""
        try:
            bundle = evaluate_guide_result_sterilization_qc(
                result,
                preset_path=preset_path,
                case_tag=case_tag,
                review_graph=None,
            )
            return None, bundle
        except Exception:  # noqa: BLE001 - fail closed with zero echo on worker thread
            return "QC_UNAVAILABLE", None

    @staticmethod
    def _compute_shrinkage_qc_worker(
        result: Any,
        *,
        preset_path: Any = None,
        case_tag: str = "guide_step7_shrink",
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        """Run #211 resin shrinkage & bore ovality QC silently on background worker (never passes ReviewGraph)."""
        try:
            bundle = evaluate_guide_result_shrinkage_qc(
                result,
                preset_path=preset_path,
                case_tag=case_tag,
                review_graph=None,
            )
            return None, bundle
        except Exception:  # noqa: BLE001 - fail closed with zero echo on worker thread
            return "QC_UNAVAILABLE", None

    def _compute_extended_guide_qc_worker(
        self,
        result: Any,
        plans: Sequence[ImplantPlan],
        *,
        case_tag_prefix: str,
        drilling_sequence: Any = None,
        export_pkg_preset_path: Any = None,
        irrigation_preset_path: Any = None,
        sterilization_preset_path: Any = None,
        shrinkage_preset_path: Any = None,
    ) -> Dict[str, Tuple[Optional[str], Optional[Dict[str, Any]]]]:
        return {
            "export_package": self._compute_export_package_qc_worker(
                result, preset_path=export_pkg_preset_path, case_tag=f"{case_tag_prefix}_pkg",
            ),
            "irrigation_stackup": self._compute_irrigation_stackup_qc_worker(
                result,
                plans,
                drilling_sequence=drilling_sequence,
                preset_path=irrigation_preset_path,
                case_tag=f"{case_tag_prefix}_stackup",
            ),
            "sterilization": self._compute_sterilization_qc_worker(
                result, preset_path=sterilization_preset_path, case_tag=f"{case_tag_prefix}_steril",
            ),
            "shrinkage": self._compute_shrinkage_qc_worker(
                result, preset_path=shrinkage_preset_path, case_tag=f"{case_tag_prefix}_shrink",
            ),
        }

    def _run_preview_with_extended_qc(
        self,
        bundle: Any,
        plan: ImplantPlan,
        mesh: tuple,
        output_dir: Path,
        undercut: float,
        eps: float,
        *,
        qc_preset_path: Any = None,
        drilling_sequence: Any = None,
        export_pkg_preset_path: Any = None,
        irrigation_preset_path: Any = None,
        sterilization_preset_path: Any = None,
        shrinkage_preset_path: Any = None,
        preview_stage_gen: Optional[int] = None,
    ) -> _GuideWorkerPayload:
        selected: list = []
        self._set_preview_stage("Đang dựng máng xem trước — chuẩn bị lưới IOS…", gen=preview_stage_gen)
        result = self._run_preview(
            bundle, plan, mesh, output_dir, undercut, eps,
            selected_site_params_out=selected,
        )
        self._set_preview_stage("Đang dựng máng xem trước — kiểm tra khít ống dẫn (sleeve QC)…", gen=preview_stage_gen)
        qc_outcome = self._compute_sleeve_qc_worker(
            result,
            preset_path=qc_preset_path,
            case_tag="guide_step7_preview",
        )
        self._set_preview_stage("Đang dựng máng xem trước — kiểm tra gói xuất & dung sai khoan…", gen=preview_stage_gen)
        all_plans = (plan, *tuple(getattr(bundle, "extra_plans", ()) or ()))
        extra_qc = self._compute_extended_guide_qc_worker(
            result,
            all_plans,
            case_tag_prefix="guide_step7_preview",
            drilling_sequence=drilling_sequence,
            export_pkg_preset_path=export_pkg_preset_path,
            irrigation_preset_path=irrigation_preset_path,
            sterilization_preset_path=sterilization_preset_path,
            shrinkage_preset_path=shrinkage_preset_path,
        )
        self._set_preview_stage("Đang dựng máng xem trước — xuất mô hình 3D…", gen=preview_stage_gen)
        chosen_sp = selected[-1] if selected else _site_params_from_metadata(getattr(result, "metadata", None))
        return _GuideWorkerPayload(
            result=result,
            sleeve_qc=qc_outcome,
            print_qc=None,
            extra_qc=extra_qc,
            selected_site_params=chosen_sp,
        )

    def _run_package_with_extended_qc(
        self,
        bundle: Any,
        plan: ImplantPlan,
        mesh: tuple,
        output_dir: Path,
        undercut: float,
        eps: float,
        spacing: float,
        *,
        publish: bool = True,
        qc_preset_path: Any = None,
        print_qc_preset_path: Any = None,
        drilling_sequence: Any = None,
        export_pkg_preset_path: Any = None,
        irrigation_preset_path: Any = None,
        sterilization_preset_path: Any = None,
        shrinkage_preset_path: Any = None,
        pinned_site_params: Any = None,
    ) -> _GuideWorkerPayload:
        selected: list = []
        result, sleeve_qc_outcome, print_qc_outcome = self._run_package_with_all_qc(
            bundle,
            plan,
            mesh,
            output_dir,
            undercut,
            eps,
            spacing,
            publish=publish,
            qc_preset_path=qc_preset_path,
            print_qc_preset_path=print_qc_preset_path,
            pinned_site_params=pinned_site_params,
            selected_site_params_out=selected,
        )
        all_plans = (plan, *tuple(getattr(bundle, "extra_plans", ()) or ()))
        extra_qc = self._compute_extended_guide_qc_worker(
            result,
            all_plans,
            case_tag_prefix="guide_step7_package",
            drilling_sequence=drilling_sequence,
            export_pkg_preset_path=export_pkg_preset_path,
            irrigation_preset_path=irrigation_preset_path,
            sterilization_preset_path=sterilization_preset_path,
            shrinkage_preset_path=shrinkage_preset_path,
        )
        chosen_sp = (
            pinned_site_params
            if pinned_site_params is not None
            else (selected[-1] if selected else _site_params_from_metadata(getattr(result, "metadata", None)))
        )
        return _GuideWorkerPayload(
            result=result,
            sleeve_qc=sleeve_qc_outcome,
            print_qc=print_qc_outcome,
            extra_qc=extra_qc,
            selected_site_params=chosen_sp,
        )

    @classmethod
    def _unpack_extended_worker_results(
        cls,
        raw: Any,
    ) -> Tuple[
        Any,
        Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        Optional[Dict[str, Tuple[Optional[str], Optional[Dict[str, Any]]]]],
    ]:
        if isinstance(raw, _GuideWorkerPayload):
            return raw.result, raw.sleeve_qc, raw.print_qc, raw.extra_qc
        result, sleeve_qc, print_qc = cls._unpack_all_worker_results(raw)
        return result, sleeve_qc, print_qc, None

    def _clear_export_package_qc(self, *, text: str = "") -> None:
        self.last_export_package_qc = None
        self.last_export_package_diagnostics = None
        self.export_package_qc_error = None
        if self.export_package_qc_status is not None:
            _set_guide_qc_label(self.export_package_qc_status, text)

    def _clear_irrigation_stackup_qc(self, *, text: str = "") -> None:
        self.last_irrigation_stackup_qc = None
        self.last_irrigation_stackup_diagnostics = None
        self.irrigation_stackup_qc_error = None
        if self.irrigation_stackup_qc_status is not None:
            _set_guide_qc_label(self.irrigation_stackup_qc_status, text)

    def _clear_sterilization_qc(self) -> None:
        self.last_sterilization_qc = None
        self.last_sterilization_diagnostics = None
        self.sterilization_qc_error = None
        if self.sterilization_qc_banner is not None:
            _set_guide_qc_label(self.sterilization_qc_banner, "")
            if hasattr(self.sterilization_qc_banner, "setVisible"):
                self.sterilization_qc_banner.setVisible(False)

    def _clear_shrinkage_qc(self) -> None:
        self.last_shrinkage_qc = None
        self.last_shrinkage_diagnostics = None
        self.shrinkage_qc_error = None
        if self.shrinkage_qc_banner is not None:
            _set_guide_qc_label(self.shrinkage_qc_banner, "")
            if hasattr(self.shrinkage_qc_banner, "setVisible"):
                self.shrinkage_qc_banner.setVisible(False)

    def _clear_extended_qc(self, *, sync_note: bool = False) -> None:
        self._clear_export_package_qc(text=EXPORT_PACKAGE_QC_SYNC_STATIC_NOTE if sync_note else "")
        self._clear_irrigation_stackup_qc(text=IRRIGATION_STACKUP_QC_SYNC_STATIC_NOTE if sync_note else "")
        self._clear_sterilization_qc()
        self._clear_shrinkage_qc()

    def _apply_export_package_qc_outcome(
        self,
        qc_outcome: Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        *,
        case_tag: str,
    ) -> None:
        """Commit #204 export-package QC outcome on UI thread (plain dashboard-safe dict + 1 status line)."""
        if qc_outcome is None:
            self._clear_export_package_qc()
            return
        err_code, bundle = qc_outcome
        if err_code is not None or bundle is None:
            self.last_export_package_qc = None
            self.last_export_package_diagnostics = None
            self.export_package_qc_error = "QC_UNAVAILABLE"
            if self.export_package_qc_status is not None:
                self.export_package_qc_status.setText(
                    _first_status_line(format_guide_export_package_qc_status(None, error_code="QC_UNAVAILABLE"))
                )
            return
        try:
            qc_obj = bundle.get("qc")
            rg = self._live_review_graph()
            diag_ui = (
                guide_export_package_diagnostics(qc_obj, case_tag=case_tag, review_graph=rg)
                if qc_obj is not None
                else bundle.get("diagnostics")
            )
            bundle_ui = dict(bundle)
            bundle_ui["diagnostics"] = diag_ui
            status_line = _humanize_guide_ui_text(_first_status_line(format_guide_export_package_qc_status(bundle_ui)))
            overall = str(bundle_ui["overall_status"])
            metrics = diag_ui.get("metrics") if isinstance(diag_ui, dict) else {}
            f32_sec = diag_ui.get("stl_float32") if isinstance(diag_ui, dict) else {}
            self.last_export_package_qc = qc_obj
            self.last_export_package_diagnostics = {
                "qc_kind": "guide_export_package",
                "status": overall,
                "overall_status": overall,
                "upstream_status": str(diag_ui.get("status", "UNKNOWN")) if isinstance(diag_ui, dict) else "UNKNOWN",
                "passed": bool(overall == "PASS"),
                "failure_reasons": _clean_reason_list(bundle_ui.get("effective_failure_reasons")),
                "adapter_reasons": _clean_reason_list(bundle_ui.get("adapter_reasons")),
                "profile": str(bundle_ui.get("profile", "")),
                "stl_float32_safe": bool(f32_sec.get("safe", False)) if isinstance(f32_sec, dict) else False,
                "n_bom_sleeves": int(metrics.get("n_bom_sleeves", 0)) if isinstance(metrics, dict) else 0,
                "n_open_matched_sleeves": int(metrics.get("n_open_matched_sleeves", 0)) if isinstance(metrics, dict) else 0,
                "max_bore_radius_error_mm": _clean_plain_float(metrics.get("max_bore_radius_error_mm")) if isinstance(metrics, dict) else None,
                "printer_calibration_verified": False,
                "evidence_tier": "ESTIMATED",
                "review_mode": "draft_ai",
                "requires_doctor_confirmation": True,
                "phi_free": True,
                "review_graph_attached": rg is not None,
                "review_graph_mutated": False,
            }
            self.export_package_qc_error = None
            if self.export_package_qc_status is not None:
                _set_guide_qc_label(self.export_package_qc_status, status_line, explicit_status=overall)
        except Exception:  # noqa: BLE001 - fail closed with zero echo on UI thread
            self.last_export_package_qc = None
            self.last_export_package_diagnostics = None
            self.export_package_qc_error = "QC_UNAVAILABLE"
            if self.export_package_qc_status is not None:
                self.export_package_qc_status.setText(
                    _first_status_line(format_guide_export_package_qc_status(None, error_code="QC_UNAVAILABLE"))
                )

    def _apply_irrigation_stackup_qc_outcome(
        self,
        qc_outcome: Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        *,
        case_tag: str,
    ) -> None:
        """Commit #213 irrigation & drill stackup QC outcome on UI thread (plain dict + 1 status line)."""
        if qc_outcome is None:
            self._clear_irrigation_stackup_qc()
            return
        err_code, bundle = qc_outcome
        if err_code is not None or bundle is None:
            self.last_irrigation_stackup_qc = None
            self.last_irrigation_stackup_diagnostics = None
            self.irrigation_stackup_qc_error = "QC_UNAVAILABLE"
            if self.irrigation_stackup_qc_status is not None:
                self.irrigation_stackup_qc_status.setText(
                    _first_status_line(format_irrigation_drill_stackup_qc_status(None, error_code="QC_UNAVAILABLE"))
                )
            return
        try:
            qc_results = bundle.get("qc_results")
            rg = self._live_review_graph()
            diag_ui = bundle.get("diagnostics")
            if diag_ui is not None and qc_results:
                diag_ui = irrigation_drill_stackup_diagnostics(
                    qc_results, case_tag=case_tag, review_graph=rg,
                )
            bundle_ui = dict(bundle)
            bundle_ui["diagnostics"] = diag_ui
            status_line = _humanize_guide_ui_text(_first_status_line(format_irrigation_drill_stackup_qc_status(bundle_ui)))
            eff_status = str(bundle_ui["status"])
            self.last_irrigation_stackup_qc = qc_results
            self.last_irrigation_stackup_diagnostics = {
                "qc_kind": "irrigation_drill_stackup",
                "status": eff_status,
                "overall_status": eff_status,
                "upstream_status": str(bundle_ui.get("upstream_status", "UNKNOWN")),
                "passed": bool(bundle_ui.get("passed", False)),
                "failure_reasons": _clean_reason_list(bundle_ui.get("failure_reasons")),
                "adapter_reasons": _clean_reason_list(bundle_ui.get("adapter_reasons")),
                "n_sites": int(bundle_ui.get("n_sites", 0)),
                "has_any_irrigation_vent": bool(bundle_ui.get("has_any_irrigation_vent", False)),
                "all_sites_have_irrigation_vent": bool(bundle_ui.get("all_sites_have_irrigation_vent", False)),
                "drill_stop_detected": bool(bundle_ui.get("drill_stop_detected", False)),
                "min_worst_case_vital_clearance_mm": _clean_plain_float(diag_ui.get("min_worst_case_vital_clearance_mm")) if isinstance(diag_ui, dict) else None,
                "max_cumulative_axial_overshoot_linear_mm": _clean_plain_float(diag_ui.get("max_cumulative_axial_overshoot_linear_mm")) if isinstance(diag_ui, dict) else None,
                "max_cumulative_axial_overshoot_rss_mm": _clean_plain_float(diag_ui.get("max_cumulative_axial_overshoot_rss_mm")) if isinstance(diag_ui, dict) else None,
                "max_angular_play_deg": _clean_plain_float(diag_ui.get("max_angular_play_deg")) if isinstance(diag_ui, dict) else None,
                "max_apical_lateral_play_mm": _clean_plain_float(diag_ui.get("max_apical_lateral_play_mm")) if isinstance(diag_ui, dict) else None,
                "evidence_tier": "ESTIMATED",
                "review_mode": "draft_ai",
                "requires_doctor_confirmation": True,
                "phi_free": True,
                "review_graph_attached": rg is not None,
                "review_graph_mutated": False,
            }
            self.irrigation_stackup_qc_error = None
            if self.irrigation_stackup_qc_status is not None:
                _set_guide_qc_label(self.irrigation_stackup_qc_status, status_line, explicit_status=eff_status)
        except Exception:  # noqa: BLE001 - fail closed with zero echo on UI thread
            self.last_irrigation_stackup_qc = None
            self.last_irrigation_stackup_diagnostics = None
            self.irrigation_stackup_qc_error = "QC_UNAVAILABLE"
            if self.irrigation_stackup_qc_status is not None:
                self.irrigation_stackup_qc_status.setText(
                    _first_status_line(format_irrigation_drill_stackup_qc_status(None, error_code="QC_UNAVAILABLE"))
                )

    def _apply_sterilization_qc_outcome(
        self,
        qc_outcome: Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        *,
        case_tag: str,
    ) -> None:
        """Commit #210 sterilization QC on UI thread; banner is shown ONLY on FAIL (UNKNOWN stays silent)."""
        if qc_outcome is None:
            self._clear_sterilization_qc()
            return
        err_code, bundle = qc_outcome
        if err_code is not None or bundle is None:
            self._clear_sterilization_qc()
            self.sterilization_qc_error = "QC_UNAVAILABLE"
            return
        try:
            qc_results = bundle.get("qc_results")
            rg = self._live_review_graph()
            diag_ui = (
                guide_sterilization_diagnostics(qc_results, case_tag=case_tag, review_graph=rg)
                if qc_results is not None and not bundle.get("drill_stop_unmodeled", False)
                else bundle.get("diagnostics")
            )
            bundle_ui = dict(bundle)
            bundle_ui["diagnostics"] = diag_ui
            eff_status = str(bundle_ui["status"])
            status_text = _humanize_guide_ui_text(format_guide_sterilization_qc_status(bundle_ui))
            self.last_sterilization_qc = qc_results
            self.last_sterilization_diagnostics = {
                "qc_kind": "guide_sterilization",
                "status": eff_status,
                "overall_status": eff_status,
                "upstream_status": str(bundle_ui.get("upstream_status", "UNKNOWN")),
                "passed": bool(bundle_ui.get("passed", False)),
                "failure_reasons": _clean_reason_list(bundle_ui.get("failure_reasons")),
                "adapter_reasons": _clean_reason_list(bundle_ui.get("adapter_reasons")),
                "n_sleeves": int(bundle_ui.get("n_sleeves", 0)),
                "method": str(bundle_ui.get("method", "")),
                "peak_temp_c": _clean_plain_float(bundle_ui.get("peak_temp_c")),
                "exposure_min": _clean_plain_float(bundle_ui.get("exposure_min")),
                "planned_cycles": int(bundle_ui.get("planned_cycles", 1)),
                "min_guide_wall_thickness_mm": _clean_plain_float(bundle_ui.get("min_guide_wall_thickness_mm")),
                "max_arch_span_drift_mm_overall": _clean_plain_float(diag_ui.get("max_arch_span_drift_mm_overall")) if isinstance(diag_ui, dict) else None,
                "max_sleeve_bore_drift_mm_overall": _clean_plain_float(diag_ui.get("max_sleeve_bore_drift_mm_overall")) if isinstance(diag_ui, dict) else None,
                "drill_stop_unmodeled": bool(bundle_ui.get("drill_stop_unmodeled", False)),
                "evidence_tier": "ESTIMATED",
                "review_mode": "draft_ai",
                "requires_doctor_confirmation": True,
                "phi_free": True,
                "review_graph_attached": rg is not None,
                "review_graph_mutated": False,
            }
            self.sterilization_qc_error = None
            if self.sterilization_qc_banner is not None:
                if eff_status == "FAIL":
                    _set_guide_qc_label(self.sterilization_qc_banner, status_text, explicit_status="FAIL")
                    if hasattr(self.sterilization_qc_banner, "setVisible"):
                        self.sterilization_qc_banner.setVisible(True)
                else:
                    _set_guide_qc_label(self.sterilization_qc_banner, "")
                    if hasattr(self.sterilization_qc_banner, "setVisible"):
                        self.sterilization_qc_banner.setVisible(False)
        except Exception:  # noqa: BLE001 - fail closed silently on UI thread
            self._clear_sterilization_qc()
            self.sterilization_qc_error = "QC_UNAVAILABLE"

    def _apply_shrinkage_qc_outcome(
        self,
        qc_outcome: Optional[Tuple[Optional[str], Optional[Dict[str, Any]]]],
        *,
        case_tag: str,
    ) -> None:
        """Commit #211 shrinkage QC on UI thread; banner is shown ONLY on FAIL (UNKNOWN stays silent)."""
        if qc_outcome is None:
            self._clear_shrinkage_qc()
            return
        err_code, bundle = qc_outcome
        if err_code is not None or bundle is None:
            self._clear_shrinkage_qc()
            self.shrinkage_qc_error = "QC_UNAVAILABLE"
            return
        try:
            qc_obj = bundle.get("qc")
            rg = self._live_review_graph()
            diag_ui = (
                guide_resin_shrinkage_diagnostics(qc_obj, case_tag=case_tag, review_graph=rg)
                if qc_obj is not None
                else bundle.get("diagnostics")
            )
            bundle_ui = dict(bundle)
            bundle_ui["diagnostics"] = diag_ui
            eff_status = str(bundle_ui["status"])
            status_text = _humanize_guide_ui_text(format_guide_shrinkage_qc_status(bundle_ui))
            metrics = diag_ui.get("metrics") if isinstance(diag_ui, dict) else {}
            self.last_shrinkage_qc = qc_obj
            self.last_shrinkage_diagnostics = {
                "qc_kind": "guide_shrinkage",
                "status": eff_status,
                "overall_status": eff_status,
                "upstream_status": str(bundle_ui.get("upstream_status") or "UNKNOWN"),
                "passed": bool(bundle_ui.get("passed", False)),
                "failure_reasons": _clean_reason_list(bundle_ui.get("failure_reasons")),
                "adapter_reasons": _clean_reason_list(bundle_ui.get("adapter_reasons")),
                "n_sleeves": int(bundle_ui.get("n_sleeves", 0)),
                "precompensated": bool(bundle_ui.get("precompensated", False)),
                "drill_stop_detected": bool(bundle_ui.get("drill_stop_detected", False)),
                "max_bore_radial_error_mm": _clean_plain_float(metrics.get("max_bore_radial_error_mm")) if isinstance(metrics, dict) else None,
                "max_bore_ovality_mm": _clean_plain_float(metrics.get("max_bore_ovality_mm")) if isinstance(metrics, dict) else None,
                "max_cross_arch_span_drift_mm": _clean_plain_float(metrics.get("max_cross_arch_span_drift_mm")) if isinstance(metrics, dict) else None,
                "min_post_cure_wall_thickness_mm": _clean_plain_float(metrics.get("min_post_cure_wall_thickness_mm")) if isinstance(metrics, dict) else None,
                "max_angular_axis_drift_deg": _clean_plain_float(metrics.get("max_angular_axis_drift_deg")) if isinstance(metrics, dict) else None,
                "printer_calibration_verified": False,
                "evidence_tier": "ESTIMATED",
                "review_mode": "draft_ai",
                "requires_doctor_confirmation": True,
                "phi_free": True,
                "review_graph_attached": rg is not None,
                "review_graph_mutated": False,
            }
            self.shrinkage_qc_error = None
            if self.shrinkage_qc_banner is not None:
                if eff_status == "FAIL":
                    _set_guide_qc_label(self.shrinkage_qc_banner, status_text, explicit_status="FAIL")
                    if hasattr(self.shrinkage_qc_banner, "setVisible"):
                        self.shrinkage_qc_banner.setVisible(True)
                else:
                    _set_guide_qc_label(self.shrinkage_qc_banner, "")
                    if hasattr(self.shrinkage_qc_banner, "setVisible"):
                        self.shrinkage_qc_banner.setVisible(False)
        except Exception:  # noqa: BLE001 - fail closed silently on UI thread
            self._clear_shrinkage_qc()
            self.shrinkage_qc_error = "QC_UNAVAILABLE"

    def _apply_extended_qc_outcomes(
        self,
        extra_qc: Optional[Dict[str, Tuple[Optional[str], Optional[Dict[str, Any]]]]],
        *,
        case_tag_prefix: str,
    ) -> None:
        if extra_qc is None:
            self._clear_extended_qc()
            return
        self._apply_export_package_qc_outcome(
            extra_qc.get("export_package"), case_tag=f"{case_tag_prefix}_pkg",
        )
        self._apply_irrigation_stackup_qc_outcome(
            extra_qc.get("irrigation_stackup"), case_tag=f"{case_tag_prefix}_stackup",
        )
        self._apply_sterilization_qc_outcome(
            extra_qc.get("sterilization"), case_tag=f"{case_tag_prefix}_steril",
        )
        self._apply_shrinkage_qc_outcome(
            extra_qc.get("shrinkage"), case_tag=f"{case_tag_prefix}_shrink",
        )

    def _export_actor(self) -> str:
        provider = getattr(self, "actor_provider", None)
        return str(provider()) if callable(provider) else ""

    def _pinned_preview_site_params(self) -> Any:
        """Return the preview-chosen ArchSiteParams only if it matches the live pose & options."""
        sp = getattr(self, "_preview_site_params", None)
        if sp is None or getattr(self, "last_preview", None) is None:
            return None
        if getattr(self, "_preview_inputs", None) is None:
            return None
        return sp if self._preview_inputs == self._preview_key() else None

    def _export_from_pose(self, bundle: Any, *, actor: Optional[str] = None) -> None:
        """Máng từ pose implant bác sĩ kéo + ghép IOS-CBCT tự động (A11-20, K28)."""
        import qt

        export_actor = self._export_actor() if actor is None else actor
        self._require_multi_sleeve_allowed()
        require_export(self.session, export_actor)
        require_plan_matches_approved(self.session, self._implant_plan())
        inputs = (self._revision, self._export_key())
        pinned_sp = self._pinned_preview_site_params()
        if self.output_dir_provider is not None:
            folder = self.output_dir_provider()
        else:
            folder = qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu bản xuất")
        if not folder or inputs != (self._revision, self._export_key()):
            return
        self._require_multi_sleeve_allowed()
        require_export(self.session, export_actor)
        output_dir = Path(folder) / f"guide-research-{uuid4().hex[:12]}"
        self.status.setText("Đang dựng máng từ vị trí implant (ESTIMATED)…")
        plan, mesh = self._implant_plan(), self._registered_mesh()
        self._require_multi_sleeve_allowed(primary_plan=plan)
        require_plan_matches_approved(self.session, plan)
        selected_sp: list = []
        result = self._run_from_pose(bundle, plan, mesh, output_dir, self._opt("undercut", 0.5),
                                     self._opt("eps", 0.05), self._opt("spacing", 0.23), publish=True,
                                     options=self._options(include_custom_rim=True), pinned_site_params=pinned_sp,
                                     selected_site_params_out=selected_sp)
        self.last_result = result
        md = result.metadata
        chosen_sp = pinned_sp or (selected_sp[-1] if selected_sp else _site_params_from_metadata(md))
        span_line = _format_footprint_span_line(chosen_sp)
        crop = (md.get("ios_close") or {}).get("crop")
        tm = md["timings_s"]
        lines = [STATUS_TEXT, POSE_LABEL,
                 "Đã xuất trong %.1f giây (chuẩn bị %.1f, kiểm hướng lắp %.1f, dựng thân %.1f)" % (
                     tm["total"], tm.get("research_prepare", 0.0), tm.get("insertion", 0.0), tm.get("build", 0.0)),
                 "Độ dày tối thiểu đo %.2f mm (yêu cầu %.1f mm)" % (md.get("min_thickness_mm", float("nan")),
                                                                    md["guide_parameters"]["thickness_mm"])]
        if span_line:
            lines.append(span_line)
        if crop:
            lines.append(provenance_text(crop))
        lines.extend(self._clearance_lines(md))
        lines.extend(self._option_lines(md))
        lines.append(f"Tệp STL: {Path(result.stl_path).name}")
        self.status.setText("\n".join(lines))
        self._clear_sleeve_fit_qc(text=SLEEVE_QC_SYNC_STATIC_NOTE)
        self._clear_print_support_qc(text=PRINT_SUPPORT_QC_SYNC_STATIC_NOTE)
        self._clear_extended_qc(sync_note=True)

    @staticmethod
    def _option_lines(metadata):
        lines = []
        curve = metadata.get("guide_curve", {})
        if curve.get("source") == "gingival":
            lines.append(f"Đường nướu FDI {curve['site_fdi']} · ESTIMATED")
        elif metadata.get("gingival_input", {}).get("edited"):
            lines.append("Đã dùng đường viền sửa tay.")
        dec = metadata.get("decimation")
        if dec:
            lines.append(f"Giảm mặt {dec['faces_before']} → {dec['faces_after']} "
                         f"(giữ {dec['achieved_fraction']:.2%}, đích {dec['requested_fraction']:.2%}, "
                         f"{dec['stopped_by']})")
        hug = metadata.get("hugging")
        if hug is not None and hug is not False:
            params = metadata.get("hugging_parameters")
            if not isinstance(params, dict) or any(
                type(params.get(key)) not in (int, float) for key in ("target_gap_mm", "reach_mm")
            ):
                lines.append("Làm khít · Thiếu thông số khe đích hoặc tầm kéo. Cần kiểm tra lại.")
                return lines
            # A backend without per-iteration metrics can report just True.
            metrics = ("converged", "initial_rms_gap_mm", "rms_gap_mm", "iterations", "exit_reason")
            if not isinstance(hug, dict) or any(hug.get(key) is None for key in metrics):
                lines.append("Làm khít · Thiếu kết quả đo. Cần kiểm tra lại.")
                return lines
            state = "hội tụ" if hug["converged"] else "chưa hội tụ"
            lines.append(f"Làm khít · khe đích {params['target_gap_mm']:g} mm, tầm {params['reach_mm']:g} mm. "
                         f"RMS {hug['initial_rms_gap_mm']:.6f} → {hug['rms_gap_mm']:.6f} mm "
                         f"({hug['iterations']} vòng, {state}, {hug['exit_reason']}).")
        return lines

    @staticmethod
    def _node_key(node):
        if node is None:
            return None
        points = []
        for i in range(node.GetNumberOfControlPoints()):
            xyz = [0.0, 0.0, 0.0]
            node.GetNthControlPointPositionWorld(i, xyz)
            points.append((node.GetNthControlPointPositionStatus(i), tuple(xyz)))
        return node.GetID(), registered_ios_key(node), tuple(points)

    @staticmethod
    def _clearance_lines(metadata: dict) -> list:
        return [f"Ống dẫn {i} — cận dưới khoảng hở với mô hình {check['lower_bound_mm']:.4g} mm (ESTIMATED)"
                for i, check in enumerate(metadata.get("sleeve_model", ()), 1)
                if check["status"] == "CLEAR" and check["lower_bound_mm"] is not None]

    def _export_key(self) -> tuple:
        model = self.ios_provider() if self.ios_provider is not None else None
        manual, suggested = [], None
        for name in ("ios", "rim", "implant_axis", "window"):
            picker = getattr(self, name, None)
            node = picker.currentNode() if picker is not None else None
            if node is not None:
                if name == "ios":
                    mesh = node.GetPolyData()
                    manual.append((name, node.GetID(), node.GetMTime(), registered_ios_key(node),
                                   mesh.GetMTime() if mesh is not None else None))
                elif name == "rim" and self._using_suggestion():
                    suggested = self._node_key(node)
                else:
                    manual.append((name, node.GetMTime(), self._node_key(node)))
        bundle = self.session.demo_bundle
        gate = getattr(self.session, "gate", None)
        graph = getattr(gate, "graph", None)
        seg = getattr(bundle, "seg_meta", {})
        return (self._bundle_key(), self.session.demo_mode, self.session.current_real_pose(),
                registered_ios_key(model), getattr(self.session.demo_bundle, "pathway", None),
                tuple(manual), tuple(field.text for field, _ in getattr(self, "fields", {}).values()),
                getattr(getattr(self, "opening_side", None), "currentIndex", None),
                getattr(getattr(self.session, "layers", None), "mode", None),
                getattr(self.session, "real_fdi_confirmed", None), _Identity(graph),
                tuple((a.version, a.state) for a in graph.a.values()) if graph else None,
                getattr(gate, "is_intake_blocked", None),
                getattr(getattr(self.session, "_approved", None), "source_sha256_16", None),
                _Identity(getattr(bundle, "volume_data", None)), seg.get("volume_sha256"), seg.get("mask_sha256"),
                seg.get("input_sha256"),
                tuple((k, _Identity(v)) for k, v in getattr(bundle, "masks", {}).items()),
                self._processing_flags(), self._site_fdi(), self._landmark_key(), suggested, self._direction_key(),
                self._secondary_drafts_key(), self._window_drafts_key(), self._gingiva_amount_mm())

    def _clinic_preview_approved(self) -> bool:
        if not is_clinic_case(self.session):
            return True
        gate = getattr(self.session, "gate", None)
        can_export = getattr(gate, "can_export_report", None)
        return (can_export() is True) if callable(can_export) else False

    def _preview_key(self) -> Any:
        if (self._insertion_error or not self.session.demo_mode or not self.session.is_real_case()
                or not self._clinician_allowed() or not self._clinic_preview_approved()):
            return None
        key = self._export_key()
        if key[2] is None or key[3] is None:
            return None
        if not key[5]:
            return key
        rim = self.rim.currentNode() if hasattr(self, "rim") else None
        get_attribute = getattr(rim, "GetAttribute", None)
        if (tuple(item[0] for item in key[5]) == ("rim",) and callable(get_attribute)
                and get_attribute("ImplantVN.GuideRimSnapped") == "1" and self._custom_rim_ready()):
            return key
        return None

    def _export_gate_tooltip_and_enabled(self, ready: bool) -> Tuple[bool, str]:
        """Read-only CS-2 export gate evaluation for export_button (never mutates ReviewGraph)."""
        if not ready:
            return False, EXPORT_BUTTON_TEXT
        try:
            needs_approval = bool(approval_required(self.session))
            if not needs_approval:
                return True, EXPORT_BUTTON_TEXT
            if self._has_multi_sleeve():
                return False, MULTI_SLEEVE_CS2_BLOCK_MSG
            gate_state = _readonly_cs2_session_status(self.session)
        except Exception:  # noqa: BLE001 - fail closed
            return False, "BLOCKED — Chưa kiểm tra được cổng duyệt CS-2."
        if gate_state.get("blocked", True):
            reasons = gate_state.get("reasons") or ()
            reason_txt = "; ".join(str(r) for r in reasons if r) or "Chưa đủ điều kiện duyệt CS-2."
            return False, _sanitize_status(f"BLOCKED — {reason_txt}")
        return True, EXPORT_BUTTON_TEXT

    def _set_blocked_status(self, exc: Any) -> None:
        if hasattr(self, "status") and hasattr(self.status, "setText"):
            self.status.setText(_sanitize_status(f"BLOCKED — {exc}"))

    def _on_preview_clicked(self, _checked: bool = False) -> None:
        """Qt clicked slot wrapper: catches WorkflowGateError cleanly instead of raising into C++ event loop."""
        try:
            self._on_preview()
        except WorkflowGateError as exc:
            self._clear_preview()
            if not self._disposed:
                self.refresh()
            self._set_blocked_status(exc)

    def _on_export_clicked(self, _checked: bool = False) -> None:
        """Qt clicked slot wrapper: catches WorkflowGateError cleanly instead of raising into C++ event loop."""
        try:
            self._on_export()
        except WorkflowGateError as exc:
            if not self._disposed:
                self.refresh()
            self._set_blocked_status(exc)

    def refresh(self) -> None:
        if self._disposed:
            return
        allowed = self._clinician_allowed()
        demo = allowed and self.session.demo_mode and self.session.is_real_case() and self._clinic_preview_approved()
        if hasattr(self, "gingival_marks"):
            if not hasattr(self, "_option_bundle"):
                self._option_bundle = self.session.demo_bundle
            elif self._option_bundle is not self.session.demo_bundle:
                self._reset_case_options()
        if hasattr(self, "_watched"):
            nodes = [self.ios_provider() if self.ios_provider else None]
            nodes.extend(c.currentNode() for c in (self.ios, self.rim, self.implant_axis, self.direction, self.window))
            if hasattr(self, "gingival_marks"):
                nodes.append(self.gingival_marks.currentNode())
            self._watch(tuple(n for n in nodes if n is not None))
        if hasattr(self, "gingiva_amount"):
            has_labels = ios_gingiva_face_labels(self._resolve_curve_surface_node()) is not None
            self.gingiva_amount.setEnabled(allowed and (has_labels or self._gingiva_amount_mm() > 0.0))
        context = self._export_key()
        if getattr(self, "_context", None) != context:
            self._revision = getattr(self, "_revision", 0) + 1
            self._cancel_suggestion()
            self.cancel_package()
            self._context = context
            self._reset_insertion()
            if self.drill_panel is not None:
                self.drill_panel.clear("Đầu vào đã đổi. Mở lại để xem trình tự mới.")
                self.drill_box.collapsed = True
            self.step.reset()
            self.status.setText("")
            # Only clear preview here if _preview_inputs wasn't tracked; otherwise the
            # explicit mismatch check below preserves a freshly finished preview whose
            # _preview_inputs already matches context (test_audit_a1121_22).
            if self._preview_inputs is None and (
                self.preview_node is not None
                or self.last_preview is not None
                or getattr(self, "_preview_site_params", None) is not None
            ):
                self._clear_preview()
            self._clear_sleeve_fit_qc()
            self._clear_print_support_qc()
            self._clear_extended_qc()
        if self._preview_inputs is not None and (not demo or self._preview_inputs != context):
            self._clear_preview()
            self.status.setText("")
        self.preview_button.setVisible(demo)
        idle = (self._preview_future is None and not getattr(self, "_package_job", None)
                and not getattr(self, "_suggestion_job", None) and self._insertion_job is None)
        ready = allowed and idle and not self._insertion_error
        self.preview_button.setEnabled(demo and ready)
        if hasattr(self, "export_button"):
            export_enabled, export_tip = self._export_gate_tooltip_and_enabled(ready)
            self.export_button.setEnabled(export_enabled)
            if hasattr(self.export_button, "setToolTip"):
                self.export_button.setToolTip(export_tip)
        if hasattr(self, "insertion_mode"):
            is_custom_vec = self.insertion_mode.currentIndex == 2
            self.insertion_box.setEnabled(allowed)
            self.direction.setEnabled(self.insertion_mode.currentIndex == 1)
            for spin in self.direction_spins:
                spin.setEnabled(is_custom_vec)
            vec_row = getattr(self, "direction_vector_row", None)
            if vec_row is not None and callable(getattr(vec_row, "setVisible", None)):
                vec_row.setVisible(is_custom_vec)
            # Only the automatic pose path (optionally with a >=3-point custom drawn rim)
            # and a registered IOS can measure undercuts. Manual IOS/axis/window remain excluded.
            has_other_manual = any(
                picker is not None and picker.currentNode() is not None
                for picker in (self.ios, self.implant_axis, getattr(self, "window", None))
            )
            custom_rim_selected = (
                hasattr(self, "rim")
                and self.rim.currentNode() is not None
                and not self._using_suggestion()
            )
            custom_rim_ok = self._custom_rim_ready()
            can_measure = (
                ready
                and context[2] is not None
                and context[3] is not None
                and not has_other_manual
                and (not context[5] or custom_rim_ok)
            )
            self.insertion_button.setEnabled(can_measure)
            if hasattr(self.insertion_button, "setToolTip"):
                if self._insertion_error:
                    tip = f"BLOCKED · {self._insertion_error}"
                elif not allowed:
                    tip = "Cần chế độ bác sĩ và đầu vào hợp lệ để đo vùng lẹm."
                elif context[2] is None:
                    tip = "Cần vị trí implant ở Bước 7 để đo vùng lẹm."
                elif context[3] is None:
                    tip = "Cần ghép IOS–CBCT ở Bước 4 trước khi đo vùng lẹm."
                elif has_other_manual:
                    tip = "Đo vùng lẹm chỉ áp dụng khi bỏ chọn dữ liệu thủ công (IOS, trục, cửa sổ)."
                elif custom_rim_selected and not custom_rim_ok:
                    tip = "Đường viền tự vẽ cần tối thiểu 3 điểm đã xác định trên IOS để đo vùng lẹm."
                elif context[5] and not custom_rim_ok:
                    tip = "Đo vùng lẹm chỉ áp dụng khi bỏ chọn dữ liệu thủ công (IOS, trục, cửa sổ)."
                else:
                    tip = "Đo tỷ lệ vùng lẹm trên bề mặt IOS đã ghép theo hướng lắp đang chọn."
                self.insertion_button.setToolTip(tip)
            if hasattr(self, "sleeve_check_button"):
                has_pose = context[2] is not None or (
                    hasattr(self, "implant_axis") and self.implant_axis.currentNode() is not None
                )
                can_check_sleeve = allowed and idle and has_pose and context[3] is not None
                self.sleeve_check_button.setEnabled(can_check_sleeve)
                if hasattr(self.sleeve_check_button, "setToolTip"):
                    if context[3] is None:
                        s_tip = "Cần ghép IOS–CBCT ở Bước 4 trước khi kiểm tra sleeve offset & khe hở ống dẫn."
                    elif not has_pose:
                        s_tip = "Cần vị trí implant ở Bước 7 hoặc trục thủ công để kiểm tra sleeve offset."
                    else:
                        s_tip = "Đo trực tiếp độ lệch sleeve và khe hở ống dẫn trên IOS đã ghép (chẩn đoán NHÁP)."
                    self.sleeve_check_button.setToolTip(s_tip)
            if hasattr(self, "undercut_heatmap_check"):
                self.undercut_heatmap_check.setEnabled(allowed)
            can_simulate = self._drill_available()
            needs_vendor = approval_required(self.session)
            if self._drill_warning is not None and hasattr(self._drill_warning, "setText"):
                self._drill_warning.setText(
                    _VENDOR_DRILL_WARNING_TEXT if needs_vendor else _DEMO_DRILL_WARNING_TEXT
                )
            if hasattr(self, "drill_kit") and hasattr(self.drill_kit, "setVisible"):
                self.drill_kit.setVisible(not needs_vendor)
            if self.drill_status is not None:
                if needs_vendor and allowed and self.session.is_real_case():
                    status_txt = (
                        "Kit hãng đã đối chiếu (chỉ đọc · cần bác sĩ xác nhận)."
                        if can_simulate
                        else MISSING_KIT_STATUS_TEXT
                    )
                    self.drill_status.setText(status_txt)
                    if hasattr(self.drill_status, "setVisible"):
                        self.drill_status.setVisible(True)
                else:
                    self.drill_status.setText("")
                    if hasattr(self.drill_status, "setVisible"):
                        self.drill_status.setVisible(False)
            self.drill_box.setEnabled(can_simulate)
            if not can_simulate or self.session.current_step != 7:
                self.drill_box.collapsed = True
                self._dispose_drill()
        if hasattr(self, "clear_rim_button"):
            has_rim = self.rim.currentNode() is not None if hasattr(self, "rim") else False
            self.clear_rim_button.setEnabled(bool(allowed and has_rim))
        if hasattr(self, "open_rim_button"):
            rim_node = self.rim.currentNode()
            self.open_rim_button.setEnabled(allowed and rim_node is None)
            self.insert_rim_button.setEnabled(
                allowed and rim_node is not None and rim_node.GetNumberOfDefinedControlPoints() >= 2)
            self.undo_rim_button.setEnabled(allowed and self._can_undo_rim())
        if hasattr(self, "advanced"):
            self.gingival_button.setEnabled(idle)
            self.advanced.setEnabled(allowed)

    def dispose(self) -> None:
        if self._disposed:
            return
        self._disposed = True
        self.clear_scene()
        self._executor.shutdown(wait=False)

    def clear_scene(self) -> None:
        self._cancel_rim_insert()
        self._observe_rim_drag(None)
        self._discard_rim_undo()
        self._teeth_jaw_cache = None
        try:
            from ..logic.reg_step import clear_teeth_target_cache

            clear_teeth_target_cache()
        except Exception as exc:  # noqa: BLE001 - cache clear must never block teardown
            logging.getLogger(__name__).debug("GuideExportPanel: clear_teeth_target_cache skipped (%s)", type(exc).__name__)
        self._cancel_insertion()
        self._dispose_drill()
        self.drill_box.collapsed = True
        self._context = None
        self._place.setPlaceModeEnabled(False)
        self._watch(())
        self._cancel_suggestion()
        owned_to_remove: list = []
        seen_owned: set = set()
        for cand in (
            *tuple(getattr(self, "_owned_rim_nodes", ())),
            getattr(self, "_suggested_rim", None),
            getattr(self, "_suggestion_node", None),
        ):
            if cand is not None and id(cand) not in seen_owned:
                seen_owned.add(id(cand))
                owned_to_remove.append(cand)
        if hasattr(self, "_place") and callable(getattr(self._place, "setCurrentNode", None)):
            self._place.setCurrentNode(None)
        if hasattr(self, "rim") and callable(getattr(self.rim, "currentNode", None)):
            cur_rim = self.rim.currentNode()
            if cur_rim is not None and id(cur_rim) in seen_owned and callable(getattr(self.rim, "setCurrentNode", None)):
                self.rim.setCurrentNode(None)
        for owned_node in owned_to_remove:
            self._remove_owned_rim_node(owned_node)
        self._suggested_rim = self._suggestion = None
        self._suggestion_node = None
        if hasattr(self, "_owned_rim_nodes"):
            self._owned_rim_nodes.clear()
        self._insertion_key = None
        self.cancel_package()
        self._reset()

    def _reset(self) -> None:
        self._clear_preview()
        self._clear_sleeve_fit_qc()
        self._clear_print_support_qc()
        self._clear_extended_qc()
        self.step.reset()
        self.status.setText("")

    def _hide_step6_drafts_for_preview(self) -> None:
        """Hide Step 6 virtual crown/print draft models while Step 7 surgical guide preview is active."""
        self._restore_step6_drafts_for_preview()
        try:
            import slicer
        except Exception:  # noqa: BLE001
            return
        scene = getattr(slicer, "mrmlScene", None)
        if scene is None:
            return
        found: list = []
        seen_ids: set = set()
        for node_name in _STEP6_DRAFT_NODE_NAMES:
            getter = getattr(scene, "GetFirstNodeByName", None)
            if callable(getter):
                node = getter(node_name)
                if node is not None and id(node) not in seen_ids:
                    seen_ids.add(id(node))
                    found.append(node)
        get_by_class = getattr(scene, "GetNodesByClass", None)
        if callable(get_by_class):
            try:
                col = get_by_class("vtkMRMLModelNode")
                if col is not None and callable(getattr(col, "GetNumberOfItems", None)):
                    for i in range(int(col.GetNumberOfItems())):
                        node = col.GetItemAsObject(i)
                        if node is None or id(node) in seen_ids:
                            continue
                        nname = node.GetName() if callable(getattr(node, "GetName", None)) else ""
                        if nname in _STEP6_DRAFT_NODE_NAMES:
                            seen_ids.add(id(node))
                            found.append(node)
            except Exception as exc:  # noqa: BLE001
                logging.getLogger(__name__).debug("GuideExportPanel: scan draft nodes skipped (%s)", type(exc).__name__)
        hidden: list = []
        for node in found:
            set_vis = getattr(node, "SetDisplayVisibility", None)
            if not callable(set_vis):
                continue
            get_vis = getattr(node, "GetDisplayVisibility", None)
            was_vis = True
            if callable(get_vis):
                try:
                    was_vis = bool(get_vis())
                except Exception:  # noqa: BLE001
                    was_vis = True
            if was_vis:
                set_vis(False)
                hidden.append(node)
        self._hidden_draft_nodes_by_preview = hidden

    def _restore_step6_drafts_for_preview(self) -> None:
        hidden = list(getattr(self, "_hidden_draft_nodes_by_preview", ()) or ())
        self._hidden_draft_nodes_by_preview = []
        for node in hidden:
            if node is None:
                continue
            get_scene = getattr(node, "GetScene", None)
            if callable(get_scene) and get_scene() is None:
                continue
            set_vis = getattr(node, "SetDisplayVisibility", None)
            if callable(set_vis):
                set_vis(True)

    def _clear_preview(self) -> None:
        self._preview_timer.stop()
        self._preview_inputs = None
        self._preview_plan = None
        self._preview_site_params = None
        self._bump_preview_stage_gen()
        self._preview_stage_shown = ""
        future, self._preview_future = self._preview_future, None
        folder, self._preview_dir = getattr(self, "_preview_dir", None), None
        if future is not None:
            future.cancel()
            if folder is not None:
                # Running CAD cannot be interrupted. Only the worker's private files
                # survive until completion, and the callback never touches Qt/MRML.
                future.add_done_callback(lambda _done: folder.cleanup())
        elif folder is not None:
            folder.cleanup()
        if self.preview_node is not None and self.preview_node.GetScene() is not None:
            self.preview_node.GetScene().RemoveNode(self.preview_node)
        self.preview_node = self.last_preview = None
        self._restore_step6_drafts_for_preview()
        self._clear_sleeve_fit_qc()
        self._clear_print_support_qc()
        self._clear_extended_qc()

    def _on_preview(self) -> None:
        if (self._disposed or self._insertion_job or self._insertion_error
                or not self._clinician_allowed() or self._preview_future is not None
                or getattr(self, "_package_job", None) or getattr(self, "_suggestion_job", None)):
            return
        if hasattr(self, "_place"):
            self._place.setPlaceModeEnabled(False)
        try:
            self._require_multi_sleeve_allowed()
            if is_clinic_case(self.session):
                require_export(self.session, self._export_actor())
            key = self._preview_key()
            if key is None:
                raise GuidePipelineError("Ghép IOS–CBCT ở Bước 4 và đặt implant ở Bước 7 trước khi xem máng")
            plan, mesh = self.session.current_real_pose().to_plan(), self._registered_mesh()
            self._require_multi_sleeve_allowed(primary_plan=plan)
            if is_clinic_case(self.session):
                require_plan_matches_approved(self.session, plan)
            # Tách mảng khỏi vòng đời model MRML trước khi đưa vào worker.
            mesh = tuple(a.copy() for a in mesh)
            self._clear_preview()
            self._preview_dir = TemporaryDirectory(prefix="guide-preview-draft-")
            output_dir = Path(self._preview_dir.name) / "preview"
            snapshot = self._snapshot(primary_plan=plan, for_preview=True)
            args = (snapshot, plan, mesh, output_dir, self._opt("undercut", 0.5),
                    self._opt("eps", 0.05))
            self._preview_inputs = key
            self._preview_plan = plan
            qc_preset_path = getattr(self, "_sleeve_fit_qc_preset_path", None)
            vendor_seq = self._verified_vendor_drill_sequence()
            stage_gen = int(getattr(self, "_preview_stage_gen", 0))
            self._preview_future = self._executor.submit(
                self._run_preview_with_extended_qc,
                *args,
                qc_preset_path=qc_preset_path,
                drilling_sequence=vendor_seq,
                export_pkg_preset_path=getattr(self, "_export_package_qc_preset_path", None),
                irrigation_preset_path=getattr(self, "_irrigation_stackup_qc_preset_path", None),
                sterilization_preset_path=getattr(self, "_sterilization_qc_preset_path", None),
                shrinkage_preset_path=getattr(self, "_shrinkage_qc_preset_path", None),
                preview_stage_gen=stage_gen,
            )
            initial_stage = "Đang dựng máng xem trước — chuẩn bị lưới IOS…"
            self._set_preview_stage(initial_stage, gen=stage_gen)
            self._preview_stage_shown = initial_stage
            self.status.setText(f"{PREVIEW_LABEL}\n{initial_stage}")
            self._preview_timer.start()
            self.refresh()
        except WorkflowGateError as exc:
            self._clear_preview()
            self.status.setText(_sanitize_status(f"BLOCKED — {exc}"))
            raise
        except (DecisionError, GuideError, ValueError, OSError, RuntimeError) as exc:
            self._clear_preview()
            msg = (
                _format_step7_blocked_status(exc)
                if _is_ios_registration_error(exc)
                else _sanitize_status(f"Không dựng được máng: {exc}")
            )
            self.status.setText(f"{PREVIEW_LABEL}\n{msg}")

    def _finish_preview(self) -> None:
        if self._preview_future is None:
            return
        if not self._preview_future.done():
            stage = self._get_preview_stage()
            if stage and stage != getattr(self, "_preview_stage_shown", ""):
                self._preview_stage_shown = stage
                if hasattr(self, "status") and hasattr(self.status, "setText"):
                    self.status.setText(f"{PREVIEW_LABEL}\n{stage}")
            return
        from ..logic.prosthetic_step import publish_mesh

        future, self._preview_future = self._preview_future, None
        self._preview_timer.stop()
        self._bump_preview_stage_gen()
        self._preview_stage_shown = ""
        try:
            if self._preview_inputs != self._preview_key() or self.session.layers.mode != "clinician":
                self._clear_preview()
                self.status.setText("")
                return
            if approval_required(self.session):
                try:
                    self._require_multi_sleeve_allowed()
                except WorkflowGateError:
                    self._clear_preview()
                    self.status.setText("")
                    return
            if is_clinic_case(self.session):
                try:
                    live_pose = self.session.current_real_pose()
                    live_plan = (
                        live_pose.to_plan()
                        if live_pose is not None and callable(getattr(live_pose, "to_plan", None))
                        else None
                    )
                    require_export(self.session, self._export_actor(), plan=live_plan)
                    require_plan_matches_approved(self.session, live_plan)
                    submitted_plan = getattr(self, "_preview_plan", None)
                    if submitted_plan is not None:
                        require_plan_matches_approved(self.session, submitted_plan)
                except WorkflowGateError:
                    self._clear_preview()
                    self.status.setText("")
                    return
            raw_worker = future.result()
            payload_site_params = (
                raw_worker.selected_site_params if isinstance(raw_worker, _GuideWorkerPayload) else None
            )
            result, qc_outcome, print_qc_outcome, extra_qc = self._unpack_extended_worker_results(raw_worker)
            # A geometry-only preview can omit the optional processing summary.
            # Publishing always rebuilds the guide and validates its own metadata.
            metadata = getattr(result, "metadata", None)
            if metadata is None and any(self._processing_flags()):
                raise GuidePipelineError("Thiếu thông tin xử lý máng xem thử.")
            chosen_sp = (
                payload_site_params
                if payload_site_params is not None
                else _site_params_from_metadata(metadata)
            )
            span_line = _format_footprint_span_line(chosen_sp)
            details = self._option_lines(metadata) if metadata is not None else []
            body = result.guide.body
            node = publish_mesh(body.vertices, body.faces, name=PREVIEW_LABEL, color_rgb=(1.0, 0.65, 0.15), opacity=0.7)
            self.preview_node = node
            node.SetAttribute("ImplantVN.Provenance", PREVIEW_LABEL)
            node.SetSaveWithScene(False)
            self._hide_step6_drafts_for_preview()
            self.last_preview = result
            self._preview_site_params = chosen_sp
            status_lines = [PREVIEW_LABEL, "Đã hiển thị máng xem thử trong cảnh 3D."]
            if span_line:
                status_lines.append(span_line)
            status_lines.extend(details)
            self.status.setText("\n".join(status_lines))
            focus_cb = getattr(self, "on_preview_published", None)
            if callable(focus_cb):
                try:
                    focus_cb(self.session.current_real_pose())
                except Exception as exc:  # noqa: BLE001 - camera focus failure must never drop guide preview
                    logging.getLogger(__name__).debug("GuideExportPanel: preview camera focus skipped (%s)", type(exc).__name__)
            self._apply_sleeve_fit_qc_outcome(qc_outcome, case_tag="guide_step7_preview")
            if print_qc_outcome is not None:
                self._apply_print_support_qc_outcome(print_qc_outcome, case_tag="guide_step7_preview_print")
            else:
                self._clear_print_support_qc(text=PRINT_SUPPORT_QC_SYNC_STATIC_NOTE)
            self._apply_extended_qc_outcomes(extra_qc, case_tag_prefix="guide_step7_preview")
            reveal_widget_in_scroll(
                getattr(self, "sleeve_fit_qc_status", None) or getattr(self, "status", None),
                guard=lambda: not getattr(self, "_disposed", False),
            )
        except Exception as exc:  # noqa: BLE001 - báo lỗi worker trên UI, không chuyển sang kết quả xuất
            from .chairside_panel import _sanitize_ui_status_text

            self._clear_preview()
            msg = (
                _format_step7_blocked_status(exc)
                if _is_ios_registration_error(exc)
                else _sanitize_ui_status_text(f"Không dựng được máng: {exc}")
            )
            self.status.setText(f"{PREVIEW_LABEL}\n{msg}")
        finally:
            self.refresh()
            if getattr(self, "on_change", None):
                self.on_change()

    def cancel_package(self) -> None:
        self._package_plan = None
        if getattr(self, "_package_job", None) is None:
            return
        self._package_timer.stop()
        future, package, *_ = self._package_job
        self._package_job = None
        future.cancel()
        future.add_done_callback(lambda _done: package.discard())
        self.status.setText("Đã hủy xuất gói.")

    def start_package(self, actor: str, *, require_preview: bool = True) -> None:
        import qt

        if (self._disposed or self._insertion_job or self._package_job
                or self._preview_future or getattr(self, "_suggestion_job", None)):
            return
        self._place.setPlaceModeEnabled(False)
        self.refresh()
        if not self._clinician_allowed():
            raise WorkflowGateError("Cần chế độ bác sĩ và đầu vào hợp lệ để xuất gói.")
        self._require_multi_sleeve_allowed()
        require_export(self.session, actor)
        if self._insertion_error:
            raise GuidePipelineError(f"BLOCKED · {self._insertion_error}")
        key = (self._revision, self._export_key())
        if not self._insertion_mode_allowed():
            raise GuidePipelineError("Đường viền thủ công cần xuất riêng trong Nâng cao.")
        if (
            require_preview
            and self.session.demo_mode
            and (self.last_preview is None or self._preview_inputs != self._preview_key())
        ):
            raise GuidePipelineError("Cần xem trước máng đúng vị trí hiện tại.")
        folder = (self.output_dir_provider() if self.output_dir_provider else
                  qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu gói nghiên cứu"))
        if not folder:
            return
        self._require_multi_sleeve_allowed()
        require_export(self.session, actor)
        if key != (self._revision, self._export_key()):
            raise GuidePipelineError("Đầu vào đã đổi khi chọn thư mục. Hãy kiểm tra lại.")
        plan = self._implant_plan()
        self._require_multi_sleeve_allowed(primary_plan=plan)
        require_plan_matches_approved(self.session, plan)
        pinned_sp = self._pinned_preview_site_params()
        mesh = tuple(a.copy() for a in self._registered_mesh())
        snapshot = self._snapshot(primary_plan=plan, for_export=True)
        package = Package(Path(folder), self._opt("spacing", 0.23), options=snapshot.guide_options)
        try:
            qc_preset_path = getattr(self, "_sleeve_fit_qc_preset_path", None)
            print_qc_preset_path = getattr(self, "_print_support_qc_preset_path", None)
            vendor_seq = self._verified_vendor_drill_sequence()
            future = self._executor.submit(
                self._run_package_with_extended_qc,
                snapshot,
                plan,
                mesh,
                package.folder,
                self._opt("undercut", 0.5),
                self._opt("eps", 0.05),
                package.spacing,
                publish=True,
                qc_preset_path=qc_preset_path,
                print_qc_preset_path=print_qc_preset_path,
                drilling_sequence=vendor_seq,
                export_pkg_preset_path=getattr(self, "_export_package_qc_preset_path", None),
                irrigation_preset_path=getattr(self, "_irrigation_stackup_qc_preset_path", None),
                sterilization_preset_path=getattr(self, "_sterilization_qc_preset_path", None),
                shrinkage_preset_path=getattr(self, "_shrinkage_qc_preset_path", None),
                pinned_site_params=pinned_sp,
            )
        except Exception:
            self._package_plan = None
            package.discard()
            raise
        self.step.reset()
        self._package_job = (future, package, key, actor)
        self._package_plan = plan
        self.status.setText("Đang dựng lại STL và kiểm tra gói…")
        self._package_timer.start()
        self.refresh()

    def _finish_package(self) -> None:
        job = self._package_job
        if job is None:
            self._package_plan = None
            return
        if not job[0].done():
            return
        future, package, key, actor = job
        submitted_plan = getattr(self, "_package_plan", None)
        self._package_timer.stop()

        def check() -> None:
            self._require_multi_sleeve_allowed(primary_plan=submitted_plan)
            require_export(self.session, actor)
            plan_to_check = submitted_plan
            if plan_to_check is None and approval_required(self.session):
                plan_to_check = self._implant_plan()
            require_plan_matches_approved(self.session, plan_to_check)
            if self._package_job is not job or key != (self._revision, self._export_key()):
                raise GuidePipelineError("Dữ liệu hoặc quyền đã đổi. Không công bố gói.")

        def render(folder: Path) -> Path:
            is_clinic = (
                bool(self.session.is_clinic_case())
                if callable(getattr(self.session, "is_clinic_case", None))
                else False
            )
            if self.session.demo_mode and not is_clinic:
                return self.session.export_draft_report(folder)
            seq_provider = getattr(self, "drilling_sequence_provider", None)
            if self.session.is_real_case() and callable(seq_provider):
                from ..logic.real_plan import export_real_report

                return export_real_report(
                    self.session,
                    folder,
                    actor,
                    drilling_sequence=seq_provider(),
                )
            return self.session.export_demo_report(folder, actor)

        try:
            raw_worker = future.result()
            payload_site_params = (
                raw_worker.selected_site_params if isinstance(raw_worker, _GuideWorkerPayload) else None
            )
            raw_result, qc_outcome, print_qc_outcome, extra_qc = self._unpack_extended_worker_results(raw_worker)
            self.last_result = package.publish(raw_result, render, check)
            chosen_sp = (
                payload_site_params
                if payload_site_params is not None
                else _site_params_from_metadata(getattr(self.last_result, "metadata", None))
            )
            span_line = _format_footprint_span_line(chosen_sp)
            lines = [f"Đã lưu STL nghiên cứu, metadata và PDF ({Path(package.destination).name})"]
            if span_line:
                lines.append(span_line)
            lines.extend(self._option_lines(self.last_result.metadata))
            self.status.setText("\n".join(lines))
            self._apply_sleeve_fit_qc_outcome(qc_outcome, case_tag="guide_step7_package")
            self._apply_print_support_qc_outcome(print_qc_outcome, case_tag="guide_step7_package_print")
            self._apply_extended_qc_outcomes(extra_qc, case_tag_prefix="guide_step7_package")
        except Exception as exc:
            from .chairside_panel import _sanitize_ui_status_text

            package.discard()
            self._clear_sleeve_fit_qc()
            self._clear_print_support_qc()
            self._clear_extended_qc()
            self.status.setText(_sanitize_ui_status_text(f"Không xuất được gói. {exc}"))
        finally:
            self._package_job = None
            self._package_plan = None
            self.refresh()
            if getattr(self, "on_change", None):
                self.on_change()

    def _on_export(self) -> None:
        import qt

        if (self._disposed or self._insertion_job or self._insertion_error
                or not self._clinician_allowed()
                or getattr(self, "_preview_future", None) is not None
                or getattr(self, "_package_job", None) or getattr(self, "_suggestion_job", None)):
            return
        self._place.setPlaceModeEnabled(False)
        try:
            bundle = self.session.demo_bundle
            if bundle is None:
                raise GuidePipelineError("Cần nạp ca để xác định hàm trên hay hàm dưới")
            actor = self._export_actor()
            self._require_multi_sleeve_allowed()
            require_export(self.session, actor)
            if self._insertion_mode_allowed():
                # Opus §C.2: route auto-mode export asynchronously through staging Package -> UI-thread check().
                if (
                    getattr(self, "_executor", None) is not None
                    and getattr(self, "_package_timer", None) is not None
                ):
                    self.start_package(actor, require_preview=False)
                    return
                self._reset()
                self.refresh()
                self.export_button.setEnabled(False)
                self._export_from_pose(bundle, actor=actor)
                return
            self._reset()
            self.refresh()
            self.export_button.setEnabled(False)
            if self._using_suggestion():
                raise GuidePipelineError("Đường nướu gắn với IOS đã ghép và vị trí trụ hiện tại. "
                                         "Bỏ chọn model, trục và cửa sổ thủ công.")
            opening = {1: "coronal", 2: "apical"}.get(self.opening_side.currentIndex)
            if opening is None:
                raise GuidePipelineError("Cần chọn phía mở hốc sleeve")
            plan = self._implant_plan()
            self._require_multi_sleeve_allowed(primary_plan=plan)
            require_plan_matches_approved(self.session, plan)
            channel = self._value("channel")
            sleeve = SleeveSpec(channel, self._value("outer"), self._value("height"), self._value("offset"))
            seat = SleeveSeatSpec(self._value("seat"), channel, opening, self._value("shoulder"))
            # Unit-axis tolerance and grid error bound are CAD numeric settings.
            settings = GuidePipelineSettings(
                jaw=bundle.pathway, max_undercut_fraction=self._value("undercut"),
                insertion_eps_mm=self._value("eps"), spacing_mm=self._value("spacing"),
                axis_unit_tol=1e-6, max_grid_bound_fraction=1.0,
            )
            direction = self._direction_override() or plan.axis_lps
            windows = ()
            if self.window.currentNode() is not None:
                a, b = points_from_markups_node(self.window.currentNode(), minimum=2)
                matrix = window_matrix((a + b) / 2.0, b - a, direction)
                windows = (WindowSpec(matrix, load_guide_preset().window_default_size()),)
            vertices, faces = mesh_from_model_node(self.ios.currentNode())
            rim_node = self.rim.currentNode()
            inputs = (self._revision, self._export_key())
            if getattr(self, "output_dir_provider", None) is not None:
                folder = self.output_dir_provider()
            else:
                folder = qt.QFileDialog.getExistingDirectory(self.widget, "Chọn thư mục lưu bản xuất")
            if not folder or inputs != (self._revision, self._export_key()):
                return
            self._require_multi_sleeve_allowed(primary_plan=plan)
            require_export(self.session, actor)
            require_plan_matches_approved(self.session, plan)
            require_plan_matches_approved(self.session, self._implant_plan())
            output_dir = Path(folder) / f"guide-research-{uuid4().hex[:12]}"
            result = self.step.export(
                vertices, faces, footprint_node=rim_node, sleeves=(SleeveInput(plan, sleeve, seat),),
                settings=settings, insertion_direction=direction, windows=windows, output_dir=output_dir,
                **self._options().postprocess(settings.spacing_mm, load_guide_preset(), direction_applied=True),
            )
            seconds = result.metadata["timings_s"]["total"]
            lines = [STATUS_TEXT, f"Đã xuất trong {seconds:.2f} giây"]
            lines.extend(self._clearance_lines(result.metadata))
            lines.extend(self._option_lines(result.metadata))
            crop = (result.metadata.get("ios_close") or {}).get("crop")
            if crop:
                lines.append(provenance_text(crop))      # A11-13: nguồn gốc crop IOS (ESTIMATED, cần bác sĩ xác nhận)
            lines.append(f"Tệp STL: {Path(result.stl_path).name}")
            self.status.setText("\n".join(lines))
            self._clear_sleeve_fit_qc(text=SLEEVE_QC_SYNC_STATIC_NOTE)
            self._clear_print_support_qc(text=PRINT_SUPPORT_QC_SYNC_STATIC_NOTE)
            self._clear_extended_qc(sync_note=True)
        except WorkflowGateError as exc:
            from .chairside_panel import _sanitize_ui_status_text

            self.status.setText(_sanitize_ui_status_text(f"BLOCKED — {exc}"))
            raise
        except (DecisionError, GuideError, MeshError, ValueError, OSError) as exc:
            from .chairside_panel import _sanitize_ui_status_text

            self.status.setText(_sanitize_ui_status_text(f"Xuất STL thất bại — {exc}"))
        finally:
            self.refresh()


def attach_guide_export_panel(
    layout: Any,
    session: Any,
    ios_provider: Any = None,
    pose_provider: Any = None,
    actor_provider: Any = None,
    drilling_sequence_provider: Any = None,
) -> GuideExportPanel:
    """Attach at Step 7 using `attach_guide_export_panel(layout, session)`."""
    panel = GuideExportPanel(
        session,
        ios_provider,
        pose_provider,
        actor_provider=actor_provider,
        drilling_sequence_provider=drilling_sequence_provider,
    )
    layout.addWidget(panel.widget)
    return panel
