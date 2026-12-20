"""A10-01: panel Qt "Chỉnh tay implant" cho Bước 7 (thuần trình bày; số đo/quyết định ở logic.implant_edit).

Spin box vị trí platform / đỉnh (tip) / nghiêng trục, đường kính, chiều dài, hàng catalog; nút Hoàn tác và
"Khôi phục đề xuất AI"; kết quả PASS/FAIL/UNKNOWN tiếng Việt kèm số đo. Tay kéo 3D/MPR do
``logic.implant_edit.SlicerImplantScene`` (vtkMRMLTransformNode) cung cấp.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import logging
import math
from threading import Event
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

_LOGGER = logging.getLogger(__name__)

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QGroupBox")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ivn.guide_pipeline import GuidePipelineError
from ivn.review import ReviewGraph as _REVIEW_GRAPH_CLS

from ..logic.workflow_gate import WorkflowGateError

from ..logic.implant_edit import (
    ESTIMATED_POSE_VI,
    FAIL,
    PASS,
    EditPose,
    PlacementEditError,
    PlacementEditor,
    SlicerImplantScene,
    autoplan_preview_key,
    build_editor_for_session,
    edit_context_for_session,
    prepare_autoplan,
)
from ..logic.primary_stability_loading_step import (
    PrimaryStabilityLoadingStepError,
    evaluate_draft_primary_stability_qc,
    format_primary_stability_qc_status,
    parse_clinician_stability_field,
)

_VERDICT_STYLE = {
    PASS: "background-color: #166534; color: #ffffff; font-weight: bold; padding: 6px 8px; margin-top: 2px; margin-bottom: 2px;",
    FAIL: "background-color: #7f1d1d; color: #fef2f2; border-left: 4px solid #f87171; padding: 6px 8px; border-radius: 3px; font-weight: 600;",
}
_DRAFT_PASS_STYLE = "background-color: #115e59; color: #f0fdfa; border-left: 4px solid #2dd4bf; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_UNKNOWN_STYLE = "background-color: #78350f; color: #fffbeb; border-left: 4px solid #f59e0b; padding: 6px 8px; border-radius: 3px; font-weight: 600;"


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


def _activate_ancestor_layouts(widget: Any) -> None:
    node = widget
    seen: set[int] = set()
    for _ in range(16):
        if node is None or id(node) in seen:
            break
        seen.add(id(node))
        if callable(getattr(node, "updateGeometry", None)):
            try:
                node.updateGeometry()
            except (RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("ImplantEditPanel: updateGeometry skipped (%s)", type(exc).__name__)
        lay_fn = getattr(node, "layout", None)
        lay = lay_fn() if callable(lay_fn) else None
        if lay is not None and callable(getattr(lay, "activate", None)):
            try:
                lay.activate()
            except (RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("ImplantEditPanel: layout.activate skipped (%s)", type(exc).__name__)
        parent_fn = getattr(node, "parentWidget", None)
        node = parent_fn() if callable(parent_fn) else None


def _reveal_in_ancestor_scroll_areas(
    qt_mod: Any,
    target: Any,
    *,
    extra_bottom_px: int = 12,
    guard: Optional[Callable[[], bool]] = None,
) -> None:
    if target is None or qt_mod is None:
        return

    def _reveal() -> None:
        if guard is not None and not guard():
            return
        if not _qt_is_visible(target):
            return
        _activate_ancestor_layouts(target)
        scroll_areas: List[Any] = []
        parent_fn = getattr(target, "parentWidget", None)
        node = parent_fn() if callable(parent_fn) else None
        seen: set[int] = set()
        for _ in range(64):
            if node is None or id(node) in seen:
                break
            seen.add(id(node))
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
                    _LOGGER.debug("ImplantEditPanel: inner layout.activate skipped (%s)", type(exc).__name__)
            try:
                scroller.ensureWidgetVisible(target, 0, extra_bottom_px)
            except TypeError:
                scroller.ensureWidgetVisible(target)
            map_fn = getattr(target, "mapTo", None)
            vbar_fn = getattr(scroller, "verticalScrollBar", None)
            vbar = vbar_fn() if callable(vbar_fn) else None
            if inner_w is not None and qpoint_cls is not None and callable(map_fn) and vbar is not None:
                try:
                    pos = map_fn(inner_w, qpoint_cls(0, 0))
                    tgt_h = max(
                        _qt_int_prop(target, "height", -1),
                        _qt_int_prop(target, "minimumHeight", 0),
                    )
                    vp_fn = getattr(scroller, "viewport", None)
                    vp = vp_fn() if callable(vp_fn) else None
                    vp_h = _qt_int_prop(vp, "height", 0) if vp is not None else 0
                    if pos is not None and tgt_h >= 0 and vp_h > 0 and callable(getattr(vbar, "setValue", None)):
                        top_y = _qt_int_prop(pos, "y", 0)
                        bottom_y = top_y + tgt_h + extra_bottom_px
                        cur_v = _qt_int_prop(vbar, "value", 0)
                        if tgt_h + 2 * extra_bottom_px > vp_h:
                            want_v = max(0, top_y - extra_bottom_px)
                        else:
                            want_v = cur_v
                            if bottom_y - vp_h > want_v:
                                want_v = bottom_y - vp_h
                            if top_y - extra_bottom_px < want_v:
                                want_v = max(0, top_y - extra_bottom_px)
                        lo_v = _qt_int_prop(vbar, "minimum", 0)
                        hi_v = _qt_int_prop(vbar, "maximum", want_v)
                        if hi_v >= lo_v:
                            want_v = max(lo_v, min(want_v, hi_v))
                        vbar.setValue(want_v)
                except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ImplantEditPanel: scroll reveal skipped (%s)", type(exc).__name__)

    _reveal()
    qtimer = getattr(qt_mod, "QTimer", None)
    single_shot = getattr(qtimer, "singleShot", None) if qtimer is not None else None
    if callable(single_shot):
        single_shot(0, _reveal)
_COORD_RANGE = 5000.0
_DEMO_PREVIEW_BLOCK_VI = (
    "Chế độ Trải nghiệm chỉ cho phép xem thử vị trí nháp, không lưu vào hồ sơ duyệt."
)
_OFF_BONE_WARNING_VI = (
    "Cảnh báo: trục implant nằm ngoài vùng xương phân đoạn — bác sĩ cần chỉnh vào lõi sống hàm"
)
_BONE_ENVELOPE_MIN_OCCUPANCY = 0.35


def _check_pose_bone_envelope(session: Any, pose: Any) -> Optional[str]:
    """Read-only UX indicator: warn when <35% of the implant centerline sits in segmented jaw bone.

    Never mutates ReviewGraph, session state, or clinical gates. Returns None when jaw bone mask
    or affine metadata is unavailable or when occupancy meets the threshold.
    """
    if session is None or pose is None:
        return None
    bundle = getattr(session, "demo_bundle", None)
    if bundle is None:
        return None
    pathway = getattr(bundle, "pathway", None)
    mask_key = "mandible" if pathway == "mandible" else ("maxilla_skull" if pathway == "maxilla" else None)
    if mask_key is None:
        return None
    masks = getattr(bundle, "masks", None)
    if not isinstance(masks, dict):
        return None
    raw_mask = masks.get(mask_key)
    raw_aff = getattr(bundle, "volume_affine_lps", None)
    if raw_mask is None or raw_aff is None:
        return None
    try:
        mask = np.asarray(raw_mask)
        aff = np.asarray(raw_aff, dtype=np.float64)
        plat = np.asarray(pose.platform_lps, dtype=np.float64).reshape(3)
        axis = np.asarray(pose.axis_lps, dtype=np.float64).reshape(3)
        length_mm = float(pose.length_mm)
    except (AttributeError, TypeError, ValueError):
        return None
    if mask.ndim != 3 or mask.size == 0 or aff.shape != (4, 4) or not np.all(np.isfinite(aff)):
        return None
    if not (np.all(np.isfinite(plat)) and np.all(np.isfinite(axis)) and math.isfinite(length_mm) and length_mm > 0.0):
        return None
    axis_norm = float(np.linalg.norm(axis))
    if not math.isfinite(axis_norm) or axis_norm <= 1e-9:
        return None
    axis = axis / axis_norm
    try:
        inv_lin = np.linalg.inv(aff[:3, :3])
    except np.linalg.LinAlgError:
        return None
    trans = aff[:3, 3]
    nk, nj, ni = mask.shape
    t_samples = np.linspace(0.0, length_mm, 11)
    pts_lps = plat + t_samples[:, None] * axis
    ijk = np.rint((pts_lps - trans) @ inv_lin.T).astype(np.int64)
    in_bounds = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < ni)
        & (ijk[:, 1] >= 0) & (ijk[:, 1] < nj)
        & (ijk[:, 2] >= 0) & (ijk[:, 2] < nk)
    )
    hits = np.zeros(len(t_samples), dtype=bool)
    if np.any(in_bounds):
        hits[in_bounds] = np.asarray(
            mask[ijk[in_bounds, 2], ijk[in_bounds, 1], ijk[in_bounds, 0]], dtype=bool
        )
    if float(np.mean(hits)) < _BONE_ENVELOPE_MIN_OCCUPANCY:
        return _OFF_BONE_WARNING_VI
    return None


def _humanize_primary_stability_text(text: str) -> str:
    """Replace internal preset/mode tokens with clinician-facing Vietnamese wording."""
    return (
        str(text or "")
        .replace(" (single_unsplinted)", "")
        .replace("single_unsplinted", "một trụ đơn lẻ không nẹp")
        .replace("ivn_estimated_no_bsr_formula", "ngưỡng ước tính nội bộ")
        .replace("bsr_observed", "ngưỡng tham khảo kỹ thuật")
        .replace("draft_ai", "bản nháp chưa duyệt")
    )


def bundle_drafts_token(bundle: Any) -> Optional[Tuple[int, str, str]]:
    """Stable per-loaded-case token binding ``session.multi_implant_drafts`` to one bundle."""
    if bundle is None:
        return None
    return (
        id(bundle),
        str(getattr(bundle, "case_id", "") or ""),
        str(getattr(bundle, "case_key", "") or ""),
    )


def set_mpr_projection_visible(scene: Any, visible: bool) -> None:
    """Toggle 2D MPR slice intersection on a model scene, preferring non-deprecated SetVisibility2D."""
    model = getattr(scene, "model_node", None)
    if model is None or not hasattr(model, "GetDisplayNode"):
        return
    disp = model.GetDisplayNode()
    if disp is None:
        return
    if hasattr(disp, "SetVisibility2D"):
        disp.SetVisibility2D(bool(visible))
    elif hasattr(disp, "SetSliceIntersectionVisibility"):
        disp.SetSliceIntersectionVisibility(bool(visible))
    if visible and hasattr(disp, "SetSliceIntersectionThickness"):
        disp.SetSliceIntersectionThickness(2)


def tune_mpr_interaction_ring(scene: Any, *, show_slice_ring: bool = False) -> None:
    """Hide or slim Slicer's oversized 2D transform interaction ring on MPR slices.

    Preserves 3D drag/rotate handles and the 2px cyan implant cylinder cross-section
    from ``set_mpr_projection_visible``.
    """
    tf = getattr(scene, "transform_node", None)
    get_disp = getattr(tf, "GetDisplayNode", None) if tf is not None else None
    if not callable(get_disp):
        return
    disp = get_disp()
    if disp is None:
        return
    if hasattr(disp, "SetEditorSliceIntersectionVisibility") and callable(
        disp.SetEditorSliceIntersectionVisibility
    ):
        disp.SetEditorSliceIntersectionVisibility(bool(show_slice_ring))
    if show_slice_ring and hasattr(disp, "SetLineWidth") and callable(disp.SetLineWidth):
        disp.SetLineWidth(1)
    if hasattr(disp, "SetEditorScalingSliceEnabled") and callable(disp.SetEditorScalingSliceEnabled):
        disp.SetEditorScalingSliceEnabled(False)


class ImplantEditPanel:
    """Widget chỉnh tay implant; tạo editor khi ca đang nạp đủ điều kiện hiển thị."""

    last_primary_stability_qc: Any = None
    last_primary_stability_diagnostics: Any = None
    primary_stability_qc_error: Optional[str] = None
    _primary_stability_qc_preset_path: Any = None
    _primary_stability_pose_key: Any = None
    stability_box: Any = None
    torque_edit: Any = None
    isq_edit: Any = None
    parafunction_check: Any = None
    major_graft_check: Any = None
    stability_btn: Any = None
    primary_stability_label: Any = None
    info_label: Any = None
    report_text: Any = None
    history_label: Any = None
    history_text: Any = None
    _seed_ref: Any = None
    _preview_mode_ref: Optional[bool] = None
    _demo_step_return_rebind: bool = False

    @staticmethod
    def _sanitize_clinician_error(msg: Any) -> str:
        text = str(msg or "")
        low = text.lower()
        if "reviewgraph" in low or "chế độ trải nghiệm (demo) không được thay đổi" in low:
            return _DEMO_PREVIEW_BLOCK_VI
        return text

    @classmethod
    def _format_blocked_status(cls, exc: Any) -> str:
        raw = str(exc or "").strip()
        low = raw.lower()
        if (
            "không có đỉnh ios quanh" in low
            or "chưa có model ios đã ghép cbct" in low
            or "cần kiểm tra lại lưới và phép ghép ios" in low
            or "ghép ios–cbct ở bước 4" in low
        ):
            return cls._sanitize_clinician_error(f"BLOCKED · Cần ghép IOS–CBCT ở Bước 4 ({raw})")
        return "BLOCKED: " + cls._sanitize_clinician_error(raw)

    @staticmethod
    def _enable_mpr_projection(scene: Any, visible: bool) -> None:
        set_mpr_projection_visible(scene, visible)

    def _clear_stale_session_drafts_for_bundle(self, bundle: Any) -> None:
        """Clear ``session.multi_implant_drafts`` whenever the active bundle changes (prevents cross-case leak)."""
        session = getattr(self, "session", None)
        if session is None:
            return
        cur_owner = getattr(session, "_multi_implant_drafts_bundle", None)
        cur_tok = getattr(session, "_multi_implant_drafts_token", None)
        new_tok = bundle_drafts_token(bundle)
        prev_ref = getattr(self, "_bundle_ref", None)
        bundle_changed = (prev_ref is not None and bundle is not prev_ref) or (
            cur_owner is not None and cur_owner is not bundle
        ) or (cur_tok is not None and cur_tok != new_tok)
        if bundle_changed or bundle is None:
            if hasattr(session, "multi_implant_drafts") or cur_owner is not None or cur_tok is not None:
                session.multi_implant_drafts = ()
            session._multi_implant_drafts_bundle = bundle
            session._multi_implant_drafts_token = new_tok

    def __init__(self, session: Any, actor_provider: Callable[[], str], shell_refresh: Callable[[], None],
                 on_commit: Optional[Callable[[Any], None]] = None,
                 *, primary_stability_qc_preset_path: Any = None) -> None:
        self.session = session
        self._on_commit = on_commit
        self._actor_provider = actor_provider
        self._shell_refresh = shell_refresh
        self.on_pending_changed: Optional[Callable[[bool], None]] = None
        self._bundle_ref: Any = None
        self._seed_ref: Any = None
        self._preview_mode_ref: Optional[bool] = None
        self._demo_step_return_rebind: bool = False
        self._error = ""
        self._syncing = False
        self.widget: Any = None
        self.editor: Optional[PlacementEditor] = None
        self.platform_spins: List[Any] = []
        self.tip_spins: List[Any] = []
        self.theta_spin: Any = None
        self.phi_spin: Any = None
        self.diameter_spin: Any = None
        self.length_spin: Any = None
        self.catalog_combo: Any = None
        self.undo_btn: Any = None
        self.restore_btn: Any = None
        self.autoplan_btn: Any = None
        self.autoplan_label: Any = None
        self._autoplan_key = None
        self._autoplan_future = None
        self._autoplan_cancel = Event()
        self.handles_check: Any = None
        self.verdict_label: Any = None
        self.info_label: Any = None
        self.report_text: Any = None
        self.history_text: Any = None
        self._edit_widgets: List[Any] = []
        self.multi_box = None
        self.multi_panel = None
        self.last_primary_stability_qc = None
        self.last_primary_stability_diagnostics = None
        self.primary_stability_qc_error = None
        self._primary_stability_qc_preset_path = primary_stability_qc_preset_path
        self._primary_stability_pose_key = None
        self.stability_box = None
        self.torque_edit = None
        self.isq_edit = None
        self.parafunction_check = None
        self.major_graft_check = None
        self.stability_btn = None
        self.primary_stability_label = None
        if _HAS_QT:
            self._build()

    # --- dựng UI ---------------------------------------------------------
    def _spin(self, lo: float, hi: float, step: float, decimals: int = 3, suffix: str = " mm") -> Any:
        sp = qt.QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setSuffix(suffix)
        sp.setMaximumWidth(115)
        sp.setKeyboardTracking(False)
        self._edit_widgets.append(sp)
        return sp

    def _build(self) -> None:
        box = qt.QGroupBox("Chỉnh tay implant")
        lay = qt.QVBoxLayout(box)
        self.info_label = qt.QLabel("")
        self.info_label.setWordWrap(True)
        lay.addWidget(self.info_label)

        self.handles_check = qt.QCheckBox("Hiện tay kéo/xoay 3D (MPR hiện mặt cắt)")
        if callable(getattr(self.handles_check, "setToolTip", None)):
            self.handles_check.setToolTip(
                "Hiện tay kéo/xoay trong khung 3D; ẩn vòng trắng lớn trên MPR để giữ rõ lát cắt xương và ống thần kinh."
            )
        self.handles_check.setChecked(True)
        self.handles_check.toggled.connect(self._on_handles_toggled)
        lay.addWidget(self.handles_check)

        grid = qt.QGridLayout()
        grid.addWidget(qt.QLabel("Nền implant LPS (X / Y / Z)"), 0, 0, 1, 3)
        grid.addWidget(qt.QLabel("Chóp implant LPS (X / Y / Z)"), 2, 0, 1, 3)
        for i in range(3):
            grid.setColumnStretch(i, 1)
            sp = self._spin(-_COORD_RANGE, _COORD_RANGE, 0.1)
            sp.valueChanged.connect(lambda _v, self=self: self._on_platform())
            self.platform_spins.append(sp)
            grid.addWidget(sp, 1, i)
            tp = self._spin(-_COORD_RANGE, _COORD_RANGE, 0.1)
            tp.valueChanged.connect(lambda _v, self=self: self._on_tip())
            self.tip_spins.append(tp)
            grid.addWidget(tp, 3, i)
        self.theta_spin = self._spin(0.0, 180.0, 0.5, 2, " °")
        self.phi_spin = self._spin(-180.0, 180.0, 1.0, 1, " °")
        self.theta_spin.valueChanged.connect(lambda _v: self._on_tilt())
        self.phi_spin.valueChanged.connect(lambda _v: self._on_tilt())
        grid.addWidget(qt.QLabel("Góc nghiêng / hướng (so với vị trí ban đầu)"), 4, 0, 1, 3)
        grid.addWidget(self.theta_spin, 5, 0)
        grid.addWidget(self.phi_spin, 5, 1)
        lay.addLayout(grid)
        # This group moves as a unit between S7 and the compact view.
        self.size_box = qt.QGroupBox("Cỡ trụ")
        sizes = qt.QVBoxLayout(self.size_box)
        self.size_home = lay
        size_row = qt.QHBoxLayout()
        self.diameter_spin = self._spin(0.1, 100.0, 0.1)
        self.length_spin = self._spin(0.1, 100.0, 0.5)
        self.diameter_spin.valueChanged.connect(lambda _v: self._on_size())
        self.length_spin.valueChanged.connect(lambda _v: self._on_size())
        for spin in (self.diameter_spin, self.length_spin):
            size_row.addWidget(spin)
        sizes.addWidget(qt.QLabel("Đường kính / chiều dài"))
        sizes.addLayout(size_row)
        self.catalog_combo = qt.QComboBox()
        self.catalog_combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.catalog_combo.setMinimumContentsLength(22)
        self.catalog_combo.currentIndexChanged.connect(self._on_catalog)
        self._edit_widgets.append(self.catalog_combo)
        self.catalog_title = qt.QLabel("Chọn hàng catalog")
        sizes.addWidget(self.catalog_title)
        sizes.addWidget(self.catalog_combo)
        lay.addWidget(self.size_box)

        row = qt.QHBoxLayout()
        self.undo_btn = qt.QPushButton("Hoàn tác chỉnh sửa")
        self.restore_btn = qt.QPushButton("Khôi phục đề xuất AI")
        self.undo_btn.clicked.connect(lambda _c=False: self._on_undo())
        self.restore_btn.clicked.connect(lambda _c=False: self._on_restore())
        row.addWidget(self.undo_btn)
        row.addWidget(self.restore_btn)
        lay.addLayout(row)

        self.autoplan_btn = qt.QPushButton("Xem gợi ý VNS (ESTIMATED)")
        self.autoplan_btn.clicked.connect(lambda _c=False: self._on_autoplan())
        self.autoplan_label = qt.QLabel("")
        self.autoplan_label.setWordWrap(True)
        self.autoplan_label.setTextFormat(qt.Qt.PlainText)
        for control in (self.autoplan_btn, self.autoplan_label):
            control.hide()
            sizes.addWidget(control)
        self._autoplan_timer = qt.QTimer(box)
        self._autoplan_timer.setInterval(75)
        self._autoplan_timer.timeout.connect(self._finish_autoplan)

        self.verdict_label = qt.QLabel("")
        self.verdict_label.setWordWrap(True)
        lay.addWidget(self.verdict_label)
        self.report_text = qt.QPlainTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(150)
        lay.addWidget(self.report_text)
        self.history_label = qt.QLabel("Lịch sử chỉnh tay (phiên bản):")
        lay.addWidget(self.history_label)
        self.history_text = qt.QPlainTextEdit()
        self.history_text.setReadOnly(True)
        self.history_text.setMaximumHeight(80)
        lay.addWidget(self.history_text)

        if hasattr(qt, "QLineEdit"):
            self.stability_box = qt.QGroupBox("QC độ ổn định sơ khởi và tải lực tức thì · NHÁP")
            stab_lay = qt.QVBoxLayout(self.stability_box)
            stab_note = qt.QLabel(
                "CBCT không đo được lực siết và ISQ; không suy luận cơ học từ ảnh. "
                "Chỉ nhập số đo cơ học trong mổ nếu đã đo:"
            )
            stab_note.setWordWrap(True)
            stab_note.setTextFormat(qt.Qt.PlainText)
            stab_lay.addWidget(stab_note)
            stab_grid = qt.QGridLayout()
            stab_grid.addWidget(qt.QLabel("Lực siết trong mổ (Ncm):"), 0, 0)
            self.torque_edit = qt.QLineEdit()
            self.torque_edit.setPlaceholderText("Để trống nếu chưa đo; ví dụ 35 hoặc 38,5")
            self.torque_edit.textChanged.connect(lambda _t="": self._on_stability_input_changed())
            stab_grid.addWidget(self.torque_edit, 0, 1)
            stab_grid.addWidget(qt.QLabel("Chỉ số RFA ISQ (1-100):"), 1, 0)
            self.isq_edit = qt.QLineEdit()
            self.isq_edit.setPlaceholderText("Để trống nếu chưa đo; ví dụ 72")
            self.isq_edit.textChanged.connect(lambda _t="": self._on_stability_input_changed())
            stab_grid.addWidget(self.isq_edit, 1, 1)
            stab_lay.addLayout(stab_grid)
            self.parafunction_check = qt.QCheckBox("Có cận chức năng chưa kiểm soát (nghiến răng)")
            self.parafunction_check.setChecked(False)
            self.parafunction_check.toggled.connect(lambda _c=False: self._on_stability_input_changed())
            stab_lay.addWidget(self.parafunction_check)
            self.major_graft_check = qt.QCheckBox("Cần ghép xương lớn đồng thời")
            self.major_graft_check.setChecked(False)
            self.major_graft_check.toggled.connect(lambda _c=False: self._on_stability_input_changed())
            stab_lay.addWidget(self.major_graft_check)
            self.stability_btn = qt.QPushButton("Đánh giá QC ổn định sơ khởi và tải lực")
            self.stability_btn.clicked.connect(lambda _c=False: self._on_evaluate_primary_stability())
            stab_lay.addWidget(self.stability_btn)
            self.primary_stability_label = qt.QLabel("")
            self.primary_stability_label.setWordWrap(True)
            self.primary_stability_label.setTextFormat(qt.Qt.PlainText)
            qt_ns = getattr(qt, "Qt", None)
            if qt_ns is not None and callable(getattr(self.primary_stability_label, "setAlignment", None)):
                align_left = getattr(qt_ns, "AlignLeft", None)
                align_top = getattr(qt_ns, "AlignTop", None)
                if align_left is not None and align_top is not None:
                    self.primary_stability_label.setAlignment(int(align_left) | int(align_top))
            sp_cls = getattr(qt, "QSizePolicy", None)
            if sp_cls is not None:
                h_pol = getattr(sp_cls, "Preferred", None)
                v_pol = getattr(sp_cls, "Minimum", None)
                if h_pol is not None and v_pol is not None and callable(
                    getattr(self.primary_stability_label, "setSizePolicy", None)
                ):
                    self.primary_stability_label.setSizePolicy(h_pol, v_pol)
                box_v = getattr(sp_cls, "Minimum", v_pol)
                if h_pol is not None and box_v is not None and callable(
                    getattr(self.stability_box, "setSizePolicy", None)
                ):
                    self.stability_box.setSizePolicy(h_pol, box_v)
            stab_lay.addWidget(self.primary_stability_label)
            self.stability_box.setEnabled(False)
            lay.addWidget(self.stability_box)

        if self._has_slicer():
            import ctk

            multi_box = self.multi_box = ctk.ctkCollapsibleButton()
            multi_box.text = "Đa-Implant && All-on-X"
            multi_box.collapsed = True
            self.multi_layout = qt.QVBoxLayout(multi_box)
            multi_box.toggled.connect(self._refresh_multi)
            lay.addWidget(multi_box)
        self.widget = box

    def _drop_multi(self):
        panel = getattr(self, "multi_panel", None)
        box = getattr(self, "multi_box", None)
        # Collapsing the drawer can synchronously trigger _refresh_multi.
        self.multi_panel = None
        if (box is not None and hasattr(box, "collapsed") and not box.collapsed
                and not getattr(self, "_dropping_multi", False)):
            self._dropping_multi = True
            try:
                box.collapsed = True
            finally:
                self._dropping_multi = False
        if panel is not None:
            layout = getattr(self, "multi_layout", None)
            if layout is not None:
                layout.removeWidget(panel.widget)
            panel.dispose()

    _close_multi = _drop_multi

    def _multi_case_alive(self, panel: Any) -> bool:
        if panel is None or getattr(panel, "_disposed", False):
            return False
        session = getattr(self, "session", None)
        bundle = getattr(session, "demo_bundle", None)
        gate = getattr(session, "gate", None)
        layers = getattr(session, "layers", None)
        return (
            bundle is not None
            and getattr(panel, "bundle", None) is bundle
            and getattr(panel, "mode", None) == getattr(session, "workflow_mode", None)
            and getattr(getattr(panel, "editor", None), "gate", None) is gate
            and getattr(gate, "is_intake_blocked", None) is False
            and getattr(layers, "mode", None) == "clinician"
        )

    def _refresh_multi(self, *_):
        box = getattr(self, "multi_box", None)
        if box is None:
            return
        self._clear_stale_session_drafts_for_bundle(getattr(self.session, "demo_bundle", None))
        panel = getattr(self, "multi_panel", None)
        session = self.session
        gate = getattr(session, "gate", None)
        intake_ok = getattr(gate, "is_intake_blocked", None) is False
        allowed = (
            self.editor is not None
            and getattr(session, "current_step", None) == 7
            and self._handles_allowed(self.editor)
            and intake_ok
        )
        box.setEnabled(allowed)
        case_alive = self._multi_case_alive(panel)
        if not allowed:
            if panel is not None:
                if case_alive and getattr(session, "current_step", None) != 7:
                    panel.show_drafts(False)
                else:
                    self._close_multi()
            return
        if panel is not None:
            if not case_alive or getattr(panel, "editor", None) is not self.editor or not panel.same_context():
                self._close_multi()
                panel = None
        if box.collapsed:
            if panel is not None:
                panel.show_drafts(False)
            return
        if panel is None:
            from .multi_implant_panel import MultiImplantPanel

            panel = self.multi_panel = MultiImplantPanel(self)
            self.multi_layout.addWidget(panel.widget)
        elif panel.primary_pose != self.editor.current_pose:
            panel.primary_pose = self.editor.current_pose
            panel.invalidate()
        panel.show_drafts(True)

    def open_multi(self) -> bool:
        """Expand the Step 7 multi-implant drawer and activate MultiImplantPanel; False when gated."""
        self._ensure_editor()
        box = getattr(self, "multi_box", None)
        if box is None:
            return False
        session = self.session
        gate = getattr(session, "gate", None)
        allowed = (
            self.editor is not None
            and getattr(session, "current_step", None) == 7
            and self._handles_allowed(self.editor)
            and getattr(gate, "is_intake_blocked", None) is False
        )
        if not allowed:
            self._refresh_multi()
            return False
        if hasattr(box, "collapsed") and box.collapsed:
            box.collapsed = False
        self._refresh_multi()
        panel = getattr(self, "multi_panel", None)
        return panel is not None and bool(panel.active())

    def restore_multi_implant_drafts(self, rows: Any) -> None:
        """Restore saved multi-implant draft rows with observer suppression (for .ivnsess.json reopen)."""
        from ..logic import multi_implant_step as multi

        normalized = []
        seen_fdi = set()
        bundle = getattr(self.session, "demo_bundle", None)
        arch_fdis = set(multi.arch(bundle.pathway)) if bundle is not None and getattr(bundle, "pathway", None) in ("mandible", "maxilla") else None
        for entry in tuple(rows or ()):
            if hasattr(entry, "fdi") and hasattr(entry, "pose"):
                fdi, pose, kit_ref, sleeve_ref = entry.fdi, entry.pose, entry.kit_ref, entry.sleeve_ref
            elif isinstance(entry, (tuple, list)) and len(entry) == 4:
                fdi, pose, kit_ref, sleeve_ref = entry
            else:
                raise ValueError("Dòng đa-implant lưu phiên không đúng định dạng (fdi, pose, kit_ref, sleeve_ref)")
            if isinstance(fdi, bool) or not isinstance(fdi, int):
                raise ValueError("Mã FDI đa-implant phải là số nguyên")
            if fdi in seen_fdi:
                raise ValueError("Trùng mã FDI trong danh sách đa-implant")
            if arch_fdis is not None and fdi not in arch_fdis:
                raise ValueError(f"R{fdi} không thuộc hàm của ca đang mở")
            seen_fdi.add(fdi)
            if isinstance(pose, EditPose):
                pose_obj = pose
            elif all(hasattr(pose, attr) for attr in ("platform_lps", "axis_lps", "diameter_mm", "length_mm")):
                pose_obj = EditPose.from_pose(pose)
            else:
                raise ValueError("Pose đa-implant phải là EditPose hợp lệ")
            normalized.append((int(fdi), pose_obj, str(kit_ref or ""), str(sleeve_ref or "")))
        if len(normalized) > multi.MAX_MULTI_SITES:
            raise ValueError(f"Tối đa {multi.MAX_MULTI_SITES} trụ đa-implant")
        drafts_tuple = tuple(normalized)
        self.session.multi_implant_drafts = drafts_tuple
        self.session._multi_implant_drafts_bundle = bundle
        self.session._multi_implant_drafts_token = bundle_drafts_token(bundle)
        panel = getattr(self, "multi_panel", None)
        if panel is not None and not getattr(panel, "_disposed", False) and hasattr(panel, "restore_drafts"):
            panel.restore_drafts(drafts_tuple)

    # --- editor ---------------------------------------------------------
    def _build_demo_preview_editor(
        self,
        scene_factory: Optional[Callable[[Any, Any, EditPose], Any]],
        timer_factory: Optional[Callable[[], Any]],
    ) -> PlacementEditor:
        """Build a non-mutating preview_only PlacementEditor in Demo mode even when L8 seed exists."""
        initial_pose = EditPose.from_pose(self.session.real_seed)
        ctx = edit_context_for_session(self.session, preview_only=True)
        scene = None
        refs = getattr(self.session, "demo_scene", None)
        if scene_factory is not None and refs is not None and getattr(refs, "volume_node", None) is not None:
            scene = scene_factory(None, None, initial_pose)

        def _can_edit_step(idx: int) -> bool:
            if getattr(getattr(self.session, "layers", None), "mode", "clinician") != "clinician":
                return False
            gate = getattr(self.session, "gate", None)
            if gate is not None and getattr(gate, "is_intake_blocked", False) is True:
                return False
            return bool(self.session.step_available(idx))

        return PlacementEditor(
            ctx,
            self.session.gate,
            initial_pose,
            actor_provider=self._actor_provider,
            step_available=_can_edit_step,
            scene=scene,
            timer_factory=timer_factory,
            on_change=self._on_editor_change,
            on_commit=self._on_commit,
            preview_only=True,
            initial_pose_is_ai=False,
        )

    def _ensure_editor(self) -> Optional[PlacementEditor]:
        bundle = self.session.demo_bundle
        self._clear_stale_session_drafts_for_bundle(bundle)
        real = self.session.is_real_case()
        demo_mode = bool(getattr(self.session, "demo_mode", False))
        preview = real and (self.session.real_seed is None or demo_mode)
        if bundle is None or (real and not self.session.step_available(7)) or (
            preview and (not demo_mode or self.session.current_step != 7
                         or self.session.layers.mode != "clinician")
        ):
            keep_multi = (
                bundle is not None
                and bundle is getattr(self, "_bundle_ref", None)
                and preview
                and demo_mode
                and self.session.current_step != 7
                and getattr(getattr(self.session, "layers", None), "mode", None) == "clinician"
                and self.session.step_available(7)
                and getattr(self, "_seed_ref", None) is getattr(self.session, "real_seed", None)
                and self._multi_case_alive(getattr(self, "multi_panel", None))
            )
            self._demo_step_return_rebind = bool(keep_multi)
            self._drop_editor(keep_multi=keep_multi)
            self._error = ""
            return None
        if (
            self.editor is not None
            and bundle is self._bundle_ref
            and getattr(self, "_seed_ref", None) is getattr(self.session, "real_seed", None)
            and getattr(self, "_preview_mode_ref", None) == preview
        ):
            if (preview and self.editor.preview_only) or self.session.plan_edit is self.editor:
                return self.editor
        # P2-1: Only allow rebinding on Demo preview step-return (same bundle, same seed, preview_only).
        # Audit plan_edit rebuilds, L8 re-seeds, and mode/bundle changes dispose multi_panel cleanly.
        demo_step_return = (
            bool(getattr(self, "_demo_step_return_rebind", False))
            and preview
            and demo_mode
            and bundle is getattr(self, "_bundle_ref", None)
            and getattr(self.session, "real_seed", None) is getattr(self, "_seed_ref", None)
            and getattr(self, "_preview_mode_ref", None) is True
            and self._multi_case_alive(getattr(self, "multi_panel", None))
        )
        self._demo_step_return_rebind = False
        self._drop_editor(keep_multi=demo_step_return)
        self.session.drop_plan_edit()
        self._bundle_ref = bundle
        self._seed_ref = getattr(self.session, "real_seed", None)
        self._preview_mode_ref = preview
        scene_factory = (lambda model, axis, pose: SlicerImplantScene(model, axis, pose)) if self._has_slicer() else None
        timer_factory = (lambda: qt.QTimer()) if _HAS_QT else None
        try:
            if preview and self.session.real_seed is not None:
                self.editor = self._build_demo_preview_editor(scene_factory, timer_factory)
            else:
                self.editor = build_editor_for_session(
                    self.session,
                    scene_factory=scene_factory,
                    timer_factory=timer_factory,
                    actor_provider=self._actor_provider,
                    on_change=self._on_editor_change,
                    on_commit=self._on_commit,
                )
        except Exception as exc:  # noqa: BLE001 — fail closed: không có chỉnh tay, báo lý do
            self.editor = None
            self._close_multi()
            self._error = self._sanitize_clinician_error(exc)
            return None
        self._error = ""
        if self.editor.scene is not None:
            self._enable_mpr_projection(self.editor.scene, True)
            tune_mpr_interaction_ring(self.editor.scene, show_slice_ring=False)
        if self.editor.preview_only:
            # Keep demo edits out of plan_edit (review, ledger and session history).
            saved = self.session.draft_implant_pose
            if saved is not None:
                self.editor.restore_pose(saved)
            self.session.draft_implant_pose = self.editor.current_pose
            if demo_step_return:
                panel = getattr(self, "multi_panel", None)
                if panel is not None and hasattr(panel, "rebind_editor"):
                    panel.rebind_editor(self.editor)
        else:
            self.session.plan_edit = self.editor
        if self.catalog_combo is not None:
            self._fill_catalog()
        return self.editor

    def _drop_editor(self, *, keep_multi: bool = False) -> None:
        if keep_multi:
            panel = getattr(self, "multi_panel", None)
            if panel is not None:
                panel.show_drafts(False)
        else:
            self._close_multi()
        self._clear_autoplan()
        self._clear_primary_stability_qc()
        self._primary_stability_pose_key = None
        box = getattr(self, "stability_box", None)
        if box is not None:
            box.setEnabled(False)
        editor, self.editor = self.editor, None
        if editor is None:
            return
        if self.session.plan_edit is editor:
            self.session.drop_plan_edit()
        elif editor.preview_only:
            editor.dispose()

    def ensure_editor(self) -> Optional[PlacementEditor]:
        """Dựng (lười) editor cho ca đang nạp; dùng khi mở phiên/undo cần áp pose lên editor."""
        if self.session.is_real_case() and self.session.real_seed is None:
            return None
        return self._ensure_editor()

    @staticmethod
    def _has_slicer() -> bool:
        try:
            import slicer  # type: ignore  # noqa: F401

            return hasattr(slicer, "mrmlScene")
        except ImportError:
            return False

    def _fill_catalog(self) -> None:
        self._syncing = True
        try:
            self.catalog_combo.clear()
            self.catalog_combo.addItem("(tùy chọn: ngoài catalog)", "")
            for item in self.editor.ctx.catalog:
                self.catalog_combo.addItem(f"{item.ref}  (D{item.diameter_mm:g} x L{item.length_mm:g} mm)", item.ref)
        finally:
            self._syncing = False

    def _guard(self, fn: Callable[[], None]) -> None:
        if self._syncing or self.editor is None or self.session.layers.mode != "clinician":
            return
        blocked_msg: Optional[str] = None
        try:
            fn()
        except PlacementEditError as exc:
            self._set_info(self._format_blocked_status(exc))
        except (GuidePipelineError, WorkflowGateError) as exc:
            blocked_msg = self._format_blocked_status(exc)
            self._set_info(blocked_msg)
        try:
            self.refresh()
        except (GuidePipelineError, WorkflowGateError) as exc:
            self._set_info(self._format_blocked_status(exc))
        else:
            if blocked_msg is not None:
                self._set_info(blocked_msg)

    def _on_platform(self) -> None:
        self._guard(lambda: self.editor.set_platform([s.value for s in self.platform_spins]))

    def _on_tip(self) -> None:
        self._guard(lambda: self.editor.set_tip([s.value for s in self.tip_spins]))

    def _on_tilt(self) -> None:
        self._guard(lambda: self.editor.set_tilt(self.theta_spin.value, self.phi_spin.value))

    def _on_size(self) -> None:
        self._guard(lambda: self.editor.set_size(self.diameter_spin.value, self.length_spin.value))

    def _on_catalog(self, _index: int) -> None:
        ref = self.catalog_combo.currentData
        if ref:
            self._guard(lambda: self.editor.pick_catalog(str(ref)))

    def _on_undo(self) -> None:
        self._guard(lambda: self.editor.undo())

    def _on_restore(self) -> None:
        self._guard(lambda: self.editor.restore_ai())

    def _clear_autoplan(self) -> None:
        # Chairside calls this hook before loading another case, while the old
        # editor and bundle can still be current during a nested event loop.
        panel = getattr(self, "multi_panel", None)
        if panel is not None:
            panel.invalidate()
        cancel = getattr(self, "_autoplan_cancel", None)
        if cancel is not None:
            cancel.set()
        self._autoplan_key = None
        label = getattr(self, "autoplan_label", None)
        if label is not None:
            label.setText("")

    def dispose(self) -> None:
        self._disposed = True
        self._drop_editor()
        timer = getattr(self, "_autoplan_timer", None)
        if timer is not None:
            timer.stop()
        future = getattr(self, "_autoplan_future", None)
        if future is not None:
            future.cancel()
            self._autoplan_future = None

    # --- QC ổn định sơ khởi và tải lực tức thì (F06-isolated) -----------
    @staticmethod
    def _safe_vec_key(raw: Any) -> Any:
        if raw is None:
            return None
        try:
            return tuple(float(x) for x in raw)
        except Exception:
            return None

    def _stability_pose_key(self, editor: Any) -> Any:
        if editor is None:
            return None
        pose = getattr(editor, "current_pose", None)
        if pose is None:
            return None
        session = getattr(self, "session", None)
        return (
            id(editor),
            self._safe_vec_key(getattr(pose, "platform_lps", None)),
            self._safe_vec_key(getattr(pose, "axis_lps", None)),
            getattr(pose, "diameter_mm", None),
            getattr(pose, "length_mm", None),
            getattr(session, "real_fdi_confirmed", None),
        )

    def _primary_stability_allowed(self, editor: Any) -> bool:
        if editor is None:
            return False
        session = getattr(self, "session", None)
        layers = getattr(session, "layers", None)
        if getattr(layers, "mode", None) != "clinician":
            return False
        if bool(getattr(editor, "preview_only", False)):
            return (
                bool(getattr(session, "demo_mode", False))
                and getattr(session, "real_seed", None) is not None
            )
        return True

    def _live_review_graph(self) -> Optional[Any]:
        session = getattr(self, "session", None)
        gate = getattr(session, "gate", None)
        rg = getattr(gate, "graph", None)
        return rg if type(rg) is _REVIEW_GRAPH_CLS else None

    @staticmethod
    def _read_clinician_text(widget: Any) -> str:
        if widget is None:
            return ""
        raw = getattr(widget, "text", "")
        if callable(raw):
            raw = raw()
        return raw if type(raw) is str else ""

    @staticmethod
    def _read_clinician_checked(widget: Any) -> bool:
        if widget is None:
            return False
        is_checked = getattr(widget, "isChecked", None)
        if callable(is_checked):
            return bool(is_checked())
        raw = getattr(widget, "checked", False)
        if callable(raw):
            raw = raw()
        return bool(raw)

    def _set_primary_stability_label(self, text: str, *, status: str = "UNKNOWN") -> None:
        label = getattr(self, "primary_stability_label", None)
        if label is None:
            return
        clean = str(text or "")
        label.setText(clean)
        qt_ns = getattr(qt, "Qt", None)
        if qt_ns is not None and callable(getattr(label, "setAlignment", None)):
            align_left = getattr(qt_ns, "AlignLeft", None)
            align_top = getattr(qt_ns, "AlignTop", None)
            if align_left is not None and align_top is not None:
                try:
                    label.setAlignment(int(align_left) | int(align_top))
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ImplantEditPanel: stability setAlignment skipped (%s)", type(exc).__name__)
        if hasattr(label, "setWordWrap") and callable(label.setWordWrap):
            label.setWordWrap(True)
        if hasattr(label, "setStyleSheet"):
            if not clean:
                label.setStyleSheet("")
            elif status == FAIL:
                label.setStyleSheet(_VERDICT_STYLE[FAIL])
            elif status == PASS:
                label.setStyleSheet(_DRAFT_PASS_STYLE)
            else:
                label.setStyleSheet(_UNKNOWN_STYLE)
        if hasattr(label, "setMinimumHeight") and callable(label.setMinimumHeight):
            if clean.strip():
                est_lines = 0
                for para in clean.splitlines() or [""]:
                    est_lines += max(1, (len(para) + 43) // 44)
                label.setMinimumHeight(max(36, est_lines * 19 + 14))
            else:
                label.setMinimumHeight(0)
        if hasattr(label, "updateGeometry") and callable(label.updateGeometry):
            label.updateGeometry()
        box = getattr(self, "stability_box", None)
        for owner in (box, getattr(self, "widget", None)):
            lay_fn = getattr(owner, "layout", None) if owner is not None else None
            lay = lay_fn() if callable(lay_fn) else None
            if lay is not None and callable(getattr(lay, "activate", None)):
                try:
                    lay.activate()
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ImplantEditPanel: stability layout.activate skipped (%s)", type(exc).__name__)

    def _reveal_primary_stability_label(self) -> None:
        label = getattr(self, "primary_stability_label", None)
        if label is None or qt is None:
            return
        _reveal_in_ancestor_scroll_areas(
            qt,
            label,
            extra_bottom_px=16,
            guard=lambda: not bool(getattr(self, "_disposed", False)),
        )

    def _clear_primary_stability_qc(self) -> None:
        self.last_primary_stability_qc = None
        self.last_primary_stability_diagnostics = None
        self.primary_stability_qc_error = None
        self._set_primary_stability_label("", status="UNKNOWN")

    def _sync_primary_stability_ui(self, editor: Any) -> None:
        allowed = self._primary_stability_allowed(editor)
        pose_key = self._stability_pose_key(editor) if allowed else None
        if not allowed or (
            self._primary_stability_pose_key is not None
            and pose_key != self._primary_stability_pose_key
        ):
            self._clear_primary_stability_qc()
        self._primary_stability_pose_key = pose_key
        box = getattr(self, "stability_box", None)
        if box is not None:
            box.setEnabled(allowed)

    def _on_stability_input_changed(self) -> None:
        self._clear_primary_stability_qc()

    def _on_evaluate_primary_stability(self) -> Optional[dict]:
        editor = getattr(self, "editor", None)
        if not self._primary_stability_allowed(editor):
            self._clear_primary_stability_qc()
            self.primary_stability_qc_error = "QC_UNAVAILABLE"
            self._set_primary_stability_label(
                _humanize_primary_stability_text(format_primary_stability_qc_status(None, error_code="QC_UNAVAILABLE")),
                status="UNKNOWN",
            )
            return None

        try:
            torque_ncm = parse_clinician_stability_field(
                self._read_clinician_text(getattr(self, "torque_edit", None)),
                kind="torque_ncm",
            )
            isq_val = parse_clinician_stability_field(
                self._read_clinician_text(getattr(self, "isq_edit", None)),
                kind="isq",
            )
        except PrimaryStabilityLoadingStepError:
            self._clear_primary_stability_qc()
            self.primary_stability_qc_error = "INPUT_INVALID"
            self._set_primary_stability_label(
                _humanize_primary_stability_text(format_primary_stability_qc_status(None, error_code="INPUT_INVALID")),
                status="UNKNOWN",
            )
            return None

        has_parafunction = self._read_clinician_checked(getattr(self, "parafunction_check", None))
        has_major_graft = self._read_clinician_checked(getattr(self, "major_graft_check", None))
        pose = getattr(editor, "current_pose", None)
        session = getattr(self, "session", None)
        real_fdi = getattr(session, "real_fdi_confirmed", None)
        fdi_confirmed = type(real_fdi) is int
        live_rg = self._live_review_graph()

        try:
            outcome = evaluate_draft_primary_stability_qc(
                pose,
                insertion_torque_ncm=torque_ncm,
                isq_value=isq_val,
                has_uncontrolled_parafunction=has_parafunction,
                requires_major_simultaneous_graft=has_major_graft,
                site_fdi=real_fdi if fdi_confirmed else None,
                fdi_confirmed=fdi_confirmed,
                preset_path=getattr(self, "_primary_stability_qc_preset_path", None),
                review_graph=live_rg,
            )
        except Exception:
            self._clear_primary_stability_qc()
            self.primary_stability_qc_error = "QC_UNAVAILABLE"
            self._set_primary_stability_label(
                _humanize_primary_stability_text(format_primary_stability_qc_status(None, error_code="QC_UNAVAILABLE")),
                status="UNKNOWN",
            )
            return None

        self.last_primary_stability_qc = outcome["qc"]
        self.last_primary_stability_diagnostics = outcome["diagnostics"]
        self.primary_stability_qc_error = None
        self._primary_stability_pose_key = self._stability_pose_key(editor)
        status = outcome["diagnostics"].get("status", "UNKNOWN")
        text = _humanize_primary_stability_text(format_primary_stability_qc_status(outcome))
        self._set_primary_stability_label(text, status=status)
        self._reveal_primary_stability_label()
        return outcome

    def _on_autoplan(self) -> None:
        key = autoplan_preview_key(self.session, self.editor)
        if key is None or self._autoplan_future is not None:
            return
        self._autoplan_cancel = Event()
        job = prepare_autoplan(self.session, self.editor, cancelled=self._autoplan_cancel)
        self._autoplan_key = key
        self.autoplan_btn.setEnabled(False)
        self.autoplan_label.setText("Đang tìm gợi ý từ hình học xương. An toàn UNKNOWN.")
        worker = ThreadPoolExecutor(max_workers=1)
        try:
            self._autoplan_future = worker.submit(job)
        finally:
            worker.shutdown(wait=False)
        self._autoplan_timer.start()

    def _finish_autoplan(self) -> None:
        future = self._autoplan_future
        if future is None or not future.done():
            return
        self._autoplan_timer.stop()
        self._autoplan_future = None
        key = autoplan_preview_key(self.session, self.editor)
        self.autoplan_btn.setEnabled(key is not None)
        if key is None or key != self._autoplan_key:
            self._clear_autoplan()
            return
        try:
            result = future.result()
            if result["status"] == "ESTIMATED" and result["suggestion"]:
                proposal = self.editor.current_pose.replaced(**result["suggestion"])
                text = "Chỉ xem, chưa áp dụng. Cần bác sĩ kiểm tra.\n" + proposal.summary_vi()
            elif result["status"] == "NO_IMPROVEMENT":
                text = "Không tìm thấy vị trí cải thiện độ dư hình học."
            else:
                text = "Chưa đủ số đo ở vị trí hiện tại để gợi ý."
        except Exception as exc:  # fail closed, report worker errors on the UI thread
            text = f"Không tính được gợi ý VNS. {exc}"
        self.autoplan_label.setText("VNS · ESTIMATED · An toàn UNKNOWN\n" + text)

    def _on_handles_toggled(self, checked: bool) -> None:
        panel = getattr(self, "multi_panel", None)
        if panel is not None and getattr(self, "multi_box", None) is not None and panel.active():
            panel._handles(panel.listing.currentRow)
            return
        editor = getattr(self, "editor", None)
        if editor is not None and editor.scene is not None:
            editor.scene.set_handles_visible(bool(checked) and self._handles_allowed(editor))
            tune_mpr_interaction_ring(editor.scene, show_slice_ring=False)

    def _on_editor_change(self) -> None:
        editor = getattr(self, "editor", None)
        if editor is None or self._bundle_ref is not self.session.demo_bundle:
            return
        new_key = self._stability_pose_key(editor)
        if new_key != self._primary_stability_pose_key:
            self._clear_primary_stability_qc()
            self._primary_stability_pose_key = new_key
        if editor.preview_only:
            self._clear_autoplan()
            if not getattr(self.session, "demo_mode", False) or (
                callable(getattr(self.session, "is_clinic_case", None)) and self.session.is_clinic_case()
            ):
                return
            self.session.draft_implant_pose = editor.current_pose
        elif (panel := getattr(self, "multi_panel", None)) is not None:
            panel.invalidate()
        try:
            self._shell_refresh()
            if not getattr(self.session, "_shell_refreshing", False):
                self.refresh()
        except (GuidePipelineError, WorkflowGateError) as exc:
            self._set_info(self._format_blocked_status(exc))

    def _handles_allowed(self, editor: PlacementEditor) -> bool:
        return (self.session.layers.mode == "clinician" and editor.edit_blocker() is None
                and (not self.session.is_real_case() or self.session.current_step == 7))

    def _set_info(self, text: str) -> None:
        if self.info_label is not None:
            self.info_label.setText(text)

    def _notify_pending(self, pending: bool) -> None:
        cb = getattr(self, "on_pending_changed", None)
        if callable(cb):
            try:
                cb(bool(pending))
            except Exception as exc:  # noqa: BLE001 - busy indicator callback must never break pose UI
                _LOGGER.debug("ImplantEditPanel: on_pending_changed skipped (%s)", type(exc).__name__)

    # --- đồng bộ UI -----------------------------------------------------
    def refresh(self) -> None:
        if not _HAS_QT or getattr(self, "widget", None) is None:
            return
        editor = self._ensure_editor()
        self._refresh_multi()
        key = autoplan_preview_key(self.session, editor)
        if key != self._autoplan_key and self._autoplan_key is not None:
            self._clear_autoplan()
        self.autoplan_btn.setVisible(key is not None)
        self.autoplan_label.setVisible(key is not None)
        self.autoplan_btn.setEnabled(key is not None and self._autoplan_future is None)
        self._sync_primary_stability_ui(editor)
        if editor is None:
            self._notify_pending(False)
            msg = self._error or (
                self.session.locked_message(7) if self.session.is_real_case()
                else "Chưa nạp ca phantom hoặc ca thật chưa đủ dữ liệu: chưa chỉnh tay được."
            )
            self._set_info(msg)
            for w in self._edit_widgets + [self.undo_btn, self.restore_btn, self.handles_check]:
                w.setEnabled(False)
            self.verdict_label.setText("")
            self.report_text.setPlainText("")
            if hasattr(self.report_text, "setVisible"):
                self.report_text.setVisible(False)
            hist_lbl = getattr(self, "history_label", None)
            if hist_lbl is not None and hasattr(hist_lbl, "setVisible"):
                hist_lbl.setVisible(False)
            if self.history_text is not None:
                self.history_text.setPlainText("")
                if hasattr(self.history_text, "setVisible"):
                    self.history_text.setVisible(False)
            return
        blocker = editor.edit_blocker()
        can_edit = blocker is None and self.session.layers.mode == "clinician"
        for w in self._edit_widgets:
            w.setEnabled(can_edit)
        self.undo_btn.setEnabled(can_edit and editor.can_undo())
        real = self.session.is_real_case()
        self.restore_btn.setText("Về vị trí ban đầu" if real else "Khôi phục đề xuất AI")
        self.restore_btn.setEnabled(can_edit and editor.is_edited)
        handles_allowed = self._handles_allowed(editor)
        self.handles_check.setEnabled(editor.scene is not None and handles_allowed)
        if editor.scene is not None:
            model_vis = self.session.layers.mode == "clinician"
            if real:
                editor.scene.set_model_visible(model_vis)
            self._enable_mpr_projection(editor.scene, model_vis)
            self._on_handles_toggled(self.handles_check.checked)
            tune_mpr_interaction_ring(editor.scene, show_slice_ring=False)
        safe_blocker = self._sanitize_clinician_error(blocker) if blocker else None
        safe_last_error = self._sanitize_clinician_error(editor.last_error) if editor.last_error else ""
        info = safe_blocker or "Bước 7 mở: kéo/xoay mô hình implant hoặc nhập số. Mỗi chỉnh sửa tạo phiên bản mới cần rà soát → duyệt lại."
        if safe_last_error:
            info = "BLOCKED: " + safe_last_error
        if editor.preview_only:
            info = (f"{ESTIMATED_POSE_VI} · Kéo/xoay hoặc nhập số để xem thử. "
                    "Xác nhận vị trí và kích thước ở Bước 5 để lập kế hoạch."
                    + (f" {safe_last_error}" if safe_last_error else ""))
        pose = editor.current_pose
        bone_warn = _check_pose_bone_envelope(self.session, pose)
        if bone_warn:
            info = f"{info}\n{bone_warn}" if info else bone_warn
        self._set_info(info)
        tip = pose.apex_lps
        theta, phi = editor.tilt_deg()
        self._syncing = True
        try:
            for sp, v in zip(self.platform_spins, pose.platform_lps):
                sp.setValue(v)
            for sp, v in zip(self.tip_spins, tip):
                sp.setValue(v)
            self.theta_spin.setValue(theta)
            self.phi_spin.setValue(phi)
            self.diameter_spin.setValue(pose.diameter_mm)
            self.length_spin.setValue(pose.length_mm)
            idx = self.catalog_combo.findData(pose.catalog_ref or "")
            self.catalog_combo.setCurrentIndex(max(0, idx))
        finally:
            self._syncing = False

        rep = editor.last_report
        hist_text = "\n".join(editor.history_lines_vi())
        hist_lbl = getattr(self, "history_label", None)
        is_pending = bool(getattr(editor, "pending", False))
        self._notify_pending(is_pending)
        if is_pending or (not editor.preview_only and not editor.report_is_current):
            self.verdict_label.setText("Đang tính toán kiểm tra an toàn sau chỉnh sửa... (kết quả cũ không còn hiệu lực)")
            self.verdict_label.setStyleSheet(_UNKNOWN_STYLE)
            self.report_text.setPlainText("")
            if hasattr(self.report_text, "setVisible"):
                self.report_text.setVisible(not editor.preview_only)
            if editor.preview_only:
                self.history_text.setPlainText(hist_text)
                show_hist = bool(hist_text.strip())
                if hist_lbl is not None and hasattr(hist_lbl, "setVisible"):
                    hist_lbl.setVisible(show_hist)
                if hasattr(self.history_text, "setVisible"):
                    self.history_text.setVisible(show_hist)
                return
        elif editor.preview_only:
            self.verdict_label.setText(f"{ESTIMATED_POSE_VI} · An toàn: UNKNOWN")
            self.verdict_label.setStyleSheet(_UNKNOWN_STYLE)
            self.report_text.setPlainText("")
            if hasattr(self.report_text, "setVisible"):
                self.report_text.setVisible(False)
            self.history_text.setPlainText(hist_text)
            show_hist = bool(hist_text.strip())
            if hist_lbl is not None and hasattr(hist_lbl, "setVisible"):
                hist_lbl.setVisible(show_hist)
            if hasattr(self.history_text, "setVisible"):
                self.history_text.setVisible(show_hist)
            return
        elif rep is not None:
            source = "[MỐC L8] " if real else "[ĐỀ XUẤT AI] "
            self.verdict_label.setText(("[ĐÃ CHỈNH TAY] " if editor.is_edited else source) + "KẾT LUẬN: " + rep.verdict_vi)
            estimated = rep.verdict == PASS and (real or self.session.demo_mode)
            self.verdict_label.setStyleSheet(_DRAFT_PASS_STYLE if estimated else _VERDICT_STYLE.get(rep.verdict, _UNKNOWN_STYLE))
            self.report_text.setPlainText("\n".join(rep.lines_vi()))
            if hasattr(self.report_text, "setVisible"):
                self.report_text.setVisible(True)
        if hist_lbl is not None and hasattr(hist_lbl, "setVisible"):
            hist_lbl.setVisible(True)
        if hasattr(self.history_text, "setVisible"):
            self.history_text.setVisible(True)
        self.history_text.setPlainText(hist_text)
