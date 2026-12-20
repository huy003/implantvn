"""A11-06: panel Qt "Phục hình: margin → đáy mão → mão trên Ti-base" cho Bước 6 (thuần trình bày; tính toán ở
``logic.prosthetic_step``). Ba nút: "Vẽ đường viền (margin)" (K21), "Tạo đáy mão" (K23), "Tạo mão trên Ti-base" (WP-B).

Mọi kết quả là NHÁP (ESTIMATED / RESEARCH ONLY / bsr_observed / cần bác sĩ duyệt); panel không duyệt bước và không đổi ReviewGraph.
Khe xi măng và đường kính kênh vít bắt buộc nhập (không có mặc định lâm sàng). Min thickness hiển thị 0.5 là giá trị QUAN SÁT của BSR.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
import logging
import sys
import time
from typing import Any, Callable, List, Optional

try:
    import qt  # type: ignore

    _HAS_QT = hasattr(qt, "QGroupBox")
except ImportError:
    qt = None  # type: ignore
    _HAS_QT = False

from ivn.review import ReviewGraph as _REVIEW_GRAPH_CLS

from ..logic.crown_implant_ratio_step import (
    crown_implant_ratio_diagnostics,
    evaluate_draft_crown_implant_ratio_qc,
    format_crown_implant_ratio_qc_status,
)
from ..logic.custom_abutment_step import (
    custom_abutment_diagnostics,
    evaluate_draft_custom_abutment_qc,
    format_custom_abutment_qc_status,
)
from ..logic.guide_export_step import registered_ios_key
from ..logic.prosthetic_step import (
    PROSTHETIC_LABELS_VI,
    MarginPreviewResult,
    ProstheticStepError,
    ProstheticStepPresenter,
    axis_from_points,
    compute_crown_tibase,
    draft_tibase_inputs,
    draft_print_model,
    solve_draft_crown,
    extract_mesh_from_model_node,
    extract_points_from_markups,
    publish_closed_curve,
    publish_mesh,
)
from .scroll_reveal import reveal_widget_in_scroll

_LOGGER = logging.getLogger(__name__)
_FAST_POLL_MS = 80
_BUSY_TIBASE_TEXT = "Đang tính... tạo mão trên Ti-base và kiểm QC trụ."
_BUSY_COLLISION_TEXT = "Đang tính... kiểm & giải va chạm mão đơn."
_STALE_INPUTS_TEXT = "Đầu vào đã thay đổi — vui lòng chạy lại."

_ERR_STYLE = "background-color: #7f1d1d; color: #fef2f2; border-left: 4px solid #f87171; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_WARN_STYLE = "background-color: #78350f; color: #fffbeb; border-left: 4px solid #f59e0b; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_DRAFT_PASS_STYLE = "background-color: #115e59; color: #f0fdfa; border-left: 4px solid #2dd4bf; padding: 6px 8px; border-radius: 3px; font-weight: 600;"
_OK_STYLE = "background-color: #1e3a8a; color: #ffffff; padding: 4px;"


def _semantic_qc_pill_style(status_or_text: str) -> str:
    s = str(status_or_text or "").upper()
    if not s.strip():
        return ""
    if "FAIL" in s or "BLOCKED" in s or "KHÔNG ĐẠT" in s or "LỖI" in s:
        return _ERR_STYLE
    if "UNKNOWN" in s or "QC_UNAVAILABLE" in s or "WARNING" in s or "CẢNH BÁO" in s:
        return _WARN_STYLE
    if "PASS" in s or "ĐẠT" in s:
        return _DRAFT_PASS_STYLE
    return _WARN_STYLE
_COLOR_MARGIN = (1.0, 0.2, 0.2)
_COLOR_BOTTOM = (0.2, 0.7, 1.0)
_COLOR_CROWN = (0.95, 0.9, 0.4)
_MARGIN_DEBOUNCE_MS = 120

_PROSTHETIC_QC_TOKEN_VI: tuple = (
    ("CEMENT_MARGIN_TOO_DEEP_SUBGINGIVAL", "đường hoàn tất nằm quá sâu dưới bờ nướu"),
    ("MARGIN_EXPOSED_SUPRAGINGIVAL", "viền đường hoàn tất lộ trên nướu ngoài dự kiến"),
    ("CHIMNEY_RETENTION_TOO_SHORT", "chiều cao phần cùi lưu giữ chưa đủ"),
    ("EMERGENCE_FLARE_ANGLE_EXCEEDED", "góc thoát cổ phục hình quá lớn"),
    ("INDEXING_CLEARANCE_OUT_OF_RANGE", "khe chống xoay vượt ngoài phạm vi cho phép"),
    ("INDEXING_CLEARANCE_UNVERIFIED", "khe chống xoay chưa được xác minh"),
    ("SOFT_TISSUE_OVERCOMPRESSION", "cổ trụ ép mô mềm quá mức"),
    ("NO_GINGIVAL_SURFACE_OVERLAP", "chưa có vùng chồng lấp với bề mặt nướu"),
    ("MESH_TOPOLOGY_INVALID", "lưới bề mặt phục hình không hợp lệ"),
    ("INSUFFICIENT_INTRAOSSEOUS_ANCHORAGE", "chiều dài neo trong xương chưa đủ"),
    ("ECCENTRICITY_TO_DIAMETER_EXCEEDED", "độ lệch tâm so với đường kính trụ vượt ngưỡng"),
    ("OCCLUSAL_ECCENTRICITY_EXCEEDED", "độ lệch tâm điểm nhai vượt ngưỡng"),
    ("OFF_AXIS_LOAD_ANGLE_EXCEEDED", "góc lực lệch trục vượt ngưỡng"),
    ("BENDING_LEVER_INDEX_EXCEEDED", "chỉ số đòn bẩy uốn vượt ngưỡng"),
    ("CLINICAL_CI_RATIO_EXCEEDED", "tỷ lệ mão-implant lâm sàng vượt ngưỡng"),
    ("preset bsr_observed", "ngưỡng tham khảo kỹ thuật"),
    ("ivn_estimated_no_bsr_formula", "ước lượng nội bộ ImplantVN"),
    ("bsr_observed", "tham khảo kỹ thuật"),
    ("sdf/flying_edges", "tạo khối trường khoảng cách (SDF)"),
    ("flying_edges", "lưới đẳng trị"),
    ("vtk_loop", "cắt lưới Loop"),
    ("vtk_boolean", "cắt lưới Boolean"),
    ("bone_level", "ngang xương"),
    ("tissue_level", "ngang nướu"),
    ("draft_ai", "bản nháp chưa duyệt"),
)


def _localize_prosthetic_qc_text_vi(text: str, *, preserve_ci_codes: bool = False) -> str:
    """Replace internal QC enum/provenance tokens with clinician-friendly Vietnamese labels.

    Keeps machine diagnostics dicts and ``UNKNOWN (QC_UNAVAILABLE)`` untouched.
    """
    out = str(text or "")
    for raw_tok, vi_tok in _PROSTHETIC_QC_TOKEN_VI:
        if raw_tok in out:
            out = out.replace(raw_tok, vi_tok)
    if "ANATOMICAL_CI_RATIO_EXCEEDED" in out:
        if preserve_ci_codes:
            out = out.replace(
                "ANATOMICAL_CI_RATIO_EXCEEDED",
                "tỷ lệ mão-implant giải phẫu vượt ngưỡng (ANATOMICAL_CI_RATIO_EXCEEDED)",
            )
        else:
            out = out.replace(
                "ANATOMICAL_CI_RATIO_EXCEEDED",
                "tỷ lệ mão-implant giải phẫu vượt ngưỡng",
            )
    return out
_VALID_PERMANENT_FDI = frozenset(
    list(range(11, 19))
    + list(range(21, 29))
    + list(range(31, 39))
    + list(range(41, 49))
)
_MARGIN_NODE_EVENTS = (
    "PointStartInteractionEvent",
    "PointModifiedEvent",
    "PointEndInteractionEvent",
    "PointAddedEvent",
    "PointRemovedEvent",
    "PointPositionDefinedEvent",
    "PointPositionUndefinedEvent",
    "TransformModifiedEvent",
)


@dataclass(frozen=True, eq=False, repr=False)
class _Identity:
    """Hold the bundle for the key's lifetime: ``id()`` may be reused after GC (V2-25, P2-6)."""

    value: Any

    def __eq__(self, other):
        return isinstance(other, _Identity) and self.value is other.value

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class _PoseSnapshot:
    """Immutable plain-tuple snapshot of an implant pose handed to worker threads."""

    platform_lps: tuple
    axis_lps: tuple
    diameter_mm: Optional[float] = None
    length_mm: Optional[float] = None


def _snapshot_pose(pose: Any) -> _PoseSnapshot:
    platform = tuple(float(v) for v in pose.platform_lps)
    axis = tuple(float(v) for v in pose.axis_lps)
    diam_raw = getattr(pose, "diameter_mm", None)
    len_raw = getattr(pose, "length_mm", None)
    diam = float(diam_raw) if diam_raw is not None else None
    length = float(len_raw) if len_raw is not None else None
    return _PoseSnapshot(platform_lps=platform, axis_lps=axis, diameter_mm=diam, length_mm=length)


def _node_key(node: Any) -> tuple:
    if node is None:
        return (None, None, None)
    get_id = getattr(node, "GetID", None)
    node_id = get_id() if callable(get_id) else None
    poly_mtime = None
    get_poly = getattr(node, "GetPolyData", None)
    if callable(get_poly):
        poly = get_poly()
        if poly is not None:
            get_mtime = getattr(poly, "GetMTime", None)
            if callable(get_mtime):
                poly_mtime = get_mtime()
    node_mtime = None
    get_node_mtime = getattr(node, "GetMTime", None)
    if callable(get_node_mtime):
        node_mtime = get_node_mtime()
    return (_Identity(node) if node_id is None else node_id, poly_mtime, node_mtime)


def _set_btn_enabled(btn: Any, enabled: bool) -> None:
    if btn is None:
        return
    setter = getattr(btn, "setEnabled", None)
    if callable(setter):
        setter(bool(enabled))
    else:
        try:
            btn.enabled = bool(enabled)
        except (AttributeError, TypeError) as exc:
            _LOGGER.debug("ProstheticPanel._set_btn_enabled skipped (%s)", type(exc).__name__)


def _resolve_tibase_meshes(job: dict) -> tuple:
    import numpy as np

    cv, cf = job["cv"], job["cf"]
    tv, tf = job["tv"], job["tf"]
    if job["auto"] and (cv is None or tv is None):
        draft_crown, draft_base = draft_tibase_inputs(job["ios_v"], job["pose_snap"], site_fdi=job["site"])
        if cv is None:
            cv, cf = draft_crown
        if tv is None:
            tv, tf = draft_base
    tibase_diam = job["tibase_diam"]
    if job["use_emergence"] and tibase_diam is None:
        # Ước lượng đường kính từ mesh Ti-base quanh trục cục bộ khi người dùng bật vát 45° thủ công
        ax_l = job["axis_lps"]
        org_l = job["axis_origin_lps"]
        rel_tb = tv - org_l
        rad_tb = np.linalg.norm(rel_tb - np.outer(rel_tb @ ax_l, ax_l), axis=1)
        tibase_diam = float(2.0 * np.max(rad_tb))
    return cv, cf, tv, tf, tibase_diam


def _eval_tibase_qc_payload(job: dict, tv: Any, axis_coronal: Any, axis_origin: Any, *, review_graph: Any) -> tuple:
    gingival_mesh = job["gingival_mesh"]
    if gingival_mesh is None and not job["gingival_extract_failed"]:
        return None, "MISSING_REGISTERED_IOS"
    if gingival_mesh is None or axis_coronal is None or axis_origin is None:
        return None, "QC_UNAVAILABLE"
    try:
        abt_bundle = evaluate_draft_custom_abutment_qc(
            platform_center_lps=axis_origin,
            axis_apical_to_coronal_lps=axis_coronal,
            tibase_vertices_lps=tv,
            gingival_vertices_lps=gingival_mesh[0],
            gingival_faces=gingival_mesh[1],
            platform_diameter_mm=job["qc_platform_diameter"],
            screw_channel_enabled=job["screw_enabled"],
            screw_channel_diameter_mm=job["qc_screw_diam"],
            site_fdi=job["qc_site_fdi"],
            fdi_confirmed=job["qc_fdi_confirmed"],
            manual_axis_origin=job["manual_axis_origin"],
            preset_path=job["custom_abutment_qc_preset_path"],
            review_graph=review_graph,
        )
        return abt_bundle, None
    except Exception:  # noqa: BLE001 - fail-closed QC must never discard _tibase_node or echo raw exception
        return None, "QC_UNAVAILABLE"


def _compute_tibase_job(job: dict) -> dict:
    """Pure worker entry point for Step 6 Ti-base build + QC (zero MRML/Qt/presenter/ReviewGraph)."""
    cv, cf, tv, tf, tibase_diam = _resolve_tibase_meshes(job)
    res, messages = compute_crown_tibase(
        cv,
        cf,
        tv,
        tf,
        axis_lps=job["axis_lps"],
        axis_origin_lps=job["axis_origin_lps"],
        cement_spacer_mm=job["cement_spacer_mm"],
        screw_channel_enabled=job["screw_enabled"],
        screw_channel_diameter_mm=job["screw_channel_diameter_mm"],
        min_thickness_mm=job["min_thickness_mm"],
        chimney_reach=job["chimney_reach"],
        backend=job["backend"],
        tibase_diameter_mm=tibase_diam,
        tibase_preset_path=job["tibase_preset_path"],
    )
    abt_bundle, abt_error = _eval_tibase_qc_payload(
        job,
        tv,
        job["axis_lps"],
        job["axis_origin_lps"],
        review_graph=None,
    )
    return {
        "res": res,
        "messages": messages,
        "tv": tv,
        "abt_bundle": abt_bundle,
        "abt_error": abt_error,
    }


def _eval_collision_qc_payload(job: dict, result: Any, *, review_graph: Any) -> tuple:
    try:
        ci_bundle = evaluate_draft_crown_implant_ratio_qc(
            job["pose_snap"],
            result,
            site_fdi=job["site"],
            fdi_confirmed=job["fdi_confirmed"],
            preset_path=job["preset_path"],
            review_graph=review_graph,
        )
        return ci_bundle, None
    except Exception:  # noqa: BLE001 - fail-closed QC must never discard CrownContact or echo raw exception
        return None, "QC_UNAVAILABLE"


def _compute_collision_job(job: dict) -> dict:
    """Pure worker entry point for Step 6 collision solve + C-I QC (zero MRML/Qt/presenter/ReviewGraph)."""
    result = solve_draft_crown(
        job["pose_snap"],
        job["ios_v"],
        site_fdi=job["site"],
        shape=job["shape"],
        md_mm=job["md_mm"],
        bl_mm=job["bl_mm"],
        height_mm=job["height_mm"],
        opposing_gap_mm=job["opposing_gap_mm"],
        proximal_gap_mm=job["proximal_gap_mm"],
        min_wall_mm=job["min_wall_mm"],
    )
    ci_bundle, ci_error = _eval_collision_qc_payload(job, result, review_graph=None)
    return {
        "result": result,
        "ci_bundle": ci_bundle,
        "ci_error": ci_error,
    }


class ProstheticPanel:
    """Widget phục hình; ``presenter`` giữ trạng thái, panel chỉ đọc node MRML, gọi presenter và hiển thị nhãn."""

    _fast_worker: Any = None
    _tibase_future: Any = None
    _collision_future: Any = None
    _tibase_timer: Any = None
    _collision_timer: Any = None
    _tibase_gen: int = 0
    _collision_gen: int = 0
    tibase_busy: bool = False
    collision_busy: bool = False
    _tibase_job: Any = None
    _collision_job: Any = None
    tibase_btn: Any = None
    collision_btn: Any = None
    collision_label: Any = None
    last_ci_ratio_qc: Any = None
    last_ci_ratio_diagnostics: Any = None
    ci_ratio_qc_error: Optional[str] = None
    _ci_ratio_qc_preset_path: Any = None
    ci_ratio_label: Any = None
    last_custom_abutment_qc: Any = None
    last_custom_abutment_diagnostics: Any = None
    custom_abutment_qc_error: Optional[str] = None
    _custom_abutment_qc_preset_path: Any = None
    custom_abutment_qc_label: Any = None

    def __init__(self, session: Any, actor_provider: Callable[[], str], shell_refresh: Callable[[], None],
                 ios_provider: Optional[Callable[[], Any]] = None, *,
                 margin_debounce_ms: int = _MARGIN_DEBOUNCE_MS,
                 margin_timer_factory: Optional[Callable[[], Any]] = None,
                 ci_ratio_qc_preset_path: Any = None,
                 custom_abutment_qc_preset_path: Any = None) -> None:
        if isinstance(margin_debounce_ms, bool) or not isinstance(margin_debounce_ms, int) or margin_debounce_ms < 0:
            raise ProstheticStepError("margin_debounce_ms phải là số nguyên >= 0")
        self.session = session
        self._actor_provider = actor_provider
        self._shell_refresh = shell_refresh
        self._ios_provider = ios_provider
        self._inputs = self._input_key()
        self._ios_observers: list = []
        self._margin_observers: list = []
        self._margin_control_node: Any = None
        self._margin_owned_control_node: Any = None
        self._margin_preview_node: Any = None
        self._margin_last_pts_key: Any = None
        self._updating_margin_preview: bool = False
        self._margin_debounce_ms: int = int(margin_debounce_ms)
        self._margin_timer_factory: Optional[Callable[[], Any]] = margin_timer_factory
        self._margin_timer: Any = None
        self._margin_timer_gen: int = 0
        self._margin_pending_sync: bool = False
        self._margin_dragging: bool = False
        self._tibase_node: Any = None
        self._tibase_auto: bool = False
        self._draft_nodes = {}
        self._print_future = None
        self._print_timer = None
        self._worker = None
        self._fast_worker = None
        self._tibase_future = None
        self._collision_future = None
        self._tibase_timer = None
        self._collision_timer = None
        self._tibase_gen = 0
        self._collision_gen = 0
        self.tibase_busy = False
        self.collision_busy = False
        self._tibase_job = None
        self._collision_job = None
        self.tibase_btn = None
        self.collision_btn = None
        self.collision_label = None
        self.last_print = self.last_collision = None
        self.last_ci_ratio_qc: Any = None
        self.last_ci_ratio_diagnostics: Any = None
        self.ci_ratio_qc_error: Optional[str] = None
        self._ci_ratio_qc_preset_path: Any = ci_ratio_qc_preset_path
        self.ci_ratio_label: Any = None
        self.last_custom_abutment_qc: Any = None
        self.last_custom_abutment_diagnostics: Any = None
        self.custom_abutment_qc_error: Optional[str] = None
        self._custom_abutment_qc_preset_path: Any = custom_abutment_qc_preset_path
        self.custom_abutment_qc_label: Any = None
        self.last_margin_preview: Optional[MarginPreviewResult] = None
        self.presenter = ProstheticStepPresenter()
        self.widget: Any = None
        self.combos: dict = {}
        self.cement_spin: Any = None
        self.min_thk_spin: Any = None
        self.channel_check: Any = None
        self.channel_d_spin: Any = None
        self.emergence_check: Any = None
        self.reach_combo: Any = None
        self.backend_combo: Any = None
        self.margin_preview_btn: Any = None
        self.margin_preview_label: Any = None
        self.print_label: Any = None
        self.status_label: Any = None
        self.report_text: Any = None
        self._nodes: List[Any] = []
        if _HAS_QT:
            self._build()
            if self._margin_timer_factory is None and hasattr(qt, "QTimer"):
                self._margin_timer_factory = lambda: qt.QTimer(self.widget) if self.widget is not None else qt.QTimer()

    # --- dựng UI ---
    def _node_combo(self, label: str, node_class: Any, grid: Any, row: int) -> None:
        import slicer  # type: ignore

        grid.addWidget(qt.QLabel(label), row, 0)
        combo = slicer.qMRMLNodeComboBox()
        combo.nodeTypes = [node_class] if isinstance(node_class, str) else list(node_class)
        combo.selectNodeUponCreation = False
        combo.addEnabled = False
        combo.removeEnabled = False
        combo.noneEnabled = True
        combo.setMRMLScene(slicer.mrmlScene)
        grid.addWidget(combo, row, 1, 1, 2)
        self.combos[label] = combo

    def _spin(self, lo: float, hi: float, step: float, value: float, decimals: int = 3) -> Any:
        sp = qt.QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setSuffix(" mm")
        sp.setValue(value)
        sp.setKeyboardTracking(False)
        return sp

    def _build(self) -> None:
        box = qt.QGroupBox("Phục hình · NHÁP nghiên cứu")
        lay = qt.QVBoxLayout(box)
        subtitle = qt.QLabel("Margin → đáy mão → mão trên Ti-base + kênh vít")
        subtitle.setWordWrap(True)
        lay.addWidget(subtitle)
        banner = qt.QLabel(_localize_prosthetic_qc_text_vi(PROSTHETIC_LABELS_VI))
        banner.setWordWrap(True)
        banner.setStyleSheet(_WARN_STYLE)
        lay.addWidget(banner)
        self._auto_note = qt.QLabel(
            "Trải nghiệm: khi để trống model hoặc trục, dùng IOS đã ghép ở Bước 4 và vị trí Bước 7. "
            "Mão ảo và Ti-base dạng trụ minh họa (ngoài catalog). Nhập khe xi măng và đường kính kênh vít khi bật."
        )
        self._auto_note.setWordWrap(True)
        lay.addWidget(self._auto_note)

        grid = qt.QGridLayout()
        self._node_combo("Mesh trụ mài (model)", "vtkMRMLModelNode", grid, 0)
        self._node_combo(
            "Điểm margin (markups, theo thứ tự quanh vòng)",
            ["vtkMRMLMarkupsClosedCurveNode", "vtkMRMLMarkupsFiducialNode"],
            grid,
            1,
        )
        self._node_combo("Trục (đường 2 điểm: gốc → hướng +)", "vtkMRMLMarkupsLineNode", grid, 2)
        self._node_combo("Mão ngoài (model kín)", "vtkMRMLModelNode", grid, 3)
        self._node_combo("Ti-base (model kín)", "vtkMRMLModelNode", grid, 4)
        self.cement_spin = self._spin(0.0, 5.0, 0.01, 0.0, 3)
        grid.addWidget(qt.QLabel("Khe xi măng (bắt buộc, > 0)"), 5, 0)
        grid.addWidget(self.cement_spin, 5, 1)
        self.min_thk_spin = self._spin(0.05, 2.5, 0.005, 0.5, 3)
        grid.addWidget(qt.QLabel("Min thickness (tham khảo kỹ thuật 0.5; miền 0.05–2.5)"), 6, 0)
        grid.addWidget(self.min_thk_spin, 6, 1)
        self.channel_check = qt.QCheckBox("Tạo kênh vít (mặc định bật theo chuẩn)")
        self.channel_check.setChecked(True)
        grid.addWidget(self.channel_check, 7, 0)
        self.channel_d_spin = self._spin(0.0, 10.0, 0.1, 0.0, 2)
        grid.addWidget(qt.QLabel("Đường kính kênh vít D (bắt buộc khi bật)"), 8, 0)
        grid.addWidget(self.channel_d_spin, 8, 1)
        self.emergence_check = qt.QCheckBox("Vát thoát cổ 45° Ti-base (tự động)")
        self.emergence_check.setChecked(False)
        grid.addWidget(self.emergence_check, 9, 0, 1, 2)
        self.reach_combo = qt.QComboBox()
        self.reach_combo.addItem("Ống khói tới đỉnh mão + 1.0 (brief/§7)", "crown_top")
        self.reach_combo.addItem("Ống khói tới đỉnh Ti-base + 1.0 (dossier §4.1)", "tibase_top")
        grid.addWidget(qt.QLabel("Ống khói"), 10, 0)
        grid.addWidget(self.reach_combo, 10, 1, 1, 2)
        self.backend_combo = qt.QComboBox()
        for key, text in (("sdf", "Tạo khối trường khoảng cách (mặc định)"), ("vtk_loop", "Cắt lưới Loop (đối chiếu)"),
                          ("vtk_boolean", "Cắt lưới Boolean (đối chiếu)")):
            self.backend_combo.addItem(text, key)
        grid.addWidget(qt.QLabel("Backend CSG"), 11, 0)
        grid.addWidget(self.backend_combo, 11, 1, 1, 2)
        lay.addLayout(grid)

        row = qt.QHBoxLayout()
        self.margin_preview_btn = qt.QPushButton("Xem trước vòng margin (K21 bám IOS)")
        self.margin_btn = qt.QPushButton("Vẽ đường viền (margin)")
        self.bottom_btn = qt.QPushButton("Tạo đáy mão")
        self.tibase_btn = qt.QPushButton("Tạo mão trên Ti-base")
        self.margin_preview_btn.clicked.connect(lambda _c=False: self._run(self._on_margin_preview))
        self.margin_btn.clicked.connect(lambda _c=False: self._run(self._on_margin))
        self.bottom_btn.clicked.connect(lambda _c=False: self._run(self._on_bottom))
        self.tibase_btn.clicked.connect(lambda _c=False: self._run(self._start_tibase))
        for b in (self.margin_preview_btn, self.margin_btn, self.bottom_btn, self.tibase_btn):
            row.addWidget(b)
        lay.addLayout(row)

        self.margin_preview_label = qt.QLabel("")
        self.margin_preview_label.setWordWrap(True)
        lay.addWidget(self.margin_preview_label)

        self.status_label = qt.QLabel("")
        self.status_label.setWordWrap(True)
        lay.addWidget(self.status_label)
        self.custom_abutment_qc_label = qt.QLabel("")
        if hasattr(self.custom_abutment_qc_label, "setWordWrap"):
            self.custom_abutment_qc_label.setWordWrap(True)
        lay.addWidget(self.custom_abutment_qc_label)
        self.report_text = qt.QPlainTextEdit()
        self.report_text.setReadOnly(True)
        self.report_text.setMinimumHeight(140)
        lay.addWidget(self.report_text)
        self._build_drafts(lay)
        self.widget = box
        self.refresh()

    def _configure_draft_label(self, label: Any) -> None:
        if label is None:
            return
        qt_ns = getattr(qt, "Qt", None)
        if qt_ns is not None and hasattr(label, "setAlignment") and callable(label.setAlignment):
            align_left = getattr(qt_ns, "AlignLeft", None)
            align_top = getattr(qt_ns, "AlignTop", None)
            if align_left is not None and align_top is not None:
                try:
                    label.setAlignment(int(align_left) | int(align_top))
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ProstheticPanel: setAlignment skipped (%s)", type(exc).__name__)
        if hasattr(label, "setWordWrap") and callable(label.setWordWrap):
            label.setWordWrap(True)
        if hasattr(label, "setContentsMargins") and callable(label.setContentsMargins):
            label.setContentsMargins(2, 4, 2, 4)
        if hasattr(label, "setStyleSheet") and callable(label.setStyleSheet):
            label.setStyleSheet("padding: 4px 2px;")
        if hasattr(label, "setMaximumHeight") and callable(label.setMaximumHeight):
            label.setMaximumHeight(16777215)
        sp_cls = getattr(qt, "QSizePolicy", None)
        if sp_cls is not None and hasattr(label, "setSizePolicy") and callable(label.setSizePolicy):
            h_pol = getattr(sp_cls, "Preferred", None)
            v_pol = getattr(sp_cls, "MinimumExpanding", getattr(sp_cls, "Minimum", None))
            if h_pol is not None and v_pol is not None:
                label.setSizePolicy(h_pol, v_pol)

    @staticmethod
    def _measure_draft_label_height(label: Any, clean: str) -> int:
        raw_w = getattr(label, "width", 0)
        try:
            w_val = raw_w() if callable(raw_w) else raw_w
            w_int = int(w_val) if w_val is not None and not isinstance(w_val, bool) else 0
        except (RuntimeError, TypeError, ValueError):
            w_int = 0
        # Inside the 374px rail -> QScrollArea -> draft_box -> pill border/padding (left 4px + 8px*2),
        # real inner text wrap width is ~210-220px. Keep conservative width + vertical pad so wrapped
        # lines NEVER collide with wall_row_widget below.
        avail_w = min(215, max(165, w_int - 28)) if w_int > 20 else 205
        fm_h = 0
        fm_cls = getattr(qt, "QFontMetrics", None)
        qt_ns = getattr(qt, "Qt", None)
        wrap_flag = getattr(qt_ns, "TextWordWrap", None) if qt_ns is not None else None
        raw_font = getattr(label, "font", None)
        if callable(fm_cls) and wrap_flag is not None and raw_font is not None:
            try:
                font_obj = raw_font() if callable(raw_font) else raw_font
                if font_obj is not None:
                    rect = fm_cls(font_obj).boundingRect(
                        0, 0, int(avail_w), 100000, int(wrap_flag), clean
                    )
                    raw_h = getattr(rect, "height", 0)
                    h_val = raw_h() if callable(raw_h) else raw_h
                    h_int = int(h_val) if h_val is not None and not isinstance(h_val, bool) else 0
                    if h_int > 0:
                        fm_h = h_int + 28
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("ProstheticPanel: QFontMetrics height fallback (%s)", type(exc).__name__)
        hfw_h = 0
        hfw_fn = getattr(label, "heightForWidth", None)
        if callable(hfw_fn):
            try:
                raw_hfw = hfw_fn(int(avail_w))
                hfw_int = int(raw_hfw) if raw_hfw is not None and not isinstance(raw_hfw, bool) else 0
                if hfw_int > 0:
                    hfw_h = hfw_int + 24
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("ProstheticPanel: heightForWidth fallback (%s)", type(exc).__name__)
        fallback_h = sum(max(1, (len(p) + 27) // 28) for p in (clean.splitlines() or [""])) * 21 + 26
        return max(30, fm_h, hfw_h, fallback_h)

    def _set_draft_label_text(self, label: Any, text: str, *, style: Optional[str] = None) -> None:
        if label is None:
            return
        clean = str(text or "")
        if hasattr(label, "setText") and callable(label.setText):
            label.setText(clean)
        elif hasattr(label, "clear") and callable(label.clear) and not clean:
            label.clear()
        self._configure_draft_label(label)
        if hasattr(label, "setStyleSheet") and callable(label.setStyleSheet):
            if not clean.strip():
                label.setStyleSheet("")
            elif style is not None:
                label.setStyleSheet(style)
        if hasattr(label, "setMinimumHeight") and callable(label.setMinimumHeight):
            if clean.strip():
                label.setMinimumHeight(self._measure_draft_label_height(label, clean))
            else:
                label.setMinimumHeight(0)
        if hasattr(label, "updateGeometry") and callable(label.updateGeometry):
            label.updateGeometry()
        draft_box = getattr(self, "draft_box", None)
        if draft_box is not None and hasattr(draft_box, "updateGeometry") and callable(draft_box.updateGeometry):
            draft_box.updateGeometry()
        for owner in (draft_box, getattr(self, "widget", None)):
            lay_fn = getattr(owner, "layout", None) if owner is not None else None
            lay = lay_fn() if callable(lay_fn) else None
            if lay is not None and callable(getattr(lay, "activate", None)):
                try:
                    lay.activate()
                except (RuntimeError, TypeError, ValueError) as exc:
                    _LOGGER.debug("ProstheticPanel: draft layout.activate skipped (%s)", type(exc).__name__)
        seen: set[int] = set()
        cur = draft_box if draft_box is not None else getattr(self, "widget", None)
        for _ in range(24):
            if cur is None or id(cur) in seen:
                break
            seen.add(id(cur))
            if hasattr(cur, "updateGeometry") and callable(cur.updateGeometry):
                try:
                    cur.updateGeometry()
                except (RuntimeError, TypeError, ValueError):
                    break
            parent_fn = getattr(cur, "parentWidget", None)
            if not callable(parent_fn):
                break
            try:
                cur = parent_fn()
            except (RuntimeError, TypeError, ValueError):
                break

    def _build_drafts(self, layout):
        import ctk
        from ..logic.demo_case import DEMO_CROWN_BUCCOLINGUAL_MM, DEMO_CROWN_MESIODISTAL_MM

        self.draft_box = ctk.ctkCollapsibleButton()
        self.draft_box.text = "Hình thái mão, va chạm và Mẫu in 3D · NHÁP"
        self.draft_box.collapsed = True
        layout.addWidget(self.draft_box)
        draft_vbox = qt.QVBoxLayout(self.draft_box)
        if hasattr(draft_vbox, "setContentsMargins") and callable(draft_vbox.setContentsMargins):
            draft_vbox.setContentsMargins(6, 6, 6, 8)
        if hasattr(draft_vbox, "setSpacing") and callable(draft_vbox.setSpacing):
            draft_vbox.setSpacing(6)
        note = qt.QLabel("")
        self._set_draft_label_text(
            note,
            "ESTIMATED · Mão, hai răng bên và đối khớp đều là mẫu minh họa. "
            "Khe âm mô phỏng xuyên lấn. Cần bác sĩ xác nhận.",
        )
        draft_vbox.addWidget(note)
        form = qt.QFormLayout()
        self.shape_combo = qt.QComboBox()
        for label, key in (("Hình vuông", "square"), ("Hình bầu dục", "oval"), ("Tam giác", "triangle")):
            self.shape_combo.addItem(label, key)
        form.addRow("Hình thái minh họa", self.shape_combo)
        self.md_spin = self._spin(1, 20, 0.1, DEMO_CROWN_MESIODISTAL_MM)
        self.bl_spin = self._spin(2.7, 25, 0.1, DEMO_CROWN_BUCCOLINGUAL_MM)
        self.height_spin = self._spin(3, 25, 0.1, 8)
        self.proximal_spin = self._spin(-1, 5, 0.005, 0.25)
        self.gap_spin = self._spin(-1, 5, 0.005, -0.02)
        form.addRow("Gần – xa (M-D)", self.md_spin)
        form.addRow("Ngoài – trong (B-L)", self.bl_spin)
        form.addRow("Chiều cao", self.height_spin)
        form.addRow("Khe hai bên minh họa", self.proximal_spin)
        form.addRow("Khe đối khớp minh họa", self.gap_spin)
        draft_vbox.addLayout(form)
        self.collision_btn = qt.QPushButton("Kiểm && giải va chạm mão đơn")
        if hasattr(self.collision_btn, "setMinimumHeight") and callable(self.collision_btn.setMinimumHeight):
            self.collision_btn.setMinimumHeight(28)
        self.collision_btn.clicked.connect(lambda _c=False: self._run(self._start_collision))
        draft_vbox.addWidget(self.collision_btn)
        self.collision_label = qt.QLabel("")
        self._configure_draft_label(self.collision_label)
        draft_vbox.addWidget(self.collision_label)
        self.ci_ratio_label = qt.QLabel("")
        self._configure_draft_label(self.ci_ratio_label)
        draft_vbox.addWidget(self.ci_ratio_label)
        self.shape_combo.connect("currentIndexChanged(int)", self._drop_crown)
        for spin in (self.md_spin, self.bl_spin, self.height_spin, self.gap_spin, self.proximal_spin, self.min_thk_spin):
            spin.connect("valueChanged(double)", self._drop_crown)
        self.wall_spin = self._spin(0., 10., 0.1, 0.)
        self.wall_spin.connect("valueChanged(double)", self._drop_print)
        if hasattr(draft_vbox, "addSpacing") and callable(draft_vbox.addSpacing):
            draft_vbox.addSpacing(14)
        if hasattr(qt, "QWidget") and callable(qt.QWidget):
            self.wall_row_widget = qt.QWidget()
            sp_cls = getattr(qt, "QSizePolicy", None)
            if sp_cls is not None and hasattr(self.wall_row_widget, "setSizePolicy") and callable(self.wall_row_widget.setSizePolicy):
                h_pol = getattr(sp_cls, "Preferred", None)
                v_pol = getattr(sp_cls, "Fixed", None)
                if h_pol is not None and v_pol is not None:
                    self.wall_row_widget.setSizePolicy(h_pol, v_pol)
            if hasattr(self.wall_row_widget, "setMinimumHeight") and callable(self.wall_row_widget.setMinimumHeight):
                self.wall_row_widget.setMinimumHeight(38)
            wall_form = qt.QFormLayout(self.wall_row_widget)
            if hasattr(wall_form, "setContentsMargins") and callable(wall_form.setContentsMargins):
                wall_form.setContentsMargins(0, 2, 0, 2)
            wall_form.addRow("Thành mẫu in (bắt buộc)", self.wall_spin)
            draft_vbox.addWidget(self.wall_row_widget)
        else:
            wall_form = qt.QFormLayout()
            wall_form.addRow("Thành mẫu in (bắt buộc)", self.wall_spin)
            draft_vbox.addLayout(wall_form)
        self.print_btn = qt.QPushButton("Làm rỗng mẫu in && QC")
        if hasattr(self.print_btn, "setMinimumHeight") and callable(self.print_btn.setMinimumHeight):
            self.print_btn.setMinimumHeight(28)
        self.print_btn.clicked.connect(lambda _c=False: self._run(self._on_print))
        draft_vbox.addWidget(self.print_btn)
        self.print_label = qt.QLabel("")
        self._configure_draft_label(self.print_label)
        draft_vbox.addWidget(self.print_label)
        self._print_timer = qt.QTimer(self.draft_box)
        self._print_timer.setInterval(150)
        self._print_timer.timeout.connect(self._finish_print)

    def _registered_mesh(self):
        from ..logic.guide_export_step import mesh_from_model_node

        self.refresh()
        model = self._ios_provider() if self._ios_provider else None
        if (getattr(self.session, "current_step", None) != 6
                or registered_ios_key(model) is None or model.GetScene() is None):
            raise ProstheticStepError("Cần ghép IOS–CBCT ở Bước 4 trước khi tạo nháp")
        self._watch_ios()
        return mesh_from_model_node(model)

    def _hide_ios_3d_for_print(self) -> None:
        """Hide base registered IOS 3D surface and coplanar CBCT teeth 3D segment while keeping 2D MPR slices ON."""
        if getattr(self, "_ios_3d_hidden_by_print", None) is None:
            provider = getattr(self, "_ios_provider", None)
            model = provider() if callable(provider) else None
            if model is not None:
                get_disp = getattr(model, "GetDisplayNode", None)
                disp = get_disp() if callable(get_disp) else None
                if disp is not None and callable(getattr(disp, "SetVisibility3D", None)):
                    prev_vis = True
                    get_vis = getattr(disp, "GetVisibility3D", None)
                    if callable(get_vis):
                        try:
                            prev_vis = bool(get_vis())
                        except Exception:  # noqa: BLE001
                            prev_vis = True
                    if prev_vis:
                        disp.SetVisibility3D(False)
                        self._ios_3d_hidden_by_print = (model, prev_vis)
        if getattr(self, "_teeth_seg_3d_hidden_by_print", None) is None:
            scene = getattr(getattr(self, "session", None), "demo_scene", None)
            seg_node = getattr(scene, "segmentation_node", None) if scene is not None else None
            get_disp = getattr(seg_node, "GetDisplayNode", None) if seg_node is not None else None
            sdisp = get_disp() if callable(get_disp) else None
            set_vis3d = getattr(sdisp, "SetSegmentVisibility3D", None) if sdisp is not None else None
            if callable(set_vis3d):
                get_seg = getattr(seg_node, "GetSegmentation", None)
                seg = get_seg() if callable(get_seg) else None
                get_vis3d = getattr(sdisp, "GetSegmentVisibility3D", None)
                saved_segs: list[tuple[str, bool]] = []
                for sid in ("ivn_lower_teeth", "ivn_upper_teeth"):
                    if seg is not None and callable(getattr(seg, "GetSegment", None)) and seg.GetSegment(sid) is None:
                        continue
                    prev_s = True
                    if callable(get_vis3d):
                        try:
                            prev_s = bool(get_vis3d(sid))
                        except Exception:  # noqa: BLE001
                            prev_s = True
                    if prev_s:
                        try:
                            set_vis3d(sid, False)
                            saved_segs.append((sid, prev_s))
                        except Exception as exc:  # noqa: BLE001
                            _LOGGER.debug("ProstheticPanel: hide teeth segment skipped (%s)", type(exc).__name__)
                if saved_segs:
                    self._teeth_seg_3d_hidden_by_print = (seg_node, tuple(saved_segs))

    def _restore_ios_3d_for_print(self) -> None:
        saved = getattr(self, "_ios_3d_hidden_by_print", None)
        self._ios_3d_hidden_by_print = None
        if saved is not None:
            model, prev_vis = saved
            if model is not None:
                get_scene = getattr(model, "GetScene", None)
                if not (callable(get_scene) and get_scene() is None):
                    get_disp = getattr(model, "GetDisplayNode", None)
                    disp = get_disp() if callable(get_disp) else None
                    if disp is not None and callable(getattr(disp, "SetVisibility3D", None)):
                        disp.SetVisibility3D(bool(prev_vis))
        saved_segs = getattr(self, "_teeth_seg_3d_hidden_by_print", None)
        self._teeth_seg_3d_hidden_by_print = None
        if saved_segs is not None:
            seg_node, items = saved_segs
            if seg_node is not None:
                get_scene = getattr(seg_node, "GetScene", None)
                if not (callable(get_scene) and get_scene() is None):
                    get_disp = getattr(seg_node, "GetDisplayNode", None)
                    sdisp = get_disp() if callable(get_disp) else None
                    set_vis3d = getattr(sdisp, "SetSegmentVisibility3D", None) if sdisp is not None else None
                    if callable(set_vis3d):
                        for sid, prev_s in items:
                            try:
                                set_vis3d(sid, bool(prev_s))
                            except Exception as exc:  # noqa: BLE001
                                _LOGGER.debug("ProstheticPanel: restore teeth segment skipped (%s)", type(exc).__name__)

    def _publish_draft(self, key, v, f, color):
        from ivn.frames import lps_to_ras_points
        from vtkmodules.util.numpy_support import numpy_to_vtk

        # Keep the exact double-precision coordinates that passed QC.
        points = numpy_to_vtk(lps_to_ras_points(v), deep=True)
        node = publish_mesh(v, f, name=f"ImplantVN_{key}_DRAFT", color_rgb=color)
        self._draft_nodes[key] = node
        try:
            node.SetSaveWithScene(False)
            node.GetPolyData().GetPoints().SetData(points)
            node.GetPolyData().Modified()
            node.SetAttribute("ImplantVN.Provenance", "ESTIMATED · NHÁP · cần bác sĩ xác nhận")
            display = node.GetDisplayNode()
            if display is not None:
                display.SetSaveWithScene(False)
            if str(key).lower() in ("print", "printmodel"):
                self._hide_ios_3d_for_print()
        except Exception:
            self._remove_draft(key)
            raise

    def _ensure_fast_worker(self) -> ThreadPoolExecutor:
        worker = getattr(self, "_fast_worker", None)
        if worker is None:
            worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ivn-prosthetic-fast")
            self._fast_worker = worker
        return worker

    def _start_fast_timer(self, kind: str) -> None:
        if not (_HAS_QT and hasattr(qt, "QTimer")):
            return
        attr = f"_{kind}_timer"
        timer = getattr(self, attr, None)
        if timer is None:
            parent = self.widget if getattr(self, "widget", None) is not None else None
            timer = qt.QTimer(parent) if parent is not None else qt.QTimer()
            timer.setInterval(_FAST_POLL_MS)
            cb = self._poll_tibase if kind == "tibase" else self._poll_collision
            timer.timeout.connect(cb)
            setattr(self, attr, timer)
        timer.start()

    def _restore_tibase_busy_label(self) -> None:
        prev = getattr(self, "_tibase_prev_qc_text", None)
        self._tibase_prev_qc_text = None
        if prev is not None:
            qc_label = getattr(self, "custom_abutment_qc_label", None)
            if qc_label is not None and hasattr(qc_label, "setText"):
                qc_label.setText(prev)

    def _restore_collision_busy_label(self) -> None:
        prev = getattr(self, "_collision_prev_label_text", None)
        self._collision_prev_label_text = None
        if prev is not None:
            collision_label = getattr(self, "collision_label", None)
            if collision_label is not None and hasattr(collision_label, "setText"):
                self._set_draft_label_text(collision_label, prev)

    def _invalidate_tibase_job(self) -> bool:
        was_busy = bool(getattr(self, "tibase_busy", False)) or getattr(self, "_tibase_future", None) is not None
        self._tibase_gen = int(getattr(self, "_tibase_gen", 0)) + 1
        fut = getattr(self, "_tibase_future", None)
        self._tibase_future = None
        self._tibase_job = None
        self.tibase_busy = False
        timer = getattr(self, "_tibase_timer", None)
        if timer is not None and hasattr(timer, "stop"):
            timer.stop()
        if fut is not None:
            try:
                fut.cancel()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("ProstheticPanel._invalidate_tibase_job: cancel skipped (%s)", type(exc).__name__)
        _set_btn_enabled(getattr(self, "tibase_btn", None), True)
        self._restore_tibase_busy_label()
        return was_busy

    def _invalidate_collision_job(self) -> bool:
        was_busy = bool(getattr(self, "collision_busy", False)) or getattr(self, "_collision_future", None) is not None
        self._collision_gen = int(getattr(self, "_collision_gen", 0)) + 1
        fut = getattr(self, "_collision_future", None)
        self._collision_future = None
        self._collision_job = None
        self.collision_busy = False
        timer = getattr(self, "_collision_timer", None)
        if timer is not None and hasattr(timer, "stop"):
            timer.stop()
        if fut is not None:
            try:
                fut.cancel()
            except Exception as exc:  # noqa: BLE001
                _LOGGER.debug("ProstheticPanel._invalidate_collision_job: cancel skipped (%s)", type(exc).__name__)
        _set_btn_enabled(getattr(self, "collision_btn", None), True)
        self._restore_collision_busy_label()
        return was_busy

    def cancel_tibase(self, *_args: Any) -> None:
        """Hủy tác vụ tạo mão trên Ti-base đang chạy; giữ nguyên _tibase_node và ReviewGraph."""
        was_busy = self._invalidate_tibase_job()
        if was_busy:
            self._show("Đã hủy tạo mão trên Ti-base.", _WARN_STYLE)
            shell_refresh = getattr(self, "_shell_refresh", None)
            if callable(shell_refresh):
                shell_refresh()

    def cancel_collision(self, *_args: Any) -> None:
        """Hủy tác vụ kiểm & giải va chạm đang chạy; giữ nguyên CrownContact và ReviewGraph."""
        was_busy = self._invalidate_collision_job()
        if was_busy:
            self._show("Đã hủy kiểm & giải va chạm mão đơn.", _WARN_STYLE)
            shell_refresh = getattr(self, "_shell_refresh", None)
            if callable(shell_refresh):
                shell_refresh()

    def wait_tibase(self, timeout_s: float = 60.0) -> Any:
        """Chờ tác vụ tạo mão trên Ti-base hoàn tất (bơm Qt processEvents)."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while self.tibase_busy or getattr(self, "_tibase_future", None) is not None:
            slicer_mod = sys.modules.get("slicer")
            app = getattr(slicer_mod, "app", None) if slicer_mod is not None else None
            if app is not None and hasattr(app, "processEvents"):
                app.processEvents()
            self._poll_tibase()
            if not (self.tibase_busy or getattr(self, "_tibase_future", None) is not None) or time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        presenter = getattr(self, "presenter", None)
        state = getattr(presenter, "state", None) if presenter is not None else None
        return getattr(state, "crown_tibase", None) if state is not None else None

    def wait_collision(self, timeout_s: float = 60.0) -> Any:
        """Chờ tác vụ kiểm & giải va chạm mão đơn hoàn tất (bơm Qt processEvents)."""
        deadline = time.monotonic() + max(0.0, float(timeout_s))
        while self.collision_busy or getattr(self, "_collision_future", None) is not None:
            slicer_mod = sys.modules.get("slicer")
            app = getattr(slicer_mod, "app", None) if slicer_mod is not None else None
            if app is not None and hasattr(app, "processEvents"):
                app.processEvents()
            self._poll_collision()
            if not (self.collision_busy or getattr(self, "_collision_future", None) is not None) or time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        return self.last_collision

    def _collision_job_key(self) -> tuple:
        shape_combo = getattr(self, "shape_combo", None)
        shape_data = getattr(shape_combo, "currentData", None) if shape_combo is not None else None
        def _spin_val(name: str) -> Any:
            sp = getattr(self, name, None)
            return float(sp.value) if sp is not None else None
        return (
            self._input_key(),
            shape_data,
            _spin_val("md_spin"),
            _spin_val("bl_spin"),
            _spin_val("height_spin"),
            _spin_val("gap_spin"),
            _spin_val("proximal_spin"),
            _spin_val("min_thk_spin"),
        )

    def _tibase_job_key(self) -> tuple:
        combos = getattr(self, "combos", None) or {}
        def _combo_node(label: str) -> Any:
            cb = combos.get(label)
            return cb.currentNode() if cb is not None and hasattr(cb, "currentNode") else None
        def _spin_val(name: str) -> Any:
            sp = getattr(self, name, None)
            return float(sp.value) if sp is not None else None
        def _check_val(name: str) -> bool:
            ck = getattr(self, name, None)
            return bool(ck.isChecked()) if ck is not None and hasattr(ck, "isChecked") else False
        reach_cb = getattr(self, "reach_combo", None)
        backend_cb = getattr(self, "backend_combo", None)
        return (
            self._input_key(),
            _node_key(_combo_node("Mão ngoài (model kín)")),
            _node_key(_combo_node("Ti-base (model kín)")),
            _node_key(_combo_node("Trục (đường 2 điểm: gốc → hướng +)")),
            _spin_val("cement_spin"),
            _spin_val("min_thk_spin"),
            _check_val("channel_check"),
            _spin_val("channel_d_spin"),
            _check_val("emergence_check"),
            getattr(reach_cb, "currentData", None) if reach_cb is not None else None,
            getattr(backend_cb, "currentData", None) if backend_cb is not None else None,
        )

    def _prep_collision(self, *, for_async: bool) -> dict:
        import numpy as np

        v, _ = self._registered_mesh()
        pose = self.session.current_real_pose()
        if pose is None:
            raise ProstheticStepError("Đặt vị trí implant ở Bước 7 trước khi tạo mão")
        raw_fdi_confirmed = getattr(self.session, "real_fdi_confirmed", None)
        fdi_confirmed = raw_fdi_confirmed is not None
        site = int(raw_fdi_confirmed or (46 if self.session.demo_bundle.pathway == "mandible" else 16))
        rg = getattr(getattr(self.session, "gate", None), "graph", None)
        live_rg = rg if type(rg) is _REVIEW_GRAPH_CLS else None
        return {
            "ios_v": np.array(v, dtype=np.float64, copy=True),
            "pose_snap": _snapshot_pose(pose),
            "raw_pose": None if for_async else pose,
            "site": site,
            "fdi_confirmed": fdi_confirmed,
            "shape": self.shape_combo.currentData,
            "shape_text": str(self.shape_combo.currentText),
            "md_mm": float(self.md_spin.value),
            "bl_mm": float(self.bl_spin.value),
            "height_mm": float(self.height_spin.value),
            "opposing_gap_mm": float(self.gap_spin.value),
            "proximal_gap_mm": float(self.proximal_spin.value),
            "min_wall_mm": float(self.min_thk_spin.value),
            "preset_path": self._ci_ratio_qc_preset_path,
            "live_rg": live_rg,
            "job_key": self._collision_job_key() if for_async else None,
            "gen": int(getattr(self, "_collision_gen", 0)),
        }

    def _publish_collision(self, job: dict, payload: dict, *, is_async: bool) -> None:
        if is_async:
            if (
                job["gen"] != int(getattr(self, "_collision_gen", 0))
                or getattr(self.session, "current_step", None) != 6
                or getattr(getattr(self.session, "gate", None), "graph", None) is not job["live_rg"]
                or self._collision_job_key() != job["job_key"]
            ):
                self._show(_STALE_INPUTS_TEXT, _WARN_STYLE)
                return
        result = payload["result"]
        ci_bundle = payload["ci_bundle"]
        ci_error = payload["ci_error"]
        if is_async and ci_bundle is not None and job["live_rg"] is not None:
            try:
                ci_bundle = dict(ci_bundle)
                ci_bundle["diagnostics"] = crown_implant_ratio_diagnostics(
                    ci_bundle["qc"],
                    case_tag=ci_bundle["diagnostics"]["case_tag"],
                    review_graph=job["live_rg"],
                )
            except Exception:  # noqa: BLE001 - fail-closed QC must never discard CrownContact or echo raw exception
                ci_bundle = None
                ci_error = "QC_UNAVAILABLE"
        old_crown = self._draft_nodes.get("CrownContact") if is_async else None
        self._publish_draft("CrownContact", result.crown_vertices, result.crown_faces, _COLOR_CROWN)
        if old_crown is not None and old_crown is not self._draft_nodes.get("CrownContact"):
            old_scene = old_crown.GetScene() if getattr(old_crown, "GetScene", None) is not None else None
            if old_scene is not None:
                old_display = old_crown.GetDisplayNode() if getattr(old_crown, "GetDisplayNode", None) is not None else None
                old_scene.RemoveNode(old_crown)
                if old_display is not None and old_display.GetScene() is not None:
                    old_scene.RemoveNode(old_display)
        self.last_collision = result
        qc = result.qc_reports["collision"]
        collision_label = getattr(self, "collision_label", None)
        if collision_label is not None:
            self._set_draft_label_text(
                collision_label,
                f"ESTIMATED · {job['shape_text']} · {len(qc['modes'])} bước · "
                f"dịch {qc['translation_mm']:.3f} mm · co M-D {100 * qc['shrink_fraction']:.2f}%. "
                "Khe minh họa gần / xa / đối khớp "
                f"{result.mesial_contact.min_signed_distance_mm:.3f} / "
                f"{result.distal_contact.min_signed_distance_mm:.3f} / "
                f"{result.occlusal_contact.min_signed_distance_mm:.3f} mm.",
                style=_DRAFT_PASS_STYLE,
            )
        if ci_bundle is not None and ci_error is None:
            ci_txt = format_crown_implant_ratio_qc_status(ci_bundle)
            ci_status = ci_bundle["diagnostics"]["status"]
            ci_src = ci_bundle["preset_source"]
            self.last_ci_ratio_qc = ci_bundle["qc"]
            self.last_ci_ratio_diagnostics = ci_bundle["diagnostics"]
            self.ci_ratio_qc_error = None
        else:
            self.last_ci_ratio_qc = None
            self.last_ci_ratio_diagnostics = None
            self.ci_ratio_qc_error = "QC_UNAVAILABLE"
            ci_txt = format_crown_implant_ratio_qc_status(None, error_code="QC_UNAVAILABLE")
            ci_status = "UNKNOWN"
            ci_src = "unknown"
        node = self._draft_nodes.get("CrownContact")
        if node is not None and callable(getattr(node, "SetAttribute", None)):
            try:
                node.SetAttribute("ImplantVN.CrownImplantRatioStatus", str(ci_status))
                node.SetAttribute("ImplantVN.CrownImplantPresetSource", str(ci_src))
            except Exception:  # noqa: BLE001 - MRML metadata failure must not abort Step 6 draft or lose QC state
                _LOGGER.debug("ProstheticPanel._publish_collision: SetAttribute skipped")
        if self.ci_ratio_label is not None:
            ci_style = _DRAFT_PASS_STYLE if ci_status == "PASS" else (_ERR_STYLE if ci_status == "FAIL" else _WARN_STYLE)
            self._set_draft_label_text(self.ci_ratio_label, _localize_prosthetic_qc_text_vi(ci_txt), style=ci_style)
        if ci_status == "PASS":
            ci_src_vi = _localize_prosthetic_qc_text_vi(str(ci_src))
            self._show(
                f"Mão minh họa · QC C-I PASS · nguồn {ci_src_vi} · ESTIMATED · không đánh giá khớp cắn thật, cần bác sĩ xác nhận.",
                _DRAFT_PASS_STYLE,
            )
        else:
            self._show(
                f"Mão minh họa · QC C-I {ci_status} · ESTIMATED · không đánh giá khớp cắn thật, cần bác sĩ xác nhận.",
                _ERR_STYLE,
            )
        if is_async:
            reveal_widget_in_scroll(
                getattr(self, "ci_ratio_label", None) or getattr(self, "collision_label", None),
                guard=lambda: getattr(self.session, "current_step", None) == 6,
            )

    def _on_collision(self):
        self._drop_crown()
        job = self._prep_collision(for_async=False)
        result = solve_draft_crown(
            job["raw_pose"], job["ios_v"], site_fdi=job["site"], shape=job["shape"],
            md_mm=job["md_mm"], bl_mm=job["bl_mm"], height_mm=job["height_mm"],
            opposing_gap_mm=job["opposing_gap_mm"], proximal_gap_mm=job["proximal_gap_mm"],
            min_wall_mm=job["min_wall_mm"])
        ci_bundle, ci_error = _eval_collision_qc_payload(job, result, review_graph=job["live_rg"])
        self._publish_collision(job, {"result": result, "ci_bundle": ci_bundle, "ci_error": ci_error}, is_async=False)

    def _start_collision(self) -> None:
        self._invalidate_collision_job()
        job = self._prep_collision(for_async=True)
        self._collision_gen = int(getattr(self, "_collision_gen", 0)) + 1
        job["gen"] = self._collision_gen
        worker_job = {
            k: v
            for k, v in job.items()
            if k not in ("raw_pose", "live_rg", "job_key", "gen")
        }
        worker = self._ensure_fast_worker()
        self._collision_future = worker.submit(_compute_collision_job, worker_job)
        self._collision_job = job
        self.collision_busy = True
        _set_btn_enabled(getattr(self, "collision_btn", None), False)
        collision_label = getattr(self, "collision_label", None)
        if collision_label is not None and hasattr(collision_label, "setText"):
            self._collision_prev_label_text = str(getattr(collision_label, "text", "") or "")
            collision_label.setText(_BUSY_COLLISION_TEXT)
        self._show(_BUSY_COLLISION_TEXT, _WARN_STYLE)
        self._start_fast_timer("collision")

    def _poll_collision(self) -> None:
        future = getattr(self, "_collision_future", None)
        job = getattr(self, "_collision_job", None)
        if future is None or job is None:
            self.collision_busy = False
            timer = getattr(self, "_collision_timer", None)
            if timer is not None and hasattr(timer, "stop"):
                timer.stop()
            _set_btn_enabled(getattr(self, "collision_btn", None), True)
            self._restore_collision_busy_label()
            return
        if not future.done():
            return
        self._collision_future = None
        self._collision_job = None
        self.collision_busy = False
        timer = getattr(self, "_collision_timer", None)
        if timer is not None and hasattr(timer, "stop"):
            timer.stop()
        _set_btn_enabled(getattr(self, "collision_btn", None), True)
        if (
            job["gen"] != int(getattr(self, "_collision_gen", 0))
            or getattr(self.session, "current_step", None) != 6
            or getattr(getattr(self.session, "gate", None), "graph", None) is not job["live_rg"]
            or self._collision_job_key() != job["job_key"]
        ):
            self._restore_collision_busy_label()
            self._show(_STALE_INPUTS_TEXT, _WARN_STYLE)
            return
        try:
            payload = future.result()
        except ProstheticStepError as exc:
            self._restore_collision_busy_label()
            self._show(f"Lỗi (fail closed): {exc}", _ERR_STYLE)
            return
        except Exception as exc:  # noqa: BLE001 - UI không được sập; lỗi bất ngờ vẫn chặn kết quả
            self._restore_collision_busy_label()
            self._show(f"Lỗi không mong đợi (kết quả bị từ chối): {type(exc).__name__}: {exc}", _ERR_STYLE)
            return
        self._collision_prev_label_text = None
        self._publish_collision(job, payload, is_async=True)
        shell_refresh = getattr(self, "_shell_refresh", None)
        if callable(shell_refresh):
            shell_refresh()

    def _on_print(self):
        self._drop_print()
        if self.wall_spin.value <= 0:
            raise ProstheticStepError("Nhập bề dày thành mẫu in lớn hơn 0")
        v, f = self._registered_mesh()
        if self._worker is None:
            self._worker = ThreadPoolExecutor(max_workers=1)
        # Worker receives independent NumPy arrays only. Publication is on Qt.
        self._print_future = self._worker.submit(draft_print_model, v.copy(), f.copy(), self.wall_spin.value)
        self.print_btn.enabled = False
        self.print_label.setText("Đang làm rỗng IOS và kiểm toàn bộ lưới…")
        self._print_timer.start()

    def _finish_print(self):
        future = self._print_future
        if future is None or not future.done():
            return
        self._drop_print()
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            return
        try:
            model = future.result()
            self._publish_draft("PrintModel", model.vertices_lps, model.faces, (0.35, 0.76, 0.94))
            qc = getattr(model, "readiness_qc", None)
            qc_status = qc.overall_status if qc is not None else "UNKNOWN"
            failed_checks = tuple(qc.failed_checks) if qc is not None else ()
            preset_source = getattr(model, "readiness_preset_source", None) or "unknown"
            node = self._draft_nodes.get("PrintModel")
            if node is not None and getattr(node, "SetAttribute", None) is not None:
                node.SetAttribute("ImplantVN.PrintReadinessStatus", str(qc_status))
                node.SetAttribute("ImplantVN.PresetSource", str(preset_source))
        except Exception as exc:
            self._drop_print()
            self._show(f"Từ chối mẫu in · {exc}", _ERR_STYLE)
            return
        self.last_print = model
        t = model.topology
        qc_detail = f" (lỗi: {', '.join(failed_checks)})" if failed_checks else ""
        qc_summary = (
            f" QC in rỗng: {qc_status}{qc_detail} · "
            f"nguồn {preset_source} · cần bác sĩ xác nhận={bool(model.requires_doctor_confirmation)}."
        )
        if self.print_label is not None:
            topo_txt = (
                f"lưới kín hợp lệ (Euler {t.euler_characteristic})"
                if t.euler_characteristic == 2
                else f"Euler {t.euler_characteristic}"
            )
            print_style = _DRAFT_PASS_STYLE if qc_status == "PASS" else (_ERR_STYLE if qc_status == "FAIL" else _WARN_STYLE)
            self._set_draft_label_text(
                self.print_label,
                f"ESTIMATED · {topo_txt} · {t.n_components} mảnh · "
                f"{model.self_intersections} tự giao · {t.surface_area:.1f} mm² · {t.signed_volume:.1f} mm³. "
                f"Thành yêu cầu {model.wall_mm:.2f} mm, nhỏ nhất lấy mẫu {model.min_wall_mm:.3f} mm. "
                f"Lỗ thoát Ø{2*model.drain_radius_mm:.2f} mm. Đã bỏ {model.removed_scan_faces} mặt IOS, "
                "chiếu mặt nhai và lấp vùng lẹm. Chỉ xem nháp." + qc_summary,
                style=print_style,
            )
        preset_src_vi = _localize_prosthetic_qc_text_vi(str(preset_source))
        qc_detail_vi = _localize_prosthetic_qc_text_vi(qc_detail)
        if qc_status != "PASS":
            self._show(
                f"QC mẫu in {qc_status}{qc_detail_vi} · nguồn {preset_src_vi} · ESTIMATED · chỉ xem nháp, cần bác sĩ xác nhận.",
                _ERR_STYLE,
            )
        else:
            warning = "Thành lấy mẫu mỏng hơn yêu cầu. " if model.min_wall_mm < model.wall_mm else ""
            self._show(
                warning + f"Mẫu in · QC {qc_status} · nguồn {preset_src_vi} · ESTIMATED · cần bác sĩ xác nhận.",
                _WARN_STYLE,
            )
        reveal_widget_in_scroll(
            getattr(self, "print_label", None),
            guard=lambda: getattr(self.session, "current_step", None) == 6,
        )

    def _remove_draft(self, key):
        node = self._draft_nodes.pop(key, None)
        if node is not None and node.GetScene() is not None:
            scene, display = node.GetScene(), node.GetDisplayNode()
            scene.RemoveNode(node)
            if display is not None and display.GetScene() is not None:
                scene.RemoveNode(display)
        if str(key).lower() in ("print", "printmodel"):
            self._restore_ios_3d_for_print()

    def _drop_crown(self, *_args):
        self._invalidate_collision_job()
        self._remove_draft("CrownContact")
        self.last_collision = None
        self.last_ci_ratio_qc = None
        self.last_ci_ratio_diagnostics = None
        self.ci_ratio_qc_error = None
        if self._print_timer is not None:
            self._set_draft_label_text(self.collision_label, "")
        if self.ci_ratio_label is not None:
            self._set_draft_label_text(self.ci_ratio_label, "")

    def _drop_print(self, *_args):
        if self._print_timer is not None:
            self._print_timer.stop()
            self.print_btn.enabled = True
            self._set_draft_label_text(self.print_label, "")
        if self._print_future is not None:
            self._print_future.cancel()
            self._print_future = None
        self._remove_draft("PrintModel")
        self._restore_ios_3d_for_print()
        self.last_print = None

    def _drop_custom_abutment_qc(self, *_args) -> None:
        self._invalidate_tibase_job()
        self.last_custom_abutment_qc = None
        self.last_custom_abutment_diagnostics = None
        self.custom_abutment_qc_error = None
        if self.custom_abutment_qc_label is not None:
            self.custom_abutment_qc_label.clear()
            if hasattr(self.custom_abutment_qc_label, "setStyleSheet"):
                self.custom_abutment_qc_label.setStyleSheet("")

    def _registered_ios_gingival_mesh(self) -> Optional[tuple]:
        from ..logic.guide_export_step import mesh_from_model_node

        model = self._ios_provider() if self._ios_provider is not None else None
        if model is None or registered_ios_key(model) is None or model.GetScene() is None:
            return None
        return mesh_from_model_node(model)

    # --- hành động ---
    def _selected(self, label: str) -> Any:
        return self.combos[label].currentNode()

    def _run(self, action: Callable[[], None]) -> None:
        try:
            action()
        except ProstheticStepError as exc:
            self._show(f"Lỗi (fail closed): {exc}", _ERR_STYLE)
        except Exception as exc:  # noqa: BLE001 - UI không được sập; lỗi bất ngờ vẫn chặn kết quả
            self._show(f"Lỗi không mong đợi (kết quả bị từ chối): {type(exc).__name__}: {exc}", _ERR_STYLE)

    def _load_common(self) -> None:
        axis_node = self._selected("Trục (đường 2 điểm: gốc → hướng +)")
        pts = extract_points_from_markups(axis_node, min_points=2)
        axis, origin = axis_from_points(pts[0], pts[1])
        self.presenter.set_axis(axis, origin)

    def _margin_surface_mesh(self):
        if getattr(self.session, "current_step", None) != 6:
            raise ProstheticStepError("Chỉ xem trước vòng margin ở Bước 6")
        prep_combo = self.combos.get("Mesh trụ mài (model)")
        prep_node = prep_combo.currentNode() if prep_combo is not None else None
        if prep_node is not None:
            return extract_mesh_from_model_node(prep_node)
        return self._registered_mesh()

    def _stop_margin_timer(self) -> None:
        self._margin_timer_gen += 1
        self._margin_pending_sync = False
        timer, self._margin_timer = self._margin_timer, None
        if timer is not None:
            try:
                timer.stop()
            finally:
                delete_later = getattr(timer, "deleteLater", None)
                if callable(delete_later):
                    delete_later()

    def _schedule_margin_sync(self) -> None:
        self._stop_margin_timer()
        self._margin_pending_sync = True
        factory = self._margin_timer_factory
        if factory is None:
            self._on_margin_timer_timeout(self._margin_timer_gen)
            return
        generation = self._margin_timer_gen
        timer = self._margin_timer = factory()
        timer.setSingleShot(True)
        timer.timeout.connect(partial(self._on_margin_timer_timeout, generation))
        timer.start(self._margin_debounce_ms)

    def _on_margin_timer_timeout(self, generation: int) -> None:
        if generation != self._margin_timer_gen or not self._margin_pending_sync:
            return
        self._stop_margin_timer()
        if self._margin_dragging or self._margin_control_node is None:
            return
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            self._drop_margin_preview()
            return
        self._run_margin_sync()

    def _watch_margin(self, node: Any) -> None:
        self._unwatch_margin()
        self._margin_control_node = node
        if node is None:
            return
        seen: list = []
        for attr in _MARGIN_NODE_EVENTS:
            event = getattr(node, attr, None)
            if event is not None and event not in seen:
                seen.append(event)
                cb = partial(self._on_margin_node_event, attr)
                self._margin_observers.append((node, node.AddObserver(event, cb)))

    def _unwatch_margin(self) -> None:
        self._margin_dragging = False
        self._stop_margin_timer()
        for node, tag in self._margin_observers:
            node.RemoveObserver(tag)
        self._margin_observers.clear()
        self._margin_last_pts_key = None

    def _remove_margin_preview_node(self) -> None:
        node = self._margin_preview_node
        self._margin_preview_node = None
        if node is not None and node.GetScene() is not None:
            scene = node.GetScene()
            display = node.GetDisplayNode() if getattr(node, "GetDisplayNode", None) is not None else None
            scene.RemoveNode(node)
            if display is not None and display.GetScene() is not None:
                scene.RemoveNode(display)

    def _drop_margin_preview(self, *, remove_owned_control: bool = False) -> None:
        self._unwatch_margin()
        self._remove_margin_preview_node()
        if remove_owned_control:
            ctrl = self._margin_owned_control_node
            self._margin_owned_control_node = None
            if ctrl is not None and ctrl.GetScene() is not None:
                scene = ctrl.GetScene()
                display = ctrl.GetDisplayNode() if getattr(ctrl, "GetDisplayNode", None) is not None else None
                scene.RemoveNode(ctrl)
                if display is not None and display.GetScene() is not None:
                    scene.RemoveNode(display)
        self._margin_control_node = None
        self.last_margin_preview = None
        self.presenter.state.margin_preview = None
        if self.margin_preview_label is not None:
            self.margin_preview_label.clear()

    def _sync_margin_preview(self, *, force: bool = False) -> Optional[MarginPreviewResult]:
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            self._drop_margin_preview()
            return None
        ctrl = self._margin_control_node
        if ctrl is None:
            return None
        if int(ctrl.GetNumberOfControlPoints()) < 3:
            self._remove_margin_preview_node()
            self.last_margin_preview = None
            self.presenter.state.margin_preview = None
            self._margin_last_pts_key = None
            if self.margin_preview_label is not None:
                self.margin_preview_label.setText("Đặt ít nhất 3 mốc trên mặt IOS/trụ mài để xem trước vòng margin K21.")
            return None
        pts_lps = extract_points_from_markups(ctrl, min_points=3)
        pts_key = pts_lps.tobytes()
        if not force and pts_key == self._margin_last_pts_key and self._margin_preview_node is not None:
            return self.last_margin_preview
        v, f = self._margin_surface_mesh()
        res = self.presenter.preview_margin_curve(pts_lps, vertices=v, faces=f)
        preview = publish_closed_curve(
            res.curve_points_lps,
            name="ImplantVN_MarginPreview_DRAFT",
            color_rgb=_COLOR_MARGIN,
            node=self._margin_preview_node,
            save_with_scene=False,
        )
        if getattr(preview, "SetLocked", None) is not None:
            preview.SetLocked(True)
        self._margin_preview_node = preview
        self._margin_last_pts_key = pts_key
        self.last_margin_preview = res
        summary = (
            f"ESTIMATED · vòng margin K21 ({len(res.vertex_ids)} đỉnh, chu vi {res.total_length_mm:.2f} mm"
            + (f", CẢNH BÁO mặt gấp gắt {res.max_dihedral_deg:.1f}°" if res.steep_surface_warning else "")
            + ") · kéo mốc để cập nhật trực tiếp."
        )
        if self.margin_preview_label is not None:
            self.margin_preview_label.setText(summary)
        self._show(summary, _WARN_STYLE if res.steep_surface_warning else _OK_STYLE)
        return res

    def _run_margin_sync(self, *, force: bool = False) -> Optional[MarginPreviewResult]:
        if self._updating_margin_preview:
            return self.last_margin_preview
        self._updating_margin_preview = True
        try:
            return self._sync_margin_preview(force=force)
        except ProstheticStepError as exc:
            self._remove_margin_preview_node()
            self.last_margin_preview = None
            self._margin_last_pts_key = None
            self._show(f"Lỗi xem trước margin (fail closed): {exc}", _ERR_STYLE)
            return None
        except Exception as exc:  # noqa: BLE001
            self._remove_margin_preview_node()
            self.last_margin_preview = None
            self._margin_last_pts_key = None
            self._show(f"Lỗi không mong đợi khi xem trước margin: {type(exc).__name__}: {exc}", _ERR_STYLE)
            return None
        finally:
            self._updating_margin_preview = False

    def flush_margin_preview(self, *, force: bool = False) -> Optional[MarginPreviewResult]:
        """Cập nhật vòng margin đồng bộ ngay lập tức (dùng cho headless/unit-test hoặc chốt sau kéo)."""
        self._margin_dragging = False
        self._stop_margin_timer()
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            self._drop_margin_preview()
            return None
        return self._run_margin_sync(force=force)

    def _on_margin_node_event(self, event_name: str, *_args: Any) -> None:
        if self._updating_margin_preview:
            return
        if getattr(self.session, "current_step", None) != 6 or self._input_key() != self._inputs:
            self._drop_margin_preview()
            return
        if event_name == "PointStartInteractionEvent":
            self._margin_dragging = True
            self._stop_margin_timer()
            if self.margin_preview_label is not None:
                self.margin_preview_label.setText("Đang kéo mốc margin… thả chuột để tính lại vòng K21.")
            return
        if event_name == "PointEndInteractionEvent":
            self._margin_dragging = False
            self._stop_margin_timer()
            self._run_margin_sync()
            return
        if self._margin_dragging:
            self._margin_pending_sync = True
            return
        if self._margin_timer_factory is not None:
            self._schedule_margin_sync()
            return
        self._run_margin_sync()

    def _on_margin_control_changed(self, *_args: Any) -> None:
        self._on_margin_node_event("PointModifiedEvent", *_args)

    def _on_margin_preview(self) -> None:
        self.refresh()
        if getattr(self.session, "current_step", None) != 6:
            raise ProstheticStepError("Chỉ xem trước vòng margin ở Bước 6")
        combo = self.combos.get("Điểm margin (markups, theo thứ tự quanh vòng)")
        ctrl = combo.currentNode() if combo is not None else self._margin_control_node
        if ctrl is None:
            try:
                import slicer  # type: ignore
            except Exception as exc:  # noqa: BLE001
                raise ProstheticStepError(f"Cần chọn node markups margin hoặc runtime Slicer: {exc}") from exc
            ctrl = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", "ImplantVN_MarginControl_DRAFT")
            if getattr(ctrl, "SetSaveWithScene", None) is not None:
                ctrl.SetSaveWithScene(False)
            if getattr(ctrl, "SetAttribute", None) is not None:
                ctrl.SetAttribute("ImplantVN.Provenance", PROSTHETIC_LABELS_VI)
            self._margin_owned_control_node = ctrl
            if combo is not None and getattr(combo, "setCurrentNode", None) is not None:
                combo.setCurrentNode(ctrl)
        self._margin_surface_mesh()
        self._watch_margin(ctrl)
        self._updating_margin_preview = True
        try:
            self._sync_margin_preview(force=True)
        finally:
            self._updating_margin_preview = False

    def _on_margin(self) -> None:
        v, f = extract_mesh_from_model_node(self._selected("Mesh trụ mài (model)"))
        self.presenter.set_prep_mesh(v, f)
        self.presenter.set_control_points(extract_points_from_markups(
            self._selected("Điểm margin (markups, theo thứ tự quanh vòng)"), min_points=1))
        self._load_common()
        res = self.presenter.trace_margin(cement_spacer_mm=self.cement_spin.value)
        pts = res.points
        self._nodes.append(publish_mesh(*_polyline_tube(pts), name="ImplantVN_Margin_DRAFT", color_rgb=_COLOR_MARGIN))
        self._show("Đã vẽ đường viền (nháp).", _OK_STYLE)

    def _on_bottom(self) -> None:
        res = self.presenter.build_crown_bottom(cement_spacer_mm=self.cement_spin.value)
        self._nodes.append(publish_mesh(res.vertices, res.faces, name="ImplantVN_CrownBottom_DRAFT", color_rgb=_COLOR_BOTTOM, opacity=0.8))
        self._show("Đã tạo đáy mão (nháp).", _OK_STYLE)

    def _prep_tibase(self, *, for_async: bool) -> dict:
        import numpy as np

        self.refresh()
        if for_async and getattr(self.session, "current_step", None) != 6:
            raise ProstheticStepError("Chỉ tạo mão trên Ti-base ở Bước 6")
        crown = self._selected("Mão ngoài (model kín)")
        tibase = self._selected("Ti-base (model kín)")
        manual_axis = self._selected("Trục (đường 2 điểm: gốc → hướng +)")
        auto = bool(
            self.session.demo_mode and self.session.is_real_case() and any(
                node is None for node in (crown, tibase, manual_axis)
            )
        )
        pose = None
        pose_snap = None
        ios_v = None
        site = None
        cv = cf = tv = tf = None
        cached_gingival_mesh = None
        axis_lps = None
        axis_origin_lps = None
        if auto:
            from ..logic.guide_export_step import mesh_from_model_node

            pose = self.session.current_real_pose()
            if pose is None:
                raise ProstheticStepError("Mở Bước 7 để đặt vị trí implant trước khi tạo mão")
            if manual_axis is not None:
                pts = extract_points_from_markups(manual_axis, min_points=2)
                ax, org = axis_from_points(pts[0], pts[1])
                axis_lps = np.array(ax, dtype=np.float64, copy=True)
                axis_norm = float(np.linalg.norm(axis_lps))
                if not np.all(np.isfinite(axis_lps)) or axis_norm < 1e-9:
                    raise ProstheticStepError("trục: cần vectơ khác 0 và gốc 3D hữu hạn")
                axis_lps = axis_lps / axis_norm
                axis_origin_lps = np.array(org, dtype=np.float64, copy=True)
                if not for_async:
                    self.presenter.set_axis(axis_lps, axis_origin_lps)
                    state = self.presenter.state
                    pose = pose.replaced(platform_lps=state.axis_origin_lps, axis_lps=-state.axis_lps)
                pose_snap = _PoseSnapshot(
                    platform_lps=tuple(float(v) for v in axis_origin_lps),
                    axis_lps=tuple(float(v) for v in (-axis_lps)),
                    diameter_mm=float(pose.diameter_mm) if getattr(pose, "diameter_mm", None) is not None else None,
                    length_mm=float(pose.length_mm) if getattr(pose, "length_mm", None) is not None else None,
                )
            else:
                # Implant hướng về chóp, trục abutment hướng về phía mặt nhai.
                axis_lps = np.array([-v for v in pose.axis_lps], dtype=np.float64, copy=True)
                axis_norm = float(np.linalg.norm(axis_lps))
                if not np.all(np.isfinite(axis_lps)) or axis_norm < 1e-9:
                    raise ProstheticStepError("trục: cần vectơ khác 0 và gốc 3D hữu hạn")
                axis_lps = axis_lps / axis_norm
                axis_origin_lps = np.array(pose.platform_lps, dtype=np.float64, copy=True)
                if not for_async:
                    self.presenter.set_axis(tuple(-v for v in pose.axis_lps), pose.platform_lps)
                pose_snap = _snapshot_pose(pose)
            if crown is None or tibase is None:
                model = self._ios_provider() if self._ios_provider is not None else None
                if model is None or model.GetParentTransformNode() is None:
                    raise ProstheticStepError("Cần ghép IOS–CBCT ở Bước 4 trước khi tạo mão từ vị trí implant")
                vertices, faces = mesh_from_model_node(model)
                ios_v = np.array(vertices, dtype=np.float64, copy=True)
                ios_f = np.array(faces, dtype=np.int64, copy=True)
                if registered_ios_key(model) is not None and model.GetScene() is not None:
                    cached_gingival_mesh = (ios_v, ios_f)
                # FDI mặc định chỉ chọn dạng mão ảo minh họa, không ghi nhận vị trí mất răng.
                site = int(self.session.real_fdi_confirmed or (46 if self.session.demo_bundle.pathway == "mandible" else 16))
            if crown is not None:
                cv_raw, cf_raw = extract_mesh_from_model_node(crown)
                cv = np.array(cv_raw, dtype=np.float64, copy=True)
                cf = np.array(cf_raw, dtype=np.int64, copy=True)
            if tibase is not None:
                tv_raw, tf_raw = extract_mesh_from_model_node(tibase)
                tv = np.array(tv_raw, dtype=np.float64, copy=True)
                tf = np.array(tf_raw, dtype=np.int64, copy=True)
        else:
            cv_raw, cf_raw = extract_mesh_from_model_node(crown)
            tv_raw, tf_raw = extract_mesh_from_model_node(tibase)
            cv = np.array(cv_raw, dtype=np.float64, copy=True)
            cf = np.array(cf_raw, dtype=np.int64, copy=True)
            tv = np.array(tv_raw, dtype=np.float64, copy=True)
            tf = np.array(tf_raw, dtype=np.int64, copy=True)
            pts = extract_points_from_markups(manual_axis, min_points=2)
            ax, org = axis_from_points(pts[0], pts[1])
            axis_lps = np.array(ax, dtype=np.float64, copy=True)
            axis_norm = float(np.linalg.norm(axis_lps))
            if not np.all(np.isfinite(axis_lps)) or axis_norm < 1e-9:
                raise ProstheticStepError("trục: cần vectơ khác 0 và gốc 3D hữu hạn")
            axis_lps = axis_lps / axis_norm
            axis_origin_lps = np.array(org, dtype=np.float64, copy=True)
            if not for_async:
                self.presenter.set_axis(axis_lps, axis_origin_lps)
        use_emergence = bool(self.emergence_check.isChecked()) if self.emergence_check is not None else False
        tibase_diam = None
        if use_emergence:
            pose_ep = self.session.current_real_pose() if getattr(self.session, "current_real_pose", None) else None
            if pose_ep is not None and getattr(pose_ep, "diameter_mm", None):
                tibase_diam = float(pose_ep.diameter_mm)
        rg = getattr(getattr(self.session, "gate", None), "graph", None)
        live_rg = rg if type(rg) is _REVIEW_GRAPH_CLS else None
        raw_fdi = getattr(self.session, "real_fdi_confirmed", None)
        if type(raw_fdi) is int and raw_fdi in _VALID_PERMANENT_FDI:
            qc_site_fdi: Optional[int] = raw_fdi
            qc_fdi_confirmed = True
        else:
            qc_site_fdi = None
            qc_fdi_confirmed = False
        manual_axis_origin = (manual_axis is not None) or (pose_snap is None)
        if not manual_axis_origin and pose_snap is not None and pose_snap.diameter_mm:
            qc_platform_diameter: Optional[float] = float(pose_snap.diameter_mm)
        else:
            qc_platform_diameter = None
        gingival_mesh = cached_gingival_mesh
        gingival_extract_failed = False
        if gingival_mesh is None:
            try:
                gm = self._registered_ios_gingival_mesh()
            except Exception:  # noqa: BLE001 - fail-closed QC must never discard _tibase_node
                gm = None
                gingival_extract_failed = True
            if gm is not None:
                gingival_mesh = (
                    np.array(gm[0], dtype=np.float64, copy=True),
                    np.array(gm[1], dtype=np.int64, copy=True),
                )
        screw_enabled = bool(self.channel_check.isChecked()) if self.channel_check is not None else False
        screw_d_val = self.channel_d_spin.value
        qc_screw_diam = float(screw_d_val) if (screw_enabled and self.channel_d_spin is not None) else None
        return {
            "presenter": self.presenter,
            "tibase_preset_path": self.presenter.tibase_preset_path,
            "auto": auto,
            "pose_snap": pose_snap,
            "ios_v": ios_v,
            "site": site,
            "cv": cv,
            "cf": cf,
            "tv": tv,
            "tf": tf,
            "axis_lps": axis_lps,
            "axis_origin_lps": axis_origin_lps,
            "cement_spacer_mm": self.cement_spin.value,
            "screw_enabled": screw_enabled,
            "screw_channel_diameter_mm": screw_d_val,
            "qc_screw_diam": qc_screw_diam,
            "min_thickness_mm": self.min_thk_spin.value,
            "chimney_reach": self.reach_combo.currentData,
            "backend": self.backend_combo.currentData,
            "use_emergence": use_emergence,
            "tibase_diam": tibase_diam,
            "gingival_mesh": gingival_mesh,
            "gingival_extract_failed": gingival_extract_failed,
            "qc_site_fdi": qc_site_fdi,
            "qc_fdi_confirmed": qc_fdi_confirmed,
            "manual_axis_origin": manual_axis_origin,
            "qc_platform_diameter": qc_platform_diameter,
            "custom_abutment_qc_preset_path": self._custom_abutment_qc_preset_path,
            "live_rg": live_rg,
            "job_key": self._tibase_job_key() if for_async else None,
            "gen": int(getattr(self, "_tibase_gen", 0)),
        }

    def _publish_tibase(self, job: dict, payload: dict, *, is_async: bool) -> None:
        if is_async:
            if (
                job["gen"] != int(getattr(self, "_tibase_gen", 0))
                or getattr(self.session, "current_step", None) != 6
                or self.presenter is not job["presenter"]
                or getattr(getattr(self.session, "gate", None), "graph", None) is not job["live_rg"]
                or self._tibase_job_key() != job["job_key"]
            ):
                self._show(_STALE_INPUTS_TEXT, _WARN_STYLE)
                return
        res = payload["res"]
        if is_async and self.presenter is job["presenter"]:
            self.presenter.state.axis_lps = job["axis_lps"].copy()
            self.presenter.state.axis_origin_lps = job["axis_origin_lps"].copy()
            self.presenter.state.crown_tibase = res
            self.presenter.state.messages = list(payload["messages"])
        abt_bundle = payload["abt_bundle"]
        abt_error = payload["abt_error"]
        if is_async and abt_bundle is not None and job["live_rg"] is not None:
            try:
                abt_bundle = dict(abt_bundle)
                abt_bundle["diagnostics"] = custom_abutment_diagnostics(
                    (abt_bundle["qc"],),
                    case_tag=abt_bundle["diagnostics"]["case_tag"],
                    review_graph=job["live_rg"],
                )
            except Exception:  # noqa: BLE001 - fail-closed QC must never discard _tibase_node or echo raw exception
                abt_bundle = None
                abt_error = "QC_UNAVAILABLE"
        node = publish_mesh(res.vertices_lps, res.faces, name="ImplantVN_CrownOnTiBase_DRAFT", color_rgb=_COLOR_CROWN)
        node.SetAttribute("ImplantVN.Provenance", PROSTHETIC_LABELS_VI)
        if job["auto"]:
            node.SetSaveWithScene(False)
            self._watch_ios()
        elif not self._draft_nodes and self._print_future is None:
            self._unwatch_ios()
        if self._tibase_node is not None and self._tibase_node.GetScene() is not None:
            self._tibase_node.GetScene().RemoveNode(self._tibase_node)
        self._tibase_node = node
        self._tibase_auto = bool(job["auto"])
        if abt_bundle is not None and abt_error is None:
            abt_txt = format_custom_abutment_qc_status(abt_bundle)
            abt_status = abt_bundle["diagnostics"]["status"]
            abt_src = abt_bundle["preset_source"]
            self.last_custom_abutment_qc = abt_bundle["qc"]
            self.last_custom_abutment_diagnostics = abt_bundle["diagnostics"]
            self.custom_abutment_qc_error = None
        else:
            err_code = abt_error or "QC_UNAVAILABLE"
            self.last_custom_abutment_qc = None
            self.last_custom_abutment_diagnostics = None
            self.custom_abutment_qc_error = "QC_UNAVAILABLE"
            abt_txt = format_custom_abutment_qc_status(None, error_code=err_code)
            abt_status = "UNKNOWN"
            abt_src = "unknown"
        if callable(getattr(node, "SetAttribute", None)):
            try:
                node.SetAttribute("ImplantVN.CustomAbutmentQCStatus", str(abt_status))
                node.SetAttribute("ImplantVN.CustomAbutmentPresetSource", str(abt_src))
            except Exception:  # noqa: BLE001 - MRML metadata failure must not abort Step 6 draft or lose QC state
                _LOGGER.debug("ProstheticPanel._publish_tibase: SetAttribute skipped")
        if self.custom_abutment_qc_label is not None:
            self.custom_abutment_qc_label.setText(_localize_prosthetic_qc_text_vi(abt_txt))
            if hasattr(self.custom_abutment_qc_label, "setStyleSheet"):
                abt_style = _DRAFT_PASS_STYLE if abt_status == "PASS" else (_ERR_STYLE if abt_status == "FAIL" else _WARN_STYLE)
                self.custom_abutment_qc_label.setStyleSheet(abt_style)
        qc_note = f" QC trụ Ti-base: {abt_status}."
        if res.warnings:
            self._show("Đã tạo mão trên Ti-base (nháp). CÓ CẢNH BÁO — xem bên dưới." + qc_note, _WARN_STYLE)
        elif abt_status == "FAIL":
            self._show("Đã tạo mão trên Ti-base (nháp)." + qc_note, _ERR_STYLE)
        else:
            self._show("Đã tạo mão trên Ti-base (nháp)." + qc_note, _WARN_STYLE)

    def _on_tibase(self) -> None:
        self._drop_custom_abutment_qc()
        job = self._prep_tibase(for_async=False)
        cv, cf, tv, tf, tibase_diam = _resolve_tibase_meshes(job)
        res = job["presenter"].build_crown_tibase(
            cv, cf, tv, tf, cement_spacer_mm=job["cement_spacer_mm"],
            screw_channel_enabled=job["screw_enabled"],
            screw_channel_diameter_mm=job["screw_channel_diameter_mm"],
            min_thickness_mm=job["min_thickness_mm"],
            chimney_reach=job["chimney_reach"], backend=job["backend"],
            tibase_diameter_mm=tibase_diam)
        axis_coronal = getattr(job["presenter"].state, "axis_lps", None)
        axis_origin = getattr(job["presenter"].state, "axis_origin_lps", None)
        abt_bundle, abt_error = _eval_tibase_qc_payload(
            job, tv, axis_coronal, axis_origin, review_graph=job["live_rg"]
        )
        self._publish_tibase(
            job,
            {
                "res": res,
                "messages": list(getattr(job["presenter"].state, "messages", ())),
                "tv": tv,
                "abt_bundle": abt_bundle,
                "abt_error": abt_error,
            },
            is_async=False,
        )

    def _start_tibase(self) -> None:
        self._invalidate_tibase_job()
        job = self._prep_tibase(for_async=True)
        self._tibase_gen = int(getattr(self, "_tibase_gen", 0)) + 1
        job["gen"] = self._tibase_gen
        worker_job = {
            k: v
            for k, v in job.items()
            if k not in ("presenter", "live_rg", "job_key", "gen")
        }
        worker = self._ensure_fast_worker()
        self._tibase_future = worker.submit(_compute_tibase_job, worker_job)
        self._tibase_job = job
        self.tibase_busy = True
        _set_btn_enabled(getattr(self, "tibase_btn", None), False)
        qc_label = getattr(self, "custom_abutment_qc_label", None)
        if qc_label is not None and hasattr(qc_label, "setText"):
            self._tibase_prev_qc_text = str(getattr(qc_label, "text", "") or "")
            qc_label.setText("Đang tính...")
        self._show(_BUSY_TIBASE_TEXT, _WARN_STYLE)
        self._start_fast_timer("tibase")

    def _poll_tibase(self) -> None:
        future = getattr(self, "_tibase_future", None)
        job = getattr(self, "_tibase_job", None)
        if future is None or job is None:
            self.tibase_busy = False
            timer = getattr(self, "_tibase_timer", None)
            if timer is not None and hasattr(timer, "stop"):
                timer.stop()
            _set_btn_enabled(getattr(self, "tibase_btn", None), True)
            self._restore_tibase_busy_label()
            return
        if not future.done():
            return
        self._tibase_future = None
        self._tibase_job = None
        self.tibase_busy = False
        timer = getattr(self, "_tibase_timer", None)
        if timer is not None and hasattr(timer, "stop"):
            timer.stop()
        _set_btn_enabled(getattr(self, "tibase_btn", None), True)
        if (
            job["gen"] != int(getattr(self, "_tibase_gen", 0))
            or getattr(self.session, "current_step", None) != 6
            or self.presenter is not job["presenter"]
            or getattr(getattr(self.session, "gate", None), "graph", None) is not job["live_rg"]
            or self._tibase_job_key() != job["job_key"]
        ):
            self._restore_tibase_busy_label()
            self._show(_STALE_INPUTS_TEXT, _WARN_STYLE)
            return
        try:
            payload = future.result()
        except ProstheticStepError as exc:
            self._restore_tibase_busy_label()
            self._show(f"Lỗi (fail closed): {exc}", _ERR_STYLE)
            return
        except Exception as exc:  # noqa: BLE001 - UI không được sập; lỗi bất ngờ vẫn chặn kết quả
            self._restore_tibase_busy_label()
            self._show(f"Lỗi không mong đợi (kết quả bị từ chối): {type(exc).__name__}: {exc}", _ERR_STYLE)
            return
        self._tibase_prev_qc_text = None
        self._publish_tibase(job, payload, is_async=True)
        shell_refresh = getattr(self, "_shell_refresh", None)
        if callable(shell_refresh):
            shell_refresh()
        reveal_widget_in_scroll(
            getattr(self, "custom_abutment_qc_label", None),
            guard=lambda: getattr(self.session, "current_step", None) == 6,
        )

    def _show(self, text: str, style: str) -> None:
        if self.status_label is not None:
            self.status_label.setText(_localize_prosthetic_qc_text_vi(text))
            self.status_label.setStyleSheet(style)
        if self.report_text is not None:
            self.report_text.setPlainText(
                "\n".join(_localize_prosthetic_qc_text_vi(ln) for ln in self.presenter.status_lines_vi())
            )

    def _input_key(self) -> tuple:
        # Các bản nháp mới phụ thuộc IOS cả trong chế độ kiểm định.
        demo_mode = bool(getattr(self.session, "demo_mode", False))
        key = (_Identity(self.session.demo_bundle), self.session.demo_mode)
        model = self._ios_provider() if self._ios_provider else None
        draft_pose = getattr(self.session, "draft_implant_pose", None) if demo_mode else None
        return key + (
            self.session.current_real_pose(),
            draft_pose,
            self.session.real_fdi_confirmed,
            registered_ios_key(model),
        )

    def _watch_ios(self) -> None:
        model = self._ios_provider() if self._ios_provider else None
        if model is not None and self._ios_observers and all(m is model for m, _ in self._ios_observers):
            return
        self._unwatch_ios()
        if model is not None:
            for event in (model.TransformModifiedEvent, model.MeshModifiedEvent):
                tag = model.AddObserver(event, self._on_ios_change)
                self._ios_observers.append((model, tag))

    def _on_ios_change(self, *_args: Any) -> None:
        self.refresh()

    def _unwatch_ios(self) -> None:
        for model, tag in self._ios_observers:
            model.RemoveObserver(tag)
        self._ios_observers.clear()

    def dispose(self) -> None:
        self._invalidate_tibase_job()
        self._invalidate_collision_job()
        self._drop_crown()
        self._drop_print()
        self._restore_ios_3d_for_print()
        self._drop_custom_abutment_qc()
        self._drop_margin_preview(remove_owned_control=True)
        if self._fast_worker is not None:
            self._fast_worker.shutdown(wait=False, cancel_futures=True)
            self._fast_worker = None
        if self._worker is not None:
            self._worker.shutdown(wait=False, cancel_futures=True)
            self._worker = None
        self._unwatch_ios()
        for node in self._nodes + [self._tibase_node]:
            if node is not None and node.GetScene() is not None:
                node.GetScene().RemoveNode(node)
        self._nodes.clear()
        self._tibase_node = None
        self._tibase_auto = False
        self.presenter = ProstheticStepPresenter()
        if self.status_label is not None:
            self.status_label.setText("")

    def refresh(self) -> None:
        previous, self._inputs = self._inputs, self._input_key()
        changed = previous != self._inputs
        keep_auto_tibase_watch = (
            bool(getattr(self.session, "demo_mode", False))
            and self._tibase_node is not None
            and bool(getattr(self, "_tibase_auto", False))
        )
        leaving_step = getattr(self.session, "current_step", 6) != 6
        # Trong kiểm định, dữ liệu chọn tay chỉ gắn với ca và chế độ.
        if changed and (self.session.demo_mode or previous[:2] != self._inputs[:2]):
            self.dispose()
        elif changed or (
            leaving_step
            and (
                self._draft_nodes
                or self._print_future is not None
                or self._tibase_future is not None
                or self.tibase_busy
                or self._collision_future is not None
                or self.collision_busy
                or self.last_ci_ratio_qc is not None
                or self.last_ci_ratio_diagnostics is not None
                or self.ci_ratio_qc_error is not None
                or self.last_custom_abutment_qc is not None
                or self.last_custom_abutment_diagnostics is not None
                or self.custom_abutment_qc_error is not None
                or self._margin_observers
                or self._margin_preview_node is not None
                or self._margin_timer is not None
                or self._margin_pending_sync
                or self._margin_dragging
                or (self._ios_observers and not keep_auto_tibase_watch)
            )
        ):
            self._drop_crown()
            self._drop_print()
            self._drop_custom_abutment_qc()
            self._drop_margin_preview()
            if not keep_auto_tibase_watch:
                self._unwatch_ios()
        if self.widget is not None:
            self._auto_note.setVisible(self.session.demo_mode and self.session.is_real_case())
        if self.report_text is not None:
            self.report_text.setPlainText(
                "\n".join(_localize_prosthetic_qc_text_vi(ln) for ln in self.presenter.status_lines_vi())
            )


def _polyline_tube(points: Any, radius: float = 0.08, sides: int = 6):
    """Ống mảnh quanh đường margin chỉ để HIỂN THỊ (không phải số đo)."""
    import numpy as np

    p = np.asarray(points, dtype=float)
    n = p.shape[0]
    verts, faces = [], []
    for i in range(n):
        t = p[(i + 1) % n] - p[i - 1]
        t /= max(np.linalg.norm(t), 1e-12)
        h = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(t, h)
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        for k in range(sides):
            a = 2.0 * np.pi * k / sides
            verts.append(p[i] + radius * (np.cos(a) * u + np.sin(a) * v))
    for i in range(n):
        j = (i + 1) % n
        for k in range(sides):
            k2 = (k + 1) % sides
            a, b, c, d = i * sides + k, i * sides + k2, j * sides + k, j * sides + k2
            faces += [[a, c, b], [b, c, d]]
    return np.asarray(verts), np.asarray(faces, dtype=np.int64)
