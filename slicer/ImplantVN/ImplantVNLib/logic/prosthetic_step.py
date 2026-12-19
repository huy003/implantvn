"""A11-06: bước phục hình trong Slicer (K21 margin -> K23 đáy mão -> mão trên Ti-base + kênh vít, WP-B).

Tách hai lớp:
- Lớp thuần Python (không Qt/Slicer, test offline): :class:`ProstheticStepPresenter`, ``default_screw_channel``,
  ``axis_from_points``, ``mesh_arrays_to_lps``. Mọi hình học đi qua ``ivn.margin_line`` / ``ivn.crown_bottom`` /
  ``ivn.crown_tibase``; không có công thức hay ngưỡng lâm sàng trong file này.
- Cầu nối MRML (nhập lười ``slicer``/``vtk``): ``extract_mesh_from_model_node``, ``extract_points_from_markups``,
  ``publish_mesh``.

Nhãn bắt buộc cho mọi kết quả: ESTIMATED / RESEARCH ONLY / preset bsr_observed / cần bác sĩ duyệt. Kết quả là NHÁP:
panel không bao giờ duyệt bước (``ReviewGraph`` giữ fail-closed). Tham số bắt buộc (khe xi măng, D kênh) không có
giá trị mặc định: thiếu -> ``ProstheticStepError``. Mọi tọa độ trong CBCT_LPS (mm); đổi RAS<->LPS chỉ qua ``ivn.frames``.
"""
from __future__ import annotations

import json
import math
import re
import threading
import weakref
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from ivn.print_model import PrintModel

import numpy as np

from ivn.crown_axis import ScrewChannelEmergenceQC
from ivn.crown_bottom import (
    DEFAULT_STEEP_DIHEDRAL_WARNING_DEG,
    CrownBottomError,
    CrownBottomResult,
    _has_bool_nested as _cb_has_bool_nested,
    crown_bottom_from_margin,
    snap_margin_curve_geodesic as _cb_snap_margin_curve_geodesic,
)
from ivn.crown_eval import ProstheticContactMap
from ivn.crown_tibase import (
    BACKENDS,
    CHIMNEY_REACHES,
    DEFAULT_TIBASE_PRESET,
    CrownTiBaseError,
    CrownTiBaseResult,
    DraftTiBasePrism,
    EmergenceProfileSpec,
    ScrewChannelSpec,
    build_crown_on_tibase,
    cylinder_mesh,
    load_crown_tibase_params,
)
from ivn.frames import lps_to_ras_points, ras_to_lps_points
from ivn.margin_line import MarginLineResult, trace_margin_line
from ivn.mesh_qc import MeshError
from ivn.prosthetic import DEFAULT_PRESET, ProstheticError, _load_params

__all__ = [
    "PROSTHETIC_LABELS_VI",
    "ProstheticStepError",
    "MarginPreviewResult",
    "ProstheticStepPresenter",
    "axis_from_points",
    "default_screw_channel",
    "extract_mesh_from_model_node",
    "extract_points_from_markups",
    "mesh_arrays_to_lps",
    "publish_mesh",
    "publish_closed_curve",
    "snap_margin_curve_geodesic",
    "compute_crown_tibase",
    "morphology_mesh",
    "solve_draft_crown",
    "DEFAULT_PRINT_READINESS_PRESET",
    "PrintReadinessPreset",
    "load_print_readiness_preset",
    "draft_print_model",
    "prosthetic_contact_and_channel_qc",
]

PROSTHETIC_LABELS_VI = (
    "ESTIMATED — RESEARCH ONLY — preset bsr_observed — cần bác sĩ duyệt (NHÁP, chưa qua ReviewGraph; không dùng điều trị)"
)


class ProstheticStepError(RuntimeError):
    """Lỗi fail-closed của bước phục hình trong Slicer (thông điệp tiếng Việt cho bác sĩ)."""


def _positive(name_vi: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)) or value is None:
        raise ProstheticStepError(f"{name_vi}: cần số > 0 (bắt buộc, không có mặc định)")
    try:
        x = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProstheticStepError(f"{name_vi}: cần số > 0 (bắt buộc, không có mặc định), nhận {value!r}") from exc
    if not math.isfinite(x) or x <= 0.0:
        raise ProstheticStepError(f"{name_vi}: cần số > 0 (bắt buộc, không có mặc định), nhận {value!r}")
    return x


def mesh_arrays_to_lps(vertices: Any, faces: Any, *, frame: str, name: str) -> Tuple[np.ndarray, np.ndarray]:
    """Kiểm (N,3) hữu hạn + (M,3) chỉ số; ``frame`` ``SLICER_RAS`` -> ``CBCT_LPS`` qua ``ivn.frames``."""
    if frame not in ("CBCT_LPS", "SLICER_RAS"):
        raise ProstheticStepError(f"{name}: frame phải là CBCT_LPS hoặc SLICER_RAS")
    try:
        v = np.asarray(vertices, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int64)
    except (TypeError, ValueError) as exc:
        raise ProstheticStepError(f"{name}: mảng đỉnh/mặt không hợp lệ") from exc
    if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 4 or not np.all(np.isfinite(v)):
        raise ProstheticStepError(f"{name}: đỉnh cần (N>=4, 3) hữu hạn")
    if f.ndim != 2 or f.shape[1] != 3 or f.shape[0] < 4 or f.min() < 0 or f.max() >= v.shape[0]:
        raise ProstheticStepError(f"{name}: mặt cần (M>=4, 3) tam giác với chỉ số hợp lệ")
    return (ras_to_lps_points(v) if frame == "SLICER_RAS" else v), f


def axis_from_points(p0_lps: Any, p1_lps: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Trục từ hai điểm (p0 -> p1) trong CBCT_LPS; trả (trục đơn vị, gốc = p0)."""
    p0 = np.asarray(p0_lps, dtype=np.float64).reshape(-1)
    p1 = np.asarray(p1_lps, dtype=np.float64).reshape(-1)
    if p0.shape != (3,) or p1.shape != (3,) or not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1))):
        raise ProstheticStepError("trục: cần hai điểm 3D hữu hạn")
    d = p1 - p0
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        raise ProstheticStepError("trục: hai điểm trùng nhau")
    return d / n, p0


class _DraftTiBaseVertices(np.ndarray):
    """Private ``np.ndarray`` subtype tagging vertex buffers minted by ``draft_tibase_inputs``."""


class _DraftTiBaseFaces(np.ndarray):
    """Private ``np.ndarray`` subtype tagging face buffers minted by ``draft_tibase_inputs``."""


_DRAFT_TIBASE_LOCK = threading.RLock()
_DRAFT_TIBASE_REGISTRY: Dict[int, Tuple[Any, Any, DraftTiBasePrism]] = {}


def _register_draft_tibase_prism(
    vertices: np.ndarray,
    faces: np.ndarray,
    token: DraftTiBasePrism,
) -> Tuple[_DraftTiBaseVertices, _DraftTiBaseFaces]:
    """Attach weakref-backed ``DraftTiBasePrism`` provenance to exact ``cylinder_mesh`` buffers."""
    tv = vertices.view(_DraftTiBaseVertices)
    tf = faces.view(_DraftTiBaseFaces)
    key = id(tv)

    def _evict(
        dead_ref: Any,
        _key: int = key,
        _lock: Any = _DRAFT_TIBASE_LOCK,
        _registry: Dict[int, Tuple[Any, Any, DraftTiBasePrism]] = _DRAFT_TIBASE_REGISTRY,
    ) -> None:
        with _lock:
            entry = _registry.get(_key)
            if entry is not None and (entry[0] is dead_ref or entry[1] is dead_ref):
                _registry.pop(_key, None)

    ref_v = weakref.ref(tv, _evict)
    ref_f = weakref.ref(tf, _evict)
    with _DRAFT_TIBASE_LOCK:
        _DRAFT_TIBASE_REGISTRY[key] = (ref_v, ref_f, token)
    return tv, tf


def _lookup_draft_tibase_prism(vertices: Any, faces: Any) -> Optional[DraftTiBasePrism]:
    """Return ``DraftTiBasePrism`` only for live, uncopied arrays minted by ``draft_tibase_inputs``."""
    if type(vertices) is not _DraftTiBaseVertices or type(faces) is not _DraftTiBaseFaces:
        return None
    with _DRAFT_TIBASE_LOCK:
        entry = _DRAFT_TIBASE_REGISTRY.get(id(vertices))
        if entry is None:
            return None
        ref_v, ref_f, token = entry
        if ref_v() is vertices and ref_f() is faces:
            return token
        return None


def draft_tibase_inputs(ios_vertices_lps: Any, pose: Any, *, site_fdi: int) -> Tuple[tuple, tuple]:
    """Mão ảo và Ti-base minh họa ở platform, giới hạn chiều cao theo IOS đã ghép."""
    from ivn.crown import CrownError, VirtualCrownSpec, generate_virtual_crown
    from ivn.guide_pipeline import GuidePipelineError, axis_point_at_surface, default_arch_site_params

    from .demo_case import DEMO_CROWN_BUCCOLINGUAL_MM, DEMO_CROWN_MESIODISTAL_MM

    origin = np.asarray(pose.platform_lps)
    axis = np.asarray(pose.axis_lps)
    try:
        occlusal = axis_point_at_surface(origin, axis, ios_vertices_lps, default_arch_site_params())
    except GuidePipelineError as exc:
        raise ProstheticStepError(f"Không xác định được mức mặt nhai từ IOS: {exc}") from exc
    height = float((origin - occlusal) @ axis)
    if height <= 0:
        raise ProstheticStepError("Không có khoảng phục hình dọc trục implant")
    spec = VirtualCrownSpec(
        site_fdi=site_fdi, center_lps=tuple((origin + occlusal) / 2.0), axis_lps=pose.axis_lps,
        buccolingual_mm=DEMO_CROWN_BUCCOLINGUAL_MM,
        mesiodistal_mm=DEMO_CROWN_MESIODISTAL_MM, height_mm=height,
    )
    # Anchor to the selected platform and axis, never the volume origin.
    try:
        crown = generate_virtual_crown(spec, reference_center_lps=tuple(origin - axis * (height / 2.0)))
    except CrownError as exc:
        raise ProstheticStepError(f"Không tạo được mão ESTIMATED: {exc}") from exc
    # Hình trụ minh họa: đường kính platform, chiều cao bằng nửa khoảng phục hình đo từ IOS.
    tb_radius = float(pose.diameter_mm / 2.0)
    tb_length = float(height / 2.0)
    tb_center_arr = np.asarray(origin - axis * (height / 4.0), dtype=np.float64).reshape(3)
    tb_dir_arr = np.asarray(-axis, dtype=np.float64).reshape(3)
    tb_center = (float(tb_center_arr[0]), float(tb_center_arr[1]), float(tb_center_arr[2]))
    tb_dir = (float(tb_dir_arr[0]), float(tb_dir_arr[1]), float(tb_dir_arr[2]))
    tb_sides = 100
    base_v, base_f = cylinder_mesh(tb_radius, tb_length, tb_center, tb_dir, sides=tb_sides)
    prism_token = DraftTiBasePrism(
        radius=tb_radius,
        length=tb_length,
        center=tb_center,
        direction=tb_dir,
        sides=tb_sides,
    )
    base = _register_draft_tibase_prism(base_v, base_f, prism_token)
    return crown, base


def default_screw_channel(tibase_vertices_lps: Any, crown_vertices_lps: Any, axis: Any, axis_origin: Any, *, diameter_mm: Any,
                          extension_mm: float) -> ScrewChannelSpec:
    """Đặt trụ kênh vít theo trục abutment: từ đỉnh Ti-base tới đỉnh mão + ``extension_mm`` (đặt chỗ của ImplantVN, truyền tường
    minh vào ``ivn.crown_tibase``; BSR lấy chiều dài L từ khung label của implant/abutment)."""
    d = _positive("Đường kính kênh vít", diameter_mm)
    a = np.asarray(axis, dtype=np.float64).reshape(3)
    a = a / np.linalg.norm(a)
    o = np.asarray(axis_origin, dtype=np.float64).reshape(3)
    h = float(((np.asarray(tibase_vertices_lps, dtype=np.float64) - o) @ a).max())
    top = float(((np.asarray(crown_vertices_lps, dtype=np.float64) - o) @ a).max()) + float(extension_mm)
    if top <= h:
        raise ProstheticStepError("đỉnh mão không cao hơn đỉnh Ti-base theo trục: không đặt được kênh vít")
    c = o + a * (0.5 * (h + top))
    return ScrewChannelSpec(d, top - h, (float(c[0]), float(c[1]), float(c[2])), (float(a[0]), float(a[1]), float(a[2])))


@dataclass(frozen=True)
class MarginPreviewResult:
    """Kết quả xem trước vòng margin bám trắc địa K21/V2-49 trên bề mặt IOS/trụ mài (NHÁP, không duyệt ReviewGraph)."""

    control_points_lps: np.ndarray
    curve_points_lps: np.ndarray
    vertex_ids: np.ndarray
    control_vertex_ids: np.ndarray
    leg_geodesic_lengths_mm: Tuple[float, ...]
    total_length_mm: float
    geodesic_method: str
    steep_surface_warning: bool
    max_dihedral_deg: float
    closed: bool = True
    status: str = field(init=False, default="ESTIMATED")
    label: str = field(init=False, default="RESEARCH ONLY")
    requires_doctor_confirmation: bool = field(init=False, default=True)
    review_status: str = field(init=False, default="draft")
    frame: str = field(init=False, default="CBCT_LPS")


def _validate_margin_control_points_input(control_points: Any, *, min_points: int = 3) -> np.ndarray:
    """Xác thực mảng điểm điều khiển margin (chặn bool/chuỗi/None/NaN/Inf) trước khi chuyển hệ tọa độ RAS->LPS."""
    if control_points is None or isinstance(control_points, (str, bytes)) or _cb_has_bool_nested(control_points):
        raise ProstheticStepError("Điểm điều khiển margin không hợp lệ (không nhận bool/chuỗi/None)")
    try:
        raw_arr = np.asarray(control_points)
    except (TypeError, ValueError) as exc:
        raise ProstheticStepError("Điểm điều khiển margin không hợp lệ") from exc
    if raw_arr.dtype == np.dtype(bool) or np.iscomplexobj(raw_arr) or raw_arr.dtype.kind not in "fiu":
        raise ProstheticStepError("Điểm điều khiển margin không hợp lệ")
    raw_ctrl = raw_arr.astype(np.float64, copy=False)
    if raw_ctrl.ndim != 2 or raw_ctrl.shape[1] != 3 or raw_ctrl.shape[0] < min_points or not np.all(np.isfinite(raw_ctrl)):
        if min_points == 1:
            raise ProstheticStepError("điểm điều khiển margin: cần (n>=1, 3) hữu hạn")
        raise ProstheticStepError(f"Vòng xem trước margin cần >= {min_points} điểm điều khiển 3D hữu hạn")
    return raw_ctrl


def snap_margin_curve_geodesic(
    vertices: Any,
    faces: Any,
    control_points: Any,
    *,
    frame: str = "CBCT_LPS",
    max_control_distance_mm: float = 5.0,
    roi_padding_mm: Optional[float] = None,
    steep_dihedral_deg: float = DEFAULT_STEEP_DIHEDRAL_WARNING_DEG,
) -> MarginPreviewResult:
    """Bám vòng điểm điều khiển margin (>= 3 mốc) lên mặt lưới IOS/trụ mài bằng trắc địa nội tại V2-49 ``geodesic_from_margin``.

    Ủy quyền kiểm tra hình học vòng biên khép kín (chặn đồng tuyến / gập đôi diện tích 0 / tự cắt hình nơ,
    bất biến ``SE(3)``) và bám trắc địa ``dijkstra_ks`` cho ``ivn.crown_bottom.snap_margin_curve_geodesic``;
    chuyển đổi hệ tọa độ ``SLICER_RAS -> CBCT_LPS`` độc quyền qua ``ivn.frames``.
    Fail-closed (:class:`ProstheticStepError`) cho mọi đầu vào lỗi; kết quả mang nhãn ``ESTIMATED / RESEARCH ONLY / draft``.
    """
    if _cb_has_bool_nested(vertices) or _cb_has_bool_nested(faces):
        raise ProstheticStepError("bề mặt margin: mảng đỉnh/mặt không được chứa giá trị boolean")
    v_all, f_all = mesh_arrays_to_lps(vertices, faces, frame=frame, name="bề mặt margin")
    max_dist = _positive("Khoảng cách bám tối đa", max_control_distance_mm)
    pad_override: Optional[float] = (
        _positive("Biên ROI bám margin", roi_padding_mm) if roi_padding_mm is not None else None
    )
    if (
        isinstance(steep_dihedral_deg, (bool, np.bool_, str, bytes))
        or not isinstance(steep_dihedral_deg, (int, float, np.integer, np.floating))
        or not (math.isfinite(float(steep_dihedral_deg)) and 0.0 < float(steep_dihedral_deg) < 180.0)
    ):
        raise ProstheticStepError("Ngưỡng góc nhị diện cảnh báo phải nằm trong (0, 180)")
    raw_ctrl = _validate_margin_control_points_input(control_points, min_points=3)
    ctrl = ras_to_lps_points(raw_ctrl) if frame == "SLICER_RAS" else raw_ctrl

    try:
        snapped = _cb_snap_margin_curve_geodesic(
            v_all,
            f_all,
            ctrl,
            max_control_distance_mm=max_dist,
            roi_padding_mm=pad_override,
            steep_dihedral_deg=float(steep_dihedral_deg),
        )
    except CrownBottomError as exc:
        raise ProstheticStepError(str(exc)) from exc

    return MarginPreviewResult(
        control_points_lps=snapped.control_points_lps,
        curve_points_lps=snapped.curve_points_lps,
        vertex_ids=snapped.vertex_ids,
        control_vertex_ids=snapped.control_vertex_ids,
        leg_geodesic_lengths_mm=snapped.leg_geodesic_lengths_mm,
        total_length_mm=snapped.total_length_mm,
        geodesic_method=snapped.geodesic_method,
        steep_surface_warning=snapped.steep_surface_warning,
        max_dihedral_deg=snapped.max_dihedral_deg,
    )


def compute_crown_tibase(
    crown_vertices: Any,
    crown_faces: Any,
    tibase_vertices: Any,
    tibase_faces: Any,
    *,
    axis_lps: Any,
    axis_origin_lps: Any,
    cement_spacer_mm: Any,
    screw_channel_enabled: bool,
    screw_channel_diameter_mm: Any = None,
    min_thickness_mm: Optional[float] = None,
    chimney_reach: Optional[str] = None,
    backend: Optional[str] = None,
    frame: str = "CBCT_LPS",
    tibase_diameter_mm: Optional[float] = None,
    emergence_profile: Optional[EmergenceProfileSpec] = None,
    tibase_preset_path: Path = DEFAULT_TIBASE_PRESET,
    _analytic_tibase: Optional[DraftTiBasePrism] = None,
) -> Tuple[CrownTiBaseResult, List[str]]:
    """Hàm thuần không chạm ``self``/state: tính mão trên Ti-base và trả ``(result, messages)``."""
    gap = _positive("Khe xi măng", cement_spacer_mm)
    if axis_lps is None or axis_origin_lps is None:
        raise ProstheticStepError("Chưa có trục abutment (đường 2 điểm); không tự suy trục")
    if backend is not None and backend not in BACKENDS:
        raise ProstheticStepError(f"backend phải thuộc {BACKENDS}")
    if chimney_reach is not None and chimney_reach not in CHIMNEY_REACHES:
        raise ProstheticStepError(f"ống khói phải thuộc {CHIMNEY_REACHES}")
    axis_arr = np.asarray(axis_lps, dtype=np.float64).reshape(-1)
    origin_arr = np.asarray(axis_origin_lps, dtype=np.float64).reshape(-1)
    if (
        axis_arr.shape != (3,)
        or origin_arr.shape != (3,)
        or not (np.all(np.isfinite(axis_arr)) and np.all(np.isfinite(origin_arr)))
    ):
        raise ProstheticStepError("trục: cần vectơ khác 0 và gốc 3D hữu hạn")
    axis_norm = float(np.linalg.norm(axis_arr))
    if axis_norm < 1e-9:
        raise ProstheticStepError("trục: cần vectơ khác 0 và gốc 3D hữu hạn")
    if abs(axis_norm - 1.0) > 1e-12:
        axis_arr = axis_arr / axis_norm
    raw_prism_token: Optional[Any] = None
    if type(frame) is str and frame == "CBCT_LPS":
        raw_prism_token = (
            _lookup_draft_tibase_prism(tibase_vertices, tibase_faces)
            if _analytic_tibase is None
            else _analytic_tibase
        )
    cv, cf = mesh_arrays_to_lps(crown_vertices, crown_faces, frame=frame, name="mão ngoài")
    tv, tf = mesh_arrays_to_lps(tibase_vertices, tibase_faces, frame=frame, name="Ti-base")
    if raw_prism_token is not None:
        tv = np.array(tv, dtype=np.float64, copy=True)
        tf = np.array(tf, dtype=np.int64, copy=True)
        tv.setflags(write=False)
        tf.setflags(write=False)
        # Re-validate the immutable snapshot so a concurrent writer cannot inject NaN/OOB indices before channel sizing.
        tv, tf = mesh_arrays_to_lps(tv, tf, frame="CBCT_LPS", name="Ti-base")
    try:
        params = load_crown_tibase_params(
            Path(tibase_preset_path),
            gap_mm=gap,
            backend=backend,
            chimney_reach=chimney_reach,
            min_thickness_mm=min_thickness_mm,
            screw_channel_enabled=bool(screw_channel_enabled),
            tibase_diameter_mm=tibase_diameter_mm,
            emergence_profile=emergence_profile,
        )
        spec = None
        if params.screw_channel_enabled:
            spec = default_screw_channel(
                tv,
                cv,
                axis_arr,
                origin_arr,
                diameter_mm=screw_channel_diameter_mm,
                extension_mm=params.chimney_extension_mm,
            )
        build_kwargs: Dict[str, Any] = {}
        if raw_prism_token is not None:
            build_kwargs["_analytic_tibase"] = raw_prism_token
        r = build_crown_on_tibase(
            cv,
            cf,
            tv,
            tf,
            axis_lps=axis_arr,
            axis_origin_lps=origin_arr,
            params=params,
            screw_channel=spec,
            **build_kwargs,
        )
    except CrownTiBaseError as exc:
        raise ProstheticStepError(f"Tạo mão trên Ti-base thất bại: {exc}") from exc
    messages = [
        f"Mão trên Ti-base: {r.faces.shape[0]} mặt, thể tích {r.volume_mm3:.1f} mm³, backend {r.backend}/{r.iso_method}, "
        f"{r.timings_s.get('total', 0.0):.1f} s — " + PROSTHETIC_LABELS_VI,
    ] + [f"CẢNH BÁO: {w}" for w in r.warnings]
    return r, messages


@dataclass
class ProstheticStepState:
    prep_vertices_lps: Optional[np.ndarray] = None
    prep_faces: Optional[np.ndarray] = None
    control_points_lps: Optional[np.ndarray] = None
    axis_lps: Optional[np.ndarray] = None
    axis_origin_lps: Optional[np.ndarray] = None
    margin: Optional[MarginLineResult] = None
    margin_preview: Optional[MarginPreviewResult] = None
    crown_bottom: Optional[CrownBottomResult] = None
    crown_tibase: Optional[CrownTiBaseResult] = None
    messages: List[str] = field(default_factory=list)
    review_status: str = "draft"


class ProstheticStepPresenter:
    """Điều phối ba nút: "Vẽ đường viền (margin)" (K21), "Tạo đáy mão" (K23), "Tạo mão trên Ti-base" (WP-B)."""

    def __init__(self, *, preset_path: Path = DEFAULT_PRESET, tibase_preset_path: Path = DEFAULT_TIBASE_PRESET) -> None:
        self.preset_path = Path(preset_path)
        self.tibase_preset_path = Path(tibase_preset_path)
        self.state = ProstheticStepState()

    # --- nạp đầu vào ---
    def set_prep_mesh(self, vertices: Any, faces: Any, *, frame: str = "CBCT_LPS") -> None:
        v, f = mesh_arrays_to_lps(vertices, faces, frame=frame, name="mesh trụ mài")
        self.state.prep_vertices_lps, self.state.prep_faces = v, f
        self.state.margin = self.state.margin_preview = self.state.crown_bottom = self.state.crown_tibase = None

    def set_control_points(self, points: Any, *, frame: str = "CBCT_LPS") -> None:
        if not isinstance(frame, str) or frame not in ("CBCT_LPS", "SLICER_RAS"):
            raise ProstheticStepError(f"Hệ tọa độ không hợp lệ: {frame!r}")
        p = _validate_margin_control_points_input(points, min_points=1)
        self.state.control_points_lps = ras_to_lps_points(p) if frame == "SLICER_RAS" else p
        self.state.margin = self.state.margin_preview = self.state.crown_bottom = None

    def set_axis(self, axis: Any, origin: Any, *, frame: str = "CBCT_LPS") -> None:
        a = np.asarray(axis, dtype=np.float64).reshape(-1)
        o = np.asarray(origin, dtype=np.float64).reshape(-1)
        if a.shape != (3,) or o.shape != (3,) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(o))) or np.linalg.norm(a) < 1e-9:
            raise ProstheticStepError("trục: cần vectơ khác 0 và gốc 3D hữu hạn")
        if frame == "SLICER_RAS":
            a, o = ras_to_lps_points(a)[0], ras_to_lps_points(o)[0]
        self.state.axis_lps, self.state.axis_origin_lps = a / np.linalg.norm(a), o
        self.state.margin = self.state.crown_bottom = None

    # --- nút 1: K21 ---
    def trace_margin(self, *, cement_spacer_mm: Any) -> MarginLineResult:
        st = self.state
        gap = _positive("Khe xi măng", cement_spacer_mm)
        if st.prep_vertices_lps is None:
            raise ProstheticStepError("Chưa chọn mesh trụ mài (prep)")
        if st.control_points_lps is None:
            raise ProstheticStepError("Chưa có điểm điều khiển margin (đặt điểm trên đường viền theo thứ tự đi quanh)")
        if st.axis_lps is None:
            raise ProstheticStepError("Chưa có trục trụ mài (đường 2 điểm); không tự suy trục")
        try:
            margin_params, _ = _load_params(self.preset_path, gap)
            st.margin = trace_margin_line(st.prep_vertices_lps, st.prep_faces, st.control_points_lps, margin_params,
                                          axis=st.axis_lps, axis_origin=st.axis_origin_lps)
        except (ProstheticError, MeshError) as exc:
            st.margin = None
            raise ProstheticStepError(f"Vẽ đường viền (K21) thất bại: {exc}") from exc
        st.crown_bottom = None
        st.messages = [f"Margin: {len(st.margin.vertex_ids)} đỉnh, chu vi {st.margin.length_mm:.2f} mm — " + PROSTHETIC_LABELS_VI]
        return st.margin

    def preview_margin_curve(
        self,
        control_points: Any,
        *,
        vertices: Optional[Any] = None,
        faces: Optional[Any] = None,
        frame: str = "CBCT_LPS",
        max_control_distance_mm: float = 5.0,
        steep_dihedral_deg: float = DEFAULT_STEEP_DIHEDRAL_WARNING_DEG,
    ) -> MarginPreviewResult:
        """Xem trước vòng margin bám trắc địa K21/V2-49 khi kéo mốc trên IOS hoặc trụ mài (NHÁP, không chạm ReviewGraph)."""
        st = self.state
        if not isinstance(frame, str) or frame not in ("CBCT_LPS", "SLICER_RAS"):
            raise ProstheticStepError(f"Hệ tọa độ không hợp lệ: {frame!r}")
        if (vertices is None) != (faces is None):
            raise ProstheticStepError("Cần truyền đủ cả vertices và faces hoặc bỏ trống cả hai để dùng prep mesh")
        raw_ctrl = _validate_margin_control_points_input(control_points, min_points=3)
        if vertices is None or faces is None:
            if st.prep_vertices_lps is None or st.prep_faces is None:
                raise ProstheticStepError("Chưa có bề mặt IOS/trụ mài để bám vòng margin")
            surf_v, surf_f, surf_frame = st.prep_vertices_lps, st.prep_faces, "CBCT_LPS"
            ctrl_pts = ras_to_lps_points(raw_ctrl) if frame == "SLICER_RAS" else raw_ctrl
        else:
            surf_v, surf_f, surf_frame = vertices, faces, frame
            ctrl_pts = raw_ctrl
        res = snap_margin_curve_geodesic(
            surf_v,
            surf_f,
            ctrl_pts,
            frame=surf_frame,
            max_control_distance_mm=max_control_distance_mm,
            steep_dihedral_deg=steep_dihedral_deg,
        )
        st.margin_preview = res
        st.messages = [
            f"Xem trước margin K21: {len(res.vertex_ids)} đỉnh ({len(res.control_vertex_ids)} mốc), "
            f"chu vi {res.total_length_mm:.2f} mm — " + PROSTHETIC_LABELS_VI
        ]
        if res.steep_surface_warning:
            st.messages.append(
                f"CẢNH BÁO: Bề mặt quanh margin có vùng gấp gắt (góc nhị diện {res.max_dihedral_deg:.1f}°); "
                "cần kiểm tra bước nội suy KS."
            )
        return res

    # --- nút 2: K23 ---
    def build_crown_bottom(self, *, cement_spacer_mm: Any) -> CrownBottomResult:
        st = self.state
        gap = _positive("Khe xi măng", cement_spacer_mm)
        if st.margin is None:
            raise ProstheticStepError("Cần vẽ đường viền (margin) trước khi tạo đáy mão")
        try:
            _, bottom_params = _load_params(self.preset_path, gap)
            st.crown_bottom = crown_bottom_from_margin(st.margin, bottom_params)
        except (ProstheticError, MeshError) as exc:
            st.crown_bottom = None
            raise ProstheticStepError(f"Tạo đáy mão (K23) thất bại: {exc}") from exc
        vf = st.crown_bottom.verification
        st.messages = [f"Đáy mão: {st.crown_bottom.faces.shape[0]} mặt — " + PROSTHETIC_LABELS_VI]
        if isinstance(vf, dict) and vf:
            st.messages.append("Kiểm tra: " + ", ".join(f"{k}={v}" for k, v in list(vf.items())[:6]))
            if vf.get("steep_surface_warning"):
                steep_info = vf.get("steep_surface") or {}
                st.messages.append(
                    f"CẢNH BÁO: Bề mặt đáy mão gấp gắt (góc nhị diện {steep_info.get('max_dihedral_deg', 0.0):.1f}°); "
                    "cần bác sĩ kiểm tra bước nội suy KS (AUDIT-V207R)."
                )
        return st.crown_bottom

    # --- nút 3: WP-B ---
    def build_crown_tibase(self, crown_vertices: Any, crown_faces: Any, tibase_vertices: Any, tibase_faces: Any, *,
                           cement_spacer_mm: Any, screw_channel_enabled: bool, screw_channel_diameter_mm: Any = None,
                           min_thickness_mm: Optional[float] = None, chimney_reach: Optional[str] = None,
                           backend: Optional[str] = None, frame: str = "CBCT_LPS",
                           tibase_diameter_mm: Optional[float] = None,
                           emergence_profile: Optional[EmergenceProfileSpec] = None,
                           _analytic_tibase: Optional[DraftTiBasePrism] = None) -> CrownTiBaseResult:
        st = self.state
        try:
            extra_kwargs: Dict[str, Any] = {}
            if _analytic_tibase is not None:
                extra_kwargs["_analytic_tibase"] = _analytic_tibase
            r, messages = compute_crown_tibase(
                crown_vertices,
                crown_faces,
                tibase_vertices,
                tibase_faces,
                axis_lps=st.axis_lps,
                axis_origin_lps=st.axis_origin_lps,
                cement_spacer_mm=cement_spacer_mm,
                screw_channel_enabled=screw_channel_enabled,
                screw_channel_diameter_mm=screw_channel_diameter_mm,
                min_thickness_mm=min_thickness_mm,
                chimney_reach=chimney_reach,
                backend=backend,
                frame=frame,
                tibase_diameter_mm=tibase_diameter_mm,
                emergence_profile=emergence_profile,
                tibase_preset_path=self.tibase_preset_path,
                **extra_kwargs,
            )
        except ProstheticStepError:
            st.crown_tibase = None
            raise
        st.crown_tibase = r
        st.messages = messages
        return r

    # --- hiển thị ---
    def status_lines_vi(self) -> List[str]:
        st = self.state
        lines = [PROSTHETIC_LABELS_VI, f"Trạng thái duyệt: {st.review_status} (panel không duyệt bước)"]
        lines += st.messages
        if st.crown_tibase is not None:
            lines += [f"L2 còn mở: {x}" for x in st.crown_tibase.unresolved_l2]
        return lines


# --------------------------------------------------------------------------------------------------
# Cầu nối MRML (nhập lười)
# --------------------------------------------------------------------------------------------------
def extract_mesh_from_model_node(model_node: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Đỉnh (CBCT_LPS) + mặt tam giác của ``vtkMRMLModelNode``. Có transform cha -> từ chối (harden trước)."""
    if model_node is None:
        raise ProstheticStepError("Chưa chọn model")
    if getattr(model_node, "GetParentTransformNode", None) is not None and model_node.GetParentTransformNode() is not None:
        raise ProstheticStepError("Model có transform cha: hãy Harden transform trước (tránh sai lệch hình học)")
    try:
        from vtkmodules.util import numpy_support as ns
        from vtkmodules.vtkFiltersCore import vtkTriangleFilter
    except Exception as exc:  # noqa: BLE001
        raise ProstheticStepError(f"cần VTK (runtime Slicer): {exc}") from exc
    poly = model_node.GetPolyData()
    if poly is None or poly.GetNumberOfPoints() == 0:
        raise ProstheticStepError("Model rỗng")
    tri = vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()
    out = tri.GetOutput()
    v = ns.vtk_to_numpy(out.GetPoints().GetData()).astype(np.float64)
    f = ns.vtk_to_numpy(out.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    return mesh_arrays_to_lps(v, f, frame="SLICER_RAS", name=str(getattr(model_node, "GetName", lambda: "model")()))


def extract_points_from_markups(markups_node: Any, *, min_points: int = 1) -> np.ndarray:
    """Điểm điều khiển của node markups (thế giới RAS) -> CBCT_LPS (ivn.frames)."""
    if markups_node is None:
        raise ProstheticStepError("Chưa chọn node markups")
    n = int(markups_node.GetNumberOfControlPoints())
    if n < min_points:
        raise ProstheticStepError(f"Node markups cần >= {min_points} điểm (hiện {n})")
    pts = []
    for i in range(n):
        pos = [0.0, 0.0, 0.0]
        markups_node.GetNthControlPointPositionWorld(i, pos)
        pts.append(pos)
    return ras_to_lps_points(np.asarray(pts, dtype=np.float64))


def publish_mesh(vertices_lps: Any, faces: Any, *, name: str, color_rgb: Sequence[float], opacity: float = 1.0) -> Any:
    """Thêm mesh kết quả vào scene (model node mới; nháp, không ghi đè dữ liệu gốc)."""
    from .mrml_bridge import model_node_from_mesh_lps

    return model_node_from_mesh_lps(vertices_lps, faces, name=name, color_rgb=color_rgb, opacity=opacity)


def publish_closed_curve(
    points_lps: Any,
    *,
    name: str,
    color_rgb: Sequence[float] = (1.0, 0.2, 0.2),
    node: Any = None,
    save_with_scene: bool = False,
) -> Any:
    """Tạo hoặc cập nhật ``vtkMRMLMarkupsClosedCurveNode`` xem trước vòng margin (CBCT_LPS -> SLICER_RAS qua ``ivn.frames``)."""
    try:
        pts = np.asarray(points_lps, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ProstheticStepError("Đỉnh vòng margin không hợp lệ") from exc
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        raise ProstheticStepError("Vòng margin cần mảng (N>=3, 3) hữu hạn")
    pts_ras = lps_to_ras_points(pts)
    try:
        import slicer  # type: ignore
        import vtk  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise ProstheticStepError(f"Cần runtime Slicer/VTK để hiển thị vtkMRMLMarkupsClosedCurveNode: {exc}") from exc

    curve = node
    if curve is None or (getattr(curve, "GetScene", None) is not None and curve.GetScene() is None):
        curve = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", name)
    if getattr(curve, "SetSaveWithScene", None) is not None:
        curve.SetSaveWithScene(bool(save_with_scene))
    if getattr(curve, "SetAttribute", None) is not None:
        curve.SetAttribute("ImplantVN.Provenance", PROSTHETIC_LABELS_VI)
    if getattr(curve, "SetCurveTypeToLinear", None) is not None:
        curve.SetCurveTypeToLinear()
    mod = curve.StartModify() if getattr(curve, "StartModify", None) is not None else None
    try:
        if getattr(curve, "RemoveAllControlPoints", None) is not None:
            curve.RemoveAllControlPoints()
        for pt in pts_ras:
            curve.AddControlPointWorld(vtk.vtkVector3d(float(pt[0]), float(pt[1]), float(pt[2])))
    finally:
        if mod is not None and getattr(curve, "EndModify", None) is not None:
            curve.EndModify(mod)
    display = curve.GetDisplayNode() if getattr(curve, "GetDisplayNode", None) is not None else None
    if display is not None:
        r, g, b = (float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2]))
        if getattr(display, "SetSelectedColor", None) is not None:
            display.SetSelectedColor(r, g, b)
        if getattr(display, "SetColor", None) is not None:
            display.SetColor(r, g, b)
        if getattr(display, "SetSaveWithScene", None) is not None:
            display.SetSaveWithScene(bool(save_with_scene))
    return curve


def morphology_mesh(spec, shape: str):
    """Illustrative outlines in the same BL/MD/apical frame as VirtualCrownSpec."""
    from ivn.crown import _validate_spec, generate_virtual_crown
    from ivn.frames import assert_rigid
    from ivn.mesh_selfint import self_intersections

    if shape not in ("square", "oval", "triangle"):
        raise ProstheticStepError("Hình thái mão không hợp lệ")
    center, bl, md, axis, width, length, _ = _validate_spec(spec)
    frame = np.eye(4)
    frame[:3, :3] = np.column_stack((bl, md, axis))
    frame[:3, 3] = center
    assert_rigid(frame)
    v, f = generate_virtual_crown(spec)
    local = (v - center) @ frame[:3, :3]
    x, y = local[:, 0] / (width / 2), local[:, 1] / (length / 2)
    if shape == "oval":
        # Elliptical grid mapping preserves the straight cervical plane.
        local[:, 0] *= np.sqrt(1 - y*y/2)
        local[:, 1] *= np.sqrt(1 - x*x/2)
    elif shape == "triangle":
        # Lingual taper. Retain the full specified MD span on the facial side.
        local[:, 1] *= (2 + x) / 3
    v = local @ frame[:3, :3].T + center
    if self_intersections(v, f, check_patch=True)[0]:
        raise ProstheticStepError("Mão tự giao")
    return v, f


def solve_draft_crown(pose, ios_vertices_lps, *, site_fdi, shape, md_mm, bl_mm, height_mm,
                      min_wall_mm, opposing_gap_mm, proximal_gap_mm=0.25):
    """Solve against two illustrative neighbours and an opposing template.

    The registered arch supplies the radial BL reference. The three proxies
    are illustrations, never evidence of actual bite or proximal clearance.
    """
    from tempfile import TemporaryDirectory

    from ivn.crown import (CollisionSettings, VirtualCrownSpec, analyze_crown_contacts,
                           generate_virtual_crown, _validate_spec)
    from ivn.crown_eval import CrownEvalConfig, ThicknessProfile
    from ivn.ios_close import boundary_loops
    from ivn.mesh_io import write_mesh
    from ivn.mesh_selfint import self_intersections

    origin = np.asarray(pose.platform_lps, dtype=float)
    axis = np.asarray(pose.axis_lps, dtype=float)
    ios = np.asarray(ios_vertices_lps, dtype=float)
    if ios.ndim != 2 or ios.shape[1] != 3 or len(ios) < 3 or not np.isfinite(ios).all():
        raise ProstheticStepError("Cần IOS đã ghép để xác định hướng B-L")
    height = _positive("Chiều cao mão", height_mm)
    wall = _positive("Bề dày tối thiểu", min_wall_mm)
    center = origin - axis * height / 2
    spec = VirtualCrownSpec(site_fdi, tuple(center), tuple(axis), bl_mm, md_mm, height,
                            buccolingual_dir_lps=tuple(origin - ios.mean(axis=0)))
    crown = morphology_mesh(spec, shape)
    _, bl, md, axis, width, length, _ = _validate_spec(spec)
    for gap, span in ((opposing_gap_mm, height), (proximal_gap_mm, length)):
        if isinstance(gap, (bool, np.bool_)) or not math.isfinite(gap) or gap <= -span:
            raise ProstheticStepError("Khe minh họa không hợp lệ")

    def proxy(position, direction):
        return generate_virtual_crown(VirtualCrownSpec(
            site_fdi, tuple(position), tuple(direction), width, length, height, tuple(bl)))

    # Negative gaps deliberately exercise the corresponding collision mode.
    offset = md * (length + proximal_gap_mm)
    meshes = dict(crown=crown, mesial=proxy(center + offset, axis), distal=proxy(center - offset, axis),
                  opposing=proxy(center - (height + opposing_gap_mm) * axis, -axis))
    # Only min_wall and zero cervical movement enter this solve. Other
    # required config fields describe exact touch and no allowed penetration.
    config = CrownEvalConfig(occlusal_band_mm=(0., 0.), proximal_band_mm=(0., 0.),
                             occlusal_region_max_gap_mm=0., cluster_radius_mm=wall,
                             cluster_min_samples=1, max_penetration_mm=0., max_margin_gap_mm=0.,
                             min_wall_mm=wall, surface_sample_count=len(crown[0]))
    # Extract the ordered perimeter of the cervical plane, which is
    # known exactly for these parametric templates.
    basal = np.isclose((crown[0] - origin) @ axis, 0., atol=1e-10)
    cap = crown[1][basal[crown[1]].all(axis=1)]
    ring, = boundary_loops(cap, len(crown[0]))
    profile = ThicknessProfile(crown[0][ring], -axis, wall, wall, wall, wall)
    settings = CollisionSettings(direction_lps=-axis, mesiodistal_lps=md, config=config, profile=profile,
                                 inner_wall_lps=center + (crown[0] - center) / 2)
    # The public analysis API validates indexed files and invokes
    # resolve_collisions_bsr before measuring all three resulting contacts.
    with TemporaryDirectory(prefix="ivn-crown-") as folder:
        paths = {role: Path(folder) / (role + ".ply") for role in meshes}
        for role, mesh in meshes.items():
            write_mesh(paths[role], *mesh)
        result = analyze_crown_contacts(
            paths["crown"], paths["opposing"], mesial_mesh_path=paths["mesial"],
            distal_mesh_path=paths["distal"], spec=spec, contact_tolerance_mm=0.,
            min_size_mm=min(width, length, height) / 2, max_size_mm=2 * (width + length + height),
            collision_settings=settings)
    contacts = (result.mesial_contact, result.distal_contact, result.occlusal_contact)
    if any(c is None or c.penetrating or not np.isfinite(c.min_signed_distance_mm) for c in contacts):
        raise ProstheticStepError("Còn va chạm hoặc thiếu số đo sau hiệu chỉnh")
    if self_intersections(result.crown_vertices, result.crown_faces, check_patch=True)[0]:
        raise ProstheticStepError("Mão tự giao sau hiệu chỉnh")
    return result


DEFAULT_PRINT_READINESS_PRESET = (
    Path(__file__).resolve().parents[4] / "config" / "presets" / "print_model_readiness_ivn.json"
)
_PRINT_READINESS_TOP_KEYS = frozenset(
    {
        "preset_id",
        "preset_source",
        "requires_doctor_confirmation",
        "evidence_tier",
        "review_mode",
        "status_label",
        "disclaimer_vi",
        "parameters",
    }
)
_PRINT_READINESS_PARAM_KEYS = frozenset(
    {
        "min_wall_thickness_mm",
        "min_base_contact_area_mm2",
        "max_base_planarity_tol_mm",
        "min_drain_radius_mm",
        "min_mount_edge_margin_mm",
    }
)
_PRESET_TOKEN_RE = re.compile(r"\A[A-Za-z0-9_.-]{1,64}\Z", re.ASCII)


@dataclass(frozen=True)
class PrintReadinessPreset:
    """Tham số kiểm định mẫu in rỗng nạp fail-closed từ JSON (ESTIMATED / draft_ai)."""

    preset_id: str
    preset_source: str
    min_wall_thickness_mm: float
    min_base_contact_area_mm2: float
    max_base_planarity_tol_mm: float
    min_drain_radius_mm: float
    min_mount_edge_margin_mm: float
    disclaimer_vi: str
    requires_doctor_confirmation: bool = field(default=True, init=False)
    evidence_tier: str = field(default="ESTIMATED", init=False)
    review_mode: str = field(default="draft_ai", init=False)
    status_label: str = field(default="ESTIMATED", init=False)


def _reject_preset_json_constant(_token: str) -> Any:
    raise ProstheticStepError("print_readiness_preset: expected finite JSON numbers (NaN/Infinity forbidden)")


def _strict_preset_object_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ProstheticStepError("print_readiness_preset: duplicate JSON key forbidden")
        out[key] = value
    return out


def _preset_strict_token(payload: Dict[str, Any], key: str) -> str:
    val = payload[key]
    if type(val) is not str or _PRESET_TOKEN_RE.fullmatch(val) is None:
        raise ProstheticStepError(f"{key}: expected non-empty ASCII token str")
    return val


def _preset_strict_real(params: Dict[str, Any], key: str, *, allow_zero: bool) -> float:
    raw = params[key]
    if isinstance(raw, (bool, np.bool_)) or type(raw) not in (int, float):
        raise ProstheticStepError(f"parameters.{key}: expected finite real number")
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError):
        raise ProstheticStepError(f"parameters.{key}: expected finite real number") from None
    if not math.isfinite(val):
        raise ProstheticStepError(f"parameters.{key}: expected finite real number")
    if allow_zero:
        if val < 0.0:
            raise ProstheticStepError(f"parameters.{key}: expected finite real number >= 0")
    elif val <= 0.0:
        raise ProstheticStepError(f"parameters.{key}: expected finite real number > 0")
    return 0.0 if val == 0.0 else val


def load_print_readiness_preset(preset_path: Any = DEFAULT_PRINT_READINESS_PRESET) -> PrintReadinessPreset:
    """Nạp preset QC mẫu in rỗng theo cơ chế fail-closed và F06 zero-echo (không fallback mặc định)."""
    if preset_path is None or isinstance(preset_path, bool) or not isinstance(preset_path, (str, Path)):
        raise ProstheticStepError("preset_path: expected str or Path")
    path = Path(preset_path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise ProstheticStepError("print_readiness_preset: unable to read UTF-8 preset file") from None
    try:
        payload = json.loads(
            raw_text,
            parse_constant=_reject_preset_json_constant,
            object_pairs_hook=_strict_preset_object_pairs,
        )
    except ProstheticStepError:
        raise
    except (ValueError, TypeError):
        raise ProstheticStepError("print_readiness_preset: expected valid UTF-8 JSON object") from None

    if type(payload) is not dict:
        raise ProstheticStepError("print_readiness_preset: expected JSON object")

    missing = sorted(_PRINT_READINESS_TOP_KEYS.difference(payload.keys()))
    if missing:
        raise ProstheticStepError(f"print_readiness_preset: missing required key ({missing[0]})")
    if set(payload.keys()).difference(_PRINT_READINESS_TOP_KEYS):
        raise ProstheticStepError("print_readiness_preset: unexpected unknown key in root object")

    preset_id = _preset_strict_token(payload, "preset_id")
    preset_source = _preset_strict_token(payload, "preset_source")

    req_doc = payload["requires_doctor_confirmation"]
    if type(req_doc) is not bool or req_doc is not True:
        raise ProstheticStepError("requires_doctor_confirmation: expected bool True")
    ev_tier = payload["evidence_tier"]
    if type(ev_tier) is not str or ev_tier != "ESTIMATED":
        raise ProstheticStepError("evidence_tier: expected str 'ESTIMATED'")
    rev_mode = payload["review_mode"]
    if type(rev_mode) is not str or rev_mode != "draft_ai":
        raise ProstheticStepError("review_mode: expected str 'draft_ai'")
    st_label = payload["status_label"]
    if type(st_label) is not str or st_label != "ESTIMATED":
        raise ProstheticStepError("status_label: expected str 'ESTIMATED'")
    disclaimer = payload["disclaimer_vi"]
    if type(disclaimer) is not str or not disclaimer.strip():
        raise ProstheticStepError("disclaimer_vi: expected non-empty str")

    params = payload["parameters"]
    if type(params) is not dict:
        raise ProstheticStepError("parameters: expected JSON object")
    missing_p = sorted(_PRINT_READINESS_PARAM_KEYS.difference(params.keys()))
    if missing_p:
        raise ProstheticStepError(f"parameters: missing required key ({missing_p[0]})")
    if set(params.keys()).difference(_PRINT_READINESS_PARAM_KEYS):
        raise ProstheticStepError("parameters: unexpected unknown key")

    return PrintReadinessPreset(
        preset_id=preset_id,
        preset_source=preset_source,
        min_wall_thickness_mm=_preset_strict_real(params, "min_wall_thickness_mm", allow_zero=False),
        min_base_contact_area_mm2=_preset_strict_real(params, "min_base_contact_area_mm2", allow_zero=False),
        max_base_planarity_tol_mm=_preset_strict_real(params, "max_base_planarity_tol_mm", allow_zero=True),
        min_drain_radius_mm=_preset_strict_real(params, "min_drain_radius_mm", allow_zero=False),
        min_mount_edge_margin_mm=_preset_strict_real(params, "min_mount_edge_margin_mm", allow_zero=True),
        disclaimer_vi=disclaimer,
    )


def draft_print_model(
    vertices_lps: Any,
    faces: Any,
    wall_mm: Any,
    *,
    smooth_iterations: int = 1,
    decimate_fraction: float = 0.05,
    readiness_preset_path: Path = DEFAULT_PRINT_READINESS_PRESET,
) -> "PrintModel":
    from ivn.print_model import (
        DrainHoleSpec,
        PrintModelError,
        evaluate_hollow_print_readiness,
        hollow_print_model,
    )

    preset = load_print_readiness_preset(readiness_preset_path)
    try:
        model = hollow_print_model(
            vertices_lps,
            faces,
            wall_mm=wall_mm,
            prepare_open_ios=True,
            smooth_iterations=smooth_iterations,
            decimate_fraction=decimate_fraction,
        )
    except (PrintModelError, MeshError):
        raise ProstheticStepError("Không dựng được mẫu in rỗng từ IOS (fail closed)") from None
    if (
        model.build_plate_normal_lps is None
        or model.base_plane_point_lps is None
        or model.drain_center_lps is None
    ):
        raise ProstheticStepError("Thiếu thông tin mặt bàn in hoặc lỗ thoát nhựa cho kiểm định QC (fail closed)")
    try:
        drain = DrainHoleSpec(
            hole_id="DRAIN_1",
            center_lps=model.drain_center_lps,
            radius_mm=float(model.drain_radius_mm),
            axis_lps=model.build_plate_normal_lps,
        )
        qc = evaluate_hollow_print_readiness(
            model.vertices_lps,
            model.faces,
            build_plate_normal_lps=model.build_plate_normal_lps,
            base_plane_point_lps=model.base_plane_point_lps,
            min_wall_thickness_mm=preset.min_wall_thickness_mm,
            min_base_contact_area_mm2=preset.min_base_contact_area_mm2,
            max_base_planarity_tol_mm=preset.max_base_planarity_tol_mm,
            drain_holes=(drain,),
            min_drain_radius_mm=preset.min_drain_radius_mm,
            articulator_mounts=(),
            min_mount_edge_margin_mm=preset.min_mount_edge_margin_mm,
            is_hollow=True,
        )
    except (PrintModelError, MeshError):
        raise ProstheticStepError("Kiểm định sẵn sàng in rỗng thất bại (fail closed)") from None
    return replace(
        model,
        readiness_qc=qc,
        readiness_preset_source=preset.preset_source,
    )


# --------------------------------------------------------------------------------------------------
# V2-88 (BSP-M7): PHI-free contact map & screw-channel emergence QC summary (NHÁP / draft_ai)
# --------------------------------------------------------------------------------------------------

_ALLOWED_CONTACT_STATUSES = ("PASS", "FAIL", "UNKNOWN")
_ALLOWED_CHANNEL_STATUSES = ("PASS", "FAIL")
_ALLOWED_EMERGENCE_ZONES = (
    "occlusal_cingulum",
    "facial_incisal_risk",
    "non_occlusal_lateral_or_cervical",
    "UNKNOWN",
)


def _qc_strict_token(value: Any, allowed: Tuple[str, ...], field_name: str) -> str:
    """Allowlist-only built-in ``str`` validator (blocks ``EvilStr`` / subclasses without calling ``__str__``)."""
    if type(value) is not str:
        raise ProstheticStepError(f"{field_name}: phải là chuỗi chuẩn thuộc {allowed}")
    for token in allowed:
        if value == token:
            return token
    raise ProstheticStepError(f"{field_name}: giá trị không thuộc danh sách cho phép {allowed}")


def _qc_strict_float(value: Any, field_name: str, *, allow_none: bool = False) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise ProstheticStepError(f"{field_name}: thiếu số thực hữu hạn")
    if isinstance(value, (bool, np.bool_, str, bytes, complex, np.complexfloating)):
        raise ProstheticStepError(f"{field_name}: không chấp nhận bool/chuỗi/số phức")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == np.dtype(bool) or value.dtype.kind not in "fiu":
            raise ProstheticStepError(f"{field_name}: cần số thực vô hướng hữu hạn")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise ProstheticStepError(f"{field_name}: không chấp nhận bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ProstheticStepError(f"{field_name}: cần số thực hữu hạn")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ProstheticStepError(f"{field_name}: cần số thực hữu hạn (tràn số/không hợp lệ)") from exc
    if not math.isfinite(out):
        raise ProstheticStepError(f"{field_name}: phải hữu hạn (từ chối NaN/Inf)")
    return 0.0 if out == 0.0 else out


def _qc_strict_bool(value: Any, field_name: str) -> bool:
    if type(value) is not bool:
        raise ProstheticStepError(f"{field_name}: phải là bool Python thuần")
    return value


def _qc_strict_nonneg_int(value: Any, field_name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ProstheticStepError(f"{field_name}: phải là số nguyên >= 0")
    out = int(value)
    if out < 0:
        raise ProstheticStepError(f"{field_name}: phải >= 0")
    return out


def _qc_strict_band(value: Any, field_name: str) -> List[float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2 or _cb_has_bool_nested(value):
        raise ProstheticStepError(f"{field_name}: cần cặp (low, high) hữu hạn")
    lo = _qc_strict_float(value[0], f"{field_name}[0]")
    hi = _qc_strict_float(value[1], f"{field_name}[1]")
    assert lo is not None and hi is not None
    if lo > hi:
        raise ProstheticStepError(f"{field_name}: dải bị đảo ngược (low > high)")
    return [lo, hi]


def _qc_strict_vec3(value: Any, field_name: str) -> List[float]:
    if not isinstance(value, (tuple, list)) or len(value) != 3 or _cb_has_bool_nested(value):
        raise ProstheticStepError(f"{field_name}: cần tọa độ 3D hữu hạn")
    coords: List[float] = []
    for idx, elem in enumerate(value):
        val = _qc_strict_float(elem, f"{field_name}[{idx}]")
        assert val is not None
        coords.append(val)
    return coords


def _qc_validate_distance_array(
    arr: Any, field_name: str, expected_len: int, *, require_nonneg: bool = False
) -> Optional[np.ndarray]:
    if arr is None:
        return None
    if not isinstance(arr, np.ndarray) or arr.dtype == np.dtype(bool) or arr.dtype.kind not in "fiu":
        raise ProstheticStepError(f"{field_name}: mảng khoảng cách không hợp lệ")
    if arr.ndim != 1 or len(arr) != expected_len or not np.all(np.isfinite(arr)):
        raise ProstheticStepError(f"{field_name}: mảng khoảng cách không khớp số đỉnh hoặc chứa NaN/Inf")
    vals = arr.astype(np.float64, copy=False)
    if require_nonneg and bool(np.any(vals < 0.0)):
        raise ProstheticStepError(f"{field_name}: mảng khoảng cách không dấu không được âm")
    return vals


def _qc_verify_contact_context(
    name: str,
    ctx_status: str,
    min_clr: Optional[float],
    pen_area: Optional[float],
    contact_area: Optional[float],
    signed_arr: Optional[np.ndarray],
    unsigned_arr: Optional[np.ndarray],
    band: List[float],
    pen_tol: float,
    interior_min_clr: Optional[float] = None,
    solid_containment: bool = False,
) -> None:
    fields = (min_clr, pen_area, contact_area, signed_arr, unsigned_arr)
    if ctx_status == "UNKNOWN":
        if any(f is not None for f in fields) or interior_min_clr is not None or solid_containment:
            raise ProstheticStepError(f"contact_map.{name}: trạng thái UNKNOWN nhưng có số đo khác None")
        return
    if any(f is None for f in fields):
        raise ProstheticStepError(f"contact_map.{name}: trạng thái {ctx_status} nhưng thiếu số đo/mảng khoảng cách")
    assert min_clr is not None and pen_area is not None and contact_area is not None
    assert signed_arr is not None and unsigned_arr is not None
    if not np.allclose(unsigned_arr, np.abs(signed_arr), atol=1e-9, rtol=1e-9):
        raise ProstheticStepError(f"contact_map.{name}: mảng không dấu mâu thuẫn |mảng có dấu|")
    arr_min = float(np.min(signed_arr))
    arr_max = float(np.max(signed_arr))
    lo, hi = band
    if interior_min_clr is None:
        if solid_containment:
            raise ProstheticStepError(
                f"contact_map.{name}: solid_containment=True nhưng thiếu interior_min_clearance_mm"
            )
        if abs(min_clr - arr_min) > 1e-9:
            raise ProstheticStepError(f"contact_map.{name}: min_clearance mâu thuẫn mảng khoảng cách")
        if bool(np.all(signed_arr >= -pen_tol)) and pen_area > 0.0:
            raise ProstheticStepError(f"contact_map.{name}: pen_area > 0 nhưng mọi đỉnh >= -penetration_tol_mm")
        if bool(np.all(signed_arr < -pen_tol)) and pen_area <= 0.0:
            raise ProstheticStepError(f"contact_map.{name}: pen_area == 0 nhưng mọi đỉnh < -penetration_tol_mm")
        if (min_clr < -pen_tol - 1e-9) and pen_area <= 0.0:
            raise ProstheticStepError(f"contact_map.{name}: có đỉnh xuyên sâu < -penetration_tol_mm nhưng pen_area == 0")
        if (bool(np.all(signed_arr > hi)) or bool(np.all(signed_arr < lo))) and contact_area > 0.0:
            raise ProstheticStepError(f"contact_map.{name}: contact_area > 0 nhưng mọi đỉnh nằm ngoài dải [{lo}, {hi}]")
        if bool(np.all((signed_arr >= lo) & (signed_arr <= hi))) and contact_area <= 0.0:
            raise ProstheticStepError(f"contact_map.{name}: contact_area == 0 nhưng mọi đỉnh nằm trong dải [{lo}, {hi}]")
    else:
        if interior_min_clr >= arr_min - 1e-12:
            raise ProstheticStepError(
                f"contact_map.{name}: interior_min_clearance_mm phải nhỏ hơn hẳn min(mảng khoảng cách đỉnh)"
            )
        if abs(min_clr - interior_min_clr) > 1e-9:
            raise ProstheticStepError(
                f"contact_map.{name}: min_clearance mâu thuẫn interior_min_clearance_mm"
            )
        if solid_containment and min_clr >= -1e-9:
            raise ProstheticStepError(
                f"contact_map.{name}: solid_containment=True nhưng min_clearance >= 0"
            )
        if min_clr >= -pen_tol and pen_area > 0.0:
            raise ProstheticStepError(
                f"contact_map.{name}: pen_area > 0 nhưng min_clearance >= -penetration_tol_mm"
            )
        if bool(np.all(signed_arr < -pen_tol)) and pen_area <= 0.0:
            raise ProstheticStepError(
                f"contact_map.{name}: pen_area == 0 nhưng mọi đỉnh < -penetration_tol_mm"
            )
        if (not solid_containment) and (min_clr < -pen_tol - 1e-9) and pen_area <= 0.0:
            raise ProstheticStepError(
                f"contact_map.{name}: xuyên sâu nội mặt < -penetration_tol_mm nhưng pen_area == 0"
            )
        if (min_clr > hi or arr_max < lo) and contact_area > 0.0:
            raise ProstheticStepError(
                f"contact_map.{name}: contact_area > 0 nhưng phạm vi khoảng cách nằm ngoài dải [{lo}, {hi}]"
            )
        if bool(np.all((signed_arr >= lo) & (signed_arr <= hi))) and min_clr >= lo and contact_area <= 0.0:
            raise ProstheticStepError(
                f"contact_map.{name}: contact_area == 0 nhưng mọi điểm nằm trong dải [{lo}, {hi}]"
            )
    expected_pass = (not solid_containment) and (min_clr >= -pen_tol) and (pen_area == 0.0) and (lo <= min_clr <= hi)
    expected_status = "PASS" if expected_pass else "FAIL"
    if ctx_status != expected_status:
        raise ProstheticStepError(
            f"contact_map.{name}: trạng thái {ctx_status!r} mâu thuẫn số đo (kỳ vọng {expected_status!r})"
        )


def prosthetic_contact_and_channel_qc(
    contact_map: Optional[ProstheticContactMap] = None,
    channel_qc: Optional[ScrewChannelEmergenceQC] = None,
) -> Dict[str, Any]:
    """Tạo tóm tắt QC tiếp xúc phục hình + kênh vít không PHI (``ESTIMATED`` / ``draft_ai``).

    - Thuần hàm đọc: KHÔNG bao giờ thay đổi ``ReviewGraph`` hay tự duyệt bước.
    - Yêu cầu đúng kiểu runtime (``type(x) is ...``) và kiểm chéo toàn diện mọi cờ/số đo con
      (fail-closed -> :class:`ProstheticStepError`) với ``bool``/``np.bool_`` trong trường số,
      ``NaN``/``Inf``, ``str`` subclass (``EvilStr``), hoặc struct giả mạo/mâu thuẫn.
    - Đảm bảo JSON hợp lệ với ``allow_nan=False`` và luôn gắn ``requires_doctor_confirmation=True``.
    """
    contact_payload: Optional[Dict[str, Any]] = None
    channel_payload: Optional[Dict[str, Any]] = None

    if contact_map is not None:
        if type(contact_map) is not ProstheticContactMap:
            raise ProstheticStepError("contact_map phải có đúng kiểu runtime ProstheticContactMap hoặc None")
        _qc_strict_token(contact_map.frame, ("CBCT_LPS",), "contact_map.frame")
        c_status = _qc_strict_token(contact_map.status, _ALLOWED_CONTACT_STATUSES, "contact_map.status")
        occ_status = _qc_strict_token(contact_map.occlusal_status, _ALLOWED_CONTACT_STATUSES, "contact_map.occlusal_status")
        mes_status = _qc_strict_token(contact_map.mesial_status, _ALLOWED_CONTACT_STATUSES, "contact_map.mesial_status")
        dis_status = _qc_strict_token(contact_map.distal_status, _ALLOWED_CONTACT_STATUSES, "contact_map.distal_status")

        n_verts = _qc_strict_nonneg_int(contact_map.n_crown_vertices, "contact_map.n_crown_vertices")
        n_faces = _qc_strict_nonneg_int(contact_map.n_crown_faces, "contact_map.n_crown_faces")
        if n_verts < 3 or n_faces < 1:
            raise ProstheticStepError("contact_map: số đỉnh/mặt mão không hợp lệ")

        occ_sd = _qc_validate_distance_array(contact_map.occlusal_signed_distances_mm, "contact_map.occlusal_signed_distances_mm", n_verts)
        occ_ud = _qc_validate_distance_array(contact_map.occlusal_unsigned_distances_mm, "contact_map.occlusal_unsigned_distances_mm", n_verts, require_nonneg=True)
        mes_sd = _qc_validate_distance_array(contact_map.mesial_signed_distances_mm, "contact_map.mesial_signed_distances_mm", n_verts)
        mes_ud = _qc_validate_distance_array(contact_map.mesial_unsigned_distances_mm, "contact_map.mesial_unsigned_distances_mm", n_verts, require_nonneg=True)
        dis_sd = _qc_validate_distance_array(contact_map.distal_signed_distances_mm, "contact_map.distal_signed_distances_mm", n_verts)
        dis_ud = _qc_validate_distance_array(contact_map.distal_unsigned_distances_mm, "contact_map.distal_unsigned_distances_mm", n_verts, require_nonneg=True)

        pen_tol = _qc_strict_float(contact_map.penetration_tol_mm, "contact_map.penetration_tol_mm")
        assert pen_tol is not None
        if pen_tol < 0.0:
            raise ProstheticStepError("contact_map.penetration_tol_mm phải >= 0")

        occ_band = _qc_strict_band(contact_map.occlusal_contact_band_mm, "contact_map.occlusal_contact_band_mm")
        prox_band = _qc_strict_band(contact_map.interproximal_contact_band_mm, "contact_map.interproximal_contact_band_mm")

        min_occ = _qc_strict_float(contact_map.min_occlusal_clearance_mm, "contact_map.min_occlusal_clearance_mm", allow_none=True)
        occ_pen_area = _qc_strict_float(contact_map.occlusal_penetration_area_mm2, "contact_map.occlusal_penetration_area_mm2", allow_none=True)
        occ_contact_area = _qc_strict_float(contact_map.occlusal_contact_area_mm2, "contact_map.occlusal_contact_area_mm2", allow_none=True)
        min_mes = _qc_strict_float(contact_map.min_mesial_clearance_mm, "contact_map.min_mesial_clearance_mm", allow_none=True)
        mes_pen_area = _qc_strict_float(contact_map.mesial_penetration_area_mm2, "contact_map.mesial_penetration_area_mm2", allow_none=True)
        mes_contact_area = _qc_strict_float(contact_map.mesial_contact_area_mm2, "contact_map.mesial_contact_area_mm2", allow_none=True)
        min_dis = _qc_strict_float(contact_map.min_distal_clearance_mm, "contact_map.min_distal_clearance_mm", allow_none=True)
        dis_pen_area = _qc_strict_float(contact_map.distal_penetration_area_mm2, "contact_map.distal_penetration_area_mm2", allow_none=True)
        dis_contact_area = _qc_strict_float(contact_map.distal_contact_area_mm2, "contact_map.distal_contact_area_mm2", allow_none=True)

        for area_val, area_name in (
            (occ_pen_area, "occlusal_penetration_area_mm2"),
            (occ_contact_area, "occlusal_contact_area_mm2"),
            (mes_pen_area, "mesial_penetration_area_mm2"),
            (mes_contact_area, "mesial_contact_area_mm2"),
            (dis_pen_area, "distal_penetration_area_mm2"),
            (dis_contact_area, "distal_contact_area_mm2"),
        ):
            if area_val is not None and area_val < 0.0:
                raise ProstheticStepError(f"contact_map.{area_name}: diện tích phải >= 0")

        occ_int_min = _qc_strict_float(
            contact_map.occlusal_interior_min_clearance_mm,
            "contact_map.occlusal_interior_min_clearance_mm",
            allow_none=True,
        )
        mes_int_min = _qc_strict_float(
            contact_map.mesial_interior_min_clearance_mm,
            "contact_map.mesial_interior_min_clearance_mm",
            allow_none=True,
        )
        dis_int_min = _qc_strict_float(
            contact_map.distal_interior_min_clearance_mm,
            "contact_map.distal_interior_min_clearance_mm",
            allow_none=True,
        )
        occ_contain = _qc_strict_bool(contact_map.occlusal_solid_containment, "contact_map.occlusal_solid_containment")
        mes_contain = _qc_strict_bool(contact_map.mesial_solid_containment, "contact_map.mesial_solid_containment")
        dis_contain = _qc_strict_bool(contact_map.distal_solid_containment, "contact_map.distal_solid_containment")

        _qc_verify_contact_context(
            "occlusal", occ_status, min_occ, occ_pen_area, occ_contact_area, occ_sd, occ_ud, occ_band, pen_tol,
            interior_min_clr=occ_int_min, solid_containment=occ_contain,
        )
        _qc_verify_contact_context(
            "mesial", mes_status, min_mes, mes_pen_area, mes_contact_area, mes_sd, mes_ud, prox_band, pen_tol,
            interior_min_clr=mes_int_min, solid_containment=mes_contain,
        )
        _qc_verify_contact_context(
            "distal", dis_status, min_dis, dis_pen_area, dis_contact_area, dis_sd, dis_ud, prox_band, pen_tol,
            interior_min_clr=dis_int_min, solid_containment=dis_contain,
        )

        evaluated_ctx = [st for st in (occ_status, mes_status, dis_status) if st != "UNKNOWN"]
        expected_c_status = "UNKNOWN" if not evaluated_ctx else ("FAIL" if "FAIL" in evaluated_ctx else "PASS")
        if c_status != expected_c_status:
            raise ProstheticStepError(
                f"contact_map.status={c_status!r} mâu thuẫn các ngữ cảnh con (kỳ vọng {expected_c_status!r})"
            )

        omitted: List[str] = []
        if occ_status == "UNKNOWN":
            omitted.append("antagonist")
        if mes_status == "UNKNOWN":
            omitted.append("mesial")
        if dis_status == "UNKNOWN":
            omitted.append("distal")

        contact_payload = {
            "status": c_status,
            "occlusal_status": occ_status,
            "mesial_status": mes_status,
            "distal_status": dis_status,
            "omitted_contexts": omitted,
            "min_occlusal_clearance_mm": min_occ,
            "occlusal_penetration_area_mm2": occ_pen_area,
            "occlusal_contact_area_mm2": occ_contact_area,
            "min_mesial_clearance_mm": min_mes,
            "mesial_penetration_area_mm2": mes_pen_area,
            "mesial_contact_area_mm2": mes_contact_area,
            "min_distal_clearance_mm": min_dis,
            "distal_penetration_area_mm2": dis_pen_area,
            "distal_contact_area_mm2": dis_contact_area,
            "occlusal_contact_band_mm": occ_band,
            "interproximal_contact_band_mm": prox_band,
            "penetration_tol_mm": pen_tol,
            "n_crown_vertices": n_verts,
            "n_crown_faces": n_faces,
        }

    if channel_qc is not None:
        if type(channel_qc) is not ScrewChannelEmergenceQC:
            raise ProstheticStepError("channel_qc phải có đúng kiểu runtime ScrewChannelEmergenceQC hoặc None")
        _qc_strict_token(channel_qc.frame, ("CBCT_LPS",), "channel_qc.frame")
        ch_status = _qc_strict_token(channel_qc.status, _ALLOWED_CHANNEL_STATUSES, "channel_qc.status")
        zone = _qc_strict_token(channel_qc.emergence_zone, _ALLOWED_EMERGENCE_ZONES, "channel_qc.emergence_zone")
        exit_pt = _qc_strict_vec3(channel_qc.exit_point_lps, "channel_qc.exit_point_lps")
        ray_dist = _qc_strict_float(channel_qc.ray_exit_distance_mm, "channel_qc.ray_exit_distance_mm")
        ang_deg = _qc_strict_float(channel_qc.angulation_deg, "channel_qc.angulation_deg")
        min_wall = _qc_strict_float(channel_qc.min_wall_thickness_mm, "channel_qc.min_wall_thickness_mm")
        outer_clr = _qc_strict_float(channel_qc.outer_radial_clearance_mm, "channel_qc.outer_radial_clearance_mm")
        ch_rad = _qc_strict_float(channel_qc.channel_radius_mm, "channel_qc.channel_radius_mm")
        max_ang = _qc_strict_float(channel_qc.max_angulation_deg, "channel_qc.max_angulation_deg")
        req_wall = _qc_strict_float(channel_qc.required_min_wall_thickness_mm, "channel_qc.required_min_wall_thickness_mm")
        buccal_off = _qc_strict_float(channel_qc.buccal_exit_offset_mm, "channel_qc.buccal_exit_offset_mm", allow_none=True)
        lat_perf = _qc_strict_bool(channel_qc.lateral_wall_perforation, "channel_qc.lateral_wall_perforation")
        ang_ok = _qc_strict_bool(channel_qc.angulation_ok, "channel_qc.angulation_ok")
        wall_ok = _qc_strict_bool(channel_qc.wall_thickness_ok, "channel_qc.wall_thickness_ok")
        assert ray_dist is not None and ang_deg is not None and min_wall is not None and outer_clr is not None
        assert ch_rad is not None and max_ang is not None and req_wall is not None
        if ray_dist <= 0.0 or ch_rad <= 0.0 or req_wall <= 0.0 or not (0.0 < max_ang <= 180.0):
            raise ProstheticStepError("channel_qc: ngưỡng/khoảng cách kênh vít ngoài miền hợp lệ")
        if ang_deg < 0.0 or ang_deg > 180.0 or outer_clr < 0.0:
            raise ProstheticStepError("channel_qc: góc lệch hoặc khoảng cách ngoài không hợp lệ")

        # Cross-field consistency checks (P1-1 & P2-1: block forged PASS and contradictory FAIL structs).
        if ang_ok != (ang_deg <= max_ang):
            raise ProstheticStepError("channel_qc: angulation_ok mâu thuẫn angulation_deg <= max_angulation_deg")
        if lat_perf != (outer_clr <= ch_rad):
            raise ProstheticStepError("channel_qc: lateral_wall_perforation mâu thuẫn outer_radial_clearance_mm <= channel_radius_mm")
        if min_wall > (outer_clr - ch_rad) + 1e-9:
            raise ProstheticStepError("channel_qc: min_wall_thickness_mm vượt outer_radial_clearance_mm - channel_radius_mm")
        if lat_perf and min_wall > 0.0:
            raise ProstheticStepError("channel_qc: lateral_wall_perforation=True nhưng min_wall_thickness_mm > 0")
        if (not lat_perf) and (min_wall <= 0.0):
            raise ProstheticStepError("channel_qc: min_wall_thickness_mm <= 0 nhưng lateral_wall_perforation=False")
        expected_wall_ok = (not lat_perf) and (min_wall >= req_wall)
        if wall_ok != expected_wall_ok:
            raise ProstheticStepError("channel_qc: wall_thickness_ok mâu thuẫn độ dày thành/thủng thành bên")
        if buccal_off is None and zone == "facial_incisal_risk":
            raise ProstheticStepError("channel_qc: không thể gắn facial_incisal_risk khi buccal_exit_offset_mm=None")
        if buccal_off is not None and zone == "UNKNOWN":
            raise ProstheticStepError("channel_qc: không thể gắn UNKNOWN khi đã có buccal_exit_offset_mm")
        if (ang_deg >= 90.0 or lat_perf) and zone == "occlusal_cingulum":
            raise ProstheticStepError("channel_qc: không thể phân loại occlusal_cingulum khi góc >= 90° hoặc thủng thành bên")
        expected_ch_status = (
            "PASS"
            if (ang_ok and wall_ok and (not lat_perf) and (ang_deg < 90.0) and zone == "occlusal_cingulum")
            else "FAIL"
        )
        if ch_status != expected_ch_status:
            raise ProstheticStepError(
                f"channel_qc.status={ch_status!r} mâu thuẫn các cờ/số đo kênh vít (kỳ vọng {expected_ch_status!r})"
            )

        channel_payload = {
            "status": ch_status,
            "emergence_zone": zone,
            "exit_point_lps": exit_pt,
            "ray_exit_distance_mm": ray_dist,
            "angulation_deg": ang_deg,
            "min_wall_thickness_mm": min_wall,
            "outer_radial_clearance_mm": outer_clr,
            "channel_radius_mm": ch_rad,
            "max_angulation_deg": max_ang,
            "required_min_wall_thickness_mm": req_wall,
            "buccal_exit_offset_mm": buccal_off,
            "lateral_wall_perforation": lat_perf,
            "angulation_ok": ang_ok,
            "wall_thickness_ok": wall_ok,
        }

    statuses: List[str] = []
    if contact_payload is not None:
        statuses.append(contact_payload["status"])
    if channel_payload is not None:
        statuses.append(channel_payload["status"])
    if not statuses:
        overall = "UNKNOWN"
    elif "FAIL" in statuses:
        overall = "FAIL"
    elif "UNKNOWN" in statuses:
        overall = "UNKNOWN"
    else:
        overall = "PASS"

    result: Dict[str, Any] = {
        "status": overall,
        "status_label": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "research_only": True,
        "frame": "CBCT_LPS",
        "review_graph_mutated": False,
        "contact_map": contact_payload,
        "channel_qc": channel_payload,
    }
    try:
        json.dumps(result, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ProstheticStepError(f"Tóm tắt QC phục hình không tuần tự hóa JSON hợp lệ: {exc}") from exc
    return result
