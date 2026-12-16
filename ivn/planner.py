"""WP-09 / A5-04 — Implant Planner (F09): deterministic candidate generation & measurement.

Tuân thủ kiến trúc và luật cứng của ImplantVN:
- Hệ tọa độ duy nhất: ``CBCT_LPS`` (mm). Không đổi dấu LPS <-> RAS ở đây.
- Nguồn sự thật duy nhất (Single Source of Truth): mọi phép đo lâm sàng ủy thác
  trực tiếp cho các hàm lõi đã được kiểm định:
  - Clearance & collision: ``ivn.geom.batch.BatchClearanceEvaluator`` (dùng chung
    ROI-cropped EDT, fallback trực tiếp ``ivn.geom.geometry.clearance_to_structure``)
  - Bề rộng sống hàm, thiếu hụt & thành xương ngoài/trong: ``ivn.geom.geometry.width_profile``,
    ``width_deficit`` & ``bone_wall_profile``
  - Bao phủ bề mặt: ``ivn.geom.batch.surface_containment_ratio``
  - Thể tích ghép dự kiến: ``ivn.geom.geometry.planned_augmentation``
  - Chiều cao xương dưới xoang (RBH) & phần nhô/nâng xoang: ``ivn.sinus.residual_bone_height``
    (cận dưới K11) & ``ivn.sinus.implant_sinus_first_floor_protrusion_upper_bound_mm`` (cận trên K11b)
  - Quy đổi đơn vị vật liệu ghép: ``ivn.cost.graft_units``
  - Xác thực người duyệt / chặn AI: ``ivn.decision.model._validate_reviewer``
- Bất biến không xếp hạng & không lọc ngầm (Zero-Ranking & Non-Filtering):
  planner sinh lưới ứng viên tất định từ catalog được duyệt và đo các chỉ số
  hình học / phục hình / can thiệp / chi phí, KHÔNG lọc bỏ phương án theo
  ngưỡng lâm sàng, KHÔNG sắp xếp theo điểm hay trọng số, và KHÔNG gán nhãn
  "phương án tốt nhất".
- Không ngưỡng lâm sàng mặc định (``THAM_SO_MO``): ``min_wall_mm``,
  ``error_budget_mm`` và toàn bộ lưới tìm kiếm là tham số bắt buộc.
- Fail closed: đầu vào lỗi / lệch lưới affine / catalog không hợp lệ / bùng nổ
  tổ hợp → raise ``PlannerError`` / ``GeometryError`` / ``CostError``; chỉ số
  không đo được (thiếu mask tùy chọn, mask nguy cơ rỗng, ngoài FOV, trục ngoài
  xương) → ``None``, tuyệt đối không trả ``0.0`` hay ``"safe"``.
- Tương thích Python 3.9+ / NumPy 1.26+ / Windows & macOS, an toàn RAM 16 GB.
"""
from __future__ import annotations

import inspect
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, Sequence

import numpy as np
from scipy import ndimage

from ivn.bone_audit import audit_sinus_fov
from ivn.bridge import BridgeCollisionSettings, BridgeDesign, BridgeResult, BridgeSupport, build_bridge
from ivn.canal import implant_canal_clearance_mm
from ivn.catalog import CatalogError, CatalogReview
from ivn.catalog_select import (
    CatalogSelectError,
    ParametricImplantSpec,
    implant_profile_frustum_segments,
)
from ivn.cost import (
    CostError,
    GRAFT_ITEM_KEY,
    graft_units,
    load_price_catalog,
)
from ivn.decision.model import (
    Candidate,
    DecisionError,
    ImplantPlan,
    _validate_reviewer,
)
from ivn.fdi_assign import (
    FdiAssignError, ImplantLabelCandidate, ImplantLabelResult, assign_implant_label, tooth_neighbors,
    ct_gap_neighbors, estimate_missing_teeth,
)
if TYPE_CHECKING:
    from ivn.pano import FdiToothDetection
from ivn.geom.batch import (
    BatchClearanceEvaluator,
    surface_containment_ratio,
)
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import (
    CroppedOccupancy,
    Implant,
    _TruncatedSinusMask,
    _covariant_implant_surface_in_volume,
    _edt_distances_at_points,
    _eval_covariant_clearance_with_cache,
    _sample_mask_order0_hit,
    _surface_containment_ratio_from_ijk,
    bone_wall_profile,
    implant_surface_points,
    mask_discretization_bound_mm,
    planned_augmentation,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import (
    GeometryError,
    LabelMap,
    assert_affine_matches,
    validate_voxel_affine,
)
from ivn.guide import DrillKitSpec
from ivn.knowledge.corrections import angle_deg
from ivn.mesh_qc import MeshError, check_mesh
from ivn.mesh_selfint import TriangleBVH
from ivn.multi_implant import (
    CommonPathCheck,
    ImplantSite,
    ImplantSolid,
    MultiImplantError,
    check_common_insertion_path,
    check_implant_pairs,
)
from ivn.safety_link import (
    CANAL_PATH_METRICS,
    PAIR_METRICS,
    SafetyLinkConfig,
    SafetyLinkError,
    _cap_effective_mm,
    drill_envelope_diameter_mm,
    drill_tip_extent_mm,
    measure_safety,
    resolve_drill_envelope_mm,
)
from ivn.sinus import (
    ResidualBoneHeightResult,
    SinusError,
    implant_sinus_first_floor_protrusion_upper_bound_mm,
    residual_bone_height,
)

PLANNER_VERSION = "planner-0.1"
REQUIRED_FRAME = "CBCT_LPS"
_VALID_VOLUME_FRAMES = frozenset({"CBCT_LPS", "DICOM LPS (mm)"})

_UPPER_FDI = frozenset(list(range(11, 19)) + list(range(21, 29)))
_LOWER_FDI = frozenset(list(range(31, 39)) + list(range(41, 49)))
_VALID_FDI = _UPPER_FDI | _LOWER_FDI

_VALID_GRAFT_SCENARIO_TYPES = frozenset({"gbr", "sinus_lift_crestal", "sinus_lift_lateral"})
_SINUS_GRAFT_TYPES = frozenset({"sinus_lift_crestal", "sinus_lift_lateral"})

INTERVENTION_LEVEL_BY_GRAFT_TYPE: dict[str, int] = {
    "none": 0,
    "gbr": 1,
    "sinus_lift_crestal": 1,
    "sinus_lift_lateral": 2,
}

CANONICAL_METRIC_NAMES: tuple[str, ...] = (
    "clearance_canal_mm",
    "clearance_canal_effective_mm",
    "collision_canal",
    "clearance_sinus_mm",
    "clearance_sinus_effective_mm",
    "collision_sinus",
    "residual_bone_height_mm",
    "clearance_root_mm",
    "clearance_root_effective_mm",
    "collision_root",
    "buccal_wall_mm",
    "lingual_wall_mm",
    "min_bone_wall_mm",
    "min_bone_wall_effective_mm",
    "min_ridge_width_mm",
    "max_width_deficit_mm",
    "bone_containment_ratio",
    "prosthetic_angle_deg",
    "platform_offset_mm",
    "prosthetic_space_mm",
    "planned_graft_volume_mm3",
    "sinus_lift_mm",
    "intervention_level",
    "estimated_cost_vnd",
    "cost_has_uncertain_components",
    "in_catalog",
    "discretization_uncertainty_mm",
)

_CASE_REF_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_REF_RE = re.compile(r"[^A-Za-z0-9_.-]+")


class PlannerError(Exception):
    """Lỗi fail-closed ở đầu vào, cấu hình, hệ tọa độ, hoặc quá tải lưới tìm kiếm."""


class LabelMapLike(Protocol):
    """Hợp đồng tối thiểu của LabelMap từ ivn.geom.grid (A4-01)."""

    data: np.ndarray
    affine: np.ndarray


class CatalogItemLike(Protocol):
    """Hợp đồng tối thiểu của mục catalog implant (tương thích ivn.catalog.CatalogItem và WP09 SPEC)."""

    model: str
    diameter_mm: float
    length_mm: float


# ---------------------------------------------------------------------------
# Internal validation helpers (Python 3.9+ / NumPy 1.26+ safe)
# ---------------------------------------------------------------------------

def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlannerError(f"{name}: phải là chuỗi không rỗng, nhận {value!r}")
    return value.strip()


def _require_human_actor(value: object, name: str) -> str:
    """Ủy thác trực tiếp xác thực người duyệt (allowlist + danh sách cấm AI) cho ``ivn.decision.model``."""
    try:
        return _validate_reviewer(value, err_cls=PlannerError, context=name)
    except DecisionError as exc:
        raise PlannerError(str(exc)) from exc


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
    max_value: float | None = None,
) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or isinstance(value, (complex, np.complexfloating))
        or not isinstance(value, (int, float, np.number))
    ):
        raise PlannerError(f"{name}: phải là số thực hữu hạn (không phải bool), nhận {value!r}")
    try:
        f = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise PlannerError(f"{name}: số vượt phạm vi float hữu hạn, nhận {value!r}") from exc
    if not math.isfinite(f):
        raise PlannerError(f"{name}: phải hữu hạn (không NaN/Inf), nhận {value!r}")
    if min_value is not None and f < min_value:
        raise PlannerError(f"{name}: phải >= {min_value}, nhận {f}")
    if strictly_greater_than is not None and f <= strictly_greater_than:
        raise PlannerError(f"{name}: phải > {strictly_greater_than}, nhận {f}")
    if max_value is not None and f > max_value:
        raise PlannerError(f"{name}: phải <= {max_value}, nhận {f}")
    return f


def _require_strict_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise PlannerError(f"{name}: phải là số nguyên (không phải bool/float), nhận {value!r}")
    if min_value is not None and value < min_value:
        raise PlannerError(f"{name}: phải >= {min_value}, nhận {value}")
    return int(value)


def _require_vec3(value: object, name: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)):
        raise PlannerError(f"{name}: phải là bộ 3 số thực hữu hạn, nhận {value!r}")
    try:
        items = list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise PlannerError(f"{name}: phải là bộ 3 số thực hữu hạn, nhận {value!r}") from exc
    if len(items) != 3:
        raise PlannerError(f"{name}: phải có đúng 3 thành phần, nhận {len(items)}")
    return (
        _require_finite_float(items[0], f"{name}[0]"),
        _require_finite_float(items[1], f"{name}[1]"),
        _require_finite_float(items[2], f"{name}[2]"),
    )


def _require_float_tuple(
    values: object,
    name: str,
    *,
    allow_empty: bool = False,
    min_value: float | None = None,
    max_value: float | None = None,
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise PlannerError(f"{name}: phải là chuỗi số thực (tuple/list), nhận {values!r}")
    try:
        raw_list = list(values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise PlannerError(f"{name}: phải là tuple/sequence số thực, nhận {values!r}") from exc
    if not allow_empty and len(raw_list) == 0:
        raise PlannerError(f"{name}: không được rỗng")
    return tuple(
        _require_finite_float(v, f"{name}[{i}]", min_value=min_value, max_value=max_value)
        for i, v in enumerate(raw_list)
    )


def _require_str_tuple(
    values: object,
    name: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise PlannerError(f"{name}: phải là tuple/sequence chuỗi, không phải chuỗi đơn {values!r}")
    try:
        raw_list = list(values)  # type: ignore[arg-type]
    except TypeError as exc:
        raise PlannerError(f"{name}: phải là tuple/sequence chuỗi, nhận {values!r}") from exc
    if not allow_empty and len(raw_list) == 0:
        raise PlannerError(f"{name}: không được rỗng")
    return tuple(_require_non_empty_str(v, f"{name}[{i}]") for i, v in enumerate(raw_list))


def _plan_axis_normalized(axis: tuple[float, float, float]) -> tuple[float, float, float]:
    """Khớp chính xác bước chuẩn hóa ``ImplantPlan.__post_init__`` (tránh lệch 1 ULP ở ``apex_lps``)."""
    n = math.hypot(axis[0], axis[1], axis[2])
    return (axis[0] / n, axis[1] / n, axis[2] / n)


def _sampling_depths(length_mm: float, step_mm: float) -> list[float]:
    n_depth = int(math.floor(length_mm / step_mm))
    depths = [i * step_mm for i in range(n_depth + 1) if i * step_mm < length_mm - 1e-9]
    depths.append(float(length_mm))
    return depths


# ---------------------------------------------------------------------------
# Public Dataclasses (WP09_planner_SPEC.md §2.2 — Python 3.9 compatible)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OccupancyMap:
    """Bản đồ occupancy float [0, 1] 3D gắn kèm affine 4x4 (voxel -> CBCT_LPS mm).

    Dùng khi truyền ``target_bone`` dạng occupancy (từ ``rasterize_occupancy``)
    vào ``GraftScenario`` mà không phát ``DeprecationWarning`` hay mất kiểm tra affine.
    """

    data: np.ndarray
    affine: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise GeometryError(
                f"OccupancyMap.data: phải là numpy.ndarray, nhận {type(self.data).__name__}"
            )
        if self.data.ndim != 3 or any(dim <= 0 for dim in self.data.shape):
            raise GeometryError(
                f"OccupancyMap.data: phải là mảng 3D có mọi chiều > 0, nhận shape={self.data.shape}"
            )
        if self.data.dtype == np.dtype(bool) or not (
            np.issubdtype(self.data.dtype, np.floating)
            or np.issubdtype(self.data.dtype, np.integer)
        ):
            raise GeometryError(
                f"OccupancyMap.data: phải có kiểu số thực/nguyên [0, 1], nhận {self.data.dtype}"
            )
        validated_affine = validate_voxel_affine(self.affine, name="OccupancyMap.affine")
        validated_affine.setflags(write=False)
        object.__setattr__(self, "affine", validated_affine)


@dataclass(frozen=True)
class CatalogMetadata:
    """Thông tin phê duyệt catalog trụ implant của phòng khám."""

    catalog_id: str
    version: str
    approved_by: str
    source: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "catalog_id", _require_non_empty_str(self.catalog_id, "CatalogMetadata.catalog_id"))
        object.__setattr__(self, "version", _require_non_empty_str(self.version, "CatalogMetadata.version"))
        object.__setattr__(self, "approved_by", _require_human_actor(self.approved_by, "CatalogMetadata.approved_by"))
        object.__setattr__(self, "source", _require_non_empty_str(self.source, "CatalogMetadata.source"))


@dataclass(frozen=True)
class ProstheticTarget:
    """Mục tiêu phục hình (đầu ra F08 / A5-03) trong hệ ``CBCT_LPS`` (mm)."""

    site_fdi: int
    ideal_platform_lps: tuple[float, float, float]
    ideal_axis_lps: tuple[float, float, float]
    buccolingual_dir_lps: tuple[float, float, float]
    crown_id: str | None = None
    registration_transform_id: str | None = None
    crown_vertices_lps: np.ndarray | None = None
    crown_faces: np.ndarray | None = None
    prosthetic_space_mm: float | None = None
    frame: str = REQUIRED_FRAME

    def __post_init__(self) -> None:
        fdi = _require_strict_int(self.site_fdi, "ProstheticTarget.site_fdi")
        if fdi not in _VALID_FDI:
            raise PlannerError(
                f"ProstheticTarget.site_fdi: mã răng FDI vĩnh viễn không hợp lệ ({fdi})"
            )
        object.__setattr__(self, "site_fdi", fdi)

        if self.frame != REQUIRED_FRAME:
            raise PlannerError(
                f"ProstheticTarget.frame: chỉ hỗ trợ hệ tọa độ '{REQUIRED_FRAME}', nhận {self.frame!r}"
            )

        platform = _require_vec3(self.ideal_platform_lps, "ProstheticTarget.ideal_platform_lps")
        axis_raw = _require_vec3(self.ideal_axis_lps, "ProstheticTarget.ideal_axis_lps")
        bl_raw = _require_vec3(self.buccolingual_dir_lps, "ProstheticTarget.buccolingual_dir_lps")

        axis_arr = np.asarray(axis_raw, dtype=np.float64)
        axis_norm = float(np.linalg.norm(axis_arr))
        if not math.isfinite(axis_norm) or abs(axis_norm - 1.0) > 1e-3:
            raise PlannerError(
                f"ProstheticTarget.ideal_axis_lps: phải là vector đơn vị (norm={axis_norm:.6g})"
            )
        a_hat = axis_arr / axis_norm

        bl_arr = np.asarray(bl_raw, dtype=np.float64)
        bl_norm = float(np.linalg.norm(bl_arr))
        if not math.isfinite(bl_norm) or bl_norm < 1e-9:
            raise PlannerError("ProstheticTarget.buccolingual_dir_lps: vector suy biến (norm ~ 0)")
        b_perp = bl_arr - float(np.dot(bl_arr, a_hat)) * a_hat
        b_perp_norm = float(np.linalg.norm(b_perp))
        if not math.isfinite(b_perp_norm) or b_perp_norm < 1e-6 * bl_norm:
            raise PlannerError(
                "ProstheticTarget.buccolingual_dir_lps: song song với ideal_axis_lps"
            )

        object.__setattr__(self, "ideal_platform_lps", platform)
        object.__setattr__(self, "ideal_axis_lps", tuple(float(x) for x in a_hat))
        object.__setattr__(self, "buccolingual_dir_lps", bl_raw)

        if self.crown_id is not None:
            object.__setattr__(self, "crown_id", _require_non_empty_str(self.crown_id, "ProstheticTarget.crown_id"))
        if self.registration_transform_id is not None:
            object.__setattr__(
                self,
                "registration_transform_id",
                _require_non_empty_str(self.registration_transform_id, "ProstheticTarget.registration_transform_id"),
            )

        if (self.crown_vertices_lps is None) != (self.crown_faces is None):
            raise PlannerError(
                "ProstheticTarget: crown_vertices_lps và crown_faces phải cùng được cung cấp hoặc cùng None"
            )
        if self.crown_vertices_lps is not None and self.crown_faces is not None:
            try:
                qc = check_mesh(self.crown_vertices_lps, self.crown_faces)
            except MeshError as exc:
                raise PlannerError(f"ProstheticTarget: mesh mão ảo không hợp lệ: {exc}") from exc
            if not qc["ok"]:
                raise PlannerError(
                    f"ProstheticTarget: mesh mão ảo không đạt QC (degenerate={qc['degenerate_faces']}, "
                    f"non_manifold={qc['non_manifold_edges']})"
                )

        if self.prosthetic_space_mm is not None:
            space_val = _require_finite_float(
                self.prosthetic_space_mm,
                "ProstheticTarget.prosthetic_space_mm",
                min_value=0.0,
            )
            object.__setattr__(self, "prosthetic_space_mm", space_val)


@dataclass(frozen=True)
class AnatomyMasks:
    """Tập mask giải phẫu đã kiểm định lưới trên CÙNG ``Volume.affine`` (LPS mm)."""

    bone: LabelMapLike
    mandibular_canal: LabelMapLike | None = None
    maxillary_sinus: LabelMapLike | None = None
    sinus_mucosa: LabelMapLike | None = None
    adjacent_roots: LabelMapLike | None = None

    def __post_init__(self) -> None:
        if self.bone is None:
            raise PlannerError("AnatomyMasks.bone: bắt buộc, không được None")


@dataclass(frozen=True)
class GraftScenario:
    """Kịch bản ghép xương / nâng xoang DO BÁC SĨ CHỈ ĐỊNH (không tự suy diễn)."""

    graft_type: Literal["gbr", "sinus_lift_crestal", "sinus_lift_lateral"]
    indicated_by: str
    target_bone: LabelMapLike | CroppedOccupancy | np.ndarray | None
    roi: LabelMapLike | None = None
    planned_sinus_elevation_mm: float | None = None
    scenario_note: str = ""
    target_bone_affine: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.graft_type not in _VALID_GRAFT_SCENARIO_TYPES:
            raise PlannerError(
                f"GraftScenario.graft_type: phải thuộc {sorted(_VALID_GRAFT_SCENARIO_TYPES)}, "
                f"nhận {self.graft_type!r}"
            )
        object.__setattr__(
            self,
            "indicated_by",
            _require_human_actor(self.indicated_by, "GraftScenario.indicated_by"),
        )
        if not isinstance(self.scenario_note, str):
            raise PlannerError(f"GraftScenario.scenario_note: phải là str, nhận {self.scenario_note!r}")
        if self.planned_sinus_elevation_mm is not None:
            elev = _require_finite_float(
                self.planned_sinus_elevation_mm,
                "GraftScenario.planned_sinus_elevation_mm",
                min_value=0.0,
            )
            if self.graft_type not in _SINUS_GRAFT_TYPES and elev > 0.0:
                raise PlannerError(
                    f"GraftScenario: graft_type={self.graft_type!r} không tương thích với planned_sinus_elevation_mm={elev}"
                )
            object.__setattr__(self, "planned_sinus_elevation_mm", elev)


EXTRA_AXIS_SOURCE = "crown_pca"


def _normalize_extra_axes(values: object) -> tuple[tuple[float, float, float], ...]:
    """Chuẩn hóa ``extra_axes_lps``: mỗi phần tử là vector 3 hữu hạn, đơn vị (|n-1| <= 1e-3), rồi chuẩn hóa."""
    if isinstance(values, (str, bytes)) or values is None:
        raise PlannerError(f"SearchGridConfig.extra_axes_lps: phải là tuple các vector 3, nhận {values!r}")
    try:
        raw = list(values)  # type: ignore[call-overload]
    except TypeError as exc:
        raise PlannerError(f"SearchGridConfig.extra_axes_lps: phải là tuple các vector 3, nhận {values!r}") from exc
    out: list[tuple[float, float, float]] = []
    for i, ax in enumerate(raw):
        vec = _require_vec3(ax, f"SearchGridConfig.extra_axes_lps[{i}]")
        n = math.hypot(vec[0], vec[1], vec[2])
        if not math.isfinite(n) or abs(n - 1.0) > 1e-3:
            raise PlannerError(f"SearchGridConfig.extra_axes_lps[{i}]: phải là vector đơn vị (norm={n:.6g})")
        out.append((vec[0] / n, vec[1] / n, vec[2] / n))
    return tuple(out)


@dataclass(frozen=True)
class SearchGridConfig:
    """Lưới tìm kiếm rời rạc tất định quanh vị trí/trục phục hình lý tưởng.

    Không đặt ngưỡng lâm sàng mặc định — mọi khoảng dịch và góc nghiêng đều bắt buộc.
    """

    apical_offsets_mm: tuple[float, ...]
    buccolingual_offsets_mm: tuple[float, ...]
    mesiodistal_offsets_mm: tuple[float, ...]
    tilt_angles_deg: tuple[float, ...]
    tilt_azimuths_deg: tuple[float, ...]
    max_candidates: int
    allowed_implant_kinds: tuple[str, ...] | None = None
    catalog_subset_refs: tuple[str, ...] | None = None
    # K24: trục ứng viên bổ sung (vd. từ ``ivn.crown_axis``), mỗi trục ghép với MỌI offset (a,b,m), không nghiêng thêm.
    # ``()`` = tắt, kết quả bit-identical với trước K24. Không bao giờ thay ``ideal_axis_lps``.
    extra_axes_lps: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        apical = _require_float_tuple(self.apical_offsets_mm, "SearchGridConfig.apical_offsets_mm")
        bl = _require_float_tuple(self.buccolingual_offsets_mm, "SearchGridConfig.buccolingual_offsets_mm")
        md = _require_float_tuple(self.mesiodistal_offsets_mm, "SearchGridConfig.mesiodistal_offsets_mm")
        tilts = _require_float_tuple(
            self.tilt_angles_deg,
            "SearchGridConfig.tilt_angles_deg",
            min_value=0.0,
            max_value=180.0,
        )
        has_nonzero_tilt = any(t > 0.0 for t in tilts)
        azimuths = _require_float_tuple(
            self.tilt_azimuths_deg,
            "SearchGridConfig.tilt_azimuths_deg",
            allow_empty=not has_nonzero_tilt,
        )
        max_cands = _require_strict_int(
            self.max_candidates,
            "SearchGridConfig.max_candidates",
            min_value=1,
        )

        object.__setattr__(self, "apical_offsets_mm", apical)
        object.__setattr__(self, "buccolingual_offsets_mm", bl)
        object.__setattr__(self, "mesiodistal_offsets_mm", md)
        object.__setattr__(self, "tilt_angles_deg", tilts)
        object.__setattr__(self, "tilt_azimuths_deg", azimuths)
        object.__setattr__(self, "max_candidates", max_cands)

        object.__setattr__(self, "extra_axes_lps", _normalize_extra_axes(self.extra_axes_lps))

        if self.allowed_implant_kinds is not None:
            object.__setattr__(
                self,
                "allowed_implant_kinds",
                _require_str_tuple(self.allowed_implant_kinds, "SearchGridConfig.allowed_implant_kinds"),
            )
        if self.catalog_subset_refs is not None:
            object.__setattr__(
                self,
                "catalog_subset_refs",
                _require_str_tuple(self.catalog_subset_refs, "SearchGridConfig.catalog_subset_refs"),
            )


@dataclass(frozen=True)
class MeasurementConfig:
    """Tham số đo hình học — bắt buộc có người duyệt, KHÔNG có hằng số lâm sàng mặc định."""

    config_version: str
    approved_by: str
    min_wall_mm: float
    error_budget_mm: float
    depth_sample_step_mm: float = 1.0
    surface_step_mm: float = 0.1
    width_step_mm: float = 0.05
    width_max_half_mm: float = 15.0
    roi_padding_mm: float = 15.0
    affine_tol: float = 1e-4

    def __post_init__(self) -> None:
        object.__setattr__(self, "config_version", _require_non_empty_str(self.config_version, "MeasurementConfig.config_version"))
        object.__setattr__(self, "approved_by", _require_human_actor(self.approved_by, "MeasurementConfig.approved_by"))
        object.__setattr__(
            self,
            "min_wall_mm",
            _require_finite_float(self.min_wall_mm, "MeasurementConfig.min_wall_mm", strictly_greater_than=0.0),
        )
        object.__setattr__(
            self,
            "error_budget_mm",
            _require_finite_float(self.error_budget_mm, "MeasurementConfig.error_budget_mm", min_value=0.0),
        )
        object.__setattr__(
            self,
            "depth_sample_step_mm",
            _require_finite_float(
                self.depth_sample_step_mm,
                "MeasurementConfig.depth_sample_step_mm",
                strictly_greater_than=0.0,
            ),
        )
        object.__setattr__(
            self,
            "surface_step_mm",
            _require_finite_float(
                self.surface_step_mm,
                "MeasurementConfig.surface_step_mm",
                strictly_greater_than=0.0,
            ),
        )
        object.__setattr__(
            self,
            "width_step_mm",
            _require_finite_float(
                self.width_step_mm,
                "MeasurementConfig.width_step_mm",
                strictly_greater_than=0.0,
            ),
        )
        object.__setattr__(
            self,
            "width_max_half_mm",
            _require_finite_float(
                self.width_max_half_mm,
                "MeasurementConfig.width_max_half_mm",
                strictly_greater_than=0.0,
            ),
        )
        object.__setattr__(
            self,
            "roi_padding_mm",
            _require_finite_float(
                self.roi_padding_mm,
                "MeasurementConfig.roi_padding_mm",
                min_value=0.0,
            ),
        )
        object.__setattr__(
            self,
            "affine_tol",
            _require_finite_float(
                self.affine_tol,
                "MeasurementConfig.affine_tol",
                min_value=0.0,
            ),
        )


@dataclass(frozen=True)
class CostInputs:
    """Đầu vào chi phí tất định (tùy chọn). Thiếu → ``estimated_cost_vnd = None``."""

    price_catalog: dict[str, Any]
    today_iso: str | None = None
    base_items: tuple[str, ...] = ()
    graft_items_by_type: dict[str, tuple[str, ...]] = field(default_factory=dict)
    implant_item_key_by_ref: dict[str, str] = field(default_factory=dict)
    implant_item_key_by_kind: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.price_catalog, dict):
            raise PlannerError("CostInputs.price_catalog: phải là dict")
        if self.today_iso is not None:
            object.__setattr__(self, "today_iso", _require_non_empty_str(self.today_iso, "CostInputs.today_iso"))
        object.__setattr__(
            self,
            "base_items",
            _require_str_tuple(self.base_items, "CostInputs.base_items", allow_empty=True),
        )
        if not isinstance(self.graft_items_by_type, dict):
            raise PlannerError("CostInputs.graft_items_by_type: phải là dict")
        clean_graft_items: dict[str, tuple[str, ...]] = {}
        for k, v in self.graft_items_by_type.items():
            gk = _require_non_empty_str(k, "CostInputs.graft_items_by_type key")
            clean_graft_items[gk] = _require_str_tuple(
                v,
                f"CostInputs.graft_items_by_type[{gk!r}]",
                allow_empty=True,
            )
        object.__setattr__(self, "graft_items_by_type", clean_graft_items)

        for map_name in ("implant_item_key_by_ref", "implant_item_key_by_kind"):
            raw_map = getattr(self, map_name)
            if not isinstance(raw_map, dict):
                raise PlannerError(f"CostInputs.{map_name}: phải là dict")
            cleaned_map: dict[str, str] = {}
            for k, v in raw_map.items():
                ck = _require_non_empty_str(k, f"CostInputs.{map_name} key")
                cv = _require_non_empty_str(v, f"CostInputs.{map_name}[{ck!r}]")
                cleaned_map[ck] = cv
            object.__setattr__(self, map_name, cleaned_map)


@dataclass(frozen=True)
class PlannerConfig:
    """Cấu hình gộp cho một lần chạy planner (không chứa ngưỡng lâm sàng mặc định)."""

    search_grid: SearchGridConfig
    measurement: MeasurementConfig
    cost_inputs: CostInputs | None = None
    include_non_graft_baseline: bool = True
    safety: SafetyLinkConfig | None = None  # K10 opt-in: canal path / drill tip / implant pairs

    def __post_init__(self) -> None:
        if self.safety is not None and not isinstance(self.safety, SafetyLinkConfig):
            raise PlannerError("PlannerConfig.safety: phải là SafetyLinkConfig hoặc None")
        if not isinstance(self.search_grid, SearchGridConfig):
            raise PlannerError("PlannerConfig.search_grid: phải là SearchGridConfig")
        if not isinstance(self.measurement, MeasurementConfig):
            raise PlannerError("PlannerConfig.measurement: phải là MeasurementConfig")
        if self.cost_inputs is not None and not isinstance(self.cost_inputs, CostInputs):
            raise PlannerError("PlannerConfig.cost_inputs: phải là CostInputs hoặc None")
        if not isinstance(self.include_non_graft_baseline, bool):
            raise PlannerError("PlannerConfig.include_non_graft_baseline: phải là bool")


@dataclass(frozen=True)
class PlannerInput:
    """Đầu vào toàn phần của ``plan_candidates`` / ``plan_with_diagnostics``."""

    case_ref: str
    volume: Volume
    masks: AnatomyMasks
    prosthetic: ProstheticTarget
    catalog: Sequence[CatalogItemLike]
    catalog_meta: CatalogMetadata
    config: PlannerConfig
    graft_scenarios: tuple[GraftScenario, ...] = ()
    frame: str = REQUIRED_FRAME
    # Distances refer to the requested site, independent of catalog/tilt search.
    implant_label_candidates: tuple[ImplantLabelCandidate, ...] = ()
    implant_label_threshold_mm: float | None = None
    implant_label_enabled: bool = True
    implant_label: ImplantLabelResult | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if not isinstance(self.case_ref, str) or not _CASE_REF_RE.match(self.case_ref):
            raise PlannerError(
                f"PlannerInput.case_ref: phải là mã giả danh khớp {_CASE_REF_RE.pattern}, nhận {self.case_ref!r}"
            )
        if self.frame != REQUIRED_FRAME:
            raise PlannerError(
                f"PlannerInput.frame: chỉ hỗ trợ hệ tọa độ '{REQUIRED_FRAME}', nhận {self.frame!r}"
            )
        if not isinstance(self.volume, Volume):
            raise PlannerError("PlannerInput.volume: phải là ivn.geom.dicom_io.Volume")
        if not isinstance(self.masks, AnatomyMasks):
            raise PlannerError("PlannerInput.masks: phải là AnatomyMasks")
        if not isinstance(self.prosthetic, ProstheticTarget):
            raise PlannerError("PlannerInput.prosthetic: phải là ProstheticTarget")
        if not isinstance(self.catalog_meta, CatalogMetadata):
            raise PlannerError("PlannerInput.catalog_meta: phải là CatalogMetadata")
        if not isinstance(self.config, PlannerConfig):
            raise PlannerError("PlannerInput.config: phải là PlannerConfig")
        if isinstance(self.catalog, (str, bytes)):
            raise PlannerError("PlannerInput.catalog: phải là sequence các mục catalog, không phải chuỗi")
        if isinstance(self.graft_scenarios, (str, bytes)):
            raise PlannerError("PlannerInput.graft_scenarios: phải là tuple/sequence GraftScenario")
        try:
            scenarios = tuple(self.graft_scenarios)
        except TypeError as exc:
            raise PlannerError("PlannerInput.graft_scenarios: phải là sequence GraftScenario") from exc
        for idx, sc in enumerate(scenarios):
            if not isinstance(sc, GraftScenario):
                raise PlannerError(f"PlannerInput.graft_scenarios[{idx}]: phải là GraftScenario")
        object.__setattr__(self, "graft_scenarios", scenarios)
        try:
            nodes = tuple(self.implant_label_candidates)
        except TypeError as exc:
            raise PlannerError("Expected implant label candidates") from exc
        if nodes and self.implant_label_threshold_mm is None:
            raise PlannerError("Missing implant_label_threshold_mm")
        if not isinstance(self.implant_label_enabled, bool):
            raise PlannerError("implant_label_enabled must be bool")
        if self.implant_label_threshold_mm is not None:
            try:
                label = assign_implant_label(nodes, threshold_mm=self.implant_label_threshold_mm,
                                             enabled=self.implant_label_enabled)
            except FdiAssignError as exc:
                raise PlannerError(str(exc)) from exc
            object.__setattr__(self, "implant_label", label)
            nodes = label.candidates
        object.__setattr__(self, "implant_label_candidates", nodes)


@dataclass(frozen=True)
class PlannerOutput:
    """Đầu ra có chẩn đoán kèm danh sách ``Candidate`` chuẩn cho ``ivn.decision.decide``."""

    candidates: list[Candidate]
    roi_bbox_ijk: tuple[tuple[int, int, int], tuple[int, int, int]]
    pose_count: int
    catalog_count: int
    scenario_count: int
    provenance: dict[str, Any]


# ---------------------------------------------------------------------------
# Internal validated data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _NormalizedCatalogItem:
    ref: str
    safe_ref: str
    manufacturer: str
    model: str
    implant_kind: str
    diameter_mm: float
    length_mm: float
    price_item_key: str | None
    apex_diameter_mm: float | None = None
    platform_diameter_mm: float | None = None
    collar_height_mm: float = 0.0
    apical_dome_height_mm: float = 0.0
    component: str = "implant"
    collar_specified: bool = False
    dome_specified: bool = False

    @property
    def effective_platform_diameter_mm(self) -> float:
        return self.diameter_mm if self.platform_diameter_mm is None else self.platform_diameter_mm

    @property
    def effective_apex_diameter_mm(self) -> float:
        return self.diameter_mm if self.apex_diameter_mm is None else self.apex_diameter_mm

    @property
    def body_envelope_diameter_mm(self) -> float:
        """Conservative body envelope diameter covering body and apex (P0-01/P0-02)."""
        if self.apex_diameter_mm is None:
            return self.diameter_mm
        return max(self.diameter_mm, self.apex_diameter_mm)

    @property
    def envelope_diameter_mm(self) -> float:
        """Conservative cylindrical envelope diameter covering platform/collar, body, and apex (P0-01/P0-02/P0-04)."""
        vals = [self.diameter_mm]
        if self.apex_diameter_mm is not None:
            vals.append(self.apex_diameter_mm)
        if self.platform_diameter_mm is not None:
            vals.append(self.platform_diameter_mm)
        return max(vals)


@dataclass(frozen=True)
class _PoseSpec:
    pose_idx: int
    platform_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]
    plan_axis_lps: tuple[float, float, float]
    prosthetic_angle_deg: float
    platform_offset_mm: float
    source: str = "grid"


@dataclass(frozen=True)
class _ScenarioSpec:
    scenario_key: str
    graft_type: str
    scenario: GraftScenario | None
    planned_graft_volume_mm3: float | None
    augmentation_info: dict[str, Any] | None
    effective_bone_lm: LabelMap


# ---------------------------------------------------------------------------
# Input validation & normalization
# ---------------------------------------------------------------------------

def _validate_volume(vol: Volume, affine_tol: float) -> tuple[np.ndarray, tuple[float, float, float]]:
    if not isinstance(vol.data, np.ndarray) or vol.data.ndim != 3 or any(d <= 0 for d in vol.data.shape):
        raise PlannerError(
            f"Volume.data: phải là mảng 3D có mọi chiều > 0, nhận shape={getattr(vol.data, 'shape', None)}"
        )
    aff = validate_voxel_affine(vol.affine, name="volume.affine")
    sp_col = tuple(float(x) for x in np.linalg.norm(aff[:3, :3], axis=0))
    if len(vol.spacing) != 3:
        raise PlannerError(f"Volume.spacing: phải có 3 thành phần, nhận {vol.spacing!r}")
    sp = tuple(
        _require_finite_float(s, f"Volume.spacing[{i}]", strictly_greater_than=0.0)
        for i, s in enumerate(vol.spacing)
    )
    tol = max(affine_tol, 1e-4)
    if any(abs(sp[i] - sp_col[i]) > tol for i in range(3)):
        raise PlannerError(
            f"Volume.spacing {sp} không khớp độ dài cột của Volume.affine {sp_col}"
        )
    if isinstance(vol.provenance, Mapping) and "frame" in vol.provenance:
        vframe = vol.provenance["frame"]
        if not isinstance(vframe, str) or vframe not in _VALID_VOLUME_FRAMES:
            raise PlannerError(
                f"Volume.provenance['frame']: hệ tọa độ không phải CBCT_LPS/DICOM LPS, nhận {vframe!r}"
            )
    return np.linalg.inv(aff), (sp[0], sp[1], sp[2])


def _coerce_label_map(
    mask: object,
    vol: Volume,
    name: str,
    *,
    affine_tol: float,
) -> LabelMap:
    """Xác thực mask nhị phân mang affine khớp ``vol.affine`` và trả về ``LabelMap`` (zero-copy)."""
    if isinstance(mask, LabelMap):
        assert_affine_matches(mask.affine, vol.affine, name, atol=affine_tol)
        if mask.data.shape != vol.data.shape:
            raise GeometryError(f"{name}: shape {mask.data.shape} khác volume {vol.data.shape}")
        return mask
    if isinstance(mask, np.ndarray):
        raise PlannerError(
            f"{name}: ndarray trần không có affine bị từ chối (hãy bọc bằng LabelMap hoặc truyền affine tường minh)"
        )
    if hasattr(mask, "data") and hasattr(mask, "affine"):
        arr = getattr(mask, "data")
        aff = getattr(mask, "affine")
        assert_affine_matches(aff, vol.affine, name, atol=affine_tol)
        lm = LabelMap(arr, aff)
        if lm.data.shape != vol.data.shape:
            raise GeometryError(f"{name}: shape {lm.data.shape} khác volume {vol.data.shape}")
        return lm
    raise GeometryError(f"{name}: phải là LabelMap (mang .data và .affine), nhận {type(mask).__name__}")


def _prepare_target_bone(
    target_bone: object,
    target_bone_affine: np.ndarray | None,
    vol: Volume,
    name: str,
    *,
    affine_tol: float,
) -> tuple[CroppedOccupancy | LabelMap | np.ndarray, np.ndarray | None]:
    """Xác thực ``GraftScenario.target_bone`` và chuẩn hóa tham số cho ``planned_augmentation``."""
    if isinstance(target_bone, CroppedOccupancy):
        if target_bone_affine is not None:
            assert_affine_matches(
                target_bone_affine,
                target_bone.affine,
                f"{name} (target_bone_affine vs CroppedOccupancy)",
                atol=affine_tol,
            )
        assert_affine_matches(target_bone.affine, vol.affine, name, atol=affine_tol)
        if target_bone.full_shape != vol.data.shape:
            raise GeometryError(f"{name}: shape {target_bone.full_shape} khác volume {vol.data.shape}")
        return target_bone, target_bone_affine

    if isinstance(target_bone, LabelMap):
        if target_bone_affine is not None:
            assert_affine_matches(
                target_bone_affine,
                target_bone.affine,
                f"{name} (target_bone_affine vs LabelMap)",
                atol=affine_tol,
            )
        assert_affine_matches(target_bone.affine, vol.affine, name, atol=affine_tol)
        if target_bone.data.shape != vol.data.shape:
            raise GeometryError(f"{name}: shape {target_bone.data.shape} khác volume {vol.data.shape}")
        return target_bone, target_bone_affine

    if isinstance(target_bone, OccupancyMap) or (hasattr(target_bone, "data") and hasattr(target_bone, "affine")):
        arr = getattr(target_bone, "data")
        aff = getattr(target_bone, "affine")
        if target_bone_affine is not None:
            assert_affine_matches(
                target_bone_affine,
                aff,
                f"{name} (target_bone_affine vs mask.affine)",
                atol=affine_tol,
            )
        assert_affine_matches(aff, vol.affine, name, atol=affine_tol)
        if not isinstance(arr, np.ndarray) or arr.ndim != 3:
            raise GeometryError(f"{name}: data phải là numpy.ndarray 3D")
        if arr.shape != vol.data.shape:
            raise GeometryError(f"{name}: shape {arr.shape} khác volume {vol.data.shape}")
        if arr.dtype == np.dtype(bool):
            return LabelMap(arr, aff), None
        return arr, np.array(aff, dtype=np.float64, copy=True)

    if isinstance(target_bone, np.ndarray):
        if target_bone_affine is None:
            raise PlannerError(
                f"{name}: ndarray trần không có affine bị từ chối "
                "(hãy bọc bằng LabelMap/OccupancyMap hoặc truyền target_bone_affine tường minh)"
            )
        assert_affine_matches(target_bone_affine, vol.affine, name, atol=affine_tol)
        if target_bone.ndim != 3:
            raise GeometryError(f"{name}: data phải là numpy.ndarray 3D")
        if target_bone.shape != vol.data.shape:
            raise GeometryError(f"{name}: shape {target_bone.shape} khác volume {vol.data.shape}")
        return target_bone, target_bone_affine

    raise GeometryError(f"{name}: kiểu target_bone không hợp lệ ({type(target_bone).__name__})")


def _is_non_empty_target_bone(target_bone: CroppedOccupancy | LabelMap | np.ndarray) -> bool:
    """Trả False khi ``target_bone`` rỗng hoàn toàn (all-False hoặc toàn 0), giữ NaN/giá trị âm/dtype lạ qua validation."""
    if isinstance(target_bone, LabelMap):
        return bool(target_bone.data.any())
    if isinstance(target_bone, CroppedOccupancy):
        if target_bone.base_mask is not None and bool(target_bone.base_mask.data.any()):
            return True
        if target_bone.data.dtype.kind not in ("b", "i", "u", "f"):
            return True
        return target_bone.data.size > 0 and not bool(np.all(target_bone.data == 0.0))
    if target_bone.dtype.kind not in ("b", "i", "u", "f"):
        return True
    if target_bone.dtype == np.dtype(bool):
        return bool(target_bone.any())
    return target_bone.size > 0 and not bool(np.all(target_bone == 0.0))


def _extract_catalog_items(
    catalog: Sequence[CatalogItemLike],
    search_grid: SearchGridConfig,
) -> list[_NormalizedCatalogItem]:
    try:
        raw_items = list(catalog)
    except TypeError as exc:
        raise PlannerError("PlannerInput.catalog: phải là sequence không rỗng") from exc
    if len(raw_items) == 0:
        raise PlannerError("PlannerInput.catalog: danh mục implant rỗng")

    normalized: list[_NormalizedCatalogItem] = []
    seen_refs: set[str] = set()
    seen_safe_refs: set[str] = set()

    for idx, item in enumerate(raw_items):
        raw_comp = item.get("component") if isinstance(item, Mapping) else getattr(item, "component", None)
        if raw_comp is not None and (type(raw_comp) is not str or raw_comp != "implant"):
            raise PlannerError(
                f"catalog[{idx}].component: chỉ nhận component='implant' hoặc bỏ trống, nhận {raw_comp!r}"
            )
        has_ref = hasattr(item, "ref")
        has_cref = hasattr(item, "catalog_ref")
        if not has_ref and not has_cref:
            raise PlannerError(f"catalog[{idx}]: thiếu trường bắt buộc 'ref' / 'catalog_ref'")
        ref_a = getattr(item, "ref", None) if has_ref else None
        ref_b = getattr(item, "catalog_ref", None) if has_cref else None
        if ref_a is not None and ref_b is not None and str(ref_a).strip() != str(ref_b).strip():
            raise PlannerError(f"catalog[{idx}]: xung đột giữa ref={ref_a!r} và catalog_ref={ref_b!r}")
        raw_ref = ref_a if ref_a is not None else ref_b
        ref = _require_non_empty_str(raw_ref, f"catalog[{idx}].ref")

        if ref in seen_refs:
            raise PlannerError(f"catalog[{idx}]: trùng mã ref {ref!r}")
        seen_refs.add(ref)

        safe_ref = _SAFE_REF_RE.sub("_", ref).strip("_")
        if not safe_ref:
            raise PlannerError(f"catalog[{idx}]: mã ref {ref!r} không có ký tự định danh hợp lệ")
        if safe_ref in seen_safe_refs:
            raise PlannerError(f"catalog[{idx}]: trùng mã ref chuẩn hóa {safe_ref!r} từ {ref!r}")
        seen_safe_refs.add(safe_ref)

        mfg_a = getattr(item, "manufacturer", None) if hasattr(item, "manufacturer") else None
        mfg_b = getattr(item, "brand", None) if hasattr(item, "brand") else None
        manufacturer = _require_non_empty_str(
            mfg_a if mfg_a is not None else mfg_b,
            f"catalog[{idx}].manufacturer",
        )

        model = _require_non_empty_str(getattr(item, "model", None), f"catalog[{idx}].model")

        kind_a = getattr(item, "kind", None) if hasattr(item, "kind") else None
        kind_b = getattr(item, "implant_kind", None) if hasattr(item, "implant_kind") else None
        if kind_a is not None and kind_b is not None and str(kind_a).strip() != str(kind_b).strip():
            raise PlannerError(f"catalog[{idx}]: xung đột giữa kind={kind_a!r} và implant_kind={kind_b!r}")
        implant_kind = _require_non_empty_str(
            kind_a if kind_a is not None else kind_b,
            f"catalog[{idx}].kind",
        )

        diameter_mm = _require_finite_float(
            getattr(item, "diameter_mm", None),
            f"catalog[{idx}].diameter_mm",
            strictly_greater_than=0.0,
        )
        def _item_attr(field_key: str) -> Any:
            return item.get(field_key) if isinstance(item, Mapping) else getattr(item, field_key, None)

        def _extract_aliased_dim(
            aliases: tuple[str, ...],
            canonical_label: str,
            *,
            min_value: float | None = None,
            strictly_greater_than: float | None = None,
        ) -> tuple[bool, float | None]:
            vals: list[float] = []
            for key_name in aliases:
                raw_v = _item_attr(key_name)
                if raw_v is None:
                    continue
                fv = _require_finite_float(
                    raw_v,
                    f"catalog[{idx}].{key_name}",
                    min_value=min_value,
                    strictly_greater_than=strictly_greater_than,
                )
                fv = 0.0 if fv == 0.0 else fv
                if vals and vals[0] != fv:
                    raise PlannerError(
                        f"catalog[{idx}]: xung đột giữa các bí danh của {canonical_label} ({vals[0]} vs {fv})"
                    )
                vals.append(fv)
            return (len(vals) > 0, vals[0] if vals else None)

        _, apex_diameter_mm = _extract_aliased_dim(
            ("apex_diameter_mm", "apical_diameter_mm"),
            "apex_diameter_mm",
            strictly_greater_than=0.0,
        )
        length_mm = _require_finite_float(
            _item_attr("length_mm"),
            f"catalog[{idx}].length_mm",
            strictly_greater_than=0.0,
        )

        _, platform_diameter_mm = _extract_aliased_dim(
            ("platform_diameter_mm", "neck_diameter_mm", "collar_diameter_mm"),
            "platform_diameter_mm",
            strictly_greater_than=0.0,
        )

        collar_specified, opt_collar = _extract_aliased_dim(
            ("collar_height_mm", "neck_height_mm"),
            "collar_height_mm",
            min_value=0.0,
        )
        collar_height_mm = 0.0 if opt_collar is None else opt_collar
        if collar_specified and collar_height_mm >= length_mm:
            raise PlannerError(
                f"catalog[{idx}].collar_height_mm ({collar_height_mm}) phải nhỏ hơn length_mm ({length_mm})"
            )

        dome_specified, opt_dome = _extract_aliased_dim(
            ("apical_dome_height_mm", "dome_height_mm", "apex_dome_height_mm"),
            "apical_dome_height_mm",
            min_value=0.0,
        )
        apical_dome_height_mm = 0.0 if opt_dome is None else opt_dome
        if dome_specified:
            z_dome = length_mm - apical_dome_height_mm
            body_h = z_dome - collar_height_mm
            if collar_height_mm + apical_dome_height_mm >= length_mm or not (
                math.isfinite(body_h) and body_h > 0.0
            ):
                raise PlannerError(
                    f"catalog[{idx}]: collar_height_mm + apical_dome_height_mm phải nhỏ hơn length_mm ({length_mm})"
                )
            if apical_dome_height_mm > 0.0 and not (collar_height_mm < z_dome < length_mm):
                raise PlannerError(
                    f"catalog[{idx}]: apical_dome_height_mm suy biến theo độ chính xác float64"
                )

        if (
            platform_diameter_mm is not None
            and collar_height_mm == 0.0
            and platform_diameter_mm != diameter_mm
        ):
            raise PlannerError(
                f"catalog[{idx}]: collar_height_mm phải > 0 khi platform_diameter_mm ({platform_diameter_mm}) "
                f"khác diameter_mm ({diameter_mm})"
            )

        raw_price_key = _item_attr("price_item_key")
        price_item_key: str | None = None
        if raw_price_key is not None:
            price_item_key = _require_non_empty_str(raw_price_key, f"catalog[{idx}].price_item_key")

        normalized.append(
            _NormalizedCatalogItem(
                ref=ref,
                safe_ref=safe_ref,
                manufacturer=manufacturer,
                model=model,
                implant_kind=implant_kind,
                diameter_mm=diameter_mm,
                length_mm=length_mm,
                price_item_key=price_item_key,
                apex_diameter_mm=apex_diameter_mm,
                platform_diameter_mm=platform_diameter_mm,
                collar_height_mm=collar_height_mm,
                apical_dome_height_mm=apical_dome_height_mm,
                component="implant",
                collar_specified=collar_specified,
                dome_specified=dome_specified,
            )
        )

    # Explicit user catalog filters (non-clinical selection only).
    filtered = normalized
    if search_grid.allowed_implant_kinds is not None:
        allowed_kinds = set(search_grid.allowed_implant_kinds)
        filtered = [it for it in filtered if it.implant_kind in allowed_kinds]
    if search_grid.catalog_subset_refs is not None:
        subset_refs = set(search_grid.catalog_subset_refs)
        filtered = [it for it in filtered if it.ref in subset_refs]

    if not filtered:
        raise PlannerError("Không còn mục implant nào trong catalog sau khi áp dụng bộ lọc danh mục")
    return filtered


def _require_reviewed_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
) -> float:
    try:
        return _require_finite_float(
            value,
            name,
            min_value=min_value,
            strictly_greater_than=strictly_greater_than,
        )
    except PlannerError as exc:
        raise SafetyLinkError(str(exc)) from exc


def _extract_reviewed_alias_float(
    rev_item: object,
    aliases: tuple[str, ...],
    label: str,
    *,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
) -> tuple[bool, float | None]:
    vals: list[float] = []
    present = False
    for key_name in aliases:
        if not hasattr(rev_item, key_name):
            continue
        raw_v = getattr(rev_item, key_name)
        if raw_v is None:
            present = True
            vals.append(float("nan"))
            continue
        present = True
        fv = _require_reviewed_float(
            raw_v,
            f"{label}.{key_name}",
            min_value=min_value,
            strictly_greater_than=strictly_greater_than,
        )
        fv = 0.0 if fv == 0.0 else fv
        if vals:
            if math.isnan(vals[0]) or vals[0] != fv:
                raise SafetyLinkError(f"{label}: xung đột giữa các bí danh")
        else:
            vals.append(fv)
    if not present:
        return False, None
    if not vals or math.isnan(vals[0]):
        return True, None
    return True, vals[0]


def _make_bound_implant_plan(
    *,
    item: _NormalizedCatalogItem,
    platform_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    graft_type: str,
    graft_volume_mm3: float | None = None,
) -> ImplantPlan:
    """Construct ``ImplantPlan`` with real dataclass profile fields whenever profile dims are present (P0-07 / AUDIT_V2174 P0-1)."""
    has_profile = (
        item.platform_diameter_mm is not None
        or item.apex_diameter_mm is not None
        or item.collar_specified
        or item.collar_height_mm > 0.0
        or item.dome_specified
        or item.apical_dome_height_mm > 0.0
    )
    if not has_profile:
        return ImplantPlan(
            implant_kind=item.implant_kind,
            diameter_mm=item.diameter_mm,
            length_mm=item.length_mm,
            platform_lps=platform_lps,
            axis_lps=axis_lps,
            graft_type=graft_type,
            graft_volume_mm3=graft_volume_mm3,
            catalog_ref=item.ref,
        )
    eff_plat = float(item.effective_platform_diameter_mm)
    eff_apex = float(item.effective_apex_diameter_mm)
    eff_collar = float(item.collar_height_mm)
    eff_dome = float(item.apical_dome_height_mm)
    if eff_apex <= item.diameter_mm:
        try:
            ParametricImplantSpec(
                diameter_mm=item.diameter_mm,
                apical_diameter_mm=eff_apex,
                length_mm=item.length_mm,
                collar_height_mm=eff_collar,
                platform_diameter_mm=eff_plat,
                apical_dome_height_mm=eff_dome,
                catalog_ref=item.ref,
            )
        except CatalogSelectError as exc:
            raise PlannerError(str(exc)) from exc
    return ImplantPlan(
        implant_kind=item.implant_kind,
        diameter_mm=item.diameter_mm,
        length_mm=item.length_mm,
        platform_lps=platform_lps,
        axis_lps=axis_lps,
        graft_type=graft_type,
        graft_volume_mm3=graft_volume_mm3,
        catalog_ref=item.ref,
        platform_diameter_mm=eff_plat,
        collar_height_mm=eff_collar,
        apex_diameter_mm=eff_apex,
        apical_dome_height_mm=eff_dome,
    )


def _resolve_reviewed_catalog_items(
    catalog_items: list[_NormalizedCatalogItem],
    safety: SafetyLinkConfig | None,
) -> list[_NormalizedCatalogItem]:
    """Resolve reviewed implant dimensions (apex, platform, collar & dome) BEFORE ROI/solid construction (P0-01 / P0-06)."""
    if safety is None or safety.catalog_review is None:
        return catalog_items
    review = safety.catalog_review
    try:
        review.require_match()
        raw_rows = tuple(review.implants)
    except (CatalogError, TypeError) as exc:
        raise SafetyLinkError(str(exc)) from exc

    # Validate every row in catalog_review.implants upfront so malformed rows never slip past short-circuiting.
    parsed_rows: list[
        tuple[
            Any,
            str,
            float,
            float,
            float,
            bool,
            float | None,
            bool,
            float | None,
            bool,
            float | None,
        ]
    ] = []
    for rev_row in raw_rows:
        r_ref = getattr(rev_row, "ref", None)
        if type(r_ref) is not str or not r_ref.strip():
            raise SafetyLinkError("catalog_review.ref phải là chuỗi không rỗng")
        r_body = _require_reviewed_float(
            getattr(rev_row, "diameter_mm", None), "catalog_review.diameter_mm", strictly_greater_than=0.0
        )
        r_len = _require_reviewed_float(
            getattr(rev_row, "length_mm", None), "catalog_review.length_mm", strictly_greater_than=0.0
        )
        _, r_apex_opt = _extract_reviewed_alias_float(
            rev_row,
            ("apex_diameter_mm", "apical_diameter_mm"),
            "catalog_review",
            strictly_greater_than=0.0,
        )
        if r_apex_opt is None:
            raise SafetyLinkError("catalog_review thiếu apex_diameter_mm hợp lệ")
        r_has_plat, r_plat = _extract_reviewed_alias_float(
            rev_row,
            ("platform_diameter_mm", "neck_diameter_mm", "collar_diameter_mm"),
            "catalog_review",
            strictly_greater_than=0.0,
        )
        r_has_col, r_col = _extract_reviewed_alias_float(
            rev_row,
            ("collar_height_mm", "neck_height_mm"),
            "catalog_review",
            min_value=0.0,
        )
        r_has_dome, r_dome = _extract_reviewed_alias_float(
            rev_row,
            ("apical_dome_height_mm", "dome_height_mm", "apex_dome_height_mm"),
            "catalog_review",
            min_value=0.0,
        )
        parsed_rows.append(
            (rev_row, r_ref, r_body, r_len, r_apex_opt, r_has_plat, r_plat, r_has_col, r_col, r_has_dome, r_dome)
        )

    resolved: list[_NormalizedCatalogItem] = []
    for it in catalog_items:
        matching = [
            entry
            for entry in parsed_rows
            if entry[1] == it.ref
            and math.isclose(entry[2], it.diameter_mm, rel_tol=1e-9, abs_tol=1e-9)
            and math.isclose(entry[3], it.length_mm, rel_tol=1e-9, abs_tol=1e-9)
        ]
        if not matching:
            raise SafetyLinkError("Implant không khớp catalog_ref hoặc kích thước đã lưu")

        first = matching[0]
        _, _, _, _, rev_apex, has_rev_plat, rev_plat_f, has_rev_collar, rev_collar_f, has_rev_dome, rev_dome_f = first
        for entry in matching[1:]:
            if (
                not math.isclose(entry[4], rev_apex, rel_tol=1e-9, abs_tol=1e-9)
                or (entry[6] is None) != (rev_plat_f is None)
                or (entry[6] is not None and rev_plat_f is not None and not math.isclose(entry[6], rev_plat_f, rel_tol=1e-9, abs_tol=1e-9))
                or (entry[8] is None) != (rev_collar_f is None)
                or (entry[8] is not None and rev_collar_f is not None and not math.isclose(entry[8], rev_collar_f, rel_tol=1e-9, abs_tol=1e-9))
                or (entry[10] is None) != (rev_dome_f is None)
                or (entry[10] is not None and rev_dome_f is not None and not math.isclose(entry[10], rev_dome_f, rel_tol=1e-9, abs_tol=1e-9))
            ):
                raise SafetyLinkError(
                    "catalog_review chứa nhiều mục khớp implant nhưng xung đột kích thước (apex/platform/collar/dome)"
                )

        if it.apex_diameter_mm is not None and rev_apex != it.apex_diameter_mm:
            raise SafetyLinkError("apex_diameter_mm không khớp catalog_review")

        eff_plat = it.platform_diameter_mm
        if has_rev_plat:
            if rev_plat_f is None:
                if eff_plat is not None and eff_plat != it.diameter_mm:
                    raise SafetyLinkError("platform_diameter_mm không khớp catalog_review")
            else:
                if eff_plat is not None and rev_plat_f != eff_plat:
                    raise SafetyLinkError("platform_diameter_mm không khớp catalog_review")
                eff_plat = rev_plat_f

        eff_collar = it.collar_height_mm
        if has_rev_collar:
            if rev_collar_f is None:
                if it.collar_specified or eff_collar > 0.0:
                    raise SafetyLinkError("collar_height_mm không khớp catalog_review")
                eff_collar = 0.0
            else:
                if (it.collar_specified or eff_collar > 0.0) and rev_collar_f != eff_collar:
                    raise SafetyLinkError("collar_height_mm không khớp catalog_review")
                eff_collar = rev_collar_f

        eff_dome = it.apical_dome_height_mm
        if has_rev_dome:
            if rev_dome_f is None:
                if it.dome_specified or eff_dome > 0.0:
                    raise SafetyLinkError("apical_dome_height_mm không khớp catalog_review")
                eff_dome = 0.0
            else:
                if (it.dome_specified or eff_dome > 0.0) and rev_dome_f != eff_dome:
                    raise SafetyLinkError("apical_dome_height_mm không khớp catalog_review")
                eff_dome = rev_dome_f

        if eff_collar >= it.length_mm:
            raise SafetyLinkError(
                f"catalog_review.collar_height_mm ({eff_collar}) phải nhỏ hơn length_mm ({it.length_mm})"
            )
        z_dome = it.length_mm - eff_dome
        body_h = z_dome - eff_collar
        if eff_collar + eff_dome >= it.length_mm or not (
            math.isfinite(body_h) and body_h > 0.0
        ):
            raise SafetyLinkError(
                "catalog_review: collar_height_mm + apical_dome_height_mm phải nhỏ hơn length_mm"
            )
        if eff_dome > 0.0 and not (eff_collar < z_dome < it.length_mm):
            raise SafetyLinkError(
                "catalog_review: apical_dome_height_mm suy biến theo độ chính xác float64"
            )
        if eff_plat is not None and eff_collar == 0.0 and eff_plat != it.diameter_mm:
            raise SafetyLinkError(
                f"catalog_review: collar_height_mm phải > 0 khi platform_diameter_mm ({eff_plat}) "
                f"khác diameter_mm ({it.diameter_mm})"
            )
        resolved.append(
            _NormalizedCatalogItem(
                ref=it.ref,
                safe_ref=it.safe_ref,
                manufacturer=it.manufacturer,
                model=it.model,
                implant_kind=it.implant_kind,
                diameter_mm=it.diameter_mm,
                length_mm=it.length_mm,
                price_item_key=it.price_item_key,
                apex_diameter_mm=rev_apex,
                platform_diameter_mm=eff_plat,
                collar_height_mm=eff_collar,
                apical_dome_height_mm=eff_dome,
                component=it.component,
                collar_specified=it.collar_specified or has_rev_collar,
                dome_specified=it.dome_specified or has_rev_dome,
            )
        )
    return resolved


def _build_local_basis(prosthetic: ProstheticTarget) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dựng cơ sở trực chuẩn thuận tay phải (b_hat, m_hat, a_hat) trong CBCT_LPS."""
    a_hat = np.asarray(prosthetic.ideal_axis_lps, dtype=np.float64)
    a_hat = a_hat / float(np.linalg.norm(a_hat))

    bl = np.asarray(prosthetic.buccolingual_dir_lps, dtype=np.float64)
    b_perp = bl - float(np.dot(bl, a_hat)) * a_hat
    b_norm = float(np.linalg.norm(b_perp))
    if not math.isfinite(b_norm) or b_norm < 1e-9:
        raise PlannerError("buccolingual_dir_lps song song với ideal_axis_lps")
    b_hat = b_perp / b_norm
    m_hat = np.cross(a_hat, b_hat)
    m_hat = m_hat / float(np.linalg.norm(m_hat))

    basis = np.column_stack([b_hat, m_hat, a_hat])
    det = float(np.linalg.det(basis))
    if det <= 0.999:
        raise PlannerError(f"Cơ sở cục bộ không thuận tay phải (det={det:.6f})")
    return b_hat, m_hat, a_hat


def suggest_ct_site(site_fdi: int, teeth: Sequence[FdiToothDetection], *,
                    width_mm: float | None = None, width_source: str | None = None) -> dict:
    """R11 / EXE!14084fc10. Return a bracketed CT midpoint only, never a pose."""
    result = dict(label="ESTIMATED", review_status="draft_ai", requires_doctor_confirmation=True,
                  frame=REQUIRED_FRAME, center_lps=None, status="ambiguous", site_fdi=site_fdi)
    pair = ct_gap_neighbors(site_fdi, [t.fdi for t in teeth], [t.s_mm for t in teeth])
    if pair is None or any(t.quadrant != t.fdi // 10 or t.centroid_lps is None
                           or not 0 < t.confidence <= 1 or "low_confidence" in t.flags for t in teeth):
        return result
    a, b = (teeth[i] for i in pair)
    if not a.mesiodistal_width_mm or not b.mesiodistal_width_mm:
        return dict(result, reason="missing_neighbor_width")
    wa, wb = (_require_finite_float(t.mesiodistal_width_mm, "width", strictly_greater_than=0.0)
              for t in (a, b))
    span = float(b.s_mm) - float(a.s_mm)
    gap = span - (wa + wb) / 2
    centers = [_require_vec3(t.centroid_lps, "CT centroid") for t in teeth]
    if not math.isfinite(gap) or gap <= 0 or len(set(centers)) != len(teeth):
        return dict(result, reason="overlap_or_duplicate")
    count = estimate_missing_teeth(site_fdi, gap, width_mm=width_mm, width_source=width_source)
    if count["count"] != 1:
        return dict(result, estimate=count)
    # Interpolate the midpoint of the free span, allowing unequal neighbour widths.
    fraction = (wa + gap) / (2 * span)
    p, q = (np.asarray(centers[i]) for i in pair)
    center = (1 - fraction) * p + fraction * q
    return dict(result, estimate=count, status="suggestion", center_lps=tuple(center.tolist()))


def _ridge_exit(mask: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> float | None:
    """First inside-to-empty cell face along a unit-mm ray expressed in IJK.

    Crossing a grid boundary cannot stand in for a measured cortical exit.
    Recompute face times from the origin to avoid accumulated stepping error.
    """
    cell = np.floor(origin + 0.5).astype(np.int64)
    size = np.asarray(mask.shape[::-1])
    step = np.sign(direction).astype(np.int64)
    distance = 0.0
    while np.all((cell >= 0) & (cell < size)):
        if not mask[tuple(cell[::-1])]:
            return distance if distance >= 0.5 else None
        times = np.divide(cell + 0.5 * step - origin, direction,
                          out=np.full(3, np.inf), where=step != 0)
        distance = float(times.min())
        if distance >= 10.0:
            return None
        crossed = times == distance
        cell[crossed] += step[crossed]
    return None


def suggest_ridge_center(volume: Volume, bone: LabelMapLike, target: ProstheticTarget, *,
                         affine_tol: float = 1e-4) -> dict:
    """R11 / EXE!141438510. Use the segmented bone limits in the target's BL plane."""
    inv, _ = _validate_volume(volume, affine_tol)
    mask = _coerce_label_map(bone, volume, "bone", affine_tol=affine_tol).data
    bl, _, axis = _build_local_basis(target)
    platform = np.asarray(target.ideal_platform_lps)
    direction = inv[:3, :3] @ bl
    pairs = []
    for depth in range(15, 26):
        origin = inv[:3, :3] @ (platform + (depth / 10) * axis) + inv[:3, 3]
        left = _ridge_exit(mask, origin, -direction)
        right = _ridge_exit(mask, origin, direction)
        if left is not None and right is not None:
            pairs.append((-left, right))
    report = dict(label="ESTIMATED", review_status="draft_ai", requires_doctor_confirmation=True,
                  preset_source="bsr_observed", limits_source="segmented_bone", frame=REQUIRED_FRAME,
                  pair_count=len(pairs), offset_mm=None, center_lps=None)
    if not pairs:
        return dict(report, reason="no_paired_limits")
    offset = math.fsum(a + b for a, b in pairs) / (2 * len(pairs))
    if not all(a < offset < b for a, b in pairs):
        return dict(report, reason="inconsistent_limits")
    return dict(report, offset_mm=offset, center_lps=tuple((platform + offset * bl).tolist()))


def _build_unique_tilt_pairs(search_grid: SearchGridConfig) -> list[tuple[float, float]]:
    """Khử trùng góc nghiêng 0° trên các phương vị (SPEC §3.2.1)."""
    pairs: list[tuple[float, float]] = []
    zero_added = False
    for theta in search_grid.tilt_angles_deg:
        if theta == 0.0:
            if not zero_added:
                pairs.append((0.0, 0.0))
                zero_added = True
        else:
            for phi in search_grid.tilt_azimuths_deg:
                pairs.append((float(theta), float(phi)))
    return pairs


def _generate_poses(
    prosthetic: ProstheticTarget,
    search_grid: SearchGridConfig,
    b_hat: np.ndarray,
    m_hat: np.ndarray,
    a_hat: np.ndarray,
    tilt_pairs: list[tuple[float, float]],
) -> list[_PoseSpec]:
    """Sinh danh sách pose tất định theo thứ tự apical -> BL -> MD -> (tilt, azimuth)."""
    p0 = np.asarray(prosthetic.ideal_platform_lps, dtype=np.float64)
    poses: list[_PoseSpec] = []
    pose_idx = 0
    for da in search_grid.apical_offsets_mm:
        for db in search_grid.buccolingual_offsets_mm:
            for dm in search_grid.mesiodistal_offsets_mm:
                p = p0 + da * a_hat + db * b_hat + dm * m_hat
                p_tuple = (float(p[0]), float(p[1]), float(p[2]))
                offset_mm = float(math.dist(p_tuple, prosthetic.ideal_platform_lps))
                for theta_deg, phi_deg in tilt_pairs:
                    if theta_deg == 0.0:
                        axis_vec = a_hat.copy()
                    else:
                        theta_rad = math.radians(theta_deg)
                        phi_rad = math.radians(phi_deg)
                        u_perp = math.cos(phi_rad) * b_hat + math.sin(phi_rad) * m_hat
                        axis_vec = math.cos(theta_rad) * a_hat + math.sin(theta_rad) * u_perp
                        axis_vec = axis_vec / float(np.linalg.norm(axis_vec))
                    axis_tuple = (float(axis_vec[0]), float(axis_vec[1]), float(axis_vec[2]))
                    plan_axis = _plan_axis_normalized(axis_tuple)
                    ang_deg = float(angle_deg(plan_axis, prosthetic.ideal_axis_lps))
                    poses.append(
                        _PoseSpec(
                            pose_idx=pose_idx,
                            platform_lps=p_tuple,
                            axis_lps=axis_tuple,
                            plan_axis_lps=plan_axis,
                            prosthetic_angle_deg=ang_deg,
                            platform_offset_mm=offset_mm,
                        )
                    )
                    pose_idx += 1
    # K24: trục bổ sung (crown_pca) ghép với mọi offset, đặt SAU toàn bộ pose lưới (chỉ số pose cũ không đổi).
    for extra in search_grid.extra_axes_lps:
        e_dot = float(np.dot(np.asarray(extra, dtype=np.float64), a_hat))
        if not e_dot > 1e-6:
            raise PlannerError(
                "SearchGridConfig.extra_axes_lps: trục bổ sung phải lệch < 90° so với ideal_axis_lps "
                f"(cos={e_dot:.6g})"
            )
        axis_tuple = (float(extra[0]), float(extra[1]), float(extra[2]))
        plan_axis = _plan_axis_normalized(axis_tuple)
        ang_deg = float(angle_deg(plan_axis, prosthetic.ideal_axis_lps))
        for da in search_grid.apical_offsets_mm:
            for db in search_grid.buccolingual_offsets_mm:
                for dm in search_grid.mesiodistal_offsets_mm:
                    p = p0 + da * a_hat + db * b_hat + dm * m_hat
                    p_tuple = (float(p[0]), float(p[1]), float(p[2]))
                    offset_mm = float(math.dist(p_tuple, prosthetic.ideal_platform_lps))
                    poses.append(
                        _PoseSpec(
                            pose_idx=pose_idx,
                            platform_lps=p_tuple,
                            axis_lps=axis_tuple,
                            plan_axis_lps=plan_axis,
                            prosthetic_angle_deg=ang_deg,
                            platform_offset_mm=offset_mm,
                            source=EXTRA_AXIS_SOURCE,
                        )
                    )
                    pose_idx += 1
    return poses


# ---------------------------------------------------------------------------
# Batch union ROI bounding box computation
# ---------------------------------------------------------------------------

def _lps_to_index_fast(pts: np.ndarray, inv_affine: np.ndarray) -> np.ndarray:
    pts2 = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    return pts2 @ inv_affine[:3, :3].T + inv_affine[:3, 3]


def _cylinder_fov_gap_mm(
    entry_lps: tuple[float, float, float],
    apex_lps: tuple[float, float, float],
    radius_mm: float,
    vol_shape_kji: tuple[int, int, int],
    inv_affine: np.ndarray,
) -> float:
    """Exact analytic signed FOV margin (mm) of a finite cylinder across all 3 grid axes (SE(3)-invariant, P1-04).

    Projects both circular end-disks along every voxel-grid axis normal via exact cross-product
    ``r * ||g_m x u||`` in index space, avoiding rotational flips from discrete angular surface
    sampling and catastrophic cancellation at flush tangency. Positive/zero means fully inside
    ``[0, shape - 1]``.
    """
    if (
        isinstance(radius_mm, (bool, np.bool_))
        or isinstance(radius_mm, (complex, np.complexfloating))
        or not isinstance(radius_mm, (int, float, np.number))
    ):
        return -math.inf
    try:
        r_val = float(radius_mm)
    except (OverflowError, TypeError, ValueError):
        return -math.inf
    if not math.isfinite(r_val) or r_val <= 0.0:
        return -math.inf
    if isinstance(entry_lps, (str, bytes)) or isinstance(apex_lps, (str, bytes)):
        return -math.inf
    try:
        e_list = list(entry_lps)
        a_list = list(apex_lps)
        if len(e_list) != 3 or len(a_list) != 3:
            return -math.inf
        for v in (*e_list, *a_list):
            if (
                isinstance(v, (bool, np.bool_))
                or isinstance(v, (complex, np.complexfloating))
                or not isinstance(v, (int, float, np.number))
            ):
                return -math.inf
        p0 = np.array([float(v) for v in e_list], dtype=np.float64)
        p1 = np.array([float(v) for v in a_list], dtype=np.float64)
    except (OverflowError, TypeError, ValueError):
        return -math.inf
    if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1))):
        return -math.inf
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if not math.isfinite(length) or length <= 1e-12:
        return -math.inf
    u = d / length
    ends = _lps_to_index_fast(np.vstack((p0, p1)), inv_affine)
    if not np.all(np.isfinite(ends)):
        return -math.inf
    g = inv_affine[:3, :3]
    g_norm = np.linalg.norm(g, axis=1)
    # Exact cross-product projection ||g_m x u|| = ||g_m|| sin(theta) avoids sqrt(1 - cos^2) cancellation
    # at exact flush tangency and small tilt angles (P2-15).
    radial_idx = r_val * np.linalg.norm(np.cross(g, u), axis=1)
    nk, nj, ni = vol_shape_kji
    upper_idx = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    lo_margin_idx = np.min(ends, axis=0) - radial_idx
    hi_margin_idx = upper_idx - (np.max(ends, axis=0) + radial_idx)
    min_margin_idx = np.minimum(lo_margin_idx, hi_margin_idx)
    inv_gnorm = 1.0 / np.maximum(1e-15, g_norm)
    gap_mm = float(np.min(min_margin_idx * inv_gnorm))
    return gap_mm if math.isfinite(gap_mm) else -math.inf


def _cylinder_in_fov_analytic(
    entry_lps: tuple[float, float, float],
    apex_lps: tuple[float, float, float],
    radius_mm: float,
    vol_shape_kji: tuple[int, int, int],
    inv_affine: np.ndarray,
) -> bool:
    gap_mm = _cylinder_fov_gap_mm(entry_lps, apex_lps, radius_mm, vol_shape_kji, inv_affine)
    return math.isfinite(gap_mm) and gap_mm >= -1e-12


def _compute_batch_roi_ijk(
    poses: list[_PoseSpec],
    catalog_items: list[_NormalizedCatalogItem],
    vol_shape_kji: tuple[int, int, int],
    inv_affine: np.ndarray,
    spacing: tuple[float, float, float],
    measurement: MeasurementConfig,
    safety: SafetyLinkConfig | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Tính hộp bao voxel ``((lo_i, lo_j, lo_k), (hi_i, hi_j, hi_k))`` bao các ứng viên trong FOV + đệm."""
    nk, nj, ni = vol_shape_kji
    shape_ijk = np.array([ni, nj, nk], dtype=np.int64)
    shape_f = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)

    max_r = max(it.envelope_diameter_mm for it in catalog_items) * 0.5
    max_l = max(it.length_mm for it in catalog_items)
    min_l = min(it.length_mm for it in catalog_items)

    drill_extents: dict[str, float] = {}
    if safety is not None and safety.canal is not None and safety.canal.drill is not None:
        drill_cfg = safety.canal.drill
        for it in catalog_items:
            dummy_plan = _make_bound_implant_plan(
                item=it,
                platform_lps=(0.0, 0.0, 0.0),
                axis_lps=(0.0, 0.0, 1.0),
                graft_type="none",
            )
            d_ext, d_diam, _ = resolve_drill_envelope_mm(
                dummy_plan,
                drill_cfg,
                config=safety,
                apex_diameter_mm=it.apex_diameter_mm,
                platform_diameter_mm=it.effective_platform_diameter_mm,
                collar_height_mm=it.collar_height_mm,
            )
            max_r = max(max_r, 0.5 * d_diam)
            if d_ext is not None:
                drill_extents[it.ref] = d_ext
                max_l = max(max_l, d_ext)

    in_fov_ends: list[np.ndarray] = []
    for p in poses:
        p_arr = np.asarray(p.platform_lps, dtype=np.float64)
        a_arr = np.asarray(p.plan_axis_lps, dtype=np.float64)
        p_ijk = _lps_to_index_fast(p_arr, inv_affine)[0]
        if np.any(p_ijk < 0.0) or np.any(p_ijk > shape_f):
            continue
        min_apex_ijk = _lps_to_index_fast(p_arr + min_l * a_arr, inv_affine)[0]
        if np.any(min_apex_ijk < 0.0) or np.any(min_apex_ijk > shape_f):
            continue
        in_fov_ends.append(p_arr)
        max_apex = p_arr + max_l * a_arr
        max_apex_ijk = _lps_to_index_fast(max_apex, inv_affine)[0]
        if np.all(max_apex_ijk >= 0.0) and np.all(max_apex_ijk <= shape_f):
            in_fov_ends.append(max_apex)
        else:
            for it in catalog_items:
                for cand_l in (it.length_mm, drill_extents.get(it.ref)):
                    if cand_l is None:
                        continue
                    cand_apex = p_arr + cand_l * a_arr
                    cand_ijk = _lps_to_index_fast(cand_apex, inv_affine)[0]
                    if np.all(cand_ijk >= 0.0) and np.all(cand_ijk <= shape_f):
                        in_fov_ends.append(cand_apex)

    if not in_fov_ends:
        return (0, 0, 0), (0, 0, 0)

    all_ends = np.vstack(in_fov_ends)
    pad_mm = (
        max(measurement.roi_padding_mm, measurement.width_max_half_mm, measurement.error_budget_mm)
        + max_r
        + 2.0 * max(spacing)
    )
    lps_min = all_ends.min(axis=0) - pad_mm
    lps_max = all_ends.max(axis=0) + pad_mm

    corners = np.array(
        [
            [x, y, z]
            for x in (lps_min[0], lps_max[0])
            for y in (lps_min[1], lps_max[1])
            for z in (lps_min[2], lps_max[2])
        ],
        dtype=np.float64,
    )
    ijk = _lps_to_index_fast(corners, inv_affine)

    lo = np.clip(np.floor(ijk.min(axis=0)).astype(np.int64) - 2, 0, shape_ijk)
    hi = np.clip(np.ceil(ijk.max(axis=0)).astype(np.int64) + 3, 0, shape_ijk)
    hi = np.maximum(hi, lo)
    return (int(lo[0]), int(lo[1]), int(lo[2])), (int(hi[0]), int(hi[1]), int(hi[2]))


# ---------------------------------------------------------------------------
# Deterministic cost helper
# ---------------------------------------------------------------------------

def _validate_price_catalog(cost_inputs: CostInputs) -> dict[str, Any]:
    """Xác thực bảng giá qua ``ivn.cost.load_price_catalog`` (fail closed nếu hết hạn/lỗi)."""
    today = cost_inputs.today_iso
    if today is None:
        checked = cost_inputs.price_catalog.get("checked_on")
        if isinstance(checked, str) and checked.strip():
            today = checked.strip()
        else:
            raise PlannerError(
                "CostInputs: bắt buộc truyền 'today_iso' khi price_catalog chưa có 'checked_on'"
            )
    return load_price_catalog(cost_inputs.price_catalog, today)


def _estimate_candidate_cost(
    item: _NormalizedCatalogItem,
    graft_type: str,
    planned_graft_volume_mm3: float | None,
    cost_inputs: CostInputs | None,
    validated_price_catalog: dict[str, Any] | None,
) -> tuple[int | None, bool | None]:
    """Ước tính chi phí tất định (VND) cho ứng viên chưa duyệt (KHÔNG giả mạo ``approved=True``).

    Ủy thác quy đổi số đơn vị ghép cho ``ivn.cost.graft_units`` (nguồn sự thật duy nhất)
    cùng hằng số ``GRAFT_ITEM_KEY``. Trả ``(None, None)`` nếu thiếu bảng giá,
    thiếu hạng mục, hoặc cần ghép nhưng không đo được thể tích ghép.
    """
    if cost_inputs is None or validated_price_catalog is None:
        return None, None

    cat_items: dict[str, int] = validated_price_catalog["items"]

    implant_key: str | None = item.price_item_key
    if implant_key is None:
        implant_key = cost_inputs.implant_item_key_by_ref.get(item.ref)
    if implant_key is None:
        implant_key = cost_inputs.implant_item_key_by_kind.get(item.implant_kind)
    if implant_key is None and item.ref in cat_items:
        implant_key = item.ref

    if implant_key is None or implant_key not in cat_items:
        return None, None

    fixed_keys: list[str] = [implant_key]
    fixed_keys.extend(cost_inputs.base_items)
    fixed_keys.extend(cost_inputs.graft_items_by_type.get(graft_type, ()))

    total_vnd = 0
    has_uncertain = False
    for key in fixed_keys:
        if key not in cat_items:
            return None, None
        total_vnd += int(cat_items[key])
        if key == GRAFT_ITEM_KEY:
            has_uncertain = True

    if graft_type != "none":
        if planned_graft_volume_mm3 is None:
            return None, None
        units = graft_units(planned_graft_volume_mm3 / 1000.0)
        if units > 0:
            if GRAFT_ITEM_KEY in fixed_keys:
                raise CostError(
                    f"Cấu hình chi phí vừa có '{GRAFT_ITEM_KEY}' trong danh mục cố định vừa có thể tích ghép — tránh tính trùng"
                )
            if GRAFT_ITEM_KEY not in cat_items:
                return None, None
            total_vnd += int(units * cat_items[GRAFT_ITEM_KEY])
            has_uncertain = True

    return int(total_vnd), bool(has_uncertain)


def _orthonormal_perp(
    axis: np.ndarray,
    frame_basis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if frame_basis is None:
        ref = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(float(axis[0])) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
    else:
        ref = (
            frame_basis[:, 0]
            if abs(float(np.dot(axis, frame_basis[:, 0]))) < 0.9
            else frame_basis[:, 1]
        )
    u = np.cross(axis, ref)
    u = u / float(np.linalg.norm(u))
    w = np.cross(axis, u)
    return u, w


def _stabilized_apex_lps(
    entry_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    length_mm: float,
) -> tuple[float, float, float]:
    """Compute ``entry_lps + length_mm * axis_lps`` ensuring ``||apex - entry|| >= length_mm`` at large translations."""
    e = np.asarray(entry_lps, dtype=np.float64)
    ax = np.asarray(axis_lps, dtype=np.float64)
    ax_norm = float(np.linalg.norm(ax))
    if ax_norm > 0.0 and ax_norm != 1.0:
        ax = ax / ax_norm
    base_len = float(length_mm)
    apex = (
        float(e[0] + base_len * ax[0]),
        float(e[1] + base_len * ax[1]),
        float(e[2] + base_len * ax[2]),
    )
    delta = max(1e-16, base_len * 1e-16)
    for _ in range(36):
        if float(np.linalg.norm(np.asarray(apex, dtype=np.float64) - e)) >= base_len:
            break
        eff_len = base_len + delta
        apex = (
            float(e[0] + eff_len * ax[0]),
            float(e[1] + eff_len * ax[1]),
            float(e[2] + eff_len * ax[2]),
        )
        delta *= 2.0
    return apex


def _covariant_implant_surface_points_and_ijk(
    imp: Implant,
    *,
    axis_lps: tuple[float, float, float],
    exact_length_mm: float,
    step_mm: float,
    vol_origin: np.ndarray,
    r_vox: np.ndarray,
    spacing: tuple[float, float, float],
    stabilize_exact_multiples: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample cylinder envelope in SE(3)-covariant voxel frame ``r_vox`` (P2-02).

    Bit-identical to ``implant_surface_points(imp, step_mm)`` on untransformed axis-aligned grids,
    while preserving invariant sample counts, ring angles, and translation-free IJK coordinates
    under rigid motion ``(R, t)`` of the volume and anatomy together.
    """
    e = np.asarray(imp.entry_lps, dtype=np.float64)
    r = float(imp.diameter_mm) * 0.5
    e_vox = r_vox.T @ (e - vol_origin)
    if stabilize_exact_multiples:
        ax = np.asarray(axis_lps, dtype=np.float64)
        ax = ax / float(np.linalg.norm(ax))
        ax_vox = r_vox.T @ ax
        ax_vox = ax_vox / float(np.linalg.norm(ax_vox))
        diff_vox = float(exact_length_mm) * ax_vox
        a_vox = e_vox + diff_vox
        n_z = max(2, int(math.floor(float(exact_length_mm) / step_mm + 1e-12)) + 1)
    else:
        a = np.asarray(imp.apex_lps, dtype=np.float64)
        a_vox = r_vox.T @ (a - vol_origin)
        diff_vox = a_vox - e_vox
        ax_vox = r_vox.T @ imp.axis
        ax_vox = ax_vox / float(np.linalg.norm(ax_vox))
        n_z = max(2, int(imp.length_mm / step_mm) + 1)
    u_vox, w_vox = _orthonormal_perp(ax_vox)

    n_ang = max(24, int(2.0 * math.pi * r / step_mm))
    ang = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    ring_vox = np.cos(ang)[:, None] * u_vox + np.sin(ang)[:, None] * w_vox
    ts = np.linspace(0.0, 1.0, n_z)
    side_vox = (e_vox + ts[:, None, None] * diff_vox) + r * ring_vox[None]
    radii = np.linspace(0.0, r, max(2, int(r / step_mm) + 1))
    disk_vox = radii[:, None, None] * ring_vox[None]
    caps_vox = np.concatenate([(a_vox + disk_vox).reshape(-1, 3), (e_vox + disk_vox).reshape(-1, 3)])
    pts_vox = np.concatenate([side_vox.reshape(-1, 3), caps_vox], axis=0)
    ijk_pts = pts_vox / np.asarray(spacing, dtype=np.float64)
    pts_lps = (pts_vox @ r_vox.T) + vol_origin
    return pts_lps, ijk_pts


def _collar_frustum_grid_counts(
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    step_mm: float,
) -> tuple[int, int, int, float, float]:
    """Shared sampling counts (n_ang, n_z, n_rad, max_r, slant_len) for collar frustum surface & K7 bound."""
    max_r = max(platform_radius_mm, body_radius_mm)
    n_ang = max(24, int(math.ceil(2.0 * math.pi * max_r / step_mm)))
    slant_len = math.hypot(collar_height_mm, platform_radius_mm - body_radius_mm)
    n_z = max(2, int(math.ceil(slant_len / step_mm)) + 1)
    n_rad = max(2, int(math.ceil(platform_radius_mm / step_mm)) + 1)
    return n_ang, n_z, n_rad, max_r, slant_len


def _collar_frustum_sampling_bound_mm(
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    *,
    step_mm: float,
) -> float:
    """Exact K7 upper bound (mm) from any point on collar frustum sidewall or platform cap to nearest sample."""
    n_ang, n_z, n_rad, max_r, slant_len = _collar_frustum_grid_counts(
        platform_radius_mm, body_radius_mm, collar_height_mm, step_mm
    )
    max_arc = 2.0 * math.pi * max_r / n_ang
    slant_step = slant_len / (n_z - 1)
    top_rad_step = platform_radius_mm / (n_rad - 1)
    return float(
        max(
            0.5 * math.hypot(slant_step, max_arc),
            0.5 * math.hypot(top_rad_step, max_arc),
        )
    )


def _collar_frustum_surface_points(
    entry_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    *,
    step_mm: float,
    frame_basis: np.ndarray | None = None,
) -> np.ndarray:
    """Sample exact tapered coronal collar frustum sidewall (along slant length) + platform cap disk in CBCT_LPS (P0-04 / AUDIT-P1-01 / P2-02)."""
    e = np.asarray(entry_lps, dtype=np.float64)
    ax = np.asarray(axis_lps, dtype=np.float64)
    u, w = _orthonormal_perp(ax, frame_basis=frame_basis)
    n_ang, n_z, n_rad, _max_r, _slant_len = _collar_frustum_grid_counts(
        platform_radius_mm, body_radius_mm, collar_height_mm, step_mm
    )
    ang = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    ring = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w
    zs = np.linspace(0.0, collar_height_mm, n_z)
    rs = platform_radius_mm + (body_radius_mm - platform_radius_mm) * (zs / collar_height_mm)
    side = (e + zs[:, None, None] * ax[None, None, :]) + rs[:, None, None] * ring[None, :, :]
    radii = np.linspace(0.0, platform_radius_mm, n_rad)
    top_disk = (e + radii[:, None, None] * ring[None, :, :]).reshape(-1, 3)
    return np.concatenate([side.reshape(-1, 3), top_disk], axis=0)


def _collar_frustum_surface_points_and_ijk(
    entry_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    *,
    step_mm: float,
    vol_origin: np.ndarray,
    r_vox: np.ndarray,
    spacing: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Sample tapered coronal collar frustum in translation-free voxel-local coordinates (AUDIT_V2174 P2-2)."""
    e = np.asarray(entry_lps, dtype=np.float64)
    ax = np.asarray(axis_lps, dtype=np.float64)
    e_vox = r_vox.T @ (e - vol_origin)
    ax_vox = r_vox.T @ ax
    ax_vox = ax_vox / float(np.linalg.norm(ax_vox))
    u_vox, w_vox = _orthonormal_perp(ax_vox)
    n_ang, n_z, n_rad, _max_r, _slant_len = _collar_frustum_grid_counts(
        platform_radius_mm, body_radius_mm, collar_height_mm, step_mm
    )
    ang = np.linspace(0.0, 2.0 * math.pi, n_ang, endpoint=False)
    ring_vox = np.cos(ang)[:, None] * u_vox + np.sin(ang)[:, None] * w_vox
    zs = np.linspace(0.0, collar_height_mm, n_z)
    rs = platform_radius_mm + (body_radius_mm - platform_radius_mm) * (zs / collar_height_mm)
    side_vox = (e_vox + zs[:, None, None] * ax_vox[None, None, :]) + rs[:, None, None] * ring_vox[None, :, :]
    radii = np.linspace(0.0, platform_radius_mm, n_rad)
    top_disk_vox = (e_vox + radii[:, None, None] * ring_vox[None, :, :]).reshape(-1, 3)
    pts_vox = np.concatenate([side_vox.reshape(-1, 3), top_disk_vox], axis=0)
    c_ijk = pts_vox / np.asarray(spacing, dtype=np.float64)
    c_pts = (pts_vox @ r_vox.T) + vol_origin
    return c_pts, c_ijk


def _collar_frustum_contains_mask(
    entry_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    platform_radius_mm: float,
    body_radius_mm: float,
    collar_height_mm: float,
    structure_mask: np.ndarray,
    vol: Volume,
) -> bool:
    """Exact vectorized interior overlap test between mask voxels and the tapered coronal collar frustum (P0-04)."""
    e = np.asarray(entry_lps, dtype=np.float64)
    ax = np.asarray(axis_lps, dtype=np.float64)
    c_end = e + collar_height_mm * ax
    max_r = max(platform_radius_mm, body_radius_mm)
    corners = np.array(
        [
            [x, y, z]
            for x in (min(e[0], c_end[0]) - max_r, max(e[0], c_end[0]) + max_r)
            for y in (min(e[1], c_end[1]) - max_r, max(e[1], c_end[1]) + max_r)
            for z in (min(e[2], c_end[2]) - max_r, max(e[2], c_end[2]) + max_r)
        ],
        dtype=np.float64,
    )
    ijk = vol.lps_to_index(corners)
    lo = np.clip(np.floor(ijk.min(0)).astype(int) - 1, 0, None)
    hi = np.minimum(np.ceil(ijk.max(0)).astype(int) + 2, np.array(structure_mask.shape)[::-1])
    sub = structure_mask[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]]
    kk, jj, ii = np.nonzero(sub)
    if kk.size == 0:
        return False
    vol_aff = np.asarray(vol.affine, dtype=np.float64)
    sp = np.asarray(vol.spacing, dtype=np.float64)
    r_vox = vol_aff[:3, :3] / sp[None, :]
    e_vox = r_vox.T @ (e - vol_aff[:3, 3])
    ax_vox = r_vox.T @ ax
    ax_vox = ax_vox / float(np.linalg.norm(ax_vox))
    pts_vox = np.c_[ii + lo[0], jj + lo[1], kk + lo[2]].astype(np.float64) * sp[None, :]
    rel = pts_vox - e_vox
    t = rel @ ax_vox
    radial = np.linalg.norm(rel - np.outer(t, ax_vox), axis=1)
    in_z = (t >= -1e-12) & (t <= collar_height_mm + 1e-12)
    if not bool(np.any(in_z)):
        return False
    t_in = np.clip(t[in_z], 0.0, collar_height_mm)
    r_at_t = platform_radius_mm + (body_radius_mm - platform_radius_mm) * (t_in / collar_height_mm)
    return bool(np.any(radial[in_z] <= r_at_t))


def _try_cached_edt_min_dist(
    edt: np.ndarray | None,
    bounds_kji: tuple[int, int, int, int, int, int] | None,
    ijk: np.ndarray,
    q_bounds: tuple[int, int, int, int, int, int],
    vol_shape_kji: tuple[int, int, int],
    spacing: tuple[float, float, float],
    cell_diag: float,
) -> float | None:
    """Return exact certified min trilinear EDT distance from a cached sub-EDT, or None if uncertified."""
    if edt is None or bounds_kji is None:
        return None
    lo_k, hi_k, lo_j, hi_j, lo_i, hi_i = bounds_kji
    q_k0, q_k1, q_j0, q_j1, q_i0, q_i1 = q_bounds
    if not (
        q_k0 >= lo_k
        and q_k1 < hi_k
        and q_j0 >= lo_j
        and q_j1 < hi_j
        and q_i0 >= lo_i
        and q_i1 < hi_i
    ):
        return None
    coords = np.vstack((ijk[:, 2] - lo_k, ijk[:, 1] - lo_j, ijk[:, 0] - lo_i))
    d = ndimage.map_coordinates(edt, coords, order=1)
    d_min = float(d.min())
    sx, sy, sz = spacing
    nk, nj, ni = vol_shape_kji
    gaps: list[float] = []
    if lo_k > 0:
        gaps.append((q_k0 - lo_k + 1) * sz)
    if hi_k < nk:
        gaps.append((hi_k - q_k1) * sz)
    if lo_j > 0:
        gaps.append((q_j0 - lo_j + 1) * sy)
    if hi_j < nj:
        gaps.append((hi_j - q_j1) * sy)
    if lo_i > 0:
        gaps.append((q_i0 - lo_i + 1) * sx)
    if hi_i < ni:
        gaps.append((hi_i - q_i1) * sx)
    min_wall_gap = min(gaps) if gaps else float("inf")
    if min_wall_gap <= d_min + cell_diag + 1e-9:
        return None
    return d_min


def _eval_collar_frustum_clearance(
    evaluator: BatchClearanceEvaluator,
    collar_spec: tuple[
        np.ndarray,
        np.ndarray,
        tuple[float, float, float],
        tuple[float, float, float],
        float,
        float,
        float,
    ],
    *,
    error_budget_mm: float,
    surface_step_mm: float,
) -> tuple[float, float, bool, float]:
    """Fallback-proof K7 clearance/collision evaluator for the tapered coronal collar frustum (AUDIT-P0-01/P1-01).

    Never passes a narrow dummy Implant through ``BatchClearanceEvaluator`` fallback (which would drop
    ``c_pts`` on clinical 0.2 mm CBCTs). Evaluates exact frustum surface points ``c_ijk`` via certified
    cached EDT or direct ``_edt_distances_at_points``, plus direct order-0 surface hit and exact frustum
    interior overlap, subtracting ``||spacing|| + collar_sampling_bound``.
    """
    _c_pts, c_ijk, c_entry, c_axis, c_rp, c_rb, c_hc = collar_spec
    struct_mask = evaluator._struct_mask
    vol = evaluator._vol
    nk, nj, ni = vol.data.shape
    shape = np.array([ni, nj, nk], dtype=np.float64)
    if np.any(c_ijk < -1e-12) or np.any(c_ijk > shape - 1.0 + 1e-12):
        raise GeometryError("Collar frustum nằm (một phần) ngoài FOV — không đo")
    c_ijk = np.clip(c_ijk, 0.0, shape - 1.0)

    half_voxel = 0.5 * max(vol.spacing)
    c_disc = float(round(half_voxel, 3))

    surface_hit = _sample_mask_order0_hit(struct_mask, c_ijk)
    interior_hit = _collar_frustum_contains_mask(c_entry, c_axis, c_rp, c_rb, c_hc, struct_mask, vol)
    if surface_hit or interior_hit:
        return (
            0.0,
            _cap_effective_mm(0.0, float(round(0.0 - error_budget_mm, 3)), error_budget_mm),
            True,
            c_disc,
        )
    if isinstance(struct_mask, _TruncatedSinusMask):
        raise GeometryError("truncated_sinus: không xác định khoảng hở khi mask chạm biên FOV")

    q_k0 = max(0, int(np.floor(c_ijk[:, 2].min())))
    q_k1 = min(nk - 1, int(np.ceil(c_ijk[:, 2].max())))
    q_j0 = max(0, int(np.floor(c_ijk[:, 1].min())))
    q_j1 = min(nj - 1, int(np.ceil(c_ijk[:, 1].max())))
    q_i0 = max(0, int(np.floor(c_ijk[:, 0].min())))
    q_i1 = min(ni - 1, int(np.ceil(c_ijk[:, 0].max())))
    q_bounds = (q_k0, q_k1, q_j0, q_j1, q_i0, q_i1)

    d_min = _try_cached_edt_min_dist(
        evaluator._sub_edt,
        evaluator._roi_bounds_kji,
        c_ijk,
        q_bounds,
        vol.data.shape,
        vol.spacing,
        evaluator._cell_diag,
    )
    if d_min is None:
        d_min = _try_cached_edt_min_dist(
            evaluator._lazy_edt,
            evaluator._lazy_bounds_kji,
            c_ijk,
            q_bounds,
            vol.data.shape,
            vol.spacing,
            evaluator._cell_diag,
        )
    if d_min is None:
        d = _edt_distances_at_points(
            struct_mask, c_ijk, vol.spacing, q_k0, q_k1, q_j0, q_j1, q_i0, q_i1
        )
        d_min = float(d.min())

    bound = mask_discretization_bound_mm(vol.spacing) + _collar_frustum_sampling_bound_mm(
        c_rp, c_rb, c_hc, step_mm=surface_step_mm
    )
    measured = max(0.0, float(d_min - bound))
    val = float(round(measured, 3))
    eff = _cap_effective_mm(val, float(round(measured - error_budget_mm, 3)), error_budget_mm)
    return val, eff, False, c_disc


def _eval_clearance_optional(
    evaluator: BatchClearanceEvaluator | None,
    imp: Implant,
    *,
    error_budget_mm: float,
    surface_pts: np.ndarray,
    ijk_pts: np.ndarray,
    surface_step_mm: float,
    exact_axis_lps: tuple[float, float, float] | None = None,
    exact_length_mm: float | None = None,
    collar_spec: tuple[
        np.ndarray,
        np.ndarray,
        tuple[float, float, float],
        tuple[float, float, float],
        float,
        float,
        float,
    ] | None = None,
    structure_mask: np.ndarray | None = None,
    vol: Volume | None = None,
) -> tuple[float | None, float | None, bool | None, float | None]:
    """Đo clearance/collision qua ``_eval_covariant_clearance_with_cache``; gồm cả cổ loe (collar frustum) nếu có (P0-04 / AUDIT-P0-01)."""
    del surface_pts, ijk_pts, structure_mask, vol
    if evaluator is None or evaluator.is_empty:
        return None, None, None, None
    try:
        res = _eval_covariant_clearance_with_cache(
            evaluator,
            imp,
            error_budget_mm=error_budget_mm,
            surface_step_mm=surface_step_mm,
            exact_axis_lps=exact_axis_lps,
            exact_length_mm=exact_length_mm,
        )
    except GeometryError as exc:
        # AUDIT-P2-02: On truncated sinus, body had no witnessed hit — still test collar collision.
        if (
            collar_spec is not None
            and isinstance(evaluator._struct_mask, _TruncatedSinusMask)
            and "truncated_sinus" in str(exc)
        ):
            try:
                c_val, c_eff, c_col, c_disc = _eval_collar_frustum_clearance(
                    evaluator,
                    collar_spec,
                    error_budget_mm=error_budget_mm,
                    surface_step_mm=surface_step_mm,
                )
                if c_col:
                    return c_val, c_eff, True, c_disc
            except GeometryError:
                pass
        return None, None, None, None
    val = float(res["value_mm"])
    eff = _cap_effective_mm(val, float(res["value_after_budget_mm"]), error_budget_mm)
    col = bool(res["collision"])
    disc = float(res["discretization_mm"])

    # AUDIT-P2-02: Preserve already-witnessed body collision (critical when mask is _TruncatedSinusMask).
    if col:
        return val, eff, True, disc

    if collar_spec is not None:
        try:
            c_val, c_eff, c_col, c_disc = _eval_collar_frustum_clearance(
                evaluator,
                collar_spec,
                error_budget_mm=error_budget_mm,
                surface_step_mm=surface_step_mm,
            )
        except GeometryError:
            return None, None, None, None
        col = bool(col or c_col)
        val = 0.0 if col else min(val, c_val)
        eff = (
            _cap_effective_mm(0.0, float(round(0.0 - error_budget_mm, 3)), error_budget_mm)
            if col
            else min(eff, c_eff)
        )
        disc = max(disc, c_disc)

    return val, eff, col, disc


def _measure_safety_accepted_kwargs() -> tuple[frozenset[str], bool]:
    try:
        params = inspect.signature(measure_safety).parameters
    except (TypeError, ValueError):
        return frozenset(), False
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return frozenset(params.keys()), has_var_kw


def _measure_safety_supports_collar() -> bool:
    names, has_var_kw = _measure_safety_accepted_kwargs()
    return has_var_kw or ("platform_diameter_mm" in names and "collar_height_mm" in names)


def _augment_safety_metrics_for_collar(
    safety_metrics: dict[str, Any],
    *,
    plan: ImplantPlan,
    safety_cfg: SafetyLinkConfig,
    item: _NormalizedCatalogItem,
    error_budget_mm: float,
) -> None:
    """Evaluate exact piecewise collar + offset-body (+ dome) profile for CanalPath and PairSafetyConfig (P0-05 / P0-07)."""
    eff_plat = item.effective_platform_diameter_mm
    eff_apex = item.effective_apex_diameter_mm

    # 1. CanalPath clearance against wider coronal collar frustum [0, collar_height_mm]
    if (
        item.collar_height_mm > 0.0
        and eff_plat > item.body_envelope_diameter_mm
        and safety_cfg.canal is not None
        and safety_metrics.get("clearance_canal_path_mm") is not None
    ):
        try:
            collar_cres = implant_canal_clearance_mm(
                safety_cfg.canal.path,
                platform_lps=plan.platform_lps,
                axis=plan.axis_lps,
                length_mm=item.collar_height_mm,
                radius_mm=0.5 * eff_plat,
                apex_radius_mm=0.5 * item.body_envelope_diameter_mm,
            )
        except GeometryError:
            for k in CANAL_PATH_METRICS:
                safety_metrics[k] = None
            safety_metrics["clearance_canal_min_effective_mm"] = None
        else:
            c_clr = float(collar_cres.clearance_mm)
            c_eff = c_clr - error_budget_mm
            c_col = bool(collar_cres.collides)
            merged_clr = min(float(safety_metrics["clearance_canal_path_mm"]), c_clr)
            merged_eff = min(float(safety_metrics["clearance_canal_path_effective_mm"]), c_eff)
            merged_col = bool(safety_metrics["collision_canal_path"] or c_col)
            safety_metrics["clearance_canal_path_mm"] = merged_clr
            safety_metrics["clearance_canal_path_effective_mm"] = merged_eff
            safety_metrics["collision_canal_path"] = merged_col
            if safety_metrics.get("clearance_canal_min_effective_mm") is not None:
                safety_metrics["clearance_canal_min_effective_mm"] = min(
                    float(safety_metrics["clearance_canal_min_effective_mm"]),
                    merged_eff,
                )

    # 2. PairSafetyConfig clearance/overlap against exact piecewise collar + offset body (+ dome) solids
    if (
        (item.collar_height_mm > 0.0 or item.apical_dome_height_mm > 0.0)
        and safety_cfg.pairs is not None
        and safety_metrics.get("pair_min_surface_distance_mm") is not None
    ):
        pc = safety_cfg.pairs
        try:
            ax_arr = np.asarray(plan.axis_lps, dtype=np.float64)
            ax_norm = float(np.linalg.norm(ax_arr))
            ax_unit = ax_arr / ax_norm if ax_norm > 0.0 else ax_arr
            segs = implant_profile_frustum_segments(
                diameter_mm=item.diameter_mm,
                length_mm=item.length_mm,
                apex_diameter_mm=eff_apex,
                platform_diameter_mm=eff_plat,
                collar_height_mm=item.collar_height_mm,
                apical_dome_height_mm=item.apical_dome_height_mm,
                allow_wider_apex=True,
            )
            cand_parts = tuple(
                ImplantSolid(
                    "__candidate__",
                    (
                        float(plan.platform_lps[0] + z0 * ax_unit[0]),
                        float(plan.platform_lps[1] + z0 * ax_unit[1]),
                        float(plan.platform_lps[2] + z0 * ax_unit[2]),
                    ),
                    plan.axis_lps,
                    seg_len,
                    d0,
                    d1,
                )
                for z0, seg_len, d0, d1 in segs
            )
            min_dists: list[float] = []
            max_angs: list[float] = []
            viol_counts: list[int] = []
            overlaps: list[bool] = []
            for other in pc.others:
                part_results = [
                    check_implant_pairs(
                        [part, other],
                        min_surface_distance_mm=pc.min_surface_distance_mm,
                        max_axis_angle_deg=pc.max_axis_angle_deg,
                        undirected_axes=pc.undirected_axes,
                    )[0]
                    for part in cand_parts
                ]
                min_dists.append(min(float(r.surface_distance_mm) for r in part_results))
                max_angs.append(max(float(r.axis_angle_deg) for r in part_results))
                overlaps.append(any(bool(r.overlap) for r in part_results))
                merged_viols: set[str] = set()
                for r in part_results:
                    merged_viols.update(r.violations)
                viol_counts.append(len(merged_viols))
        except (MultiImplantError, CatalogSelectError):
            for k in PAIR_METRICS:
                safety_metrics[k] = None
        else:
            safety_metrics["pair_min_surface_distance_mm"] = float(min(min_dists))
            safety_metrics["pair_max_axis_angle_deg"] = float(max(max_angs))
            safety_metrics["pair_violation_count"] = int(sum(viol_counts))
            safety_metrics["pair_overlap"] = bool(any(overlaps))


_augment_safety_metrics_for_wider_collar = _augment_safety_metrics_for_collar


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def plan_with_diagnostics(planner_input: PlannerInput) -> PlannerOutput:
    """Sinh toàn bộ ứng viên implant tất định và đo chỉ số chuẩn kèm provenance chẩn đoán.

    Bất biến:
    - KHÔNG lọc bỏ ứng viên theo ngưỡng lâm sàng.
    - KHÔNG xếp hạng, KHÔNG gộp điểm trọng số, KHÔNG gắn nhãn phương án tốt nhất.
    - Fail closed ở mọi lỗi đầu vào/lưới/tổ hợp; chỉ số không đo được mang giá trị ``None``.
    """
    if not isinstance(planner_input, PlannerInput):
        raise PlannerError(f"planner_input: phải là PlannerInput, nhận {type(planner_input).__name__}")

    vol = planner_input.volume
    masks = planner_input.masks
    prosthetic = planner_input.prosthetic
    config = planner_input.config
    search_grid = config.search_grid
    measurement = config.measurement
    affine_tol = measurement.affine_tol

    # 1. Validate Volume, coordinate frame, and every LabelMap affine strictly against Volume.affine.
    inv_affine, spacing = _validate_volume(vol, affine_tol)

    bone_lm = _coerce_label_map(masks.bone, vol, "bone", affine_tol=affine_tol)
    if not bool(bone_lm.data.any()):
        raise PlannerError("AnatomyMasks.bone: mask xương rỗng — không thể lập kế hoạch")

    canal_lm = (
        _coerce_label_map(masks.mandibular_canal, vol, "mandibular_canal", affine_tol=affine_tol)
        if masks.mandibular_canal is not None
        else None
    )
    sinus_lm = (
        _coerce_label_map(masks.maxillary_sinus, vol, "maxillary_sinus", affine_tol=affine_tol)
        if masks.maxillary_sinus is not None
        else None
    )
    if masks.sinus_mucosa is not None:
        _coerce_label_map(masks.sinus_mucosa, vol, "sinus_mucosa", affine_tol=affine_tol)
    roots_lm = (
        _coerce_label_map(masks.adjacent_roots, vol, "adjacent_roots", affine_tol=affine_tol)
        if masks.adjacent_roots is not None
        else None
    )

    # 2. Validate anatomical consistency of GraftScenarios and their masks/affines.
    scenario_entries: list[
        tuple[
            str,
            str,
            GraftScenario | None,
            CroppedOccupancy | LabelMap | np.ndarray | None,
            np.ndarray | None,
            LabelMap | None,
        ]
    ] = []
    if config.include_non_graft_baseline:
        scenario_entries.append(("none", "none", None, None, None, None))

    for sc_idx, sc in enumerate(planner_input.graft_scenarios):
        if prosthetic.site_fdi in _LOWER_FDI and sc.graft_type in _SINUS_GRAFT_TYPES:
            raise PlannerError(
                f"Mâu thuẫn giải phẫu: site_fdi={prosthetic.site_fdi} (hàm dưới) không thể dùng {sc.graft_type!r}"
            )
        tgt_arg: CroppedOccupancy | LabelMap | np.ndarray | None = None
        tgt_aff_arg: np.ndarray | None = None
        if sc.target_bone is not None:
            tgt_arg, tgt_aff_arg = _prepare_target_bone(
                sc.target_bone,
                sc.target_bone_affine,
                vol,
                f"graft_scenarios[{sc_idx}].target_bone",
                affine_tol=affine_tol,
            )
        roi_lm: LabelMap | None = None
        if sc.roi is not None:
            roi_lm = _coerce_label_map(
                sc.roi,
                vol,
                f"graft_scenarios[{sc_idx}].roi",
                affine_tol=affine_tol,
            )
        scenario_entries.append((f"{sc.graft_type}_{sc_idx}", sc.graft_type, sc, tgt_arg, tgt_aff_arg, roi_lm))

    if not scenario_entries:
        raise PlannerError(
            "Không có kịch bản nào để lập kế hoạch (include_non_graft_baseline=False và graft_scenarios rỗng)"
        )

    # 3. Validate cost catalog upfront (fail closed on expired/invalid price catalog).
    validated_price_catalog: dict[str, Any] | None = None
    if config.cost_inputs is not None:
        validated_price_catalog = _validate_price_catalog(config.cost_inputs)

    # 4. Validate and filter catalog (only non-clinical explicit subset filters).
    catalog_items = _extract_catalog_items(planner_input.catalog, search_grid)
    # P0-01: Resolve reviewed implant geometry (including reviewed apex & collar)
    # BEFORE constructing any ROI, solid, or measuring mask clearance/collision.
    catalog_items = _resolve_reviewed_catalog_items(catalog_items, config.safety)

    # 5. Build local basis, deduplicate tilt=0°, and enforce bounded combinatorial guard BEFORE allocation.
    b_hat, m_hat, a_hat = _build_local_basis(prosthetic)
    tilt_pairs = _build_unique_tilt_pairs(search_grid)

    offset_count = (
        len(search_grid.apical_offsets_mm)
        * len(search_grid.buccolingual_offsets_mm)
        * len(search_grid.mesiodistal_offsets_mm)
    )
    pose_count = offset_count * len(tilt_pairs) + offset_count * len(search_grid.extra_axes_lps)
    catalog_count = len(catalog_items)
    scenario_count = len(scenario_entries)
    total_candidates = pose_count * catalog_count * scenario_count
    if total_candidates == 0 or total_candidates > search_grid.max_candidates:
        raise PlannerError(
            f"Tổng số ứng viên tổ hợp ({total_candidates}) vượt quá giới hạn max_candidates={search_grid.max_candidates}"
        )

    # 6. Generate deterministic seed-free pose list and compute batch union ROI bbox.
    poses = _generate_poses(prosthetic, search_grid, b_hat, m_hat, a_hat, tilt_pairs)
    roi_lo_ijk, roi_hi_ijk = _compute_batch_roi_ijk(
        poses, catalog_items, vol.data.shape, inv_affine, spacing, measurement, safety=config.safety
    )
    roi_bbox_ijk = (roi_lo_ijk, roi_hi_ijk)

    # 7. Initialize batch clearance evaluators ONCE per risk structure (delegates to ivn.geom.geometry).
    canal_eval = (
        BatchClearanceEvaluator(canal_lm, vol, roi_bbox_ijk, structure_name="mandibular_canal")
        if canal_lm is not None
        else None
    )
    sinus_eval = (
        BatchClearanceEvaluator(sinus_lm, vol, roi_bbox_ijk, structure_name="maxillary_sinus")
        if sinus_lm is not None
        else None
    )
    roots_eval = (
        BatchClearanceEvaluator(roots_lm, vol, roi_bbox_ijk, structure_name="adjacent_roots")
        if roots_lm is not None
        else None
    )

    # 8. Prepare per-scenario effective bone LabelMap and planned augmentation via ivn.geom.geometry.planned_augmentation.
    prepared_scenarios: list[_ScenarioSpec] = []
    augmentation_provenance: dict[str, dict[str, Any]] = {}
    for scenario_key, graft_type, sc_obj, tgt_arg, tgt_aff_arg, roi_lm in scenario_entries:
        if graft_type == "none":
            prepared_scenarios.append(
                _ScenarioSpec(
                    scenario_key=scenario_key,
                    graft_type="none",
                    scenario=None,
                    planned_graft_volume_mm3=0.0,
                    augmentation_info=None,
                    effective_bone_lm=bone_lm,
                )
            )
        elif tgt_arg is None or not _is_non_empty_target_bone(tgt_arg):
            if tgt_arg is not None:
                augmentation_provenance[scenario_key] = {
                    "planned_volume_mm3": None,
                    "discretization_uncertainty_mm3": None,
                    "not_a_biological_prediction": True,
                    "indicated_by": sc_obj.indicated_by if sc_obj is not None else "",
                    "fail_closed_reason": "target_bone_empty",
                    "reason": "target_bone rỗng hoàn toàn — không tính được thể tích ghép (fail closed)",
                }
            prepared_scenarios.append(
                _ScenarioSpec(
                    scenario_key=scenario_key,
                    graft_type=graft_type,
                    scenario=sc_obj,
                    planned_graft_volume_mm3=None,
                    augmentation_info=None,
                    effective_bone_lm=bone_lm,
                )
            )
        else:
            aug_mask, aug_info = planned_augmentation(
                tgt_arg,
                bone_lm,
                vol,
                roi=roi_lm,
                target_affine=tgt_aff_arg,
            )
            aug_vol = float(aug_info["planned_volume_mm3"])
            augmentation_provenance[scenario_key] = {
                "planned_volume_mm3": aug_vol,
                "discretization_uncertainty_mm3": float(aug_info["discretization_uncertainty_mm3"]),
                "not_a_biological_prediction": bool(aug_info["not_a_biological_prediction"]),
                "indicated_by": sc_obj.indicated_by if sc_obj is not None else "",
            }
            if aug_mask.any():
                eff_arr = bone_lm.data.copy()
                eff_arr[aug_mask.bbox_slices] |= aug_mask.data
                eff_bone_lm = LabelMap(eff_arr, bone_lm.affine)
            else:
                eff_bone_lm = bone_lm
            prepared_scenarios.append(
                _ScenarioSpec(
                    scenario_key=scenario_key,
                    graft_type=graft_type,
                    scenario=sc_obj,
                    planned_graft_volume_mm3=aug_vol,
                    augmentation_info=aug_info,
                    effective_bone_lm=eff_bone_lm,
                )
            )

    # 9. Precompute pose-level RBH ONCE per pose via canonical ivn.sinus.residual_bone_height.
    pose_rbh_cache: list[ResidualBoneHeightResult | None] = []
    if sinus_lm is None or (sinus_eval is not None and sinus_eval.is_empty):
        pose_rbh_cache = [None for _ in poses]
    else:
        for pose in poses:
            try:
                rbh_res = residual_bone_height(
                    bone_lm,
                    sinus_lm,
                    vol,
                    site_lps=pose.platform_lps,
                    axis_lps=pose.plan_axis_lps,
                    error_budget_mm=measurement.error_budget_mm,
                    step_mm=measurement.width_step_mm,
                )
                pose_rbh_cache.append(rbh_res)
            except SinusError:
                pose_rbh_cache.append(None)

    # 10. Precompute scenario-independent clearances + per-scenario containment ONCE per (item, pose),
    # calling canonical ivn.geom.geometry.implant_surface_points(imp) directly (zero ring-count drift)
    # and discarding surface point clouds immediately so peak RAM is O(1) w.r.t. N_candidates.
    lift_ub_cache: dict[tuple[int, str], float | None] = {}
    rbh_display_by_cand: dict[str, float] = {}
    rbh_status_by_cand: dict[str, str] = {}  # K11h: CERTIFIED / UNKNOWN per pose-item
    nk, nj, ni = vol.data.shape
    shape_ijk = np.array([ni, nj, nk], dtype=np.float64)
    vol_aff = np.asarray(vol.affine, dtype=np.float64)
    vol_origin = vol_aff[:3, 3]
    r_vox = vol_aff[:3, :3] / np.linalg.norm(vol_aff[:3, :3], axis=0)
    sp_arr = np.asarray(spacing, dtype=np.float64)

    drill_enabled = (
        config.safety is not None
        and config.safety.canal is not None
        and config.safety.canal.drill is not None
    )
    drill_mask_enabled = canal_lm is not None and drill_enabled

    pose_item_cache: dict[
        tuple[str, int],
        tuple[
            Implant,
            bool,
            tuple[float | None, float | None, bool | None, float | None],
            tuple[float | None, float | None, bool | None, float | None],
            tuple[float | None, float | None, bool | None, float | None],
            tuple[float | None, ...],
            tuple[float | None, float | None, bool | None],
            bool,
            float | None,
        ],
    ] = {}

    for item in catalog_items:
        body_env_diam = item.body_envelope_diameter_mm
        has_wider_collar = (
            item.platform_diameter_mm is not None
            and item.platform_diameter_mm > body_env_diam
            and item.collar_height_mm > 0.0
        )
        for pose in poses:
            p = pose.platform_lps
            ax = pose.plan_axis_lps
            apex_lps = (
                float(p[0] + item.length_mm * ax[0]),
                float(p[1] + item.length_mm * ax[1]),
                float(p[2] + item.length_mm * ax[2]),
            )
            imp = Implant(
                entry_lps=p,
                apex_lps=apex_lps,
                diameter_mm=body_env_diam,
                catalog_ref=item.ref,
            )
            # P1-04 / P2-15: Exact SE(3)-invariant analytic cylinder FOV containment before sampling.
            in_fov = _cylinder_in_fov_analytic(
                p, apex_lps, 0.5 * body_env_diam, vol.data.shape, inv_affine
            )
            collar_spec = None
            all_ijk_pts: np.ndarray | None = None
            if in_fov and has_wider_collar:
                assert item.platform_diameter_mm is not None
                c_end = (
                    float(p[0] + item.collar_height_mm * ax[0]),
                    float(p[1] + item.collar_height_mm * ax[1]),
                    float(p[2] + item.collar_height_mm * ax[2]),
                )
                in_fov = _cylinder_in_fov_analytic(
                    p, c_end, 0.5 * item.platform_diameter_mm, vol.data.shape, inv_affine
                )
            if in_fov:
                surf_pts, ijk_pts = _covariant_implant_surface_in_volume(
                    imp,
                    vol_aff,
                    spacing,
                    measurement.surface_step_mm,
                    exact_axis_lps=ax,
                    exact_length_mm=item.length_mm,
                )
                in_fov = bool(np.all(ijk_pts >= -1e-12) and np.all(ijk_pts <= shape_ijk - 1.0 + 1e-12))
                all_ijk_pts = ijk_pts
                if in_fov and has_wider_collar:
                    assert item.platform_diameter_mm is not None
                    c_rp = 0.5 * item.platform_diameter_mm
                    c_rb = 0.5 * body_env_diam
                    c_pts, c_ijk = _collar_frustum_surface_points_and_ijk(
                        p,
                        ax,
                        c_rp,
                        c_rb,
                        item.collar_height_mm,
                        step_mm=measurement.surface_step_mm,
                        vol_origin=vol_origin,
                        r_vox=r_vox,
                        spacing=spacing,
                    )
                    in_fov = bool(np.all(c_ijk >= -1e-12) and np.all(c_ijk <= shape_ijk - 1.0 + 1e-12))
                    if in_fov:
                        collar_spec = (c_pts, c_ijk, p, ax, c_rp, c_rb, item.collar_height_mm)
                        all_ijk_pts = np.vstack((ijk_pts, c_ijk))

            if in_fov:
                canal_res = _eval_clearance_optional(
                    canal_eval,
                    imp,
                    error_budget_mm=measurement.error_budget_mm,
                    surface_pts=surf_pts,
                    ijk_pts=ijk_pts,
                    surface_step_mm=measurement.surface_step_mm,
                    exact_axis_lps=ax,
                    exact_length_mm=item.length_mm,
                    collar_spec=collar_spec,
                    structure_mask=canal_lm.data if canal_lm is not None else None,
                    vol=vol,
                )
                sinus_res = _eval_clearance_optional(
                    sinus_eval,
                    imp,
                    error_budget_mm=measurement.error_budget_mm,
                    surface_pts=surf_pts,
                    ijk_pts=ijk_pts,
                    surface_step_mm=measurement.surface_step_mm,
                    exact_axis_lps=ax,
                    exact_length_mm=item.length_mm,
                    collar_spec=collar_spec,
                    structure_mask=sinus_lm.data if sinus_lm is not None else None,
                    vol=vol,
                )
                roots_res = _eval_clearance_optional(
                    roots_eval,
                    imp,
                    error_budget_mm=measurement.error_budget_mm,
                    surface_pts=surf_pts,
                    ijk_pts=ijk_pts,
                    surface_step_mm=measurement.surface_step_mm,
                    exact_axis_lps=ax,
                    exact_length_mm=item.length_mm,
                    collar_spec=collar_spec,
                    structure_mask=roots_lm.data if roots_lm is not None else None,
                    vol=vol,
                )
                containment_vals: list[float | None] = []
                assert all_ijk_pts is not None
                for sc_spec in prepared_scenarios:
                    try:
                        containment_vals.append(
                            _surface_containment_ratio_from_ijk(
                                sc_spec.effective_bone_lm, vol, all_ijk_pts
                            )
                        )
                    except GeometryError:
                        containment_vals.append(None)
                containment_tuple = tuple(containment_vals)
            else:
                canal_res = (None, None, None, None)
                sinus_res = (None, None, None, None)
                roots_res = (None, None, None, None)
                containment_tuple = tuple(None for _ in prepared_scenarios)

            # P0-03 / AUDIT-V2164R2 P0-1 & P1-1: Resolve drill envelope ONCE and check drill FOV
            # unconditionally whenever drill safety is enabled (even when canal_lm is None).
            drill_mask_res: tuple[float | None, float | None, bool | None] = (None, None, None)
            drill_in_fov = True
            drill_env_diam: float | None = None
            if drill_enabled:
                assert config.safety is not None and config.safety.canal is not None and config.safety.canal.drill is not None
                drill_cfg = config.safety.canal.drill
                pose_plan = _make_bound_implant_plan(
                    item=item,
                    platform_lps=p,
                    axis_lps=pose.axis_lps,
                    graft_type="none",
                )
                drill_ext, drill_diam, _ = resolve_drill_envelope_mm(
                    pose_plan,
                    drill_cfg,
                    config=config.safety,
                    apex_diameter_mm=item.apex_diameter_mm,
                    platform_diameter_mm=item.effective_platform_diameter_mm,
                    collar_height_mm=item.collar_height_mm,
                )
                if drill_ext is not None:
                    drill_env_diam = drill_diam
                    drill_apex_lps = (
                        float(p[0] + drill_ext * ax[0]),
                        float(p[1] + drill_ext * ax[1]),
                        float(p[2] + drill_ext * ax[2]),
                    )
                    drill_in_fov = _cylinder_in_fov_analytic(
                        p, drill_apex_lps, 0.5 * drill_diam, vol.data.shape, inv_affine
                    )
                    if drill_in_fov:
                        drill_imp = Implant(
                            entry_lps=p,
                            apex_lps=drill_apex_lps,
                            diameter_mm=drill_diam,
                            catalog_ref=item.ref,
                        )
                        d_surf, d_ijk = _covariant_implant_surface_in_volume(
                            drill_imp,
                            vol_aff,
                            spacing,
                            measurement.surface_step_mm,
                            exact_axis_lps=ax,
                            exact_length_mm=drill_ext,
                        )
                        drill_in_fov = bool(
                            np.all(d_ijk >= -1e-12) and np.all(d_ijk <= shape_ijk - 1.0 + 1e-12)
                        )
                        if drill_in_fov and drill_mask_enabled:
                            dm_val, dm_eff, dm_col, _ = _eval_clearance_optional(
                                canal_eval,
                                drill_imp,
                                error_budget_mm=measurement.error_budget_mm,
                                surface_pts=d_surf,
                                ijk_pts=d_ijk,
                                surface_step_mm=measurement.surface_step_mm,
                                exact_axis_lps=ax,
                                exact_length_mm=drill_ext,
                            )
                            drill_mask_res = (dm_val, dm_eff, dm_col)

            pose_item_cache[(item.ref, pose.pose_idx)] = (
                imp,
                in_fov,
                canal_res,
                sinus_res,
                roots_res,
                containment_tuple,
                drill_mask_res,
                drill_in_fov,
                drill_env_diam,
            )

    # 11. Assemble Candidates in exact deterministic order: scenario -> catalog -> pose.
    # Cache (width_profile, min buccal/lingual bone thickness from bone_wall_profile) by
    # (sc_idx, length_mm, pose_idx) since both bone thickness rays depend only on implant
    # axis/length/effective bone (independent of implant diameter).
    width_ray_cache: dict[
        tuple[int, float, int],
        tuple[list[dict[str, Any]], float, float] | None,
    ] = {}

    candidates: list[Candidate] = []
    seen_ids: set[str] = set()
    safety_kw_names, safety_has_var_kw = (
        _measure_safety_accepted_kwargs() if config.safety is not None else (frozenset(), False)
    )
    safety_supports_collar = (
        safety_has_var_kw
        or ("platform_diameter_mm" in safety_kw_names and "collar_height_mm" in safety_kw_names)
    )

    for sc_idx, sc_spec in enumerate(prepared_scenarios):
        intervention_level = int(INTERVENTION_LEVEL_BY_GRAFT_TYPE[sc_spec.graft_type])
        for item in catalog_items:
            est_cost_vnd, cost_uncertain = _estimate_candidate_cost(
                item=item,
                graft_type=sc_spec.graft_type,
                planned_graft_volume_mm3=sc_spec.planned_graft_volume_mm3,
                cost_inputs=config.cost_inputs,
                validated_price_catalog=validated_price_catalog,
            )
            for pose in poses:
                (
                    imp,
                    in_fov,
                    canal_res,
                    sinus_res,
                    roots_res,
                    containment_tuple,
                    drill_mask_res,
                    drill_in_fov,
                    drill_env_diam,
                ) = pose_item_cache[(item.ref, pose.pose_idx)]
                clr_canal, clr_canal_eff, col_canal, disc_canal = canal_res
                clr_sinus, clr_sinus_eff, col_sinus, disc_sinus = sinus_res
                clr_root, clr_root_eff, col_root, disc_root = roots_res
                containment = containment_tuple[sc_idx]

                # Canonical bone walls & ridge width/deficit via ivn.geom.geometry.bone_wall_profile,
                # width_profile, and width_deficit (single source of truth).
                buccal_wall_mm: float | None = None
                lingual_wall_mm: float | None = None
                min_bone_wall_mm: float | None = None
                min_bone_wall_eff_mm: float | None = None
                min_ridge_width_mm: float | None = None
                max_width_deficit_mm: float | None = None

                if in_fov:
                    w_key = (sc_idx, item.length_mm, pose.pose_idx)
                    if w_key not in width_ray_cache:
                        depths = _sampling_depths(imp.length_mm, measurement.depth_sample_step_mm)
                        try:
                            wall_rows = bone_wall_profile(
                                sc_spec.effective_bone_lm,
                                vol,
                                imp,
                                prosthetic.buccolingual_dir_lps,
                                depths,
                                step_mm=measurement.width_step_mm,
                                max_half_mm=measurement.width_max_half_mm,
                            )
                        except GeometryError:
                            width_ray_cache[w_key] = None
                        else:
                            if not wall_rows or any(
                                row.get("axis_in_bone") is False
                                or row["buccal_bone_mm"] is None
                                or row["lingual_bone_mm"] is None
                                or row["buccal_wall_mm"] is None
                                or row["lingual_wall_mm"] is None
                                or row["min_wall_mm"] is None
                                for row in wall_rows
                            ):
                                width_ray_cache[w_key] = None
                            else:
                                try:
                                    prof = width_profile(
                                        sc_spec.effective_bone_lm,
                                        vol,
                                        imp,
                                        prosthetic.buccolingual_dir_lps,
                                        depths,
                                        step_mm=measurement.width_step_mm,
                                        max_half_mm=measurement.width_max_half_mm,
                                    )
                                except GeometryError:
                                    width_ray_cache[w_key] = None
                                else:
                                    if any(
                                        row["width_mm"] is None
                                        or row.get("axis_in_bone") is False
                                        for row in prof
                                    ):
                                        width_ray_cache[w_key] = None
                                    else:
                                        min_buccal_bone = min(
                                            float(row["buccal_bone_mm"]) for row in wall_rows
                                        )
                                        min_lingual_bone = min(
                                            float(row["lingual_bone_mm"]) for row in wall_rows
                                        )
                                        width_ray_cache[w_key] = (
                                            prof,
                                            min_buccal_bone,
                                            min_lingual_bone,
                                        )

                    cached_w = width_ray_cache[w_key]
                    if cached_w is not None:
                        prof, min_buccal_bone, min_lingual_bone = cached_w
                        defs = width_deficit(prof, item.envelope_diameter_mm, measurement.min_wall_mm)
                        if all(row["deficit_mm"] is not None for row in defs):
                            radius = item.envelope_diameter_mm * 0.5
                            buccal_wall_mm = float(round(min_buccal_bone - radius, 3) + 0.0)
                            lingual_wall_mm = float(round(min_lingual_bone - radius, 3) + 0.0)
                            min_bone_wall_mm = float(min(buccal_wall_mm, lingual_wall_mm))
                            min_bone_wall_eff_mm = float(
                                round(min_bone_wall_mm - measurement.error_budget_mm, 6) + 0.0
                            )
                            min_ridge_width_mm = float(min(float(row["width_mm"]) for row in prof))
                            max_width_deficit_mm = float(max(float(row["deficit_mm"]) for row in defs))

                rbh_res = pose_rbh_cache[pose.pose_idx]
                # K11b: the decision metric is the PROVEN lower bound (None -> fail closed);
                # the legacy estimate ``rbh_mm`` can exceed the true height, display only.
                rbh_mm: float | None = (
                    float(rbh_res.rbh_lower_bound_mm)
                    if rbh_res is not None and rbh_res.rbh_lower_bound_mm is not None
                    else None
                )
                if rbh_res is not None:
                    rbh_display_by_cand[
                        f"{item.safe_ref}__p{pose.pose_idx:04d}"
                    ] = float(rbh_res.rbh_mm)
                    rbh_status_by_cand[f"{item.safe_ref}__p{pose.pose_idx:04d}"] = (
                        "CERTIFIED" if rbh_res.rbh_lower_bound_mm is not None else "UNKNOWN"
                    )
                disc_rbh: float | None = (
                    float(rbh_res.discretization_mm) if rbh_res is not None else None
                )

                # Planned sinus lift height (mm) via ivn.sinus.implant_sinus_first_floor_protrusion_upper_bound_mm (K11b upper bound).
                if sc_spec.graft_type in _SINUS_GRAFT_TYPES:
                    if sc_spec.scenario is not None and sc_spec.scenario.planned_sinus_elevation_mm is not None:
                        sinus_lift_mm: float | None = float(sc_spec.scenario.planned_sinus_elevation_mm)
                    else:
                        sinus_lift_mm = None
                        if rbh_res is not None:
                            lift_key = (pose.pose_idx, item.safe_ref)
                            if lift_key not in lift_ub_cache:
                                try:
                                    lift_ub_cache[lift_key] = (
                                        implant_sinus_first_floor_protrusion_upper_bound_mm(
                                            bone_lm,
                                            vol,
                                            platform_lps=pose.platform_lps,
                                            axis_lps=pose.plan_axis_lps,
                                            length_mm=item.length_mm,
                                            radius_mm=0.5 * item.envelope_diameter_mm,
                                        )
                                    )
                                except (SinusError, GeometryError):
                                    lift_ub_cache[lift_key] = None
                            sinus_lift_mm = lift_ub_cache[lift_key]
                else:
                    sinus_lift_mm = 0.0

                disc_values = [
                    d for d in (disc_canal, disc_sinus, disc_root, disc_rbh) if d is not None
                ]
                disc_unc_mm: float | None = max(disc_values) if disc_values else None

                plan_graft_vol = (
                    None if sc_spec.graft_type == "none" else sc_spec.planned_graft_volume_mm3
                )
                plan = _make_bound_implant_plan(
                    item=item,
                    platform_lps=pose.platform_lps,
                    axis_lps=pose.axis_lps,
                    graft_type=sc_spec.graft_type,
                    graft_volume_mm3=plan_graft_vol,
                )

                cand_id = f"{item.safe_ref}__p{pose.pose_idx:04d}__{sc_spec.scenario_key}"
                if cand_id in seen_ids:
                    raise PlannerError(f"Trùng Candidate.id tất định: {cand_id!r}")
                seen_ids.add(cand_id)

                metrics: dict[str, float | int | bool | None] = {
                    "clearance_canal_mm": clr_canal,
                    "clearance_canal_effective_mm": clr_canal_eff,
                    "collision_canal": col_canal,
                    "clearance_sinus_mm": clr_sinus,
                    "clearance_sinus_effective_mm": clr_sinus_eff,
                    "collision_sinus": col_sinus,
                    "residual_bone_height_mm": rbh_mm,
                    "clearance_root_mm": clr_root,
                    "clearance_root_effective_mm": clr_root_eff,
                    "collision_root": col_root,
                    "buccal_wall_mm": buccal_wall_mm,
                    "lingual_wall_mm": lingual_wall_mm,
                    "min_bone_wall_mm": min_bone_wall_mm,
                    "min_bone_wall_effective_mm": min_bone_wall_eff_mm,
                    "min_ridge_width_mm": min_ridge_width_mm,
                    "max_width_deficit_mm": max_width_deficit_mm,
                    "bone_containment_ratio": containment,
                    "prosthetic_angle_deg": float(pose.prosthetic_angle_deg),
                    "platform_offset_mm": float(pose.platform_offset_mm),
                    "prosthetic_space_mm": prosthetic.prosthetic_space_mm,
                    "planned_graft_volume_mm3": sc_spec.planned_graft_volume_mm3,
                    "sinus_lift_mm": sinus_lift_mm,
                    "intervention_level": intervention_level,
                    "estimated_cost_vnd": est_cost_vnd,
                    "cost_has_uncertain_components": cost_uncertain,
                    "in_catalog": True,
                    "discretization_uncertainty_mm": disc_unc_mm,
                }

                if config.safety is not None:
                    # K10 opt-in: cùng một hàm đo với adapter (ivn.safety_link) -> parity ở biên.
                    dm_val, dm_eff, dm_col = drill_mask_res
                    safety_kwargs: dict[str, Any] = {
                        "error_budget_mm": measurement.error_budget_mm,
                        "mask_canal_effective_mm": clr_canal_eff if canal_lm is not None else None,
                        "mask_canal_supplied": canal_lm is not None,
                        "drill_mask_canal_mm": dm_val,
                        "drill_mask_canal_effective_mm": dm_eff,
                        "drill_mask_canal_collision": dm_col,
                        "drill_mask_canal_supplied": drill_mask_enabled,
                        "apex_diameter_mm": item.apex_diameter_mm,
                    }
                    for opt_k, opt_v in (
                        ("mask_canal_mm", clr_canal if canal_lm is not None else None),
                        ("mask_canal_collision", col_canal if canal_lm is not None else None),
                        ("drill_mask_envelope_diameter_mm", drill_env_diam if drill_mask_enabled else None),
                        ("body_in_fov", in_fov),
                        ("drill_in_fov", drill_in_fov),
                    ):
                        if safety_has_var_kw or opt_k in safety_kw_names:
                            safety_kwargs[opt_k] = opt_v
                    has_collar_or_dome_safety = (
                        item.collar_height_mm > 0.0 or item.apical_dome_height_mm > 0.0
                    )
                    if safety_supports_collar and (
                        item.platform_diameter_mm is not None or item.collar_height_mm > 0.0
                    ):
                        safety_kwargs["platform_diameter_mm"] = item.effective_platform_diameter_mm
                        safety_kwargs["collar_height_mm"] = item.collar_height_mm
                    safety_metrics = dict(
                        measure_safety(plan, config.safety, **safety_kwargs).metrics
                    )
                    if has_collar_or_dome_safety:
                        _augment_safety_metrics_for_collar(
                            safety_metrics,
                            plan=plan,
                            safety_cfg=config.safety,
                            item=item,
                            error_budget_mm=measurement.error_budget_mm,
                        )
                    metrics.update(safety_metrics)

                candidates.append(Candidate(id=cand_id, plan=plan, metrics=metrics))

    provenance: dict[str, Any] = {
        "planner_version": PLANNER_VERSION,
        "frame": REQUIRED_FRAME,
        "case_ref": planner_input.case_ref,
        "site_fdi": prosthetic.site_fdi,
        "series_uid": vol.series_uid,
        "volume_shape_kji": [int(x) for x in vol.data.shape],
        "spacing_mm": [float(x) for x in spacing],
        "catalog_id": planner_input.catalog_meta.catalog_id,
        "catalog_version": planner_input.catalog_meta.version,
        "catalog_approved_by": planner_input.catalog_meta.approved_by,
        "catalog_source": planner_input.catalog_meta.source,
        "measurement_config_version": measurement.config_version,
        "measurement_approved_by": measurement.approved_by,
        "min_wall_mm": measurement.min_wall_mm,
        "error_budget_mm": measurement.error_budget_mm,
        "price_catalog_version": (
            validated_price_catalog["version"] if validated_price_catalog is not None else None
        ),
        "augmentation_scenarios": augmentation_provenance,
        "not_a_biological_prediction": True,
        "zero_ranking_enforced": True,
    }
    provenance["rbh_display_mm_by_pose_item"] = rbh_display_by_cand  # K11b: display only
    # Preserve the explicit site even when the separate draft suggestion is ambiguous.
    if planner_input.implant_label is not None:
        first, second = tooth_neighbors(prosthetic.site_fdi, system="FDI")
        provenance["site_neighbors_fdi"] = {"first": list(first), "second": list(second)}
        provenance["implant_label"] = asdict(planner_input.implant_label)
    if search_grid.extra_axes_lps:  # K24: chỉ thêm khóa khi bật, để mặc định bit-identical
        provenance["pose_sources"] = {
            str(p.pose_idx): p.source for p in poses if p.source != "grid"
        }
    # K11h (Owner A): None bound = UNKNOWN; the display value above is UNCERTIFIED, never a gate.
    provenance["rbh_status_by_pose_item"] = rbh_status_by_cand
    provenance["rbh_unknown_reason"] = "chưa chứng nhận (ô hỗn hợp), cần bác sĩ đo tay xác nhận"
    if config.safety is not None:
        provenance["safety_link_metrics"] = list(config.safety.enabled_metric_names())

    return PlannerOutput(
        candidates=candidates,
        roi_bbox_ijk=roi_bbox_ijk,
        pose_count=pose_count,
        catalog_count=catalog_count,
        scenario_count=scenario_count,
        provenance=provenance,
    )


def plan_candidates(planner_input: PlannerInput) -> list[Candidate]:
    """Hợp đồng chính ``ivn.planner`` (``docs/ARCHITECTURE.md``): trả ``list[Candidate]`` không xếp hạng, không lọc."""
    return plan_with_diagnostics(planner_input).candidates


@dataclass(frozen=True)
class MultiImplantLimits:
    """Caller-sourced limits for this assessment. No clinical defaults."""

    source: str
    min_surface_distance_mm: float
    max_axis_angle_deg: float
    min_sleeve_gap_mm: float
    min_canal_mm: float
    min_sinus_mm: float
    min_bone_wall_mm: float
    error_budget_mm: float

    def __post_init__(self):
        _require_non_empty_str(self.source, "source")
        for name, value in vars(self).items():
            if name != "source":
                if np.iscomplexobj(value):
                    raise PlannerError(f"Invalid {name}")
                _require_finite_float(value, name, min_value=0.0)


@dataclass(frozen=True)
class SiteClearances:
    """Conservative lower bounds after the error budget. None means unavailable."""

    site_fdi: int
    canal_mm: float | None
    sinus_mm: float | None
    bone_wall_mm: float | None
    violations: tuple[str, ...]


@dataclass(frozen=True)
class MultiImplantAssessment:
    path: CommonPathCheck
    clearances: tuple[SiteClearances, ...]
    bridge: BridgeResult | None
    frame: str = field(default=REQUIRED_FRAME, init=False)
    status: str = field(default="ESTIMATED", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)

    @property
    def blocked(self) -> bool:
        return not self.path.compatible or self.bridge is None or any(c.violations for c in self.clearances)


def _site_clearances(sites, jaw, review, volume, masks, limits):
    inverse, spacing = _validate_volume(volume, 0.)
    # Shortest clearance in *any* direction to the exterior of the supplied
    # bone volume, including a cortical breach at a cap or an interior defect.
    bone = _coerce_label_map(masks.bone, volume, "bone", affine_tol=0.)
    if not bone.data.any():
        raise PlannerError("Empty bone mask")
    sources = {"canal": masks.mandibular_canal, "sinus": masks.maxillary_sinus,
               "bone_wall": LabelMap(~bone.data, bone.affine)}
    evaluators = {}
    for name, mask in sources.items():
        if mask is None:
            continue
        lm = _coerce_label_map(mask, volume, name, affine_tol=0.)
        if name == "sinus" and lm.data.any() and audit_sinus_fov(lm).truncated:
            continue
        evaluators[name] = BatchClearanceEvaluator(
            lm, volume, ((0, 0, 0), volume.data.shape[::-1]), structure_name=name)

    for site, item in zip(sites, review.implants):
        plan = site.plan
        # K7 uses cylinders. Enclose the entire taper even for a wider apex.
        imp = Implant(plan.platform_lps, plan.apex_lps, max(item.diameter_mm, item.apex_diameter_mm),
                      plan.catalog_ref)
        # Along each physical voxel direction, project the full disks at
        # both ends via exact cross-product, not just the sampled rim. Beyond the FOV is unknown.
        fov_gap = _cylinder_fov_gap_mm(
            imp.entry_lps, imp.apex_lps, 0.5 * imp.diameter_mm, volume.data.shape, inverse
        )
        if not math.isfinite(fov_gap) or fov_gap <= 0:
            yield SiteClearances(site.site_fdi, None, None, None, ("outside_fov",))
            continue
        points = implant_surface_points(imp)
        ijk = volume.lps_to_index(points)
        values, violations = {}, []
        for name, mask in sources.items():
            _, effective, hit, _ = _eval_clearance_optional(
                evaluators.get(name), imp, error_budget_mm=limits.error_budget_mm,
                surface_pts=points, ijk_pts=ijk, surface_step_mm=0.1)
            if (effective is None or not math.isfinite(effective) or hit is None
                    or (not hit and effective + limits.error_budget_mm > fov_gap)):
                values[name] = None
                if mask is not None or name == ("canal" if jaw == "lower" else "sinus"):
                    violations.append(name + "_unknown")
                continue
            values[name] = effective
            # The canonical EDT reports to 3 decimals. Do not pass an upward
            # rounding across a requested boundary.
            if hit or effective <= 0 or effective - 0.0005 < getattr(limits, f"min_{name}_mm"):
                violations.append(name + "_clearance")
        yield SiteClearances(site.site_fdi, values["canal"], values["sinus"],
                             values["bone_wall"], tuple(violations))


def evaluate_multi_implant_plan(
    sites: Sequence[ImplantSite], *, catalog_review: CatalogReview, kit: DrillKitSpec,
    insertion_pose_lps: np.ndarray, volume: Volume, masks: AnatomyMasks, limits: MultiImplantLimits,
    bridge_design: BridgeDesign, collision_settings: BridgeCollisionSettings,
) -> MultiImplantAssessment:
    """Evaluate saved poses and their bridge without replacing any plan.

    For this straight common path, the coronal ray from each platform must
    reach its own confirmed support. Missing or unsafe anatomy blocks the
    assessment, but a collision-checked CAD preview can still be inspected.
    A failed prosthetic audit raises and returns no bridge.
    """
    if (not isinstance(limits, MultiImplantLimits) or not isinstance(masks, AnatomyMasks)
            or not isinstance(volume, Volume)):
        raise PlannerError("MultiImplantLimits, Volume and AnatomyMasks required")
    if not isinstance(collision_settings, BridgeCollisionSettings) or not isinstance(bridge_design, BridgeDesign):
        raise PlannerError("Bridge design and collision_settings required")
    collision_settings.validate()
    path = check_common_insertion_path(
        sites, insertion_pose_lps=insertion_pose_lps, kit=kit, catalog_review=catalog_review,
        min_surface_distance_mm=limits.min_surface_distance_mm, max_axis_angle_deg=limits.max_axis_angle_deg,
        min_sleeve_gap_mm=limits.min_sleeve_gap_mm)
    supports = [u for u in bridge_design.units if isinstance(u, BridgeSupport)]
    if (sorted(u.site_fdi for u in supports) != sorted(s.site_fdi for s in sites)
            or any(u.confirmed is not True for u in supports)):
        raise PlannerError("Confirmed bridge supports must match the implant sites")
    clearances = tuple(_site_clearances(sites, path.jaw, catalog_review, volume, masks, limits))
    bridge = None
    if path.compatible:
        # A site ID alone does not bind a previously confirmed crown to a
        # new implant pose. Recheck actual geometry before meshing.
        by_fdi = {u.site_fdi: u for u in supports}
        coronal = -np.asarray(path.insertion_axis_lps)
        for site in sites:
            support = by_fdi[site.site_fdi]
            _, t = TriangleBVH(*support.crown_mesh).intersections(site.plan.platform_lps, coronal)
            if not np.any(t > 0):
                raise PlannerError(f"R{site.site_fdi}: common path misses the confirmed support")
        bridge = build_bridge(bridge_design, insertion_pose_lps=insertion_pose_lps,
                              collision_settings=collision_settings)
    return MultiImplantAssessment(path, clearances, bridge)


__all__ = [
    "PLANNER_VERSION",
    "REQUIRED_FRAME",
    "INTERVENTION_LEVEL_BY_GRAFT_TYPE",
    "CANONICAL_METRIC_NAMES",
    "PlannerError",
    "LabelMapLike",
    "CatalogItemLike",
    "OccupancyMap",
    "CatalogMetadata",
    "ProstheticTarget",
    "AnatomyMasks",
    "GraftScenario",
    "SearchGridConfig",
    "MeasurementConfig",
    "CostInputs",
    "PlannerConfig",
    "PlannerInput",
    "PlannerOutput",
    "plan_with_diagnostics",
    "plan_candidates",
    "MultiImplantLimits",
    "SiteClearances",
    "MultiImplantAssessment",
    "evaluate_multi_implant_plan",
    "suggest_ct_site",
    "suggest_ridge_center",
]
