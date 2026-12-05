"""WP-09 / A5-04 — Implant Planner (F09): deterministic candidate generation & measurement.

Tuân thủ kiến trúc và luật cứng của ImplantVN:
- Hệ tọa độ duy nhất: ``CBCT_LPS`` (mm). Không đổi dấu LPS <-> RAS ở đây.
- Bất biến không xếp hạng & không lọc ngầm (Zero-Ranking & Non-Filtering):
  planner sinh lưới ứng viên tất định từ catalog được duyệt và đo các chỉ số
  hình học / phục hình / can thiệp / chi phí, KHÔNG lọc bỏ phương án theo
  ngưỡng lâm sàng, KHÔNG sắp xếp theo điểm hay trọng số, và KHÔNG gán nhãn
  "phương án tốt nhất". Việc loại ràng buộc cứng và chọn tập Pareto không
  trọng số thuộc về ``ivn.decision.decide(...)``.
- Không ngưỡng lâm sàng mặc định (``THAM_SO_MO``): ``min_wall_mm``,
  ``error_budget_mm`` và toàn bộ lưới tìm kiếm là tham số bắt buộc.
- Fail closed: đầu vào lỗi / lệch lưới affine / catalog không hợp lệ / bùng nổ
  tổ hợp → raise ``PlannerError`` / ``GeometryError`` / ``CostError``; chỉ số
  không đo được (thiếu mask tùy chọn, mask nguy cơ rỗng, ngoài FOV, trục ngoài
  xương) → ``None``, tuyệt đối không trả ``0.0`` hay ``"safe"``.
- Tối ưu bộ nhớ (máy 16 GB RAM): tính EDT trên ROI đã cắt đúng một lần cho
  mỗi cấu trúc nguy cơ kèm kiểm định biên toán học (không cấp phát mảng float
  toàn volume); tương thích Python 3.9+ / NumPy 1.26+ / Windows & macOS.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING
from typing import Any, Literal, Protocol, Sequence

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ivn.cost import (
    CostError,
    GRAFT_ITEM_KEY,
    GRAFT_UNIT_CM3,
    load_price_catalog,
)
from ivn.decision.model import Candidate, ImplantPlan
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import (
    Implant,
    implant_surface_points,
    planned_augmentation,
    width_deficit,
)
from ivn.geom.grid import (
    GeometryError,
    LabelMap,
    assert_affine_matches,
    validate_voxel_affine,
)
from ivn.mesh_qc import MeshError, check_mesh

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

_AI_ACTOR_EXACT = frozenset({
    "ai",
    "agent",
    "claude",
    "gemini",
    "system",
    "llm",
    "bot",
    "gpt",
    "openai",
    "anthropic",
    "copilot",
    "assistant",
    "auto",
    "model",
    "unknown",
    "none",
    "null",
})
_AI_ACTOR_PREFIXES = ("ai-", "ai_", "agent", "bot-", "bot_", "llm-", "llm_")

# Upper cap on ROI EDT voxel count (~4M voxels -> scipy EDT peak < 200 MB) to stay 16 GB RAM friendly.
_MAX_EDT_VOXELS = 4_000_000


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

def _is_ai_actor(who: object) -> bool:
    if not isinstance(who, str):
        return True
    w = who.strip().lower()
    if not w or w in _AI_ACTOR_EXACT:
        return True
    return any(w.startswith(prefix) for prefix in _AI_ACTOR_PREFIXES)


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlannerError(f"{name}: phải là chuỗi không rỗng, nhận {value!r}")
    return value.strip()


def _require_human_actor(value: object, name: str) -> str:
    if not isinstance(value, str) or _is_ai_actor(value):
        raise PlannerError(
            f"{name}: phải là mã/tên chuyên gia con người (không rỗng, không phải AI/agent), nhận {value!r}"
        )
    return value.strip()


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise PlannerError(f"{name}: phải là số thực hữu hạn (không phải bool), nhận {value!r}")
    f = float(value)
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


def _angle_deg_stable(a: np.ndarray, b: np.ndarray) -> float:
    """Góc giữa hai vector đơn vị tính bằng atan2(|a×b|, a·b) (độ), ổn định gần 0°."""
    cross_norm = float(np.linalg.norm(np.cross(a, b)))
    dot_val = float(np.dot(a, b))
    return float(math.degrees(math.atan2(cross_norm, dot_val)))


def _orthonormal_frame(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Khớp chính xác quy ước ``ivn.geom.geometry._orthonormal``."""
    helper = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(axis[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u = np.cross(axis, helper)
    u = u / float(np.linalg.norm(u))
    w = np.cross(axis, u)
    return u, w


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
    target_bone: LabelMapLike | np.ndarray | None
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

    def __post_init__(self) -> None:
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


@dataclass(frozen=True)
class _PoseSpec:
    pose_idx: int
    platform_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]
    prosthetic_angle_deg: float
    platform_offset_mm: float


@dataclass(frozen=True)
class _StructureEDTContext:
    """ROI-cropped EDT cache cho một cấu trúc nguy cơ (tính đúng 1 lần cho cả batch)."""

    name: str
    full_mask: np.ndarray | None  # bool [k, j, i] hoặc None nếu thiếu/rỗng
    roi_lo_ijk: tuple[int, int, int]
    roi_hi_ijk: tuple[int, int, int]
    sub_mask_u8: np.ndarray | None
    sub_edt: np.ndarray | None
    has_roi_voxels: bool


@dataclass(frozen=True)
class _ScenarioSpec:
    scenario_key: str
    graft_type: str
    scenario: GraftScenario | None
    planned_graft_volume_mm3: float | None
    augmentation_info: dict[str, Any] | None
    effective_bone_roi_u8: np.ndarray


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
    if isinstance(vol.provenance, dict) and "frame" in vol.provenance:
        vframe = vol.provenance["frame"]
        if vframe not in _VALID_VOLUME_FRAMES:
            raise PlannerError(
                f"Volume.provenance['frame']: hệ tọa độ không phải CBCT_LPS/DICOM LPS, nhận {vframe!r}"
            )
    return np.linalg.inv(aff), (sp[0], sp[1], sp[2])


def _validate_label_map(
    mask: object,
    vol: Volume,
    name: str,
    *,
    affine_tol: float,
    require_bool: bool = True,
    explicit_affine: np.ndarray | None = None,
) -> np.ndarray:
    """Xác thực mask (bắt buộc mang affine hợp lệ khớp ``vol.affine``) và trả về mảng ``data``."""
    if isinstance(mask, (LabelMap, OccupancyMap)) or (hasattr(mask, "data") and hasattr(mask, "affine")):
        arr = getattr(mask, "data")
        aff = getattr(mask, "affine")
        if explicit_affine is not None:
            assert_affine_matches(explicit_affine, aff, f"{name} (explicit_affine vs mask.affine)", atol=affine_tol)
        assert_affine_matches(aff, vol.affine, name, atol=affine_tol)
    elif isinstance(mask, np.ndarray):
        if explicit_affine is None:
            raise PlannerError(
                f"{name}: ndarray trần không có affine bị từ chối (hãy bọc bằng LabelMap/OccupancyMap hoặc truyền affine tường minh)"
            )
        assert_affine_matches(explicit_affine, vol.affine, name, atol=affine_tol)
        arr = mask
    else:
        raise GeometryError(f"{name}: phải là LabelMap (mang .data và .affine), nhận {type(mask).__name__}")

    if not isinstance(arr, np.ndarray) or arr.ndim != 3:
        raise GeometryError(f"{name}: data phải là numpy.ndarray 3D")
    if arr.shape != vol.data.shape:
        raise GeometryError(f"{name}: shape {arr.shape} khác volume {vol.data.shape}")
    if require_bool and arr.dtype != np.dtype(bool):
        raise GeometryError(f"{name}: phải có dtype bool, nhận {arr.dtype}")
    return arr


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

        # manufacturer / brand
        mfg_a = getattr(item, "manufacturer", None) if hasattr(item, "manufacturer") else None
        mfg_b = getattr(item, "brand", None) if hasattr(item, "brand") else None
        manufacturer = _require_non_empty_str(
            mfg_a if mfg_a is not None else mfg_b,
            f"catalog[{idx}].manufacturer",
        )

        # model
        model = _require_non_empty_str(getattr(item, "model", None), f"catalog[{idx}].model")

        # kind / implant_kind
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
        length_mm = _require_finite_float(
            getattr(item, "length_mm", None),
            f"catalog[{idx}].length_mm",
            strictly_greater_than=0.0,
        )

        raw_price_key = getattr(item, "price_item_key", None)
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
                offset_mm = float(np.linalg.norm(p - p0))
                p_tuple = (float(p[0]), float(p[1]), float(p[2]))
                for theta_deg, phi_deg in tilt_pairs:
                    if theta_deg == 0.0:
                        axis_vec = a_hat.copy()
                        ang_deg = 0.0
                    else:
                        theta_rad = math.radians(theta_deg)
                        phi_rad = math.radians(phi_deg)
                        u_perp = math.cos(phi_rad) * b_hat + math.sin(phi_rad) * m_hat
                        axis_vec = math.cos(theta_rad) * a_hat + math.sin(theta_rad) * u_perp
                        axis_vec = axis_vec / float(np.linalg.norm(axis_vec))
                        ang_deg = _angle_deg_stable(axis_vec, a_hat)
                    poses.append(
                        _PoseSpec(
                            pose_idx=pose_idx,
                            platform_lps=p_tuple,
                            axis_lps=(float(axis_vec[0]), float(axis_vec[1]), float(axis_vec[2])),
                            prosthetic_angle_deg=float(ang_deg),
                            platform_offset_mm=offset_mm,
                        )
                    )
                    pose_idx += 1
    return poses


# ---------------------------------------------------------------------------
# ROI computation & ROI-cropped EDT / augmentation (16 GB RAM friendly)
# ---------------------------------------------------------------------------

def _lps_to_index_fast(pts: np.ndarray, inv_affine: np.ndarray) -> np.ndarray:
    pts2 = np.atleast_2d(np.asarray(pts, dtype=np.float64))
    return pts2 @ inv_affine[:3, :3].T + inv_affine[:3, 3]


def _index_to_lps_fast(ijk: np.ndarray, affine: np.ndarray) -> np.ndarray:
    ijk2 = np.atleast_2d(np.asarray(ijk, dtype=np.float64))
    return ijk2 @ affine[:3, :3].T + affine[:3, 3]


def _compute_batch_roi_ijk(
    poses: list[_PoseSpec],
    catalog_items: list[_NormalizedCatalogItem],
    vol_shape_kji: tuple[int, int, int],
    inv_affine: np.ndarray,
    spacing: tuple[float, float, float],
    measurement: MeasurementConfig,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Tính hộp bao voxel ``((lo_i, lo_j, lo_k), (hi_i, hi_j, hi_k))`` bao các ứng viên trong FOV + đệm."""
    nk, nj, ni = vol_shape_kji
    shape_ijk = np.array([ni, nj, nk], dtype=np.int64)
    shape_f = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)

    max_r = max(it.diameter_mm for it in catalog_items) * 0.5
    max_l = max(it.length_mm for it in catalog_items)
    min_l = min(it.length_mm for it in catalog_items)

    # Exclude poses whose platform (or shortest-implant apex) lies completely outside FOV so an
    # out-of-FOV pose cannot bloat the ROI allocated for valid in-FOV candidates.
    in_fov_ends: list[np.ndarray] = []
    for p in poses:
        p_arr = np.asarray(p.platform_lps, dtype=np.float64)
        a_arr = np.asarray(p.axis_lps, dtype=np.float64)
        p_ijk = _lps_to_index_fast(p_arr, inv_affine)[0]
        if np.any(p_ijk < 0.0) or np.any(p_ijk > shape_f):
            continue
        min_apex_ijk = _lps_to_index_fast(p_arr + min_l * a_arr, inv_affine)[0]
        if np.any(min_apex_ijk < 0.0) or np.any(min_apex_ijk > shape_f):
            continue
        in_fov_ends.append(p_arr)
        # Include every in-FOV apex endpoint across catalog lengths (clamped to max_l in FOV).
        max_apex = p_arr + max_l * a_arr
        max_apex_ijk = _lps_to_index_fast(max_apex, inv_affine)[0]
        if np.all(max_apex_ijk >= 0.0) and np.all(max_apex_ijk <= shape_f):
            in_fov_ends.append(max_apex)
        else:
            for it in catalog_items:
                cand_apex = p_arr + it.length_mm * a_arr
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


def _prepare_structure_edt(
    name: str,
    full_mask: np.ndarray | None,
    roi_lo_ijk: tuple[int, int, int],
    roi_hi_ijk: tuple[int, int, int],
    spacing: tuple[float, float, float],
) -> _StructureEDTContext:
    """Tính EDT đúng một lần trên vùng cắt ROI cho một cấu trúc nguy cơ."""
    if full_mask is None or not bool(full_mask.any()):
        return _StructureEDTContext(
            name=name,
            full_mask=None,
            roi_lo_ijk=roi_lo_ijk,
            roi_hi_ijk=roi_hi_ijk,
            sub_mask_u8=None,
            sub_edt=None,
            has_roi_voxels=False,
        )

    lo_i, lo_j, lo_k = roi_lo_ijk
    hi_i, hi_j, hi_k = roi_hi_ijk
    if hi_i <= lo_i or hi_j <= lo_j or hi_k <= lo_k:
        return _StructureEDTContext(
            name=name,
            full_mask=full_mask,
            roi_lo_ijk=roi_lo_ijk,
            roi_hi_ijk=roi_hi_ijk,
            sub_mask_u8=None,
            sub_edt=None,
            has_roi_voxels=False,
        )

    sx, sy, sz = spacing
    sub = full_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
    n_roi = int(sub.size)
    if not bool(sub.any()) or n_roi > _MAX_EDT_VOXELS:
        return _StructureEDTContext(
            name=name,
            full_mask=full_mask,
            roi_lo_ijk=roi_lo_ijk,
            roi_hi_ijk=roi_hi_ijk,
            sub_mask_u8=sub.astype(np.uint8) if n_roi <= _MAX_EDT_VOXELS else None,
            sub_edt=None,
            has_roi_voxels=bool(sub.any()),
        )

    sub_edt = ndimage.distance_transform_edt(~sub, sampling=(sz, sy, sx))
    return _StructureEDTContext(
        name=name,
        full_mask=full_mask,
        roi_lo_ijk=roi_lo_ijk,
        roi_hi_ijk=roi_hi_ijk,
        sub_mask_u8=sub.astype(np.uint8),
        sub_edt=sub_edt,
        has_roi_voxels=True,
    )


def _exact_surface_points_edt_fallback(
    full_mask: np.ndarray,
    ijk_pts: np.ndarray,
    spacing: tuple[float, float, float],
) -> np.ndarray:
    """Tính chính xác nội suy trilinear của EDT toàn volume tại ``ijk_pts`` mà không cấp phát mảng float toàn volume.

    Chỉ được gọi trong trường hợp hiếm khi cấu trúc nguy cơ nằm ngoài ROI đã cắt
    hoặc khoảng cách lớn hơn biên ROI. Duyệt theo từng lát k để trích voxel biên
    của cấu trúc rồi truy vấn bằng ``cKDTree``.
    """
    sx, sy, sz = spacing
    nk, nj, ni = full_mask.shape

    # Extract only boundary (surface) True voxels of full_mask slice-by-slice to minimize memory.
    boundary_chunks: list[np.ndarray] = []
    for k in range(nk):
        sl = full_mask[k]
        if not bool(sl.any()):
            continue
        prev_sl = full_mask[k - 1] if k > 0 else None
        next_sl = full_mask[k + 1] if k + 1 < nk else None
        eroded_2d = ndimage.binary_erosion(sl, border_value=0)
        interior = eroded_2d
        if prev_sl is not None:
            interior = interior & prev_sl
        else:
            interior = np.zeros_like(sl, dtype=bool)
        if next_sl is not None:
            interior = interior & next_sl
        else:
            interior = np.zeros_like(sl, dtype=bool)
        boundary = sl & (~interior)
        jj, ii = np.nonzero(boundary)
        if jj.size > 0:
            kk = np.full(jj.size, k, dtype=np.float64)
            coords = np.column_stack(
                [ii.astype(np.float64) * sx, jj.astype(np.float64) * sy, kk * sz]
            )
            boundary_chunks.append(coords)

    if not boundary_chunks:
        return np.full(len(ijk_pts), np.inf, dtype=np.float64)

    all_boundary = np.vstack(boundary_chunks)
    tree = cKDTree(all_boundary)

    # Trilinear interpolation over the 8 surrounding voxel centers of each point (exact match to order=1).
    i_f = np.floor(ijk_pts[:, 0]).astype(np.int64)
    j_f = np.floor(ijk_pts[:, 1]).astype(np.int64)
    k_f = np.floor(ijk_pts[:, 2]).astype(np.int64)
    i0 = np.clip(i_f, 0, ni - 1)
    j0 = np.clip(j_f, 0, nj - 1)
    k0 = np.clip(k_f, 0, nk - 1)
    i1 = np.clip(i_f + 1, 0, ni - 1)
    j1 = np.clip(j_f + 1, 0, nj - 1)
    k1 = np.clip(k_f + 1, 0, nk - 1)

    wi = ijk_pts[:, 0] - i_f
    wj = ijk_pts[:, 1] - j_f
    wk = ijk_pts[:, 2] - k_f

    # Collect unique grid corner vertices across all surface points.
    corner_arrays = []
    for ci in (i0, i1):
        for cj in (j0, j1):
            for ck in (k0, k1):
                corner_arrays.append(np.column_stack([ci, cj, ck]))
    all_corners = np.vstack(corner_arrays)
    uniq_corners, inv_idx = np.unique(all_corners, axis=0, return_inverse=True)

    # Exact EDT at each unique grid corner: 0 if inside full_mask, else Euclidean distance to nearest boundary voxel.
    uniq_phys = np.column_stack(
        [
            uniq_corners[:, 0].astype(np.float64) * sx,
            uniq_corners[:, 1].astype(np.float64) * sy,
            uniq_corners[:, 2].astype(np.float64) * sz,
        ]
    )
    dists, _ = tree.query(uniq_phys, k=1)
    inside = full_mask[uniq_corners[:, 2], uniq_corners[:, 1], uniq_corners[:, 0]]
    dists = np.where(inside, 0.0, dists)

    n_pts = len(ijk_pts)
    c_vals = dists[inv_idx].reshape(8, n_pts)

    # Weights matching the loop order (ci in (i0, i1), cj in (j0, j1), ck in (k0, k1)).
    w000 = (1.0 - wi) * (1.0 - wj) * (1.0 - wk)
    w001 = (1.0 - wi) * (1.0 - wj) * wk
    w010 = (1.0 - wi) * wj * (1.0 - wk)
    w011 = (1.0 - wi) * wj * wk
    w100 = wi * (1.0 - wj) * (1.0 - wk)
    w101 = wi * (1.0 - wj) * wk
    w110 = wi * wj * (1.0 - wk)
    w111 = wi * wj * wk

    return (
        w000 * c_vals[0]
        + w001 * c_vals[1]
        + w010 * c_vals[2]
        + w011 * c_vals[3]
        + w100 * c_vals[4]
        + w101 * c_vals[5]
        + w110 * c_vals[6]
        + w111 * c_vals[7]
    )


def _structure_inside_implant_fast(
    platform_lps: np.ndarray,
    axis_lps: np.ndarray,
    diameter_mm: float,
    length_mm: float,
    full_mask: np.ndarray,
    affine: np.ndarray,
    inv_affine: np.ndarray,
) -> bool:
    """Kiểm tra có voxel cấu trúc nằm gọn bên trong thân trụ implant (khớp ``geometry._structure_inside_implant``)."""
    e = platform_lps
    a = e + length_mm * axis_lps
    r = diameter_mm * 0.5
    corners = np.array(
        [
            [x, y, z]
            for x in (min(e[0], a[0]) - r, max(e[0], a[0]) + r)
            for y in (min(e[1], a[1]) - r, max(e[1], a[1]) + r)
            for z in (min(e[2], a[2]) - r, max(e[2], a[2]) + r)
        ],
        dtype=np.float64,
    )
    ijk = _lps_to_index_fast(corners, inv_affine)
    nk, nj, ni = full_mask.shape
    lo = np.clip(np.floor(ijk.min(axis=0)).astype(np.int64) - 1, 0, None)
    hi = np.minimum(np.ceil(ijk.max(axis=0)).astype(np.int64) + 2, np.array([ni, nj, nk], dtype=np.int64))
    if np.any(hi <= lo):
        return False
    sub = full_mask[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]]
    kk, jj, ii = np.nonzero(sub)
    if kk.size == 0:
        return False
    pts = _index_to_lps_fast(np.column_stack([ii + lo[0], jj + lo[1], kk + lo[2]]), affine)
    diff = pts - e
    t = diff @ axis_lps
    radial = np.linalg.norm(diff - np.outer(t, axis_lps), axis=1)
    return bool(np.any((t >= 0.0) & (t <= length_mm) & (radial <= r)))


def _measure_clearance_from_context(
    ctx: _StructureEDTContext,
    platform_lps: np.ndarray,
    axis_lps: np.ndarray,
    diameter_mm: float,
    length_mm: float,
    ijk_pts: np.ndarray,
    in_fov: bool,
    vol_shape_kji: tuple[int, int, int],
    affine: np.ndarray,
    inv_affine: np.ndarray,
    spacing: tuple[float, float, float],
    error_budget_mm: float,
) -> tuple[float | None, float | None, bool | None]:
    """Đo ``(clearance_mm, clearance_effective_mm, collision)`` từ ROI EDT cache."""
    if ctx.full_mask is None or not in_fov:
        return None, None, None

    sx, sy, sz = spacing
    nk, nj, ni = vol_shape_kji
    lo_i, lo_j, lo_k = ctx.roi_lo_ijk
    hi_i, hi_j, hi_k = ctx.roi_hi_ijk
    voxel_diag = math.sqrt(sx * sx + sy * sy + sz * sz)

    # Check whether all surface points lie strictly within the cached ROI.
    in_roi = (
        ctx.sub_edt is not None
        and ctx.sub_mask_u8 is not None
        and bool(np.all(ijk_pts[:, 0] >= lo_i))
        and bool(np.all(ijk_pts[:, 0] <= hi_i - 1))
        and bool(np.all(ijk_pts[:, 1] >= lo_j))
        and bool(np.all(ijk_pts[:, 1] <= hi_j - 1))
        and bool(np.all(ijk_pts[:, 2] >= lo_k))
        and bool(np.all(ijk_pts[:, 2] <= hi_k - 1))
    )

    if in_roi and ctx.sub_edt is not None and ctx.sub_mask_u8 is not None:
        ijk_rel = np.column_stack(
            [ijk_pts[:, 0] - lo_i, ijk_pts[:, 1] - lo_j, ijk_pts[:, 2] - lo_k]
        )
        kji_rel = ijk_rel[:, ::-1].T
        d_roi = ndimage.map_coordinates(ctx.sub_edt, kji_rel, order=1)
        surface_hit = bool(ndimage.map_coordinates(ctx.sub_mask_u8, kji_rel, order=0).any())

        # Exact boundary-truncation safety check: distance from surface points to any CROPPED face.
        wall_dists: list[float] = []
        if lo_i > 0:
            wall_dists.append(float(np.min(ijk_pts[:, 0] - lo_i)) * sx)
        if hi_i < ni:
            wall_dists.append(float(np.min((hi_i - 1) - ijk_pts[:, 0])) * sx)
        if lo_j > 0:
            wall_dists.append(float(np.min(ijk_pts[:, 1] - lo_j)) * sy)
        if hi_j < nj:
            wall_dists.append(float(np.min((hi_j - 1) - ijk_pts[:, 1])) * sy)
        if lo_k > 0:
            wall_dists.append(float(np.min(ijk_pts[:, 2] - lo_k)) * sz)
        if hi_k < nk:
            wall_dists.append(float(np.min((hi_k - 1) - ijk_pts[:, 2])) * sz)

        min_wall_dist = min(wall_dists) if wall_dists else float("inf")
        d_min_roi = float(d_roi.min())
        if d_min_roi + 2.0 * voxel_diag <= min_wall_dist:
            d_min = d_min_roi
        else:
            d_exact = _exact_surface_points_edt_fallback(ctx.full_mask, ijk_pts, spacing)
            d_min = float(d_exact.min())
    else:
        # Fallback when structure is outside ROI or ROI exceeds memory budget.
        ijk_round = np.rint(ijk_pts).astype(np.int64)
        ijk_round[:, 0] = np.clip(ijk_round[:, 0], 0, ni - 1)
        ijk_round[:, 1] = np.clip(ijk_round[:, 1], 0, nj - 1)
        ijk_round[:, 2] = np.clip(ijk_round[:, 2], 0, nk - 1)
        surface_hit = bool(ctx.full_mask[ijk_round[:, 2], ijk_round[:, 1], ijk_round[:, 0]].any())
        if surface_hit:
            d_min = 0.0
        else:
            d_exact = _exact_surface_points_edt_fallback(ctx.full_mask, ijk_pts, spacing)
            d_min = float(d_exact.min())

    interior_hit = _structure_inside_implant_fast(
        platform_lps, axis_lps, diameter_mm, length_mm, ctx.full_mask, affine, inv_affine
    )
    collision = bool(surface_hit or interior_hit)
    half_voxel = 0.5 * max(spacing)
    measured = 0.0 if collision else max(0.0, float(d_min - half_voxel))
    val_mm = float(round(measured, 3))
    eff_mm = float(round(measured - error_budget_mm, 3))
    return val_mm, eff_mm, collision


def _compute_planned_augmentation_roi(
    target_arr: np.ndarray,
    bone_mask: np.ndarray,
    vol: Volume,
    roi_mask: np.ndarray | None,
) -> dict[str, Any]:
    """Tính ``planned_augmentation`` trên hộp bao cắt gọn (đệm 1 voxel), kết quả trùng bản toàn volume."""
    nk, nj, ni = vol.data.shape

    # Validate occupancy values and locate tight non-zero bbox slice-by-slice (zero full-vol float alloc).
    if target_arr.dtype == np.dtype(bool):
        k_min, k_max = nk, -1
        j_min, j_max = nj, -1
        i_min, i_max = ni, -1
        for k in range(nk):
            sl = target_arr[k]
            if roi_mask is not None:
                sl = sl & roi_mask[k]
            if not bool(sl.any()):
                continue
            if k < k_min:
                k_min = k
            if k > k_max:
                k_max = k
            j_any = np.nonzero(sl.any(axis=1))[0]
            i_any = np.nonzero(sl.any(axis=0))[0]
            if int(j_any[0]) < j_min:
                j_min = int(j_any[0])
            if int(j_any[-1]) > j_max:
                j_max = int(j_any[-1])
            if int(i_any[0]) < i_min:
                i_min = int(i_any[0])
            if int(i_any[-1]) > i_max:
                i_max = int(i_any[-1])
    elif np.issubdtype(target_arr.dtype, np.floating) or np.issubdtype(target_arr.dtype, np.integer):
        k_min, k_max = nk, -1
        j_min, j_max = nj, -1
        i_min, i_max = ni, -1
        for k in range(nk):
            sl = target_arr[k]
            if not bool(np.all(np.isfinite(sl))):
                raise GeometryError("target_bone occupancy chứa NaN hoặc Inf")
            if float(sl.min()) < 0.0 or float(sl.max()) > 1.0:
                raise GeometryError("target_bone occupancy ngoài [0,1]")
            nz = sl > 0
            if roi_mask is not None:
                nz = nz & roi_mask[k]
            if not bool(nz.any()):
                continue
            if k < k_min:
                k_min = k
            if k > k_max:
                k_max = k
            j_any = np.nonzero(nz.any(axis=1))[0]
            i_any = np.nonzero(nz.any(axis=0))[0]
            if int(j_any[0]) < j_min:
                j_min = int(j_any[0])
            if int(j_any[-1]) > j_max:
                j_max = int(j_any[-1])
            if int(i_any[0]) < i_min:
                i_min = int(i_any[0])
            if int(i_any[-1]) > i_max:
                i_max = int(i_any[-1])
    else:
        raise GeometryError(
            f"target_bone: phải là mask bool hoặc occupancy số thực [0, 1], nhận {target_arr.dtype}"
        )

    sx, sy, sz = vol.spacing
    vv = float(sx * sy * sz)
    if k_max < k_min:
        return {
            "voxel_count": 0,
            "voxel_volume_mm3": vv,
            "planned_volume_mm3": 0.0,
            "planned_volume_cm3": 0.0,
            "discretization_uncertainty_mm3": 0.0,
            "target_removes_existing_bone_voxels": 0,
            "not_a_biological_prediction": True,
            "note": "Thể tích hình học dự kiến; không phải lượng vật liệu, không dự đoán tiêu/tái tạo xương.",
        }

    # 1-voxel padding preserves exact 6-connected binary_dilation(curr_mask) along augmentation boundary.
    lo_k = max(0, k_min - 1)
    hi_k = min(nk, k_max + 2)
    lo_j = max(0, j_min - 1)
    hi_j = min(nj, j_max + 2)
    lo_i = max(0, i_min - 1)
    hi_i = min(ni, i_max + 2)

    sub_affine = vol.affine.copy()
    sub_affine[:3, 3] = (vol.affine @ np.array([float(lo_i), float(lo_j), float(lo_k), 1.0], dtype=np.float64))[:3]
    sub_vol = Volume(
        data=vol.data[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i],
        affine=sub_affine,
        spacing=vol.spacing,
        series_uid=vol.series_uid,
        provenance=dict(vol.provenance),
    )
    sub_bone_lm = LabelMap(bone_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i].copy(), sub_affine)
    sub_roi_lm = (
        LabelMap(roi_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i].copy(), sub_affine)
        if roi_mask is not None
        else None
    )
    sub_target = target_arr[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
    if sub_target.dtype == np.dtype(bool):
        sub_target_arg: LabelMap | np.ndarray = LabelMap(sub_target.copy(), sub_affine)
        _, info = planned_augmentation(sub_target_arg, sub_bone_lm, sub_vol, roi=sub_roi_lm)
    else:
        _, info = planned_augmentation(
            sub_target,
            sub_bone_lm,
            sub_vol,
            roi=sub_roi_lm,
            target_affine=sub_affine,
        )
    return info


# ---------------------------------------------------------------------------
# Directional bone wall, ridge width, RBH, and deterministic cost helpers
# ---------------------------------------------------------------------------

def _measure_walls_and_width(
    effective_bone_roi_u8: np.ndarray,
    roi_lo_ijk: tuple[int, int, int],
    roi_hi_ijk: tuple[int, int, int],
    vol_shape_kji: tuple[int, int, int],
    inv_affine: np.ndarray,
    platform_lps: np.ndarray,
    axis_lps: np.ndarray,
    bl_dir_ref: np.ndarray,
    diameter_mm: float,
    length_mm: float,
    in_fov: bool,
    measurement: MeasurementConfig,
) -> tuple[
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
]:
    """Đo ``(buccal_wall_mm, lingual_wall_mm, min_bone_wall_mm, min_bone_wall_effective_mm, min_ridge_width_mm, max_width_deficit_mm)``."""
    if not in_fov or effective_bone_roi_u8.size == 0:
        return None, None, None, None, None, None

    bl = bl_dir_ref - float(np.dot(bl_dir_ref, axis_lps)) * axis_lps
    norm_bl = float(np.linalg.norm(bl))
    if not math.isfinite(norm_bl) or norm_bl <= 1e-9:
        return None, None, None, None, None, None
    bl = bl / norm_bl

    step = measurement.width_step_mm
    n_half = max(1, int(round(measurement.width_max_half_mm / step)))
    ts = np.arange(-n_half, n_half + 1, dtype=np.float64) * step
    mid = n_half

    d_step = measurement.depth_sample_step_mm
    n_depth = int(math.floor(length_mm / d_step))
    depths = [i * d_step for i in range(n_depth + 1) if i * d_step < length_mm - 1e-9]
    depths.append(float(length_mm))

    lo_i, lo_j, lo_k = roi_lo_ijk
    hi_i, hi_j, hi_k = roi_hi_ijk
    nk, nj, ni = vol_shape_kji
    shape_ijk = np.array([ni, nj, nk], dtype=np.float64)

    radius = diameter_mm * 0.5
    buccal_walls: list[float] = []
    lingual_walls: list[float] = []
    profile: list[dict[str, Any]] = []

    for dep in depths:
        c = platform_lps + dep * axis_lps
        pts = c + ts[:, None] * bl
        ijk = _lps_to_index_fast(pts, inv_affine)

        # Center point at t=0 must lie inside volume FOV and cached ROI.
        c_ijk = ijk[mid]
        if (
            np.any(c_ijk < 0.0)
            or np.any(c_ijk > shape_ijk - 1.0)
            or c_ijk[0] < lo_i
            or c_ijk[0] > hi_i - 1
            or c_ijk[1] < lo_j
            or c_ijk[1] > hi_j - 1
            or c_ijk[2] < lo_k
            or c_ijk[2] > hi_k - 1
        ):
            return None, None, None, None, None, None

        ijk_rel = np.column_stack([ijk[:, 0] - lo_i, ijk[:, 1] - lo_j, ijk[:, 2] - lo_k])
        vals = ndimage.map_coordinates(effective_bone_roi_u8, ijk_rel[:, ::-1].T, order=0, cval=0)
        if not vals[mid]:
            # Fail closed when implant axis exits bone at any depth (SPEC §5.2 & §7.1).
            return None, None, None, None, None, None

        lo = mid
        while lo > 0 and vals[lo - 1]:
            lo -= 1
        hi = mid
        while hi < len(vals) - 1 and vals[hi + 1]:
            hi += 1

        # Fail closed if ray hits sampling boundary or volume FOV boundary while still inside bone.
        if lo == 0 or hi == len(vals) - 1:
            return None, None, None, None, None, None
        lo_out = ijk[lo - 1]
        hi_out = ijk[hi + 1]
        if (
            np.any(lo_out < 0.0)
            or np.any(lo_out > shape_ijk - 1.0)
            or np.any(hi_out < 0.0)
            or np.any(hi_out > shape_ijk - 1.0)
        ):
            return None, None, None, None, None, None

        w_buccal = float(ts[hi] + 0.5 * step)
        w_lingual = float(-ts[lo] + 0.5 * step)
        width_mm = float(round((hi - lo + 1) * step, 3))

        buccal_walls.append(w_buccal - radius)
        lingual_walls.append(w_lingual - radius)
        profile.append({"depth_mm": float(dep), "width_mm": width_mm, "axis_in_bone": True})

    # Reuse canonical ivn.geom.geometry.width_deficit for deficit computation.
    deficits = width_deficit(profile, diameter_mm, measurement.min_wall_mm)
    if any(row["width_mm"] is None or row["deficit_mm"] is None for row in deficits):
        return None, None, None, None, None, None

    buccal_min = float(round(min(buccal_walls), 3))
    lingual_min = float(round(min(lingual_walls), 3))
    min_wall = float(min(buccal_min, lingual_min))
    min_wall_eff = float(round(min_wall - measurement.error_budget_mm, 3))
    min_ridge = float(min(float(row["width_mm"]) for row in profile))
    max_deficit = float(max(float(row["deficit_mm"]) for row in deficits))
    return buccal_min, lingual_min, min_wall, min_wall_eff, min_ridge, max_deficit


def _measure_residual_bone_height(
    bone_mask: np.ndarray,
    sinus_mask: np.ndarray | None,
    vol: Volume,
    inv_affine: np.ndarray,
    spacing: tuple[float, float, float],
    platform_lps: np.ndarray,
    axis_lps: np.ndarray,
    step_mm: float,
) -> float | None:
    """Đo chiều cao xương dưới xoang (RBH) dọc ``axis_lps`` strictly trên ``bone_mask`` (không tính niêm mạc).

    Trả ``None`` nếu thiếu ``maxillary_sinus``, ngoài FOV, điểm platform ngoài xương,
    hoặc tia không gặp đáy xoang.
    """
    if sinus_mask is None or not bool(sinus_mask.any()):
        return None

    nk, nj, ni = vol.data.shape
    shape_hi = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)

    p_ijk = _lps_to_index_fast(platform_lps, inv_affine)[0]
    if np.any(p_ijk < 0.0) or np.any(p_ijk > shape_hi):
        return None

    # Exact ray-box slab intersection in voxel space to obtain in-FOV parameter interval [t_enter, t_exit].
    d_ijk = inv_affine[:3, :3] @ axis_lps
    t_enter = -float("inf")
    t_exit = float("inf")
    for m in range(3):
        dm = float(d_ijk[m])
        if abs(dm) < 1e-12:
            if p_ijk[m] < 0.0 or p_ijk[m] > shape_hi[m]:
                return None
        else:
            t1 = (0.0 - float(p_ijk[m])) / dm
            t2 = (float(shape_hi[m]) - float(p_ijk[m])) / dm
            lo_t = min(t1, t2)
            hi_t = max(t1, t2)
            if lo_t > t_enter:
                t_enter = lo_t
            if hi_t < t_exit:
                t_exit = hi_t
    if t_enter > 0.0 or t_exit < 0.0 or not (math.isfinite(t_enter) and math.isfinite(t_exit)):
        return None

    max_sp = max(spacing)
    n_neg = int(math.floor(-t_enter / step_mm))
    n_pos = int(math.floor(t_exit / step_mm))
    ts = np.arange(-n_neg, n_pos + 1, dtype=np.float64) * step_mm
    local_mid = n_neg

    pts = platform_lps + ts[:, None] * axis_lps
    ijk = _lps_to_index_fast(pts, inv_affine)
    ijk_valid = np.rint(ijk).astype(np.int64)
    ijk_valid[:, 0] = np.clip(ijk_valid[:, 0], 0, ni - 1)
    ijk_valid[:, 1] = np.clip(ijk_valid[:, 1], 0, nj - 1)
    ijk_valid[:, 2] = np.clip(ijk_valid[:, 2], 0, nk - 1)

    b_vals = bone_mask[ijk_valid[:, 2], ijk_valid[:, 1], ijk_valid[:, 0]]
    s_vals = sinus_mask[ijk_valid[:, 2], ijk_valid[:, 1], ijk_valid[:, 0]]
    n_valid = len(b_vals)

    # Locate the bone segment at/immediately starting at platform (within <= 1 max_spacing discretization tolerance).
    if bool(b_vals[local_mid]):
        idx_entry = local_mid
        while idx_entry > 0 and bool(b_vals[idx_entry - 1]):
            idx_entry -= 1
        # If bone runs all the way to the FOV boundary behind platform, crest boundary is clipped/unknown.
        if idx_entry == 0:
            return None
    else:
        max_entry_steps = int(math.ceil(max_sp / step_mm))
        idx_entry = -1
        for k in range(local_mid + 1, min(n_valid, local_mid + max_entry_steps + 1)):
            if bool(b_vals[k]):
                idx_entry = k
                break
        if idx_entry < 0:
            return None

    # Trace strictly through bone_mask until exiting bone.
    idx_exit = idx_entry
    while idx_exit + 1 < n_valid and bool(b_vals[idx_exit + 1]):
        idx_exit += 1
    if idx_exit == n_valid - 1:
        # Never exited bone inside FOV -> no sinus floor reached.
        return None

    # Verify that after exiting bone, the ray reaches maxillary_sinus BEFORE re-entering bone
    # (passing cleanly through any thickened mucosa layer without counting mucosa as bone!).
    reached_sinus = False
    for k in range(idx_exit + 1, n_valid):
        if bool(s_vals[k]):
            reached_sinus = True
            break
        if bool(b_vals[k]):
            break
    if not reached_sinus:
        return None

    rbh_mm = float((idx_exit - idx_entry + 1) * step_mm)
    return float(round(rbh_mm, 3))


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

    Tái sử dụng đúng hằng số ``GRAFT_ITEM_KEY``, ``GRAFT_UNIT_CM3`` và quy tắc làm tròn
    ``Decimal(ROUND_CEILING)`` của ``ivn.cost``. Trả ``(None, None)`` nếu thiếu bảng giá,
    thiếu hạng mục, hoặc cần ghép nhưng không đo được thể tích ghép.
    """
    if cost_inputs is None or validated_price_catalog is None:
        return None, None

    cat_items: dict[str, int] = validated_price_catalog["items"]

    # Resolve implant price key deterministically without guessing.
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
        if planned_graft_volume_mm3 > 0.0:
            if GRAFT_ITEM_KEY in fixed_keys:
                raise CostError(
                    f"Cấu hình chi phí vừa có '{GRAFT_ITEM_KEY}' trong danh mục cố định vừa có thể tích ghép — tránh tính trùng"
                )
            if GRAFT_ITEM_KEY not in cat_items:
                return None, None
            graft_vol_cm3 = planned_graft_volume_mm3 / 1000.0
            units = int(
                (Decimal(str(graft_vol_cm3)) / GRAFT_UNIT_CM3).to_integral_value(rounding=ROUND_CEILING)
            )
            total_vnd += int(units * cat_items[GRAFT_ITEM_KEY])
            has_uncertain = True

    return int(total_vnd), bool(has_uncertain)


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

    bone_mask = _validate_label_map(masks.bone, vol, "bone", affine_tol=affine_tol, require_bool=True)
    if not bool(bone_mask.any()):
        raise PlannerError("AnatomyMasks.bone: mask xương rỗng — không thể lập kế hoạch")

    canal_mask = (
        _validate_label_map(masks.mandibular_canal, vol, "mandibular_canal", affine_tol=affine_tol, require_bool=True)
        if masks.mandibular_canal is not None
        else None
    )
    sinus_mask = (
        _validate_label_map(masks.maxillary_sinus, vol, "maxillary_sinus", affine_tol=affine_tol, require_bool=True)
        if masks.maxillary_sinus is not None
        else None
    )
    if masks.sinus_mucosa is not None:
        _validate_label_map(masks.sinus_mucosa, vol, "sinus_mucosa", affine_tol=affine_tol, require_bool=True)
    roots_mask = (
        _validate_label_map(masks.adjacent_roots, vol, "adjacent_roots", affine_tol=affine_tol, require_bool=True)
        if masks.adjacent_roots is not None
        else None
    )

    # 2. Validate anatomical consistency of GraftScenarios and their masks/affines.
    scenario_entries: list[tuple[str, str, GraftScenario | None, np.ndarray | None, np.ndarray | None]] = []
    if config.include_non_graft_baseline:
        scenario_entries.append(("none", "none", None, None, None))

    for sc_idx, sc in enumerate(planner_input.graft_scenarios):
        if prosthetic.site_fdi in _LOWER_FDI and sc.graft_type in _SINUS_GRAFT_TYPES:
            raise PlannerError(
                f"Mâu thuẫn giải phẫu: site_fdi={prosthetic.site_fdi} (hàm dưới) không thể dùng {sc.graft_type!r}"
            )
        tgt_arr: np.ndarray | None = None
        if sc.target_bone is not None:
            tgt_arr = _validate_label_map(
                sc.target_bone,
                vol,
                f"graft_scenarios[{sc_idx}].target_bone",
                affine_tol=affine_tol,
                require_bool=False,
                explicit_affine=sc.target_bone_affine,
            )
        roi_arr: np.ndarray | None = None
        if sc.roi is not None:
            roi_arr = _validate_label_map(
                sc.roi,
                vol,
                f"graft_scenarios[{sc_idx}].roi",
                affine_tol=affine_tol,
                require_bool=True,
            )
        scenario_entries.append((f"{sc.graft_type}_{sc_idx}", sc.graft_type, sc, tgt_arr, roi_arr))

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

    # 5. Build local basis, deduplicate tilt=0°, and enforce bounded combinatorial guard BEFORE allocation.
    b_hat, m_hat, a_hat = _build_local_basis(prosthetic)
    tilt_pairs = _build_unique_tilt_pairs(search_grid)

    pose_count = (
        len(search_grid.apical_offsets_mm)
        * len(search_grid.buccolingual_offsets_mm)
        * len(search_grid.mesiodistal_offsets_mm)
        * len(tilt_pairs)
    )
    catalog_count = len(catalog_items)
    scenario_count = len(scenario_entries)
    total_candidates = pose_count * catalog_count * scenario_count
    if total_candidates == 0 or total_candidates > search_grid.max_candidates:
        raise PlannerError(
            f"Tổng số ứng viên tổ hợp ({total_candidates}) vượt quá giới hạn max_candidates={search_grid.max_candidates}"
        )

    # 6. Generate deterministic seed-free pose list and compute batch ROI bbox.
    poses = _generate_poses(prosthetic, search_grid, b_hat, m_hat, a_hat, tilt_pairs)
    roi_lo_ijk, roi_hi_ijk = _compute_batch_roi_ijk(
        poses, catalog_items, vol.data.shape, inv_affine, spacing, measurement
    )
    lo_i, lo_j, lo_k = roi_lo_ijk
    hi_i, hi_j, hi_k = roi_hi_ijk

    # 7. Precompute ROI-cropped EDTs ONCE per risk structure (16 GB RAM friendly).
    canal_ctx = _prepare_structure_edt("mandibular_canal", canal_mask, roi_lo_ijk, roi_hi_ijk, spacing)
    sinus_ctx = _prepare_structure_edt("maxillary_sinus", sinus_mask, roi_lo_ijk, roi_hi_ijk, spacing)
    roots_ctx = _prepare_structure_edt("adjacent_roots", roots_mask, roi_lo_ijk, roi_hi_ijk, spacing)

    # 8. Prepare per-scenario effective bone ROI and planned augmentation volume ONCE per scenario.
    bone_roi_bool = bone_mask[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
    bone_roi_u8 = bone_roi_bool.astype(np.uint8)

    prepared_scenarios: list[_ScenarioSpec] = []
    augmentation_provenance: dict[str, dict[str, Any]] = {}
    for scenario_key, graft_type, sc_obj, tgt_arr, roi_arr in scenario_entries:
        if graft_type == "none":
            prepared_scenarios.append(
                _ScenarioSpec(
                    scenario_key=scenario_key,
                    graft_type="none",
                    scenario=None,
                    planned_graft_volume_mm3=0.0,
                    augmentation_info=None,
                    effective_bone_roi_u8=bone_roi_u8,
                )
            )
        else:
            if tgt_arr is None:
                prepared_scenarios.append(
                    _ScenarioSpec(
                        scenario_key=scenario_key,
                        graft_type=graft_type,
                        scenario=sc_obj,
                        planned_graft_volume_mm3=None,
                        augmentation_info=None,
                        effective_bone_roi_u8=bone_roi_u8,
                    )
                )
            else:
                aug_info = _compute_planned_augmentation_roi(tgt_arr, bone_mask, vol, roi_arr)
                aug_vol = float(aug_info["planned_volume_mm3"])
                augmentation_provenance[scenario_key] = {
                    "planned_volume_mm3": aug_vol,
                    "discretization_uncertainty_mm3": float(aug_info["discretization_uncertainty_mm3"]),
                    "not_a_biological_prediction": bool(aug_info["not_a_biological_prediction"]),
                    "indicated_by": sc_obj.indicated_by if sc_obj is not None else "",
                }
                sub_tgt = tgt_arr[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
                sub_tgt_bool = sub_tgt if sub_tgt.dtype == np.dtype(bool) else (sub_tgt >= 0.5)
                if roi_arr is not None:
                    sub_tgt_bool = sub_tgt_bool & roi_arr[lo_k:hi_k, lo_j:hi_j, lo_i:hi_i]
                eff_bone_roi_u8 = (bone_roi_bool | sub_tgt_bool).astype(np.uint8)
                prepared_scenarios.append(
                    _ScenarioSpec(
                        scenario_key=scenario_key,
                        graft_type=graft_type,
                        scenario=sc_obj,
                        planned_graft_volume_mm3=aug_vol,
                        augmentation_info=aug_info,
                        effective_bone_roi_u8=eff_bone_roi_u8,
                    )
                )

    # 9. Precompute canonical local cylinder surface point clouds ONCE per unique (diameter_mm, length_mm).
    z_axis_local = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u_local, w_local = _orthonormal_frame(z_axis_local)
    r_local = np.column_stack([u_local, w_local, z_axis_local])

    local_surface_cache: dict[tuple[float, float], np.ndarray] = {}
    for item in catalog_items:
        key = (item.diameter_mm, item.length_mm)
        if key not in local_surface_cache:
            local_imp = Implant(
                entry_lps=(0.0, 0.0, 0.0),
                apex_lps=(0.0, 0.0, item.length_mm),
                diameter_mm=item.diameter_mm,
                catalog_ref=item.ref,
            )
            local_surface_cache[key] = implant_surface_points(
                local_imp, step_mm=measurement.surface_step_mm
            )

    # Precompute pose-level RBH and pose-level orthonormal rotation matrices once per pose.
    pose_rotations: list[np.ndarray] = []
    pose_rbh_cache: list[float | None] = []
    for pose in poses:
        ax = np.asarray(pose.axis_lps, dtype=np.float64)
        u_cand, w_cand = _orthonormal_frame(ax)
        r_cand = np.column_stack([u_cand, w_cand, ax])
        pose_rotations.append(r_cand @ r_local.T)
        pose_rbh_cache.append(
            _measure_residual_bone_height(
                bone_mask=bone_mask,
                sinus_mask=sinus_mask,
                vol=vol,
                inv_affine=inv_affine,
                spacing=spacing,
                platform_lps=np.asarray(pose.platform_lps, dtype=np.float64),
                axis_lps=ax,
                step_mm=measurement.width_step_mm,
            )
        )

    # Precompute scenario-independent clearances + per-scenario containment ONCE per (item, pose),
    # discarding the surface point cloud immediately so peak RAM is O(1) w.r.t. N_candidates.
    nk, nj, ni = vol.data.shape
    shape_ijk = np.array([ni, nj, nk], dtype=np.float64)
    bl_ref = np.asarray(prosthetic.buccolingual_dir_lps, dtype=np.float64)
    disc_unc_mm = float(round(0.5 * max(spacing), 3))

    pose_item_scalar_cache: dict[
        tuple[str, int],
        tuple[
            bool,
            tuple[float | None, float | None, bool | None],
            tuple[float | None, float | None, bool | None],
            tuple[float | None, float | None, bool | None],
            tuple[float | None, ...],
        ],
    ] = {}

    for item in catalog_items:
        local_pts = local_surface_cache[(item.diameter_mm, item.length_mm)]
        for pose in poses:
            p_arr = np.asarray(pose.platform_lps, dtype=np.float64)
            a_arr = np.asarray(pose.axis_lps, dtype=np.float64)
            rot = pose_rotations[pose.pose_idx]
            surf_pts = local_pts @ rot.T + p_arr
            ijk_pts = _lps_to_index_fast(surf_pts, inv_affine)
            in_fov = bool(np.all(ijk_pts >= 0.0) and np.all(ijk_pts <= shape_ijk - 1.0))

            canal_res = _measure_clearance_from_context(
                canal_ctx,
                p_arr,
                a_arr,
                item.diameter_mm,
                item.length_mm,
                ijk_pts,
                in_fov,
                vol.data.shape,
                vol.affine,
                inv_affine,
                spacing,
                measurement.error_budget_mm,
            )
            sinus_res = _measure_clearance_from_context(
                sinus_ctx,
                p_arr,
                a_arr,
                item.diameter_mm,
                item.length_mm,
                ijk_pts,
                in_fov,
                vol.data.shape,
                vol.affine,
                inv_affine,
                spacing,
                measurement.error_budget_mm,
            )
            roots_res = _measure_clearance_from_context(
                roots_ctx,
                p_arr,
                a_arr,
                item.diameter_mm,
                item.length_mm,
                ijk_pts,
                in_fov,
                vol.data.shape,
                vol.affine,
                inv_affine,
                spacing,
                measurement.error_budget_mm,
            )

            in_roi_for_bone = (
                in_fov
                and hi_i > lo_i
                and hi_j > lo_j
                and hi_k > lo_k
                and bool(np.all(ijk_pts[:, 0] >= lo_i))
                and bool(np.all(ijk_pts[:, 0] <= hi_i - 1))
                and bool(np.all(ijk_pts[:, 1] >= lo_j))
                and bool(np.all(ijk_pts[:, 1] <= hi_j - 1))
                and bool(np.all(ijk_pts[:, 2] >= lo_k))
                and bool(np.all(ijk_pts[:, 2] <= hi_k - 1))
            )
            if in_roi_for_bone:
                kji_rel = np.column_stack(
                    [ijk_pts[:, 2] - lo_k, ijk_pts[:, 1] - lo_j, ijk_pts[:, 0] - lo_i]
                ).T
                containment_vals: list[float | None] = []
                for sc_spec in prepared_scenarios:
                    if sc_spec.effective_bone_roi_u8.size > 0:
                        in_bone = ndimage.map_coordinates(
                            sc_spec.effective_bone_roi_u8, kji_rel, order=0, cval=0
                        )
                        containment_vals.append(float(round(float(np.mean(in_bone > 0)), 6)))
                    else:
                        containment_vals.append(None)
                containment_tuple = tuple(containment_vals)
            else:
                containment_tuple = tuple(None for _ in prepared_scenarios)

            pose_item_scalar_cache[(item.ref, pose.pose_idx)] = (
                in_fov,
                canal_res,
                sinus_res,
                roots_res,
                containment_tuple,
            )

    # 10. Assemble Candidates in exact deterministic order: scenario -> catalog -> pose.
    candidates: list[Candidate] = []
    seen_ids: set[str] = set()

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
                p_arr = np.asarray(pose.platform_lps, dtype=np.float64)
                a_arr = np.asarray(pose.axis_lps, dtype=np.float64)

                in_fov, canal_res, sinus_res, roots_res, containment_tuple = pose_item_scalar_cache[
                    (item.ref, pose.pose_idx)
                ]
                clr_canal, clr_canal_eff, col_canal = canal_res
                clr_sinus, clr_sinus_eff, col_sinus = sinus_res
                clr_root, clr_root_eff, col_root = roots_res
                containment = containment_tuple[sc_idx]

                # Directional bone wall & ridge width metrics on effective bone (native or augmented).
                (
                    buccal_wall_mm,
                    lingual_wall_mm,
                    min_bone_wall_mm,
                    min_bone_wall_eff_mm,
                    min_ridge_width_mm,
                    max_width_deficit_mm,
                ) = _measure_walls_and_width(
                    effective_bone_roi_u8=sc_spec.effective_bone_roi_u8,
                    roi_lo_ijk=roi_lo_ijk,
                    roi_hi_ijk=roi_hi_ijk,
                    vol_shape_kji=vol.data.shape,
                    inv_affine=inv_affine,
                    platform_lps=p_arr,
                    axis_lps=a_arr,
                    bl_dir_ref=bl_ref,
                    diameter_mm=item.diameter_mm,
                    length_mm=item.length_mm,
                    in_fov=in_fov,
                    measurement=measurement,
                )

                rbh_mm = pose_rbh_cache[pose.pose_idx]

                # Planned sinus lift height (mm).
                if sc_spec.graft_type in _SINUS_GRAFT_TYPES:
                    if sc_spec.scenario is not None and sc_spec.scenario.planned_sinus_elevation_mm is not None:
                        sinus_lift_mm: float | None = float(sc_spec.scenario.planned_sinus_elevation_mm)
                    elif rbh_mm is not None:
                        sinus_lift_mm = float(round(max(0.0, item.length_mm - rbh_mm), 3))
                    else:
                        sinus_lift_mm = None
                else:
                    sinus_lift_mm = 0.0

                plan_graft_vol = (
                    None if sc_spec.graft_type == "none" else sc_spec.planned_graft_volume_mm3
                )
                plan = ImplantPlan(
                    implant_kind=item.implant_kind,
                    diameter_mm=item.diameter_mm,
                    length_mm=item.length_mm,
                    platform_lps=pose.platform_lps,
                    axis_lps=pose.axis_lps,
                    graft_type=sc_spec.graft_type,
                    graft_volume_mm3=plan_graft_vol,
                    catalog_ref=item.ref,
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
                    "prosthetic_angle_deg": float(round(pose.prosthetic_angle_deg, 6)),
                    "platform_offset_mm": float(round(pose.platform_offset_mm, 6)),
                    "prosthetic_space_mm": prosthetic.prosthetic_space_mm,
                    "planned_graft_volume_mm3": sc_spec.planned_graft_volume_mm3,
                    "sinus_lift_mm": sinus_lift_mm,
                    "intervention_level": intervention_level,
                    "estimated_cost_vnd": est_cost_vnd,
                    "cost_has_uncertain_components": cost_uncertain,
                    "in_catalog": True,
                    "discretization_uncertainty_mm": disc_unc_mm,
                }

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

    return PlannerOutput(
        candidates=candidates,
        roi_bbox_ijk=(roi_lo_ijk, roi_hi_ijk),
        pose_count=pose_count,
        catalog_count=catalog_count,
        scenario_count=scenario_count,
        provenance=provenance,
    )


def plan_candidates(planner_input: PlannerInput) -> list[Candidate]:
    """Hợp đồng chính ``ivn.planner`` (``docs/ARCHITECTURE.md``): trả ``list[Candidate]`` không xếp hạng, không lọc."""
    return plan_with_diagnostics(planner_input).candidates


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
]
