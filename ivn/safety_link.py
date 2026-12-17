"""K10 — nối ``ivn.canal`` / ``ivn.multi_implant`` / ``ivn.guide`` vào luồng planner -> adapter (OPT-IN).

Một nguồn sự thật duy nhất cho các metric an toàn tùy chọn: cả ``ivn.planner`` và
``ivn.decision.adapter`` gọi ``measure_safety`` nên quyết định ở biên giống hệt (parity).
Không bật (``safety=None``) thì hai đường cũ không chạy dòng nào ở đây -> kết quả không đổi.

Luật cứng:
- KHÔNG có ngưỡng lâm sàng mặc định. Khoảng cách tối thiểu tới ống là ``Constraint`` do người dùng
  cấp (``require_constraints_for`` raise nếu thiếu); ngưỡng implant-implant và góc là trường BẮT BUỘC
  của ``PairSafetyConfig`` (thiếu / sai kiểu / âm -> raise).
- Không trả 0 thay cho "không tính được": ``None`` (+ lý do trong ``SafetyMetrics.reasons``) hoặc raise.
- Hàm đo trả float đầy đủ, không làm tròn (R1).
- Giá trị khoảng cách ống dùng cho quyết định là ``CanalClearance.clearance_mm`` (cận dưới bảo thủ),
  KHÔNG BAO GIỜ ``clearance_estimate_mm``.

Metric tùy chọn (tên không nằm trong ``CANONICAL_METRIC_NAMES`` cũ để không đổi tập khóa cũ):
  clearance_canal_path_mm / _effective_mm / collision_canal_path   thân implant ↔ ``CanalPath``
  clearance_drill_canal_mm / _effective_mm / collision_drill_canal mũi khoan (tới đầu mũi) ↔ ống
  clearance_canal_min_effective_mm   min của mọi nguồn khoảng cách ống đã cấp (mask, đường ống, mũi khoan)
  pair_min_surface_distance_mm / pair_max_axis_angle_deg / pair_violation_count / pair_overlap
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from ivn.catalog import CatalogError, CatalogReview
from ivn.catalog_select import CatalogSelectError, implant_profile_solid_segments
from ivn.canal import (
    CanalPath, canal_continuity_from_mask, implant_canal_clearance_from_implant, implant_canal_clearance_mm,
)
from ivn.decision.model import ImplantPlan
from ivn.geom.geometry import CanalContinuity, Implant
from ivn.geom.grid import GeometryError, LabelMap
from ivn.guide import DrillKitSpec, GuideError, SleeveSpec, check_catalog_drill, drill_depth_mm
from ivn.multi_implant import ImplantSolid, MultiImplantError, check_implant_pairs
from ivn.pano import ArchCurve

CANAL_PATH_METRICS: Tuple[str, ...] = (
    "clearance_canal_path_mm",
    "clearance_canal_path_effective_mm",
    "collision_canal_path",
)
DRILL_METRICS: Tuple[str, ...] = (
    "clearance_drill_canal_mm",
    "clearance_drill_canal_effective_mm",
    "collision_drill_canal",
)
COMBINED_METRICS: Tuple[str, ...] = ("clearance_canal_min_effective_mm",)
PAIR_METRICS: Tuple[str, ...] = (
    "pair_min_surface_distance_mm",
    "pair_max_axis_angle_deg",
    "pair_violation_count",
    "pair_overlap",
)
OPTIONAL_SAFETY_METRIC_NAMES: frozenset = frozenset(
    CANAL_PATH_METRICS + DRILL_METRICS + COMBINED_METRICS + PAIR_METRICS
)

_CANDIDATE_SOLID_ID = "__candidate__"
_BOOL_TYPES = (bool, np.bool_)
_REAL = (int, float, np.integer, np.floating)
_SOLID_MIN_LEN_MM = 1e-3
_SAFE_SOLID_MIN_LEN_MM = 1.001e-3


class SafetyLinkError(Exception):
    """Cấu hình/đầu vào an toàn không hợp lệ hoặc thiếu ngưỡng bắt buộc (fail closed)."""


def _as_float(value: object, name: str) -> float:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, _REAL):
        raise SafetyLinkError("%s: cần số hữu hạn (không bool/None/chuỗi), nhận %r" % (name, value))
    try:
        return float(value)
    except OverflowError as exc:
        raise SafetyLinkError(f"{name}: số vượt phạm vi float") from exc


def _finite(value: object, name: str, *, positive: bool = False, non_negative: bool = False) -> float:
    v = _as_float(value, name)
    if not math.isfinite(v):
        raise SafetyLinkError("%s: không hữu hạn (%r)" % (name, value))
    if positive and v <= 0.0:
        raise SafetyLinkError("%s: phải > 0, nhận %r" % (name, value))
    if non_negative and v < 0.0:
        raise SafetyLinkError("%s: không được âm, nhận %r" % (name, value))
    return v


# ---------------------------------------------------------------------------
# Cấu hình
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DrillSafetyConfig:
    """Mũi khoan: sleeve + kit (``ivn.guide``) bắt buộc; ``drill_diameter_mm`` tùy chọn.

    ``drill_diameter_mm=None`` -> dùng đường kính implant của từng phương án (bảo thủ: mũi khoan
    không được coi là mảnh hơn implant). Đây là tham số hình học, không phải ngưỡng lâm sàng.
    Mũi khoan được mô hình là trụ có đầu cầu từ platform tới ĐẦU MŨI THẬT (bao ngoài đầu nón của
    mũi -> khoảng cách đo ≤ khoảng cách thật, hướng bảo thủ).
    """

    sleeve: SleeveSpec
    kit: DrillKitSpec
    drill_diameter_mm: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.sleeve, SleeveSpec):
            raise SafetyLinkError("DrillSafetyConfig.sleeve: cần ivn.guide.SleeveSpec")
        if not isinstance(self.kit, DrillKitSpec):
            raise SafetyLinkError("DrillSafetyConfig.kit: cần ivn.guide.DrillKitSpec")
        if self.drill_diameter_mm is not None:
            object.__setattr__(
                self, "drill_diameter_mm", _finite(self.drill_diameter_mm, "drill_diameter_mm", positive=True)
            )


@dataclass(frozen=True)
class CanalSafetyConfig:
    """Đường ống LPS, mũi khoan và kiểm liên tục cho một vị trí trên cung hàm."""

    path: CanalPath
    drill: Optional[DrillSafetyConfig] = None
    canal_continuity: Optional[CanalContinuity] = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, CanalPath):
            raise SafetyLinkError("CanalSafetyConfig.path: cần ivn.canal.CanalPath")
        if self.drill is not None and not isinstance(self.drill, DrillSafetyConfig):
            raise SafetyLinkError("CanalSafetyConfig.drill: cần DrillSafetyConfig hoặc None")
        if self.canal_continuity is not None and not isinstance(self.canal_continuity, CanalContinuity):
            raise SafetyLinkError("CanalSafetyConfig.canal_continuity: cần CanalContinuity hoặc None")

    @classmethod
    def from_mask(
        cls,
        path: CanalPath,
        mask: LabelMap,
        arch: ArchCurve,
        *,
        site_s_mm: float,
        window_mm: float,
        max_gap_mm: float,
        drill: Optional[DrillSafetyConfig] = None,
        corridor_mm: Optional[float] = None,
    ) -> CanalSafetyConfig:
        """Lấy mẫu mask gốc một lần cho các phương án cùng vị trí, gắn chặt hành lang ``path`` đã chọn."""
        if not isinstance(path, CanalPath):
            raise SafetyLinkError("CanalSafetyConfig.path: cần ivn.canal.CanalPath")
        continuity = canal_continuity_from_mask(
            mask,
            arch,
            site_s_mm=site_s_mm,
            window_mm=window_mm,
            max_gap_mm=max_gap_mm,
            path=path,
            corridor_mm=corridor_mm,
        )
        return cls(path, drill, continuity)


@dataclass(frozen=True)
class PairSafetyConfig:
    """Kiểm tra mỗi phương án với các implant khác đã có trong kế hoạch.

    ``min_surface_distance_mm`` và ``max_axis_angle_deg`` BẮT BUỘC (không mặc định; thiếu/âm/NaN
    -> ``SafetyLinkError``): ngưỡng do người dùng/config có người duyệt cấp.
    """

    others: Tuple[ImplantSolid, ...]
    min_surface_distance_mm: float
    max_axis_angle_deg: float
    undirected_axes: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.others, (str, bytes)):
            raise SafetyLinkError("PairSafetyConfig.others: cần dãy ImplantSolid")
        try:
            others = tuple(self.others)
        except TypeError as exc:
            raise SafetyLinkError("PairSafetyConfig.others: cần dãy ImplantSolid") from exc
        if not others:
            raise SafetyLinkError("PairSafetyConfig.others: rỗng (không có cặp nào để kiểm; không báo 'an toàn')")
        ids = []
        for i, s in enumerate(others):
            if not isinstance(s, ImplantSolid):
                raise SafetyLinkError("PairSafetyConfig.others[%d]: cần ImplantSolid" % i)
            if s.implant_id == _CANDIDATE_SOLID_ID:
                raise SafetyLinkError("implant_id %r được dành riêng" % _CANDIDATE_SOLID_ID)
            ids.append(s.implant_id)
        if len(set(ids)) != len(ids):
            raise SafetyLinkError("PairSafetyConfig.others: implant_id trùng nhau")
        object.__setattr__(self, "others", others)
        object.__setattr__(
            self, "min_surface_distance_mm",
            _finite(self.min_surface_distance_mm, "min_surface_distance_mm", non_negative=True),
        )
        object.__setattr__(
            self, "max_axis_angle_deg",
            _finite(self.max_axis_angle_deg, "max_axis_angle_deg", non_negative=True),
        )
        if not isinstance(self.undirected_axes, bool):
            raise SafetyLinkError("PairSafetyConfig.undirected_axes: cần bool")


@dataclass(frozen=True)
class SafetyLinkConfig:
    """Gói cấu hình opt-in. Rỗng (cả hai None) = không bật gì."""

    canal: Optional[CanalSafetyConfig] = None
    pairs: Optional[PairSafetyConfig] = None
    catalog_review: Optional[CatalogReview] = None

    def __post_init__(self) -> None:
        if self.catalog_review is not None and not isinstance(self.catalog_review, CatalogReview):
            raise SafetyLinkError("Cần CatalogReview")
        if self.canal is not None and not isinstance(self.canal, CanalSafetyConfig):
            raise SafetyLinkError("SafetyLinkConfig.canal: cần CanalSafetyConfig hoặc None")
        if self.pairs is not None and not isinstance(self.pairs, PairSafetyConfig):
            raise SafetyLinkError("SafetyLinkConfig.pairs: cần PairSafetyConfig hoặc None")

    def enabled_metric_names(self) -> Tuple[str, ...]:
        names: list = []
        if self.canal is not None:
            names += list(CANAL_PATH_METRICS)
            if self.canal.drill is not None:
                names += list(DRILL_METRICS)
            names += list(COMBINED_METRICS)
        if self.pairs is not None:
            names += list(PAIR_METRICS)
        return tuple(names)


# ---------------------------------------------------------------------------
# Đo
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetyMetrics:
    """``metrics``: chỉ các metric đã bật; giá trị ``None`` = không tính được, lý do ở ``reasons``."""

    metrics: Dict[str, Any]
    reasons: Dict[str, str] = field(default_factory=dict)


def _cap_effective_mm(raw_val: float, raw_eff: float, budget: float) -> float:
    """Keep the conservative unrounded ``raw_val - budget`` cap whenever 3-decimal rounding inflated ``raw_eff``."""
    cap = raw_val - budget
    return cap if raw_eff > cap + 1e-12 else raw_eff


def _validate_collar_height(value: object, name: str, plan_length_mm: float) -> float:
    collar_h = _finite(value, name, non_negative=True)
    if collar_h >= plan_length_mm or not (plan_length_mm - collar_h > 0.0):
        raise SafetyLinkError(
            "%s (%r) phải nhỏ hơn plan.length_mm (%r)" % (name, collar_h, plan_length_mm)
        )
    return 0.0 if collar_h == 0.0 else collar_h


def _validate_dome_height(
    value: object,
    name: str,
    plan_length_mm: float,
    collar_height_mm: Optional[float] = None,
) -> float:
    dome_h = _finite(value, name, non_negative=True)
    if dome_h >= plan_length_mm or not (plan_length_mm - dome_h > 0.0):
        raise SafetyLinkError(
            "%s (%r) phải nhỏ hơn plan.length_mm (%r)" % (name, dome_h, plan_length_mm)
        )
    eff_collar = 0.0 if collar_height_mm is None else collar_height_mm
    z_dome = plan_length_mm - dome_h
    body_h = z_dome - eff_collar
    if eff_collar + dome_h >= plan_length_mm or not (math.isfinite(body_h) and body_h > 0.0):
        raise SafetyLinkError(
            "collar_height_mm + %s (%r) phải nhỏ hơn plan.length_mm (%r)"
            % (name, eff_collar + dome_h, plan_length_mm)
        )
    if dome_h > 0.0 and not (eff_collar < z_dome < plan_length_mm):
        raise SafetyLinkError(
            "%s suy biến theo độ chính xác float64 (length_mm - dome không nằm trong (collar, length))"
            % (name,)
        )
    return 0.0 if dome_h == 0.0 else dome_h


def _validate_catalog_review_row(
    row: Any,
) -> Tuple[float, float, float, Optional[float], Optional[float], Optional[float]]:
    """Strictly validate all dimensional fields on one ``CatalogReview.implants`` row."""
    row_body_d = _finite(getattr(row, "diameter_mm", None), "catalog_review.diameter_mm", positive=True)
    row_len = _finite(getattr(row, "length_mm", None), "catalog_review.length_mm", positive=True)
    row_apex_d = _finite(
        getattr(row, "apex_diameter_mm", None), "catalog_review.apex_diameter_mm", positive=True
    )
    row_plat_raw = getattr(row, "platform_diameter_mm", None)
    row_plat_d: Optional[float] = (
        _finite(row_plat_raw, "catalog_review.platform_diameter_mm", positive=True)
        if row_plat_raw is not None
        else None
    )
    row_collar_raw = getattr(row, "collar_height_mm", None)
    row_collar_h: Optional[float] = (
        _validate_collar_height(row_collar_raw, "catalog_review.collar_height_mm", row_len)
        if row_collar_raw is not None
        else None
    )
    row_dome_raw = getattr(row, "apical_dome_height_mm", None)
    row_dome_h: Optional[float] = (
        _validate_dome_height(
            row_dome_raw,
            "catalog_review.apical_dome_height_mm",
            row_len,
            collar_height_mm=row_collar_h,
        )
        if row_dome_raw is not None
        else None
    )
    if row_plat_d is not None and row_plat_d != row_body_d:
        if row_collar_h is None or row_collar_h <= 0.0:
            raise SafetyLinkError(
                "catalog_review.collar_height_mm phải > 0 khi platform_diameter_mm (%r) khác diameter_mm (%r)"
                % (row_plat_d, row_body_d)
            )
    return row_body_d, row_len, row_apex_d, row_plat_d, row_collar_h, row_dome_h


def _resolve_catalog_and_apex(
    plan: ImplantPlan,
    config: Optional[SafetyLinkConfig],
    *,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    collar_height_mm: Optional[float] = None,
    apical_dome_height_mm: Optional[float] = None,
    require_kit_review: bool = True,
) -> Tuple[
    Any,
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
    Optional[float],
]:
    """Validate & reconcile optional ``apex_diameter_mm`` / coronal ``platform_diameter_mm`` / ``collar_height_mm``
    / ``apical_dome_height_mm`` against ``config.catalog_review``.

    Returns ``(reviewed_item, supplied_apex_d, effective_apex_d, supplied_platform_d, effective_platform_d,
    supplied_collar_h, effective_collar_h, supplied_dome_h, effective_dome_h)``.
    """
    if not isinstance(plan, ImplantPlan):
        raise SafetyLinkError("plan: cần ImplantPlan")
    if config is not None and not isinstance(config, SafetyLinkConfig):
        raise SafetyLinkError("config: cần SafetyLinkConfig hoặc None")
    plan_body_d = _finite(plan.diameter_mm, "plan.diameter_mm", positive=True)
    plan_len = _finite(plan.length_mm, "plan.length_mm", positive=True)

    plan_apex_raw = getattr(plan, "apex_diameter_mm", None)
    plan_apex_d: Optional[float] = (
        _finite(plan_apex_raw, "plan.apex_diameter_mm", positive=True)
        if plan_apex_raw is not None
        else None
    )
    plan_plat_raw = getattr(plan, "platform_diameter_mm", None)
    plan_plat_d: Optional[float] = (
        _finite(plan_plat_raw, "plan.platform_diameter_mm", positive=True)
        if plan_plat_raw is not None
        else None
    )
    plan_collar_raw = getattr(plan, "collar_height_mm", None)
    plan_collar_h: Optional[float] = (
        _validate_collar_height(plan_collar_raw, "plan.collar_height_mm", plan_len)
        if plan_collar_raw is not None
        else None
    )
    plan_dome_raw = getattr(plan, "apical_dome_height_mm", None)
    plan_dome_h: Optional[float] = (
        _validate_dome_height(
            plan_dome_raw,
            "plan.apical_dome_height_mm",
            plan_len,
            collar_height_mm=plan_collar_h,
        )
        if plan_dome_raw is not None
        else None
    )

    explicit_apex_d: Optional[float] = None
    if apex_diameter_mm is not None:
        explicit_apex_d = _finite(apex_diameter_mm, "apex_diameter_mm", positive=True)
        if plan_apex_d is not None and not math.isclose(explicit_apex_d, plan_apex_d, rel_tol=1e-9, abs_tol=1e-9):
            raise SafetyLinkError("apex_diameter_mm không khớp plan.apex_diameter_mm")
    explicit_plat_d: Optional[float] = None
    if platform_diameter_mm is not None:
        explicit_plat_d = _finite(platform_diameter_mm, "platform_diameter_mm", positive=True)
        if plan_plat_d is not None and not math.isclose(explicit_plat_d, plan_plat_d, rel_tol=1e-9, abs_tol=1e-9):
            raise SafetyLinkError("platform_diameter_mm không khớp plan.platform_diameter_mm")
    explicit_collar_h: Optional[float] = None
    if collar_height_mm is not None:
        explicit_collar_h = _validate_collar_height(collar_height_mm, "collar_height_mm", plan_len)
        if plan_collar_h is not None and not math.isclose(explicit_collar_h, plan_collar_h, rel_tol=1e-9, abs_tol=1e-9):
            raise SafetyLinkError("collar_height_mm không khớp plan.collar_height_mm")
    explicit_dome_h: Optional[float] = None
    if apical_dome_height_mm is not None:
        explicit_dome_h = _validate_dome_height(
            apical_dome_height_mm,
            "apical_dome_height_mm",
            plan_len,
            collar_height_mm=explicit_collar_h if explicit_collar_h is not None else plan_collar_h,
        )
        if plan_dome_h is not None and not math.isclose(explicit_dome_h, plan_dome_h, rel_tol=1e-9, abs_tol=1e-9):
            raise SafetyLinkError("apical_dome_height_mm không khớp plan.apical_dome_height_mm")

    supplied_apex_d: Optional[float] = explicit_apex_d if explicit_apex_d is not None else plan_apex_d
    supplied_plat_d: Optional[float] = explicit_plat_d if explicit_plat_d is not None else plan_plat_d
    supplied_collar_h: Optional[float] = explicit_collar_h if explicit_collar_h is not None else plan_collar_h
    supplied_dome_h: Optional[float] = explicit_dome_h if explicit_dome_h is not None else plan_dome_h
    if supplied_dome_h is not None:
        _validate_dome_height(
            supplied_dome_h,
            "apical_dome_height_mm",
            plan_len,
            collar_height_mm=supplied_collar_h,
        )

    # Reconcile explicit kwargs onto a copy for CatalogReview matching (only when caller explicitly passed them).
    match_plan = plan
    replace_kwargs: Dict[str, Any] = {}
    if plan_apex_d is None and explicit_apex_d is not None:
        replace_kwargs["apex_diameter_mm"] = explicit_apex_d
    if plan_plat_d is None and explicit_plat_d is not None:
        replace_kwargs["platform_diameter_mm"] = explicit_plat_d
    if plan_collar_h is None and explicit_collar_h is not None:
        replace_kwargs["collar_height_mm"] = explicit_collar_h
    if plan_dome_h is None and explicit_dome_h is not None:
        replace_kwargs["apical_dome_height_mm"] = explicit_dome_h
    if replace_kwargs:
        try:
            match_plan = replace(plan, **replace_kwargs)
        except Exception as exc:
            raise SafetyLinkError(str(exc)) from exc

    item = None
    item_apex_d: Optional[float] = None
    item_plat_d: Optional[float] = None
    item_collar_h: Optional[float] = None
    item_dome_h: Optional[float] = None
    if config is not None:
        if (
            require_kit_review
            and config.catalog_review is None
            and config.canal is not None
            and config.canal.drill is not None
            and config.canal.drill.kit.kit_ref is not None
        ):
            raise SafetyLinkError("Thiếu đối chiếu catalog cho kit")
        if config.catalog_review is not None:
            review = config.catalog_review
            try:
                raw_rows = tuple(review.implants)
            except TypeError as exc:
                raise SafetyLinkError("catalog_review.implants: cần dãy ReviewedImplant") from exc
            # AUDIT-V2164R P1-2: Validate every row in catalog_review.implants upfront so malformed rows
            # (e.g. (3, NaN) regardless of order) NEVER slip past first-match short-circuiting.
            validated_rows = [(idx, row, _validate_catalog_review_row(row)) for idx, row in enumerate(raw_rows)]
            try:
                if config.canal is not None and config.canal.drill is not None:
                    drill = config.canal.drill
                    item = check_catalog_drill(review, match_plan, drill.sleeve, drill.kit)
                else:
                    item = review.implant_for(match_plan)
            except (CatalogError, GuideError, TypeError, AttributeError) as exc:
                raise SafetyLinkError(str(exc)) from exc

            matching: list = []
            for idx, row, dims in validated_rows:
                try:
                    is_match = bool(row.matches(match_plan))
                except Exception as exc:
                    raise SafetyLinkError(f"catalog_review.implants[{idx}].matches lỗi: {exc}") from exc
                if is_match:
                    matching.append((idx, row, dims))
            if not matching:
                raise SafetyLinkError("Implant không khớp catalog_ref hoặc kích thước đã lưu")

            _, first_row, first_dims = matching[0]
            first_body_d, first_len, first_apex_d, first_plat_d, first_collar_h, first_dome_h = first_dims
            for idx, _row, dims in matching:
                r_body_d, r_len, r_apex_d, r_plat_d, r_collar_h, r_dome_h = dims
                if not math.isclose(r_body_d, plan_body_d, rel_tol=1e-9, abs_tol=1e-9):
                    raise SafetyLinkError("catalog_review.diameter_mm không khớp plan.diameter_mm")
                if not math.isclose(r_len, plan_len, rel_tol=1e-9, abs_tol=1e-9):
                    raise SafetyLinkError("catalog_review.length_mm không khớp plan.length_mm")
                same_apex = math.isclose(r_apex_d, first_apex_d, rel_tol=1e-9, abs_tol=1e-9)
                same_plat = (r_plat_d is None) == (first_plat_d is None) and (
                    r_plat_d is None
                    or (first_plat_d is not None and math.isclose(r_plat_d, first_plat_d, rel_tol=1e-9, abs_tol=1e-9))
                )
                same_collar = (r_collar_h is None) == (first_collar_h is None) and (
                    r_collar_h is None
                    or (
                        first_collar_h is not None
                        and math.isclose(r_collar_h, first_collar_h, rel_tol=1e-9, abs_tol=1e-9)
                    )
                )
                same_dome = (r_dome_h is None) == (first_dome_h is None) and (
                    r_dome_h is None
                    or (
                        first_dome_h is not None
                        and math.isclose(r_dome_h, first_dome_h, rel_tol=1e-9, abs_tol=1e-9)
                    )
                )
                if not (same_apex and same_plat and same_collar and same_dome):
                    raise SafetyLinkError(
                        "catalog_review chứa nhiều mục khớp plan nhưng xung đột kích thước (apex/platform/collar/dome)"
                    )
                if config.canal is not None and config.canal.drill is not None:
                    drill = config.canal.drill
                    rec = review.sleeves[idx]
                    s_dims = (
                        drill.sleeve.inner_diameter_mm,
                        drill.sleeve.outer_diameter_mm,
                        drill.sleeve.height_mm,
                        drill.sleeve.offset_mm,
                    )
                    s_lip = (
                        None
                        if drill.sleeve.lip is None
                        else (drill.sleeve.lip.diameter_mm, drill.sleeve.lip.height_mm)
                    )
                    if s_dims != rec.dimensions or s_lip != rec.lip:
                        raise SafetyLinkError(f"Sleeve {rec.ref} không khớp plan đã lưu")

            item = first_row
            item_apex_d = first_apex_d
            item_plat_d = first_plat_d
            item_collar_h = first_collar_h
            item_dome_h = first_dome_h
            if supplied_apex_d is not None:
                if not math.isclose(item_apex_d, supplied_apex_d, rel_tol=1e-9, abs_tol=1e-9):
                    raise SafetyLinkError("apex_diameter_mm không khớp catalog_review")
            if item_plat_d is not None and supplied_plat_d is not None:
                if not math.isclose(item_plat_d, supplied_plat_d, rel_tol=1e-9, abs_tol=1e-9):
                    raise SafetyLinkError("platform_diameter_mm không khớp catalog_review")
            if item_collar_h is not None and supplied_collar_h is not None:
                if not math.isclose(item_collar_h, supplied_collar_h, rel_tol=1e-9, abs_tol=1e-9):
                    raise SafetyLinkError("collar_height_mm không khớp catalog_review")
            if item_dome_h is not None and supplied_dome_h is not None:
                if not math.isclose(item_dome_h, supplied_dome_h, rel_tol=1e-9, abs_tol=1e-9):
                    raise SafetyLinkError("apical_dome_height_mm không khớp catalog_review")

    eff_apex_d: Optional[float] = item_apex_d if item is not None else supplied_apex_d
    eff_plat_d: Optional[float] = item_plat_d if item_plat_d is not None else supplied_plat_d
    eff_collar_h: Optional[float] = item_collar_h if item_collar_h is not None else supplied_collar_h
    eff_dome_h: Optional[float] = item_dome_h if item_dome_h is not None else supplied_dome_h

    if eff_dome_h is not None:
        _validate_dome_height(
            eff_dome_h,
            "apical_dome_height_mm",
            plan_len,
            collar_height_mm=eff_collar_h,
        )

    # AUDIT-V2168 P0-02 / AUDIT-V2164R P0-2: Any platform_diameter_mm differing from body diameter_mm
    # requires positive collar_height_mm > 0.
    if eff_plat_d is not None and eff_plat_d != plan_body_d:
        if eff_collar_h is None or eff_collar_h <= 0.0:
            raise SafetyLinkError(
                "collar_height_mm phải > 0 khi platform_diameter_mm (%r) khác plan.diameter_mm (%r)"
                % (eff_plat_d, plan_body_d)
            )
    return (
        item,
        supplied_apex_d,
        eff_apex_d,
        supplied_plat_d,
        eff_plat_d,
        supplied_collar_h,
        eff_collar_h,
        supplied_dome_h,
        eff_dome_h,
    )


def _resolve_envelope_dims(
    plan: ImplantPlan,
    config: Optional[SafetyLinkConfig] = None,
    *,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    collar_height_mm: Optional[float] = None,
    apical_dome_height_mm: Optional[float] = None,
) -> Tuple[float, Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Return ``(envelope_diameter_mm, effective_apex_diameter_mm, effective_platform_diameter_mm, effective_collar_height_mm, effective_apical_dome_height_mm)``."""
    _, _, eff_apex_d, _, eff_plat_d, _, eff_collar_h, _, eff_dome_h = _resolve_catalog_and_apex(
        plan,
        config,
        apex_diameter_mm=apex_diameter_mm,
        platform_diameter_mm=platform_diameter_mm,
        collar_height_mm=collar_height_mm,
        apical_dome_height_mm=apical_dome_height_mm,
        require_kit_review=False,
    )
    dims = [float(plan.diameter_mm)]
    if eff_apex_d is not None:
        dims.append(float(eff_apex_d))
    if eff_plat_d is not None:
        dims.append(float(eff_plat_d))
    return float(max(dims)), eff_apex_d, eff_plat_d, eff_collar_h, eff_dome_h


def resolve_envelope_diameter_mm(
    plan: ImplantPlan,
    config: Optional[SafetyLinkConfig] = None,
    *,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    collar_height_mm: Optional[float] = None,
    apical_dome_height_mm: Optional[float] = None,
) -> Tuple[float, Optional[float]]:
    """Đường kính bao bảo thủ (mm) và ``apex_diameter_mm`` đã đối chiếu cho một ``ImplantPlan``.

    Thống nhất một nguồn sự thật giữa ``ivn.decision.adapter`` và ``ivn.safety_link`` (P0-02 / P2-1):
    khi ``config.catalog_review`` hoặc ``apex_diameter_mm`` / ``platform_diameter_mm`` chỉ định
    chóp hoặc cổ rộng hơn đường kính thân (vd. ``3 -> 6 mm`` hoặc cổ ``8 mm``), trả về đường kính
    bao tối đa để bao toàn bộ thân + chóp + cổ.
    """
    env_d, eff_apex_d, _, _, _ = _resolve_envelope_dims(
        plan,
        config,
        apex_diameter_mm=apex_diameter_mm,
        platform_diameter_mm=platform_diameter_mm,
        collar_height_mm=collar_height_mm,
        apical_dome_height_mm=apical_dome_height_mm,
    )
    return env_d, eff_apex_d


def build_profile_pair_solids(
    plan: ImplantPlan,
    *,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    collar_height_mm: Optional[float] = None,
    apical_dome_height_mm: Optional[float] = None,
    solid_id: str = _CANDIDATE_SOLID_ID,
) -> Tuple[ImplantSolid, ...]:
    """Single-source piecewise ``ImplantSolid`` builder (collar + offset body + apical dome + short-segment enclosure).

    Shared across BOTH ``ivn.planner`` and ``ivn.safety_link`` (AUDIT_V2174R P0-1) so wider apical domes,
    flared/straight/narrow collars, and short segments produce identical GJK/EPA pair distances and overlaps.
    """
    plan_body_d = float(plan.diameter_mm)
    plan_len = float(plan.length_mm)
    eff_collar = 0.0 if collar_height_mm is None else float(collar_height_mm)
    eff_dome = 0.0 if apical_dome_height_mm is None else float(apical_dome_height_mm)
    eff_plat = plan_body_d if platform_diameter_mm is None else float(platform_diameter_mm)
    eff_apex = plan_body_d if apex_diameter_mm is None else float(apex_diameter_mm)
    segs = implant_profile_solid_segments(
        diameter_mm=plan_body_d,
        length_mm=plan_len,
        apex_diameter_mm=eff_apex,
        platform_diameter_mm=eff_plat,
        collar_height_mm=eff_collar,
        apical_dome_height_mm=eff_dome,
        allow_wider_apex=True,
        min_segment_length_mm=_SOLID_MIN_LEN_MM,
        safe_segment_length_mm=_SAFE_SOLID_MIN_LEN_MM,
    )
    p = plan.platform_lps
    ax_arr = np.asarray(plan.axis_lps, dtype=np.float64)
    ax_norm = float(np.linalg.norm(ax_arr))
    ax_unit = ax_arr / ax_norm if ax_norm > 0.0 else ax_arr
    return tuple(
        ImplantSolid(
            solid_id,
            (
                float(p[0] + z0 * ax_unit[0]),
                float(p[1] + z0 * ax_unit[1]),
                float(p[2] + z0 * ax_unit[2]),
            ),
            plan.axis_lps,
            seg_len,
            d0,
            d1,
        )
        for z0, seg_len, d0, d1 in segs
    )


def _implant_of(
    plan: ImplantPlan,
    apex_diameter_mm: Optional[float],
) -> Implant:
    # Canal distance uses a cylindrical envelope for body + taper apex. Wider coronal collars
    # (platform_diameter_mm > diameter_mm with collar_height_mm > 0) are evaluated separately as
    # a coronal collar frustum on [0, collar_height_mm].
    dims = [float(plan.diameter_mm)]
    if apex_diameter_mm is not None:
        dims.append(float(apex_diameter_mm))
    return Implant(
        entry_lps=plan.platform_lps,
        apex_lps=plan.apex_lps,
        diameter_mm=float(max(dims)),
        catalog_ref=plan.catalog_ref,
    )


def drill_envelope_diameter_mm(
    plan: ImplantPlan,
    drill: DrillSafetyConfig,
    *,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
) -> float:
    """Đường kính bao mũi khoan (mm): tôn trọng ``drill_diameter_mm`` nếu có, mặc định lấy bao tối đa của implant."""
    if not isinstance(plan, ImplantPlan):
        raise SafetyLinkError("plan: cần ImplantPlan")
    if not isinstance(drill, DrillSafetyConfig):
        raise SafetyLinkError("drill: cần DrillSafetyConfig")
    # P2-2: Always validate apex_diameter_mm and platform_diameter_mm even when drill.drill_diameter_mm is set.
    plan_d = _finite(plan.diameter_mm, "plan.diameter_mm", positive=True)
    plan_ap_raw = getattr(plan, "apex_diameter_mm", None)
    plan_ap_d: Optional[float] = (
        _finite(plan_ap_raw, "plan.apex_diameter_mm", positive=True)
        if plan_ap_raw is not None
        else None
    )
    plan_plat_raw = getattr(plan, "platform_diameter_mm", None)
    plan_plat_d: Optional[float] = (
        _finite(plan_plat_raw, "plan.platform_diameter_mm", positive=True)
        if plan_plat_raw is not None
        else None
    )
    ap_d: Optional[float] = (
        _finite(apex_diameter_mm, "apex_diameter_mm", positive=True)
        if apex_diameter_mm is not None
        else plan_ap_d
    )
    if apex_diameter_mm is not None and plan_ap_d is not None and not math.isclose(ap_d, plan_ap_d, rel_tol=1e-9, abs_tol=1e-9):  # type: ignore[arg-type]
        raise SafetyLinkError("apex_diameter_mm không khớp plan.apex_diameter_mm")
    plat_d: Optional[float] = (
        _finite(platform_diameter_mm, "platform_diameter_mm", positive=True)
        if platform_diameter_mm is not None
        else plan_plat_d
    )
    if platform_diameter_mm is not None and plan_plat_d is not None and not math.isclose(plat_d, plan_plat_d, rel_tol=1e-9, abs_tol=1e-9):  # type: ignore[arg-type]
        raise SafetyLinkError("platform_diameter_mm không khớp plan.platform_diameter_mm")
    if drill.drill_diameter_mm is not None:
        return float(drill.drill_diameter_mm)
    dims = [plan_d]
    if ap_d is not None:
        dims.append(ap_d)
    if plat_d is not None:
        dims.append(plat_d)
    return float(max(dims))


def resolve_drill_envelope_mm(
    plan: ImplantPlan,
    drill: DrillSafetyConfig,
    *,
    config: Optional[SafetyLinkConfig] = None,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    collar_height_mm: Optional[float] = None,
    apical_dome_height_mm: Optional[float] = None,
) -> Tuple[Optional[float], float, str]:
    """Single source of truth resolving ``(extent_mm, envelope_diameter_mm, reason)`` for ROI, FOV, path & mask."""
    _, _, eff_apex_d, _, eff_plat_d, _, _, _, _ = _resolve_catalog_and_apex(
        plan,
        config,
        apex_diameter_mm=apex_diameter_mm,
        platform_diameter_mm=platform_diameter_mm,
        collar_height_mm=collar_height_mm,
        apical_dome_height_mm=apical_dome_height_mm,
        require_kit_review=False,
    )
    diam = drill_envelope_diameter_mm(
        plan,
        drill,
        apex_diameter_mm=eff_apex_d,
        platform_diameter_mm=eff_plat_d,
    )
    extent, reason = drill_tip_extent_mm(plan, drill)
    return extent, diam, reason


def drill_tip_extent_mm(plan: ImplantPlan, drill: DrillSafetyConfig) -> Tuple[Optional[float], str]:
    """Quãng mũi khoan nhô qua platform dọc trục (mm) khi khoan hết cỡ, hoặc ``(None, lý do)``.

    Dùng ``ivn.guide.drill_depth_mm``: có danh sách mũi và chọn được -> độ dài mũi ĐÃ CHỌN (khoan
    tới chốt chặn thì chóp mũi sâu tới đó, kể cả phần dư ``spare``); không có danh sách -> độ sâu
    danh định (gồm tip). ``no_fit`` (không mũi nào đủ dài) -> ``None`` + lý do, không đoán.
    """
    try:
        dd = drill_depth_mm(plan, drill.sleeve, drill.kit)
    except GuideError as exc:
        raise SafetyLinkError("drill_depth_mm: %s" % exc) from exc
    if dd.status == "no_fit":
        return None, str(dd.reason)
    depth_from_reference = dd.selected_drill_length_mm if dd.status == "selected" else dd.total_mm
    extent = float(depth_from_reference) - dd.reference_to_platform_mm
    if not math.isfinite(extent) or extent <= 0.0:
        return None, "độ nhô mũi khoan qua platform không dương (%r)" % extent
    return extent, ""


def measure_safety(
    plan: ImplantPlan,
    config: SafetyLinkConfig,
    *,
    error_budget_mm: float,
    mask_canal_mm: Optional[float] = None,
    mask_canal_effective_mm: Optional[float] = None,
    mask_canal_collision: Optional[bool] = None,
    mask_canal_supplied: bool = False,
    drill_mask_canal_mm: Optional[float] = None,
    drill_mask_canal_effective_mm: Optional[float] = None,
    drill_mask_canal_collision: Optional[bool] = None,
    drill_mask_canal_supplied: bool = False,
    drill_mask_envelope_diameter_mm: Optional[float] = None,
    body_in_fov: bool = True,
    drill_in_fov: bool = True,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    collar_height_mm: Optional[float] = None,
    apical_dome_height_mm: Optional[float] = None,
) -> SafetyMetrics:
    """Đo mọi metric an toàn đã bật cho một ``ImplantPlan``.

    ``mask_canal_effective_mm`` / ``mask_canal_supplied``: giá trị ``clearance_canal_effective_mm``
    từ mask (K7) của đường cũ (kèm ``mask_canal_mm`` / ``mask_canal_collision`` tùy chọn để kiểm chéo
    & chặn làm tròn). ``drill_mask_canal_*`` / ``drill_mask_canal_supplied``: số đo mũi khoan
    kéo dài tới đầu mũi so với mask ống thần kinh (P0-03). ``drill_in_fov``: cờ chứa mũi khoan trong
    FOV volume (``False`` -> toàn bộ metric mũi khoan & tổng hợp trả ``None``, P1-1).
    ``clearance_canal_min_effective_mm`` = min của mọi nguồn khoảng cách ống ĐÃ ĐƯỢC CẤP (thân-mask,
    thân-path, mũi-mask, mũi-path); nguồn đã cấp mà không đo được -> giá trị tương ứng và tổng hợp
    là ``None`` (fail closed, không lờ nguồn hỏng). Mọi giá trị ``*_effective_mm`` đã trừ ``error_budget_mm``.
    """
    if not isinstance(plan, ImplantPlan):
        raise SafetyLinkError("plan: cần ImplantPlan")
    if not isinstance(config, SafetyLinkConfig):
        raise SafetyLinkError("config: cần SafetyLinkConfig")
    if not isinstance(mask_canal_supplied, bool):
        raise SafetyLinkError("mask_canal_supplied: cần bool")
    if not isinstance(drill_mask_canal_supplied, bool):
        raise SafetyLinkError("drill_mask_canal_supplied: cần bool")
    if not isinstance(body_in_fov, bool):
        raise SafetyLinkError("body_in_fov: cần bool")
    if not isinstance(drill_in_fov, bool):
        raise SafetyLinkError("drill_in_fov: cần bool")
    (
        item,
        explicit_apex_d,
        eff_apex_d,
        explicit_plat_d,
        eff_plat_d,
        explicit_collar_h,
        eff_collar_h,
        _explicit_dome_h,
        eff_dome_h,
    ) = _resolve_catalog_and_apex(
        plan,
        config,
        apex_diameter_mm=apex_diameter_mm,
        platform_diameter_mm=platform_diameter_mm,
        collar_height_mm=collar_height_mm,
        apical_dome_height_mm=apical_dome_height_mm,
        require_kit_review=True,
    )
    plan_body_d = float(plan.diameter_mm)
    plan_len = float(plan.length_mm)
    mask_any_arg = any(
        x is not None for x in (mask_canal_mm, mask_canal_effective_mm, mask_canal_collision)
    )
    dm_any_arg = any(
        x is not None for x in (drill_mask_canal_mm, drill_mask_canal_effective_mm, drill_mask_canal_collision)
    )
    has_external_canal_mask = mask_canal_supplied or mask_any_arg or drill_mask_canal_supplied or dm_any_arg
    # P2-1 / Astra P0-01 / P1-2: Reject wider-apex or wider-collar CatalogReview when caller measured an
    # external canal mask without passing matching dimensions (prevents duck-typed items from leaking
    # narrower body mask clearances).
    if item is not None and has_external_canal_mask:
        assert eff_apex_d is not None
        if explicit_apex_d is None and eff_apex_d > plan_body_d:
            raise SafetyLinkError(
                "thiếu apex_diameter_mm khớp catalog_review cho implant có chóp rộng hơn đường kính thân khi đo mask"
            )
        if eff_plat_d is not None and eff_plat_d > plan_body_d:
            if explicit_plat_d is None:
                raise SafetyLinkError(
                    "thiếu platform_diameter_mm khớp catalog_review cho implant có cổ rộng hơn đường kính thân khi đo mask"
                )
            if eff_collar_h is not None and eff_collar_h > 0.0 and explicit_collar_h is None:
                raise SafetyLinkError(
                    "thiếu collar_height_mm khớp catalog_review cho implant có cổ rộng hơn đường kính thân khi đo mask"
                )
    budget = _finite(error_budget_mm, "error_budget_mm", non_negative=True)

    # Validate external body-mask & drill-mask kwargs upfront (covers P2-3 contradictions & P3-1 broken continuity).
    m_raw: Optional[float] = None
    m_eff: Optional[float] = None
    m_col: Optional[bool] = None
    if mask_canal_mm is not None:
        fv = _as_float(mask_canal_mm, "mask_canal_mm")
        m_raw = fv if math.isfinite(fv) else None
    if mask_canal_effective_mm is not None:
        fe = _as_float(mask_canal_effective_mm, "mask_canal_effective_mm")
        m_eff = fe if math.isfinite(fe) else None
    if mask_canal_collision is not None:
        if not isinstance(mask_canal_collision, _BOOL_TYPES):
            raise SafetyLinkError(
                "mask_canal_collision: cần bool hoặc None, nhận %r" % (mask_canal_collision,)
            )
        m_col = bool(mask_canal_collision)
    if not mask_canal_supplied and mask_any_arg:
        raise SafetyLinkError(
            "mask_canal_supplied=False mâu thuẫn với tham số mask_canal_* đã truyền"
        )
    if m_raw is not None and m_raw < 0.0:
        raise SafetyLinkError("mask_canal_mm không được âm (K7 mask clearance >= 0), nhận %r" % (m_raw,))
    if m_raw is not None and m_eff is not None:
        if m_eff > m_raw - budget + 1e-3 + 1e-9:
            raise SafetyLinkError(
                "mask_canal_effective_mm (%r) vượt quá mask_canal_mm - error_budget_mm (%r)"
                % (m_eff, m_raw - budget)
            )
    if m_col is True:
        if m_raw is not None and m_raw > 0.0:
            raise SafetyLinkError(
                "mask_canal_collision=True mâu thuẫn với mask_canal_mm=%r > 0" % (m_raw,)
            )
        if m_eff is not None and (m_eff > 0.0 or m_eff > -budget + 1e-3 + 1e-9):
            raise SafetyLinkError(
                "mask_canal_effective_mm (%r) mâu thuẫn với mask_canal_collision=True (vượt -error_budget_mm=%r)"
                % (m_eff, -budget)
            )

    mval: Optional[float] = None
    if mask_canal_supplied:
        if (mask_canal_mm is not None and m_raw is None) or m_eff is None:
            mval = None
        elif m_raw is not None:
            mval = _cap_effective_mm(m_raw, m_eff, budget)
        elif m_col is True:
            mval = _cap_effective_mm(0.0, m_eff, budget)
        else:
            mval = m_eff

    dm_val: Optional[float] = None
    dm_eff: Optional[float] = None
    dm_col: Optional[bool] = None
    if drill_mask_canal_mm is not None:
        fv = _as_float(drill_mask_canal_mm, "drill_mask_canal_mm")
        dm_val = fv if math.isfinite(fv) else None
    if drill_mask_canal_effective_mm is not None:
        fe = _as_float(drill_mask_canal_effective_mm, "drill_mask_canal_effective_mm")
        dm_eff = fe if math.isfinite(fe) else None
    if drill_mask_canal_collision is not None:
        if not isinstance(drill_mask_canal_collision, _BOOL_TYPES):
            raise SafetyLinkError(
                "drill_mask_canal_collision: cần bool hoặc None, nhận %r"
                % (drill_mask_canal_collision,)
            )
        dm_col = bool(drill_mask_canal_collision)
    if dm_val is not None and dm_val < 0.0:
        raise SafetyLinkError(
            "drill_mask_canal_mm không được âm (K7 mask clearance >= 0), nhận %r"
            % (dm_val,)
        )
    if dm_val is not None and dm_eff is not None:
        if dm_eff > dm_val - budget + 1e-3 + 1e-9:
            raise SafetyLinkError(
                "drill_mask_canal_effective_mm (%r) vượt quá drill_mask_canal_mm - error_budget_mm (%r)"
                % (dm_eff, dm_val - budget)
            )
    if dm_col is True:
        if dm_val is not None and dm_val > 0.0:
            raise SafetyLinkError(
                "drill_mask_canal_collision=True mâu thuẫn với drill_mask_canal_mm=%r > 0"
                % (dm_val,)
            )
        if dm_eff is not None and (dm_eff > 0.0 or dm_eff > -budget + 1e-3 + 1e-9):
            raise SafetyLinkError(
                "drill_mask_canal_effective_mm (%r) mâu thuẫn với drill_mask_canal_collision=True "
                "(vượt -error_budget_mm=%r)" % (dm_eff, -budget)
            )
    if not mask_canal_supplied and not drill_mask_canal_supplied and dm_any_arg:
        raise SafetyLinkError(
            "drill_mask_canal_supplied=False mâu thuẫn với tham số drill_mask_canal_* đã truyền"
        )
    drill_configured = config.canal is not None and config.canal.drill is not None
    if not drill_configured and (
        drill_mask_canal_supplied or dm_any_arg or drill_mask_envelope_diameter_mm is not None
    ):
        raise SafetyLinkError(
            "tham số drill_mask_canal_* không hợp lệ khi cấu hình không bật mũi khoan (canal.drill=None)"
        )
    if drill_mask_envelope_diameter_mm is not None:
        supplied_drill_env_d = _finite(
            drill_mask_envelope_diameter_mm, "drill_mask_envelope_diameter_mm", positive=True
        )
        assert config.canal is not None and config.canal.drill is not None
        expected_drill_env_d = drill_envelope_diameter_mm(
            plan,
            config.canal.drill,
            apex_diameter_mm=eff_apex_d,
            platform_diameter_mm=eff_plat_d,
        )
        if not math.isclose(supplied_drill_env_d, expected_drill_env_d, rel_tol=1e-9, abs_tol=1e-9):
            raise SafetyLinkError(
                "drill_mask_envelope_diameter_mm (%r) không khớp đường kính bao mũi khoan đã đối chiếu (%r)"
                % (supplied_drill_env_d, expected_drill_env_d)
            )
    elif drill_configured and drill_mask_canal_supplied and dm_any_arg:
        assert config.canal is not None and config.canal.drill is not None
        expected_drill_env_d = drill_envelope_diameter_mm(
            plan,
            config.canal.drill,
            apex_diameter_mm=eff_apex_d,
            platform_diameter_mm=eff_plat_d,
        )
        # AUDIT_V2174R2 P2-1: Always require explicit drill_mask_envelope_diameter_mm provenance
        # whenever accepting external drill-mask results (no exemption for default == body diameter).
        raise SafetyLinkError(
            "thiếu drill_mask_envelope_diameter_mm khớp đường kính bao mũi khoan đã đối chiếu (%r)"
            % (expected_drill_env_d,)
        )

    body_env_d = max(plan_body_d, float(eff_apex_d)) if eff_apex_d is not None else plan_body_d
    has_collar = eff_collar_h is not None and eff_collar_h > 0.0
    has_wider_collar = has_collar and eff_plat_d is not None and eff_plat_d > body_env_d
    out: Dict[str, Any] = {}
    why: Dict[str, str] = {}

    canal = config.canal
    dm_required = bool(
        canal is not None
        and canal.drill is not None
        and (mask_canal_supplied or drill_mask_canal_supplied or dm_any_arg)
    )

    if canal is not None and canal.canal_continuity is not None:
        try:
            canal.canal_continuity.require_continuous()
        except GeometryError as exc:
            # Không cho đường nội suy hay số đo mask hữu hạn che lấp đoạn đứt.
            for k in CANAL_PATH_METRICS + COMBINED_METRICS + (DRILL_METRICS if canal.drill else ()):
                out[k] = None
                why[k] = str(exc)
            canal = None  # vẫn đo cặp implant độc lập

    if canal is not None:
        path = canal.path
        eff_sources: list = []
        if mask_canal_supplied:
            # None hoặc không hữu hạn (NaN/±inf) = "mask không đo được" (khớp _clean_float của adapter)
            # -> tổng hợp là None. bool/chuỗi/kiểu lạ -> raise (lỗi lập trình, không đoán).
            eff_sources.append(mval)

        # 1. thân implant (+ cổ mở rộng nếu có) ↔ đường ống (cận dưới bảo thủ, KHÔNG dùng clearance_estimate_mm)
        if not body_in_fov:
            for k in CANAL_PATH_METRICS:
                out[k] = None
                why[k] = "thân implant nằm (một phần) ngoài FOV — không đo"
            eff_sources.append(None)
        else:
            try:
                implant = _implant_of(plan, eff_apex_d)
                res = implant_canal_clearance_from_implant(path, implant)
                path_clr = float(res.clearance_mm)
                path_col = bool(res.collides)
                if has_wider_collar:
                    assert eff_plat_d is not None and eff_collar_h is not None
                    collar_res = implant_canal_clearance_mm(
                        path,
                        platform_lps=plan.platform_lps,
                        axis=plan.axis_lps,
                        length_mm=eff_collar_h,
                        radius_mm=0.5 * eff_plat_d,
                        apex_radius_mm=0.5 * body_env_d,
                    )
                    path_clr = min(path_clr, float(collar_res.clearance_mm))
                    path_col = bool(path_col or collar_res.collides)
            except GeometryError as exc:
                for k in CANAL_PATH_METRICS:
                    out[k] = None
                    why[k] = "không đo được khoảng cách thân implant–ống: %s" % exc
                eff_sources.append(None)
            else:
                out["clearance_canal_path_mm"] = path_clr
                out["clearance_canal_path_effective_mm"] = path_clr - budget
                out["collision_canal_path"] = path_col
                eff_sources.append(out["clearance_canal_path_effective_mm"])

        # 2. mũi khoan tới đầu mũi (đường ống VÀ mask ống nếu đã cấp; phải nằm trọn trong FOV nếu đã kiểm)
        if canal.drill is not None:
            drill = canal.drill
            extent, reason = drill_tip_extent_mm(plan, drill)
            d_val: Optional[float] = None
            d_col: Optional[bool] = None
            d_reason = ""
            if extent is None:
                d_reason = reason
            elif not drill_in_fov:
                d_reason = "mũi khoan nằm (một phần) ngoài FOV — không đo"
            else:
                diameter = drill_envelope_diameter_mm(
                    plan, drill, apex_diameter_mm=eff_apex_d, platform_diameter_mm=eff_plat_d
                )
                try:
                    dres = implant_canal_clearance_mm(
                        path,
                        platform_lps=plan.platform_lps,
                        axis=plan.axis_lps,
                        length_mm=extent,
                        radius_mm=float(diameter) / 2.0,
                    )
                except GeometryError as exc:
                    d_reason = "không đo được khoảng cách mũi khoan–ống: %s" % exc
                else:
                    d_val, d_col = float(dres.clearance_mm), bool(dres.collides)

            if not drill_in_fov:
                out_d_val = None
                out_d_eff = None
                out_d_col = None
                fail_why = d_reason or "mũi khoan nằm (một phần) ngoài FOV — không đo"
                for k in DRILL_METRICS:
                    why[k] = fail_why
            elif dm_required:
                if mask_canal_supplied and not drill_mask_canal_supplied:
                    # P0-03 guard: canal mask was supplied with drill safety enabled, yet caller
                    # did not supply a drill-vs-mask check -> fail closed None (never trust path alone).
                    out_d_val = None
                    out_d_eff = None
                    out_d_col = None
                    fail_why = d_reason or (
                        "thiếu kiểm tra khoảng cách mũi khoan tới mask ống thần kinh "
                        "(mask_canal_supplied=True nhưng drill_mask_canal_supplied=False)"
                    )
                    for k in DRILL_METRICS:
                        why[k] = fail_why
                elif d_val is None or d_col is None or dm_val is None or dm_eff is None or dm_col is None:
                    out_d_val = None
                    out_d_eff = None
                    out_d_col = None
                    fail_why = d_reason or "không đo được khoảng cách mũi khoan tới mask ống thần kinh"
                    for k in DRILL_METRICS:
                        why[k] = fail_why
                else:
                    out_d_val = min(d_val, dm_val)
                    out_d_eff = min(
                        d_val - budget,
                        _cap_effective_mm(0.0 if dm_col else dm_val, dm_eff, budget),
                    )
                    out_d_col = bool(d_col or dm_col)
            else:
                out_d_val = d_val
                out_d_eff = None if d_val is None else d_val - budget
                out_d_col = d_col
                if out_d_val is None:
                    for k in DRILL_METRICS:
                        why[k] = d_reason

            out["clearance_drill_canal_mm"] = out_d_val
            out["clearance_drill_canal_effective_mm"] = out_d_eff
            out["collision_drill_canal"] = out_d_col
            eff_sources.append(out_d_eff)

        if any(s is None for s in eff_sources):
            out["clearance_canal_min_effective_mm"] = None
            why["clearance_canal_min_effective_mm"] = "có nguồn khoảng cách ống đã cấp nhưng không đo được"
        else:
            out["clearance_canal_min_effective_mm"] = min(eff_sources)

    if config.pairs is not None:
        pc = config.pairs
        try:
            cand_solids: Tuple[ImplantSolid, ...] = build_profile_pair_solids(
                plan,
                apex_diameter_mm=eff_apex_d,
                platform_diameter_mm=eff_plat_d,
                collar_height_mm=eff_collar_h,
                apical_dome_height_mm=eff_dome_h,
                solid_id=_CANDIDATE_SOLID_ID,
            )

            per_other_dist: list = []
            per_other_ang: list = []
            per_other_overlap: list = []
            total_violations = 0
            for other in pc.others:
                sub_results = [
                    check_implant_pairs(
                        [cs, other],
                        min_surface_distance_mm=pc.min_surface_distance_mm,
                        max_axis_angle_deg=pc.max_axis_angle_deg,
                        undirected_axes=pc.undirected_axes,
                    )[0]
                    for cs in cand_solids
                ]
                per_other_dist.append(float(min(r.surface_distance_mm for r in sub_results)))
                per_other_ang.append(float(max(r.axis_angle_deg for r in sub_results)))
                per_other_overlap.append(bool(any(r.overlap for r in sub_results)))
                union_viols = set()
                for r in sub_results:
                    union_viols.update(r.violations)
                total_violations += len(union_viols)
        except (MultiImplantError, CatalogSelectError) as exc:
            for k in PAIR_METRICS:
                out[k] = None
                why[k] = "không kiểm được cặp implant: %s" % exc
        else:
            out["pair_min_surface_distance_mm"] = float(min(per_other_dist))
            out["pair_max_axis_angle_deg"] = float(max(per_other_ang))
            out["pair_violation_count"] = int(total_violations)
            out["pair_overlap"] = bool(any(per_other_overlap))
    return SafetyMetrics(out, why)


# ---------------------------------------------------------------------------
# Ràng buộc: ngưỡng do người dùng cấp, thiếu -> raise
# ---------------------------------------------------------------------------
def _enforces_finite_lower_bound(constraint: Any) -> bool:
    op = getattr(constraint, "op", None)
    if op not in (">=", ">"):
        return False
    val = getattr(constraint, "value", None)
    if isinstance(val, _BOOL_TYPES) or not isinstance(val, _REAL):
        return False
    try:
        fv = float(val)
    except OverflowError:
        return False
    return math.isfinite(fv)


def _enforces_zero_pair_violations(constraint: Any) -> bool:
    op = getattr(constraint, "op", None)
    val = getattr(constraint, "value", None)
    if isinstance(val, _BOOL_TYPES) or not isinstance(val, _REAL):
        return False
    try:
        fv = float(val)
    except OverflowError:
        return False
    if not math.isfinite(fv):
        return False
    if op == "==":
        return fv == 0.0
    if op == "<=":
        return 0.0 <= fv < 1.0
    if op == "<":
        return 0.0 < fv <= 1.0
    return False


def require_constraints_for(metric_names: Iterable[str], constraints: Sequence[Any]) -> None:
    """Raise ``SafetyLinkError`` nếu bất kỳ metric an toàn bắt buộc nào thiếu ngưỡng hợp lệ.

    Dùng khi đã bật khoảng cách ống / mũi khoan / cặp implant: một số đo không có ràng buộc đúng
    ngữ nghĩa an toàn (cận dưới hữu hạn ``>=``/``>`` cho ``clearance_*``; cưỡng chế 0 vi phạm
    ``== 0`` / ``<= 0`` / ``< 1`` cho ``pair_violation_count``) thì không được coi là kiểm tra an toàn.
    Các ràng buộc bổ sung khác có thể cùng tồn tại miễn có ít nhất một ràng buộc hiệu lực.
    """
    by_metric: Dict[str, list] = {}
    for c in constraints:
        m = getattr(c, "metric", None)
        if isinstance(m, str):
            by_metric.setdefault(m, []).append(c)
    required = [
        n for n in metric_names
        if n.startswith("clearance_") or n == "pair_violation_count"
    ]
    missing_or_invalid: list = []
    for n in required:
        rules = by_metric.get(n, ())
        if n.startswith("clearance_"):
            if not any(_enforces_finite_lower_bound(c) for c in rules):
                missing_or_invalid.append(n)
        elif n == "pair_violation_count":
            if not any(_enforces_zero_pair_violations(c) for c in rules):
                missing_or_invalid.append(n)
    if missing_or_invalid:
        raise SafetyLinkError(
            "thiếu hoặc sai ngữ nghĩa Constraint an toàn cho metric đã bật "
            "(cần >=/> hữu hạn cho clearance_* và ==0/<=0/<1 cho pair_violation_count): %s"
            % ", ".join(sorted(missing_or_invalid))
        )


__all__ = [
    "OPTIONAL_SAFETY_METRIC_NAMES",
    "CANAL_PATH_METRICS",
    "DRILL_METRICS",
    "COMBINED_METRICS",
    "PAIR_METRICS",
    "SafetyLinkError",
    "DrillSafetyConfig",
    "CanalSafetyConfig",
    "PairSafetyConfig",
    "SafetyLinkConfig",
    "SafetyMetrics",
    "build_profile_pair_solids",
    "drill_envelope_diameter_mm",
    "drill_tip_extent_mm",
    "measure_safety",
    "require_constraints_for",
    "resolve_drill_envelope_mm",
    "resolve_envelope_diameter_mm",
]
