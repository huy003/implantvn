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
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from ivn.catalog import CatalogError, CatalogReview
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
        cls, path: CanalPath, mask: LabelMap, arch: ArchCurve, *,
        site_s_mm: float, window_mm: float, max_gap_mm: float, drill: Optional[DrillSafetyConfig] = None,
    ) -> CanalSafetyConfig:
        """Lấy mẫu mask gốc một lần cho các phương án cùng vị trí, kể cả khi path đã làm trơn."""
        continuity = canal_continuity_from_mask(
            mask, arch, site_s_mm=site_s_mm, window_mm=window_mm, max_gap_mm=max_gap_mm,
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


def _resolve_catalog_and_apex(
    plan: ImplantPlan,
    config: Optional[SafetyLinkConfig],
    *,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
    require_kit_review: bool = True,
) -> Tuple[Any, Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Validate & reconcile optional ``apex_diameter_mm`` / coronal ``platform_diameter_mm`` against ``config.catalog_review``.

    Returns ``(reviewed_item, explicit_apex_d, effective_apex_d, explicit_platform_d, effective_platform_d)``.
    """
    if not isinstance(plan, ImplantPlan):
        raise SafetyLinkError("plan: cần ImplantPlan")
    if config is not None and not isinstance(config, SafetyLinkConfig):
        raise SafetyLinkError("config: cần SafetyLinkConfig hoặc None")
    explicit_apex_d: Optional[float] = None
    if apex_diameter_mm is not None:
        explicit_apex_d = _finite(apex_diameter_mm, "apex_diameter_mm", positive=True)
    explicit_plat_d: Optional[float] = None
    if platform_diameter_mm is not None:
        explicit_plat_d = _finite(platform_diameter_mm, "platform_diameter_mm", positive=True)
    item = None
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
            try:
                if config.canal is not None and config.canal.drill is not None:
                    drill = config.canal.drill
                    item = check_catalog_drill(config.catalog_review, plan, drill.sleeve, drill.kit)
                else:
                    item = config.catalog_review.implant_for(plan)
            except (CatalogError, GuideError) as exc:
                raise SafetyLinkError(str(exc)) from exc
    if item is not None and explicit_apex_d is not None:
        if not math.isclose(float(item.apex_diameter_mm), explicit_apex_d, rel_tol=1e-9, abs_tol=1e-9):
            raise SafetyLinkError("apex_diameter_mm không khớp catalog_review")
    item_plat_raw = getattr(item, "platform_diameter_mm", None) if item is not None else None
    item_plat_d: Optional[float] = (
        _finite(item_plat_raw, "catalog_review.platform_diameter_mm", positive=True)
        if item_plat_raw is not None
        else None
    )
    if item_plat_d is not None and explicit_plat_d is not None:
        if not math.isclose(item_plat_d, explicit_plat_d, rel_tol=1e-9, abs_tol=1e-9):
            raise SafetyLinkError("platform_diameter_mm không khớp catalog_review")
    eff_apex_d: Optional[float] = float(item.apex_diameter_mm) if item is not None else explicit_apex_d
    eff_plat_d: Optional[float] = item_plat_d if item_plat_d is not None else explicit_plat_d
    return item, explicit_apex_d, eff_apex_d, explicit_plat_d, eff_plat_d


def _resolve_envelope_dims(
    plan: ImplantPlan,
    config: Optional[SafetyLinkConfig] = None,
    *,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
) -> Tuple[float, Optional[float], Optional[float]]:
    """Return ``(envelope_diameter_mm, effective_apex_diameter_mm, effective_platform_diameter_mm)``."""
    _, _, eff_apex_d, _, eff_plat_d = _resolve_catalog_and_apex(
        plan,
        config,
        apex_diameter_mm=apex_diameter_mm,
        platform_diameter_mm=platform_diameter_mm,
        require_kit_review=False,
    )
    dims = [float(plan.diameter_mm)]
    if eff_apex_d is not None:
        dims.append(float(eff_apex_d))
    if eff_plat_d is not None:
        dims.append(float(eff_plat_d))
    return float(max(dims)), eff_apex_d, eff_plat_d


def resolve_envelope_diameter_mm(
    plan: ImplantPlan,
    config: Optional[SafetyLinkConfig] = None,
    *,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
) -> Tuple[float, Optional[float]]:
    """Đường kính bao bảo thủ (mm) và ``apex_diameter_mm`` đã đối chiếu cho một ``ImplantPlan``.

    Thống nhất một nguồn sự thật giữa ``ivn.decision.adapter`` và ``ivn.safety_link`` (P0-02 / P2-1):
    khi ``config.catalog_review`` hoặc ``apex_diameter_mm`` / ``platform_diameter_mm`` chỉ định
    chóp hoặc cổ rộng hơn đường kính thân (vd. ``3 -> 6 mm`` hoặc cổ ``8 mm``), trả về đường kính
    bao tối đa để bao toàn bộ thân + chóp + cổ.
    """
    env_d, eff_apex_d, _ = _resolve_envelope_dims(
        plan,
        config,
        apex_diameter_mm=apex_diameter_mm,
        platform_diameter_mm=platform_diameter_mm,
    )
    return env_d, eff_apex_d


def _implant_of(
    plan: ImplantPlan,
    apex_diameter_mm: Optional[float],
    platform_diameter_mm: Optional[float] = None,
) -> Implant:
    # Canal distance uses a cylindrical envelope. Enclose body, taper apex, and coronal collar.
    dims = [float(plan.diameter_mm)]
    if apex_diameter_mm is not None:
        dims.append(float(apex_diameter_mm))
    if platform_diameter_mm is not None:
        dims.append(float(platform_diameter_mm))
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
    if drill.drill_diameter_mm is not None:
        return float(drill.drill_diameter_mm)
    dims = [float(plan.diameter_mm)]
    if apex_diameter_mm is not None:
        dims.append(_finite(apex_diameter_mm, "apex_diameter_mm", positive=True))
    if platform_diameter_mm is not None:
        dims.append(_finite(platform_diameter_mm, "platform_diameter_mm", positive=True))
    return float(max(dims))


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
    mask_canal_effective_mm: Optional[float] = None,
    mask_canal_supplied: bool = False,
    drill_mask_canal_mm: Optional[float] = None,
    drill_mask_canal_effective_mm: Optional[float] = None,
    drill_mask_canal_collision: Optional[bool] = None,
    drill_mask_canal_supplied: bool = False,
    apex_diameter_mm: Optional[float] = None,
    platform_diameter_mm: Optional[float] = None,
) -> SafetyMetrics:
    """Đo mọi metric an toàn đã bật cho một ``ImplantPlan``.

    ``mask_canal_effective_mm`` / ``mask_canal_supplied``: giá trị ``clearance_canal_effective_mm``
    từ mask (K7) của đường cũ. ``drill_mask_canal_*`` / ``drill_mask_canal_supplied``: số đo mũi khoan
    kéo dài tới đầu mũi so với mask ống thần kinh (P0-03). ``clearance_canal_min_effective_mm`` = min
    của mọi nguồn khoảng cách ống ĐÃ ĐƯỢC CẤP (thân-mask, thân-path, mũi-mask, mũi-path); nguồn đã cấp
    mà không đo được -> giá trị tương ứng và tổng hợp là ``None`` (fail closed, không lờ nguồn hỏng).
    Mọi giá trị ``*_effective_mm`` đã trừ ``error_budget_mm``.
    """
    if not isinstance(plan, ImplantPlan):
        raise SafetyLinkError("plan: cần ImplantPlan")
    if not isinstance(config, SafetyLinkConfig):
        raise SafetyLinkError("config: cần SafetyLinkConfig")
    if not isinstance(mask_canal_supplied, bool):
        raise SafetyLinkError("mask_canal_supplied: cần bool")
    if not isinstance(drill_mask_canal_supplied, bool):
        raise SafetyLinkError("drill_mask_canal_supplied: cần bool")
    item, explicit_apex_d, eff_apex_d, explicit_plat_d, eff_plat_d = _resolve_catalog_and_apex(
        plan,
        config,
        apex_diameter_mm=apex_diameter_mm,
        platform_diameter_mm=platform_diameter_mm,
        require_kit_review=True,
    )
    dm_any_arg = any(
        x is not None for x in (drill_mask_canal_mm, drill_mask_canal_effective_mm, drill_mask_canal_collision)
    )
    has_external_canal_mask = mask_canal_supplied or drill_mask_canal_supplied or dm_any_arg
    # P2-1 / Astra P0-01: Reject wider-apex or wider-collar CatalogReview when caller measured an
    # external canal mask without passing matching dimensions (prevents duck-typed items from leaking
    # narrower body mask clearances).
    if item is not None and has_external_canal_mask:
        if explicit_apex_d is None and float(item.apex_diameter_mm) > plan.diameter_mm + 1e-9:
            raise SafetyLinkError(
                "thiếu apex_diameter_mm khớp catalog_review cho implant có chóp rộng hơn đường kính thân khi đo mask"
            )
        if explicit_plat_d is None and eff_plat_d is not None and eff_plat_d > plan.diameter_mm + 1e-9:
            raise SafetyLinkError(
                "thiếu platform_diameter_mm khớp catalog_review cho implant có cổ rộng hơn đường kính thân khi đo mask"
            )
    budget = _finite(error_budget_mm, "error_budget_mm", non_negative=True)
    out: Dict[str, Any] = {}
    why: Dict[str, str] = {}

    canal = config.canal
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
            mval: Optional[float] = None
            if mask_canal_effective_mm is not None:
                fv = _as_float(mask_canal_effective_mm, "mask_canal_effective_mm")
                mval = fv if math.isfinite(fv) else None
            eff_sources.append(mval)

        # 1. thân implant ↔ đường ống (cận dưới bảo thủ, KHÔNG dùng clearance_estimate_mm)
        try:
            implant = _implant_of(plan, eff_apex_d, eff_plat_d)
            res = implant_canal_clearance_from_implant(path, implant)
        except GeometryError as exc:
            for k in CANAL_PATH_METRICS:
                out[k] = None
                why[k] = "không đo được khoảng cách thân implant–ống: %s" % exc
            eff_sources.append(None)
        else:
            out["clearance_canal_path_mm"] = float(res.clearance_mm)
            out["clearance_canal_path_effective_mm"] = float(res.clearance_mm) - budget
            out["collision_canal_path"] = bool(res.collides)
            eff_sources.append(out["clearance_canal_path_effective_mm"])

        # 2. mũi khoan tới đầu mũi (đường ống VÀ mask ống nếu đã cấp)
        if canal.drill is not None:
            drill = canal.drill
            extent, reason = drill_tip_extent_mm(plan, drill)
            d_val: Optional[float] = None
            d_col: Optional[bool] = None
            d_reason = ""
            if extent is None:
                d_reason = reason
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

            dm_required = mask_canal_supplied or drill_mask_canal_supplied or dm_any_arg
            if dm_required:
                dm_val: Optional[float] = None
                if drill_mask_canal_mm is not None:
                    fv = _as_float(drill_mask_canal_mm, "drill_mask_canal_mm")
                    dm_val = fv if math.isfinite(fv) else None
                dm_eff: Optional[float] = None
                if drill_mask_canal_effective_mm is not None:
                    fe = _as_float(drill_mask_canal_effective_mm, "drill_mask_canal_effective_mm")
                    dm_eff = fe if math.isfinite(fe) else None
                dm_col: Optional[bool] = None
                if drill_mask_canal_collision is not None:
                    if not isinstance(drill_mask_canal_collision, _BOOL_TYPES):
                        raise SafetyLinkError(
                            "drill_mask_canal_collision: cần bool hoặc None, nhận %r"
                            % (drill_mask_canal_collision,)
                        )
                    dm_col = bool(drill_mask_canal_collision)

                # P2-2 / Astra P2-14: Reject inflated effective clearance and contradictory collision flags.
                if dm_val is not None and dm_eff is not None:
                    if dm_eff > dm_val - budget + 1e-3 + 1e-9:
                        raise SafetyLinkError(
                            "drill_mask_canal_effective_mm (%r) vượt quá drill_mask_canal_mm - error_budget_mm (%r)"
                            % (dm_eff, dm_val - budget)
                        )
                if dm_val is not None and dm_col is not None:
                    if dm_val <= 0.0 and not dm_col:
                        raise SafetyLinkError(
                            "drill_mask_canal_collision=False mâu thuẫn với drill_mask_canal_mm=%r <= 0"
                            % (dm_val,)
                        )
                    if dm_col and dm_val > 0.0:
                        raise SafetyLinkError(
                            "drill_mask_canal_collision=True mâu thuẫn với drill_mask_canal_mm=%r > 0"
                            % (dm_val,)
                        )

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
                    out_d_eff = min(d_val - budget, dm_eff, dm_val - budget)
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
            if eff_plat_d is not None and eff_plat_d > plan.diameter_mm + 1e-9:
                cand = ImplantSolid(
                    _CANDIDATE_SOLID_ID,
                    plan.platform_lps,
                    plan.axis_lps,
                    plan.length_mm,
                    max(plan.diameter_mm, eff_plat_d),
                    eff_apex_d if eff_apex_d is not None else plan.diameter_mm,
                )
            elif item is not None:
                cand = ImplantSolid.from_plan(plan, _CANDIDATE_SOLID_ID, catalog_item=item)
            elif eff_apex_d is not None:
                cand = ImplantSolid.from_plan(plan, _CANDIDATE_SOLID_ID, apex_diameter_mm=eff_apex_d)
            else:
                # Fresh planner candidates have only the cylindrical envelope.
                cand = ImplantSolid.cylinder(_CANDIDATE_SOLID_ID, plan.platform_lps, plan.axis_lps,
                                             plan.length_mm, plan.diameter_mm)
            results = [
                check_implant_pairs(
                    [cand, other],
                    min_surface_distance_mm=pc.min_surface_distance_mm,
                    max_axis_angle_deg=pc.max_axis_angle_deg,
                    undirected_axes=pc.undirected_axes,
                )[0]
                for other in pc.others
            ]
        except MultiImplantError as exc:
            for k in PAIR_METRICS:
                out[k] = None
                why[k] = "không kiểm được cặp implant: %s" % exc
        else:
            out["pair_min_surface_distance_mm"] = float(min(r.surface_distance_mm for r in results))
            out["pair_max_axis_angle_deg"] = float(max(r.axis_angle_deg for r in results))
            out["pair_violation_count"] = int(sum(len(r.violations) for r in results))
            out["pair_overlap"] = bool(any(r.overlap for r in results))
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
    "drill_envelope_diameter_mm",
    "drill_tip_extent_mm",
    "measure_safety",
    "require_constraints_for",
    "resolve_envelope_diameter_mm",
]
