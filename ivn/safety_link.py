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
from ivn.guide import DrillKitSpec, GuideError, SleeveSpec, check_catalog_guide, drill_depth_mm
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


def _finite(value: object, name: str, *, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, _REAL):
        raise SafetyLinkError("%s: cần số hữu hạn (không bool/None/chuỗi), nhận %r" % (name, value))
    v = float(value)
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


def _implant_of(plan: ImplantPlan, apex_diameter_mm: Optional[float]) -> Implant:
    # Canal distance uses a cylindrical envelope. Enclose both ends of a taper.
    return Implant(
        entry_lps=plan.platform_lps,
        apex_lps=plan.apex_lps,
        diameter_mm=max(plan.diameter_mm, apex_diameter_mm) if apex_diameter_mm is not None else plan.diameter_mm,
        catalog_ref=plan.catalog_ref,
    )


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
) -> SafetyMetrics:
    """Đo mọi metric an toàn đã bật cho một ``ImplantPlan``.

    ``mask_canal_effective_mm`` / ``mask_canal_supplied``: giá trị ``clearance_canal_effective_mm``
    từ mask (K7) của đường cũ. ``clearance_canal_min_effective_mm`` = min của mọi nguồn khoảng cách
    ống ĐÃ ĐƯỢC CẤP; nguồn đã cấp mà không đo được -> cả giá trị tổng hợp là ``None`` (fail closed,
    không lờ nguồn hỏng). Mọi giá trị ``*_effective_mm`` đã trừ ``error_budget_mm``.
    """
    if not isinstance(plan, ImplantPlan):
        raise SafetyLinkError("plan: cần ImplantPlan")
    if not isinstance(config, SafetyLinkConfig):
        raise SafetyLinkError("config: cần SafetyLinkConfig")
    item = None
    if (config.catalog_review is None and config.canal is not None and config.canal.drill is not None
            and config.canal.drill.kit.kit_ref is not None):
        raise SafetyLinkError("Thiếu đối chiếu catalog cho kit")
    if config.catalog_review is not None:
        try:
            item = config.catalog_review.implant_for(plan)
            if config.canal is not None and config.canal.drill is not None:
                drill = config.canal.drill
                check_catalog_guide(config.catalog_review, (plan,), (drill.sleeve,), drill.kit)
        except (CatalogError, GuideError) as exc:
            raise SafetyLinkError(str(exc)) from exc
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
                if isinstance(mask_canal_effective_mm, _BOOL_TYPES) or not isinstance(mask_canal_effective_mm, _REAL):
                    raise SafetyLinkError(
                        "mask_canal_effective_mm: cần số thực hoặc None, nhận %r" % (mask_canal_effective_mm,)
                    )
                fv = float(mask_canal_effective_mm)
                mval = fv if math.isfinite(fv) else None
            eff_sources.append(mval)

        # 1. thân implant ↔ đường ống (cận dưới bảo thủ, KHÔNG dùng clearance_estimate_mm)
        try:
            implant = _implant_of(plan, item.apex_diameter_mm if item is not None else None)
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

        # 2. mũi khoan tới đầu mũi
        if canal.drill is not None:
            drill = canal.drill
            extent, reason = drill_tip_extent_mm(plan, drill)
            d_val: Optional[float] = None
            d_col: Optional[bool] = None
            if extent is None:
                why["clearance_drill_canal_mm"] = reason
            else:
                diameter = plan.diameter_mm if drill.drill_diameter_mm is None else drill.drill_diameter_mm
                try:
                    dres = implant_canal_clearance_mm(
                        path,
                        platform_lps=plan.platform_lps,
                        axis=plan.axis_lps,
                        length_mm=extent,
                        radius_mm=float(diameter) / 2.0,
                    )
                except GeometryError as exc:
                    why["clearance_drill_canal_mm"] = "không đo được khoảng cách mũi khoan–ống: %s" % exc
                else:
                    d_val, d_col = float(dres.clearance_mm), bool(dres.collides)
            out["clearance_drill_canal_mm"] = d_val
            out["clearance_drill_canal_effective_mm"] = None if d_val is None else d_val - budget
            out["collision_drill_canal"] = d_col
            if d_val is None:
                why["clearance_drill_canal_effective_mm"] = why["clearance_drill_canal_mm"]
                why["collision_drill_canal"] = why["clearance_drill_canal_mm"]
            eff_sources.append(out["clearance_drill_canal_effective_mm"])

        if any(s is None for s in eff_sources):
            out["clearance_canal_min_effective_mm"] = None
            why["clearance_canal_min_effective_mm"] = "có nguồn khoảng cách ống đã cấp nhưng không đo được"
        else:
            out["clearance_canal_min_effective_mm"] = min(eff_sources)

    if config.pairs is not None:
        pc = config.pairs
        try:
            if item is not None:
                cand = ImplantSolid.from_plan(plan, _CANDIDATE_SOLID_ID, catalog_item=item)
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
def require_constraints_for(metric_names: Iterable[str], constraints: Sequence[Any]) -> None:
    """Raise ``SafetyLinkError`` nếu bất kỳ metric nào trong ``metric_names`` không có ``Constraint``.

    Dùng khi đã bật khoảng cách ống / mũi khoan: một số đo không có ngưỡng của người dùng thì
    không được coi là một kiểm tra an toàn. Chỉ xét metric khoảng cách (``clearance_*``) và cờ
    cặp (``pair_violation_count``); ``collision_*``/``pair_overlap`` là cờ phụ.
    """
    have = {getattr(c, "metric", None) for c in constraints}
    required = [
        n for n in metric_names
        if n.startswith("clearance_") or n == "pair_violation_count"
    ]
    missing = sorted(n for n in required if n not in have)
    if missing:
        raise SafetyLinkError(
            "thiếu Constraint (ngưỡng do người dùng cấp) cho metric đã bật: %s" % ", ".join(missing)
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
    "drill_tip_extent_mm",
    "measure_safety",
    "require_constraints_for",
]
