"""Hình học sleeve (ống dẫn) máng hướng dẫn phẫu thuật + giao thức độ sâu khoan (WP K3).

NGHIÊN CỨU, KHÔNG DÙNG LÀM MÁNG PHẪU THUẬT. Không có kích thước kit mặc định:
mọi kích thước sleeve/kit là tham số bắt buộc, đọc từ tài liệu hãng/config có người duyệt.
Fail closed: input lỗi -> :class:`GuideError`; không tính được -> None kèm lý do.

Quy ước (tọa độ CBCT_LPS, mm; không đổi frame ở đây):
- ``ImplantPlan.axis_lps`` là vector đơn vị hướng platform -> apex (đã xác minh trong
  ``ivn.decision.model``: ``apex = platform + axis * length``). Gọi â = axis.
- Hướng "coronal" (từ platform ra phía miệng) là -â. Sleeve nằm ở phía coronal.
- ``SleeveSpec.offset_mm`` = khoảng cách dọc trục từ platform tới MẶT DƯỚI (apical) của
  sleeve. Mặt dưới = platform - offset*â ; mặt trên = platform - (offset+height)*â.
- Lip (nếu có) là vành bích đồng trục đặt NGAY TRÊN mặt trên sleeve, cao ``lip.height_mm``,
  đường kính ``lip.diameter_mm`` > đường kính ngoài sleeve, cùng lỗ trong với sleeve.
- Mặt tham chiếu của chốt chặn khoan = đỉnh lip (hoặc mặt trên sleeve nếu không lip).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ivn.catalog import CatalogReview, HandpiecePreset, ReviewedImplant, ReviewedSleeve
from ivn.decision.model import ImplantPlan
from ivn.mesh_io import write_stl_binary
from ivn.mesh_offset import closest_point_on_triangles

Vec3 = Tuple[float, float, float]

_FIT_TOL_MM = 1e-9


class GuideError(Exception):
    """Input không hợp lệ hoặc không tính được (fail closed)."""


def _finite(x: object, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise GuideError(f"{name}: {x!r} phải là số hữu hạn")
    try:
        v = float(x)
    except (OverflowError, ValueError) as exc:
        raise GuideError(f"{name}: số vượt phạm vi float") from exc
    if not math.isfinite(v):
        raise GuideError(f"{name}: {x!r} không hữu hạn")
    return v


def _num(x: object, name: str, *, positive: bool = True) -> float:
    v = _finite(x, name)
    if positive and v <= 0.0:
        raise GuideError(f"{name}: {v} phải > 0")
    if not positive and v < 0.0:
        raise GuideError(f"{name}: {v} phải >= 0")
    return v


@dataclass(frozen=True)
class LipSpec:
    """Vành (flange) trên đỉnh sleeve. Cả hai trường bắt buộc."""

    diameter_mm: float
    height_mm: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "diameter_mm", _num(self.diameter_mm, "lip.diameter_mm"))
        object.__setattr__(self, "height_mm", _num(self.height_mm, "lip.height_mm"))


@dataclass(frozen=True)
class LipHeight:
    """14025d990 metadata only. Zero is explicit, negative local is a sentinel."""

    local_mm: Optional[float]
    shared_mm: Optional[float]
    for_all: bool

    def __post_init__(self) -> None:
        if type(self.for_all) is not bool:
            raise GuideError("lip.for_all phải là bool")
        if self.local_mm is not None:
            if type(self.local_mm) not in (float, int):
                raise GuideError("lip.local_mm phải hữu hạn")
            _finite(self.local_mm, "lip.local_mm")
        if self.shared_mm is not None:
            _num(self.shared_mm, "lip.shared_mm", positive=False)
        if self.source == "shared" and self.shared_mm is None:
            raise GuideError("Thiếu chiều cao lip chung")

    @property
    def source(self) -> str:
        return "shared" if self.for_all or self.local_mm is None or self.local_mm < 0 else "local"

    @property
    def value_mm(self) -> float:
        return self.shared_mm if self.source == "shared" else self.local_mm

    def to_dict(self) -> dict:
        return dict(local_mm=self.local_mm, shared_mm=self.shared_mm, for_all=self.for_all,
                    source=self.source, value_mm=self.value_mm)

    @classmethod
    def from_dict(cls, data: dict) -> LipHeight:
        if not isinstance(data, dict):
            raise GuideError("Metadata lip phải là object")
        result = cls(data.get("local_mm"), data.get("shared_mm"), data.get("for_all"))
        if "value_mm" in data:
            _num(data["value_mm"], "lip.value_mm", positive=False)
        if data.get("source", result.source) != result.source or data.get("value_mm", result.value_mm) != result.value_mm:
            raise GuideError("Nguồn hoặc chiều cao lip không khớp")
        return result


@dataclass(frozen=True)
class SleeveSpec:
    """Kích thước sleeve. Mọi trường bắt buộc, không mặc định lâm sàng."""

    inner_diameter_mm: float
    outer_diameter_mm: float
    height_mm: float
    offset_mm: float  # platform -> mặt DƯỚI sleeve dọc trục, >= 0
    lip: Optional[LipSpec] = None  # None = không có lip

    def __post_init__(self) -> None:
        di = _num(self.inner_diameter_mm, "inner_diameter_mm")
        do = _num(self.outer_diameter_mm, "outer_diameter_mm")
        h = _num(self.height_mm, "height_mm")
        off = _num(self.offset_mm, "offset_mm", positive=False)
        if do <= di:
            raise GuideError("outer_diameter_mm phải > inner_diameter_mm")
        if self.lip is not None:
            if not isinstance(self.lip, LipSpec):
                raise GuideError("lip phải là LipSpec hoặc None")
            if self.lip.diameter_mm <= do:
                raise GuideError("lip.diameter_mm phải > outer_diameter_mm")
        object.__setattr__(self, "inner_diameter_mm", di)
        object.__setattr__(self, "outer_diameter_mm", do)
        object.__setattr__(self, "height_mm", h)
        object.__setattr__(self, "offset_mm", off)

    @property
    def lip_height_mm(self) -> float:
        return 0.0 if self.lip is None else self.lip.height_mm  # 0 = hình học "không có lip", không phải số liệu thiếu

    @property
    def total_height_mm(self) -> float:
        return self.height_mm + self.lip_height_mm


def resolve_sleeve(*, saved: Optional[SleeveSpec], catalog: Optional[SleeveSpec],
                   wall_mm: float, per_implant: bool) -> Tuple[SleeveSpec, str]:
    """1405db110 research fallback at initialization only. Never overwrite a saved spec."""
    if type(per_implant) is not bool:
        raise GuideError("per_implant phải là bool")
    for spec, source in ((saved, "saved"), (catalog, "catalog")):
        if spec is not None:
            if not isinstance(spec, SleeveSpec):
                raise GuideError("Cần SleeveSpec")
            return spec, source
    wall = _num(wall_mm, "wall_mm")
    outer = 4.95 + 2 * wall if per_implant else 6.95
    source = "bsr_observed_slot" if per_implant else "bsr_observed_common"
    return SleeveSpec(4.95, outer, 4.0, 9.0), source


@dataclass(frozen=True)
class DrillKitSpec:
    """Thông số kit khoan (bắt buộc).

    drill_tip_length_mm: phần mũi khoan nhô quá mốc độ sâu danh định (đoạn nón của mũi) — lõi
    trụ đạt độ sâu implant thì mũi đã sâu thêm đoạn này. >= 0.
    available_drill_lengths_mm: các độ dài làm việc có sẵn, đo từ chóp mũi tới vai chạm mặt
    tham chiếu (đỉnh lip/sleeve) khi khoan hết cỡ; None = kit không có danh sách (không chọn mũi).
    """

    drill_tip_length_mm: float
    available_drill_lengths_mm: Optional[Tuple[float, ...]] = None
    kit_ref: Optional[str] = None
    compatible_implant_refs: Optional[Tuple[str, ...]] = None
    handpiece: Optional[HandpiecePreset] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "drill_tip_length_mm",
                           _num(self.drill_tip_length_mm, "drill_tip_length_mm", positive=False))
        if any(x is not None for x in (self.kit_ref, self.compatible_implant_refs, self.handpiece)):
            if not isinstance(self.handpiece, HandpiecePreset) or self.handpiece.kit_ref != self.kit_ref:
                raise GuideError("Thiếu tay khoan hoặc sai kit")
            refs = self.compatible_implant_refs
            if not isinstance(refs, (list, tuple, set, frozenset)) or not refs or any(
                not isinstance(r, str) or not r or r != r.strip() for r in refs
            ):
                raise GuideError("Thiếu danh sách implant tương thích kit")
            object.__setattr__(self, "compatible_implant_refs", tuple(sorted(set(refs))))
        if self.available_drill_lengths_mm is not None:
            if isinstance(self.available_drill_lengths_mm, (str, bytes)):
                raise GuideError("available_drill_lengths_mm phải là dãy số")
            try:
                vals = tuple(_num(x, "available_drill_lengths_mm[i]") for x in self.available_drill_lengths_mm)
            except TypeError as exc:
                raise GuideError("available_drill_lengths_mm phải là dãy số") from exc
            if not vals:
                raise GuideError("available_drill_lengths_mm rỗng (dùng None nếu không có danh sách)")
            object.__setattr__(self, "available_drill_lengths_mm", tuple(sorted(vals)))


def check_kit_compatibility(plans: Sequence[ImplantPlan], kit: Optional[DrillKitSpec], *,
                            saved_kit_ref: str, saved_handpiece: HandpiecePreset) -> None:
    """1407eb900 checks kit membership for every implant. No current-kit fallback."""
    refs = tuple(p.catalog_ref if isinstance(p, ImplantPlan) else None for p in plans)
    _check_kit_refs(refs, kit, saved_kit_ref, saved_handpiece)


def _check_kit_refs(implant_refs: Sequence[Optional[str]], kit: Optional[DrillKitSpec],
                    saved_kit_ref: Optional[str], saved_handpiece: Optional[HandpiecePreset]) -> None:
    if not isinstance(kit, DrillKitSpec) or not saved_kit_ref or saved_kit_ref != kit.kit_ref:
        raise GuideError("Không tìm thấy đúng kit đã lưu")
    if not isinstance(saved_handpiece, HandpiecePreset) or saved_handpiece != kit.handpiece:
        raise GuideError("Tay khoan hoặc cặp chiều dài không khớp kit đã lưu")
    if not implant_refs:
        raise GuideError("Thiếu implant để kiểm kit")
    refs = set(kit.compatible_implant_refs)
    for i, ref in enumerate(implant_refs):
        if ref not in refs:
            raise GuideError(f"Kit không tương thích implant[{i}]")


def _check_sleeve(spec: SleeveSpec, record: ReviewedSleeve) -> None:
    if not isinstance(spec, SleeveSpec):
        raise GuideError("Cần SleeveSpec")
    dimensions = (spec.inner_diameter_mm, spec.outer_diameter_mm, spec.height_mm, spec.offset_mm)
    lip = None if spec.lip is None else (spec.lip.diameter_mm, spec.lip.height_mm)
    if dimensions != record.dimensions or lip != record.lip:
        raise GuideError(f"Sleeve {record.ref} không khớp plan đã lưu")


def check_catalog_drill(review: CatalogReview, plan: ImplantPlan, sleeve: SleeveSpec,
                        kit: DrillKitSpec) -> ReviewedImplant:
    """Measure one site against a complete, catalog-verified set of kit slots."""
    item = review.implant_for(plan)
    if len(review.sleeves) != len(review.implants):
        raise GuideError("Số sleeve không khớp plan đã lưu")
    _check_kit_refs(tuple(i.ref for i in review.implants), kit, review.kit_ref, review.handpiece)
    for implant, record in zip(review.implants, review.sleeves):
        # With no pose in the snapshot, indistinguishable implants must agree on sleeve geometry.
        if implant == item:
            _check_sleeve(sleeve, record)
    return item


def check_catalog_guide(review: CatalogReview, plans: Sequence[ImplantPlan],
                        sleeves: Sequence[SleeveSpec], kit: Optional[DrillKitSpec]) -> None:
    """Validate every runtime pose and sleeve before manufacturing."""
    if not isinstance(review, CatalogReview):
        raise GuideError("Thiếu đối chiếu catalog")
    review.require_match()
    if len(plans) != len(review.implants) or any(
        not isinstance(plan, ImplantPlan) or not item.matches(plan)
        for plan, item in zip(plans, review.implants)
    ):
        raise GuideError("Thiếu hoặc thay đổi implant trong plan")
    if len(sleeves) != len(plans) or len(sleeves) != len(review.sleeves):
        raise GuideError("Số sleeve không khớp plan đã lưu")
    for spec, record in zip(sleeves, review.sleeves):
        _check_sleeve(spec, record)
    check_kit_compatibility(plans, kit, saved_kit_ref=review.kit_ref, saved_handpiece=review.handpiece)


def _unit_axis(plan: ImplantPlan) -> np.ndarray:
    if not isinstance(plan, ImplantPlan):
        raise GuideError("plan phải là ImplantPlan")
    a = np.asarray(plan.axis_lps, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if a.shape != (3,) or not np.all(np.isfinite(a)) or abs(n - 1.0) > 1e-6:
        raise GuideError("axis_lps phải là vector đơn vị hữu hạn")
    return a / n


@dataclass(frozen=True)
class SleevePlacement:
    """Vị trí sleeve trong CBCT_LPS. Trục sleeve trùng trục implant."""

    sleeve: SleeveSpec
    axis_lps: Vec3  # đơn vị, platform -> apex (cùng ImplantPlan)
    platform_lps: Vec3
    bottom_center_lps: Vec3  # tâm mặt dưới (apical) sleeve
    top_center_lps: Vec3  # tâm mặt trên sleeve (dưới lip)
    reference_point_lps: Vec3  # đỉnh lip, hoặc mặt trên sleeve nếu không lip


def place_sleeve(plan: ImplantPlan, sleeve: SleeveSpec) -> SleevePlacement:
    """Đặt sleeve đồng trục implant: bottom = P - offset*â ; top = P - (offset+h)*â."""
    if not isinstance(sleeve, SleeveSpec):
        raise GuideError("sleeve phải là SleeveSpec")
    a = _unit_axis(plan)
    p = np.asarray(plan.platform_lps, dtype=np.float64)
    bottom = p - sleeve.offset_mm * a
    top = p - (sleeve.offset_mm + sleeve.height_mm) * a
    ref = p - (sleeve.offset_mm + sleeve.total_height_mm) * a

    def t3(x: np.ndarray) -> Vec3:
        return (float(x[0]), float(x[1]), float(x[2]))

    return SleevePlacement(sleeve, t3(a), t3(p), t3(bottom), t3(top), t3(ref))


@dataclass(frozen=True)
class DrillDepth:
    """Độ sâu khoan từ mặt tham chiếu tới chóp mũi, kèm phân rã.

    total = implant_length + reference_to_platform + tip_overshoot, trong đó
    reference_to_platform = offset + sleeve_height + lip_height.
    status: "selected" (đã chọn mũi), "no_fit" (có danh sách nhưng không mũi nào đủ dài -> KHÔNG dùng),
    "no_list" (kit không có danh sách, không chọn).
    """

    total_mm: float
    implant_length_mm: float
    sleeve_offset_mm: float
    sleeve_height_mm: float
    lip_height_mm: float
    tip_overshoot_mm: float
    status: str
    selected_drill_length_mm: Optional[float]
    spare_mm: Optional[float]  # selected - total
    reason: Optional[str]
    tip_point_lps: Vec3  # chóp mũi ở đáy: apex + tip*â (cần kiểm tra với dây thần kinh/xoang)

    @property
    def reference_to_platform_mm(self) -> float:
        return self.sleeve_offset_mm + self.sleeve_height_mm + self.lip_height_mm


def drill_depth_mm(plan: ImplantPlan, sleeve: SleeveSpec, kit: DrillKitSpec) -> DrillDepth:
    """Độ sâu khoan + chọn mũi ngắn nhất >= độ sâu cần (nếu kit có danh sách)."""
    if not isinstance(kit, DrillKitSpec):
        raise GuideError("kit phải là DrillKitSpec")
    if not isinstance(sleeve, SleeveSpec):
        raise GuideError("sleeve phải là SleeveSpec")
    a = _unit_axis(plan)
    if kit.kit_ref is not None and plan.catalog_ref not in kit.compatible_implant_refs:
        raise GuideError("Kit không tương thích implant")
    length = float(plan.length_mm)
    if not (math.isfinite(length) and length > 0.0):
        raise GuideError("length_mm của plan không hợp lệ")
    lip_h = sleeve.lip_height_mm
    total = length + sleeve.offset_mm + sleeve.height_mm + lip_h + kit.drill_tip_length_mm
    tip = np.asarray(plan.platform_lps, dtype=np.float64) + (length + kit.drill_tip_length_mm) * a

    if not math.isfinite(total) or not np.isfinite(tip).all():
        raise GuideError("Độ sâu khoan không hữu hạn")
    status, sel, spare, reason = "no_list", None, None, None
    lengths = kit.available_drill_lengths_mm
    if lengths is not None:
        for cand in lengths:  # đã sắp tăng dần
            if cand >= total - _FIT_TOL_MM:
                status, sel, spare = "selected", cand, cand - total
                break
        else:
            status = "no_fit"
            reason = (f"không có mũi khoan nào >= độ sâu cần {total:.3f} mm "
                      f"(dài nhất {lengths[-1]:.3f} mm)")
    else:
        reason = "kit không có danh sách độ dài khoan: không chọn mũi"
    return DrillDepth(total, length, sleeve.offset_mm, sleeve.height_mm, lip_h,
                      kit.drill_tip_length_mm, status, sel, spare, reason,
                      (float(tip[0]), float(tip[1]), float(tip[2])))


# ---------------------------------------------------------------- khoảng cách tới sleeve

def _frame(placement: SleevePlacement) -> Tuple[np.ndarray, np.ndarray]:
    """(gốc = tâm mặt dưới, e3 = hướng coronal = -â)."""
    if not isinstance(placement, SleevePlacement):
        raise GuideError("placement phải là SleevePlacement")
    return (np.asarray(placement.bottom_center_lps, dtype=np.float64),
            -np.asarray(placement.axis_lps, dtype=np.float64))


def _profile(sleeve: SleeveSpec) -> np.ndarray:
    """Biên (rho, t) của vật rắn tròn xoay ĐẶC (bỏ lỗ trong), từ (0,0) tới (0,H_tot)."""
    ro = sleeve.outer_diameter_mm / 2.0
    h = sleeve.height_mm
    pts = [(0.0, 0.0), (ro, 0.0), (ro, h)]
    if sleeve.lip is not None:
        rl = sleeve.lip.diameter_mm / 2.0
        pts += [(rl, h), (rl, h + sleeve.lip.height_mm)]
    pts.append((0.0, sleeve.total_height_mm))
    return np.asarray(pts, dtype=np.float64)


def _signed_distance(points: np.ndarray, placement: SleevePlacement) -> np.ndarray:
    """Khoảng cách có dấu chính xác từ điểm tới vật rắn đặc (thân + lip); âm bên trong."""
    o, e3 = _frame(placement)
    w = points - o
    t = w @ e3
    rho = np.linalg.norm(w - t[:, None] * e3, axis=1)
    prof = _profile(placement.sleeve)
    best = np.full(len(points), np.inf)
    for p0, p1 in zip(prof[:-1], prof[1:]):
        d = p1 - p0
        L2 = float(d @ d)
        s = np.clip(((rho - p0[0]) * d[0] + (t - p0[1]) * d[1]) / L2, 0.0, 1.0)
        dist = np.hypot(rho - (p0[0] + s * d[0]), t - (p0[1] + s * d[1]))
        np.minimum(best, dist, out=best)
    ro = placement.sleeve.outer_diameter_mm / 2.0
    h = placement.sleeve.height_mm
    inside = (t > 0.0) & (t < h) & (rho < ro)
    if placement.sleeve.lip is not None:
        rl = placement.sleeve.lip.diameter_mm / 2.0
        inside |= (t >= h) & (t < placement.sleeve.total_height_mm) & (rho < rl) & (t > 0.0)
    return np.where(inside, -best, best)


@dataclass(frozen=True)
class SleeveClearance:
    """Kết quả khoảng cách sleeve - mesh.

    min_signed_mm: nhỏ nhất trên các điểm đã xét (đỉnh, và điểm lấy mẫu trên tam giác nếu có faces);
    âm = xuyên. Đây là CẬN TRÊN của khoảng cách thật tới bề mặt (điểm lấy mẫu là điểm thật).
    lower_bound_mm: cận dưới chặt khi có faces (min_signed trừ độ rộng lưới lấy mẫu); None khi chỉ có
    đỉnh (tam giác dài có thể cắt sleeve giữa hai đỉnh -> không có cận dưới -> KHÔNG kết luận an toàn).
    """

    min_signed_mm: float
    nearest_point_lps: Vec3
    n_points: int
    n_inside: int
    method: str  # "vertices" | "vertices+faces"
    lower_bound_mm: Optional[float]


def sleeve_clearance_to_mesh(
    placement: SleevePlacement,
    vertices: np.ndarray,
    *,
    faces: Optional[np.ndarray] = None,
    subdivisions: int = 4,
) -> SleeveClearance:
    """Khoảng cách có dấu nhỏ nhất từ mặt ngoài sleeve (+lip, coi là vật đặc) tới mesh răng/IOS.

    Đỉnh: chính xác (điểm -> thân tròn xoay hữu hạn). Có ``faces``: các tam giác có thể chạm tới
    được lấy mẫu lưới trọng tâm ``subdivisions`` và chiếu tâm/đáy/đỉnh từng bậc lên tam giác.
    Cận dưới dùng lưới trọng tâm (hàm khoảng cách 1-Lipschitz,
    mọi điểm tam giác cách đỉnh gần nhất không quá cạnh dài nhất). Không có faces: chỉ đỉnh,
    ``lower_bound_mm=None``.
    """
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise GuideError(f"vertices phải có dạng (N,3), N>=1; nhận {v.shape}")
    if not np.all(np.isfinite(v)):
        raise GuideError("vertices chứa NaN/Inf")
    if isinstance(subdivisions, bool) or not isinstance(subdivisions, (int, np.integer)) or subdivisions < 1:
        raise GuideError("subdivisions phải là số nguyên >= 1")
    origin, up = _frame(placement)

    if faces is None:
        sd = _signed_distance(v, placement)
        i = int(np.argmin(sd))
        return SleeveClearance(float(sd[i]), tuple(float(c) for c in v[i]), len(v),
                               int((sd < 0).sum()), "vertices", None)

    f = np.asarray(faces)
    if f.ndim != 2 or f.shape[1] != 3 or len(f) == 0 or not np.issubdtype(f.dtype, np.integer):
        raise GuideError("faces phải là mảng nguyên (M,3), M>=1")
    if int(f.min()) < 0 or int(f.max()) >= len(v):
        raise GuideError("chỉ số mặt ngoài phạm vi đỉnh")
    f = f.astype(np.int64)
    used = np.unique(f)
    sdv = np.full(len(v), np.inf)
    sdv[used] = _signed_distance(v[used], placement)
    tri_d = sdv[f]  # (M,3)
    tri = v[f]
    e = np.stack([np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1),
                  np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1),
                  np.linalg.norm(tri[:, 2] - tri[:, 0], axis=1)], axis=1).max(axis=1)
    best = float(sdv[used].min())
    # tam giác có thể chứa điểm gần hơn best: min đỉnh - cạnh dài nhất < best
    cand = np.nonzero(tri_d.min(axis=1) - e < best)[0]
    n = int(subdivisions)
    bary = np.array([(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)])
    lower = float(sdv[used].min())
    best_pt = v[int(np.argmin(np.where(np.isfinite(sdv), sdv, np.inf)))]
    # A broad flat face can touch a cap or flank between barycentric samples.
    # V2-01 projects onto the entire triangle, including all three closed edges.
    sleeve = placement.sleeve
    h = sleeve.height_mm
    pieces = [(0., h, sleeve.outer_diameter_mm / 2)]
    if sleeve.lip is not None:
        pieces.append((h, sleeve.total_height_mm, sleeve.lip.diameter_mm / 2))
    chunk = 20000
    for s in range(0, len(cand), chunk):
        idx = cand[s:s + chunk]
        faces_xyz = tri[idx]
        a, b, c = faces_xyz.transpose(1, 0, 2)
        def project(probe: np.ndarray) -> None:
            nonlocal best, best_pt
            projected = closest_point_on_triangles(probe, a, b, c)
            distances = _signed_distance(projected, placement)
            k = int(np.argmin(distances))
            if distances[k] < best:
                best, best_pt = float(distances[k]), projected[k]

        # For an oblique face, project the supporting rim point as well.
        # The nearest point of a tilted plane need not face an axial sample.
        normals = np.cross(b - a, c - a)
        radial = np.cross(up, np.cross(normals, up))
        lengths = np.linalg.norm(radial, axis=1, keepdims=True)
        radial = np.divide(radial, lengths, out=np.zeros_like(radial), where=lengths > 0.)
        project(np.broadcast_to(origin, a.shape))
        for start, end, radius in pieces:
            center = origin + ((start + end) / 2) * up
            project(np.broadcast_to(center, a.shape))
            project(np.broadcast_to(origin + end * up, a.shape))
            side = np.sign(np.einsum("ij,ij->i", a - center, normals))
            level = np.where(side * (normals @ up) > 0., end, start)
            project(origin + level[:, None] * up + (side * radius)[:, None] * radial)
        pts = np.einsum("kb,mbc->mkc", bary, faces_xyz)  # (m, K, 3)
        sd = _signed_distance(pts.reshape(-1, 3), placement).reshape(len(idx), -1)
        mn = sd.min(axis=1)
        k = int(np.argmin(mn))
        if float(mn[k]) < best:
            best = float(mn[k])
            best_pt = pts[k, int(np.argmin(sd[k]))]
        lower = min(lower, float((mn - e[idx] / n).min()))
    n_in = int((sdv[used] < 0).sum())
    # tam giác không thuộc cand có min(d)-e >= best_ban_đầu >= best cuối: không hạ cận dưới dưới best_ban_đầu
    # nên cận dưới an toàn = min(lower, min over non-cand of (min_d - e)) >= best_init
    non = np.ones(len(f), dtype=bool)
    non[cand] = False
    if non.any():
        lower = min(lower, float((tri_d[non].min(axis=1) - e[non]).min()))
    return SleeveClearance(best, (float(best_pt[0]), float(best_pt[1]), float(best_pt[2])),
                           len(used), n_in, "vertices+faces", min(lower, best))


# ---------------------------------------------------------------- mesh sleeve + STL

def sleeve_mesh(placement: SleevePlacement, segments: int) -> Tuple[np.ndarray, np.ndarray]:
    """Mesh kín (vertices[N,3], faces[M,3]) của sleeve rỗng (+lip) bằng đa giác đều ``segments`` cạnh.

    Mọi đỉnh nằm TRÊN các mặt trụ thật (nội tiếp): thể tích mesh < thể tích trụ lý tưởng, tỉ lệ
    ``sin(2pi/n)/(2pi/n)`` ~ 1-(2pi/n)^2/6 trên từng mặt cắt. Pháp tuyến hướng ra ngoài.
    """
    if isinstance(segments, bool) or not isinstance(segments, (int, np.integer)) or segments < 3:
        raise GuideError("segments phải là số nguyên >= 3")
    n = int(segments)
    o, e3 = _frame(placement)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(e3[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = tmp - (tmp @ e3) * e3
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e3, e1)
    s = placement.sleeve
    ri, ro, h = s.inner_diameter_mm / 2.0, s.outer_diameter_mm / 2.0, s.height_mm
    loop = [(ri, 0.0), (ro, 0.0), (ro, h)]
    if s.lip is not None:
        rl = s.lip.diameter_mm / 2.0
        loop += [(rl, h), (rl, s.total_height_mm)]
    loop.append((ri, s.total_height_mm))
    P = len(loop)
    ang = 2.0 * math.pi * np.arange(n) / n
    ca, sa = np.cos(ang), np.sin(ang)
    verts = np.empty((n * P, 3))
    for k, (r, t) in enumerate(loop):
        verts[k * n:(k + 1) * n] = (o + t * e3) + r * (ca[:, None] * e1 + sa[:, None] * e2)
    faces = []
    for k in range(P):
        k2 = (k + 1) % P
        for i in range(n):
            i2 = (i + 1) % n
            a, b, c, d = k * n + i, k * n + i2, k2 * n + i2, k2 * n + i
            faces += [(a, b, c), (a, c, d)]
    fa = np.asarray(faces, dtype=np.int64)
    if _signed_volume(verts, fa) < 0.0:
        fa = fa[:, ::-1].copy()
    return verts, fa


def _signed_volume(v: np.ndarray, f: np.ndarray) -> float:
    t = v[f]
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def mesh_volume_mm3(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Thể tích có dấu (định lý phân kỳ) của mesh kín; dương nếu pháp tuyến hướng ra."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    c = v.mean(axis=0)
    return _signed_volume(v - c, f)


def write_sleeve_stl(path: "str | Path", placement: SleevePlacement, segments: int) -> int:
    """Ghi STL nhị phân của sleeve; header gắn nhãn RESEARCH ONLY - NOT FOR CLINICAL USE."""
    v, f = sleeve_mesh(placement, segments)
    return write_stl_binary(path, v, f, note="K3 sleeve")


# ---------------------------------------------------------------- chốt cố định (BSP-M6 / V2-85)

_MIN_SEG_LEN_MM = 1e-9
_CLEARANCE_TOL_MM = 1e-12
_FOV_TOL_VOX = 1e-9
_EYE3 = np.eye(3, dtype=np.float64)


def _strict_str(value: object, name: str, *, allow_empty: bool = False) -> str:
    """Chỉ chấp nhận chuỗi ``str`` thuần (chặn lớp con EvilStr, ký tự điều khiển)."""
    if type(value) is not str:
        raise GuideError(f"{name}: phải là chuỗi str thuần, nhận {type(value).__name__}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise GuideError(f"{name}: chứa ký tự điều khiển không hợp lệ")
    if not allow_empty and (not value or value != value.strip()):
        raise GuideError(f"{name}: phải là chuỗi không rỗng và không có khoảng trắng đầu/cuối")
    return value


def _vec3_finite(value: object, name: str) -> Vec3:
    """Chuyển sang bộ 3 số thực hữu hạn; chặn bool, np.bool_, NaN, Inf kể cả trong list/tuple."""
    if value is None or isinstance(value, (bool, np.bool_, str, bytes, dict)):
        raise GuideError(f"{name}: phải là vector 3 phần tử hữu hạn")
    if isinstance(value, np.ndarray):
        if value.dtype == object or value.dtype.kind not in "fiu" or value.shape != (3,):
            raise GuideError(f"{name}: phải là mảng số thực/nguyên shape (3,)")
        c0 = _finite(float(value[0]), f"{name}[0]")
        c1 = _finite(float(value[1]), f"{name}[1]")
        c2 = _finite(float(value[2]), f"{name}[2]")
        return (c0, c1, c2)
    try:
        seq = tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise GuideError(f"{name}: phải là vector 3 phần tử hữu hạn") from exc
    if len(seq) != 3:
        raise GuideError(f"{name}: phải có đúng 3 phần tử, nhận {len(seq)}")
    return (
        _finite(seq[0], f"{name}[0]"),
        _finite(seq[1], f"{name}[1]"),
        _finite(seq[2], f"{name}[2]"),
    )


def _unit_vec3(value: object, name: str) -> Vec3:
    v = _vec3_finite(value, name)
    n = math.hypot(v[0], v[1], v[2])
    if not math.isfinite(n) or n <= _MIN_SEG_LEN_MM:
        raise GuideError(f"{name}: vector hướng suy biến (độ dài 0)")
    u = (v[0] / n, v[1] / n, v[2] / n)
    if not all(math.isfinite(c) for c in u):
        raise GuideError(f"{name}: vector hướng không hữu hạn sau chuẩn hóa")
    return u


def _strict_points_array(value: object, name: str, *, min_points: int = 2) -> np.ndarray:
    """Mảng (N>=min_points, 3) float64 hữu hạn, chặn bool/np.bool_/object/NaN/Inf."""
    if value is None or isinstance(value, (bool, np.bool_, str, bytes, dict)):
        raise GuideError(f"{name}: phải là mảng tọa độ (N>={min_points}, 3)")
    if isinstance(value, np.ndarray):
        if value.dtype == object or value.dtype.kind not in "fiu" or value.ndim != 2 or value.shape[1] != 3:
            raise GuideError(f"{name}: phải là mảng số (N>={min_points}, 3)")
        arr = np.asarray(value, dtype=np.float64)
    else:
        try:
            rows = list(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise GuideError(f"{name}: phải là dãy điểm 3D") from exc
        parsed = [_vec3_finite(row, f"{name}[{i}]") for i, row in enumerate(rows)]
        arr = np.asarray(parsed, dtype=np.float64).reshape(-1, 3)
    if arr.shape[0] < min_points or arr.shape[1] != 3:
        raise GuideError(f"{name}: cần ít nhất {min_points} điểm 3D, nhận {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise GuideError(f"{name}: chứa NaN/Inf")
    return arr


def _validate_bone_affine(affine: object) -> np.ndarray:
    """Kiểm tra ma trận affine 4x4 voxel[i,j,k]->LPS trực chuẩn thuận tay phải (chặn bool/NaN/Inf)."""
    if affine is None or isinstance(affine, (bool, np.bool_, str, bytes, dict)):
        raise GuideError("bone_affine: phải là ma trận số 4x4 hữu hạn")
    if isinstance(affine, np.ndarray):
        if affine.dtype == object or affine.dtype.kind not in "fiu" or affine.shape != (4, 4):
            raise GuideError("bone_affine: phải là mảng số thực/nguyên shape (4, 4)")
        arr = np.array(affine, dtype=np.float64, copy=True)
    else:
        try:
            obj = np.asarray(affine, dtype=object)
        except (TypeError, ValueError) as exc:
            raise GuideError("bone_affine: không đọc được ma trận 4x4") from exc
        if obj.shape != (4, 4):
            raise GuideError(f"bone_affine: phải có shape (4, 4), nhận {obj.shape}")
        flat = [_finite(el, f"bone_affine[{idx}]") for idx, el in enumerate(obj.flat)]
        arr = np.asarray(flat, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(arr)):
        raise GuideError("bone_affine: chứa NaN hoặc Inf")
    if (
        abs(float(arr[3, 0])) > 1e-6
        or abs(float(arr[3, 1])) > 1e-6
        or abs(float(arr[3, 2])) > 1e-6
        or abs(float(arr[3, 3]) - 1.0) > 1e-6
    ):
        raise GuideError("bone_affine: hàng cuối phải là [0, 0, 0, 1]")
    a3 = arr[:3, :3]
    norms = np.linalg.norm(a3, axis=0)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 1e-6):
        raise GuideError("bone_affine: spacing từng trục phải > 1e-6 mm")
    rot = a3 / norms
    if float(np.max(np.abs(rot.T @ rot - _EYE3))) > 1e-3:
        raise GuideError("bone_affine: các cột trục không trực chuẩn (cộng tuyến hoặc có shear)")
    det = float(np.linalg.det(rot))
    if not math.isfinite(det) or det <= 0.999:
        raise GuideError("bone_affine: phải thuận tay phải (det(R) > 0.999)")
    return arr


def _validate_bone_mask(bone_mask: object, bone_affine: object) -> Tuple[np.ndarray, np.ndarray]:
    """Xác thực cặp (bone_mask[k,j,i], bone_affine 4x4) với chế độ fail closed."""
    aff = _validate_bone_affine(bone_affine)
    from ivn.geom.grid import LabelMap

    if isinstance(bone_mask, LabelMap):
        lm_aff = _validate_bone_affine(bone_mask.affine)
        if float(np.max(np.abs(lm_aff - aff))) > 1e-5:
            raise GuideError("bone_mask.affine không khớp bone_affine")
        mask = bone_mask.data
    elif isinstance(bone_mask, np.ndarray):
        mask = bone_mask
    else:
        raise GuideError("bone_mask: phải là numpy.ndarray 3D kiểu bool hoặc LabelMap")
    if mask.ndim != 3 or any(dim <= 0 for dim in mask.shape):
        raise GuideError(f"bone_mask: phải là mảng 3D [k, j, i] khác rỗng, nhận shape={mask.shape}")
    if mask.dtype != np.bool_:
        raise GuideError(f"bone_mask: phải có dtype bool, nhận {mask.dtype}")
    if not bool(np.any(mask)):
        raise GuideError("bone_mask: mask xương rỗng (0 voxel xương)")
    return mask, aff


def _pt_seg_dist_rel(p_rel: np.ndarray, d: np.ndarray) -> float:
    """Khoảng cách Euclid từ điểm ``p_rel`` tới đoạn ``[0, d]`` chuẩn hóa quy mô (chống tràn 1e200)."""
    if not (np.all(np.isfinite(p_rel)) and np.all(np.isfinite(d))):
        raise GuideError("Vector tọa độ khoảng cách không hữu hạn")
    scale = max(float(np.max(np.abs(p_rel))), float(np.max(np.abs(d))))
    if not math.isfinite(scale):
        raise GuideError("Quy mô tọa độ khoảng cách không hữu hạn")
    if scale == 0.0:
        return 0.0
    if scale > 1e6:
        return _seg_seg_dist_rel_exact(p_rel, np.zeros(3, dtype=np.float64), d)
    ps = p_rel / scale
    ds = d / scale
    den = float(ds @ ds)
    if den <= 0.0:
        dist_s = math.sqrt(float(ps @ ps))
    else:
        t = float(ps @ ds) / den
        if not math.isfinite(t):
            raise GuideError("Tham số chiếu đoạn thẳng không hữu hạn")
        if t <= 0.0:
            diff = ps
        elif t >= 1.0:
            diff = ps - ds
        else:
            diff = ps - t * ds
        dist_s = math.sqrt(float(diff @ diff))
    dist = scale * dist_s
    if not math.isfinite(dist):
        raise GuideError("Khoảng cách điểm-đoạn tràn số thực hữu hạn")
    return float(dist)


def _seg_seg_dist_frac_exact(
    rf: Tuple[Fraction, Fraction, Fraction],
    d1f: Tuple[Fraction, Fraction, Fraction],
    d2f: Tuple[Fraction, Fraction, Fraction],
) -> float:
    """Exact rational segment-to-segment distance in R^3 from pre-formed Fraction vectors."""

    def _dot(u: Tuple[Fraction, Fraction, Fraction], v: Tuple[Fraction, Fraction, Fraction]) -> Fraction:
        return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]

    def _add(u: Tuple[Fraction, Fraction, Fraction], v: Tuple[Fraction, Fraction, Fraction]) -> Tuple[Fraction, Fraction, Fraction]:
        return (u[0] + v[0], u[1] + v[1], u[2] + v[2])

    def _sub(u: Tuple[Fraction, Fraction, Fraction], v: Tuple[Fraction, Fraction, Fraction]) -> Tuple[Fraction, Fraction, Fraction]:
        return (u[0] - v[0], u[1] - v[1], u[2] - v[2])

    def _scale(k: Fraction, u: Tuple[Fraction, Fraction, Fraction]) -> Tuple[Fraction, Fraction, Fraction]:
        return (k * u[0], k * u[1], k * u[2])

    def _pt_seg_dist2(p: Tuple[Fraction, Fraction, Fraction], d: Tuple[Fraction, Fraction, Fraction]) -> Fraction:
        dd = _dot(d, d)
        if dd == 0:
            return _dot(p, p)
        t = _dot(p, d) / dd
        if t <= 0:
            diff = p
        elif t >= 1:
            diff = _sub(p, d)
        else:
            diff = _sub(p, _scale(t, d))
        return _dot(diff, diff)

    zero = Fraction(0)
    one = Fraction(1)
    neg_r = (-rf[0], -rf[1], -rf[2])
    best2 = min(
        _pt_seg_dist2(rf, d2f),
        _pt_seg_dist2(_add(rf, d1f), d2f),
        _pt_seg_dist2(neg_r, d1f),
        _pt_seg_dist2(_sub(d2f, rf), d1f),
    )

    a = _dot(d1f, d1f)
    e = _dot(d2f, d2f)
    b = _dot(d1f, d2f)
    c = _dot(d1f, rf)
    f = _dot(d2f, rf)
    denom = a * e - b * b
    if denom > 0:
        s = (b * f - c * e) / denom
        t = (a * f - b * c) / denom
        if zero < s < one and zero < t < one:
            v = _sub(_add(rf, _scale(s, d1f)), _scale(t, d2f))
            cand2 = _dot(v, v)
            if cand2 < best2:
                best2 = cand2

    if best2 == 0:
        return 0.0
    if best2 < 0:
        raise GuideError("Khoảng cách đoạn-đoạn không hợp lệ (fail closed)")
    num = best2.numerator
    den = best2.denominator
    bit_shift = (num.bit_length() - den.bit_length()) // 2
    if bit_shift > 0:
        scaled = best2 / (1 << (2 * bit_shift))
    elif bit_shift < 0:
        scaled = best2 * (1 << (-2 * bit_shift))
    else:
        scaled = best2
    try:
        dist = math.ldexp(math.sqrt(float(scaled)), bit_shift)
    except (OverflowError, ValueError) as exc:
        raise GuideError("Khoảng cách đoạn-đoạn tràn số thực hữu hạn (fail closed)") from exc
    if not math.isfinite(dist) or dist < 0.0:
        raise GuideError("Khoảng cách đoạn-đoạn không hữu hạn (fail closed)")
    return float(dist)


def _seg_seg_dist_rel_exact(r: np.ndarray, d1: np.ndarray, d2: np.ndarray) -> float:
    """Exact rational segment-to-segment distance in R^3 for huge scales (eliminates ULP blowup at 1e200)."""
    rf = (Fraction(float(r[0])), Fraction(float(r[1])), Fraction(float(r[2])))
    d1f = (Fraction(float(d1[0])), Fraction(float(d1[1])), Fraction(float(d1[2])))
    d2f = (Fraction(float(d2[0])), Fraction(float(d2[1])), Fraction(float(d2[2])))
    return _seg_seg_dist_frac_exact(rf, d1f, d2f)


def _seg_seg_dist_endpoints(
    a0: np.ndarray,
    a_axis: np.ndarray,
    a_len: float,
    b0: np.ndarray,
    b_axis: np.ndarray,
    b_len: float,
) -> float:
    """Exact-dispatch segment-to-segment distance forming differences in Fraction before float64 loss."""
    if not (
        np.all(np.isfinite(a0)) and np.all(np.isfinite(a_axis)) and math.isfinite(a_len)
        and np.all(np.isfinite(b0)) and np.all(np.isfinite(b_axis)) and math.isfinite(b_len)
    ):
        raise GuideError("Tọa độ hoặc chiều dài đoạn thẳng không hữu hạn")
    with np.errstate(over="ignore", invalid="ignore"):
        max_coord = max(
            float(np.max(np.abs(a0))),
            float(np.max(np.abs(b0))),
            abs(float(a_len)) * float(np.max(np.abs(a_axis))),
            abs(float(b_len)) * float(np.max(np.abs(b_axis))),
        )
    if not math.isfinite(max_coord) or max_coord > 1e6:
        a0_f = (Fraction(float(a0[0])), Fraction(float(a0[1])), Fraction(float(a0[2])))
        b0_f = (Fraction(float(b0[0])), Fraction(float(b0[1])), Fraction(float(b0[2])))
        rf = (a0_f[0] - b0_f[0], a0_f[1] - b0_f[1], a0_f[2] - b0_f[2])
        al_f = Fraction(float(a_len))
        bl_f = Fraction(float(b_len))
        d1f = (al_f * Fraction(float(a_axis[0])), al_f * Fraction(float(a_axis[1])), al_f * Fraction(float(a_axis[2])))
        d2f = (bl_f * Fraction(float(b_axis[0])), bl_f * Fraction(float(b_axis[1])), bl_f * Fraction(float(b_axis[2])))
        return _seg_seg_dist_frac_exact(rf, d1f, d2f)
    with np.errstate(over="ignore", invalid="ignore"):
        r_vec = a0 - b0
        d1_vec = float(a_len) * a_axis
        d2_vec = float(b_len) * b_axis
    return _seg_seg_dist_rel(r_vec, d1_vec, d2_vec)


def _seg_seg_dist_polyseg(
    a0: np.ndarray,
    a_axis: np.ndarray,
    a_len: float,
    b0: np.ndarray,
    b1: np.ndarray,
) -> float:
    """Exact-dispatch distance between segment ``[a0, a0 + a_len*a_axis]`` and polyline segment ``[b0, b1]``."""
    if not (
        np.all(np.isfinite(a0)) and np.all(np.isfinite(a_axis)) and math.isfinite(a_len)
        and np.all(np.isfinite(b0)) and np.all(np.isfinite(b1))
    ):
        raise GuideError("Tọa độ đoạn thẳng không hữu hạn")
    with np.errstate(over="ignore", invalid="ignore"):
        max_coord = max(
            float(np.max(np.abs(a0))),
            float(np.max(np.abs(b0))),
            float(np.max(np.abs(b1))),
            abs(float(a_len)) * float(np.max(np.abs(a_axis))),
        )
    if not math.isfinite(max_coord) or max_coord > 1e6:
        a0_f = (Fraction(float(a0[0])), Fraction(float(a0[1])), Fraction(float(a0[2])))
        b0_f = (Fraction(float(b0[0])), Fraction(float(b0[1])), Fraction(float(b0[2])))
        b1_f = (Fraction(float(b1[0])), Fraction(float(b1[1])), Fraction(float(b1[2])))
        rf = (a0_f[0] - b0_f[0], a0_f[1] - b0_f[1], a0_f[2] - b0_f[2])
        al_f = Fraction(float(a_len))
        d1f = (al_f * Fraction(float(a_axis[0])), al_f * Fraction(float(a_axis[1])), al_f * Fraction(float(a_axis[2])))
        d2f = (b1_f[0] - b0_f[0], b1_f[1] - b0_f[1], b1_f[2] - b0_f[2])
        return _seg_seg_dist_frac_exact(rf, d1f, d2f)
    with np.errstate(over="ignore", invalid="ignore"):
        r_vec = a0 - b0
        d1_vec = float(a_len) * a_axis
        d2_vec = b1 - b0
    return _seg_seg_dist_rel(r_vec, d1_vec, d2_vec)


def _seg_seg_dist_rel(r: np.ndarray, d1: np.ndarray, d2: np.ndarray) -> float:
    """Khoảng cách ngắn nhất giữa hai đoạn ``[r, r + d1]`` và ``[0, d2]`` trong R^3.

    Nhận vector hiệu ``r = A1 - A2`` trực tiếp để triệt tiêu phép tịnh tiến lớn
    (bất biến SE(3) ở ||t|| = 1000 mm), chuyển sang số học hữu tỷ chính xác cho quy mô
    cực lớn (``> 1e6 mm``) để chống sai số ULP phóng đại ở ``1e200``, và ổn định cả
    nhánh song song / gần song song.
    """
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(d1)) and np.all(np.isfinite(d2))):
        raise GuideError("Vector hiệu hoặc đoạn thẳng tràn số (không hữu hạn)")
    scale = max(
        float(np.max(np.abs(r))),
        float(np.max(np.abs(d1))),
        float(np.max(np.abs(d2))),
    )
    if not math.isfinite(scale):
        raise GuideError("Quy mô khoảng cách đoạn-đoạn không hữu hạn")
    if scale == 0.0:
        return 0.0
    if scale > 1e6:
        return _seg_seg_dist_rel_exact(r, d1, d2)

    rs = r / scale
    d1s = d1 / scale
    d2s = d2 / scale
    best_s = min(
        _pt_seg_dist_rel(rs, d2s),
        _pt_seg_dist_rel(rs + d1s, d2s),
        _pt_seg_dist_rel(-rs, d1s),
        _pt_seg_dist_rel(d2s - rs, d1s),
    )
    l1 = float(np.linalg.norm(d1s))
    l2 = float(np.linalg.norm(d2s))
    if l1 > 0.0 and l2 > 0.0:
        u1 = d1s / l1
        u2 = d2s / l2
        diff = u2 - u1 if float(u1 @ u2) >= 0.0 else u2 + u1
        n = np.cross(u1, diff)
        den = float(n @ n)
        if den > 0.0:
            den_l1 = den * l1
            den_l2 = den * l2
            s_in = float(np.cross(n, u2) @ rs) / den_l1 if den_l1 > 0.0 else float("nan")
            t_in = float(np.cross(n, u1) @ rs) / den_l2 if den_l2 > 0.0 else float("nan")
            if math.isfinite(s_in) and math.isfinite(t_in) and 0.0 < s_in < 1.0 and 0.0 < t_in < 1.0:
                cand_perp = abs(float(n @ rs)) / math.sqrt(den)
                if math.isfinite(cand_perp):
                    best_s = min(best_s, cand_perp)
            if math.isfinite(s_in) and 0.0 < s_in < 1.0:
                p_s = rs + s_in * d1s
                t = min(max(float(p_s @ u2) / l2, 0.0), 1.0)
                cand = float(np.linalg.norm(p_s - t * d2s))
                if math.isfinite(cand):
                    best_s = min(best_s, cand)
            if math.isfinite(t_in) and 0.0 < t_in < 1.0:
                q_t = rs - t_in * d2s
                s_opt = min(max(-float(q_t @ u1) / l1, 0.0), 1.0)
                cand = float(np.linalg.norm(q_t + s_opt * d1s))
                if math.isfinite(cand):
                    best_s = min(best_s, cand)
    best = scale * best_s
    if not math.isfinite(best) or best < 0.0:
        raise GuideError("Khoảng cách đoạn-đoạn không hữu hạn (fail closed)")
    return float(best)


def _measure_pin_bone_engagement_mm(
    entry: np.ndarray,
    axis: np.ndarray,
    length_mm: float,
    bone_mask: np.ndarray,
    bone_affine: np.ndarray,
) -> Optional[float]:
    """Đo chiều dài đoạn trục chốt nằm trong ``bone_mask`` bằng tích phân cắt ô voxel chính xác.

    Trả ``None`` (fail-closed ``UNKNOWN``) nếu bất kỳ đầu mút nào của trục chốt vượt ngoài
    phạm vi FOV ``[0, ni-1] x [0, nj-1] x [0, nk-1]``.
    """
    a3 = bone_affine[:3, :3]
    origin = bone_affine[:3, 3]
    ijk_entry = np.linalg.solve(a3, entry - origin)
    ijk_dir = np.linalg.solve(a3, axis)
    ijk_tip = ijk_entry + length_mm * ijk_dir
    if not (np.all(np.isfinite(ijk_entry)) and np.all(np.isfinite(ijk_tip))):
        raise GuideError("Không đổi được tọa độ chốt cố định sang chỉ số voxel")

    nk, nj, ni = bone_mask.shape
    hi = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    if (
        np.any(ijk_entry < -_FOV_TOL_VOX)
        or np.any(ijk_entry > hi + _FOV_TOL_VOX)
        or np.any(ijk_tip < -_FOV_TOL_VOX)
        or np.any(ijk_tip > hi + _FOV_TOL_VOX)
    ):
        return None

    # Tìm chính xác mọi điểm cắt mặt biên nửa-nguyên (m + 0.5) dọc đoạn s trong [0, L].
    splits: List[np.ndarray] = [np.array([0.0, float(length_mm)], dtype=np.float64)]
    for dim in range(3):
        v_c = float(ijk_dir[dim])
        if abs(v_c) <= 1e-15:
            continue
        c0 = float(ijk_entry[dim])
        c1 = float(ijk_tip[dim])
        lo_c, hi_c = (c0, c1) if c0 <= c1 else (c1, c0)
        m_min = int(math.ceil(lo_c - 0.5))
        m_max = int(math.floor(hi_c - 0.5))
        if m_max >= m_min:
            planes = np.arange(m_min, m_max + 1, dtype=np.float64) + 0.5
            s_vals = (planes - c0) / v_c
            keep = s_vals[(s_vals > 0.0) & (s_vals < length_mm)]
            if keep.size:
                splits.append(keep)

    knots = np.sort(np.concatenate(splits))
    ds = np.diff(knots)
    valid = ds > max(1e-15, 1e-12 * float(length_mm))
    if not bool(np.any(valid)):
        return 0.0
    mids = 0.5 * (knots[:-1][valid] + knots[1:][valid])
    seg_lens = ds[valid]
    ijk_mid = ijk_entry[None, :] + mids[:, None] * ijk_dir[None, :]

    # Conservative SE(3)-invariant voxel-face boundary evaluation:
    # A segment midpoint lying within _FACE_EPS of a half-integer voxel boundary (m + 0.5)
    # grazes both adjacent voxels m and m+1; require ALL grazed adjacent voxels to be bone
    # so 1e-14 floating-point drift from SE(3) rotation + 1000 mm shift can never flip 0 -> 8 PASS.
    face_eps = 1e-9
    in_bone = np.ones(len(mids), dtype=bool)
    ii_lo = np.clip(np.floor(ijk_mid[:, 0] + 0.5 - face_eps).astype(np.intp), 0, ni - 1)
    ii_hi = np.clip(np.floor(ijk_mid[:, 0] + 0.5 + face_eps).astype(np.intp), 0, ni - 1)
    jj_lo = np.clip(np.floor(ijk_mid[:, 1] + 0.5 - face_eps).astype(np.intp), 0, nj - 1)
    jj_hi = np.clip(np.floor(ijk_mid[:, 1] + 0.5 + face_eps).astype(np.intp), 0, nj - 1)
    kk_lo = np.clip(np.floor(ijk_mid[:, 2] + 0.5 - face_eps).astype(np.intp), 0, nk - 1)
    kk_hi = np.clip(np.floor(ijk_mid[:, 2] + 0.5 + face_eps).astype(np.intp), 0, nk - 1)
    for ci in (ii_lo, ii_hi):
        for cj in (jj_lo, jj_hi):
            for ck in (kk_lo, kk_hi):
                in_bone &= bone_mask[ck, cj, ci]
    return float(np.sum(seg_lens[in_bone]))


@dataclass(frozen=True)
class FixationPinSpec:
    """Đặc tả hình học chốt cố định (anchor/fixation pin) trong tọa độ CBCT_LPS (mm).

    Không có kích thước lâm sàng mặc định: ``diameter_mm`` và ``length_mm`` là bắt buộc.
    ``axis_lps`` là vector đơn vị chiều từ điểm vào (``entry_lps``) về chóp chốt (``tip_lps``).
    """

    pin_id: str
    entry_lps: Vec3
    axis_lps: Vec3
    diameter_mm: float
    length_mm: float
    sleeve_offset_mm: float = 0.0
    u_axis_lps: Optional[Vec3] = None
    catalog_ref: Optional[str] = None

    def __post_init__(self) -> None:
        pid = _strict_str(self.pin_id, "pin_id")
        entry = _vec3_finite(self.entry_lps, "entry_lps")
        axis = _unit_vec3(self.axis_lps, "axis_lps")
        diam = _num(self.diameter_mm, "diameter_mm", positive=True)
        length = _num(self.length_mm, "length_mm", positive=True)
        off = _num(self.sleeve_offset_mm, "sleeve_offset_mm", positive=False)

        tip = (
            entry[0] + axis[0] * length,
            entry[1] + axis[1] * length,
            entry[2] + axis[2] * length,
        )
        if not all(math.isfinite(c) for c in tip):
            raise GuideError("tip_lps không hữu hạn")

        u_norm: Optional[Vec3] = None
        if self.u_axis_lps is not None:
            u_raw = np.asarray(_vec3_finite(self.u_axis_lps, "u_axis_lps"), dtype=np.float64)
            u_len = float(np.linalg.norm(u_raw))
            if not math.isfinite(u_len) or u_len <= _MIN_SEG_LEN_MM:
                raise GuideError("u_axis_lps: vector hướng suy biến (độ dài 0)")
            a_arr = np.asarray(axis, dtype=np.float64)
            u_perp = u_raw - float(u_raw @ a_arr) * a_arr
            perp_len = float(np.linalg.norm(u_perp))
            if not math.isfinite(perp_len) or perp_len <= _MIN_SEG_LEN_MM * max(1.0, u_len):
                raise GuideError("u_axis_lps cộng tuyến với axis_lps")
            u_perp = u_perp / perp_len
            u_norm = (float(u_perp[0]), float(u_perp[1]), float(u_perp[2]))

        cref: Optional[str] = None
        if self.catalog_ref is not None:
            cref = _strict_str(self.catalog_ref, "catalog_ref")

        object.__setattr__(self, "pin_id", pid)
        object.__setattr__(self, "entry_lps", entry)
        object.__setattr__(self, "axis_lps", axis)
        object.__setattr__(self, "diameter_mm", diam)
        object.__setattr__(self, "length_mm", length)
        object.__setattr__(self, "sleeve_offset_mm", off)
        object.__setattr__(self, "u_axis_lps", u_norm)
        object.__setattr__(self, "catalog_ref", cref)

    @property
    def radius_mm(self) -> float:
        return self.diameter_mm / 2.0

    @property
    def tip_lps(self) -> Vec3:
        return (
            self.entry_lps[0] + self.axis_lps[0] * self.length_mm,
            self.entry_lps[1] + self.axis_lps[1] * self.length_mm,
            self.entry_lps[2] + self.axis_lps[2] * self.length_mm,
        )

    @classmethod
    def from_endpoints(
        cls,
        pin_id: str,
        entry_lps: Sequence[float],
        tip_lps: Sequence[float],
        *,
        diameter_mm: float,
        sleeve_offset_mm: float = 0.0,
        u_axis_lps: Optional[Sequence[float]] = None,
        catalog_ref: Optional[str] = None,
    ) -> FixationPinSpec:
        """Tạo ``FixationPinSpec`` từ điểm vào và chóp chốt trong CBCT_LPS (mm)."""
        entry = _vec3_finite(entry_lps, "entry_lps")
        tip = _vec3_finite(tip_lps, "tip_lps")
        dx = tip[0] - entry[0]
        dy = tip[1] - entry[1]
        dz = tip[2] - entry[2]
        length = math.hypot(dx, dy, dz)
        if not math.isfinite(length) or length <= _MIN_SEG_LEN_MM:
            raise GuideError("entry_lps và tip_lps trùng nhau (chốt suy biến)")
        return cls(
            pin_id=pin_id,
            entry_lps=entry,
            axis_lps=(dx / length, dy / length, dz / length),
            diameter_mm=diameter_mm,
            length_mm=length,
            sleeve_offset_mm=sleeve_offset_mm,
            u_axis_lps=None if u_axis_lps is None else _vec3_finite(u_axis_lps, "u_axis_lps"),
            catalog_ref=catalog_ref,
        )


@dataclass(frozen=True)
class FixationPinClearanceItem:
    """Một phép đo khoảng cách (bề mặt tới bề mặt) hoặc độ neo xương cho chốt cố định."""

    pin_id: str
    target_kind: str  # "implant" | "pin" | "sleeve" | "canal" | "bone_engagement"
    target_id: str
    clearance_mm: Optional[float]
    threshold_mm: float
    margin_mm: Optional[float]
    passed: bool
    status: str  # "PASS" | "BELOW_THRESHOLD" | "COLLISION" | "INSUFFICIENT_BONE" | "UNKNOWN"
    centerline_distance_mm: Optional[float] = None
    reason: str = ""


@dataclass(frozen=True)
class FixationPinClearanceReport:
    """Báo cáo tổng hợp kiểm tra khoảng cách chốt cố định và độ neo xương (CBCT_LPS, mm)."""

    pins: Tuple[FixationPinSpec, ...]
    items: Tuple[FixationPinClearanceItem, ...]
    min_pin_to_implant_mm: float
    min_pin_to_pin_mm: float
    min_pin_to_canal_mm: float
    min_pin_to_sleeve_mm: float
    min_bone_engagement_mm: Optional[float]
    min_implant_clearance_mm: Optional[float]
    min_pin_clearance_mm: Optional[float]
    min_sleeve_clearance_mm: Optional[float]
    min_canal_clearance_mm: Optional[float]
    min_measured_bone_engagement_mm: Optional[float]
    has_collision: bool
    has_unknown: bool
    passed: bool
    overall_status: str  # "PASS" | "FAIL" | "COLLISION" | "UNKNOWN"
    violations: Tuple[str, ...] = ()
    min_pin_to_root_clearance_mm: Optional[float] = None
    min_root_clearance_mm: Optional[float] = None
    root_target_manifest: Tuple[Tuple[str, Tuple[Vec3, ...], Tuple[float, ...]], ...] = ()
    frame: str = field(default="CBCT_LPS", init=False)
    provenance_status: str = field(default="ESTIMATED", init=False)
    review_status: str = field(default="draft_ai", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)

    def items_for_pin(self, pin_id: str) -> Tuple[FixationPinClearanceItem, ...]:
        pid = _strict_str(pin_id, "pin_id")
        return tuple(
            it for it in self.items
            if it.pin_id == pid or (it.target_kind == "pin" and it.target_id == pid)
        )

    def items_by_kind(self, target_kind: str) -> Tuple[FixationPinClearanceItem, ...]:
        kind = _strict_str(target_kind, "target_kind")
        return tuple(it for it in self.items if it.target_kind == kind)

    def bone_engagement_for_pin(self, pin_id: str) -> Optional[float]:
        pid = _strict_str(pin_id, "pin_id")
        for it in self.items:
            if it.target_kind == "bone_engagement" and it.pin_id == pid:
                return it.clearance_mm
        return None


def _require_sequence(value: object, name: str) -> Sequence[Any]:
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping, bool, np.bool_)):
        raise GuideError(f"{name}: phải là dãy phần tử hợp lệ")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        raise GuideError(f"{name}: phải là dãy phần tử hợp lệ")
    try:
        return tuple(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise GuideError(f"{name}: phải là dãy phần tử hợp lệ") from exc


def _validate_pin_runtime(pin: object, idx: int) -> Tuple[str, np.ndarray, np.ndarray, float, float]:
    if not isinstance(pin, FixationPinSpec):
        raise GuideError(f"pins[{idx}]: phải là FixationPinSpec")
    pid = _strict_str(pin.pin_id, f"pins[{idx}].pin_id")
    if pin.catalog_ref is not None:
        _strict_str(pin.catalog_ref, f"pins[{idx}].catalog_ref")
    entry = np.asarray(_vec3_finite(pin.entry_lps, f"pins[{idx}].entry_lps"), dtype=np.float64)
    axis_raw = np.asarray(_vec3_finite(pin.axis_lps, f"pins[{idx}].axis_lps"), dtype=np.float64)
    norm = float(np.linalg.norm(axis_raw))
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-6:
        raise GuideError(f"pins[{idx}].axis_lps: phải là vector đơn vị hữu hạn")
    axis = axis_raw / norm
    diam = _num(pin.diameter_mm, f"pins[{idx}].diameter_mm", positive=True)
    length = _num(pin.length_mm, f"pins[{idx}].length_mm", positive=True)
    _num(pin.sleeve_offset_mm, f"pins[{idx}].sleeve_offset_mm", positive=False)
    if pin.u_axis_lps is not None:
        u_raw = np.asarray(_vec3_finite(pin.u_axis_lps, f"pins[{idx}].u_axis_lps"), dtype=np.float64)
        u_len = float(np.linalg.norm(u_raw))
        u_perp = u_raw - float(u_raw @ axis) * axis
        if not math.isfinite(u_len) or u_len <= _MIN_SEG_LEN_MM or float(np.linalg.norm(u_perp)) <= _MIN_SEG_LEN_MM * max(1.0, u_len):
            raise GuideError(f"pins[{idx}].u_axis_lps: vector hướng suy biến hoặc cộng tuyến")
    if not np.all(np.isfinite(entry + length * axis)):
        raise GuideError(f"pins[{idx}]: tip_lps không hữu hạn")
    return pid, entry, axis, diam / 2.0, length


def _validate_implant_runtime(plan: object, idx: int) -> Tuple[str, np.ndarray, np.ndarray, float, float]:
    if not isinstance(plan, ImplantPlan):
        raise GuideError(f"implants[{idx}]: phải là ImplantPlan")
    plat = np.asarray(_vec3_finite(plan.platform_lps, f"implants[{idx}].platform_lps"), dtype=np.float64)
    axis_raw = np.asarray(_vec3_finite(plan.axis_lps, f"implants[{idx}].axis_lps"), dtype=np.float64)
    norm = float(np.linalg.norm(axis_raw))
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-6:
        raise GuideError(f"implants[{idx}].axis_lps: phải là vector đơn vị hữu hạn")
    axis = axis_raw / norm
    diam = _num(plan.diameter_mm, f"implants[{idx}].diameter_mm", positive=True)
    length = _num(plan.length_mm, f"implants[{idx}].length_mm", positive=True)
    if not np.all(np.isfinite(plat + length * axis)):
        raise GuideError(f"implants[{idx}]: apex_lps không hữu hạn")
    return f"implant_{idx}", plat, axis, length, diam / 2.0


def _validate_sleeve_runtime(
    placement: object, idx: int
) -> Tuple[str, Tuple[Tuple[np.ndarray, np.ndarray, float, float], ...]]:
    if not isinstance(placement, SleevePlacement):
        raise GuideError(f"sleeves[{idx}]: phải là SleevePlacement")
    spec = placement.sleeve
    if not isinstance(spec, SleeveSpec):
        raise GuideError(f"sleeves[{idx}].sleeve: phải là SleeveSpec")
    di = _num(spec.inner_diameter_mm, f"sleeves[{idx}].inner_diameter_mm", positive=True)
    do = _num(spec.outer_diameter_mm, f"sleeves[{idx}].outer_diameter_mm", positive=True)
    h = _num(spec.height_mm, f"sleeves[{idx}].height_mm", positive=True)
    _num(spec.offset_mm, f"sleeves[{idx}].offset_mm", positive=False)
    if do <= di:
        raise GuideError(f"sleeves[{idx}]: outer_diameter_mm phải > inner_diameter_mm")
    axis_raw = np.asarray(_vec3_finite(placement.axis_lps, f"sleeves[{idx}].axis_lps"), dtype=np.float64)
    norm = float(np.linalg.norm(axis_raw))
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-6:
        raise GuideError(f"sleeves[{idx}].axis_lps: phải là vector đơn vị hữu hạn")
    up = -(axis_raw / norm)
    bottom = np.asarray(_vec3_finite(placement.bottom_center_lps, f"sleeves[{idx}].bottom_center_lps"), dtype=np.float64)
    top = np.asarray(_vec3_finite(placement.top_center_lps, f"sleeves[{idx}].top_center_lps"), dtype=np.float64)
    ref = np.asarray(_vec3_finite(placement.reference_point_lps, f"sleeves[{idx}].reference_point_lps"), dtype=np.float64)
    body_vec = h * up
    if float(np.linalg.norm((top - bottom) - body_vec)) > 1e-4 * max(1.0, h):
        raise GuideError(f"sleeves[{idx}]: hình học bottom/top không nhất quán với axis_lps và height_mm")
    pieces: List[Tuple[np.ndarray, np.ndarray, float, float]] = [(bottom, up, h, do / 2.0)]
    if spec.lip is not None:
        if not isinstance(spec.lip, LipSpec):
            raise GuideError(f"sleeves[{idx}].lip: phải là LipSpec")
        lip_d = _num(spec.lip.diameter_mm, f"sleeves[{idx}].lip.diameter_mm", positive=True)
        lip_h = _num(spec.lip.height_mm, f"sleeves[{idx}].lip.height_mm", positive=True)
        if lip_d <= do:
            raise GuideError(f"sleeves[{idx}]: lip.diameter_mm phải > outer_diameter_mm")
        lip_vec = lip_h * up
        if float(np.linalg.norm((ref - top) - lip_vec)) > 1e-4 * max(1.0, lip_h):
            raise GuideError(f"sleeves[{idx}]: hình học lip không nhất quán")
        pieces.append((top, up, lip_h, lip_d / 2.0))
    return f"sleeve_{idx}", tuple(pieces)


def _strict_radii_array(value: object, expected_len: int, name: str) -> np.ndarray:
    """Xác thực mảng bán kính 1D hữu hạn > 0; chặn bool/np.bool_/object/str trước khi ép float64."""
    if value is None or isinstance(value, (bool, np.bool_, str, bytes, dict)):
        raise GuideError(f"{name}: phải là mảng số hữu hạn > 0")
    if isinstance(value, np.ndarray):
        if value.dtype == object or value.dtype.kind not in "fiu" or value.ndim != 1:
            raise GuideError(f"{name}: phải là mảng số 1D (chặn bool/object/str)")
        arr = np.asarray(value, dtype=np.float64)
    else:
        try:
            items = list(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise GuideError(f"{name}: phải là dãy số hữu hạn > 0") from exc
        arr = np.asarray([_num(el, f"{name}[{k}]", positive=True) for k, el in enumerate(items)], dtype=np.float64)
    if arr.shape != (expected_len,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise GuideError(f"{name}: bán kính phải có shape ({expected_len},), hữu hạn và > 0")
    return arr


def _validate_canal_runtime(item: object, idx: int) -> Tuple[str, np.ndarray, np.ndarray]:
    """Trích ``(canal_id, points[N>=2, 3], seg_radii[N-1])`` fail-closed cho mỗi ống thần kinh.

    Với :class:`ivn.canal.CanalPath`, LUÔN dùng ``bounded_polyline(conservative=True)`` với
    ``seg_radii = piece_r + bound`` (khớp ``ivn/canal.py:implant_canal_clearance_mm``) để không
    bao giờ bỏ sót độ cong spline Catmull-Rom giữa các điểm điều khiển.
    """
    from ivn.canal import CanalPath
    from ivn.geom.grid import GeometryError

    cid = f"canal_{idx}"
    if isinstance(item, CanalPath):
        ctrl_pts = _strict_points_array(item.points, f"canal_polylines[{idx}].points", min_points=2)
        n_ctrl = ctrl_pts.shape[0]
        _strict_radii_array(item.radii_mm, n_ctrl, f"canal_polylines[{idx}].radii_mm")
        if item.radii_upper_mm is not None:
            _strict_radii_array(item.radii_upper_mm, n_ctrl, f"canal_polylines[{idx}].radii_upper_mm")
        _num(item.axis_error_mm, f"canal_polylines[{idx}].axis_error_mm", positive=False)
        al = _finite(item.alpha, f"canal_polylines[{idx}].alpha")
        if al < 0.0 or al > 1.0:
            raise GuideError(f"canal_polylines[{idx}].alpha phải nằm trong [0, 1]")
        try:
            poly, piece_r, bound, _ = item.bounded_polyline(conservative=True)
        except (GeometryError, ValueError, TypeError, OverflowError) as exc:
            raise GuideError(f"canal_polylines[{idx}]: không lấy được polyline bảo thủ: {exc}") from exc
        pts = _strict_points_array(poly, f"canal_polylines[{idx}].bounded_polyline", min_points=2)
        pr = _strict_radii_array(piece_r, pts.shape[0] - 1, f"canal_polylines[{idx}].piece_r")
        bnd = _num(bound, f"canal_polylines[{idx}].bound", positive=False)
        seg_radii = pr + bnd
        if not np.all(np.isfinite(seg_radii)) or np.any(seg_radii <= 0.0):
            raise GuideError(f"canal_polylines[{idx}]: bán kính bảo thủ không hữu hạn")
    elif isinstance(item, Mapping):
        has_pts = "points" in item
        has_pts_lps = "points_lps" in item
        if has_pts == has_pts_lps:
            raise GuideError(f"canal_polylines[{idx}]: cần đúng một khóa 'points' hoặc 'points_lps'")
        raw_pts = item["points"] if has_pts else item["points_lps"]
        if "radius_mm" not in item:
            raise GuideError(f"canal_polylines[{idx}]: thiếu 'radius_mm'")
        pts = _strict_points_array(raw_pts, f"canal_polylines[{idx}].points", min_points=2)
        rad = _num(item["radius_mm"], f"canal_polylines[{idx}].radius_mm", positive=True)
        seg_radii = np.full(pts.shape[0] - 1, rad, dtype=np.float64)
        raw_id = item.get("canal_id", item.get("id"))
        if raw_id is not None:
            cid = _strict_str(raw_id, f"canal_polylines[{idx}].id")
    elif isinstance(item, tuple) and len(item) == 2:
        pts = _strict_points_array(item[0], f"canal_polylines[{idx}][0]", min_points=2)
        rad = _num(item[1], f"canal_polylines[{idx}][1]", positive=True)
        seg_radii = np.full(pts.shape[0] - 1, rad, dtype=np.float64)
    elif (
        not isinstance(item, (str, bytes, list, np.ndarray, bool, np.bool_, int, float))
        and hasattr(item, "radius_mm")
        and (hasattr(item, "points") or hasattr(item, "points_lps"))
    ):
        raw_pts = getattr(item, "points") if hasattr(item, "points") else getattr(item, "points_lps")
        pts = _strict_points_array(raw_pts, f"canal_polylines[{idx}].points", min_points=2)
        rad = _num(getattr(item, "radius_mm"), f"canal_polylines[{idx}].radius_mm", positive=True)
        seg_radii = np.full(pts.shape[0] - 1, rad, dtype=np.float64)
        raw_id = getattr(item, "canal_id", getattr(item, "id", None))
        if raw_id is not None:
            cid = _strict_str(raw_id, f"canal_polylines[{idx}].id")
    else:
        raise GuideError(f"canal_polylines[{idx}]: định dạng polyline ống thần kinh không hợp lệ")

    with np.errstate(over="ignore", invalid="ignore"):
        seg_vecs = np.diff(pts, axis=0)
    if not np.all(np.isfinite(seg_vecs)):
        raise GuideError(f"canal_polylines[{idx}]: hiệu tọa độ đoạn thẳng tràn số (không hữu hạn)")
    seg_scale = np.max(np.abs(seg_vecs), axis=1)
    if np.any(seg_scale <= 0.0):
        raise GuideError(f"canal_polylines[{idx}]: chứa đoạn thẳng suy biến (hai điểm liên tiếp trùng nhau)")
    seg_lens = seg_scale * np.linalg.norm(seg_vecs / seg_scale[:, None], axis=1)
    if not np.all(np.isfinite(seg_lens)) or np.any(seg_lens <= _MIN_SEG_LEN_MM):
        raise GuideError(f"canal_polylines[{idx}]: chứa đoạn thẳng suy biến (hai điểm liên tiếp trùng nhau)")
    return cid, pts, seg_radii


def _classify_clearance(
    pin_id: str,
    target_kind: str,
    target_id: str,
    centerline_dist_mm: float,
    clearance_mm: float,
    threshold_mm: float,
) -> FixationPinClearanceItem:
    if not (
        math.isfinite(centerline_dist_mm)
        and math.isfinite(clearance_mm)
        and math.isfinite(threshold_mm)
    ):
        raise GuideError(f"Khoảng cách {target_kind} không hữu hạn (fail closed)")
    if centerline_dist_mm < 0.0 or threshold_mm < 0.0:
        raise GuideError(f"Khoảng cách trục hoặc ngưỡng {target_kind} không hợp lệ")
    if -_CLEARANCE_TOL_MM <= clearance_mm < 0.0:
        clearance_mm = 0.0
    margin = clearance_mm - threshold_mm
    if not math.isfinite(margin):
        raise GuideError(f"Độ dư khoảng cách {target_kind} không hữu hạn (fail closed)")
    if clearance_mm < 0.0:
        status = "COLLISION"
        passed = False
        reason = (
            f"Va chạm hình học {target_kind} ({clearance_mm:+.3f} mm < 0.000 mm, "
            f"ngưỡng yêu cầu {threshold_mm:.3f} mm)"
        )
    elif clearance_mm < threshold_mm - _CLEARANCE_TOL_MM:
        status = "BELOW_THRESHOLD"
        passed = False
        reason = (
            f"Khe hở tới {target_kind} nhỏ hơn ngưỡng ({clearance_mm:.3f} mm < {threshold_mm:.3f} mm)"
        )
    else:
        status = "PASS"
        passed = True
        reason = f"Đạt khe hở tối thiểu tới {target_kind} ({clearance_mm:.3f} mm >= {threshold_mm:.3f} mm)"
    return FixationPinClearanceItem(
        pin_id=pin_id,
        target_kind=target_kind,
        target_id=target_id,
        clearance_mm=float(clearance_mm),
        threshold_mm=float(threshold_mm),
        margin_mm=float(margin),
        passed=passed,
        status=status,
        centerline_distance_mm=float(centerline_dist_mm),
        reason=reason,
    )


def _validate_root_runtime(item: object, idx: int) -> Tuple[str, np.ndarray, np.ndarray]:
    """Trích ``(root_id, points[N>=2, 3], seg_radii[N-1])`` fail-closed cho mỗi chân răng đích.

    Enforces strictly exclusive coordinate representation (polyline vs endpoints, no dual aliases)
    and strictly exclusive size representation (``radius_mm`` XOR ``diameter_mm``) for BOTH
    mappings and attribute objects BEFORE extracting any values.
    """
    rid = f"root_{idx}"
    _poly_keys = ("points", "points_lps", "centerline_lps", "polyline_lps")
    _end_keys = ("crown_lps", "coronal_lps", "apex_lps")

    if isinstance(item, Mapping):
        present_poly = [k for k in _poly_keys if k in item]
        present_end = [k for k in _end_keys if k in item]
        if present_poly and present_end:
            raise GuideError(f"root_targets[{idx}]: không trộn lẫn biểu diễn endpoints và polyline")
        if len(present_poly) > 1:
            raise GuideError(
                f"root_targets[{idx}]: xung đột nhiều khóa tọa độ polyline ({', '.join(present_poly)})"
            )
        has_r = "radius_mm" in item
        has_d = "diameter_mm" in item
        if has_r and has_d:
            raise GuideError(f"root_targets[{idx}]: chỉ cung cấp đúng một khóa 'radius_mm' hoặc 'diameter_mm'")
        if not has_r and not has_d:
            raise GuideError(f"root_targets[{idx}]: thiếu 'radius_mm' hoặc 'diameter_mm'")
        if "root_id" in item and "id" in item and item["root_id"] != item["id"]:
            raise GuideError(f"root_targets[{idx}]: xung đột khóa 'root_id' và 'id'")

        if present_end:
            if "crown_lps" in item and "coronal_lps" in item:
                raise GuideError(f"root_targets[{idx}]: không cung cấp đồng thời cả crown_lps và coronal_lps")
            p_top_key = "crown_lps" if "crown_lps" in item else "coronal_lps"
            if p_top_key not in item or "apex_lps" not in item:
                raise GuideError(f"root_targets[{idx}]: thiếu {p_top_key} hoặc apex_lps")
            p_top = _vec3_finite(item[p_top_key], f"root_targets[{idx}].{p_top_key}")
            p_apex = _vec3_finite(item["apex_lps"], f"root_targets[{idx}].apex_lps")
            pts = np.asarray([p_top, p_apex], dtype=np.float64)
        elif len(present_poly) == 1:
            poly_key = present_poly[0]
            if poly_key not in ("points", "points_lps"):
                raise GuideError(f"root_targets[{idx}]: khóa polyline không hỗ trợ ({poly_key!r}); dùng 'points' hoặc 'points_lps'")
            pts = _strict_points_array(item[poly_key], f"root_targets[{idx}].{poly_key}", min_points=2)
        else:
            raise GuideError(f"root_targets[{idx}]: cần đúng một khóa 'points'/'points_lps' hoặc cặp endpoints")

        if has_r:
            rad = _num(item["radius_mm"], f"root_targets[{idx}].radius_mm", positive=True)
        else:
            rad = _num(item["diameter_mm"], f"root_targets[{idx}].diameter_mm", positive=True) / 2.0
        seg_radii = np.full(pts.shape[0] - 1, rad, dtype=np.float64)
        raw_id = item.get("root_id", item.get("id"))
        if raw_id is not None:
            rid = _strict_str(raw_id, f"root_targets[{idx}].id")
    elif isinstance(item, tuple) and len(item) == 2:
        pts = _strict_points_array(item[0], f"root_targets[{idx}][0]", min_points=2)
        rad = _num(item[1], f"root_targets[{idx}][1]", positive=True)
        seg_radii = np.full(pts.shape[0] - 1, rad, dtype=np.float64)
    elif not isinstance(item, (str, bytes, list, np.ndarray, bool, np.bool_, int, float)):
        present_poly = [k for k in _poly_keys if hasattr(item, k) and getattr(item, k) is not None]
        present_end = [k for k in _end_keys if hasattr(item, k) and getattr(item, k) is not None]
        has_r = hasattr(item, "radius_mm") and getattr(item, "radius_mm") is not None
        has_d = hasattr(item, "diameter_mm") and getattr(item, "diameter_mm") is not None
        if not present_poly and not present_end:
            raise GuideError(f"root_targets[{idx}]: định dạng chân răng đích không hợp lệ")
        if present_poly and present_end:
            raise GuideError(f"root_targets[{idx}]: không trộn lẫn thuộc tính endpoints và polyline")
        if len(present_poly) > 1:
            raise GuideError(
                f"root_targets[{idx}]: xung đột nhiều thuộc tính tọa độ polyline ({', '.join(present_poly)})"
            )
        if has_r and has_d:
            raise GuideError(f"root_targets[{idx}]: chỉ cung cấp đúng một thuộc tính 'radius_mm' hoặc 'diameter_mm'")
        if not has_r and not has_d:
            raise GuideError(f"root_targets[{idx}]: thiếu thuộc tính 'radius_mm' hoặc 'diameter_mm'")
        if (
            hasattr(item, "root_id")
            and hasattr(item, "id")
            and getattr(item, "root_id") is not None
            and getattr(item, "id") is not None
            and getattr(item, "root_id") != getattr(item, "id")
        ):
            raise GuideError(f"root_targets[{idx}]: xung đột thuộc tính 'root_id' và 'id'")

        if present_end:
            if "crown_lps" in present_end and "coronal_lps" in present_end:
                raise GuideError(f"root_targets[{idx}]: không cung cấp đồng thời cả crown_lps và coronal_lps")
            p_top_key = "crown_lps" if "crown_lps" in present_end else "coronal_lps"
            if p_top_key not in present_end or "apex_lps" not in present_end:
                raise GuideError(f"root_targets[{idx}]: thiếu {p_top_key} hoặc apex_lps")
            p_top = _vec3_finite(getattr(item, p_top_key), f"root_targets[{idx}].{p_top_key}")
            p_apex = _vec3_finite(getattr(item, "apex_lps"), f"root_targets[{idx}].apex_lps")
            pts = np.asarray([p_top, p_apex], dtype=np.float64)
        else:
            poly_key = present_poly[0]
            if poly_key not in ("points", "points_lps"):
                raise GuideError(f"root_targets[{idx}]: thuộc tính polyline không hỗ trợ ({poly_key!r})")
            pts = _strict_points_array(getattr(item, poly_key), f"root_targets[{idx}].{poly_key}", min_points=2)

        if has_r:
            rad = _num(getattr(item, "radius_mm"), f"root_targets[{idx}].radius_mm", positive=True)
        else:
            rad = _num(getattr(item, "diameter_mm"), f"root_targets[{idx}].diameter_mm", positive=True) / 2.0
        seg_radii = np.full(pts.shape[0] - 1, rad, dtype=np.float64)
        raw_id = getattr(item, "root_id", None)
        if raw_id is None:
            raw_id = getattr(item, "id", None)
        if raw_id is not None:
            rid = _strict_str(raw_id, f"root_targets[{idx}].id")
    else:
        raise GuideError(f"root_targets[{idx}]: định dạng chân răng đích không hợp lệ")

    with np.errstate(over="ignore", invalid="ignore"):
        seg_vecs = np.diff(pts, axis=0)
    if not np.all(np.isfinite(seg_vecs)):
        raise GuideError(f"root_targets[{idx}]: hiệu tọa độ đoạn thẳng tràn số (không hữu hạn)")
    seg_scale = np.max(np.abs(seg_vecs), axis=1)
    if np.any(seg_scale <= 0.0):
        raise GuideError(f"root_targets[{idx}]: chứa đoạn thẳng suy biến (hai điểm liên tiếp trùng nhau)")
    seg_lens = seg_scale * np.linalg.norm(seg_vecs / seg_scale[:, None], axis=1)
    if not np.all(np.isfinite(seg_lens)) or np.any(seg_lens <= _MIN_SEG_LEN_MM):
        raise GuideError(f"root_targets[{idx}]: chứa đoạn thẳng suy biến (hai điểm liên tiếp trùng nhau)")
    return rid, pts, seg_radii


def evaluate_fixation_pin_clearances(
    pins: Sequence[FixationPinSpec],
    *,
    implants: Sequence[ImplantPlan] = (),
    sleeves: Sequence[SleevePlacement] = (),
    canal_polylines: Sequence[Any] = (),
    root_targets: Sequence[Any] = (),
    min_pin_to_implant_mm: float,
    min_pin_to_pin_mm: float,
    min_pin_to_canal_mm: float,
    min_pin_to_sleeve_mm: float,
    min_pin_to_root_clearance_mm: Optional[float] = None,
    min_bone_engagement_mm: Optional[float] = None,
    bone_mask: Any = None,
    bone_affine: Any = None,
) -> FixationPinClearanceReport:
    """Đánh giá khoảng cách 3D chính xác (bất biến SE(3) ở 1000 mm) và độ neo xương cho chốt cố định.

    Mọi ngưỡng khoảng cách lâm sàng đều bắt buộc truyền tường minh (0 ngưỡng cứng).
    Fail closed (:class:`GuideError`) với NaN/Inf/bool/np.bool_, hình học suy biến/rỗng,
    trùng ``pin_id`` hoặc ngưỡng âm. Nếu không có bất kỳ mục tiêu kiểm tra nào (0 phép đo)
    hoặc chốt vượt ngoài FOV -> trả ``UNKNOWN`` (``passed=False``, không bao giờ tự ``PASS``).
    """
    thr_imp = _num(min_pin_to_implant_mm, "min_pin_to_implant_mm", positive=False)
    thr_pin = _num(min_pin_to_pin_mm, "min_pin_to_pin_mm", positive=False)
    thr_canal = _num(min_pin_to_canal_mm, "min_pin_to_canal_mm", positive=False)
    thr_sleeve = _num(min_pin_to_sleeve_mm, "min_pin_to_sleeve_mm", positive=False)
    thr_root: Optional[float] = (
        None
        if min_pin_to_root_clearance_mm is None
        else _num(min_pin_to_root_clearance_mm, "min_pin_to_root_clearance_mm", positive=False)
    )

    bone_args = (min_bone_engagement_mm is not None, bone_mask is not None, bone_affine is not None)
    if any(bone_args) and not all(bone_args):
        raise GuideError(
            "Phải cung cấp đồng thời đủ bộ (bone_mask, bone_affine, min_bone_engagement_mm) hoặc bỏ trống cả ba"
        )
    thr_bone: Optional[float] = None
    validated_mask: Optional[np.ndarray] = None
    validated_affine: Optional[np.ndarray] = None
    if all(bone_args):
        thr_bone = _num(min_bone_engagement_mm, "min_bone_engagement_mm", positive=False)
        validated_mask, validated_affine = _validate_bone_mask(bone_mask, bone_affine)

    raw_pins = _require_sequence(pins, "pins")
    if not raw_pins:
        raise GuideError("pins: cần ít nhất 1 FixationPinSpec")
    parsed_pins = [_validate_pin_runtime(p, idx) for idx, p in enumerate(raw_pins)]
    seen_ids: set = set()
    for pid, _, _, _, _ in parsed_pins:
        if pid in seen_ids:
            raise GuideError(f"Trùng mã chốt cố định pin_id={pid!r}")
        seen_ids.add(pid)

    raw_implants = _require_sequence(implants, "implants")
    parsed_implants = [_validate_implant_runtime(imp, idx) for idx, imp in enumerate(raw_implants)]

    raw_sleeves = _require_sequence(sleeves, "sleeves")
    parsed_sleeves = [_validate_sleeve_runtime(sl, idx) for idx, sl in enumerate(raw_sleeves)]

    raw_canals = _require_sequence(canal_polylines, "canal_polylines")
    parsed_canals = [_validate_canal_runtime(cn, idx) for idx, cn in enumerate(raw_canals)]

    raw_roots = _require_sequence(root_targets, "root_targets")
    if raw_roots and thr_root is None:
        raise GuideError("Phải truyền tường minh min_pin_to_root_clearance_mm khi cung cấp root_targets")
    parsed_roots = [_validate_root_runtime(rt, idx) for idx, rt in enumerate(raw_roots)]
    seen_root_ids: set = set()
    for rid, _, _ in parsed_roots:
        if rid in seen_root_ids:
            raise GuideError(f"Trùng mã chân răng đích root_id={rid!r}")
        seen_root_ids.add(rid)

    items: List[FixationPinClearanceItem] = []

    # 1. Pin ↔ Implant (exact Fraction dispatch preserves displacement at extreme coordinates)
    for pid, p_entry, p_axis, p_rad, p_len in parsed_pins:
        for imp_id, imp_plat, imp_axis, imp_len, imp_rad in parsed_implants:
            center_d = _seg_seg_dist_endpoints(p_entry, p_axis, p_len, imp_plat, imp_axis, imp_len)
            clr = center_d - p_rad - imp_rad
            items.append(_classify_clearance(pid, "implant", imp_id, center_d, clr, thr_imp))

    # 2. Pin ↔ Pin (mỗi cặp vô hướng i < j đúng một lần)
    for i in range(len(parsed_pins)):
        pid_a, a_entry, a_axis, a_rad, a_len = parsed_pins[i]
        for j in range(i + 1, len(parsed_pins)):
            pid_b, b_entry, b_axis, b_rad, b_len = parsed_pins[j]
            center_d = _seg_seg_dist_endpoints(a_entry, a_axis, a_len, b_entry, b_axis, b_len)
            clr = center_d - a_rad - b_rad
            items.append(_classify_clearance(pid_a, "pin", pid_b, center_d, clr, thr_pin))

    # 3. Pin ↔ Guide Sleeve (thân ống + vành lip nếu có)
    for pid, p_entry, p_axis, p_rad, p_len in parsed_pins:
        for sl_id, pieces in parsed_sleeves:
            best_clr = math.inf
            best_center = math.inf
            for origin, seg_axis, seg_len, seg_rad in pieces:
                c_dist = _seg_seg_dist_endpoints(p_entry, p_axis, p_len, origin, seg_axis, seg_len)
                clr = c_dist - p_rad - seg_rad
                if clr < best_clr:
                    best_clr = clr
                    best_center = c_dist
            items.append(_classify_clearance(pid, "sleeve", sl_id, best_center, best_clr, thr_sleeve))

    # 4. Pin ↔ IAN Canal Polyline Tube
    for pid, p_entry, p_axis, p_rad, p_len in parsed_pins:
        for cid, pts, seg_radii in parsed_canals:
            best_clr = math.inf
            best_center = math.inf
            for k in range(len(seg_radii)):
                c_dist = _seg_seg_dist_polyseg(p_entry, p_axis, p_len, pts[k], pts[k + 1])
                clr = c_dist - p_rad - float(seg_radii[k])
                if clr < best_clr:
                    best_clr = clr
                    best_center = c_dist
            items.append(_classify_clearance(pid, "canal", cid, best_center, best_clr, thr_canal))

    # 4b. Pin ↔ Root Targets (chân răng kế cận, nếu có)
    if parsed_roots:
        assert thr_root is not None
        for pid, p_entry, p_axis, p_rad, p_len in parsed_pins:
            for rid, pts, seg_radii in parsed_roots:
                best_clr = math.inf
                best_center = math.inf
                for k in range(len(seg_radii)):
                    c_dist = _seg_seg_dist_polyseg(p_entry, p_axis, p_len, pts[k], pts[k + 1])
                    clr = c_dist - p_rad - float(seg_radii[k])
                    if clr < best_clr:
                        best_clr = clr
                        best_center = c_dist
                items.append(_classify_clearance(pid, "root", rid, best_center, best_clr, thr_root))

    # 5. Độ neo xương dọc trục chốt (nếu có bone_mask + bone_affine + min_bone_engagement_mm)
    if validated_mask is not None and validated_affine is not None and thr_bone is not None:
        for pid, p_entry, p_axis, _, p_len in parsed_pins:
            eng = _measure_pin_bone_engagement_mm(p_entry, p_axis, p_len, validated_mask, validated_affine)
            if eng is None:
                items.append(
                    FixationPinClearanceItem(
                        pin_id=pid,
                        target_kind="bone_engagement",
                        target_id="bone_mask",
                        clearance_mm=None,
                        threshold_mm=float(thr_bone),
                        margin_mm=None,
                        passed=False,
                        status="UNKNOWN",
                        centerline_distance_mm=None,
                        reason="Chốt cố định vượt ngoài phạm vi FOV của mask xương — không kết luận được",
                    )
                )
            elif eng < thr_bone - _CLEARANCE_TOL_MM:
                items.append(
                    FixationPinClearanceItem(
                        pin_id=pid,
                        target_kind="bone_engagement",
                        target_id="bone_mask",
                        clearance_mm=float(eng),
                        threshold_mm=float(thr_bone),
                        margin_mm=float(eng - thr_bone),
                        passed=False,
                        status="INSUFFICIENT_BONE",
                        centerline_distance_mm=None,
                        reason=f"Độ neo xương chưa đạt ngưỡng ({eng:.3f} mm < {thr_bone:.3f} mm)",
                    )
                )
            else:
                items.append(
                    FixationPinClearanceItem(
                        pin_id=pid,
                        target_kind="bone_engagement",
                        target_id="bone_mask",
                        clearance_mm=float(eng),
                        threshold_mm=float(thr_bone),
                        margin_mm=float(eng - thr_bone),
                        passed=True,
                        status="PASS",
                        centerline_distance_mm=None,
                        reason=f"Độ neo xương đạt ngưỡng ({eng:.3f} mm >= {thr_bone:.3f} mm)",
                    )
                )

    def _min_kind(kind: str) -> Optional[float]:
        vals = [it.clearance_mm for it in items if it.target_kind == kind]
        if not vals or any(v is None for v in vals):
            return None
        return float(min(v for v in vals if v is not None))

    has_collision = any(it.status == "COLLISION" for it in items)
    no_evaluated_targets = len(items) == 0
    has_unknown = no_evaluated_targets or any(it.status == "UNKNOWN" for it in items)
    passed = (not no_evaluated_targets) and (not has_unknown) and all(it.passed for it in items)
    if has_collision:
        overall = "COLLISION"
    elif has_unknown:
        overall = "UNKNOWN"
    elif not passed:
        overall = "FAIL"
    else:
        overall = "PASS"

    violations_list = [
        f"[{it.status}] {it.target_kind}: {it.reason}" for it in items if not it.passed
    ]
    if no_evaluated_targets:
        violations_list.append(
            "[UNKNOWN] no_targets: Chưa có mục tiêu kiểm tra khoảng cách hoặc độ neo xương nào được đánh giá"
        )
    violations = tuple(violations_list)
    root_manifest = tuple(
        (
            rid,
            tuple((float(pt[0]), float(pt[1]), float(pt[2])) for pt in pts),
            tuple(float(r) for r in seg_radii),
        )
        for rid, pts, seg_radii in parsed_roots
    )
    return FixationPinClearanceReport(
        pins=tuple(raw_pins),
        items=tuple(items),
        min_pin_to_implant_mm=float(thr_imp),
        min_pin_to_pin_mm=float(thr_pin),
        min_pin_to_canal_mm=float(thr_canal),
        min_pin_to_sleeve_mm=float(thr_sleeve),
        min_bone_engagement_mm=None if thr_bone is None else float(thr_bone),
        min_implant_clearance_mm=_min_kind("implant"),
        min_pin_clearance_mm=_min_kind("pin"),
        min_sleeve_clearance_mm=_min_kind("sleeve"),
        min_canal_clearance_mm=_min_kind("canal"),
        min_measured_bone_engagement_mm=_min_kind("bone_engagement"),
        has_collision=has_collision,
        has_unknown=has_unknown,
        passed=passed,
        overall_status=overall,
        violations=violations,
        min_pin_to_root_clearance_mm=None if (thr_root is None or not parsed_roots) else float(thr_root),
        min_root_clearance_mm=_min_kind("root"),
        root_target_manifest=root_manifest,
    )
