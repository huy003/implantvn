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
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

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
    except OverflowError as exc:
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
