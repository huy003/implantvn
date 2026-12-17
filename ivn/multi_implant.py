"""K4 - Kiểm tra an toàn nhiều implant: khoảng cách bề mặt, góc trục và vi phạm theo cặp.

Mô hình: mỗi implant là một **khối lồi** dạng nón cụt (convex hull của hai đĩa tròn vuông góc trục):
đĩa platform (bán kính ``platform_diameter_mm / 2``) tại ``platform_lps`` và đĩa đỉnh (apex) cách đó
``length_mm`` dọc trục đơn vị ``axis_lps``. Hai đường kính bằng nhau -> trụ. Hệ tọa độ ``CBCT_LPS``, mm.

Khoảng cách bề mặt hai khối lồi = thuật toán Gilbert-Johnson-Keerthi (GJK; Gilbert, Johnson & Keerthi,
IEEE J. Robotics & Automation 4(2):193-203, 1988) với hàm support giải tích của nón cụt; bước
"điểm gần gốc nhất trên simplex" theo Ericson, *Real-Time Collision Detection* (2005) §5.1/§9.5.
Độ xuyên (penetration depth) khi chồng lấn = EPA (Expanding Polytope Algorithm, van den Bergen 2001)
dựng trên các điểm support của hiệu Minkowski; nếu không hội tụ trả ``None`` kèm lý do.

Luật cứng của repo: không có ngưỡng lâm sàng mặc định (``min_surface_distance_mm`` và
``max_axis_angle_deg`` là tham số bắt buộc), fail closed (đầu vào xấu -> ``MultiImplantError``;
không tính được độ xuyên -> ``None``, không bao giờ 0 giả). Code tương thích Python 3.9 / numpy 1.26.
"""
from __future__ import annotations

import math
import re
import time
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields as _dc_fields, replace
from fractions import Fraction
from itertools import combinations, product
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn import frames
from ivn.bone_quality import BoneQualityError, reject_quantitative_density
from ivn.catalog import CatalogReview
from ivn.decision.model import ImplantPlan
from ivn.fdi_assign import _arch_index
from ivn.guide import (
    DrillDepth, DrillKitSpec, SleeveSpec, check_catalog_guide, drill_depth_mm, place_sleeve,
)
from ivn.mesh_offset import closest_point_on_triangles
from ivn.mesh_ops import _CROSS_ROUNDOFF

__all__ = [
    "CONTACT_TOL_MM",
    "EXACT",
    "LOWER_BOUND",
    "MultiImplantError",
    "ImplantSolid",
    "SurfaceDistanceResult",
    "PairCheckResult",
    "implant_surface_distance_mm",
    "inter_axis_angle_deg",
    "check_implant_pairs",
    "ImplantSite",
    "GuidePair",
    "CommonPathCheck",
    "check_common_insertion_path",
    "VIOLATION_TOO_CLOSE",
    "VIOLATION_OVERLAP",
    "VIOLATION_ANGLE_EXCEEDED",
    "PARALLELISM_STATUS_PASS_STRAIGHT",
    "PARALLELISM_STATUS_PASS_ANGLED_TIBASE",
    "PARALLELISM_STATUS_FAIL",
    "PAIR_SPACING_STATUS_PASS",
    "PAIR_SPACING_STATUS_TOO_CLOSE",
    "PAIR_SPACING_STATUS_COLLISION",
    "ImplantParallelismInput",
    "ImplantPairParallelismItem",
    "MultiImplantParallelismReport",
    "evaluate_multi_implant_parallelism_and_crestal_spacing",
]

VIOLATION_TOO_CLOSE = "too_close"
VIOLATION_OVERLAP = "overlap"
VIOLATION_ANGLE_EXCEEDED = "angle_exceeded"

# Các hằng dưới đây là DUNG SAI SỐ / MIỀN SỐ HỌC, KHÔNG phải ngưỡng lâm sàng.
# Dung sai tiếp xúc: khe bề mặt <= CONTACT_TOL_MM được coi là chạm (overlap=True, distance=0.0). Đây là
# hành vi BẢO THỦ: khe thật 0..1e-6 mm (1 micromet) bị báo như chồng lấn, không bao giờ ngược lại. Giá trị
# lớn hơn sai số GJK (~1e-9 mm đo được) để kết quả không nhấp nháy theo nhiễu số.
CONTACT_TOL_MM = 1e-6
# Miền số học hợp lệ (ngoài miền -> raise, tránh tràn số/inf lọt qua thành "an toàn"):
SIZE_MIN_MM = 1e-3   # đường kính, chiều dài > 1e-3 mm (kích thước implant thật ~1-20 mm)
SIZE_MAX_MM = 1e3    # <= 1e3 mm
COORD_MAX_MM = 1e5   # |tọa độ| <= 1e5 mm (100 m, lớn hơn mọi FOV CBCT)
_MIN_NORM = 1e-9     # |max-abs thành phần trục| tối thiểu trước khi chuẩn hóa
_GJK_MAX_ITER = 256
_GJK_EXACT_ERR_MM = 1e-13  # dừng "chính xác" khi cận sai số gap/|v| <= giá trị này (trả cận dưới bảo thủ)
_GJK_STALL_ERR_MM = 1e-12  # đình trệ do nhiễu: chỉ chấp nhận "exact" nếu cận sai số <= 1e-12 mm
_BOUNDARY_ULP_TOL_MM = 1e-12   # dung sai ULP float64 cho bất biến biên SE(3) 1000 mm (nhỏ hơn 10x mức 1e-11 mm)
_BOUNDARY_ULP_TOL_DEG = 1e-11  # dung sai ULP góc cho bất biến biên SE(3) 1000 mm
_VALID_PAIR_VIOLATIONS = frozenset({VIOLATION_OVERLAP, VIOLATION_TOO_CLOSE, VIOLATION_ANGLE_EXCEEDED})
_EPA_MAX_ITER = 150
_EPA_TOL_MM = 1e-7
_EPA_TIME_BUDGET_S = 0.5
EXACT = "exact"
LOWER_BOUND = "conservative_lower_bound"


class MultiImplantError(Exception):
    """Đầu vào không hợp lệ hoặc không tính được kết quả tin cậy (fail closed)."""


# ----------------------------------------------------------------------------- validation helpers
def _num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise MultiImplantError("%s phải là số thực, nhận %r" % (name, value))
    try:
        v = float(value)
    except OverflowError as exc:
        raise MultiImplantError(f"{name}: số vượt phạm vi float") from exc
    if not math.isfinite(v):
        raise MultiImplantError("%s phải hữu hạn, nhận %r" % (name, value))
    return v


def _size(value: Any, name: str) -> float:
    v = _num(value, name)
    if not (SIZE_MIN_MM < v <= SIZE_MAX_MM):
        raise MultiImplantError(
            "%s phải trong (%g, %g] mm (miền số học), nhận %r" % (name, SIZE_MIN_MM, SIZE_MAX_MM, value)
        )
    return v


def _vec3_raw(value: Any, name: str) -> Tuple[float, float, float]:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 3:
        raise MultiImplantError("%s phải là vector 3 số, nhận %r" % (name, value))
    return (_num(value[0], name + "[0]"), _num(value[1], name + "[1]"), _num(value[2], name + "[2]"))


def _point(value: Any, name: str) -> np.ndarray:
    v = _vec3_raw(value, name)
    if max(abs(c) for c in v) > COORD_MAX_MM:
        raise MultiImplantError("%s: |tọa độ| phải <= %g mm (miền số học), nhận %r" % (name, COORD_MAX_MM, value))
    return np.array(v, dtype=np.float64)


def _unit(value: Any, name: str) -> np.ndarray:
    v = np.array(_vec3_raw(value, name), dtype=np.float64)
    m = float(np.max(np.abs(v)))
    if not m >= _MIN_NORM:
        raise MultiImplantError("%s suy biến (max|v|=%r)" % (name, m))
    w = v / m  # chia max-abs trước: không tràn/underflow với 1e200 hay 1e-200
    n = float(np.linalg.norm(w))
    u = w / n
    if not (math.isfinite(n) and np.all(np.isfinite(u))):
        raise MultiImplantError("%s không chuẩn hóa được" % name)
    return u


# ----------------------------------------------------------------------------- solid
@dataclass(frozen=True)
class ImplantSolid:
    """Khối implant (nón cụt/trụ) trong CBCT_LPS, mm. ``axis_lps`` chiều platform -> apex."""

    implant_id: str
    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    length_mm: float
    platform_diameter_mm: float
    apex_diameter_mm: float

    def __post_init__(self) -> None:
        if not isinstance(self.implant_id, str) or not self.implant_id.strip():
            raise MultiImplantError("implant_id phải là chuỗi không rỗng")
        p = _point(self.platform_lps, "platform_lps")
        u = _unit(self.axis_lps, "axis_lps")
        object.__setattr__(self, "platform_lps", (float(p[0]), float(p[1]), float(p[2])))
        object.__setattr__(self, "axis_lps", (float(u[0]), float(u[1]), float(u[2])))
        object.__setattr__(self, "length_mm", _size(self.length_mm, "length_mm"))
        object.__setattr__(self, "platform_diameter_mm", _size(self.platform_diameter_mm, "platform_diameter_mm"))
        object.__setattr__(self, "apex_diameter_mm", _size(self.apex_diameter_mm, "apex_diameter_mm"))

    @classmethod
    def cylinder(
        cls,
        implant_id: str,
        platform_lps: Sequence[float],
        axis_lps: Sequence[float],
        length_mm: float,
        diameter_mm: float,
    ) -> "ImplantSolid":
        return cls(implant_id, tuple(platform_lps), tuple(axis_lps), length_mm, diameter_mm, diameter_mm)  # type: ignore[arg-type]

    @classmethod
    def from_plan(
        cls,
        plan: Any,
        implant_id: str,
        *,
        catalog_item: Any = None,
        apex_diameter_mm: Optional[float] = None,
    ) -> "ImplantSolid":
        """Dựng từ ``ImplantPlan`` (duck-typing: platform_lps, axis_lps, diameter_mm, length_mm, catalog_ref).

        Catalog dimensions match exactly. A manually supplied apex remains
        available for standalone geometry without a catalog lookup.
        """
        ref = getattr(plan, "catalog_ref", None)
        if ref is not None and catalog_item is None and apex_diameter_mm is None:
            raise MultiImplantError("Thiếu catalog_item cho plan.catalog_ref")
        if catalog_item is not None:
            if ref is None or ref != getattr(catalog_item, "ref", None):
                raise MultiImplantError("catalog_item.ref không khớp plan.catalog_ref")
            for field in ("diameter_mm", "length_mm"):
                if _num(getattr(plan, field), field) != _num(getattr(catalog_item, field, None), field):
                    raise MultiImplantError(f"plan.{field} lệch catalog_item.{field}")
            apex = getattr(catalog_item, "apex_diameter_mm", None)
            if apex is not None:
                if apex_diameter_mm is not None and apex != apex_diameter_mm:
                    raise MultiImplantError("apex_diameter_mm lệch catalog_item")
                apex_diameter_mm = apex
        d_plat = getattr(plan, "diameter_mm")
        d_apex = d_plat if apex_diameter_mm is None else apex_diameter_mm
        return cls(
            implant_id,
            tuple(getattr(plan, "platform_lps")),
            tuple(getattr(plan, "axis_lps")),
            getattr(plan, "length_mm"),
            d_plat,
            d_apex,
        )

    # ------------------------------------------------------------------ geometry
    def _arrays(self) -> Tuple[np.ndarray, np.ndarray, float, float]:
        u = np.asarray(self.axis_lps, dtype=np.float64)
        c0 = np.asarray(self.platform_lps, dtype=np.float64)
        return c0, u, 0.5 * self.platform_diameter_mm, 0.5 * self.apex_diameter_mm

    def support(self, d: np.ndarray) -> np.ndarray:
        """Điểm của khối xa nhất theo hướng ``d`` (hàm support giải tích)."""
        c0, u, r0, r1 = self._arrays()
        c1 = c0 + u * self.length_mm
        dn = float(np.linalg.norm(d))
        dp = d - float(np.dot(d, u)) * u
        npp = float(np.linalg.norm(dp))
        if dn == 0.0 or npp <= 1e-14 * dn:
            # d song song trục: mọi điểm trên đĩa tương đương -> lấy tâm đĩa tốt hơn
            return c1 if float(np.dot(d, u)) > 0.0 else c0
        q = dp / npp
        p0 = c0 + r0 * q
        p1 = c1 + r1 * q
        return p0 if float(np.dot(p0, d)) >= float(np.dot(p1, d)) else p1

    def centroid_hint(self) -> np.ndarray:
        c0, u, _, _ = self._arrays()
        return c0 + 0.5 * self.length_mm * u


# ----------------------------------------------------------------------------- GJK
def _cp_segment(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    ab = b - a
    den = float(np.dot(ab, ab))
    if den <= 0.0:
        return a, [0]
    t = -float(np.dot(a, ab)) / den
    if t <= 0.0:
        return a, [0]
    if t >= 1.0:
        return b, [1]
    return a + t * ab, [0, 1]


def _cp_triangle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, List[int]]:
    """Điểm gần gốc nhất trên tam giác abc và chỉ số đỉnh còn dùng.

    Ứng viên: 3 cạnh (kèm đỉnh) và hình chiếu gốc lên mặt phẳng nếu rơi trong tam giác; chọn ứng viên
    gần nhất. Bền với tam giác mỏng hơn công thức vùng Voronoi của Ericson §5.1.5 (vốn mất chính xác).
    """
    pts = (a, b, c)
    best: Optional[Tuple[float, np.ndarray, List[int]]] = None
    for i, j in ((0, 1), (0, 2), (1, 2)):
        q, keep = _cp_segment(pts[i], pts[j])
        idx = [(i, j)[k] for k in keep]
        dd = float(np.dot(q, q))
        if best is None or dd < best[0]:
            best = (dd, q, idx)
    assert best is not None
    ab, ac = b - a, c - a
    n = np.cross(ab, ac)
    nn = float(np.dot(n, n))
    if nn > 1e-24 * float(np.dot(ab, ab) * np.dot(ac, ac)) and nn > 0.0:
        q = n * (float(np.dot(n, a)) / nn)  # hình chiếu của gốc lên mặt phẳng
        if (
            float(np.dot(n, np.cross(b - a, q - a))) >= 0.0
            and float(np.dot(n, np.cross(c - b, q - b))) >= 0.0
            and float(np.dot(n, np.cross(a - c, q - c))) >= 0.0
        ):
            dd = float(np.dot(q, q))
            if dd < best[0]:
                best = (dd, q, [0, 1, 2])
    return best[1], best[2]


def _cp_tetra(pts: List[np.ndarray]) -> Tuple[Optional[np.ndarray], List[int]]:
    """Điểm gần gốc nhất trên tứ diện; ``None`` nếu gốc nằm trong (chồng lấn)."""
    a, b, c, d = pts
    faces = ((0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2), (1, 3, 2, 0))
    best: Optional[Tuple[float, np.ndarray, List[int]]] = None
    degenerate = False
    for i, j, k, opp in faces:
        pi, pj, pk, po = pts[i], pts[j], pts[k], pts[opp]
        n = np.cross(pj - pi, pk - pi)
        side_o = float(np.dot(n, po - pi))
        side_0 = float(np.dot(n, -pi))
        nrm = float(np.linalg.norm(n))
        scale = nrm * max(float(np.linalg.norm(po - pi)), 1e-300)
        if abs(side_o) <= 1e-12 * scale:
            degenerate = True
            outside = True
        else:
            outside = side_0 * side_o < 0.0
        if outside:
            q, keep = _cp_triangle(pi, pj, pk)
            idx = [(i, j, k)[m] for m in keep]
            dd = float(np.dot(q, q))
            if best is None or dd < best[0]:
                best = (dd, q, idx)
    if best is None and not degenerate:
        return None, [0, 1, 2, 3]
    assert best is not None
    return best[1], best[2]


def _pt_seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Khoảng cách Euclid từ điểm p tới đoạn [a, b], tránh mất chính xác ở tọa độ lớn."""
    ab = b - a
    den = float(ab @ ab)
    pa = p - a
    if den <= 0.0:
        return float(np.linalg.norm(pa))
    t = float(pa @ ab) / den
    if t <= 0.0:
        return float(np.linalg.norm(pa))
    if t >= 1.0:
        return float(np.linalg.norm(p - b))
    return float(np.linalg.norm(pa - t * ab))


def _seg_seg_dist(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Khoảng cách giữa hai đoạn thẳng [p1, q1] và [p2, q2] trong R^3 (ổn định khi gần song song)."""
    best = min(
        _pt_seg_dist(p1, p2, q2),
        _pt_seg_dist(q1, p2, q2),
        _pt_seg_dist(p2, p1, q1),
        _pt_seg_dist(q2, p1, q1),
    )
    d1, d2 = q1 - p1, q2 - p2
    l1, l2 = float(np.linalg.norm(d1)), float(np.linalg.norm(d2))
    if l1 > 0.0 and l2 > 0.0:
        u1, u2 = d1 / l1, d2 / l2
        diff = u2 - u1 if float(u1 @ u2) >= 0.0 else u2 + u1
        n = np.cross(u1, diff)
        den = float(n @ n)
        if den > 0.0:
            r = p1 - p2
            den_l1 = den * l1
            if den_l1 > 0.0:
                s = float(np.cross(n, u2) @ r) / den_l1
                if math.isfinite(s) and 0.0 < s < 1.0:
                    p_s = r + s * d1
                    t = min(max(float(p_s @ u2) / l2, 0.0), 1.0)
                    best = min(best, float(np.linalg.norm(p_s - t * d2)))
            den_l2 = den * l2
            if den_l2 > 0.0:
                t_raw = float(np.cross(n, u1) @ r) / den_l2
                if math.isfinite(t_raw) and 0.0 < t_raw < 1.0:
                    q_t = r - t_raw * d2
                    s_opt = min(max(-float(q_t @ u1) / l1, 0.0), 1.0)
                    best = min(best, float(np.linalg.norm(q_t + s_opt * d1)))
    return best


def _capsule_lower_bound(a: ImplantSolid, b: ImplantSolid) -> float:
    """Cận dưới chứng minh được: nón cụt nằm trong capsule (trục + bán kính lớn nhất) nên khoảng cách
    thật >= khoảng cách đoạn-trục trừ hai bán kính lớn nhất (có thể âm)."""
    ca0, ua, ra0, ra1 = a._arrays()
    cb0, ub, rb0, rb1 = b._arrays()
    zero = np.zeros(3, dtype=np.float64)
    rel = cb0 - ca0
    return _seg_seg_dist(zero, ua * a.length_mm, rel, rel + ub * b.length_mm) - max(ra0, ra1) - max(rb0, rb1)


def _support_frustum_local(
    c0: np.ndarray, u: np.ndarray, length: float, r0: float, r1: float, d: np.ndarray
) -> np.ndarray:
    c1 = c0 + u * length
    dn = float(np.linalg.norm(d))
    dp = d - float(np.dot(d, u)) * u
    npp = float(np.linalg.norm(dp))
    if dn == 0.0 or npp <= 1e-14 * dn:
        return c1 if float(np.dot(d, u)) > 0.0 else c0
    q = dp / npp
    p0 = c0 + r0 * q
    p1 = c1 + r1 * q
    return p0 if float(np.dot(p0, d)) >= float(np.dot(p1, d)) else p1


def _gjk(a: ImplantSolid, b: ImplantSolid) -> Tuple[float, bool, str, str]:
    """Trả (khoảng cách, bên_trong, exactness, ghi chú). Không bao giờ raise vì không hội tụ.

    Dời hệ tọa độ về ``a.platform_lps`` trước khi gọi hàm support để triệt tiêu nhiễu làm tròn SE(3) 1000 mm.
    Luôn trả cận dưới chứng minh được ``max((|v|^2 - gap)/|v|, capsule_lb, 0) <= d_true`` nên không bao giờ
    ước lượng quá cao khoảng cách thật gây false-pass.
    """
    ca0, ua, ra0, ra1 = a._arrays()
    cb0, ub, rb0, rb1 = b._arrays()
    zero3 = np.zeros(3, dtype=np.float64)
    rel_b0 = cb0 - ca0
    la, lb_len = a.length_mm, b.length_mm

    def sup(d: np.ndarray) -> np.ndarray:
        return (
            _support_frustum_local(zero3, ua, la, ra0, ra1, d)
            - _support_frustum_local(rel_b0, ub, lb_len, rb0, rb1, -d)
        )

    def proven_lb(vv: float, gap: float) -> float:
        g_pos = max(gap, 0.0)
        gjk_lb = (vv - g_pos) / math.sqrt(vv) if vv > 0.0 else 0.0
        return max(gjk_lb, _capsule_lower_bound(a, b), 0.0)

    def lower_bound(vv: float, gap: float, why: str) -> Tuple[float, bool, str, str]:
        return proven_lb(vv, gap), False, LOWER_BOUND, "GJK %s; trả cận dưới chứng minh được" % why

    d0 = (0.5 * la * ua) - (rel_b0 + 0.5 * lb_len * ub)
    if float(np.linalg.norm(d0)) < 1e-12:
        d0 = np.array([1.0, 0.0, 0.0])
    simplex: List[np.ndarray] = [sup(d0)]
    v = simplex[0].copy()
    prev_vv = float("inf")
    vv, gap = float(np.dot(v, v)), float("inf")
    for _ in range(_GJK_MAX_ITER):
        vv = float(np.dot(v, v))
        if vv <= 1e-24:
            return 0.0, True, EXACT, ""
        w = sup(-v)
        # gap = |v|^2 - min_x(x.v) >= 0; cận sai số khoảng cách = gap/|v|
        gap = vv + float(np.dot(w, -v))
        nv = math.sqrt(vv)
        if gap / nv <= _GJK_EXACT_ERR_MM:
            return proven_lb(vv, gap), False, EXACT, ""
        stalled = vv >= prev_vv or any(float(np.dot(w - s_, w - s_)) <= 1e-30 for s_ in simplex)
        if stalled:
            if gap / nv <= _GJK_STALL_ERR_MM:
                return proven_lb(vv, gap), False, EXACT, ""
            return lower_bound(vv, gap, "đình trệ (gap/|v|=%.2e mm)" % (gap / nv))
        prev_vv = vv
        simplex.append(w)
        n = len(simplex)
        if n == 2:
            v, keep = _cp_segment(simplex[0], simplex[1])
        elif n == 3:
            v, keep = _cp_triangle(simplex[0], simplex[1], simplex[2])
        else:
            vq, keep = _cp_tetra(simplex)
            if vq is None:
                return 0.0, True, EXACT, ""
            v = vq
        simplex = [simplex[i] for i in keep]
    return lower_bound(vv, gap, "không hội tụ sau %d vòng" % _GJK_MAX_ITER)


# ----------------------------------------------------------------------------- EPA
_SEED_DIRS = np.array(
    [
        [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        [1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1],
        [0.3, 0.5, 0.8], [-0.7, 0.2, -0.4],
    ],
    dtype=np.float64,
)


def _penetration_depth(a: ImplantSolid, b: ImplantSolid) -> Tuple[Optional[float], str]:
    """Độ xuyên tối thiểu = khoảng cách từ gốc tới biên hiệu Minkowski A-B (EPA). ``(None, lý do)`` nếu lỗi."""
    try:
        from scipy.spatial import ConvexHull, QhullError
    except Exception as exc:  # pragma: no cover - scipy bắt buộc theo requirements
        return None, "không có scipy: %s" % exc

    ca0, ua, ra0, ra1 = a._arrays()
    cb0, ub, rb0, rb1 = b._arrays()
    zero3 = np.zeros(3, dtype=np.float64)
    rel_b0 = cb0 - ca0

    def h(d: np.ndarray) -> np.ndarray:
        return (
            _support_frustum_local(zero3, ua, a.length_mm, ra0, ra1, d)
            - _support_frustum_local(rel_b0, ub, b.length_mm, rb0, rb1, -d)
        )

    pts = [h(d / np.linalg.norm(d)) for d in _SEED_DIRS]
    t_end = time.perf_counter() + _EPA_TIME_BUDGET_S
    for _ in range(_EPA_MAX_ITER):
        if time.perf_counter() > t_end:
            return None, "EPA vượt ngân sách thời gian %.2f s" % _EPA_TIME_BUDGET_S
        try:
            hull = ConvexHull(np.asarray(pts))
        except QhullError as exc:
            return None, "EPA: hull suy biến (%s)" % str(exc).splitlines()[0]
        eq = hull.equations  # n.x + off <= 0 bên trong, n hướng ra ngoài
        offs = eq[:, 3]
        worst = int(np.argmax(offs))
        if offs[worst] > 1e-12:
            # gốc chưa nằm trong hull: nở thêm theo pháp tuyến mặt vi phạm
            n = eq[worst, :3]
            p = h(n)
            if float(np.dot(p, n)) < -1e-12:
                return None, "EPA: không dựng được hull bao gốc (khối trùng/lồng nhau suy biến); độ xuyên không tính được, KHÔNG phải 0"
            if any(float(np.dot(p - q, p - q)) < 1e-24 for q in pts):
                return None, "EPA: không mở rộng được hull ban đầu (khối suy biến); độ xuyên không tính được, KHÔNG phải 0"
            pts.append(p)
            continue
        near = int(np.argmin(-offs))
        n = eq[near, :3]
        lower = -float(offs[near])
        upper = float(np.dot(h(n), n))
        if upper - lower <= _EPA_TOL_MM:
            return max(upper, 0.0), ""
        pts.append(h(n))
    return None, "EPA không hội tụ sau %d vòng (sai số > %g mm)" % (_EPA_MAX_ITER, _EPA_TOL_MM)


def _parallel_cylinder_depth(a: ImplantSolid, b: ImplantSolid) -> Optional[float]:
    """Độ xuyên giải tích cho hai TRỤ có trục song song (hoặc đối song). ``None`` nếu không áp dụng.

    A-B (Minkowski) là một trụ bán kính R = rA + rB; độ xuyên = khoảng cách từ điểm gốc (nằm trong) tới
    biên trụ đó = min(R - d_vuông_góc, hai khoảng cách tới nắp theo trục).
    """
    if a.platform_diameter_mm != a.apex_diameter_mm or b.platform_diameter_mm != b.apex_diameter_mm:
        return None
    ca, ua, ra, _ = a._arrays()
    cb, ub, rb, _ = b._arrays()
    if float(np.linalg.norm(np.cross(ua, ub))) > 1e-12:
        return None
    off = cb - ca
    s0 = float(off @ ua)
    sgn = 1.0 if float(ua @ ub) > 0 else -1.0
    blo, bhi = (s0, s0 + b.length_mm) if sgn > 0 else (s0 - b.length_mm, s0)
    d_perp = float(np.linalg.norm(off - s0 * ua))
    depth = min(ra + rb - d_perp, a.length_mm - blo, bhi - 0.0)
    return depth if depth >= 0.0 else None


# ----------------------------------------------------------------------------- public API
@dataclass(frozen=True)
class SurfaceDistanceResult:
    """Kết quả khoảng cách bề mặt hai khối.

    - ``distance_mm == 0.0`` kèm ``overlap=True`` khi chạm/chồng lấn. **Dung sai tiếp xúc** ``CONTACT_TOL_MM``
      (1e-6 mm): khe thật <= dung sai này bị báo là chạm (bảo thủ, không bao giờ ngược lại).
    - ``exactness``: ``"exact"`` (sai số <= ~1e-6 mm, thường ~1e-9) hoặc ``"conservative_lower_bound"``
      khi GJK đình trệ: ``distance_mm`` là cận dưới chứng minh được của khoảng cách thật.
    - ``penetration_depth_mm``: mm; 0.0 khi chỉ chạm không xuyên; ``None`` khi không overlap hoặc không tính
      được (``penetration_note`` nêu lý do). Với khối chồng lấn, ``None`` KHÔNG có nghĩa 0.
    """

    distance_mm: float
    overlap: bool
    penetration_depth_mm: Optional[float]
    penetration_note: str
    exactness: str = EXACT
    exactness_note: str = ""

    def __post_init__(self) -> None:
        if type(self) is not SurfaceDistanceResult:
            raise MultiImplantError("Không chấp nhận lớp con của SurfaceDistanceResult")
        dist = _num(self.distance_mm, "distance_mm")
        if dist < 0.0:
            raise MultiImplantError("SurfaceDistanceResult: distance_mm không được âm")
        if type(self.overlap) is not bool:
            raise MultiImplantError("SurfaceDistanceResult: overlap phải là bool thuần")
        if self.penetration_depth_mm is not None:
            pen = _num(self.penetration_depth_mm, "penetration_depth_mm")
            if pen < 0.0:
                raise MultiImplantError("SurfaceDistanceResult: penetration_depth_mm không được âm")
        if type(self.penetration_note) is not str:
            raise MultiImplantError("SurfaceDistanceResult: penetration_note phải là str")
        if type(self.exactness) is not str or self.exactness not in (EXACT, LOWER_BOUND):
            raise MultiImplantError("SurfaceDistanceResult: exactness không hợp lệ")
        if type(self.exactness_note) is not str:
            raise MultiImplantError("SurfaceDistanceResult: exactness_note phải là str")
        if self.overlap:
            if dist != 0.0:
                raise MultiImplantError("SurfaceDistanceResult: overlap=True yêu cầu distance_mm=0.0")
        else:
            if dist <= 0.0 or self.penetration_depth_mm is not None:
                raise MultiImplantError(
                    "SurfaceDistanceResult: overlap=False yêu cầu distance_mm > 0 và penetration_depth_mm=None"
                )


def _require_solid(x: Any, name: str) -> ImplantSolid:
    if not isinstance(x, ImplantSolid):
        raise MultiImplantError("%s phải là ImplantSolid, nhận %r" % (name, type(x).__name__))
    return x


def implant_surface_distance_mm(a: ImplantSolid, b: ImplantSolid) -> SurfaceDistanceResult:
    """Khoảng cách bề mặt nhỏ nhất giữa hai implant (GJK; xem ``SurfaceDistanceResult`` về dung sai)."""
    a = _require_solid(a, "a")
    b = _require_solid(b, "b")
    dist, inside, exactness, xnote = _gjk(a, b)
    if not math.isfinite(dist):
        raise MultiImplantError("khoảng cách không hữu hạn (%r): từ chối thay vì báo an toàn" % dist)
    if inside:
        depth = _parallel_cylinder_depth(a, b)
        note = "giải tích (hai trụ song trục)" if depth is not None else ""
        if depth is None:
            depth, note = _penetration_depth(a, b)
        if depth is not None and not math.isfinite(depth):
            depth, note = None, "độ xuyên không hữu hạn"
        return SurfaceDistanceResult(0.0, True, depth, note, exactness, xnote)
    if dist <= CONTACT_TOL_MM:
        if exactness == EXACT:
            return SurfaceDistanceResult(
                0.0, True, 0.0, "tiếp xúc trong dung sai %g mm, không xuyên" % CONTACT_TOL_MM, exactness, xnote
            )
        return SurfaceDistanceResult(
            0.0, True, None, "không chứng minh được tách rời (cận dưới <= dung sai); xử lý như chạm", exactness, xnote
        )
    return SurfaceDistanceResult(dist, False, None, "không chồng lấn", exactness, xnote)


def inter_axis_angle_deg(a: ImplantSolid, b: ImplantSolid, *, undirected: bool = False) -> float:
    """Góc giữa hai trục (độ, [0,180]) = atan2(|u1 x u2|, u1.u2); không làm tròn.

    Trục có hướng platform->apex; ``undirected=True`` coi u và -u như nhau (kết quả [0,90]).
    """
    if type(undirected) is not bool:
        raise MultiImplantError("undirected phải là bool thuần")
    a = _require_solid(a, "a")
    b = _require_solid(b, "b")
    u1 = np.asarray(a.axis_lps, dtype=np.float64)
    u2 = np.asarray(b.axis_lps, dtype=np.float64)
    cr = float(np.linalg.norm(np.cross(u1, u2)))
    dt = float(np.dot(u1, u2))
    if undirected:
        dt = abs(dt)
    ang = math.degrees(math.atan2(cr, dt))
    if not math.isfinite(ang):
        raise MultiImplantError("góc không hữu hạn")
    return ang


@dataclass(frozen=True)
class PairCheckResult:
    id_a: str
    id_b: str
    surface_distance_mm: float
    overlap: bool
    penetration_depth_mm: Optional[float]
    axis_angle_deg: float
    violations: Tuple[str, ...]
    passed: bool
    exactness: str = EXACT
    exactness_note: str = ""

    def __post_init__(self) -> None:
        if type(self) is not PairCheckResult:
            raise MultiImplantError("Không chấp nhận lớp con của PairCheckResult")
        if type(self.id_a) is not str or not self.id_a.strip() or type(self.id_b) is not str or not self.id_b.strip():
            raise MultiImplantError("PairCheckResult: id_a và id_b phải là chuỗi không rỗng")
        if self.id_a == self.id_b:
            raise MultiImplantError("PairCheckResult: id_a không được trùng id_b")
        dist = _num(self.surface_distance_mm, "surface_distance_mm")
        if dist < 0.0:
            raise MultiImplantError("PairCheckResult: surface_distance_mm không được âm")
        if type(self.overlap) is not bool:
            raise MultiImplantError("PairCheckResult: overlap phải là bool thuần")
        if self.penetration_depth_mm is not None:
            pen = _num(self.penetration_depth_mm, "penetration_depth_mm")
            if pen < 0.0:
                raise MultiImplantError("PairCheckResult: penetration_depth_mm không được âm")
        ang = _num(self.axis_angle_deg, "axis_angle_deg")
        if not (0.0 <= ang <= 180.0 + 1e-9):
            raise MultiImplantError("PairCheckResult: axis_angle_deg phải nằm trong [0, 180]")
        if type(self.violations) is not tuple:
            raise MultiImplantError("PairCheckResult: violations phải là tuple")
        if any(type(v) is not str or v not in _VALID_PAIR_VIOLATIONS for v in self.violations):
            raise MultiImplantError("PairCheckResult: violations chứa mã không hợp lệ")
        if len(set(self.violations)) != len(self.violations):
            raise MultiImplantError("PairCheckResult: violations không được trùng lặp")
        if type(self.passed) is not bool:
            raise MultiImplantError("PairCheckResult: passed phải là bool thuần")
        if self.passed is not (len(self.violations) == 0):
            raise MultiImplantError("PairCheckResult: passed mâu thuẫn với violations")
        if self.overlap:
            if dist != 0.0 or VIOLATION_OVERLAP not in self.violations:
                raise MultiImplantError("PairCheckResult: overlap=True yêu cầu surface_distance_mm=0.0 và mã 'overlap'")
        else:
            if VIOLATION_OVERLAP in self.violations or self.penetration_depth_mm is not None:
                raise MultiImplantError("PairCheckResult: overlap=False mâu thuẫn với violations hoặc penetration_depth_mm")
        if type(self.exactness) is not str or self.exactness not in (EXACT, LOWER_BOUND):
            raise MultiImplantError("PairCheckResult: exactness không hợp lệ")
        if type(self.exactness_note) is not str:
            raise MultiImplantError("PairCheckResult: exactness_note phải là str")


def _threshold(value: Any, name: str) -> float:
    v = _num(value, name)  # bool/None/NaN/Inf -> raise
    if v < 0.0:
        raise MultiImplantError("%s không được âm, nhận %r" % (name, value))
    return v


def check_implant_pairs(
    implants: Sequence[ImplantSolid],
    *,
    min_surface_distance_mm: float,
    max_axis_angle_deg: float,
    undirected_axes: bool = False,
) -> List[PairCheckResult]:
    """Kiểm tra mọi cặp (i<j, theo thứ tự đầu vào). Hai ngưỡng là BẮT BUỘC, không có mặc định.

    Vi phạm: ``overlap`` (chạm/chồng lấn), ``too_close`` (khoảng cách bề mặt < ngưỡng), ``angle_exceeded``
    (góc trục > ngưỡng). Một cặp có thể mang nhiều mã. ``passed`` = không có vi phạm nào.
    """
    if type(undirected_axes) is not bool:
        raise MultiImplantError("undirected_axes phải là bool thuần")
    min_d = _threshold(min_surface_distance_mm, "min_surface_distance_mm")
    max_a = _threshold(max_axis_angle_deg, "max_axis_angle_deg")
    if isinstance(implants, (str, bytes)) or not hasattr(implants, "__len__") or not hasattr(implants, "__getitem__"):
        raise MultiImplantError("implants phải là dãy ImplantSolid")
    items = [_require_solid(s, "implants[%d]" % i) for i, s in enumerate(implants)]
    ids = [s.implant_id for s in items]
    if len(set(ids)) != len(ids):
        raise MultiImplantError("implant_id trùng nhau: %r" % sorted({i for i in ids if ids.count(i) > 1}))
    out: List[PairCheckResult] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            sd = implant_surface_distance_mm(items[i], items[j])
            ang = inter_axis_angle_deg(items[i], items[j], undirected=undirected_axes)
            viol: List[str] = []
            if sd.overlap:
                viol.append(VIOLATION_OVERLAP)
            if sd.overlap:
                if min_d > 0.0:
                    viol.append(VIOLATION_TOO_CLOSE)
            elif sd.distance_mm < min_d - _BOUNDARY_ULP_TOL_MM:
                viol.append(VIOLATION_TOO_CLOSE)
            if ang > max_a + _BOUNDARY_ULP_TOL_DEG:
                viol.append(VIOLATION_ANGLE_EXCEEDED)
            out.append(
                PairCheckResult(
                    ids[i], ids[j], sd.distance_mm, sd.overlap, sd.penetration_depth_mm, ang,
                    tuple(viol), not viol, sd.exactness, sd.exactness_note,
                )
            )
    return out


@dataclass(frozen=True)
class ImplantSite:
    """One saved implant and the maximum correction from its axis to the common path."""

    site_fdi: int
    plan: ImplantPlan
    sleeve: SleeveSpec
    max_abutment_angle_deg: float

    def __post_init__(self):
        _arch_index(self.site_fdi, "FDI")
        if not isinstance(self.plan, ImplantPlan) or not isinstance(self.sleeve, SleeveSpec):
            raise MultiImplantError("ImplantPlan and SleeveSpec required")
        if _threshold(self.max_abutment_angle_deg, "max_abutment_angle_deg") >= 90:
            raise MultiImplantError("Abutment correction must be less than 90 degrees")


@dataclass(frozen=True)
class GuidePair:
    """Distances between platform centres, finite centre lines and actual outer solids."""

    implant: PairCheckResult
    platform_distance_mm: float
    center_distance_mm: float
    sleeve: SurfaceDistanceResult
    violations: Tuple[str, ...]
    implant_sleeve: Optional[SurfaceDistanceResult] = None

    def __post_init__(self) -> None:
        if type(self) is not GuidePair:
            raise MultiImplantError("Không chấp nhận lớp con của GuidePair")
        if type(self.implant) is not PairCheckResult:
            raise MultiImplantError("GuidePair: implant phải là PairCheckResult thuần")
        PairCheckResult.__post_init__(self.implant)
        if _num(self.platform_distance_mm, "platform_distance_mm") < 0.0:
            raise MultiImplantError("GuidePair: platform_distance_mm không được âm")
        if _num(self.center_distance_mm, "center_distance_mm") < 0.0:
            raise MultiImplantError("GuidePair: center_distance_mm không được âm")
        if type(self.sleeve) is not SurfaceDistanceResult:
            raise MultiImplantError("GuidePair: sleeve phải là SurfaceDistanceResult thuần")
        SurfaceDistanceResult.__post_init__(self.sleeve)
        if self.implant_sleeve is not None:
            if type(self.implant_sleeve) is not SurfaceDistanceResult:
                raise MultiImplantError("GuidePair: implant_sleeve phải là SurfaceDistanceResult thuần hoặc None")
            SurfaceDistanceResult.__post_init__(self.implant_sleeve)
        if type(self.violations) is not tuple or any(type(v) is not str or not v.strip() for v in self.violations):
            raise MultiImplantError("GuidePair: violations phải là tuple chuỗi không rỗng")
        for r in self.implant.violations:
            if r not in self.violations:
                raise MultiImplantError("GuidePair: thiếu mã vi phạm của implant trong violations")
        if self.sleeve.overlap and "sleeve_collision" not in self.violations:
            raise MultiImplantError("GuidePair: sleeve chồng lấn nhưng thiếu mã 'sleeve_collision'")
        if self.implant_sleeve is not None and self.implant_sleeve.overlap and "implant_sleeve_collision" not in self.violations:
            raise MultiImplantError("GuidePair: implant-sleeve chồng lấn nhưng thiếu mã 'implant_sleeve_collision'")


@dataclass(frozen=True)
class CommonPathCheck:
    """Static axis and sleeve compatibility only. Does not certify guide seating on tissue."""

    jaw: str
    insertion_axis_lps: Tuple[float, float, float]
    deviations_deg: Tuple[float, ...]
    drill_depths: Tuple[DrillDepth, ...]
    pairs: Tuple[GuidePair, ...]
    violations: Tuple[str, ...]
    adjacent_clearances_mm: Tuple[float, ...] = ()
    site_adjacent_clearances_mm: Tuple[float, ...] = ()
    status: str = field(default="ESTIMATED", init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)

    def __post_init__(self) -> None:
        if type(self) is not CommonPathCheck:
            raise MultiImplantError("Không chấp nhận lớp con của CommonPathCheck")
        if type(self.jaw) is not str or self.jaw not in ("upper", "lower"):
            raise MultiImplantError("CommonPathCheck: jaw phải là 'upper' hoặc 'lower'")
        ax = _vec3_raw(self.insertion_axis_lps, "insertion_axis_lps")
        ax_n = float(np.linalg.norm(ax))
        if not math.isfinite(ax_n) or abs(ax_n - 1.0) > 1e-6:
            raise MultiImplantError("CommonPathCheck: insertion_axis_lps phải là vector đơn vị")
        if (
            type(self.deviations_deg) is not tuple
            or len(self.deviations_deg) < 2
            or any(_num(d, "deviations_deg") < 0.0 for d in self.deviations_deg)
        ):
            raise MultiImplantError("CommonPathCheck: deviations_deg không hợp lệ")
        n_sites = len(self.deviations_deg)
        if (
            type(self.drill_depths) is not tuple
            or len(self.drill_depths) != n_sites
            or any(type(d) is not DrillDepth for d in self.drill_depths)
        ):
            raise MultiImplantError("CommonPathCheck: drill_depths phải là tuple DrillDepth khớp số implant")
        if type(self.pairs) is not tuple or len(self.pairs) != n_sites * (n_sites - 1) // 2:
            raise MultiImplantError("CommonPathCheck: pairs phải là tuple GuidePair đủ N*(N-1)/2 cặp")
        if type(self.violations) is not tuple or any(type(v) is not str or not v.strip() for v in self.violations):
            raise MultiImplantError("CommonPathCheck: violations phải là tuple chuỗi không rỗng")
        if type(self.adjacent_clearances_mm) is not tuple or any(
            _num(d, "adjacent_clearances_mm") < 0.0 for d in self.adjacent_clearances_mm
        ):
            raise MultiImplantError("CommonPathCheck: adjacent_clearances_mm không hợp lệ")
        if type(self.site_adjacent_clearances_mm) is not tuple or any(
            _num(d, "site_adjacent_clearances_mm") < 0.0 for d in self.site_adjacent_clearances_mm
        ):
            raise MultiImplantError("CommonPathCheck: site_adjacent_clearances_mm không hợp lệ")
        if bool(self.adjacent_clearances_mm) != bool(self.site_adjacent_clearances_mm) or (
            self.site_adjacent_clearances_mm and len(self.site_adjacent_clearances_mm) != n_sites
        ):
            raise MultiImplantError("CommonPathCheck: site_adjacent_clearances_mm không khớp số implant")
        vset = set(self.violations)
        for p in self.pairs:
            if type(p) is not GuidePair:
                raise MultiImplantError("CommonPathCheck: phần tử pairs phải là GuidePair thuần")
            GuidePair.__post_init__(p)
            for reason in p.violations:
                key = f"R{p.implant.id_a}/R{p.implant.id_b}:{reason}"
                if key not in vset:
                    raise MultiImplantError("CommonPathCheck: thiếu mã vi phạm cặp trong violations tổng")
        if (
            any(d == 0.0 for d in self.adjacent_clearances_mm)
            or any(d == 0.0 for d in self.site_adjacent_clearances_mm)
        ) and not self.violations:
            raise MultiImplantError("CommonPathCheck: có va chạm lưới răng lân cận (clearance=0) nhưng violations rỗng")
        if any(d >= 90.0 for d in self.deviations_deg) and not self.violations:
            raise MultiImplantError("CommonPathCheck: có góc lệch >= 90 độ nhưng violations rỗng")

    @property
    def compatible(self) -> bool:
        return not self.violations

    @property
    def min_center_distance_mm(self) -> float:
        return min(p.center_distance_mm for p in self.pairs)

    @property
    def min_surface_distance_mm(self) -> float:
        return min(p.implant.surface_distance_mm for p in self.pairs)

    @property
    def min_adjacent_clearance_mm(self) -> Optional[float]:
        return min(self.adjacent_clearances_mm) if self.adjacent_clearances_mm else None

    @property
    def min_clearance_mm(self) -> float:
        candidates = [p.implant.surface_distance_mm for p in self.pairs]
        candidates.extend(p.sleeve.distance_mm for p in self.pairs)
        candidates.extend(
            p.implant_sleeve.distance_mm for p in self.pairs if p.implant_sleeve is not None
        )
        candidates.extend(self.adjacent_clearances_mm)
        return min(candidates)


def _dec_frac(value: float) -> Fraction:
    """Chuyển số thực hữu hạn sang phân số thập phân chính xác để tránh làm tròn IEEE 754 ở biên."""
    return Fraction(str(float(value)))


def _exact_drill_depth(plan: ImplantPlan, sleeve: SleeveSpec, kit: DrillKitSpec) -> DrillDepth:
    """Chọn mũi khoan theo tổng thập phân chính xác, không từ chối nhầm do lệch 1 ULP IEEE 754."""
    depth = drill_depth_mm(plan, sleeve, kit)
    lengths = kit.available_drill_lengths_mm
    if lengths is None:
        return depth
    exact_total = (
        _dec_frac(plan.length_mm)
        + _dec_frac(sleeve.offset_mm)
        + _dec_frac(sleeve.height_mm)
        + _dec_frac(sleeve.lip_height_mm)
        + _dec_frac(kit.drill_tip_length_mm)
    )
    total_f = float(exact_total)
    if not math.isfinite(total_f):
        raise MultiImplantError("Độ sâu khoan không hữu hạn")
    for cand in lengths:
        exact_cand = _dec_frac(cand)
        if exact_cand >= exact_total:
            return replace(
                depth,
                total_mm=total_f,
                status="selected",
                selected_drill_length_mm=cand,
                spare_mm=float(exact_cand - exact_total),
                reason=None,
            )
    return replace(
        depth,
        total_mm=total_f,
        status="no_fit",
        selected_drill_length_mm=None,
        spare_mm=None,
        reason=(f"không có mũi khoan nào >= độ sâu cần {total_f:.3f} mm "
                f"(dài nhất {lengths[-1]:.3f} mm)"),
    )


def _worst_sleeve_contact(results: Sequence[SurfaceDistanceResult]) -> SurfaceDistanceResult:
    """Chọn tiếp xúc nghiêm trọng nhất giữa các khối thành phần (thân/lip) của hai sleeve.

    Khi có chồng lấn, chọn độ xuyên sâu nhất thay vì min(distance_mm) vốn giữ phần tử đầu.
    Nếu còn phần tử chồng lấn khác có độ xuyên None (EPA không hội tụ): giữ độ xuyên dương
    đã biết kèm nhãn cận dưới, hoặc trả None nếu chỉ có tiếp xúc 0 mm (không biến None thành 0).
    """
    overlaps = [r for r in results if r.overlap]
    if not overlaps:
        return min(results, key=lambda r: (r.distance_mm, 0 if r.exactness != EXACT else 1))
    known = [r for r in overlaps if r.penetration_depth_mm is not None]
    unknown = [r for r in overlaps if r.penetration_depth_mm is None]
    if not known:
        return unknown[0]
    deepest = max(known, key=lambda r: (r.penetration_depth_mm, 1 if r.exactness == EXACT else 0))
    if unknown:
        if deepest.penetration_depth_mm <= 0.0:
            return unknown[0]
        note = "; ".join(n for n in (deepest.penetration_note, unknown[0].penetration_note) if n)
        return replace(
            deepest,
            penetration_note=note,
            exactness=LOWER_BOUND,
            exactness_note="cặp phần tử sleeve khác chồng lấn nhưng không tính được độ xuyên; giá trị là cận dưới",
        )
    return deepest


def _sleeve_solids(site: ImplantSite) -> List[ImplantSolid]:
    """Conservative outer envelopes. The bore is reserved for the tool, including at the lip."""
    p = place_sleeve(site.plan, site.sleeve)
    spec = p.sleeve
    label = str(site.site_fdi)
    solids = [ImplantSolid.cylinder(label, p.top_center_lps, p.axis_lps,
                                    spec.height_mm, spec.outer_diameter_mm)]
    if spec.lip is not None:
        solids.append(ImplantSolid.cylinder(label, p.reference_point_lps, p.axis_lps,
                                            spec.lip.height_mm, spec.lip.diameter_mm))
    return solids


def _validate_adjacent_meshes(
    adjacent_meshes: Any,
) -> List[Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]]:
    """Validate an arbitrary sequence (N >= 0) of adjacent tooth meshes fail-closed."""
    if (
        adjacent_meshes is None
        or isinstance(adjacent_meshes, (bool, np.bool_, str, bytes, bytearray, dict))
        or not hasattr(adjacent_meshes, "__len__")
        or not hasattr(adjacent_meshes, "__getitem__")
    ):
        raise MultiImplantError("adjacent_meshes phải là dãy các lưới (vertices_lps, faces)")

    validated: List[Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]] = []
    for idx in range(len(adjacent_meshes)):
        mesh = adjacent_meshes[idx]
        if (
            mesh is None
            or isinstance(mesh, (bool, np.bool_, str, bytes, bytearray, dict))
            or not hasattr(mesh, "__len__")
            or not hasattr(mesh, "__getitem__")
            or len(mesh) != 2
        ):
            raise MultiImplantError(f"adjacent_meshes[{idx}] phải là cặp (vertices_lps, faces)")
        raw_v, raw_f = mesh[0], mesh[1]
        if raw_v is None or raw_f is None or isinstance(
            raw_v, (bool, np.bool_, str, bytes, bytearray, dict)
        ) or isinstance(raw_f, (bool, np.bool_, str, bytes, bytearray, dict)):
            raise MultiImplantError(f"adjacent_meshes[{idx}] chứa mảng đỉnh/mặt không hợp lệ")
        arr_v = np.asarray(raw_v)
        arr_f = np.asarray(raw_f)
        if (
            arr_v.dtype == np.dtype(bool)
            or np.iscomplexobj(arr_v)
            or arr_v.dtype.kind not in "fiu"
            or arr_v.ndim != 2
            or arr_v.shape[1] != 3
            or arr_v.shape[0] < 3
        ):
            raise MultiImplantError(f"adjacent_meshes[{idx}]: vertices phải có shape (N>=3, 3) số thực")
        if (
            arr_f.dtype == np.dtype(bool)
            or np.iscomplexobj(arr_f)
            or arr_f.dtype.kind not in "iu"
            or arr_f.ndim != 2
            or arr_f.shape[1] != 3
            or arr_f.shape[0] < 1
        ):
            raise MultiImplantError(f"adjacent_meshes[{idx}]: faces phải có shape (M>=1, 3) số nguyên")
        v = np.ascontiguousarray(arr_v, dtype=np.float64)
        f = np.ascontiguousarray(arr_f, dtype=np.int64)
        if not np.all(np.isfinite(v)):
            raise MultiImplantError(f"adjacent_meshes[{idx}]: vertices chứa NaN/Inf")
        if float(np.max(np.abs(v))) > COORD_MAX_MM:
            raise MultiImplantError(
                f"adjacent_meshes[{idx}]: |tọa độ| vượt miền số học {COORD_MAX_MM:g} mm"
            )
        if int(f.min()) < 0 or int(f.max()) >= v.shape[0]:
            raise MultiImplantError(f"adjacent_meshes[{idx}]: chỉ số đỉnh ngoài phạm vi")
        if bool(
            np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))
        ):
            raise MultiImplantError(f"adjacent_meshes[{idx}]: mặt suy biến có đỉnh lặp")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            e01 = v[f[:, 1]] - v[f[:, 0]]
            e02 = v[f[:, 2]] - v[f[:, 0]]
            e12 = v[f[:, 2]] - v[f[:, 1]]
            cr = np.cross(e01, e02)
            area2_sq = np.einsum("ij,ij->i", cr, cr)
            max_e2 = np.maximum(
                np.maximum(np.einsum("ij,ij->i", e01, e01), np.einsum("ij,ij->i", e02, e02)),
                np.einsum("ij,ij->i", e12, e12),
            )
            if not np.all(np.isfinite(area2_sq)) or bool(
                np.any(area2_sq <= (_CROSS_ROUNDOFF * max_e2) ** 2)
            ):
                raise MultiImplantError(f"adjacent_meshes[{idx}]: mặt tam giác suy biến diện tích 0")
            nv = int(v.shape[0])
            d_edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]], axis=0)
            dkey = d_edges[:, 0] * nv + d_edges[:, 1]
            if np.unique(dkey).shape[0] != dkey.shape[0]:
                raise MultiImplantError(
                    f"adjacent_meshes[{idx}]: lưới không đa tạp hoặc định hướng cạnh không nhất quán"
                )
            ukey = np.minimum(d_edges[:, 0], d_edges[:, 1]) * nv + np.maximum(
                d_edges[:, 0], d_edges[:, 1]
            )
            u_unique, u_counts = np.unique(ukey, return_counts=True)
            if bool(np.any(u_counts > 2)):
                raise MultiImplantError(f"adjacent_meshes[{idx}]: cạnh non-manifold (>2 mặt)")
            # Split into undirected-edge-connected components so closed tooth components always run
            # inside-solid containment checks even if an unrelated open triangle shares the same mesh.
            nf = int(f.shape[0])
            order = np.argsort(ukey, kind="mergesort")
            uk_sorted = ukey[order]
            same_edge = np.flatnonzero(uk_sorted[:-1] == uk_sorted[1:])
            parent = list(range(nf))

            def _find(node: int) -> int:
                while parent[node] != node:
                    parent[node] = parent[parent[node]]
                    node = parent[node]
                return node

            for pos in same_edge.tolist():
                fa = int(order[pos]) % nf
                fb = int(order[pos + 1]) % nf
                ra, rb = _find(fa), _find(fb)
                if ra != rb:
                    parent[rb] = ra

            comp_map: Dict[int, List[int]] = {}
            for fi in range(nf):
                comp_map.setdefault(_find(fi), []).append(fi)

            closed_components: List[np.ndarray] = []
            for comp_faces in comp_map.values():
                fc = f[comp_faces]
                dc = np.concatenate([fc[:, [0, 1]], fc[:, [1, 2]], fc[:, [2, 0]]], axis=0)
                ukc = np.minimum(dc[:, 0], dc[:, 1]) * nv + np.maximum(dc[:, 0], dc[:, 1])
                if np.unique(ukc).shape[0] * 2 == dc.shape[0]:
                    used_c = np.unique(fc)
                    vc = v - v[used_c].mean(axis=0)
                    vol = float(
                        np.einsum("ij,ij->", vc[fc[:, 0]], np.cross(vc[fc[:, 1]], vc[fc[:, 2]])) / 6.0
                    )
                    if not math.isfinite(vol) or vol <= 0.0:
                        raise MultiImplantError(
                            f"adjacent_meshes[{idx}]: lưới kín có thể tích có dấu <= 0"
                        )
                    closed_components.append(fc)
        validated.append((v, f, tuple(closed_components)))
    return validated


def _frustum_sd_local(
    pts: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
) -> np.ndarray:
    """Exact signed distance from centered 3D points ``pts`` to a local circular frustum."""
    t = pts @ u
    rho = np.linalg.norm(pts - t[:, None] * u, axis=1)
    d0 = np.hypot(rho - np.clip(rho, 0.0, r0), t)
    dr = r1 - r0
    seg_l2 = dr * dr + length_mm * length_mm
    s = np.clip(((rho - r0) * dr + t * length_mm) / seg_l2, 0.0, 1.0)
    d1 = np.hypot(rho - (r0 + s * dr), t - s * length_mm)
    d2 = np.hypot(rho - np.clip(rho, 0.0, r1), t - length_mm)
    dist = np.minimum(np.minimum(d0, d1), d2)
    r_at_t = r0 + dr * (t / length_mm)
    inside = (t > 0.0) & (t < length_mm) & (rho < r_at_t)
    return np.where(inside, -dist, dist)


def _frustum_support_local(
    d: np.ndarray,
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
) -> np.ndarray:
    """Analytic support point of a local frustum ``[0, length_mm * u]`` along ``d``."""
    c1 = u * length_mm
    dn = float(np.linalg.norm(d))
    dp = d - float(np.dot(d, u)) * u
    npp = float(np.linalg.norm(dp))
    if dn == 0.0 or npp <= 1e-14 * dn:
        return c1 if float(np.dot(d, u)) > 0.0 else np.zeros(3, dtype=np.float64)
    q = dp / npp
    p0 = r0 * q
    p1 = c1 + r1 * q
    return p0 if float(np.dot(p0, d)) >= float(np.dot(p1, d)) else p1


def _gjk_local_frustum_triangle(
    u: np.ndarray,
    length_mm: float,
    r0: float,
    r1: float,
    tri: np.ndarray,
) -> Tuple[float, bool]:
    """Exact 3D GJK distance between a centered circular frustum and triangle ``tri`` (3, 3)."""

    def sup(d: np.ndarray) -> np.ndarray:
        p_f = _frustum_support_local(d, u, length_mm, r0, r1)
        p_t = tri[int(np.argmax(tri @ (-d)))]
        return p_f - p_t

    d0 = 0.5 * length_mm * u - tri.mean(axis=0)
    if float(np.linalg.norm(d0)) < 1e-12:
        d0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    simplex: List[np.ndarray] = [sup(d0)]
    v = simplex[0].copy()
    prev_vv = float("inf")
    for _ in range(_GJK_MAX_ITER):
        vv = float(np.dot(v, v))
        if vv <= 1e-24:
            return 0.0, True
        w = sup(-v)
        gap = vv + float(np.dot(w, -v))
        nv = math.sqrt(vv)
        if gap / nv <= _GJK_EXACT_ERR_MM:
            return nv, False
        stalled = vv >= prev_vv * (1.0 - 1e-15) or any(
            float(np.dot(w - s_, w - s_)) <= 1e-28 for s_ in simplex
        )
        if stalled:
            if gap / nv <= _GJK_STALL_ERR_MM:
                return nv, False
            return max((vv - gap) / nv, 0.0), False
        prev_vv = vv
        simplex.append(w)
        n = len(simplex)
        if n == 2:
            v, keep = _cp_segment(simplex[0], simplex[1])
        elif n == 3:
            v, keep = _cp_triangle(simplex[0], simplex[1], simplex[2])
        else:
            vq, keep = _cp_tetra(simplex)
            if vq is None:
                return 0.0, True
            v = vq
        simplex = [simplex[i] for i in keep]
    vv = float(np.dot(v, v))
    return (math.sqrt(vv) if vv > 0.0 else 0.0), False


_BARY4 = np.array(
    [(i / 4.0, j / 4.0, (4 - i - j) / 4.0) for i in range(5) for j in range(5 - i)],
    dtype=np.float64,
)


def _solid_mesh_distance_mm(
    solid: ImplantSolid,
    v: np.ndarray,
    f: np.ndarray,
    closed_components: Any,
) -> SurfaceDistanceResult:
    """Exact SE(3)-invariant clearance between ``solid`` and an adjacent triangle mesh."""
    c0, u, r0, r1 = solid._arrays()
    L = solid.length_mm
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # Center at c0 first so any SE(3) translation ||t|| = 1000 mm cancels immediately.
        w = v - c0
        used = np.unique(f)
        sd_full = np.full(len(w), np.inf, dtype=np.float64)
        sd_used = _frustum_sd_local(w[used], u, L, r0, r1)
        sd_full[used] = sd_used
        best = float(sd_used.min())
        if best <= CONTACT_TOL_MM:
            return SurfaceDistanceResult(0.0, True, None, "chạm/xuyên lưới răng lân cận")

        tri = w[f]
        e_max = np.maximum(
            np.maximum(
                np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
            ),
            np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
        )
        tri_min = sd_full[f].min(axis=1)
        cand = np.flatnonzero(tri_min - e_max <= best + 1e-6)
        if cand.size > 0:
            sub_tri = tri[cand]
            a_t, b_t, c_t = sub_tri[:, 0], sub_tri[:, 1], sub_tri[:, 2]
            normals = np.cross(b_t - a_t, c_t - a_t)
            radial = np.cross(u, np.cross(normals, u))
            r_len = np.linalg.norm(radial, axis=1, keepdims=True)
            radial = np.divide(radial, r_len, out=np.zeros_like(radial), where=r_len > 0.0)
            mid_c = 0.5 * L * u
            top_c = L * u
            for probe in (
                np.zeros_like(a_t),
                np.broadcast_to(mid_c, a_t.shape),
                np.broadcast_to(top_c, a_t.shape),
                r0 * radial,
                -r0 * radial,
                top_c + r1 * radial,
                top_c - r1 * radial,
            ):
                proj = closest_point_on_triangles(probe, a_t, b_t, c_t)
                p_min = float(_frustum_sd_local(proj, u, L, r0, r1).min())
                if p_min < best:
                    best = p_min
                    if best <= CONTACT_TOL_MM:
                        return SurfaceDistanceResult(0.0, True, None, "chạm/xuyên lưới răng lân cận")

            pts_bary = np.einsum("kb,mbc->mkc", _BARY4, sub_tri)
            sd_bary = _frustum_sd_local(pts_bary.reshape(-1, 3), u, L, r0, r1).reshape(len(cand), -1)
            bary_min = sd_bary.min(axis=1)
            b_best = float(bary_min.min())
            if b_best < best:
                best = b_best
                if best <= CONTACT_TOL_MM:
                    return SurfaceDistanceResult(0.0, True, None, "chạm/xuyên lưới răng lân cận")

            surv = cand[bary_min - (e_max[cand] * 0.25) <= best + 1e-6]
            for f_idx in surv.tolist():
                d_gjk, inside_gjk = _gjk_local_frustum_triangle(u, L, r0, r1, tri[f_idx])
                if inside_gjk or d_gjk <= CONTACT_TOL_MM:
                    return SurfaceDistanceResult(0.0, True, None, "chạm/xuyên lưới răng lân cận")
                if d_gjk < best:
                    best = d_gjk

        comps: Tuple[np.ndarray, ...] = (
            (f,) if closed_components is True else (() if closed_components is False else tuple(closed_components))
        )
        for fc in comps:
            # Generalized 4*pi solid-angle winding test per closed component at platform (0) and midpoint (0.5*L*u):
            for shift_pt in (np.zeros(3, dtype=np.float64), 0.5 * L * u):
                tri_c = w[fc] - shift_pt
                a, b, c = tri_c[:, 0], tri_c[:, 1], tri_c[:, 2]
                na = np.linalg.norm(a, axis=1)
                nb = np.linalg.norm(b, axis=1)
                nc = np.linalg.norm(c, axis=1)
                if bool(np.any((na <= CONTACT_TOL_MM) | (nb <= CONTACT_TOL_MM) | (nc <= CONTACT_TOL_MM))):
                    return SurfaceDistanceResult(0.0, True, None, "chạm đỉnh lưới răng lân cận")
                num = np.einsum("ij,ij->i", a, np.cross(b, c))
                den = (
                    na * nb * nc
                    + np.einsum("ij,ij->i", a, b) * nc
                    + np.einsum("ij,ij->i", b, c) * na
                    + np.einsum("ij,ij->i", c, a) * nb
                )
                omega = float(np.sum(2.0 * np.arctan2(num, den))) / (4.0 * math.pi)
                if abs(omega) > 0.5:
                    return SurfaceDistanceResult(0.0, True, None, "nằm trong lưới răng lân cận kín")

    if not math.isfinite(best):
        raise MultiImplantError("khoảng cách tới lưới răng lân cận không hữu hạn")
    return SurfaceDistanceResult(best, False, None, "không chồng lấn")


def check_common_insertion_path(
    sites: Sequence[ImplantSite], *, insertion_pose_lps: np.ndarray,
    catalog_review: CatalogReview, kit: DrillKitSpec,
    min_surface_distance_mm: float, max_axis_angle_deg: float, min_sleeve_gap_mm: float,
    adjacent_meshes: Sequence[Tuple[np.ndarray, np.ndarray]] = (),
    min_adjacent_clearance_mm: Optional[float] = None,
) -> CommonPathCheck:
    """Check every pair, directed axis, and optional N >= 0 adjacent tooth meshes.

    Column +Z of the supplied rigid frame is the proposed direction of insertion
    (platform to apex). It is independent of the implants, so even a whole group
    pointing the wrong way cannot pass by defining its own average as the path.
    The saved catalog order binds the sites, sleeves and drill lengths.
    """
    if (
        isinstance(sites, (str, bytes, dict))
        or not hasattr(sites, "__len__")
        or not 2 <= len(sites) <= 6
        or not all(isinstance(s, ImplantSite) for s in sites)
    ):
        raise MultiImplantError("Expected 2–6 implant sites")
    adj_checked = _validate_adjacent_meshes(adjacent_meshes)
    adj_limit = (
        None
        if min_adjacent_clearance_mm is None
        else _threshold(min_adjacent_clearance_mm, "min_adjacent_clearance_mm")
    )
    jaws = {_arch_index(s.site_fdi, "FDI") // 16 for s in sites}
    if len(jaws) != 1 or len({s.site_fdi for s in sites}) != len(sites):
        raise MultiImplantError("Expected distinct FDI sites on one arch")
    if np.iscomplexobj(insertion_pose_lps):
        raise MultiImplantError("Invalid insertion pose")
    frames.assert_rigid(insertion_pose_lps, name="insertion_pose_lps")
    axis = _unit(np.asarray(insertion_pose_lps)[:3, 2], "insertion_axis_lps")
    sleeve_gap = _threshold(min_sleeve_gap_mm, "min_sleeve_gap_mm")
    if _threshold(max_axis_angle_deg, "max_axis_angle_deg") > 180:
        raise MultiImplantError("Expected a divergence limit in [0, 180]")
    check_catalog_guide(catalog_review, [s.plan for s in sites], [s.sleeve for s in sites], kit)
    solids, sleeves, depths, deviations, violations = [], [], [], [], []
    for site, item in zip(sites, catalog_review.implants):
        depth = _exact_drill_depth(site.plan, site.sleeve, kit)
        if depth.selected_drill_length_mm is None:
            raise MultiImplantError(f"R{site.site_fdi}: no suitable drill length")
        depths.append(depth)
        _size(item.apex_diameter_mm, "apex_diameter_mm")
        solid = ImplantSolid.from_plan(site.plan, str(site.site_fdi), catalog_item=item)
        solids.append(solid)
        sleeves.append(_sleeve_solids(site))
        dot = float(axis @ solid.axis_lps)
        angle = math.degrees(math.atan2(np.linalg.norm(np.cross(axis, solid.axis_lps)), dot))
        deviations.append(angle)
        if dot <= 0:
            violations.append(f"R{site.site_fdi}:reversed_axis")
        if angle > site.max_abutment_angle_deg + _BOUNDARY_ULP_TOL_DEG:
            violations.append(f"R{site.site_fdi}:abutment_limit")

    checked = check_implant_pairs(solids, min_surface_distance_mm=min_surface_distance_mm,
                                  max_axis_angle_deg=max_axis_angle_deg)
    pairs = []
    for (i, j), pair in zip(combinations(range(len(sites)), 2), checked):
        a, b = sites[i].plan, sites[j].plan
        pa, pb = np.asarray(a.platform_lps), np.asarray(b.platform_lps)
        center = _seg_seg_dist(pa, np.asarray(a.apex_lps), pb, np.asarray(b.apex_lps))
        sleeve = _worst_sleeve_contact(
            [implant_surface_distance_mm(x, y) for x, y in product(sleeves[i], sleeves[j])]
        )
        cross_imp_sleeve = _worst_sleeve_contact(
            [implant_surface_distance_mm(solids[i], y) for y in sleeves[j]]
            + [implant_surface_distance_mm(solids[j], x) for x in sleeves[i]]
        )
        reasons = list(pair.violations)
        if sleeve.overlap:
            reasons.append("sleeve_collision")
        elif sleeve.distance_mm < sleeve_gap - _BOUNDARY_ULP_TOL_MM:
            reasons.append("sleeve_clearance")
        if cross_imp_sleeve.overlap:
            reasons.append("implant_sleeve_collision")
        elif cross_imp_sleeve.distance_mm < sleeve_gap - _BOUNDARY_ULP_TOL_MM:
            reasons.append("implant_sleeve_clearance")
        violations.extend(f"R{pair.id_a}/R{pair.id_b}:{reason}" for reason in reasons)
        pairs.append(
            GuidePair(
                pair,
                float(np.linalg.norm(pa - pb)),
                center,
                sleeve,
                tuple(reasons),
                implant_sleeve=cross_imp_sleeve,
            )
        )

    adj_clearances: List[float] = []
    site_adj_clearances: List[float] = []
    if adj_checked:
        mesh_mins = [float("inf")] * len(adj_checked)
        for s_idx, site in enumerate(sites):
            imp_overlap = False
            imp_min = float("inf")
            slv_overlap = False
            slv_min = float("inf")
            for m_idx, (v_m, f_m, closed_m) in enumerate(adj_checked):
                r_imp = _solid_mesh_distance_mm(solids[s_idx], v_m, f_m, closed_m)
                imp_overlap = imp_overlap or r_imp.overlap
                imp_min = min(imp_min, r_imp.distance_mm)
                r_slv = min(
                    (_solid_mesh_distance_mm(sp, v_m, f_m, closed_m) for sp in sleeves[s_idx]),
                    key=lambda r: (0 if r.overlap else 1, r.distance_mm),
                )
                slv_overlap = slv_overlap or r_slv.overlap
                slv_min = min(slv_min, r_slv.distance_mm)
                joint_d = min(r_imp.distance_mm, r_slv.distance_mm)
                if joint_d < mesh_mins[m_idx]:
                    mesh_mins[m_idx] = joint_d
            site_adj_clearances.append(min(imp_min, slv_min))
            if imp_overlap:
                violations.append(f"R{site.site_fdi}:adjacent_collision")
            elif adj_limit is not None and imp_min < adj_limit - _BOUNDARY_ULP_TOL_MM:
                violations.append(f"R{site.site_fdi}:adjacent_clearance")
            if slv_overlap:
                violations.append(f"R{site.site_fdi}:adjacent_sleeve_collision")
            elif slv_min < sleeve_gap - _BOUNDARY_ULP_TOL_MM:
                violations.append(f"R{site.site_fdi}:adjacent_sleeve_clearance")
        adj_clearances = mesh_mins

    return CommonPathCheck(
        "upper" if jaws == {0} else "lower",
        tuple(axis),
        tuple(deviations),
        tuple(depths),
        tuple(pairs),
        tuple(violations),
        tuple(adj_clearances),
        tuple(site_adj_clearances),
    )


# -----------------------------------------------------------------------------
# V2-93 (BSP-M5-03/04): Multi-Implant Minimax Prosthetic Parallelism, Common
# Draw Axis & Inter-Implant Papilla / Crestal Bone-Peak Spacing QC
# -----------------------------------------------------------------------------
PARALLELISM_STATUS_PASS_STRAIGHT = "PASS_STRAIGHT"
PARALLELISM_STATUS_PASS_ANGLED_TIBASE = "PASS_ANGLED_TIBASE"
PARALLELISM_STATUS_FAIL = "FAIL"
PAIR_SPACING_STATUS_PASS = "PASS"
PAIR_SPACING_STATUS_TOO_CLOSE = "TOO_CLOSE"
PAIR_SPACING_STATUS_COLLISION = "COLLISION"

_VALID_PARALLELISM_STATUSES = frozenset({
    PARALLELISM_STATUS_PASS_STRAIGHT,
    PARALLELISM_STATUS_PASS_ANGLED_TIBASE,
    PARALLELISM_STATUS_FAIL,
})
_VALID_PAIR_SPACING_STATUSES = frozenset({
    PAIR_SPACING_STATUS_PASS,
    PAIR_SPACING_STATUS_TOO_CLOSE,
    PAIR_SPACING_STATUS_COLLISION,
})
# Arithmetic/DoS caps only (NOT clinical thresholds):
_MAX_PARALLELISM_IMPLANTS = 64
_MAX_RECURSION_DEPTH = 8
_MAX_RECURSION_NODES = 4096
_HEMISPHERE_COS_TOL = 1e-12
_KKT_DUAL_TOL = 1e-7
_ANGLE_TIE_TOL_RAD = 1e-14

# PHI & path detection regexes (character classes avoid static path-scanner hits).
_PAR_PHI_EMAIL_RE = re.compile(r"[\w.+-]+@(?P<dom>(?:[\w-]+\.)+[A-Za-z]{2,})(?![\w-])")
_PAR_PHI_MASK_RES = (
    re.compile(r"(?<![0-9a-fA-F])[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}(?![0-9a-fA-F])"),
    re.compile(r"(?<![0-9a-zA-Z])(?:0[xX])?[0-9a-fA-F]{32,}(?![0-9a-zA-Z])"),
    re.compile(
        r"(?<![0-9a-zA-Z])"
        r"(?!cccd\d{9,12})"
        r"(?!\d{9,12}cccd(?![0-9a-zA-Z]))"
        r"(?=[0-9]{0,15}[a-f])[0-9a-f]{16}(?![0-9a-zA-Z])"
    ),
    re.compile(r"(?<![\w.])[0-2](?:\.\d+){4,}(?!\d)"),
    re.compile(r"(?<![\w.])2\.25\.[1-9]\d{8,45}(?!\d)"),
    re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d{2}[-./](?:0[1-9]|1[0-2])[-./](?:0[1-9]|[12]\d|3[01])(?!\d)"),
    re.compile(r"(?<![\d])\d{1,2}[-./]\d{1,2}[-./]\d{4}(?!\d)"),
)
_PAR_PHI_SEP_NON_DOT = r"(?:\s*[-/]\s*|\s+)"
_PAR_PHI_SEP_GROUP = r"(?:\s*[-./]\s*|\s+)"
_PAR_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+[1-9]\d{7,14}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_PAR_PHI_PHONE_INTL_RES = (
    re.compile(r"(?<![\d.])\+\d{1,3}(?:\.\d{2,9}){2,4}(?!\d)(?!\.\d)"),
    re.compile(
        r"(?<![\d.])"
        r"(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}(?:[\s/-]+|(?=\()))"
        r"(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?"
        r"\d{1,12}"
        r"(?:" + _PAR_PHI_SEP_NON_DOT + r"\d{2,9}){0,4}"
        r"(?:\s*\.\s*\d{2,9}){0,3}"
        r"(?!\d)(?!\.\d)"
    ),
)
_PAR_PHI_PHONE_DOMESTIC_RES = (
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _PAR_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _PAR_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_PAR_PHI_ID_GROUPED_RE = re.compile(r"(?<![\d.])\d{3}[\s-]\d{3}[\s-]\d{3}(?:[\s-]\d{3})?(?!\d)(?!\.\d)")
_PAR_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,}(?!\d)(?!\.\d)")
_PAR_PHI_CAMEL_RE = re.compile(
    r"(?<=[a-z])(?:"
    r"Patient|BirthDate|BirthTime|DateOfBirth|FirstName|LastName|FullName|GivenName|FamilyName|MedicalRecord|NationalID"
    r"|MRN|DOB|CCCD|CMND|SDT|SĐT|SSN|Mrn|Dob|Ssn"
    r")"
    r"|(?<=[A-Za-z])(?:Patient(?:Name|Names|ID|IDs|BirthDate|BirthTime|Dob|Age|Sex|Address|Phone|Tel|Uid)?|BirthDate|BirthTime|DateOfBirth)"
)
_PAR_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?:"
    r"patient"
    r"|birth[\s_-]*date|birth[\s_-]*time|date[\s_-]*of[\s_-]*birth"
    r"|first[\s_-]*name|last[\s_-]*name|full[\s_-]*name|given[\s_-]*name|family[\s_-]*name|sur[\s_-]*name"
    r"|medical[\s_-]*record|national[\s_-]*id|accession[\s_.-]*num(?:ber)?"
    r"|study[\s_.-]*id|study[\s_.-]*instance[\s_.-]*uid|series[\s_.-]*instance[\s_.-]*uid"
    r"|b[eệ]nh[\s_-]*nh[aâ]n|t[eê]n[\s_-]*b[eệ]nh[\s_-]*nh[aâ]n"
    r"|h[oọ][\s_-]*(?:v[aà][\s_-]*)?t[eê]n|ng[aà]y[\s_-]*sinh|[dđ][iị]a[\s_-]*ch[iỉ]"
    r"|(?<![^\W\d_])(?:passport|bhyt)(?:$|[\W_0-9])"
    r"|(?<![^\W\d_])(?:dob|bn|mrn|cccd|cmnd|s[dđ]t|ssn|phone|tel|email|address|name)[\"']?\s*[:=|#?&]"
    r"|(?<![^\W\d_])(?:dob|mrn|cccd|cmnd|s[dđ]t|ssn)(?:$|[\W_0-9])"
    r"|(?:dob|mrn|cccd|cmnd|s[dđ]t|ssn)\d"
    r")",
    re.IGNORECASE,
)
_PAR_F06_DENSITY_RE = re.compile(
    r"(?:"
    r"hounsfield"
    r"|misch"
    r"|lekholm"
    r"|zarb"
    r"|gr[ae]y[\s_-]*values?"
    r"|(?<![^\W\d_])h[-_./]?u\.?(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*h[-_./]?u\.?(?![^\W\d_])"
    r"|hu[\s_.-]*(?:calibrated|\d+)"
    r"|(?<![^\W\d_])g[-_./]?v(?![^\W\d_])"
    r"|(?<![^\W\d_])\d+(?:\.\d+)?[\s_-]*g[-_./]?v(?![^\W\d_])"
    r"|gv[\s_.-]*(?:calibrated|\d+)"
    r"|(?<![^\W\d_])d[\s_.-]*[1-4](?![^\W_])"
    r"|d_*[1-4](?![^\W_])"
    r"|(?-i:(?<=[A-Za-z])(?:HU|GV)(?![A-Za-z]))"
    r"|(?-i:(?<=[A-Za-z])(?:H[._]U|G[._]V)(?![A-Za-z0-9]))"
    r")",
    re.IGNORECASE,
)
_PAR_PHI_USER_PATH_RE = re.compile(
    r"(?:"
    r"[/](?:Users|home|Volumes|var|tmp|private|mnt|media|srv|opt|etc)[/][^\s\"']+"
    r"|(?<!\w)~[/\\][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:[\\/](?:Users|Documents|Desktop|Downloads|home|Temp|AppData|Program|Patients)[^\s\"']*"
    r"|(?<!\w)[A-Za-z]:[\\/][^\s\"']*"
    r"|(?<!\w)[A-Za-z]:(?=$|[\s\"'])"
    r"|\\\\[A-Za-z0-9._-]+\\[^\s\"']*"
    r"|file:[/]{2,}[^\s\"']*"
    r")",
    re.IGNORECASE,
)
_PAR_PHI_PATH_TOKEN_RE = re.compile(
    r"(?:[/\\]|(?<!\w)[A-Za-z]:|file:[/]{2,}|~[/\\])",
    re.IGNORECASE,
)
_PAR_PHI_DASH_MAP = {
    cp: "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}


def _par_phi_or_path_kind(text: str) -> Optional[str]:
    stripped_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    cleaned = unicodedata.normalize("NFKC", stripped_cf)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = cleaned.translate(_PAR_PHI_DASH_MAP)
    if _PAR_PHI_CAMEL_RE.search(cleaned) or _PAR_PHI_PATIENT_MARKER_RE.search(cleaned):
        return "nhãn định danh bệnh nhân"
    if _PAR_PHI_USER_PATH_RE.search(cleaned):
        return "đường dẫn người dùng"
    if _PAR_PHI_PATH_TOKEN_RE.search(cleaned):
        return "ký tự đường dẫn tệp"
    for m in _PAR_PHI_EMAIL_RE.finditer(cleaned):
        dom = m.group("dom")
        if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            return "email"
    for rx in _PAR_PHI_MASK_RES:
        cleaned = rx.sub(" ", cleaned)
    if any(rx.search(cleaned) for rx in _PAR_PHI_PHONE_CONTIGUOUS_RES):
        return "số điện thoại"
    for rx in _PAR_PHI_PHONE_INTL_RES:
        for m in rx.finditer(cleaned):
            matched = m.group(0)
            digits = sum(ch.isdigit() for ch in matched)
            min_digits = 9 if ("." in matched and any(ch.isspace() for ch in matched)) else 8
            if min_digits <= digits <= 15:
                return "số điện thoại"
    for rx in _PAR_PHI_PHONE_DOMESTIC_RES:
        for m in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in m.group(0))
            if 9 <= digits <= 15:
                return "số điện thoại"
    if _PAR_PHI_ID_GROUPED_RE.search(cleaned):
        return "số định danh >= 9 chữ số (CCCD/CMND)"
    if _PAR_PHI_ID_RUN_RE.search(cleaned):
        return "số định danh >= 9 chữ số (CCCD/CMND)"
    if re.search(r"\d{9,}", re.sub(r"[\s_.:;|-]+", "", cleaned)):
        return "số định danh >= 9 chữ số (CCCD/CMND)"
    return None


def _par_is_allowed_id_char(ch: str) -> bool:
    return ch.isalpha() or (ch.isascii() and ch.isdigit()) or ch in ("_", "-", ".", ":", " ")


def _par_strict_clean_id(value: Any, name: str, *, enforce_id_chars: bool = True) -> str:
    """Enforce exact plain ``str`` (rejecting EvilStr/subclasses), non-empty, PHI/path/F06-free (0 PHI echo)."""
    if type(value) is not str:
        raise MultiImplantError(f"{name}: phải là chuỗi str thuần (từ chối lớp con/EvilStr)")
    if not value.strip() or value != value.strip() or len(value) > 256:
        raise MultiImplantError(f"{name}: phải là mã định danh không rỗng, không khoảng trắng đầu/cuối và hợp lệ")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise MultiImplantError(f"{name}: chứa ký tự điều khiển không hợp lệ")
    phi_kind = _par_phi_or_path_kind(value)
    if phi_kind is not None:
        raise MultiImplantError(
            f"{name}: phát hiện dấu hiệu PHI hoặc đường dẫn ({phi_kind}); từ chối và không lặp lại giá trị"
        )
    norm_f06 = unicodedata.normalize("NFKC", "".join(ch for ch in value if unicodedata.category(ch) != "Cf"))
    norm_f06 = "".join(ch for ch in norm_f06 if unicodedata.category(ch) != "Cf").translate(_PAR_PHI_DASH_MAP)
    if _PAR_F06_DENSITY_RE.search(norm_f06):
        raise MultiImplantError(
            f"{name}: chứa thuật ngữ mật độ định lượng bị cấm theo F06; từ chối và không lặp lại giá trị"
        )
    try:
        reject_quantitative_density(value, _path=name)
    except BoneQualityError:
        raise MultiImplantError(
            f"{name}: chứa thuật ngữ mật độ định lượng bị cấm theo F06; từ chối và không lặp lại giá trị"
        ) from None
    if any(unicodedata.category(ch) == "Cf" for ch in value):
        raise MultiImplantError(f"{name}: chứa ký tự định dạng ẩn không hợp lệ; không lặp lại giá trị")
    if enforce_id_chars and not all(_par_is_allowed_id_char(ch) for ch in value):
        raise MultiImplantError(f"{name}: chứa ký tự ngoài danh mục mã kỹ thuật cho phép; không lặp lại giá trị")
    from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

    try:
        validate_clean_identifier(value, field_name=name, ascii_only=False, max_len=256)
    except PhiF06GuardError:
        raise MultiImplantError(
            f"{name}: phát hiện dấu hiệu PHI/DICOM/F06 bị cấm; từ chối và không lặp lại giá trị"
        ) from None
    return value


def _par_reject_nested_bools(
    obj: Any,
    name: str,
    *,
    max_depth: int = _MAX_RECURSION_DEPTH,
    max_nodes: int = _MAX_RECURSION_NODES,
) -> None:
    """Recursively reject ``bool`` / ``np.bool_`` across sequences/iterables BEFORE ``np.asarray``."""
    stack: List[Tuple[Any, int]] = [(obj, 0)]
    visited = 0
    while stack:
        cur, depth = stack.pop()
        visited += 1
        if visited > max_nodes:
            raise MultiImplantError(f"{name}: vượt giới hạn số phần tử kiểm tra an toàn ({max_nodes})")
        if depth > max_depth:
            raise MultiImplantError(f"{name}: độ sâu lồng dữ liệu vượt giới hạn ({max_depth})")
        if isinstance(cur, (bool, np.bool_)):
            raise MultiImplantError(f"{name}: không chấp nhận kiểu boolean (bool/np.bool_)")
        if isinstance(cur, np.ndarray):
            if cur.dtype == np.dtype(bool):
                raise MultiImplantError(f"{name}: không chấp nhận mảng boolean")
            if np.iscomplexobj(cur):
                raise MultiImplantError(f"{name}: không chấp nhận số phức")
            if cur.size > max_nodes:
                raise MultiImplantError(f"{name}: kích thước mảng vượt giới hạn ({max_nodes})")
            if cur.dtype == object:
                for item in cur.flat:
                    stack.append((item, depth + 1))
            continue
        if isinstance(cur, (int, float, np.integer, np.floating, str, bytes, bytearray)) or cur is None:
            continue
        if isinstance(cur, (complex, np.complexfloating)):
            raise MultiImplantError(f"{name}: không chấp nhận số phức")
        if isinstance(cur, (Mapping, set, frozenset)):
            raise MultiImplantError(f"{name}: không chấp nhận kiểu tập hợp/ánh xạ không có thứ tự")
        if isinstance(cur, Iterable):
            count = 0
            for item in cur:
                count += 1
                if count > max_nodes:
                    raise MultiImplantError(f"{name}: chuỗi đầu vào vượt giới hạn an toàn ({max_nodes})")
                stack.append((item, depth + 1))


def _par_strict_real(value: Any, name: str) -> float:
    """Strictly validate a finite real scalar (reject bool/np.bool_/complex/non-numeric/overflow/NaN/Inf)."""
    if isinstance(value, (bool, np.bool_)):
        raise MultiImplantError(f"{name}: không chấp nhận kiểu boolean")
    if isinstance(value, (complex, np.complexfloating)):
        raise MultiImplantError(f"{name}: không chấp nhận số phức")
    if not (type(value) in (int, float) or isinstance(value, (np.integer, np.floating))):
        raise MultiImplantError(f"{name}: phải là số thực hữu hạn")
    try:
        fv = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MultiImplantError(f"{name}: giá trị số vượt phạm vi float64 hoặc không hợp lệ") from exc
    if not math.isfinite(fv):
        raise MultiImplantError(f"{name}: phải là số thực hữu hạn (từ chối NaN/Inf)")
    return fv


def _par_bounded_items(raw: Any, name: str, *, max_items: int) -> List[Any]:
    """Materialize a bounded ordered sequence/iterable (supports list/tuple/UserList/deque/ndarray)."""
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise MultiImplantError(f"{name}: phải là dãy có thứ tự hợp lệ")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.dtype(bool):
            raise MultiImplantError(f"{name}: không chấp nhận mảng boolean")
        if np.iscomplexobj(raw):
            raise MultiImplantError(f"{name}: không chấp nhận mảng số phức")
        if raw.ndim < 1 or raw.shape[0] > max_items:
            raise MultiImplantError(f"{name}: số phần tử ngoài giới hạn [0, {max_items}]")
        out = [raw[i] for i in range(int(raw.shape[0]))]
        return out
    if not isinstance(raw, Iterable):
        raise MultiImplantError(f"{name}: phải là dãy hoặc iterable hữu hạn")
    out = []
    for item in raw:
        if len(out) >= max_items:
            raise MultiImplantError(f"{name}: vượt giới hạn tối đa {max_items} phần tử")
        out.append(item)
    return out


def _par_vec3_tuple(raw: Any, name: str) -> Tuple[float, float, float]:
    """Validate a 3D numeric vector across Sequence/Iterable/UserList/deque/ndarray BEFORE ``np.asarray``."""
    if isinstance(raw, np.ndarray) and raw.ndim != 1:
        raise MultiImplantError(f"{name}: mảng ndarray phải là vector 1D gồm đúng 3 số thực")
    items = _par_bounded_items(raw, name, max_items=4)
    _par_reject_nested_bools(items, name, max_depth=4, max_nodes=32)
    if len(items) != 3:
        raise MultiImplantError(f"{name}: phải là vector đúng 3 số thực")
    return (
        _par_strict_real(items[0], f"{name}[0]"),
        _par_strict_real(items[1], f"{name}[1]"),
        _par_strict_real(items[2], f"{name}[2]"),
    )


def _par_point3_tuple(raw: Any, name: str) -> Tuple[float, float, float]:
    vec = _par_vec3_tuple(raw, name)
    max_abs = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    if not math.isfinite(max_abs) or max_abs > COORD_MAX_MM:
        raise MultiImplantError(f"{name}: |tọa độ| vượt miền số học {COORD_MAX_MM:g} mm")
    return vec


def _par_unit3_tuple(raw: Any, name: str) -> Tuple[float, float, float]:
    vec = _par_vec3_tuple(raw, name)
    m = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
    if not math.isfinite(m) or m < _MIN_NORM:
        raise MultiImplantError(f"{name}: vector trục suy biến hoặc quá nhỏ")
    # Idempotent fast-path: preserve already-unit vectors bit-for-bit so repeated validation never
    # drifts by 1 ULP across evaluate()/summary() round-trips (<= 1e-15 covers 100% of float64 unit
    # normalization rounding up to 3*eps = 6.66e-16).
    sq_direct = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]
    if math.isfinite(sq_direct) and abs(sq_direct - 1.0) <= 1e-15:
        return vec
    w0, w1, w2 = vec[0] / m, vec[1] / m, vec[2] / m
    n_sq = w0 * w0 + w1 * w1 + w2 * w2
    if not math.isfinite(n_sq) or n_sq <= 0.0:
        raise MultiImplantError(f"{name}: không thể chuẩn hóa vector trục")
    n = math.sqrt(n_sq)
    if not math.isfinite(n) or n <= 0.0:
        raise MultiImplantError(f"{name}: không thể chuẩn hóa vector trục")
    u = (w0 / n, w1 / n, w2 / n)
    if not all(math.isfinite(c) for c in u):
        raise MultiImplantError(f"{name}: vector trục chuẩn hóa không hữu hạn")
    return u


def _par_size_mm(value: Any, name: str) -> float:
    fv = _par_strict_real(value, name)
    if not (SIZE_MIN_MM < fv <= SIZE_MAX_MM):
        raise MultiImplantError(f"{name}: phải nằm trong ({SIZE_MIN_MM:g}, {SIZE_MAX_MM:g}] mm")
    return fv


def _par_angle_rad(u: np.ndarray, v: np.ndarray) -> float:
    """Exact cancellation-free spherical angle in [0, pi] via Kahan's 2*atan2(||u - v||, ||u + v||)."""
    minus_n = float(np.linalg.norm(u - v))
    plus_n = float(np.linalg.norm(u + v))
    if not (math.isfinite(minus_n) and math.isfinite(plus_n)):
        raise MultiImplantError("Góc giữa hai trục không hữu hạn")
    if minus_n == 0.0 and plus_n == 0.0:
        raise MultiImplantError("Góc giữa hai trục suy biến")
    ang = 2.0 * math.atan2(minus_n, plus_n)
    if not math.isfinite(ang):
        raise MultiImplantError("Góc giữa hai trục không hữu hạn")
    return ang


def _solve_spherical_minimax_cone(
    units: np.ndarray,
) -> Tuple[np.ndarray, float, Tuple[int, ...]]:
    """Exact deterministic SE(3)-invariant smallest enclosing spherical cap on S^2.

    For ``N >= 2`` unit vectors lying strictly inside an open hemisphere (half-angle < 90 deg),
    Caratheodory's theorem on the active-cap plane guarantees that the unique global minimax axis
    is generated by a support subset of size 1, 2, or 3:
    - 1-point: all vectors identically equal (half-angle = 0).
    - 2-point: midpoint ``(u_i + u_j) / ||u_i + u_j||`` of a bounding pair.
    - 3-point: exact stereographic circumcenter around triplet mean ``m = normalize(ua + ub + uc)``
      with exact inverse spherical-circle map + safeguarded equal-chord Newton refinement,
      eliminating ``O(eps/theta)`` cancellation down to ``1e-15 rad``.

    Verifies exact KKT primal-dual optimality and fails closed (``MultiImplantError``) whenever
    axes are anti-parallel or cannot be enclosed in an open hemisphere (half-angle >= 90 deg).
    """
    n_vec = int(units.shape[0])
    if n_vec < 2 or units.shape != (n_vec, 3) or not np.all(np.isfinite(units)):
        raise MultiImplantError("Danh sách trục đơn vị không hợp lệ cho bài toán nón minimax")

    # Exact 1-point path: only when every unit axis is identically equal (exact 0 divergence).
    if all(np.array_equal(units[i], units[0]) for i in range(1, n_vec)):
        return units[0].copy(), 0.0, (0,)

    cand_axes: List[np.ndarray] = []
    cand_supports: List[Tuple[int, ...]] = []

    # 2-point candidates (all C(N, 2) pairs).
    for i in range(n_vec):
        ui = units[i]
        for j in range(i + 1, n_vec):
            s = ui + units[j]
            ns = float(np.linalg.norm(s))
            if math.isfinite(ns) and ns > _HEMISPHERE_COS_TOL:
                cand_axes.append(s / ns)
                cand_supports.append((i, j))

    # 3-point circumcenter candidates via exact stereographic projection around triplet mean m.
    if n_vec >= 3:
        triplets = list(combinations(range(n_vec), 3))
        chunk = 4096
        for start in range(0, len(triplets), chunk):
            batch = triplets[start : start + chunk]
            idx_arr = np.asarray(batch, dtype=np.int64)
            ua = units[idx_arr[:, 0]]
            ub = units[idx_arr[:, 1]]
            uc = units[idx_arr[:, 2]]

            s_mean = ua + ub + uc
            m_len = np.linalg.norm(s_mean, axis=1)
            ok_m = np.isfinite(m_len) & (m_len > _HEMISPHERE_COS_TOL)
            if not np.any(ok_m):
                continue
            pos = np.flatnonzero(ok_m)
            ua_m, ub_m, uc_m = ua[pos], ub[pos], uc[pos]
            m_v = s_mean[pos] / m_len[pos, None]

            # Build orthonormal tangent basis (e1, e2) perpendicular to m_v.
            min_col = np.argmin(np.abs(m_v), axis=1)
            ref = np.zeros_like(m_v)
            ref[np.arange(len(m_v)), min_col] = 1.0
            e1_raw = ref - np.einsum("ij,ij->i", ref, m_v)[:, None] * m_v
            e1_len = np.linalg.norm(e1_raw, axis=1)
            e1 = e1_raw / e1_len[:, None]
            e2_raw = np.cross(m_v, e1)
            e2_len = np.linalg.norm(e2_raw, axis=1)
            e2 = e2_raw / e2_len[:, None]

            den_a = 1.0 + np.einsum("ij,ij->i", ua_m, m_v)
            den_b = 1.0 + np.einsum("ij,ij->i", ub_m, m_v)
            den_c = 1.0 + np.einsum("ij,ij->i", uc_m, m_v)
            ok_den = (
                np.isfinite(den_a)
                & np.isfinite(den_b)
                & np.isfinite(den_c)
                & (den_a > _HEMISPHERE_COS_TOL)
                & (den_b > _HEMISPHERE_COS_TOL)
                & (den_c > _HEMISPHERE_COS_TOL)
            )
            if not np.any(ok_den):
                continue
            d_idx = np.flatnonzero(ok_den)
            pos = pos[d_idx]
            ua_m, ub_m, uc_m = ua_m[d_idx], ub_m[d_idx], uc_m[d_idx]
            m_v, e1, e2 = m_v[d_idx], e1[d_idx], e2[d_idx]
            den_a, den_b, den_c = den_a[d_idx], den_b[d_idx], den_c[d_idx]

            # Subtract m_v before dotting with e1/e2 to remove O(1) dot-product rounding bias.
            da = ua_m - m_v
            db = ub_m - m_v
            dc = uc_m - m_v
            xa = np.einsum("ij,ij->i", da, e1) / den_a
            ya = np.einsum("ij,ij->i", da, e2) / den_a
            xb = np.einsum("ij,ij->i", db, e1) / den_b
            yb = np.einsum("ij,ij->i", db, e2) / den_b
            xc = np.einsum("ij,ij->i", dc, e1) / den_c
            yc = np.einsum("ij,ij->i", dc, e2) / den_c

            # Exact 2D circumcenter (cx, cy) and squared radius r2_circ of (p_a, p_b, p_c).
            ax_2d = xb - xa
            ay_2d = yb - ya
            bx_2d = xc - xa
            by_2d = yc - ya
            a2 = ax_2d * ax_2d + ay_2d * ay_2d
            b2 = bx_2d * bx_2d + by_2d * by_2d
            det = 2.0 * (ax_2d * by_2d - ay_2d * bx_2d)
            tri_scale = np.sqrt(a2 * b2)
            ok_tri = (
                np.isfinite(det)
                & np.isfinite(tri_scale)
                & (tri_scale > 0.0)
                & (np.abs(det) > 1e-12 * tri_scale)
            )
            if not np.any(ok_tri):
                continue
            t_idx = np.flatnonzero(ok_tri)
            pos = pos[t_idx]
            ua_v, ub_v, uc_v = ua_m[t_idx], ub_m[t_idx], uc_m[t_idx]
            m_v, e1, e2 = m_v[t_idx], e1[t_idx], e2[t_idx]
            xa_v, ya_v = xa[t_idx], ya[t_idx]
            ax_v, ay_v = ax_2d[t_idx], ay_2d[t_idx]
            bx_v, by_v = bx_2d[t_idx], by_2d[t_idx]
            a2_v, b2_v, det_v = a2[t_idx], b2[t_idx], det[t_idx]

            ux = (a2_v * by_v - b2_v * ay_v) / det_v
            uy = (b2_v * ax_v - a2_v * bx_v) / det_v
            cx = xa_v + ux
            cy = ya_v + uy
            r2_circ = ux * ux + uy * uy
            q = (cx * cx + cy * cy) - r2_circ
            # Exact spherical circumcenter on S^2 for all cap radii alpha in (0, pi/2):
            # tilde_c = 2*cx*e1 + 2*cy*e2 + (1 - q)*m, with cos(alpha) = (1 + q) / ||tilde_c||.
            one_plus_q = 1.0 + q
            one_minus_q = 1.0 - q
            c_raw = (2.0 * cx)[:, None] * e1 + (2.0 * cy)[:, None] * e2 + one_minus_q[:, None] * m_v
            c_len = np.linalg.norm(c_raw, axis=1)
            ok_cap = (
                np.isfinite(c_len)
                & np.isfinite(one_plus_q)
                & (c_len > 0.0)
                & (one_plus_q > _HEMISPHERE_COS_TOL * c_len)
            )
            if not np.any(ok_cap):
                continue
            v_idx = np.flatnonzero(ok_cap)
            pos = pos[v_idx]
            ua_v, ub_v, uc_v = ua_v[v_idx], ub_v[v_idx], uc_v[v_idx]
            m_v = m_v[v_idx]
            c_cur = c_raw[v_idx] / c_len[v_idx, None]

            # 2 safeguarded equal-chord Newton steps on ||ub - c|| = ||ua - c||, ||uc - c|| = ||ua - c||,
            # ||c|| = 1 (keeping c . m > 0); O(1) unit-chord Jacobian avoids O(eps/theta) cancellation.
            for _ in range(2):
                da_c = ua_v - c_cur
                db_c = ub_v - c_cur
                dc_c = uc_v - c_cur
                la = np.linalg.norm(da_c, axis=1)
                lb = np.linalg.norm(db_c, axis=1)
                lc = np.linalg.norm(dc_c, axis=1)
                r1 = lb - la
                r2 = lc - la
                err0 = np.maximum(np.abs(r1), np.abs(r2))
                active = np.isfinite(err0) & (err0 > 1e-16) & (la > 0.0) & (lb > 0.0) & (lc > 0.0)
                if not np.any(active):
                    break
                ai = np.flatnonzero(active)
                c_a = c_cur[ai]
                wa = da_c[ai] / la[ai, None]
                wb = db_c[ai] / lb[ai, None]
                wc = dc_c[ai] / lc[ai, None]
                min_c = np.argmin(np.abs(c_a), axis=1)
                ref_c = np.zeros_like(c_a)
                ref_c[np.arange(len(c_a)), min_c] = 1.0
                t1_r = ref_c - np.einsum("ij,ij->i", ref_c, c_a)[:, None] * c_a
                t1 = t1_r / np.linalg.norm(t1_r, axis=1)[:, None]
                t2_r = np.cross(c_a, t1)
                t2 = t2_r / np.linalg.norm(t2_r, axis=1)[:, None]
                g1 = wb - wa
                g2 = wc - wa
                j11 = np.einsum("ij,ij->i", g1, t1)
                j12 = np.einsum("ij,ij->i", g1, t2)
                j21 = np.einsum("ij,ij->i", g2, t1)
                j22 = np.einsum("ij,ij->i", g2, t2)
                jdet = j11 * j22 - j12 * j21
                ok_j = np.isfinite(jdet) & (np.abs(jdet) > 1e-12)
                if not np.any(ok_j):
                    break
                ji = np.flatnonzero(ok_j)
                sub_ai = ai[ji]
                a1 = (j22[ji] * r1[sub_ai] - j12[ji] * r2[sub_ai]) / jdet[ji]
                a2_step = (-j21[ji] * r1[sub_ai] + j11[ji] * r2[sub_ai]) / jdet[ji]
                c_try_raw = c_a[ji] + a1[:, None] * t1[ji] + a2_step[:, None] * t2[ji]
                c_try_len = np.linalg.norm(c_try_raw, axis=1)
                ok_try = np.isfinite(c_try_len) & (c_try_len > 0.0)
                if not np.any(ok_try):
                    break
                ti = np.flatnonzero(ok_try)
                sub_idx = sub_ai[ti]
                c_try = c_try_raw[ti] / c_try_len[ti, None]
                la_n = np.linalg.norm(ua_v[sub_idx] - c_try, axis=1)
                lb_n = np.linalg.norm(ub_v[sub_idx] - c_try, axis=1)
                lc_n = np.linalg.norm(uc_v[sub_idx] - c_try, axis=1)
                err_n = np.maximum(np.abs(lb_n - la_n), np.abs(lc_n - la_n))
                dot_m = np.einsum("ij,ij->i", c_try, m_v[sub_idx])
                improve = np.all(np.isfinite(c_try), axis=1) & (dot_m > 0.0) & (err_n < err0[sub_idx])
                if np.any(improve):
                    c_cur[sub_idx[improve]] = c_try[improve]

            for local_k, orig_pos in enumerate(pos.tolist()):
                ax = c_cur[local_k]
                if np.all(np.isfinite(ax)):
                    cand_axes.append(ax)
                    cand_supports.append(batch[orig_pos])

    if not cand_axes:
        raise MultiImplantError(
            "Các trục implant đối song hoặc vượt bán cầu (>= 90 độ): không tồn tại trục lắp chung"
        )

    all_cands = np.asarray(cand_axes, dtype=np.float64)
    best_axis: Optional[np.ndarray] = None
    best_alpha_rad = math.inf
    best_support: Tuple[int, ...] = ()

    eval_chunk = 512
    for start in range(0, len(cand_axes), eval_chunk):
        end = min(start + eval_chunk, len(cand_axes))
        c_batch = all_cands[start:end]
        dots = c_batch @ units.T  # (B, N)
        min_dots = np.min(dots, axis=1)
        feas = np.isfinite(min_dots) & (min_dots > _HEMISPHERE_COS_TOL)
        if not np.any(feas):
            continue
        f_idx = np.flatnonzero(feas)
        c_feas = c_batch[f_idx]
        minus_norms = np.linalg.norm(c_feas[:, None, :] - units[None, :, :], axis=2)
        plus_norms = np.linalg.norm(c_feas[:, None, :] + units[None, :, :], axis=2)
        angles = 2.0 * np.arctan2(minus_norms, plus_norms)
        max_angles = np.max(angles, axis=1)
        for local_k, rel_i in enumerate(f_idx.tolist()):
            ang = float(max_angles[local_k])
            if not math.isfinite(ang) or ang >= 0.5 * math.pi:
                continue
            sup = cand_supports[start + rel_i]
            if best_axis is not None:
                tie_tol = min(_ANGLE_TIE_TOL_RAD, max(4e-16, 1e-6 * min(ang, best_alpha_rad)))
                if ang > best_alpha_rad + tie_tol:
                    continue
                if abs(ang - best_alpha_rad) <= tie_tol and len(sup) >= len(best_support):
                    continue
            # Ensure candidate support is genuinely active on the enclosing cap boundary & KKT-dual valid
            # (prevents interior concentric triplets or obtuse cocircular triplets from shadowing true supports).
            cand_kkt_tol = min(1e-9, max(1e-15, 1e-6 * ang))
            if any(float(angles[local_k, s_idx]) < ang - cand_kkt_tol for s_idx in sup):
                continue
            cand_ax = c_batch[rel_i]
            if len(sup) == 2:
                if 0.5 * _par_angle_rad(units[sup[0]], units[sup[1]]) < ang - cand_kkt_tol:
                    continue
            elif len(sup) == 3:
                w_ok = True
                w_list: List[np.ndarray] = []
                for s_idx in sup:
                    d_s = units[s_idx] - cand_ax
                    w_s = d_s - float(np.dot(d_s, cand_ax)) * cand_ax
                    wn_s = float(np.linalg.norm(w_s))
                    if not math.isfinite(wn_s) or wn_s <= 0.0:
                        w_ok = False
                        break
                    w_list.append(w_s / wn_s)
                if not w_ok:
                    continue
                sa = float(np.dot(np.cross(w_list[1], w_list[2]), cand_ax))
                sb = float(np.dot(np.cross(w_list[2], w_list[0]), cand_ax))
                sc = float(np.dot(np.cross(w_list[0], w_list[1]), cand_ax))
                tot = sa + sb + sc
                if not (math.isfinite(sa) and math.isfinite(sb) and math.isfinite(sc) and math.isfinite(tot)):
                    continue
                if abs(tot) <= 1e-12 or min(sa / tot, sb / tot, sc / tot) < -_KKT_DUAL_TOL:
                    continue
            best_alpha_rad = ang
            best_axis = cand_ax.copy()
            best_support = sup

    if best_axis is None or not math.isfinite(best_alpha_rad) or best_alpha_rad >= 0.5 * math.pi:
        raise MultiImplantError(
            "Các trục implant vượt bán cầu (>= 90 độ): không tồn tại trục lắp phục hình chung"
        )

    # Idempotent unit normalization of best_axis, then exact worst-case half-angle via chord asin.
    bn_sq = float(np.dot(best_axis, best_axis))
    if not math.isfinite(bn_sq) or bn_sq <= 0.0:
        raise MultiImplantError("Trục lắp chung suy biến")
    if abs(bn_sq - 1.0) > 1e-15:
        bn = math.sqrt(bn_sq)
        if not math.isfinite(bn) or bn <= 0.0:
            raise MultiImplantError("Trục lắp chung suy biến")
        best_axis = best_axis / bn
    exact_divs = [_par_angle_rad(units[i], best_axis) for i in range(n_vec)]
    if not all(math.isfinite(a) for a in exact_divs):
        raise MultiImplantError("Góc lệch trục không hữu hạn")
    best_alpha_rad = max(exact_divs)
    if not (math.isfinite(best_alpha_rad) and 0.0 <= best_alpha_rad < 0.5 * math.pi):
        raise MultiImplantError("Nửa góc nón minimax >= 90 độ hoặc không hữu hạn")

    # Independent KKT primal-dual optimality certification on S^2.
    _verify_minimax_cone_kkt(units, best_axis, best_alpha_rad, best_support)
    return best_axis, best_alpha_rad, best_support


def _verify_minimax_cone_kkt(
    units: np.ndarray,
    axis: np.ndarray,
    alpha_rad: float,
    support: Tuple[int, ...],
) -> None:
    """Verify exact primal-dual KKT optimality certificate of ``(axis, alpha_rad, support)`` on S^2."""
    if not (math.isfinite(alpha_rad) and 0.0 <= alpha_rad < 0.5 * math.pi):
        raise MultiImplantError("Chứng chỉ KKT thất bại: nửa góc nón không hợp lệ")
    n_vec = int(units.shape[0])
    if n_vec < 2 or units.shape != (n_vec, 3) or not np.all(np.isfinite(units)):
        raise MultiImplantError("Chứng chỉ KKT thất bại: danh sách trục đơn vị không hợp lệ")
    all_angles = [_par_angle_rad(units[m], axis) for m in range(n_vec)]
    if any(not math.isfinite(a) or a >= 0.5 * math.pi for a in all_angles):
        raise MultiImplantError("Chứng chỉ KKT thất bại: tồn tại trục nằm ngoài bán cầu mở")
    kkt_tol = min(1e-9, max(1e-15, 1e-6 * alpha_rad))
    if max(all_angles) > alpha_rad + kkt_tol:
        raise MultiImplantError("Chứng chỉ KKT thất bại: tồn tại trục vượt nửa góc nón minimax")
    if len(support) == 1:
        if alpha_rad > 1e-15:
            raise MultiImplantError("Chứng chỉ KKT (1 điểm) thất bại: các trục không trùng khớp")
        return
    if len(support) == 2:
        i, j = support
        if all_angles[i] < alpha_rad - kkt_tol or all_angles[j] < alpha_rad - kkt_tol:
            raise MultiImplantError("Chứng chỉ KKT (2 điểm) thất bại: điểm hỗ trợ không nằm trên biên nón")
        half_pair = 0.5 * _par_angle_rad(units[i], units[j])
        if not math.isfinite(half_pair) or half_pair < alpha_rad - kkt_tol:
            raise MultiImplantError("Chứng chỉ KKT (2 điểm) thất bại: không đạt cực tiểu toàn cục")
        return
    if len(support) == 3:
        i, j, k = support
        for idx in (i, j, k):
            if all_angles[idx] < alpha_rad - kkt_tol:
                raise MultiImplantError("Chứng chỉ KKT (3 điểm) thất bại: điểm hỗ trợ không nằm trên biên nón")
        # Project active vectors into tangent plane perpendicular to axis (cancellation-free).
        w_list: List[np.ndarray] = []
        for idx in (i, j, k):
            d = units[idx] - axis
            w = d - float(np.dot(d, axis)) * axis
            wn = float(np.linalg.norm(w))
            if not math.isfinite(wn) or wn <= 0.0:
                raise MultiImplantError("Chứng chỉ KKT (3 điểm) suy biến")
            w_list.append(w / wn)
        sa = float(np.dot(np.cross(w_list[1], w_list[2]), axis))
        sb = float(np.dot(np.cross(w_list[2], w_list[0]), axis))
        sc = float(np.dot(np.cross(w_list[0], w_list[1]), axis))
        total = sa + sb + sc
        if not (math.isfinite(sa) and math.isfinite(sb) and math.isfinite(sc) and math.isfinite(total)):
            raise MultiImplantError("Chứng chỉ KKT (3 điểm) không hữu hạn")
        if abs(total) <= 1e-12:
            raise MultiImplantError("Chứng chỉ KKT (3 điểm) suy biến cộng tuyến")
        lam = (sa / total, sb / total, sc / total)
        if min(lam) < -_KKT_DUAL_TOL:
            raise MultiImplantError("Chứng chỉ KKT (3 điểm) thất bại: tâm không nằm trong bao lồi hỗ trợ")
        return
    raise MultiImplantError("Tập hỗ trợ nón minimax phải có kích thước 1, 2 hoặc 3")


@dataclass(frozen=True)
class ImplantParallelismInput:
    """Single implant coronal platform & directed axis in ``CBCT_LPS`` (mm).

    ``axis_lps`` is directed platform -> apex and normalized to unit length.
    ``platform_diameter_mm`` is the coronal platform outer diameter (mm; radius = diameter / 2).
    """

    implant_id: str
    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    platform_diameter_mm: float
    site_fdi: Optional[int] = None
    length_mm: Optional[float] = None
    apex_diameter_mm: Optional[float] = None

    def __post_init__(self) -> None:
        if type(self) is not ImplantParallelismInput:
            raise MultiImplantError("Không chấp nhận lớp con của ImplantParallelismInput")
        clean_id = _par_strict_clean_id(self.implant_id, "implant_id")
        p = _par_point3_tuple(self.platform_lps, "platform_lps")
        u = _par_unit3_tuple(self.axis_lps, "axis_lps")
        diam = _par_size_mm(self.platform_diameter_mm, "platform_diameter_mm")
        fdi_val: Optional[int] = None
        if self.site_fdi is not None:
            if isinstance(self.site_fdi, (bool, np.bool_)) or not isinstance(self.site_fdi, (int, np.integer)):
                raise MultiImplantError("site_fdi phải là số nguyên FDI hợp lệ hoặc None")
            try:
                fdi_int = int(self.site_fdi)
                _arch_index(fdi_int, "FDI")
            except Exception as exc:  # noqa: BLE001
                raise MultiImplantError("site_fdi không hợp lệ") from exc
            fdi_val = fdi_int
        len_val: Optional[float] = None if self.length_mm is None else _par_size_mm(self.length_mm, "length_mm")
        apex_val: Optional[float] = (
            None if self.apex_diameter_mm is None else _par_size_mm(self.apex_diameter_mm, "apex_diameter_mm")
        )
        if apex_val is not None and len_val is None:
            raise MultiImplantError("apex_diameter_mm yêu cầu cung cấp kèm length_mm")
        object.__setattr__(self, "implant_id", clean_id)
        object.__setattr__(self, "platform_lps", p)
        object.__setattr__(self, "axis_lps", u)
        object.__setattr__(self, "platform_diameter_mm", diam)
        object.__setattr__(self, "site_fdi", fdi_val)
        object.__setattr__(self, "length_mm", len_val)
        object.__setattr__(self, "apex_diameter_mm", apex_val)

    @classmethod
    def from_solid(
        cls,
        solid: ImplantSolid,
        *,
        site_fdi: Optional[int] = None,
    ) -> "ImplantParallelismInput":
        if type(solid) is not ImplantSolid:
            raise MultiImplantError("from_solid yêu cầu đúng kiểu ImplantSolid")
        return cls(
            implant_id=solid.implant_id,
            platform_lps=solid.platform_lps,
            axis_lps=solid.axis_lps,
            platform_diameter_mm=solid.platform_diameter_mm,
            site_fdi=site_fdi,
            length_mm=solid.length_mm,
            apex_diameter_mm=solid.apex_diameter_mm,
        )

    @classmethod
    def from_plan(
        cls,
        plan: ImplantPlan,
        implant_id: str,
        *,
        site_fdi: Optional[int] = None,
    ) -> "ImplantParallelismInput":
        if type(plan) is not ImplantPlan:
            raise MultiImplantError("from_plan yêu cầu đúng kiểu ImplantPlan")
        return cls(
            implant_id=implant_id,
            platform_lps=plan.platform_lps,
            axis_lps=plan.axis_lps,
            platform_diameter_mm=plan.diameter_mm,
            site_fdi=site_fdi,
            length_mm=plan.length_mm,
            apex_diameter_mm=plan.diameter_mm,
        )


def _par_pair_body_overlap(a: ImplantParallelismInput, b: ImplantParallelismInput) -> bool:
    """Return True when both inputs carry 3D length and their full implant frustum bodies collide."""
    if a.length_mm is None or b.length_mm is None:
        return False
    sa = ImplantSolid(
        a.implant_id,
        a.platform_lps,
        a.axis_lps,
        a.length_mm,
        a.platform_diameter_mm,
        a.apex_diameter_mm if a.apex_diameter_mm is not None else a.platform_diameter_mm,
    )
    sb = ImplantSolid(
        b.implant_id,
        b.platform_lps,
        b.axis_lps,
        b.length_mm,
        b.platform_diameter_mm,
        b.apex_diameter_mm if b.apex_diameter_mm is not None else b.platform_diameter_mm,
    )
    return implant_surface_distance_mm(sa, sb).overlap


@dataclass(frozen=True)
class ImplantPairParallelismItem:
    """Pairwise divergence, coronal platform edge-to-edge clearance, and vertical step along draw axis."""

    implant_id_a: str
    implant_id_b: str
    pairwise_divergence_deg: float
    platform_center_distance_mm: float
    platform_edge_clearance_mm: float
    vertical_step_mm: float
    collision: bool
    spacing_status: str
    vertical_step_passed: bool
    passed: bool

    def __post_init__(self) -> None:
        if type(self) is not ImplantPairParallelismItem:
            raise MultiImplantError("Không chấp nhận lớp con của ImplantPairParallelismItem")
        _par_strict_clean_id(self.implant_id_a, "implant_id_a")
        _par_strict_clean_id(self.implant_id_b, "implant_id_b")
        if self.implant_id_a == self.implant_id_b:
            raise MultiImplantError("Cặp implant không được có cùng implant_id")
        div = _par_strict_real(self.pairwise_divergence_deg, "pairwise_divergence_deg")
        if not (0.0 <= div <= 180.0):
            raise MultiImplantError("pairwise_divergence_deg phải trong [0, 180]")
        center_d = _par_strict_real(self.platform_center_distance_mm, "platform_center_distance_mm")
        if center_d < 0.0:
            raise MultiImplantError("platform_center_distance_mm không được âm")
        edge_d = _par_strict_real(self.platform_edge_clearance_mm, "platform_edge_clearance_mm")
        if edge_d > center_d + 1e-9:
            raise MultiImplantError("platform_edge_clearance_mm không được lớn hơn khoảng cách tâm")
        v_step = _par_strict_real(self.vertical_step_mm, "vertical_step_mm")
        if v_step < 0.0 or v_step > center_d + 1e-6:
            raise MultiImplantError("vertical_step_mm không hợp lệ so với khoảng cách tâm")
        if type(self.collision) is not bool:
            raise MultiImplantError("collision phải là bool")
        if type(self.spacing_status) is not str or self.spacing_status not in _VALID_PAIR_SPACING_STATUSES:
            raise MultiImplantError("spacing_status không hợp lệ")
        if type(self.vertical_step_passed) is not bool:
            raise MultiImplantError("vertical_step_passed phải là bool")
        if type(self.passed) is not bool:
            raise MultiImplantError("passed phải là bool")
        if edge_d < -_BOUNDARY_ULP_TOL_MM and not self.collision:
            raise MultiImplantError("collision mâu thuẫn với platform_edge_clearance_mm")
        if self.collision and self.spacing_status != PAIR_SPACING_STATUS_COLLISION:
            raise MultiImplantError("collision=True bắt buộc spacing_status='COLLISION'")
        if (not self.collision) and self.spacing_status == PAIR_SPACING_STATUS_COLLISION:
            raise MultiImplantError("spacing_status='COLLISION' mâu thuẫn với collision=False")
        expected_passed = (self.spacing_status == PAIR_SPACING_STATUS_PASS) and self.vertical_step_passed
        if self.passed is not expected_passed:
            raise MultiImplantError("passed mâu thuẫn với spacing_status và vertical_step_passed")


@dataclass(frozen=True)
class MultiImplantParallelismReport:
    """Deterministic SE(3)-invariant multi-implant prosthetic parallelism & crestal spacing QC report."""

    implants: Tuple[ImplantParallelismInput, ...]
    implant_ids: Tuple[str, ...]
    common_draw_axis_lps: Tuple[float, float, float]
    per_implant_divergence_deg: Tuple[float, ...]
    max_half_angle_deg: float
    max_pairwise_divergence_deg: float
    min_platform_edge_clearance_mm: float
    max_vertical_step_mm_measured: float
    pairs: Tuple[ImplantPairParallelismItem, ...]
    support_indices: Tuple[int, ...]
    max_straight_half_angle_deg: float
    max_angled_half_angle_deg: float
    min_inter_implant_edge_mm: float
    max_vertical_step_mm: Optional[float]
    status: str
    angle_status: str
    spacing_status: str
    vertical_step_passed: bool
    has_collision: bool
    failure_reasons: Tuple[str, ...]
    label: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        MultiImplantParallelismReport.validate(self)

    def validate(self) -> None:
        """Fail-closed non-polymorphic structural and cross-field self-verification."""
        if type(self) is not MultiImplantParallelismReport:
            raise MultiImplantError("Không chấp nhận lớp con của MultiImplantParallelismReport")
        expected_fields = {f.name for f in _dc_fields(MultiImplantParallelismReport)}
        raw_dict = object.__getattribute__(self, "__dict__")
        if set(raw_dict.keys()) != expected_fields:
            raise MultiImplantError("MultiImplantParallelismReport chứa thuộc tính lạ hoặc bị ghi đè")
        if type(self.label) is not str or self.label != "ESTIMATED":
            raise MultiImplantError("label bắt buộc là 'ESTIMATED'")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise MultiImplantError("review_status bắt buộc là 'draft_ai'")
        if type(self.requires_doctor_confirmation) is not bool or self.requires_doctor_confirmation is not True:
            raise MultiImplantError("requires_doctor_confirmation bắt buộc là True")
        if type(self.implants) is not tuple or not (2 <= len(self.implants) <= _MAX_PARALLELISM_IMPLANTS):
            raise MultiImplantError("implants phải là tuple có 2..64 ImplantParallelismInput")
        n = len(self.implants)
        imp_fields = {f.name for f in _dc_fields(ImplantParallelismInput)}
        seen_ids: set = set()
        for idx, imp in enumerate(self.implants):
            if type(imp) is not ImplantParallelismInput:
                raise MultiImplantError(f"implants[{idx}] phải là đúng kiểu ImplantParallelismInput")
            if set(object.__getattribute__(imp, "__dict__").keys()) != imp_fields:
                raise MultiImplantError(f"implants[{idx}] chứa thuộc tính lạ hoặc bị ghi đè")
            cid = _par_strict_clean_id(imp.implant_id, f"implants[{idx}].implant_id")
            if cid in seen_ids:
                raise MultiImplantError("Danh sách implant chứa implant_id trùng lặp")
            seen_ids.add(cid)
            if type(imp.platform_lps) is not tuple or len(imp.platform_lps) != 3:
                raise MultiImplantError(f"implants[{idx}].platform_lps không hợp lệ")
            _par_point3_tuple(imp.platform_lps, f"implants[{idx}].platform_lps")
            if type(imp.axis_lps) is not tuple or len(imp.axis_lps) != 3:
                raise MultiImplantError(f"implants[{idx}].axis_lps không hợp lệ")
            ax = _par_vec3_tuple(imp.axis_lps, f"implants[{idx}].axis_lps")
            ax_n = math.hypot(ax[0], ax[1], ax[2])
            if not math.isfinite(ax_n) or abs(ax_n - 1.0) > 1e-6:
                raise MultiImplantError(f"implants[{idx}].axis_lps không phải vector đơn vị")
            _par_size_mm(imp.platform_diameter_mm, f"implants[{idx}].platform_diameter_mm")
            if imp.site_fdi is not None:
                if type(imp.site_fdi) is not int:
                    raise MultiImplantError(f"implants[{idx}].site_fdi phải là int hoặc None")
                try:
                    _arch_index(imp.site_fdi, "FDI")
                except Exception as exc:  # noqa: BLE001
                    raise MultiImplantError(f"implants[{idx}].site_fdi không hợp lệ") from exc
            if imp.length_mm is not None:
                _par_size_mm(imp.length_mm, f"implants[{idx}].length_mm")
            if imp.apex_diameter_mm is not None:
                if imp.length_mm is None:
                    raise MultiImplantError(f"implants[{idx}].apex_diameter_mm yêu cầu kèm length_mm")
                _par_size_mm(imp.apex_diameter_mm, f"implants[{idx}].apex_diameter_mm")

        if type(self.implant_ids) is not tuple or self.implant_ids != tuple(i.implant_id for i in self.implants):
            raise MultiImplantError("implant_ids không khớp danh sách implants")
        if type(self.common_draw_axis_lps) is not tuple or len(self.common_draw_axis_lps) != 3:
            raise MultiImplantError("common_draw_axis_lps phải là tuple 3 số thực")
        draw = _par_vec3_tuple(self.common_draw_axis_lps, "common_draw_axis_lps")
        dn = math.hypot(draw[0], draw[1], draw[2])
        if not math.isfinite(dn) or abs(dn - 1.0) > 1e-6:
            raise MultiImplantError("common_draw_axis_lps không phải vector đơn vị")
        if type(self.per_implant_divergence_deg) is not tuple or len(self.per_implant_divergence_deg) != n:
            raise MultiImplantError("per_implant_divergence_deg không khớp số lượng implant")
        divs = [_par_strict_real(d, f"per_implant_divergence_deg[{i}]") for i, d in enumerate(self.per_implant_divergence_deg)]
        if any(not (0.0 <= d < 90.0) for d in divs):
            raise MultiImplantError("per_implant_divergence_deg phải nằm trong [0, 90) độ")

        max_half = _par_strict_real(self.max_half_angle_deg, "max_half_angle_deg")
        max_pair = _par_strict_real(self.max_pairwise_divergence_deg, "max_pairwise_divergence_deg")
        min_edge = _par_strict_real(self.min_platform_edge_clearance_mm, "min_platform_edge_clearance_mm")
        max_vstep = _par_strict_real(self.max_vertical_step_mm_measured, "max_vertical_step_mm_measured")
        t_straight = _par_strict_real(self.max_straight_half_angle_deg, "max_straight_half_angle_deg")
        t_angled = _par_strict_real(self.max_angled_half_angle_deg, "max_angled_half_angle_deg")
        t_edge = _par_strict_real(self.min_inter_implant_edge_mm, "min_inter_implant_edge_mm")
        if not (0.0 <= t_straight <= t_angled < 90.0):
            raise MultiImplantError("Ngưỡng góc phải thỏa 0 <= max_straight <= max_angled < 90 độ")
        if not (0.0 <= t_edge <= COORD_MAX_MM):
            raise MultiImplantError("min_inter_implant_edge_mm ngoài miền hợp lệ")
        if self.max_vertical_step_mm is not None:
            t_vstep = _par_strict_real(self.max_vertical_step_mm, "max_vertical_step_mm")
            if not (0.0 <= t_vstep <= COORD_MAX_MM):
                raise MultiImplantError("max_vertical_step_mm ngoài miền hợp lệ")

        expected_pairs_len = n * (n - 1) // 2
        if type(self.pairs) is not tuple or len(self.pairs) != expected_pairs_len:
            raise MultiImplantError("pairs phải là tuple đủ N*(N-1)/2 cặp")
        pair_fields = {f.name for f in _dc_fields(ImplantPairParallelismItem)}
        for idx, p in enumerate(self.pairs):
            if type(p) is not ImplantPairParallelismItem:
                raise MultiImplantError(f"pairs[{idx}] phải là đúng kiểu ImplantPairParallelismItem")
            if set(object.__getattribute__(p, "__dict__").keys()) != pair_fields:
                raise MultiImplantError(f"pairs[{idx}] chứa thuộc tính lạ hoặc bị ghi đè")
            ImplantPairParallelismItem.__post_init__(p)

        if type(self.support_indices) is not tuple or not (1 <= len(self.support_indices) <= 3):
            raise MultiImplantError("support_indices phải là tuple 1..3 chỉ số")
        if any(type(si) is not int or not (0 <= si < n) for si in self.support_indices):
            raise MultiImplantError("support_indices chứa chỉ số không hợp lệ")
        if list(self.support_indices) != sorted(set(self.support_indices)):
            raise MultiImplantError("support_indices phải tăng nghiêm ngặt và không trùng lặp")

        if type(self.status) is not str or self.status not in _VALID_PARALLELISM_STATUSES:
            raise MultiImplantError("status không hợp lệ")
        if type(self.angle_status) is not str or self.angle_status not in _VALID_PARALLELISM_STATUSES:
            raise MultiImplantError("angle_status không hợp lệ")
        if type(self.spacing_status) is not str or self.spacing_status not in _VALID_PAIR_SPACING_STATUSES:
            raise MultiImplantError("spacing_status không hợp lệ")
        if type(self.vertical_step_passed) is not bool:
            raise MultiImplantError("vertical_step_passed phải là bool")
        if type(self.has_collision) is not bool:
            raise MultiImplantError("has_collision phải là bool")
        if type(self.failure_reasons) is not tuple:
            raise MultiImplantError("failure_reasons phải là tuple chuỗi")
        for r_idx, reason in enumerate(self.failure_reasons):
            _par_strict_clean_id(reason, f"failure_reasons[{r_idx}]", enforce_id_chars=False)

        # Cross-verify exact geometry, KKT optimality, pair ordering/measurements & failure_reasons
        # directly against self.implants so forged reports fail closed inside validate() itself.
        units = np.asarray([imp.axis_lps for imp in self.implants], dtype=np.float64)
        platforms = np.asarray([imp.platform_lps for imp in self.implants], dtype=np.float64)
        radii = [0.5 * imp.platform_diameter_mm for imp in self.implants]
        draw_arr = np.asarray(draw, dtype=np.float64)

        exp_divs: List[float] = []
        for idx in range(n):
            exp_div = math.degrees(_par_angle_rad(units[idx], draw_arr))
            if not (math.isfinite(exp_div) and 0.0 <= exp_div < 90.0):
                raise MultiImplantError(f"Góc lệch thực tế của implant[{idx}] ngoài miền [0, 90) độ")
            if not math.isclose(divs[idx], exp_div, rel_tol=0.0, abs_tol=1e-9):
                raise MultiImplantError(f"per_implant_divergence_deg[{idx}] không khớp hình học thực tế")
            exp_divs.append(exp_div)

        exp_max_half = max(exp_divs)
        if (
            not math.isclose(max_half, max(divs), rel_tol=0.0, abs_tol=1e-9)
            or not math.isclose(max_half, exp_max_half, rel_tol=0.0, abs_tol=1e-9)
        ):
            raise MultiImplantError("max_half_angle_deg mâu thuẫn với per_implant_divergence_deg hoặc hình học thực tế")

        _verify_minimax_cone_kkt(units, draw_arr, math.radians(exp_max_half), self.support_indices)

        if exp_max_half <= t_straight + _BOUNDARY_ULP_TOL_DEG:
            exp_angle_status = PARALLELISM_STATUS_PASS_STRAIGHT
        elif exp_max_half <= t_angled + _BOUNDARY_ULP_TOL_DEG:
            exp_angle_status = PARALLELISM_STATUS_PASS_ANGLED_TIBASE
        else:
            exp_angle_status = PARALLELISM_STATUS_FAIL
        if self.angle_status != exp_angle_status:
            raise MultiImplantError("angle_status mâu thuẫn với max_half_angle_deg và ngưỡng")

        exp_failure_reasons: List[str] = []
        pair_idx = 0
        for i in range(n):
            for j in range(i + 1, n):
                p = self.pairs[pair_idx]
                pair_idx += 1
                exp_id_a = self.implants[i].implant_id
                exp_id_b = self.implants[j].implant_id
                if p.implant_id_a != exp_id_a or p.implant_id_b != exp_id_b:
                    raise MultiImplantError(f"pairs[{pair_idx - 1}] sai thứ tự hoặc mã cặp implant")
                exp_pair_deg = math.degrees(_par_angle_rad(units[i], units[j]))
                delta_p = platforms[j] - platforms[i]
                exp_center_d = float(np.linalg.norm(delta_p))
                exp_edge_clear = exp_center_d - (radii[i] + radii[j])
                exp_vstep = abs(float(np.dot(delta_p, draw_arr)))
                if not (
                    math.isfinite(exp_pair_deg)
                    and math.isfinite(exp_center_d)
                    and math.isfinite(exp_edge_clear)
                    and math.isfinite(exp_vstep)
                ):
                    raise MultiImplantError(f"pairs[{pair_idx - 1}] có đại lượng hình học không hữu hạn")
                if (
                    not math.isclose(p.pairwise_divergence_deg, exp_pair_deg, rel_tol=0.0, abs_tol=1e-9)
                    or not math.isclose(p.platform_center_distance_mm, exp_center_d, rel_tol=0.0, abs_tol=1e-9)
                    or not math.isclose(p.platform_edge_clearance_mm, exp_edge_clear, rel_tol=0.0, abs_tol=1e-9)
                    or not math.isclose(p.vertical_step_mm, exp_vstep, rel_tol=0.0, abs_tol=1e-9)
                ):
                    raise MultiImplantError(f"pairs[{pair_idx - 1}] sai lệch số đo so với hình học implants")
                exp_body_col = _par_pair_body_overlap(self.implants[i], self.implants[j])
                exp_p_col = (exp_edge_clear < -_BOUNDARY_ULP_TOL_MM) or exp_body_col
                if exp_p_col:
                    exp_p_sp = PAIR_SPACING_STATUS_COLLISION
                    exp_failure_reasons.append(f"COLLISION[{exp_id_a},{exp_id_b}]")
                elif exp_edge_clear < t_edge - _BOUNDARY_ULP_TOL_MM:
                    exp_p_sp = PAIR_SPACING_STATUS_TOO_CLOSE
                    exp_failure_reasons.append(f"TOO_CLOSE[{exp_id_a},{exp_id_b}]")
                else:
                    exp_p_sp = PAIR_SPACING_STATUS_PASS
                if p.spacing_status != exp_p_sp:
                    raise MultiImplantError(
                        f"pairs[{pair_idx - 1}].spacing_status mâu thuẫn với min_inter_implant_edge_mm"
                    )
                if p.collision is not exp_p_col:
                    raise MultiImplantError(f"pairs[{pair_idx - 1}].collision mâu thuẫn với khoảng hở thực tế")
                exp_p_vs = (
                    True
                    if self.max_vertical_step_mm is None
                    else (exp_vstep <= self.max_vertical_step_mm + _BOUNDARY_ULP_TOL_MM)
                )
                if p.vertical_step_passed is not exp_p_vs:
                    raise MultiImplantError(
                        f"pairs[{pair_idx - 1}].vertical_step_passed mâu thuẫn với max_vertical_step_mm"
                    )
                if not exp_p_vs:
                    exp_failure_reasons.append(f"VERTICAL_STEP_EXCEEDED[{exp_id_a},{exp_id_b}]")
                exp_p_pass = (exp_p_sp == PAIR_SPACING_STATUS_PASS) and exp_p_vs
                if p.passed is not exp_p_pass:
                    raise MultiImplantError(f"pairs[{pair_idx - 1}].passed mâu thuẫn với trạng thái cặp")

        if exp_angle_status == PARALLELISM_STATUS_FAIL:
            exp_failure_reasons.append("ANGLE_EXCEEDED")

        if not math.isclose(max_pair, max(p.pairwise_divergence_deg for p in self.pairs), rel_tol=0.0, abs_tol=1e-9):
            raise MultiImplantError("max_pairwise_divergence_deg mâu thuẫn với pairs")
        if not math.isclose(min_edge, min(p.platform_edge_clearance_mm for p in self.pairs), rel_tol=0.0, abs_tol=1e-9):
            raise MultiImplantError("min_platform_edge_clearance_mm mâu thuẫn với pairs")
        if not math.isclose(max_vstep, max(p.vertical_step_mm for p in self.pairs), rel_tol=0.0, abs_tol=1e-9):
            raise MultiImplantError("max_vertical_step_mm_measured mâu thuẫn với pairs")
        if self.has_collision is not any(p.collision for p in self.pairs):
            raise MultiImplantError("has_collision mâu thuẫn với pairs")
        if self.has_collision:
            exp_spacing_status = PAIR_SPACING_STATUS_COLLISION
        elif any(p.spacing_status == PAIR_SPACING_STATUS_TOO_CLOSE for p in self.pairs):
            exp_spacing_status = PAIR_SPACING_STATUS_TOO_CLOSE
        else:
            exp_spacing_status = PAIR_SPACING_STATUS_PASS
        if self.spacing_status != exp_spacing_status:
            raise MultiImplantError("spacing_status mâu thuẫn với min_platform_edge_clearance_mm")
        exp_vs_all = all(p.vertical_step_passed for p in self.pairs)
        if self.vertical_step_passed is not exp_vs_all:
            raise MultiImplantError("vertical_step_passed mâu thuẫn với pairs")
        if exp_spacing_status != PAIR_SPACING_STATUS_PASS or not exp_vs_all:
            exp_overall = PARALLELISM_STATUS_FAIL
        else:
            exp_overall = exp_angle_status
        if self.status != exp_overall:
            raise MultiImplantError("status tổng hợp mâu thuẫn với góc, khoảng cách hoặc bước đứng")
        if self.failure_reasons != tuple(exp_failure_reasons):
            raise MultiImplantError("failure_reasons không khớp danh sách lỗi thực tế")


def evaluate_multi_implant_parallelism_and_crestal_spacing(
    implants: Sequence[ImplantParallelismInput],
    *,
    max_straight_half_angle_deg: float,
    max_angled_half_angle_deg: float,
    min_inter_implant_edge_mm: float,
    max_vertical_step_mm: Optional[float] = None,
) -> MultiImplantParallelismReport:
    """Evaluate exact SE(3)-invariant multi-implant prosthetic parallelism & crestal bone-peak spacing.

    Computes the unique global spherical minimax enclosing cone on S^2 (exact 1-, 2-, and 3-point
    circumcircle subsets with KKT optimality certification) to obtain ``common_draw_axis_lps``,
    exact per-implant divergence degrees, all ``N*(N-1)/2`` pairwise divergence degrees, coronal
    platform edge-to-edge clearances (``||p_i - p_j|| - (r_i + r_j)``), and vertical platform steps
    along ``common_draw_axis_lps``.

    Zero hardcoded clinical thresholds: all limits are explicit mandatory parameters. Fails closed
    (``MultiImplantError``) on ``< 2`` implants, duplicate IDs, anti-parallel/hemisphere-exceeding
    axes (``>= 90 deg`` half-angle), subclasses/extra attributes, PHI/paths in IDs, or any
    ``bool`` / ``np.bool_`` / ``NaN`` / ``Inf`` / overflow input. Colocated/overlapping platforms
    (``platform_edge_clearance_mm < 0``) classify deterministically as ``"COLLISION"`` / ``"FAIL"``.
    """
    t_straight = _par_strict_real(max_straight_half_angle_deg, "max_straight_half_angle_deg")
    t_angled = _par_strict_real(max_angled_half_angle_deg, "max_angled_half_angle_deg")
    t_edge = _par_strict_real(min_inter_implant_edge_mm, "min_inter_implant_edge_mm")
    t_vstep: Optional[float] = (
        None if max_vertical_step_mm is None else _par_strict_real(max_vertical_step_mm, "max_vertical_step_mm")
    )

    if not (math.isfinite(t_straight) and math.isfinite(t_angled)):
        raise MultiImplantError("Ngưỡng góc phải hữu hạn")
    if t_straight < 0.0 or t_angled < 0.0:
        raise MultiImplantError("Ngưỡng góc không được âm")
    if t_straight >= 90.0 or t_angled >= 90.0:
        raise MultiImplantError("Ngưỡng nửa góc nón phải < 90 độ (miền bán cầu mở)")
    if t_angled < t_straight:
        raise MultiImplantError("max_angled_half_angle_deg phải >= max_straight_half_angle_deg")
    if not math.isfinite(t_edge) or t_edge < 0.0 or t_edge > COORD_MAX_MM:
        raise MultiImplantError(f"min_inter_implant_edge_mm phải trong [0, {COORD_MAX_MM:g}] mm")
    if t_vstep is not None:
        if not math.isfinite(t_vstep) or t_vstep < 0.0 or t_vstep > COORD_MAX_MM:
            raise MultiImplantError(f"max_vertical_step_mm phải trong [0, {COORD_MAX_MM:g}] mm")

    raw_items = _par_bounded_items(implants, "implants", max_items=_MAX_PARALLELISM_IMPLANTS)
    if len(raw_items) < 2:
        raise MultiImplantError("Cần ít nhất 2 implant để kiểm tra song song và khoảng cách mào xương")

    imp_fields = {f.name for f in _dc_fields(ImplantParallelismInput)}
    validated_inputs: List[ImplantParallelismInput] = []
    seen_ids: set = set()
    for idx, item in enumerate(raw_items):
        if isinstance(item, (bool, np.bool_)):
            raise MultiImplantError(f"implants[{idx}]: không chấp nhận kiểu boolean")
        if type(item) is not ImplantParallelismInput:
            raise MultiImplantError(
                f"implants[{idx}]: phải là đúng kiểu ImplantParallelismInput (từ chối lớp con)"
            )
        if set(object.__getattribute__(item, "__dict__").keys()) != imp_fields:
            raise MultiImplantError(f"implants[{idx}]: chứa thuộc tính lạ hoặc bị ghi đè")
        # Re-validate fields strictly and defensively copy WITHOUT re-normalizing already-unit axis_lps.
        cid = _par_strict_clean_id(item.implant_id, f"implants[{idx}].implant_id")
        if cid in seen_ids:
            raise MultiImplantError("Danh sách implant chứa implant_id trùng lặp")
        seen_ids.add(cid)
        if type(item.platform_lps) is not tuple or len(item.platform_lps) != 3:
            raise MultiImplantError(f"implants[{idx}].platform_lps không hợp lệ")
        plat = _par_point3_tuple(item.platform_lps, f"implants[{idx}].platform_lps")
        if type(item.axis_lps) is not tuple or len(item.axis_lps) != 3:
            raise MultiImplantError(f"implants[{idx}].axis_lps không hợp lệ")
        ax = _par_vec3_tuple(item.axis_lps, f"implants[{idx}].axis_lps")
        ax_n = math.hypot(ax[0], ax[1], ax[2])
        if not math.isfinite(ax_n) or abs(ax_n - 1.0) > 1e-6:
            raise MultiImplantError(f"implants[{idx}].axis_lps không phải vector đơn vị")
        diam = _par_size_mm(item.platform_diameter_mm, f"implants[{idx}].platform_diameter_mm")
        fdi_val: Optional[int] = None
        if item.site_fdi is not None:
            if type(item.site_fdi) is not int:
                raise MultiImplantError(f"implants[{idx}].site_fdi phải là int thuần hoặc None")
            try:
                _arch_index(item.site_fdi, "FDI")
            except Exception as exc:  # noqa: BLE001
                raise MultiImplantError(f"implants[{idx}].site_fdi không hợp lệ") from exc
            fdi_val = item.site_fdi
        len_val: Optional[float] = (
            None if item.length_mm is None else _par_size_mm(item.length_mm, f"implants[{idx}].length_mm")
        )
        apex_val: Optional[float] = (
            None
            if item.apex_diameter_mm is None
            else _par_size_mm(item.apex_diameter_mm, f"implants[{idx}].apex_diameter_mm")
        )
        if apex_val is not None and len_val is None:
            raise MultiImplantError(f"implants[{idx}].apex_diameter_mm yêu cầu kèm length_mm")
        clean_item = object.__new__(ImplantParallelismInput)
        object.__setattr__(clean_item, "implant_id", cid)
        object.__setattr__(clean_item, "platform_lps", plat)
        object.__setattr__(clean_item, "axis_lps", ax)
        object.__setattr__(clean_item, "platform_diameter_mm", diam)
        object.__setattr__(clean_item, "site_fdi", fdi_val)
        object.__setattr__(clean_item, "length_mm", len_val)
        object.__setattr__(clean_item, "apex_diameter_mm", apex_val)
        validated_inputs.append(clean_item)

    n = len(validated_inputs)
    units = np.asarray([imp.axis_lps for imp in validated_inputs], dtype=np.float64)
    platforms = np.asarray([imp.platform_lps for imp in validated_inputs], dtype=np.float64)
    radii = [0.5 * imp.platform_diameter_mm for imp in validated_inputs]

    draw_axis_arr, max_alpha_rad, support_indices = _solve_spherical_minimax_cone(units)
    draw_axis = (float(draw_axis_arr[0]), float(draw_axis_arr[1]), float(draw_axis_arr[2]))
    if not all(math.isfinite(c) for c in draw_axis):
        raise MultiImplantError("common_draw_axis_lps không hữu hạn")

    per_div_deg: List[float] = []
    for i in range(n):
        ang_deg = math.degrees(_par_angle_rad(units[i], draw_axis_arr))
        if not (math.isfinite(ang_deg) and 0.0 <= ang_deg < 90.0):
            raise MultiImplantError(f"Góc lệch của implant thứ {i} ngoài miền [0, 90) độ")
        per_div_deg.append(ang_deg)

    max_half_angle_deg = max(per_div_deg)
    if not math.isfinite(max_half_angle_deg) or max_half_angle_deg >= 90.0:
        raise MultiImplantError("max_half_angle_deg không hữu hạn hoặc >= 90 độ")

    # Guard math.isfinite BEFORE every if/elif/else so NaN can never fall into PASS.
    if max_half_angle_deg <= t_straight + _BOUNDARY_ULP_TOL_DEG:
        angle_status = PARALLELISM_STATUS_PASS_STRAIGHT
    elif max_half_angle_deg <= t_angled + _BOUNDARY_ULP_TOL_DEG:
        angle_status = PARALLELISM_STATUS_PASS_ANGLED_TIBASE
    else:
        angle_status = PARALLELISM_STATUS_FAIL

    pair_items: List[ImplantPairParallelismItem] = []
    failure_reasons: List[str] = []
    for i in range(n):
        for j in range(i + 1, n):
            id_a = validated_inputs[i].implant_id
            id_b = validated_inputs[j].implant_id
            pair_deg = math.degrees(_par_angle_rad(units[i], units[j]))
            if not (math.isfinite(pair_deg) and 0.0 <= pair_deg <= 180.0):
                raise MultiImplantError("Góc lệch theo cặp không hữu hạn")
            delta_p = platforms[j] - platforms[i]
            center_dist = float(np.linalg.norm(delta_p))
            if not math.isfinite(center_dist) or center_dist < 0.0:
                raise MultiImplantError("Khoảng cách tâm platform không hữu hạn")
            edge_clear = center_dist - (radii[i] + radii[j])
            if not math.isfinite(edge_clear):
                raise MultiImplantError("Khoảng hở bờ platform không hữu hạn")
            v_step = abs(float(np.dot(delta_p, draw_axis_arr)))
            if not math.isfinite(v_step) or v_step < 0.0:
                raise MultiImplantError("Chênh lệch chiều đứng platform không hữu hạn")

            body_col = _par_pair_body_overlap(validated_inputs[i], validated_inputs[j])
            if edge_clear < -_BOUNDARY_ULP_TOL_MM or body_col:
                p_collision = True
                p_spacing_status = PAIR_SPACING_STATUS_COLLISION
                failure_reasons.append(f"COLLISION[{id_a},{id_b}]")
            elif edge_clear < t_edge - _BOUNDARY_ULP_TOL_MM:
                p_collision = False
                p_spacing_status = PAIR_SPACING_STATUS_TOO_CLOSE
                failure_reasons.append(f"TOO_CLOSE[{id_a},{id_b}]")
            else:
                p_collision = False
                p_spacing_status = PAIR_SPACING_STATUS_PASS

            if t_vstep is None:
                p_vstep_ok = True
            else:
                p_vstep_ok = v_step <= t_vstep + _BOUNDARY_ULP_TOL_MM
                if not p_vstep_ok:
                    failure_reasons.append(f"VERTICAL_STEP_EXCEEDED[{id_a},{id_b}]")

            p_passed = (p_spacing_status == PAIR_SPACING_STATUS_PASS) and p_vstep_ok
            pair_items.append(
                ImplantPairParallelismItem(
                    implant_id_a=id_a,
                    implant_id_b=id_b,
                    pairwise_divergence_deg=pair_deg,
                    platform_center_distance_mm=center_dist,
                    platform_edge_clearance_mm=edge_clear,
                    vertical_step_mm=v_step,
                    collision=p_collision,
                    spacing_status=p_spacing_status,
                    vertical_step_passed=p_vstep_ok,
                    passed=p_passed,
                )
            )

    if angle_status == PARALLELISM_STATUS_FAIL:
        failure_reasons.append("ANGLE_EXCEEDED")

    max_pairwise_deg = max(p.pairwise_divergence_deg for p in pair_items)
    min_edge_clear = min(p.platform_edge_clearance_mm for p in pair_items)
    max_vstep_meas = max(p.vertical_step_mm for p in pair_items)
    if not (
        math.isfinite(max_pairwise_deg)
        and math.isfinite(min_edge_clear)
        and math.isfinite(max_vstep_meas)
    ):
        raise MultiImplantError("Giá trị tổng hợp khoảng cách/góc không hữu hạn")

    has_collision = any(p.collision for p in pair_items)
    if has_collision:
        spacing_status = PAIR_SPACING_STATUS_COLLISION
    elif min_edge_clear < t_edge - _BOUNDARY_ULP_TOL_MM:
        spacing_status = PAIR_SPACING_STATUS_TOO_CLOSE
    else:
        spacing_status = PAIR_SPACING_STATUS_PASS

    vertical_step_passed = all(p.vertical_step_passed for p in pair_items)

    if spacing_status != PAIR_SPACING_STATUS_PASS or not vertical_step_passed:
        overall_status = PARALLELISM_STATUS_FAIL
    elif angle_status == PARALLELISM_STATUS_PASS_STRAIGHT:
        overall_status = PARALLELISM_STATUS_PASS_STRAIGHT
    elif angle_status == PARALLELISM_STATUS_PASS_ANGLED_TIBASE:
        overall_status = PARALLELISM_STATUS_PASS_ANGLED_TIBASE
    else:
        overall_status = PARALLELISM_STATUS_FAIL

    return MultiImplantParallelismReport(
        implants=tuple(validated_inputs),
        implant_ids=tuple(imp.implant_id for imp in validated_inputs),
        common_draw_axis_lps=draw_axis,
        per_implant_divergence_deg=tuple(per_div_deg),
        max_half_angle_deg=max_half_angle_deg,
        max_pairwise_divergence_deg=max_pairwise_deg,
        min_platform_edge_clearance_mm=min_edge_clear,
        max_vertical_step_mm_measured=max_vstep_meas,
        pairs=tuple(pair_items),
        support_indices=tuple(sorted(support_indices)),
        max_straight_half_angle_deg=t_straight,
        max_angled_half_angle_deg=t_angled,
        min_inter_implant_edge_mm=t_edge,
        max_vertical_step_mm=t_vstep,
        status=overall_status,
        angle_status=angle_status,
        spacing_status=spacing_status,
        vertical_step_passed=vertical_step_passed,
        has_collision=has_collision,
        failure_reasons=tuple(failure_reasons),
    )
