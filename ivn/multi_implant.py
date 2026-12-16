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
import time
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations, product
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ivn import frames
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
_GJK_EXACT_ERR_MM = 1e-9   # dừng "chính xác" khi cận sai số gap/|v| <= giá trị này
_GJK_STALL_ERR_MM = 1e-6   # đình trệ do nhiễu: chấp nhận nếu cận sai số <= giá trị này, ngược lại trả cận dưới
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


def _gjk(a: ImplantSolid, b: ImplantSolid) -> Tuple[float, bool, str, str]:
    """Trả (khoảng cách, bên_trong, exactness, ghi chú). Không bao giờ raise vì không hội tụ.

    ``exact``: sai số <= ~1e-9..1e-6 mm. ``conservative_lower_bound``: GJK đình trệ; giá trị trả về là cận
    dưới chứng minh được (mọi điểm x của hiệu Minkowski thoả x.v >= |v|^2 - gap nên |x| >= (|v|^2-gap)/|v|),
    lấy max với cận capsule; khoảng cách thật >= giá trị này, nên kiểm too_close trên nó là bảo thủ.
    """

    def sup(d: np.ndarray) -> np.ndarray:
        return a.support(d) - b.support(-d)

    def lower_bound(vv: float, gap: float, why: str) -> Tuple[float, bool, str, str]:
        lb = max((vv - gap) / math.sqrt(vv) if vv > 0.0 else 0.0, _capsule_lower_bound(a, b), 0.0)
        return lb, False, LOWER_BOUND, "GJK %s; trả cận dưới chứng minh được" % why

    d0 = a.centroid_hint() - b.centroid_hint()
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
            return nv, False, EXACT, ""
        stalled = vv >= prev_vv * (1.0 - 1e-15) or any(float(np.dot(w - s_, w - s_)) <= 1e-28 for s_ in simplex)
        if stalled:
            if gap / nv <= _GJK_STALL_ERR_MM:
                return nv, False, EXACT, ""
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

    def h(d: np.ndarray) -> np.ndarray:
        return a.support(d) - b.support(-d)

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
            if sd.distance_mm < min_d:
                viol.append(VIOLATION_TOO_CLOSE)
            if ang > max_a:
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
) -> List[Tuple[np.ndarray, np.ndarray, bool]]:
    """Validate an arbitrary sequence (N >= 0) of adjacent tooth meshes fail-closed."""
    if (
        adjacent_meshes is None
        or isinstance(adjacent_meshes, (bool, np.bool_, str, bytes, bytearray, dict))
        or not hasattr(adjacent_meshes, "__len__")
        or not hasattr(adjacent_meshes, "__getitem__")
    ):
        raise MultiImplantError("adjacent_meshes phải là dãy các lưới (vertices_lps, faces)")

    validated: List[Tuple[np.ndarray, np.ndarray, bool]] = []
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
            is_closed = bool(u_unique.shape[0] * 2 == d_edges.shape[0])
            if is_closed:
                vc = v - v.mean(axis=0)
                vol = float(
                    np.einsum("ij,ij->", vc[f[:, 0]], np.cross(vc[f[:, 1]], vc[f[:, 2]])) / 6.0
                )
                if not math.isfinite(vol) or vol <= 0.0:
                    raise MultiImplantError(
                        f"adjacent_meshes[{idx}]: lưới kín có thể tích có dấu <= 0"
                    )
        validated.append((v, f, is_closed))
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
    is_closed: bool,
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

        if is_closed:
            # Generalized 4*pi solid-angle winding test around centered platform 0:
            a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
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
        if angle > site.max_abutment_angle_deg:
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
        reasons = list(pair.violations)
        if sleeve.overlap:
            reasons.append("sleeve_collision")
        elif sleeve.distance_mm < sleeve_gap:
            reasons.append("sleeve_clearance")
        violations.extend(f"R{pair.id_a}/R{pair.id_b}:{reason}" for reason in reasons)
        pairs.append(GuidePair(pair, float(np.linalg.norm(pa - pb)), center, sleeve, tuple(reasons)))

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
            elif adj_limit is not None and imp_min < adj_limit:
                violations.append(f"R{site.site_fdi}:adjacent_clearance")
            if slv_overlap:
                violations.append(f"R{site.site_fdi}:adjacent_sleeve_collision")
            elif slv_min < sleeve_gap:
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
