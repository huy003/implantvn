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
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "MultiImplantError",
    "ImplantSolid",
    "SurfaceDistanceResult",
    "PairCheckResult",
    "implant_surface_distance_mm",
    "inter_axis_angle_deg",
    "check_implant_pairs",
    "VIOLATION_TOO_CLOSE",
    "VIOLATION_OVERLAP",
    "VIOLATION_ANGLE_EXCEEDED",
]

VIOLATION_TOO_CLOSE = "too_close"
VIOLATION_OVERLAP = "overlap"
VIOLATION_ANGLE_EXCEEDED = "angle_exceeded"

# Dung sai số (không phải ngưỡng lâm sàng): khoảng cách <= _TOUCH_TOL_MM coi là chạm/chồng lấn.
_TOUCH_TOL_MM = 1e-9
_MIN_NORM = 1e-9
_GJK_MAX_ITER = 256
_EPA_MAX_ITER = 400
_EPA_TOL_MM = 1e-7


class MultiImplantError(Exception):
    """Đầu vào không hợp lệ hoặc không tính được kết quả tin cậy (fail closed)."""


# ----------------------------------------------------------------------------- validation helpers
def _num(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise MultiImplantError("%s phải là số thực, nhận %r" % (name, value))
    v = float(value)
    if not math.isfinite(v):
        raise MultiImplantError("%s phải hữu hạn, nhận %r" % (name, value))
    return v


def _pos(value: Any, name: str) -> float:
    v = _num(value, name)
    if not v > 0.0:
        raise MultiImplantError("%s phải > 0, nhận %r" % (name, value))
    return v


def _vec3(value: Any, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise MultiImplantError("%s phải là vector 3 số" % name)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise MultiImplantError("%s phải là vector 3 số hữu hạn, nhận %r" % (name, value))
    return arr


def _unit(value: Any, name: str) -> np.ndarray:
    arr = _vec3(value, name)
    n = float(np.linalg.norm(arr))
    if not n >= _MIN_NORM:
        raise MultiImplantError("%s suy biến (|v|=%r)" % (name, n))
    return arr / n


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
        p = _vec3(self.platform_lps, "platform_lps")
        u = _unit(self.axis_lps, "axis_lps")
        object.__setattr__(self, "platform_lps", (float(p[0]), float(p[1]), float(p[2])))
        object.__setattr__(self, "axis_lps", (float(u[0]), float(u[1]), float(u[2])))
        object.__setattr__(self, "length_mm", _pos(self.length_mm, "length_mm"))
        object.__setattr__(self, "platform_diameter_mm", _pos(self.platform_diameter_mm, "platform_diameter_mm"))
        object.__setattr__(self, "apex_diameter_mm", _pos(self.apex_diameter_mm, "apex_diameter_mm"))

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

        ``ImplantPlan``/``CatalogItem`` chỉ có MỘT đường kính -> trụ, trừ khi truyền ``apex_diameter_mm``
        (khi đó ``plan.diameter_mm`` là đường kính platform). Có ``catalog_item`` thì phải khớp
        ``catalog_ref``, đường kính và chiều dài (sai khác > 1e-6 mm -> raise, không đoán).
        """
        if catalog_item is not None:
            ref = getattr(plan, "catalog_ref", None)
            if ref is None or ref != getattr(catalog_item, "ref", None):
                raise MultiImplantError("catalog_item.ref không khớp plan.catalog_ref")
            for pa, ca in (("diameter_mm", "diameter_mm"), ("length_mm", "length_mm")):
                if abs(_num(getattr(plan, pa), pa) - _num(getattr(catalog_item, ca), ca)) > 1e-6:
                    raise MultiImplantError("plan.%s lệch catalog_item.%s" % (pa, ca))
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


def _gjk(a: ImplantSolid, b: ImplantSolid) -> Tuple[float, bool]:
    """Trả (khoảng cách bề mặt, overlap). Khoảng cách = 0.0 khi overlap."""

    def sup(d: np.ndarray) -> np.ndarray:
        return a.support(d) - b.support(-d)

    d0 = a.centroid_hint() - b.centroid_hint()
    if float(np.linalg.norm(d0)) < 1e-12:
        d0 = np.array([1.0, 0.0, 0.0])
    simplex: List[np.ndarray] = [sup(d0)]
    v = simplex[0].copy()
    prev_vv = float("inf")
    for _ in range(_GJK_MAX_ITER):
        vv = float(np.dot(v, v))
        if vv <= _TOUCH_TOL_MM ** 2:
            return 0.0, True
        w = sup(-v)
        # gap = |v|^2 - min_x(x.v) >= 0; = 0 khi v là điểm gần gốc nhất của hiệu Minkowski
        gap = vv + float(np.dot(w, -v))
        if gap <= 1e-10 * vv + 1e-14:
            return math.sqrt(vv), False
        if vv >= prev_vv * (1.0 - 1e-15) and gap <= 1e-8 * vv:
            return math.sqrt(vv), False  # đình trệ do nhiễu số khi đã hội tụ
        prev_vv = vv
        if any(float(np.dot(w - s, w - s)) <= 1e-28 for s in simplex):
            return math.sqrt(vv), False  # không tiến triển thêm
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
    raise MultiImplantError("GJK không hội tụ sau %d vòng" % _GJK_MAX_ITER)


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
    for _ in range(_EPA_MAX_ITER):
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
                return None, "EPA: gốc nằm ngoài hiệu Minkowski (mâu thuẫn với GJK)"
            if any(float(np.dot(p - q, p - q)) < 1e-24 for q in pts):
                return None, "EPA: không mở rộng được hull ban đầu"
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


# ----------------------------------------------------------------------------- public API
@dataclass(frozen=True)
class SurfaceDistanceResult:
    """Kết quả khoảng cách bề mặt hai khối. ``distance_mm == 0.0`` kèm ``overlap=True`` khi chạm/chồng lấn.

    ``penetration_depth_mm``: độ xuyên nhỏ nhất (mm; 0.0 khi chỉ chạm); ``None`` khi không overlap
    hoặc EPA không hội tụ (``penetration_note`` nêu lý do). Với khối chồng lấn, ``None`` KHÔNG có nghĩa 0.
    """

    distance_mm: float
    overlap: bool
    penetration_depth_mm: Optional[float]
    penetration_note: str


def _require_solid(x: Any, name: str) -> ImplantSolid:
    if not isinstance(x, ImplantSolid):
        raise MultiImplantError("%s phải là ImplantSolid, nhận %r" % (name, type(x).__name__))
    return x


def implant_surface_distance_mm(a: ImplantSolid, b: ImplantSolid) -> SurfaceDistanceResult:
    """Khoảng cách bề mặt nhỏ nhất giữa hai implant (GJK chính xác tới dung sai số ~1e-9 mm)."""
    a = _require_solid(a, "a")
    b = _require_solid(b, "b")
    dist, overlap = _gjk(a, b)
    if not overlap:
        return SurfaceDistanceResult(dist, False, None, "không chồng lấn")
    depth, note = _penetration_depth(a, b)
    return SurfaceDistanceResult(0.0, True, depth, note)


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
    return math.degrees(math.atan2(cr, dt))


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
                    tuple(viol), not viol,
                )
            )
    return out
