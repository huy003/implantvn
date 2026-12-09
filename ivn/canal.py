"""Mô hình đường ống thần kinh xương ổ răng dưới (IAN canal): đường cong + bán kính.

Thay vì chỉ giữ mask nhãn + EDT, module này biểu diễn ống bằng ``CanalPath``:
điểm điều khiển (LPS mm) + bán kính từng điểm + spline Catmull-Rom. Ba nhóm chức năng:

1. ``CanalPath.sample`` / ``length_mm`` / ``transport_frames``: lấy mẫu theo độ dài cung đều.
2. ``canal_to_labelmap``: rasterize ống (quả cầu quét bán kính nội suy) lên lưới LabelMap.
3. ``implant_canal_clearance_mm``: khoảng cách bề mặt implant ↔ ống (mô hình "swept sphere").
4. ``centerline_from_mask``: trục giữa + bán kính từ mask (Dijkstra trên EDT).

Căn cứ khoa học:
- Catmull & Rom (1974), "A class of local interpolating splines".
- Yuksel, Schaefer, Keyser (2011), "Parameterization and applications of Catmull-Rom curves",
  Computer-Aided Design 43(7): tham số centripetal (alpha=0.5) không sinh cusp/tự cắt trong đoạn.
  Công thức dựng bằng kim tự tháp Barry-Goldman (1988).
- Bishop (1975), "There is more than one way to frame a curve" (parallel transport frame).
- Deschamps & Cohen (2001), "Fast extraction of minimal paths in 3D images" (đường đi chi phí
  nhỏ nhất làm trục mạch/ống); EDT: Maurer et al. (2003), qua ``scipy.ndimage``.

Luật dự án: mọi giá trị đo không tính được thì raise ``GeometryError`` (fail closed); không có
ngưỡng lâm sàng nào trong module này. Các tham số số học (bước lấy mẫu, sigma làm trơn) là tham số
thuật toán, không phải ngưỡng an toàn. Đường ống sinh từ mask (``source="from_mask"``) CHƯA được
bác sĩ xác nhận — tầng gọi phải đưa qua quy trình duyệt (``ivn.review``).

Chỉ dùng numpy + scipy, tương thích Python 3.9 / numpy 1.26.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from .geom.geometry import Implant
from .geom.grid import GeometryError, LabelMap, validate_voxel_affine

VALID_SOURCES = ("manual", "from_mask", "imported")
_MAX_POLYLINE_POINTS = 5_000_000
_MIN_SEGMENT_MM = 1e-6
_DEFAULT_RESOLUTION_MM = 0.05


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào
# ---------------------------------------------------------------------------
def _finite_vec3(value: object, name: str) -> np.ndarray:
    try:
        arr = np.array(value, dtype=np.float64, copy=True).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise GeometryError(f"{name}: không chuyển được thành vector 3 số thực: {exc}") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise GeometryError(f"{name}: cần 3 số hữu hạn, nhận {value!r}")
    return arr


def _positive(value: object, name: str) -> float:
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise GeometryError(f"{name}: không phải số thực: {value!r}") from exc
    if not math.isfinite(v) or v <= 0.0:
        raise GeometryError(f"{name}: phải là số hữu hạn > 0, nhận {value!r}")
    return v


# ---------------------------------------------------------------------------
# Spline Catmull-Rom (Barry-Goldman), tham số alpha (0 đều, 0.5 centripetal, 1 chordal)
# ---------------------------------------------------------------------------
def _catmull_rom_segments(
    padded: np.ndarray, alpha: float, seg: np.ndarray, u: np.ndarray
) -> np.ndarray:
    """Giá trị spline tại đoạn ``seg`` (chỉ số đoạn) với tham số cục bộ ``u`` ∈ [0, 1].

    ``padded`` = [ghost đầu, P0..P(n-1), ghost cuối]; đoạn i dùng padded[i..i+3].
    Dựng bằng kim tự tháp nội suy tuyến tính Barry-Goldman với vector nút
    t_{k+1} = t_k + |P_{k+1} - P_k|^alpha (Yuksel 2011). Mọi đầu vào là mảng cùng độ dài.
    """
    p0, p1, p2, p3 = padded[seg], padded[seg + 1], padded[seg + 2], padded[seg + 3]
    d01 = np.linalg.norm(p1 - p0, axis=1) ** alpha
    d12 = np.linalg.norm(p2 - p1, axis=1) ** alpha
    d23 = np.linalg.norm(p3 - p2, axis=1) ** alpha
    t0 = np.zeros_like(d01)
    t1 = t0 + d01
    t2 = t1 + d12
    t3 = t2 + d23
    t = t1 + u * (t2 - t1)

    def lerp(a, b, ta, tb):
        w = ((t - ta) / (tb - ta))[:, None]
        return (1.0 - w) * a + w * b

    a1 = lerp(p0, p1, t0, t1)
    a2 = lerp(p1, p2, t1, t2)
    a3 = lerp(p2, p3, t2, t3)
    b1 = lerp(a1, a2, t0, t2)
    b2 = lerp(a2, a3, t1, t3)
    return lerp(b1, b2, t1, t2)


@dataclass(frozen=True)
class CanalSamples:
    """Kết quả lấy mẫu theo độ dài cung: điểm, tiếp tuyến đơn vị, bán kính, arc (mm)."""

    points: np.ndarray       # (m, 3) LPS mm
    tangents: np.ndarray     # (m, 3) vector đơn vị
    radii: np.ndarray        # (m,) mm
    arc_mm: np.ndarray       # (m,) độ dài cung từ điểm đầu
    total_length_mm: float


@dataclass(frozen=True)
class CanalPath:
    """Đường ống: điểm điều khiển LPS (mm), bán kính từng điểm, spline Catmull-Rom.

    - ``points``: (n >= 2, 3), hữu hạn, hai điểm liên tiếp cách nhau > 1e-6 mm.
    - ``radii_mm``: bắt buộc, vô hướng (hằng) hoặc (n,) > 0; nội suy tuyến tính theo độ dài cung.
    - ``alpha``: 0.5 = centripetal (mặc định; Yuksel 2011: không cusp / tự cắt trong đoạn),
      0 = đều (giống "cardinal spline tension 0.5" kinh điển của Catmull-Rom 1974, như BSR được
      suy ra từ cấu trúc hệ số — xem docs/knowledge/K2.md), 1 = chordal.
    - ``source``: "manual" | "from_mask" | "imported". Chỉ "manual" do người dùng đặt tay;
      "from_mask" là đề xuất chưa duyệt.
    """

    points: np.ndarray
    radii_mm: np.ndarray
    alpha: float = 0.5
    source: str = "manual"
    provenance: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        try:
            pts = np.array(self.points, dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            raise GeometryError(f"CanalPath.points: không chuyển được thành mảng số: {exc}") from exc
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
            raise GeometryError(f"CanalPath.points: cần shape (n>=2, 3), nhận {pts.shape}")
        if not np.all(np.isfinite(pts)):
            raise GeometryError("CanalPath.points: chứa NaN/Inf")
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        if np.any(seg <= _MIN_SEGMENT_MM):
            raise GeometryError("CanalPath.points: có hai điểm liên tiếp trùng nhau")
        try:
            rad = np.array(self.radii_mm, dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            raise GeometryError(f"CanalPath.radii_mm: không phải số: {exc}") from exc
        if rad.ndim == 0:
            rad = np.full(pts.shape[0], float(rad))
        if rad.shape != (pts.shape[0],):
            raise GeometryError(
                f"CanalPath.radii_mm: cần vô hướng hoặc ({pts.shape[0]},), nhận {rad.shape}"
            )
        if not np.all(np.isfinite(rad)) or np.any(rad <= 0.0):
            raise GeometryError("CanalPath.radii_mm: mọi bán kính phải hữu hạn và > 0")
        try:
            alpha = float(self.alpha)
        except (TypeError, ValueError) as exc:
            raise GeometryError(f"CanalPath.alpha: không phải số: {exc}") from exc
        if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
            raise GeometryError(f"CanalPath.alpha: phải trong [0, 1], nhận {self.alpha!r}")
        if self.source not in VALID_SOURCES:
            raise GeometryError(f"CanalPath.source: phải thuộc {VALID_SOURCES}, nhận {self.source!r}")
        pts.setflags(write=False)
        rad.setflags(write=False)
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "radii_mm", rad)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "provenance", dict(self.provenance))

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    # -- spline dày ---------------------------------------------------------
    def _dense(self, resolution_mm: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Điểm dày (polyline), arc tích lũy, và chỉ số của các điểm điều khiển trong mảng dày."""
        res = _positive(resolution_mm, "resolution_mm")
        pts = np.asarray(self.points)
        n = pts.shape[0]
        padded = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
        chords = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        counts = np.maximum(16, np.ceil(chords / res).astype(np.int64))
        if int(counts.sum()) > _MAX_POLYLINE_POINTS:
            raise GeometryError(
                f"resolution_mm={res} tạo quá {_MAX_POLYLINE_POINTS} điểm — tăng resolution_mm"
            )
        seg_ids = []
        us = []
        ctrl_idx = np.zeros(n, dtype=np.int64)
        pos = 0
        for i in range(n - 1):
            m = int(counts[i])
            last = i == n - 2
            u = np.linspace(0.0, 1.0, m + (1 if last else 0), endpoint=last)
            seg_ids.append(np.full(u.shape[0], i, dtype=np.int64))
            us.append(u)
            ctrl_idx[i] = pos
            pos += u.shape[0]
        ctrl_idx[n - 1] = pos - 1
        dense = _catmull_rom_segments(
            padded, self.alpha, np.concatenate(seg_ids), np.concatenate(us)
        )
        dense[ctrl_idx] = pts  # khử sai số làm tròn: đi qua đúng điểm điều khiển
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))])
        return dense, arc, ctrl_idx

    def evaluate(self, segment: int, u: float) -> np.ndarray:
        """Điểm spline tại đoạn ``segment`` (0..n-2), tham số cục bộ ``u`` ∈ [0, 1]."""
        n = self.n_points
        if not (0 <= int(segment) <= n - 2):
            raise GeometryError(f"segment={segment} ngoài [0, {n - 2}]")
        if not (0.0 <= float(u) <= 1.0):
            raise GeometryError(f"u={u} ngoài [0, 1]")
        pts = np.asarray(self.points)
        padded = np.vstack([2.0 * pts[0] - pts[1], pts, 2.0 * pts[-1] - pts[-2]])
        return _catmull_rom_segments(
            padded, self.alpha, np.array([int(segment)]), np.array([float(u)])
        )[0]

    def length_mm(self, resolution_mm: float = _DEFAULT_RESOLUTION_MM) -> float:
        """Độ dài cung (mm) = độ dài polyline nội tiếp bước ~``resolution_mm``.

        Polyline nội tiếp luôn ngắn hơn cung thật; sai số tương đối ~ (h·κ)²/24.
        Đường thẳng (2 điểm) cho kết quả chính xác (ghost point cộng tuyến).
        """
        _, arc, _ = self._dense(resolution_mm)
        return float(arc[-1])

    def sample(
        self, step_mm: float, *, resolution_mm: float = _DEFAULT_RESOLUTION_MM
    ) -> CanalSamples:
        """Lấy mẫu đều theo độ dài cung: s = 0, step, 2·step, … và luôn có điểm cuối.

        ``step_mm`` bắt buộc (không mặc định). Khoảng cách điểm cuối cùng ≤ ``step_mm``.
        Tiếp tuyến lấy từ sai phân của spline dày. Bán kính nội suy tuyến tính theo arc giữa
        các điểm điều khiển; nếu độ dốc bán kính ≥ 1 (bán kính đổi nhanh hơn quãng đường) thì
        raise vì mô hình ống quả cầu quét không còn hợp lệ.
        """
        step = _positive(step_mm, "step_mm")
        dense, arc, ctrl_idx = self._dense(resolution_mm)
        total = float(arc[-1])
        n_steps = int(math.floor(total / step + 1e-9))
        if n_steps + 2 > _MAX_POLYLINE_POINTS:
            raise GeometryError(f"step_mm={step} tạo quá nhiều mẫu — tăng step_mm")
        s = np.arange(n_steps + 1, dtype=np.float64) * step
        if total - s[-1] > 1e-9:
            s = np.append(s, total)
        else:
            s[-1] = total
        pts = np.column_stack([np.interp(s, arc, dense[:, c]) for c in range(3)])
        grad = np.gradient(dense, arc, axis=0)
        tan = np.column_stack([np.interp(s, arc, grad[:, c]) for c in range(3)])
        tn = np.linalg.norm(tan, axis=1)
        if np.any(tn <= 1e-12):
            raise GeometryError("tiếp tuyến suy biến — đường ống có điểm kỳ dị")
        tan = tan / tn[:, None]
        ctrl_arc = arc[ctrl_idx]
        rad = np.interp(s, ctrl_arc, np.asarray(self.radii_mm))
        dr = np.abs(np.diff(np.asarray(self.radii_mm)) / np.diff(ctrl_arc))
        if np.any(dr >= 1.0):
            raise GeometryError(
                "bán kính đổi nhanh hơn quãng đường dọc ống (độ dốc >= 1) — kiểm tra bán kính"
            )
        return CanalSamples(points=pts, tangents=tan, radii=rad, arc_mm=s, total_length_mm=total)

    def transport_frames(
        self, step_mm: float, *, resolution_mm: float = _DEFAULT_RESOLUTION_MM
    ) -> Tuple[CanalSamples, np.ndarray, np.ndarray]:
        """Khung parallel transport (Bishop 1975): trả (mẫu, pháp tuyến N, song pháp tuyến B).

        Không xoắn nhân tạo như khung Frenet và xác định kể cả đoạn thẳng. Khung đầu chọn
        tùy ý vuông góc tiếp tuyến đầu; mỗi bước quay khung quanh trục (t_i × t_{i+1}).
        """
        smp = self.sample(step_mm, resolution_mm=resolution_mm)
        t = smp.tangents
        helper = np.array([1.0, 0.0, 0.0]) if abs(t[0, 0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n0 = np.cross(t[0], helper)
        n0 /= np.linalg.norm(n0)
        normals = np.zeros_like(t)
        normals[0] = n0
        for i in range(1, t.shape[0]):
            axis = np.cross(t[i - 1], t[i])
            sn = float(np.linalg.norm(axis))
            cs = float(np.clip(np.dot(t[i - 1], t[i]), -1.0, 1.0))
            nprev = normals[i - 1]
            if sn < 1e-12:
                nn = nprev
            else:
                k = axis / sn
                ang = math.atan2(sn, cs)
                nn = (
                    nprev * math.cos(ang)
                    + np.cross(k, nprev) * math.sin(ang)
                    + k * float(np.dot(k, nprev)) * (1.0 - math.cos(ang))
                )
            nn = nn - float(np.dot(nn, t[i])) * t[i]
            normals[i] = nn / np.linalg.norm(nn)
        binormals = np.cross(t, normals)
        return smp, normals, binormals


# ---------------------------------------------------------------------------
# Rasterize ống lên lưới
# ---------------------------------------------------------------------------
def _reference_grid(reference: object) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    if isinstance(reference, tuple) and len(reference) == 2:
        affine = validate_voxel_affine(reference[0], name="reference.affine")
        shape = tuple(int(x) for x in reference[1])  # type: ignore[arg-type]
    elif hasattr(reference, "affine") and hasattr(reference, "data"):
        affine = validate_voxel_affine(reference.affine, name="reference.affine")  # type: ignore[attr-defined]
        shape = tuple(int(x) for x in reference.data.shape)  # type: ignore[attr-defined]
    else:
        raise GeometryError("reference: cần LabelMap/Volume hoặc (affine, shape)")
    if len(shape) != 3 or any(s <= 0 for s in shape):
        raise GeometryError(f"reference: shape [k, j, i] không hợp lệ: {shape}")
    return affine, (shape[0], shape[1], shape[2])


def canal_to_labelmap(
    path: CanalPath,
    reference: object,
    *,
    allow_clip: bool = False,
    stamp_fraction: float = 0.2,
) -> LabelMap:
    """Rasterize ống thành ``LabelMap`` trên lưới ``reference`` (LabelMap, Volume hoặc (affine, shape)).

    Ống = hợp các quả cầu tâm trên spline, bán kính nội suy (swept sphere), nên hai đầu là bán cầu
    (thể tích thẳng ≈ πr²L + 4/3·πr³). Tâm voxel thuộc ống khi nằm trong ít nhất một quả cầu.
    Mẫu tâm cách nhau ``stamp_fraction`` × spacing nhỏ nhất ⇒ sai số bán kính ≤ h²/(8r) (h = bước).
    Đúng với affine xoay (khoảng cách tính trong LPS mm). Chỉ duyệt trong bbox từng quả cầu.
    Mặc định raise nếu ống (kể cả bán kính) lọt ra ngoài lưới; ``allow_clip=True`` để cắt tại biên FOV.
    Kết quả rỗng → raise.
    """
    affine, shape = _reference_grid(reference)
    frac = float(stamp_fraction)
    if not (math.isfinite(frac) and 0.0 < frac <= 1.0):
        raise GeometryError("stamp_fraction phải trong (0, 1]")
    lin = affine[:3, :3]
    spacing = np.linalg.norm(lin, axis=0)
    step = frac * float(spacing.min())
    smp = path.sample(step)
    inv = np.linalg.inv(affine)
    # nửa-bề-rộng chỉ số của quả cầu bán kính r theo từng trục voxel = r * |hàng của inv|
    row_norm = np.linalg.norm(inv[:3, :3], axis=1)
    nk, nj, ni = shape
    out = np.zeros(shape, dtype=bool)
    for p, r in zip(smp.points, smp.radii):
        c = (inv @ np.append(p, 1.0))[:3]  # (i, j, k) liên tục
        half = r * row_norm + 1.0
        lo = np.floor(c - half).astype(np.int64)
        hi = np.ceil(c + half).astype(np.int64)
        outside = bool(np.any(lo < 0) or np.any(hi > np.array([ni - 1, nj - 1, nk - 1])))
        if outside and not allow_clip:
            raise GeometryError(
                "ống (kèm bán kính) vượt ngoài lưới tham chiếu — không rasterize "
                "(đặt allow_clip=True nếu chấp nhận cắt tại biên FOV)"
            )
        lo = np.maximum(lo, 0)
        hi = np.minimum(hi, np.array([ni - 1, nj - 1, nk - 1]))
        if np.any(hi < lo):
            continue
        ii, jj, kk = np.meshgrid(
            np.arange(lo[0], hi[0] + 1),
            np.arange(lo[1], hi[1] + 1),
            np.arange(lo[2], hi[2] + 1),
            indexing="ij",
        )
        world = (
            lin[:, 0][None, :] * ii.reshape(-1, 1)
            + lin[:, 1][None, :] * jj.reshape(-1, 1)
            + lin[:, 2][None, :] * kk.reshape(-1, 1)
            + affine[:3, 3][None, :]
        )
        d2 = np.sum((world - p[None, :]) ** 2, axis=1)
        hit = (d2 <= r * r).reshape(ii.shape)
        sub = out[lo[2]: hi[2] + 1, lo[1]: hi[1] + 1, lo[0]: hi[0] + 1]
        sub |= np.transpose(hit, (2, 1, 0))
    if not bool(out.any()):
        raise GeometryError("rasterize cho mask rỗng — ống nhỏ hơn voxel hoặc nằm ngoài lưới")
    return LabelMap(out, affine)


# ---------------------------------------------------------------------------
# Khoảng cách implant <-> ống
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CanalClearance:
    """Khoảng cách bề mặt implant ↔ bề mặt ống (mm, âm khi xuyên) và điểm gần nhất."""

    clearance_mm: float                  # = centerline_distance - r_implant(λ*) - r_canal(s*)
    clearance_conservative_mm: float     # trừ thêm cận sai số polyline
    centerline_distance_mm: float
    collides: bool
    implant_point_lps: Tuple[float, float, float]
    canal_point_lps: Tuple[float, float, float]
    implant_param: float                 # 0 = platform, 1 = apex
    canal_arc_mm: float                  # vị trí dọc ống tính từ điểm đầu
    canal_radius_mm: float
    implant_radius_mm: float
    polyline_error_bound_mm: float
    model: str                           # "swept_sphere"
    exactness: str                       # "exact_lateral" | "conservative_end_cap"


def implant_canal_clearance_from_implant(
    path: CanalPath,
    imp: Implant,
    *,
    canal_step_mm: float,
    apex_diameter_mm: Optional[float] = None,
) -> CanalClearance:
    """Như ``implant_canal_clearance_mm`` nhưng nhận ``ivn.geom.geometry.Implant``.

    ``Implant.diameter_mm`` là đường kính tại platform; ``apex_diameter_mm`` (tùy chọn) cho
    thân nón cụt (đường kính tại đáy).
    """
    entry = np.asarray(imp.entry_lps, dtype=np.float64)
    apex = np.asarray(imp.apex_lps, dtype=np.float64)
    axis = apex - entry
    length = float(np.linalg.norm(axis)) if np.all(np.isfinite(axis)) else float("nan")
    if not math.isfinite(length) or length <= 1e-9:
        raise GeometryError("implant: chiều dài phải > 0 và hữu hạn")
    return implant_canal_clearance_mm(
        path,
        platform_lps=entry,
        axis=axis / length,
        length_mm=length,
        radius_mm=_positive(imp.diameter_mm, "imp.diameter_mm") / 2.0,
        apex_radius_mm=None
        if apex_diameter_mm is None
        else _positive(apex_diameter_mm, "apex_diameter_mm") / 2.0,
        canal_step_mm=canal_step_mm,
    )


def implant_canal_clearance_mm(
    path: CanalPath,
    *,
    platform_lps: Sequence[float],
    axis: Sequence[float],
    length_mm: float,
    radius_mm: float,
    apex_radius_mm: Optional[float] = None,
    canal_step_mm: float,
) -> CanalClearance:
    """Khoảng cách bề mặt nhỏ nhất implant ↔ ống, mô hình swept-sphere (fail closed).

    Implant = bao lồi của hai quả cầu (platform bán kính ``radius_mm`` ở ``platform_lps``;
    đáy bán kính ``apex_radius_mm`` hoặc bằng ``radius_mm`` nếu trụ) dọc ``axis`` (hướng từ
    platform tới đáy) dài ``length_mm``. Ống = polyline spline bước ``canal_step_mm`` kèm
    bán kính nội suy. Giá trị = min trên (λ, s) của |A(λ) − C(s)| − r_i(λ) − r_c(s):
      * Đoạn–đoạn: với λ cố định, min theo s có nghiệm đóng (cắt hình nón), min theo λ là cực tiểu
        hóa lồi một biến (chia ba, 100 vòng) từng đoạn ống ⇒ chính xác đến sai số máy.
      * CHÍNH XÁC (capsule) khi điểm gần nhất nằm ở THÂN (0 < λ < 1) — khi đó bề mặt trụ thật
        trùng bề mặt capsule. Khi điểm gần nhất ở đầu (λ = 0 hoặc 1) và implant là trụ đầu phẳng,
        capsule (có bán cầu) chứa trụ thật nên kết quả là CẬN DƯỚI BẢO THỦ (≤ khoảng cách thật);
        ``exactness`` ghi "conservative_end_cap". Nón cụt cũng được bao bởi bao lồi hai quả cầu
        (bảo thủ khi nghiêng).
      * Sai số rời rạc hóa ống: polyline nội tiếp lệch tối đa ~ h·θ/4 (θ góc quay giữa hai đoạn
        kề); ``clearance_conservative_mm`` đã trừ cận này.
    Trả giá trị âm khi hai bề mặt xuyên nhau (độ sâu xuyên ≈ r_i + r_c − khoảng cách trục; khi hai
    trục cắt nhau trả −(r_i + r_c) tại điểm cắt). Không có ngưỡng lâm sàng nào ở đây.
    """
    p0 = _finite_vec3(platform_lps, "platform_lps")
    ax = _finite_vec3(axis, "axis")
    an = float(np.linalg.norm(ax))
    if an <= 1e-12:
        raise GeometryError("axis: vector không (không có hướng)")
    ax = ax / an
    length = _positive(length_mm, "length_mm")
    r0i = _positive(radius_mm, "radius_mm")
    r1i = r0i if apex_radius_mm is None else _positive(apex_radius_mm, "apex_radius_mm")
    if not isinstance(path, CanalPath):
        raise GeometryError("path: cần CanalPath")
    p1 = p0 + ax * length

    smp = path.sample(canal_step_mm)
    q = smp.points
    if q.shape[0] < 2:
        raise GeometryError("đường ống quá ngắn so với canal_step_mm")
    qa, qb = q[:-1], q[1:]
    ra, rb = smp.radii[:-1], smp.radii[1:]
    d = qb - qa
    seg_len = np.linalg.norm(d, axis=1)
    if np.any(seg_len <= 1e-12):
        raise GeometryError("đoạn ống suy biến")
    dh = d / seg_len[:, None]
    k = (rb - ra) / seg_len
    kk = np.sqrt(1.0 - k * k)  # |k| < 1 đã được sample() bảo đảm

    def inner(lam: np.ndarray):
        a_pt = p0[None, :] + lam[:, None] * (p1 - p0)[None, :]
        w = a_pt - qa
        wpar = np.sum(w * dh, axis=1)
        wperp = np.sqrt(np.maximum(np.sum(w * w, axis=1) - wpar * wpar, 0.0))
        a = np.clip(wpar + k * wperp / kk, 0.0, seg_len)
        dist = np.sqrt((wpar - a) ** 2 + wperp * wperp)
        rc = ra + k * a
        return dist, rc, a

    def objective(lam: np.ndarray) -> np.ndarray:
        dist, rc, _ = inner(lam)
        return dist - rc - (r0i + lam * (r1i - r0i))

    nseg = qa.shape[0]
    lo = np.zeros(nseg)
    hi = np.ones(nseg)
    for _ in range(100):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        f1, f2 = objective(m1), objective(m2)
        left = f1 <= f2
        hi = np.where(left, m2, hi)
        lo = np.where(left, lo, m1)
    lam = 0.5 * (lo + hi)
    cand = [lam, np.zeros(nseg), np.ones(nseg)]
    vals = [objective(c) for c in cand]
    stack = np.vstack(vals)
    which = np.argmin(stack, axis=0)
    lam_best = np.choose(which, cand)
    f_best = np.min(stack, axis=0)
    j = int(np.argmin(f_best))
    lam_s = float(lam_best[j])
    dist, rc, a = inner(lam_best)
    dist_j, rc_j, a_j = float(dist[j]), float(rc[j]), float(a[j])
    gap = float(f_best[j])
    if not math.isfinite(gap):
        raise GeometryError("khoảng cách không hữu hạn — không đo")

    # cận sai số rời rạc hóa polyline
    if nseg >= 2:
        cosang = np.clip(np.sum(dh[:-1] * dh[1:], axis=1), -1.0, 1.0)
        theta = np.arccos(cosang)
        bound = float(np.max(0.5 * (seg_len[:-1] + seg_len[1:]) * theta) / 4.0)
    else:
        bound = 0.0

    imp_pt = p0 + lam_s * (p1 - p0)
    canal_pt = qa[j] + a_j * dh[j]
    arc = float(smp.arc_mm[j] + a_j)
    r_imp = r0i + lam_s * (r1i - r0i)
    end_tol = 1e-6
    exactness = "exact_lateral" if end_tol < lam_s < 1.0 - end_tol else "conservative_end_cap"
    return CanalClearance(
        clearance_mm=gap,
        clearance_conservative_mm=gap - bound,
        centerline_distance_mm=dist_j,
        collides=bool(gap < 0.0),
        implant_point_lps=(float(imp_pt[0]), float(imp_pt[1]), float(imp_pt[2])),
        canal_point_lps=(float(canal_pt[0]), float(canal_pt[1]), float(canal_pt[2])),
        implant_param=lam_s,
        canal_arc_mm=arc,
        canal_radius_mm=rc_j,
        implant_radius_mm=float(r_imp),
        polyline_error_bound_mm=bound,
        model="swept_sphere",
        exactness=exactness,
    )


# ---------------------------------------------------------------------------
# Trục giữa từ mask
# ---------------------------------------------------------------------------
_HALF_NEIGHBORS = [
    (dk, dj, di)
    for dk in (-1, 0, 1)
    for dj in (-1, 0, 1)
    for di in (-1, 0, 1)
    if (dk, dj, di) > (0, 0, 0)
]  # 13 hướng (nửa 26-lân cận)


def _slice_pair(n: int, d: int) -> Tuple[slice, slice]:
    if d >= 0:
        return slice(0, n - d), slice(d, n)
    return slice(-d, n), slice(0, n + d)


def centerline_from_mask(
    mask: LabelMap,
    start_lps: Sequence[float],
    end_lps: Sequence[float],
    *,
    center_bias: float = 2.0,
    smooth_sigma_mm: Optional[float] = None,
    control_spacing_mm: Optional[float] = None,
    max_voxels: int = 2_000_000,
) -> CanalPath:
    """Trục giữa + bán kính của ống từ mask (đường đi chi phí nhỏ nhất, Deschamps-Cohen 2001).

    Các bước: (1) EDT (mm, theo spacing dị hướng) trong mask; (2) đồ thị 26-lân cận trên voxel
    mask, độ dài cạnh Euclid theo mm, chi phí cạnh = độ dài × trung bình (edt_max/edt)^center_bias
    (nghịch với khoảng cách tới biên ⇒ đường đi bị hút về trục); (3) Dijkstra từ ``start`` tới
    ``end``; (4) làm trơn Gaussian theo độ dài cung (phản xạ lẻ ở hai đầu để không co đầu mút),
    giữ nguyên ``start``/``end``; (5) chọn điểm điều khiển cách đều ``control_spacing_mm``;
    (6) bán kính từng điểm = EDT − 0.5·spacing_max (cùng quy ước nửa voxel với
    ``clearance_to_structure``), làm trơn cùng sigma, sàn 0.5·spacing_min (mask mỏng cỡ một
    voxel không phân giải được bán kính — số điểm bị sàn ghi vào ``provenance``).

    Mặc định: sigma = 2·spacing_max, khoảng điều khiển = 6·spacing_max (tham số thuật toán, ghi
    vào ``provenance``). Raise (fail closed) nếu: mask rỗng / start hoặc end ngoài lưới hay ngoài
    mask / hai đầu không liên thông / mask quá lớn (``max_voxels`` voxel trong bbox của mask — bộ
    nhớ ~ 16 B × 13 cạnh/voxel). Kết quả mang ``source="from_mask"``: ĐỀ XUẤT CHƯA ĐƯỢC DUYỆT.
    """
    if not isinstance(mask, LabelMap):
        raise GeometryError("mask: cần LabelMap")
    s_lps = _finite_vec3(start_lps, "start_lps")
    e_lps = _finite_vec3(end_lps, "end_lps")
    bias = float(center_bias)
    if not (math.isfinite(bias) and bias >= 0.0):
        raise GeometryError("center_bias phải hữu hạn và >= 0")
    data = mask.data
    if not bool(data.any()):
        raise GeometryError("mask rỗng — không có ống để lấy trục giữa")
    sx, sy, sz = mask.spacing
    sp_max = max(sx, sy, sz)
    sp_min = min(sx, sy, sz)
    sigma = 2.0 * sp_max if smooth_sigma_mm is None else _positive(smooth_sigma_mm, "smooth_sigma_mm")
    cspace = (
        6.0 * sp_max if control_spacing_mm is None else _positive(control_spacing_mm, "control_spacing_mm")
    )
    affine = np.asarray(mask.affine)
    inv = np.linalg.inv(affine)

    def to_voxel(p: np.ndarray, name: str) -> Tuple[int, int, int]:
        ijk = inv @ np.append(p, 1.0)
        i, j, k = (int(round(float(x))) for x in ijk[:3])
        nk, nj, ni = data.shape
        if not (0 <= i < ni and 0 <= j < nj and 0 <= k < nk):
            raise GeometryError(f"{name} nằm ngoài lưới mask")
        if not bool(data[k, j, i]):
            raise GeometryError(f"{name} nằm ngoài mask (voxel gần nhất không thuộc ống)")
        return k, j, i

    sv = to_voxel(s_lps, "start_lps")
    ev = to_voxel(e_lps, "end_lps")
    if sv == ev:
        raise GeometryError("start và end rơi vào cùng một voxel")

    kk_any = np.where(data.any(axis=(1, 2)))[0]
    jj_any = np.where(data.any(axis=(0, 2)))[0]
    ii_any = np.where(data.any(axis=(0, 1)))[0]
    k0, k1 = int(kk_any[0]), int(kk_any[-1]) + 1
    j0, j1 = int(jj_any[0]), int(jj_any[-1]) + 1
    i0, i1 = int(ii_any[0]), int(ii_any[-1]) + 1
    bbox_vox = (k1 - k0) * (j1 - j0) * (i1 - i0)
    if bbox_vox > int(max_voxels):
        raise GeometryError(
            f"bbox mask có {bbox_vox} voxel > max_voxels={max_voxels} — cắt ROI quanh ống trước"
        )
    # đệm 1 voxel để EDT thấy nền ở biên bbox
    pad = 1
    sub = np.pad(data[k0:k1, j0:j1, i0:i1], pad, mode="constant", constant_values=False)
    nk, nj, ni = sub.shape
    off = np.array([k0 - pad, j0 - pad, i0 - pad])
    edt = ndimage.distance_transform_edt(sub, sampling=(sz, sy, sx))
    edt_max = float(edt.max())
    n = int(sub.sum())
    ids = np.full(sub.shape, -1, dtype=np.int32)
    ids[sub] = np.arange(n, dtype=np.int32)
    wvox = np.zeros(n)
    wvox[:] = (edt_max / edt[sub]) ** bias

    rows, cols, cost = [], [], []
    for dk, dj, di in _HALF_NEIGHBORS:
        ka, kb = _slice_pair(nk, dk)
        ja, jb = _slice_pair(nj, dj)
        ia, ib = _slice_pair(ni, di)
        m = sub[ka, ja, ia] & sub[kb, jb, ib]
        if not m.any():
            continue
        ra = ids[ka, ja, ia][m]
        rb = ids[kb, jb, ib][m]
        length = math.sqrt((dk * sz) ** 2 + (dj * sy) ** 2 + (di * sx) ** 2)
        rows.append(ra)
        cols.append(rb)
        cost.append(length * 0.5 * (wvox[ra] + wvox[rb]))
    if not rows:
        raise GeometryError("mask không có hai voxel kề nhau — không có đường đi")
    graph = coo_matrix(
        (np.concatenate(cost), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    ).tocsr()
    src = int(ids[sv[0] - int(off[0]), sv[1] - int(off[1]), sv[2] - int(off[2])])
    dst = int(ids[ev[0] - int(off[0]), ev[1] - int(off[1]), ev[2] - int(off[2])])
    dist, pred = dijkstra(graph, directed=False, indices=src, return_predecessors=True)
    if not np.isfinite(dist[dst]):
        raise GeometryError("start và end không liên thông trong mask (26-lân cận)")

    chain = [dst]
    while chain[-1] != src:
        nxt = int(pred[chain[-1]])
        if nxt < 0:
            raise GeometryError("không dựng lại được đường đi (predecessor lỗi)")
        chain.append(nxt)
    chain.reverse()
    chain_arr = np.array(chain, dtype=np.int64)
    kk, jj, ii = np.nonzero(sub)  # thứ tự trùng với ids (C-order)
    vk, vj, vi = kk[chain_arr], jj[chain_arr], ii[chain_arr]
    ijk_full = np.column_stack([vi + off[2], vj + off[1], vk + off[0]]).astype(np.float64)
    path_lps = (affine[:3, :3] @ ijk_full.T).T + affine[:3, 3]
    edt_path = edt[vk, vj, vi]

    # tham số hóa theo arc rồi làm trơn
    seg = np.linalg.norm(np.diff(path_lps, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total <= 1e-9:
        raise GeometryError("đường đi suy biến")
    ds = 0.5 * sp_min
    m_samp = max(2, int(math.ceil(total / ds)) + 1)
    s_u = np.linspace(0.0, total, m_samp)
    pts_u = np.column_stack([np.interp(s_u, arc, path_lps[:, c]) for c in range(3)])
    edt_u = np.interp(s_u, arc, edt_path)
    sig = sigma / (total / (m_samp - 1))
    # Gaussian với phản xạ lẻ (đầu mút đứng yên); nếu cửa sổ dài hơn đường thì co sigma
    sig = min(sig, 0.25 * (m_samp - 1))
    pad_n = int(min(m_samp - 1, math.ceil(4.0 * sig) + 1))
    sm = np.empty_like(pts_u)
    for c in range(3):
        padded = np.pad(pts_u[:, c], pad_n, mode="reflect", reflect_type="odd")
        sm[:, c] = ndimage.gaussian_filter1d(padded, sig, mode="nearest")[pad_n: pad_n + m_samp]
    sm[0] = s_lps
    sm[-1] = e_lps
    pad_r = np.pad(edt_u, pad_n, mode="reflect")
    rad_u = ndimage.gaussian_filter1d(pad_r, sig, mode="nearest")[pad_n: pad_n + m_samp]
    rad_raw = rad_u - 0.5 * sp_max
    floor = 0.5 * sp_min
    n_floor = int(np.sum(rad_raw < floor))
    rad_u = np.maximum(rad_raw, floor)

    sarc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(sm, axis=0), axis=1))])
    m_ctrl = max(2, int(round(float(sarc[-1]) / cspace)) + 1)
    s_c = np.linspace(0.0, float(sarc[-1]), m_ctrl)
    ctrl = np.column_stack([np.interp(s_c, sarc, sm[:, c]) for c in range(3)])
    rad_c = np.interp(s_c, sarc, rad_u)
    return CanalPath(
        points=ctrl,
        radii_mm=rad_c,
        alpha=0.5,
        source="from_mask",
        provenance={
            "method": "min_cost_path_edt_dijkstra_26",
            "center_bias": bias,
            "smooth_sigma_mm": sigma,
            "control_spacing_mm": cspace,
            "mask_voxels_in_graph": n,
            "radius_floor_applied_samples": n_floor,
            "confirmed": False,
        },
    )
