"""RESEARCH ONLY - KHÔNG DÙNG ĐIỀU TRỊ. K23 - mặt trong mão (intaglio) với khe xi măng BIẾN THIÊN theo khoảng cách trắc địa từ đường margin.

K21 → K23 trong pipeline phục hình. Không suy dấu vùng đệm từ hình học mặt chuẩn bị.

Phương pháp (viết độc lập từ mô tả toán học; nguồn: dossier R_G2 §1, §2, §4, §5 đã kiểm R_G2_verification,
chỉ dùng mục XÁC NHẬN; không chép mã BSR):

* ``w(v)`` = khoảng cách trắc địa trên mặt mesh từ vòng margin (nhiều nguồn, cắt ở ``g + L``).
* ``f`` = trọng số: ``w <= g`` -> 1 (khe 0); ``g < w < g + L`` -> ``1 - (w - g) / L``; ``w >= g + L`` hoặc
  không tới -> 0 (khe đầy).
* ``S(f) = 0.5 + 0.5 * s(2f - 1)``, ``s(q) = (q - c q) / (c - 2 c |q| + 1)`` ("rational bias", c quan sát = -0.28);
  hoặc smoothstep ``S(f) = 3f^2 - 2f^3`` (công thức khe của DentCraft ``inner.rs::gap``, tương đương
  ``A * smoothstep(t)`` với ``t = 1 - f``).
* Khe ``gap = A * (1 - S(f))``, f nội suy trọng tâm tại điểm gần nhất của mesh.
* Mặt trong mão = mức 0 của ``phi(x) = d_có_dấu(x) - gap(x)`` trên lưới đều (SDF + marching tetrahedra của
  ``mesh_offset``, dùng lại). Với ``d = A (1 - S)`` mặt này trùng mặt đẳng trị ``d' = A`` của BSR.
* Bề dày tối thiểu (tùy chọn): cùng toán tử với ``(A, g, L) -> (a, 0, T)``; mặt bao ngoài nằm cách mặt chuẩn bị
  tổng ``gap + a (1 - S(1 - w/T))`` (tổng offset từ mặt chuẩn bị, KHÁC BSR là offset-của-offset; hai cách chỉ
  khác nhau ở vùng lõm/độ cong lớn, bậc hai theo gap * a * độ cong).

Khoảng cách trắc địa: ``dijkstra`` chạy theo đồ thị cạnh (cận trên của trắc địa đa diện); ``dijkstra_ks`` khởi tạo
bằng Dijkstra rồi tinh chỉnh bằng trải phẳng nội tại 2D qua cạnh chung (dải pháp tuyến từ cạnh nguồn 0 + nón điểm
nguồn từ hạt biên và đỉnh yên ngựa có lọc Chen-Han, Bellman và khử lặp cửa sổ bị lấn át trên cùng nửa cạnh có hướng,
kèm giãn cạnh đơn điệu ``w(v) <= w(u) + |v - u|``). Từ chối fail-closed lưới có cạnh không đa tạp (> 2 mặt phân biệt)
và giới hạn trần tổng số cửa sổ dự kiến trước cấp phát (``_MAX_ACTIVE_WINDOWS``); sai số đo ở ``tests/test_crown_bottom.py``,
``tests/test_v2_49_geodesic_and_se3_invariance.py`` và ``docs/knowledge/K23.md``.

Mọi hằng (A, g, L, a, T, c, spacing, cận) là THAM SỐ BẮT BUỘC; không có giá trị mặc định lâm sàng. Fail closed:
mesh hở/không đa tạp, margin không nằm trên mesh, NaN, khe âm, cận lưới >= tỉ lệ của khe nhỏ nhất khác 0, mesh
kết quả không kín/đa tạp/nhiều mảnh, khe đo lại lệch khe mong muốn quá cận, không đơn điệu.

Chỉ dùng numpy + scipy; tương thích Python 3.9 / numpy 1.26.
"""
from __future__ import annotations

from fractions import Fraction
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ivn.mesh_offset import (
    MAX_PAIR_EVALS_DEFAULT,
    MAX_VOXELS_DEFAULT,
    MeshOffsetError,
    _point_tri_closest,
    iso_surface_closed,
    signed_distance_grid,
    validate_closed_mesh,
)
from ivn.margin_line import (
    MarginLineError, MarginLineResult, _margin_digest, _partition_margin, _selection_mask,
)
from ivn.mesh_ops import _check_mesh, mesh_topology_report
from ivn.mesh_qc import MeshError

__all__ = [
    "CrownBottomError",
    "CervicalJoin",
    "stitch_cervical_band",
    "MinThicknessParams",
    "CrownBottomParams",
    "CrownBottomResult",
    "DEFAULT_STEEP_DIHEDRAL_WARNING_DEG",
    "rational_bias_s",
    "smoothstep_s",
    "transition_weight",
    "gap_from_weight",
    "geodesic_from_margin",
    "assess_steep_surface",
    "closest_on_mesh",
    "build_crown_bottom",
    "crown_bottom_from_margin",
    "MarginSnapResult",
    "validate_closed_margin_loop",
    "snap_margin_curve_geodesic",
]

_PROFILES = ("bsr_rational", "dentcraft_smoothstep")
_GEODESIC_METHODS = ("dijkstra", "dijkstra_ks")
_ORIGIN_JITTER = 0.3141592653589793  # (theo bước lưới) tránh nút lưới trùng đúng mặt/cạnh trong hình học thẳng hàng
_DIJKSTRA_CUT_FACTOR = 1.5  # Dijkstra là cận trên: lấy cắt rộng hơn g+L để đỉnh gần ngưỡng không bị mất
_MAX_EDGE_RATIO_CAP = 1.0  # cạnh <= min(L, g): tối thiểu 1 cạnh/đoạn chuyển; lớn hơn thì khe đo sai (probe coarse dz 0.5-1.0)
_KS_MAX_ITERS = 2000
_KS_TOL = 1e-12
_MAX_ACTIVE_WINDOWS = 250000
DEFAULT_STEEP_DIHEDRAL_WARNING_DEG = 45.0  # ngưỡng cảnh báo kỹ thuật AUDIT-V207R (không phải ngưỡng lâm sàng)


class CrownBottomError(MeshError):
    """Đầu vào/tham số không hợp lệ hoặc kết quả không qua kiểm tra (fail closed)."""


# --------------------------------------------------------------------------------------------------
# Tham số / kết quả
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MinThicknessParams:
    """Bề dày tối thiểu: độ dời cực đại ``a_mm`` ở xa margin, về 0 tại margin trên đoạn ``T_mm`` (trắc địa).
    Giá trị BSR quan sát: a = 0.5, T = 1.0 (không phải ngưỡng lâm sàng)."""

    a_mm: float
    T_mm: float


@dataclass(frozen=True)
class CrownBottomParams:
    """Tham số BẮT BUỘC (không giá trị mặc định lâm sàng).

    Giá trị BSR quan sát (ctor, chỉ để tham khảo): g = 1.0, L = 0.5, c = -0.28, N = 150 ô dọc cạnh dài nhất;
    A (cement_spacer) lấy từ cấu hình người dùng, không có hằng.
    """

    cement_spacer_mm: float          # A > 0
    no_cement_gap_mm: float          # g >= 0: dải khe 0 theo trắc địa từ margin
    transition_len_mm: float         # L > 0: bề rộng đoạn chuyển
    profile: str                     # "bsr_rational" | "dentcraft_smoothstep"
    bias_c: Optional[float]          # c in (-1, 1) khi profile = bsr_rational; None khi smoothstep
    spacing_mm: float                # bước lưới SDF > 0
    geodesic_method: str             # "dijkstra" | "dijkstra_ks"
    gap_tol_mm: float                # cận chấp nhận cho |khe đo - khe mong muốn| tại mẫu dày đặc
    max_grid_to_gap_ratio: float     # từ chối nếu cận lưới >= tỉ lệ này * khe nhỏ nhất khác 0
    n_monotone_bins: int             # số khoảng chia dải chuyển để kiểm đơn điệu (>= 2)
    max_penetration_mm: float        # >= 0: mặt trong mão được xuyên vào mesh gốc tối đa bấy nhiêu (khoảng cách CÓ DẤU)
    max_edge_to_transition_ratio: float  # (0, 1.0]: cạnh mesh trong vùng tác động <= tỉ lệ này x min(L, g>0)
    max_concave_dihedral_deg: float  # góc lõm tối đa (độ) của cạnh trong vùng tác động; vượt -> từ chối
    min_margin_vertices: int         # vòng margin tối thiểu bấy nhiêu đỉnh (>= 3)
    min_margin_perimeter_mm: float   # chu vi vòng margin tối thiểu (> 0)
    min_thickness: Optional[MinThicknessParams] = None
    max_voxels: int = MAX_VOXELS_DEFAULT          # giới hạn tài nguyên, không phải ngưỡng lâm sàng
    max_pair_evals: int = MAX_PAIR_EVALS_DEFAULT
    knn: int = 8
    steep_dihedral_warning_deg: float = DEFAULT_STEEP_DIHEDRAL_WARNING_DEG
    fail_on_steep_surface: bool = False

    def validate(self) -> None:
        def num(name: str, value: Any) -> float:
            if isinstance(value, (bool, np.bool_, str, bytes)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise CrownBottomError(f"{name}: cần số thực, nhận {value!r}")
            x = float(value)
            if not math.isfinite(x):
                raise CrownBottomError(f"{name}: phải hữu hạn (NaN/Inf), nhận {value!r}")
            return x

        A = num("cement_spacer_mm", self.cement_spacer_mm)
        if A < 0.0:
            raise CrownBottomError(f"cement_spacer_mm: khe âm không hợp lệ ({A})")
        if A == 0.0:
            raise CrownBottomError("cement_spacer_mm = 0: không có khe để dựng (từ chối, không trả mặt gốc như thể đã dựng)")
        g = num("no_cement_gap_mm", self.no_cement_gap_mm)
        if g < 0.0:
            raise CrownBottomError(f"no_cement_gap_mm: âm không hợp lệ ({g})")
        if num("transition_len_mm", self.transition_len_mm) <= 0.0:
            raise CrownBottomError("transition_len_mm phải > 0")
        if self.profile not in _PROFILES:
            raise CrownBottomError(f"profile phải thuộc {_PROFILES}")
        if self.profile == "bsr_rational":
            if self.bias_c is None:
                raise CrownBottomError("bias_c bắt buộc khi profile = bsr_rational")
            c = num("bias_c", self.bias_c)
            if not (-1.0 < c < 1.0):
                raise CrownBottomError(f"bias_c phải nằm trong (-1, 1) để mẫu số dương, nhận {c}")
        elif self.bias_c is not None:
            raise CrownBottomError("bias_c phải là None khi profile = dentcraft_smoothstep (tránh tham số vô nghĩa)")
        if num("spacing_mm", self.spacing_mm) <= 0.0:
            raise CrownBottomError("spacing_mm phải > 0")
        if self.geodesic_method != "dijkstra_ks":
            raise CrownBottomError(
                "geodesic_method chỉ cho phép 'dijkstra_ks': Dijkstra thuần sai tới 41% theo hướng lưới (K23R H1)")
        if num("gap_tol_mm", self.gap_tol_mm) <= 0.0:
            raise CrownBottomError("gap_tol_mm phải > 0")
        if num("max_penetration_mm", self.max_penetration_mm) < 0.0:
            raise CrownBottomError("max_penetration_mm phải >= 0")
        if not (0.0 < num("max_edge_to_transition_ratio", self.max_edge_to_transition_ratio) <= _MAX_EDGE_RATIO_CAP):
            raise CrownBottomError(
                f"max_edge_to_transition_ratio phải trong (0, {_MAX_EDGE_RATIO_CAP}]: cạnh dài hơn đoạn chuyển thì f nội suy "
                "tuyến tính qua cạnh không còn mô tả được đường cong S (K23R2-2)")
        if not (0.0 <= num("max_concave_dihedral_deg", self.max_concave_dihedral_deg) < 180.0):
            raise CrownBottomError("max_concave_dihedral_deg phải trong [0, 180)")
        if isinstance(self.min_margin_vertices, (bool, np.bool_)) or not isinstance(self.min_margin_vertices, (int, np.integer)) \
                or self.min_margin_vertices < 3:
            raise CrownBottomError("min_margin_vertices phải là số nguyên >= 3")
        if num("min_margin_perimeter_mm", self.min_margin_perimeter_mm) <= 0.0:
            raise CrownBottomError("min_margin_perimeter_mm phải > 0")
        if num("max_grid_to_gap_ratio", self.max_grid_to_gap_ratio) <= 0.0:
            raise CrownBottomError("max_grid_to_gap_ratio phải > 0")
        if isinstance(self.n_monotone_bins, (bool, np.bool_)) or not isinstance(self.n_monotone_bins, (int, np.integer)) \
                or self.n_monotone_bins < 2:
            raise CrownBottomError("n_monotone_bins phải là số nguyên >= 2")
        if self.min_thickness is not None:
            a = num("min_thickness.a_mm", self.min_thickness.a_mm)
            if a < 0.0:
                raise CrownBottomError(f"min_thickness.a_mm âm không hợp lệ ({a})")
            if a == 0.0:
                raise CrownBottomError("min_thickness.a_mm = 0: bỏ min_thickness thay vì đặt 0")
            if num("min_thickness.T_mm", self.min_thickness.T_mm) <= 0.0:
                raise CrownBottomError("min_thickness.T_mm phải > 0")
        min_gap = A if self.min_thickness is None else min(A, float(self.min_thickness.a_mm))
        if self.gap_tol_mm > 0.5 * min_gap:
            raise CrownBottomError(
                f"gap_tol_mm {self.gap_tol_mm} > 0.5 x khe nhỏ nhất khác 0 ({min_gap}): cận lớn tới mức phép đo lại "
                "không phân biệt được khe 0 với khe đầy (kiểm vô hiệu)")
        for nm, val in (("max_voxels", self.max_voxels), ("max_pair_evals", self.max_pair_evals), ("knn", self.knn)):
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)) or val <= 0:
                raise CrownBottomError(f"{nm}: cần số nguyên > 0")
        sd = num("steep_dihedral_warning_deg", self.steep_dihedral_warning_deg)
        if not (0.0 < sd < 180.0):
            raise CrownBottomError(f"steep_dihedral_warning_deg phải trong (0, 180), nhận {sd}")
        if not isinstance(self.fail_on_steep_surface, (bool, np.bool_)):
            raise CrownBottomError("fail_on_steep_surface phải là bool")

    def to_dict(self) -> Dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "min_thickness"}
        d["min_thickness"] = None if self.min_thickness is None else dict(self.min_thickness.__dict__)
        return d


@dataclass
class CrownBottomResult:
    vertices: np.ndarray              # mặt trong mão (intaglio), pháp tuyến ra ngoài (phía phi tăng), cùng hệ mesh vào
    faces: np.ndarray
    envelope_vertices: Optional[np.ndarray]   # đường bao bề dày tối thiểu (khi bật), cùng quy ước
    envelope_faces: Optional[np.ndarray]
    w_vertex: np.ndarray              # (V,) trắc địa từ margin trên mesh vào; inf = không tới trong cắt
    f_vertex: np.ndarray              # (V,) trọng số khe (1 = khe 0)
    verification: Dict[str, Any]
    provenance: Dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------------------------------
# Hàm chuyển tiếp
# --------------------------------------------------------------------------------------------------
def rational_bias_s(f: Any, c: float) -> np.ndarray:
    """S(f) = 0.5 + 0.5 s(2f-1), s(q) = (q - c q)/(c - 2c|q| + 1). S(0)=0, S(1)=1, S(0.5)=0.5; c in (-1,1)."""
    q = 2.0 * np.asarray(f, dtype=np.float64) - 1.0
    s = (q - c * q) / (c - 2.0 * c * np.abs(q) + 1.0)
    return 0.5 + 0.5 * s


def smoothstep_s(f: Any) -> np.ndarray:
    """S(f) = 3f^2 - 2f^3 (khe DentCraft = A * smoothstep(1 - f) = A * (1 - S(f)) do tính đối xứng)."""
    f = np.asarray(f, dtype=np.float64)
    return f * f * (3.0 - 2.0 * f)


def transition_weight(w: Any, g: float, L: float) -> np.ndarray:
    """f(w): w <= g -> 1; g < w < g+L -> 1-(w-g)/L; w >= g+L hoặc w = inf/âm (không tới) -> 0."""
    w = np.asarray(w, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        f = np.where(w <= g, 1.0, 1.0 - (w - g) / L)
    f = np.where(np.isfinite(w), np.clip(f, 0.0, 1.0), 0.0)
    f = np.where(w < 0.0, 0.0, f)  # quy ước BSR: w < 0 (chưa chạm tới) -> 0
    return f


def gap_from_weight(f: Any, A: float, profile: str, c: Optional[float]) -> np.ndarray:
    """Khe = A (1 - S(f))."""
    if profile == "bsr_rational":
        S = rational_bias_s(f, float(c))
    elif profile == "dentcraft_smoothstep":
        S = smoothstep_s(f)
    else:
        raise CrownBottomError(f"profile lạ: {profile!r}")
    return A * (1.0 - S)


def _max_slope_s(profile: str, c: Optional[float]) -> float:
    """max |dS/df| (cận Lipschitz của S theo f)."""
    if profile == "dentcraft_smoothstep":
        return 1.5
    c = float(c)
    return max((1.0 - c) / (1.0 + c), (1.0 + c) / (1.0 - c))


# --------------------------------------------------------------------------------------------------
# Trắc địa
# --------------------------------------------------------------------------------------------------
def _edge_graph(V: np.ndarray, F: np.ndarray):
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e.sort(axis=1)
    e = np.unique(e, axis=0)
    w = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    n = V.shape[0]
    g = coo_matrix((np.concatenate([w, w]), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))),
                   shape=(n, n)).tocsr()
    return g, e


def _ks_updates(V: np.ndarray, F: np.ndarray, d: np.ndarray, tri_mask: np.ndarray,
                margin_next: Optional[np.ndarray] = None,
                distance_floor: Optional[np.ndarray] = None) -> np.ndarray:
    """Cho mỗi tam giác (trong ``tri_mask``) và mỗi đỉnh C: cực tiểu theo điểm p trên cạnh đối AB của
    d_A + lam (d_B - d_A) + |C - p| (lam in [0,1]); nghiệm kín x* = s0 - m h / sqrt(1 - m^2) (m = độ dốc dọc AB).
    Trả mảng (V,) giá trị ứng viên nhỏ nhất (inf nếu không có)."""
    out = np.full(V.shape[0], np.inf)
    idx = np.nonzero(tri_mask)[0]
    if idx.size == 0:
        return out
    for r in range(3):
        c_i = F[idx, r]
        a_i = F[idx, (r + 1) % 3]
        b_i = F[idx, (r + 2) % 3]
        da, db = d[a_i], d[b_i]
        ok = np.isfinite(da) & np.isfinite(db)
        if margin_next is not None:
            # Two seeds give zero along all of AB only on a true margin
            # edge. A mesh chord between them has just two zero endpoints,
            # already handled by Dijkstra, even when another sheet is near.
            ok &= ((da != 0) | (db != 0)
                   | (margin_next[a_i] == b_i) | (margin_next[b_i] == a_i))
        if not np.any(ok):
            continue
        c_i, a_i, b_i, da, db = c_i[ok], a_i[ok], b_i[ok], da[ok], db[ok]
        A_, B_, C_ = V[a_i], V[b_i], V[c_i]
        e = B_ - A_
        ln = np.linalg.norm(e, axis=1)
        ac = C_ - A_
        s0 = np.einsum("ij,ij->i", ac, e) / ln
        # Avoid cancellation of two nearly equal squares on obtuse triangles.
        h = np.linalg.norm(np.cross(ac, e), axis=1) / ln
        m = (db - da) / ln
        valid = np.abs(m) < 1.0 - 1e-12
        sq = np.sqrt(np.maximum(1.0 - m * m, 0.0))
        x = np.where(valid, s0 - m * h / np.where(valid, sq, 1.0), -1.0)
        inside = valid & (x >= 0.0) & (x <= ln)
        cand = da + m * s0 + h * sq
        if distance_floor is not None:
            # Later fronts can also meet across AB. Reject an impossible
            # interpolation before reduction, never replace it by the bound.
            inside &= cand >= distance_floor[c_i] - _KS_TOL
        if np.any(inside):
            np.minimum.at(out, c_i[inside], cand[inside])
    return out


def _check_window_budget(n_windows: int) -> None:
    if n_windows > _MAX_ACTIVE_WINDOWS:
        raise CrownBottomError(
            f"số cửa sổ trắc địa ({n_windows}) vượt ngân sách an toàn ({_MAX_ACTIVE_WINDOWS})"
        )


def _build_intrinsic_mesh(v: np.ndarray, f: np.ndarray) -> Dict[str, Any]:
    """Dựng hệ tọa độ phẳng nội tại 2D cho từng tam giác và ánh xạ trải phẳng qua cạnh chung.
    Khử mặt trùng đúng bộ ba chỉ số đỉnh (không gộp đỉnh gần nhau) và từ chối fail-closed cạnh > 2 mặt kề.
    Chỉ phụ thuộc độ dài cạnh / tích có hướng nội tại, bất biến dưới mọi phép gấp đẳng cự 3D."""
    fs = np.sort(f, axis=1)
    ord_f = np.lexsort((fs[:, 2], fs[:, 1], fs[:, 0]))
    sfs = fs[ord_f]
    if len(sfs) > 1:
        grp_start = np.r_[True, np.any(sfs[1:] != sfs[:-1], axis=1)]
        if not np.all(grp_start):
            bounds = np.r_[np.flatnonzero(grp_start), len(ord_f)]
            first_idx = np.minimum.reduceat(ord_f, bounds[:-1])
            f = f[np.sort(first_idx)]

    m = len(f)
    n_verts = len(v)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e01 = v1 - v0
    l01 = np.linalg.norm(e01, axis=1)
    e02 = v2 - v0
    x2 = np.einsum("ij,ij->i", e02, e01) / l01
    y2 = np.linalg.norm(np.cross(e02, e01), axis=1) / l01
    P = np.zeros((m, 3, 2), dtype=np.float64)
    P[:, 1, 0] = l01
    P[:, 2, 0] = x2
    P[:, 2, 1] = y2

    he_a = np.tile(np.array([0, 1, 2], dtype=np.int64), m)
    he_b = np.tile(np.array([1, 2, 0], dtype=np.int64), m)
    he_c = np.tile(np.array([2, 0, 1], dtype=np.int64), m)
    he_t = np.repeat(np.arange(m, dtype=np.int64), 3)

    Pa = P[he_t, he_a]
    Pb = P[he_t, he_b]
    Pc = P[he_t, he_c]
    dP = Pb - Pa
    he_len = np.linalg.norm(dP, axis=1)
    he_e = dP / he_len[:, None]
    he_mout = np.column_stack((he_e[:, 1], -he_e[:, 0]))
    he_min = -he_mout

    gu = f[he_t, he_a]
    gw = f[he_t, he_b]
    lo = np.minimum(gu, gw)
    hi = np.maximum(gu, gw)
    order = np.lexsort((hi, lo))
    slo, shi = lo[order], hi[order]
    diff_e = (slo[1:] != slo[:-1]) | (shi[1:] != shi[:-1]) if len(order) > 1 else np.empty(0, dtype=bool)
    starts = np.flatnonzero(np.r_[True, diff_e, True])
    counts = np.diff(starts)
    if np.any(counts > 2):
        raise CrownBottomError("lưới trắc địa không đa tạp: cạnh có > 2 mặt phân biệt cùng kề")

    g2 = starts[:-1][counts == 2]
    if len(g2):
        h1 = order[g2]
        h2 = order[g2 + 1]
        sd = gu[h1] == gu[h2]
        tr_src = np.r_[h1, h2]
        tr_dst = np.r_[h2, h1]
        tr_same = np.r_[sd, sd]
    else:
        tr_src = np.empty(0, dtype=np.int64)
        tr_dst = np.empty(0, dtype=np.int64)
        tr_same = np.empty(0, dtype=bool)

    t_ord = np.argsort(tr_src, kind="stable")
    tr_src = tr_src[t_ord]
    tr_dst = tr_dst[t_ord]
    tr_same = tr_same[t_ord]
    tr_ptr = np.r_[0, np.cumsum(np.bincount(tr_src, minlength=3 * m))]

    v_ang = np.zeros(n_verts, dtype=np.float64)
    for r in range(3):
        a2 = P[:, r]
        b2 = P[:, (r + 1) % 3] - a2
        c2 = P[:, (r + 2) % 3] - a2
        cr = b2[:, 0] * c2[:, 1] - b2[:, 1] * c2[:, 0]
        dt = b2[:, 0] * c2[:, 0] + b2[:, 1] * c2[:, 1]
        v_ang += np.bincount(f[:, r], weights=np.arctan2(cr, dt), minlength=n_verts)
    is_bnd = np.zeros(n_verts, dtype=bool)
    g1 = order[starts[:-1][counts == 1]]
    if len(g1):
        is_bnd[gu[g1]] = True
        is_bnd[gw[g1]] = True
    is_saddle = ((~is_bnd) & (v_ang > 2.0 * math.pi + 1e-12)) | (is_bnd & (v_ang > math.pi + 1e-12))

    return {
        "f": f,
        "P": P, "Pa": Pa, "Pb": Pb, "Pc": Pc,
        "he_t": he_t, "he_c": he_c, "he_u": gu, "he_w": gw,
        "he_len": he_len, "he_e": he_e, "he_mout": he_mout, "he_min": he_min,
        "tr_dst": tr_dst, "tr_same": tr_same, "tr_ptr": tr_ptr,
        "is_saddle": is_saddle,
    }


def _unfold_2d(mesh: Dict[str, Any], src_he: np.ndarray, dst_he: np.ndarray,
               same_dir: np.ndarray, pts: np.ndarray, vecs: Optional[np.ndarray] = None):
    U1 = mesh["Pa"][src_he]
    e1 = mesh["he_e"][src_he]
    m1 = mesh["he_mout"][src_he]
    U2 = np.where(same_dir[:, None], mesh["Pa"][dst_he], mesh["Pb"][dst_he])
    e2 = np.where(same_dir[:, None], mesh["he_e"][dst_he], -mesh["he_e"][dst_he])
    m2 = mesh["he_min"][dst_he]
    rel = pts - U1
    alpha = np.einsum("ij,ij->i", rel, e1)
    beta = np.einsum("ij,ij->i", rel, m1)
    pts2 = U2 + alpha[:, None] * e2 + beta[:, None] * m2
    if vecs is None:
        return pts2
    va = np.einsum("ij,ij->i", vecs, e1)
    vb = np.einsum("ij,ij->i", vecs, m1)
    return pts2, va[:, None] * e2 + vb[:, None] * m2


def _expand_he_transitions(mesh: Dict[str, Any], exit_he: np.ndarray, already_queued: int = 0):
    ptr = mesh["tr_ptr"]
    cnt = ptr[exit_he + 1] - ptr[exit_he]
    keep = cnt > 0
    if not np.any(keep):
        return (np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64), np.empty(0, dtype=bool))
    k_idx = np.flatnonzero(keep)
    c_keep = cnt[k_idx]
    if np.all(c_keep == 1):
        _check_window_budget(int(already_queued) + int(len(k_idx)))
        tr_idx = ptr[exit_he[k_idx]]
        return k_idx, exit_he[k_idx], mesh["tr_dst"][tr_idx], mesh["tr_same"][tr_idx]
    total_out = int(c_keep.sum())
    _check_window_budget(int(already_queued) + total_out)
    row_idx = np.repeat(k_idx, c_keep)
    starts = ptr[exit_he[k_idx]]
    offsets = np.arange(total_out, dtype=np.int64) - np.repeat(np.cumsum(c_keep) - c_keep, c_keep)
    tr_idx = np.repeat(starts, c_keep) + offsets
    return row_idx, exit_he[row_idx], mesh["tr_dst"][tr_idx], mesh["tr_same"][tr_idx]


def _propagate_intrinsic_beams(mesh: Dict[str, Any], f: np.ndarray, d: np.ndarray,
                               corner_best_d: np.ndarray, corner_best_dir: np.ndarray,
                               seed_he_mask: np.ndarray, cutoff_mm: float, max_hops: int) -> None:
    init_he = np.flatnonzero(seed_he_mask)
    if len(init_he) == 0:
        return
    _check_window_budget(int(len(init_he)))
    cur_he = init_he
    U = mesh["Pa"][cur_he].copy()
    t_vec = mesh["he_e"][cur_he].copy()
    n_vec = mesh["he_min"][cur_he].copy()
    tau0 = np.zeros(len(cur_he), dtype=np.float64)
    tau1 = mesh["he_len"][cur_he].copy()
    eps = _KS_TOL

    n_he = len(mesh["he_len"])
    he_beam_w0 = np.full(n_he, np.inf, dtype=np.float64)
    he_beam_w1 = np.full(n_he, -np.inf, dtype=np.float64)
    he_beam_sA = np.full(n_he, np.inf, dtype=np.float64)
    he_beam_slope = np.zeros(n_he, dtype=np.float64)
    he_beam_dir = np.zeros((n_he, 2), dtype=np.float64)
    he_beam_w0[cur_he] = 0.0
    he_beam_w1[cur_he] = tau1
    he_beam_sA[cur_he] = 0.0
    he_beam_dir[cur_he] = n_vec

    for _ in range(max_hops):
        if len(cur_he) == 0:
            return
        Pc = mesh["Pc"][cur_he]
        vc = mesh["he_c"][cur_he]
        tc = mesh["he_t"][cur_he]
        gid_c = f[tc, vc]
        rel_c = Pc - U
        tau_c = np.einsum("ij,ij->i", rel_c, t_vec)
        s_c = np.einsum("ij,ij->i", rel_c, n_vec)
        in_beam = (s_c >= -eps) & (tau_c >= tau0 - eps) & (tau_c <= tau1 + eps)
        hit = in_beam & (s_c <= cutoff_mm + eps)
        if np.any(hit):
            cand_c = np.maximum(s_c[hit], 0.0)
            np.minimum.at(d, gid_c[hit], cand_c)
            h_idx = cur_he[hit]
            ord_h = np.argsort(-cand_c)
            hi_s, cc_s, nv_s = h_idx[ord_h], cand_c[ord_h], n_vec[hit][ord_h]
            _, uniq_asc = np.unique(hi_s[::-1], return_index=True)
            win_pos = len(hi_s) - 1 - uniq_asc
            hi_u, cc_u, nv_u = hi_s[win_pos], cc_s[win_pos], nv_s[win_pos]
            imp = cc_u < corner_best_d[hi_u] - 1e-13
            if np.any(imp):
                corner_best_d[hi_u[imp]] = cc_u[imp]
                corner_best_dir[hi_u[imp]] = nv_u[imp]

        straddle = (tau0 < tau_c - 1e-13) & (tau1 > tau_c + 1e-13) & (s_c > corner_best_d[cur_he] + eps)
        if np.any(straddle):
            bd = corner_best_dir[cur_he[straddle]]
            nv = n_vec[straddle]
            cross_bn = bd[:, 0] * nv[:, 1] - bd[:, 1] * nv[:, 0]
            Pa_s = mesh["Pa"][cur_he[straddle]]
            Pb_s = mesh["Pb"][cur_he[straddle]]
            tau_a = np.einsum("ij,ij->i", Pa_s - U[straddle], t_vec[straddle])
            tau_b = np.einsum("ij,ij->i", Pb_s - U[straddle], t_vec[straddle])
            tc_s = tau_c[straddle]
            t0_s = tau0[straddle].copy()
            t1_s = tau1[straddle].copy()
            pb_hi = tau_b > tau_a
            keep_pb = cross_bn > 1e-14
            keep_pa = cross_bn < -1e-14
            t0_s = np.where(keep_pb & pb_hi, np.maximum(t0_s, tc_s), t0_s)
            t1_s = np.where(keep_pb & (~pb_hi), np.minimum(t1_s, tc_s), t1_s)
            t0_s = np.where(keep_pa & (~pb_hi), np.maximum(t0_s, tc_s), t0_s)
            t1_s = np.where(keep_pa & pb_hi, np.minimum(t1_s, tc_s), t1_s)
            t1_s = np.where(~(keep_pb | keep_pa), t0_s - 1.0, t1_s)
            tau0[straddle] = t0_s
            tau1[straddle] = t1_s

        r = cur_he - 3 * tc
        next_hes, next_U, next_t, next_n, next_t0, next_t1 = [], [], [], [], [], []
        queued_next = 0
        for dr in (1, 2):
            ex_he = 3 * tc + (r + dr) % 3
            Ea = mesh["Pa"][ex_he]
            Eb = mesh["Pb"][ex_he]
            going_out = np.einsum("ij,ij->i", n_vec, mesh["he_mout"][ex_he]) > 1e-13
            if not np.any(going_out):
                continue
            ta = np.einsum("ij,ij->i", Ea - U, t_vec)
            tb = np.einsum("ij,ij->i", Eb - U, t_vec)
            sa = np.einsum("ij,ij->i", Ea - U, n_vec)
            sb = np.einsum("ij,ij->i", Eb - U, n_vec)
            lo_t = np.maximum(tau0, np.minimum(ta, tb))
            hi_t = np.minimum(tau1, np.maximum(ta, tb))
            valid = going_out & (hi_t >= lo_t + 1e-13) & (np.minimum(sa, sb) <= cutoff_mm)
            if not np.any(valid):
                continue
            idx_v = np.flatnonzero(valid)
            ta_v, dt_v, sa_v, ds_v = ta[idx_v], (tb - ta)[idx_v], sa[idx_v], (sb - sa)[idx_v]
            lt_v, ht_v = lo_t[idx_v], hi_t[idx_v]
            safe_dt = np.where(np.abs(dt_v) > 1e-15, dt_v, 1.0)
            lam0 = np.clip((lt_v - ta_v) / safe_dt, 0.0, 1.0)
            lam1 = np.clip((ht_v - ta_v) / safe_dt, 0.0, 1.0)
            l_lo = np.minimum(lam0, lam1)
            l_hi = np.maximum(lam0, lam1)
            s_l0 = sa_v + l_lo * ds_v
            s_l1 = sa_v + l_hi * ds_v
            s_min = np.minimum(s_l0, s_l1)

            ex_v = ex_he[idx_v]
            du_e = d[mesh["he_u"][ex_v]]
            dw_e = d[mesh["he_w"][ex_v]]
            le_v = mesh["he_len"][ex_v]
            both_e = np.isfinite(du_e) & np.isfinite(dw_e)
            du_safe = np.where(both_e, du_e, 0.0)
            dw_safe = np.where(both_e, dw_e, 0.0)
            lm = np.clip(0.5 * (dw_safe - du_safe + le_v) / le_v, l_lo, l_hi)
            s_lm = sa_v + lm * ds_v
            b_lm = np.minimum(du_e + lm * le_v, dw_e + (1.0 - lm) * le_v)
            dom_edge = (
                (both_e & (s_lm > b_lm + 1e-11))
                | (np.isfinite(du_e) & (s_l1 > du_e + l_hi * le_v + 1e-11))
                | (np.isfinite(dw_e) & (s_l0 > dw_e + (1.0 - l_lo) * le_v + 1e-11))
            )
            keep_s = (s_min <= cutoff_mm + eps) & (~dom_edge)
            if not np.any(keep_s):
                continue
            idx_v = idx_v[keep_s]
            row_i, src_h, dst_h, same_d = _expand_he_transitions(mesh, ex_he[idx_v], queued_next)
            if len(row_i) == 0:
                continue
            sel = idx_v[row_i]
            U2, tv2 = _unfold_2d(mesh, src_h, dst_h, same_d, U[sel], t_vec[sel])
            _, nv2 = _unfold_2d(mesh, src_h, dst_h, same_d, U[sel], n_vec[sel])
            lt_s = lo_t[sel]
            ht_s = hi_t[sel]

            Pa_d = mesh["Pa"][dst_h]
            e_d = mesh["he_e"][dst_h]
            L_d = mesh["he_len"][dst_h]
            rel_d = Pa_d - U2
            tau_pa = np.einsum("ij,ij->i", rel_d, tv2)
            dt_dw = np.einsum("ij,ij->i", e_d, tv2)
            safe_dw = np.where(np.abs(dt_dw) > 1e-15, dt_dw, 1.0)
            u0_d = (lt_s - tau_pa) / safe_dw
            u1_d = (ht_s - tau_pa) / safe_dw
            nw0 = np.clip(np.minimum(u0_d, u1_d), 0.0, L_d)
            nw1 = np.clip(np.maximum(u0_d, u1_d), 0.0, L_d)
            sA_d = np.einsum("ij,ij->i", rel_d, nv2)
            sl_d = np.einsum("ij,ij->i", e_d, nv2)

            has_prev = np.isfinite(he_beam_sA[dst_h])
            same_nv = np.einsum("ij,ij->i", nv2, he_beam_dir[dst_h]) >= 1.0 - 1e-12
            sub_iv = (nw0 >= he_beam_w0[dst_h] - 1e-11) & (nw1 <= he_beam_w1[dst_h] + 1e-11)
            s_prev0 = he_beam_sA[dst_h] + nw0 * he_beam_slope[dst_h]
            s_prev1 = he_beam_sA[dst_h] + nw1 * he_beam_slope[dst_h]
            worse_s = (sA_d + nw0 * sl_d >= s_prev0 + 1e-11) & (sA_d + nw1 * sl_d >= s_prev1 + 1e-11)
            keep_rev = ~(has_prev & same_nv & sub_iv & worse_s)
            if not np.any(keep_rev):
                continue
            dst_h, U2, tv2, nv2 = dst_h[keep_rev], U2[keep_rev], tv2[keep_rev], nv2[keep_rev]
            lt_s, ht_s = lt_s[keep_rev], ht_s[keep_rev]
            nw0, nw1, sA_d, sl_d = nw0[keep_rev], nw1[keep_rev], sA_d[keep_rev], sl_d[keep_rev]

            w_mid = 0.5 * (nw0 + nw1)
            s_mid = sA_d + w_mid * sl_d
            ord_b = np.argsort(-s_mid)
            dh_s = dst_h[ord_b]
            _, u_asc = np.unique(dh_s[::-1], return_index=True)
            b_pos = ord_b[len(dh_s) - 1 - u_asc]
            bh = dst_h[b_pos]
            old_mid = he_beam_sA[bh] + w_mid[b_pos] * he_beam_slope[bh]
            upd_b = (~np.isfinite(he_beam_sA[bh])) | (
                (nw0[b_pos] <= he_beam_w0[bh] + 1e-11)
                & (nw1[b_pos] >= he_beam_w1[bh] - 1e-11)
                & (s_mid[b_pos] < old_mid - 1e-11)
            )
            if np.any(upd_b):
                ub = b_pos[upd_b]
                uh = dst_h[ub]
                he_beam_w0[uh] = nw0[ub]
                he_beam_w1[uh] = nw1[ub]
                he_beam_sA[uh] = sA_d[ub]
                he_beam_slope[uh] = sl_d[ub]
                he_beam_dir[uh] = nv2[ub]

            next_hes.append(dst_h)
            next_U.append(U2)
            next_t.append(tv2)
            next_n.append(nv2)
            next_t0.append(lt_s)
            next_t1.append(ht_s)
            queued_next += int(len(dst_h))
        if not next_hes:
            return
        _check_window_budget(queued_next)
        cur_he = np.concatenate(next_hes)
        U = np.concatenate(next_U)
        t_vec = np.concatenate(next_t)
        n_vec = np.concatenate(next_n)
        tau0 = np.concatenate(next_t0)
        tau1 = np.concatenate(next_t1)
    raise CrownBottomError(f"trải phẳng dải trắc địa không hội tụ sau {max_hops} bước")


def _propagate_intrinsic_cones(mesh: Dict[str, Any], v_count: int, f: np.ndarray, d: np.ndarray,
                               corner_best_d: np.ndarray, corner_best_dir: np.ndarray,
                               source_verts: np.ndarray, cutoff_mm: float, max_hops: int,
                               seed_he_mask: Optional[np.ndarray] = None,
                               tri_all_seed_edges: Optional[np.ndarray] = None) -> None:
    if len(source_verts) == 0:
        return
    src_mask = np.zeros(v_count, dtype=bool)
    src_mask[source_verts] = True
    t_idx, r_idx = np.nonzero(src_mask[f])
    if len(t_idx) == 0:
        return
    u_gid = f[t_idx, r_idx]
    delta0 = d[u_gid]
    ok0 = delta0 <= cutoff_mm
    if tri_all_seed_edges is not None:
        ok0 = ok0 & (~tri_all_seed_edges[t_idx])
    t_idx, r_idx, delta0 = t_idx[ok0], r_idx[ok0], delta0[ok0]
    if len(t_idx) == 0:
        return
    _check_window_budget(int(len(t_idx)))
    S0 = mesh["P"][t_idx, r_idx]
    ex_he0 = 3 * t_idx + (r_idx + 1) % 3
    w0_init = np.zeros(len(ex_he0), dtype=np.float64)
    w1_init = mesh["he_len"][ex_he0].copy()

    if seed_he_mask is not None:
        is_zero = delta0 == 0.0
        he_ua = 3 * t_idx + r_idx
        he_bu = 3 * t_idx + (r_idx + 2) % 3
        Pa_ex = mesh["Pa"][ex_he0]
        Pb_ex = mesh["Pb"][ex_he0]
        ee_ex = mesh["he_e"][ex_he0]
        has_ua = is_zero & seed_he_mask[he_ua]
        if np.any(has_ua):
            ua = Pa_ex - S0
            ua2 = np.einsum("ij,ij->i", ua, ua)
            den = np.einsum("ij,ij->i", ee_ex, ua)
            s_cut_a = np.where(den < -1e-15, -ua2 / np.where(den < -1e-15, den, -1.0), w1_init + 1.0)
            w0_init = np.where(has_ua, np.maximum(w0_init, s_cut_a - _KS_TOL), w0_init)
        has_ub = is_zero & seed_he_mask[he_bu]
        if np.any(has_ub):
            ub = Pb_ex - S0
            ub_a = np.einsum("ij,ij->i", Pa_ex - S0, ub)
            den = np.einsum("ij,ij->i", ee_ex, ub)
            s_cut_b = np.where((ub_a <= _KS_TOL) & (den > 1e-15), -ub_a / np.where(den > 1e-15, den, 1.0), -1.0)
            w1_init = np.where(has_ub, np.minimum(w1_init, np.maximum(0.0, s_cut_b) + _KS_TOL), w1_init)
            w1_init = np.where(has_ub & (ub_a > _KS_TOL), -1.0, w1_init)
        keep_init = w1_init >= w0_init + 1e-13
        if not np.any(keep_init):
            return
        S0 = S0[keep_init]
        ex_he0 = ex_he0[keep_init]
        delta0 = delta0[keep_init]
        w0_init = w0_init[keep_init]
        w1_init = w1_init[keep_init]

    row_i, src_h, dst_h, same_d = _expand_he_transitions(mesh, ex_he0)
    if len(row_i) == 0:
        return
    cur_he = dst_h
    S = _unfold_2d(mesh, src_h, dst_h, same_d, S0[row_i])
    delta = delta0[row_i]
    El0 = mesh["he_len"][src_h]
    w0_r, w1_r = w0_init[row_i], w1_init[row_i]
    w0 = np.where(same_d, w0_r, np.maximum(0.0, El0 - w1_r))
    w1 = np.where(same_d, w1_r, np.minimum(El0, El0 - w0_r))
    eps = _KS_TOL

    for _ in range(max_hops):
        if len(cur_he) == 0:
            return
        Pa = mesh["Pa"][cur_he]
        he_e = mesh["he_e"][cur_he]
        he_len_c = mesh["he_len"][cur_he]
        he_min = mesh["he_min"][cur_he]
        rel_s = S - Pa
        s0_proj = np.einsum("ij,ij->i", rel_s, he_e)
        da_c = d[mesh["he_u"][cur_he]]
        db_c = d[mesh["he_w"][cur_he]]
        W0_chk = Pa + w0[:, None] * he_e
        W1_chk = Pa + w1[:, None] * he_e
        dW0 = delta + np.linalg.norm(W0_chk - S, axis=1)
        dW1 = delta + np.linalg.norm(W1_chk - S, axis=1)
        both_ab = np.isfinite(da_c) & np.isfinite(db_c)
        da_safe = np.where(both_ab, da_c, 0.0)
        db_safe = np.where(both_ab, db_c, 0.0)
        wm = np.clip(0.5 * (db_safe - da_safe + he_len_c), w0, w1)
        Wm_chk = Pa + wm[:, None] * he_e
        dWm = delta + np.linalg.norm(Wm_chk - S, axis=1)
        bm = np.minimum(da_c + wm, db_c + (he_len_c - wm))
        dead_ab = (
            (both_ab & (dWm > bm + 1e-11))
            | (np.isfinite(da_c) & (dW1 > da_c + w1 + 1e-11))
            | (np.isfinite(db_c) & (dW0 > db_c + (he_len_c - w0) + 1e-11))
        )
        w1 = np.where(dead_ab, w0 - 1.0, w1)

        s_proj = np.clip(s0_proj, w0, w1)
        Q_min = Pa + s_proj[:, None] * he_e
        d_win_min = delta + np.linalg.norm(Q_min - S, axis=1)
        on_outside = np.einsum("ij,ij->i", rel_s, he_min) < -1e-13
        keep = on_outside & (d_win_min <= cutoff_mm + eps) & (w1 >= w0 + 1e-13)
        if not np.any(keep):
            return
        cur_he, S, delta, w0, w1 = cur_he[keep], S[keep], delta[keep], w0[keep], w1[keep]

        Pa = mesh["Pa"][cur_he]
        he_e = mesh["he_e"][cur_he]
        Pc = mesh["Pc"][cur_he]
        tc = mesh["he_t"][cur_he]
        vc = mesh["he_c"][cur_he]
        gid_c = f[tc, vc]

        W0 = Pa + w0[:, None] * he_e
        W1 = Pa + w1[:, None] * he_e
        dR = W1 - S
        dL = W0 - S
        vC = Pc - S
        det_RC = dR[:, 0] * vC[:, 1] - dR[:, 1] * vC[:, 0]
        det_CL = vC[:, 0] * dL[:, 1] - vC[:, 1] * dL[:, 0]
        dist_C = np.linalg.norm(vC, axis=1)
        tol_det = eps * np.maximum(1.0, dist_C)
        in_wedge = (det_RC >= -tol_det) & (det_CL >= -tol_det)
        cand_C = delta + dist_C
        hit = in_wedge & (cand_C <= cutoff_mm + eps)
        if np.any(hit):
            np.minimum.at(d, gid_c[hit], cand_C[hit])

        if np.any(in_wedge):
            h_idx = cur_he[in_wedge]
            cc_w = cand_C[in_wedge]
            dir_w = vC[in_wedge] / np.maximum(dist_C[in_wedge], 1e-30)[:, None]
            ord_h = np.argsort(-cc_w)
            hi_s, cc_s, dr_s = h_idx[ord_h], cc_w[ord_h], dir_w[ord_h]
            _, uniq_asc = np.unique(hi_s[::-1], return_index=True)
            win_pos = len(hi_s) - 1 - uniq_asc
            hi_u, cc_u, dr_u = hi_s[win_pos], cc_s[win_pos], dr_s[win_pos]
            imp = cc_u < corner_best_d[hi_u] - 1e-13
            if np.any(imp):
                corner_best_d[hi_u[imp]] = cc_u[imp]
                corner_best_dir[hi_u[imp]] = dr_u[imp]

        strict_in = (det_RC > tol_det) & (det_CL > tol_det) & (cand_C > corner_best_d[cur_he] + eps)
        if np.any(strict_in):
            si = np.flatnonzero(strict_in)
            rel_si = S[si] - Pa[si]
            vc_si = vC[si]
            ee_si = he_e[si]
            den_c = ee_si[:, 0] * vc_si[:, 1] - ee_si[:, 1] * vc_si[:, 0]
            num_c = rel_si[:, 0] * vc_si[:, 1] - rel_si[:, 1] * vc_si[:, 0]
            s_c = np.clip(num_c / np.where(np.abs(den_c) > 1e-30, den_c, 1.0), w0[si], w1[si])

            bd = corner_best_dir[cur_he[si]]
            dir_c = vc_si / np.maximum(dist_C[si], 1e-30)[:, None]
            cross_bn = bd[:, 0] * dir_c[:, 1] - bd[:, 1] * dir_c[:, 0]
            keep_right = cross_bn > 1e-14
            keep_left = cross_bn < -1e-14
            nw0_si = np.where(keep_right, s_c, w0[si])
            nw1_si = np.where(keep_left, s_c, w1[si])
            nw1_si = np.where(~(keep_right | keep_left), nw0_si - 1.0, nw1_si)
            w0[si] = nw0_si
            w1[si] = nw1_si
            alive = w1 >= w0 + 1e-13
            if not np.any(alive):
                return
            if not np.all(alive):
                cur_he, S, delta, w0, w1 = cur_he[alive], S[alive], delta[alive], w0[alive], w1[alive]
                Pa, he_e, Pc = Pa[alive], he_e[alive], Pc[alive]
                tc, vc, gid_c = tc[alive], vc[alive], gid_c[alive]
            W0 = Pa + w0[:, None] * he_e
            W1 = Pa + w1[:, None] * he_e
            dR = W1 - S
            dL = W0 - S

        r = cur_he - 3 * tc
        next_hes, next_S, next_d, next_w0, next_w1 = [], [], [], [], []
        queued_next = 0
        for dr in (1, 2):
            ex_he = 3 * tc + (r + dr) % 3
            Ea = mesh["Pa"][ex_he]
            Eb = mesh["Pb"][ex_he]
            Ee = mesh["he_e"][ex_he]
            Elen = mesh["he_len"][ex_he]
            vEa = Ea - S
            vEb = Eb - S
            going_out = (vEa[:, 0] * vEb[:, 1] - vEa[:, 1] * vEb[:, 0]) > 1e-14
            if not np.any(going_out):
                continue
            idx_g = np.flatnonzero(going_out)
            Sg, dRg, dLg = S[idx_g], dR[idx_g], dL[idx_g]
            Eeg, Elg = Ee[idx_g], Elen[idx_g]
            vEag, vEbg = vEa[idx_g], vEb[idx_g]

            ov = ((dRg[:, 0] * vEbg[:, 1] - dRg[:, 1] * vEbg[:, 0]) > 1e-14) & (
                (vEag[:, 0] * dLg[:, 1] - vEag[:, 1] * dLg[:, 0]) > 1e-14
            )
            if not np.any(ov):
                continue
            idx_g = idx_g[ov]
            Sg, dRg, dLg = Sg[ov], dRg[ov], dLg[ov]
            Eeg, Elg = Eeg[ov], Elg[ov]
            vEag, vEbg = vEag[ov], vEbg[ov]

            use_a = (dRg[:, 0] * vEag[:, 1] - dRg[:, 1] * vEag[:, 0]) >= 0.0
            den_R = Eeg[:, 0] * dRg[:, 1] - Eeg[:, 1] * dRg[:, 0]
            num_R = (-vEag[:, 0]) * dRg[:, 1] - (-vEag[:, 1]) * dRg[:, 0]
            s0_ex = np.where(use_a, 0.0, num_R / np.where(np.abs(den_R) > 1e-30, den_R, 1.0))

            use_b = (vEbg[:, 0] * dLg[:, 1] - vEbg[:, 1] * dLg[:, 0]) >= 0.0
            den_L = Eeg[:, 0] * dLg[:, 1] - Eeg[:, 1] * dLg[:, 0]
            num_L = (-vEag[:, 0]) * dLg[:, 1] - (-vEag[:, 1]) * dLg[:, 0]
            s1_ex = np.where(use_b, Elg, num_L / np.where(np.abs(den_L) > 1e-30, den_L, 1.0))

            s0_ex = np.clip(s0_ex, 0.0, Elg)
            s1_ex = np.clip(s1_ex, 0.0, Elg)
            valid_w = s1_ex >= s0_ex + 1e-13
            if not np.any(valid_w):
                continue
            idx_g = idx_g[valid_w]
            s0_ex, s1_ex, Elg = s0_ex[valid_w], s1_ex[valid_w], Elg[valid_w]

            row_i, src_h, dst_h, same_d = _expand_he_transitions(mesh, ex_he[idx_g], queued_next)
            if len(row_i) == 0:
                continue
            sel = idx_g[row_i]
            S2 = _unfold_2d(mesh, src_h, dst_h, same_d, S[sel])
            s0_r, s1_r, El_r = s0_ex[row_i], s1_ex[row_i], Elg[row_i]
            nw0 = np.where(same_d, s0_r, np.maximum(0.0, El_r - s1_r))
            nw1 = np.where(same_d, s1_r, np.minimum(El_r, El_r - s0_r))
            next_hes.append(dst_h)
            next_S.append(S2)
            next_d.append(delta[sel])
            next_w0.append(nw0)
            next_w1.append(nw1)
            queued_next += int(len(dst_h))

        if not next_hes:
            return
        _check_window_budget(queued_next)
        cur_he = np.concatenate(next_hes)
        S = np.concatenate(next_S)
        delta = np.concatenate(next_d)
        w0 = np.concatenate(next_w0)
        w1 = np.concatenate(next_w1)
    raise CrownBottomError(f"trải phẳng nón trắc địa không hội tụ sau {max_hops} bước")


def _intrinsic_unfolded_geodesic(v: np.ndarray, f: np.ndarray, edges: np.ndarray,
                                 d: np.ndarray, seeds: np.ndarray, cutoff_mm: float,
                                 margin_next: Optional[np.ndarray]) -> np.ndarray:
    """Trắc địa trải phẳng nội tại 2D (dải pháp tuyến cạnh nguồn + nón đỉnh nguồn/yên ngựa có lọc Chen-Han
    và Bellman, kèm giãn cạnh đơn điệu ``w(v) <= w(u) + |v - u|``). Chỉ dùng metric nội tại của tam giác,
    không dựa dây cung Euclid 3D xuyên nếp gấp và không nội suy tuyến tính cắt ngang trục trung gian."""
    n = len(v)
    mesh = _build_intrinsic_mesh(v, f)
    f = mesh["f"]
    n_he = 3 * len(f)
    corner_best_d = np.full(n_he, np.inf, dtype=np.float64)
    corner_best_dir = np.zeros((n_he, 2), dtype=np.float64)
    max_hops = max(_KS_MAX_ITERS, 2 * len(f))

    seed_mask = np.zeros(n, dtype=bool)
    seed_mask[seeds] = True
    gu, gw = mesh["he_u"], mesh["he_w"]
    if margin_next is not None:
        seed_he_mask = (margin_next[gu] == gw) | (margin_next[gw] == gu)
    else:
        seed_he_mask = seed_mask[gu] & seed_mask[gw]
    tri_all_seed_edges = seed_he_mask.reshape(-1, 3).all(axis=1)
    beam_seed_he_mask = seed_he_mask & (~tri_all_seed_edges[mesh["he_t"]])

    _propagate_intrinsic_beams(mesh, f, d, corner_best_d, corner_best_dir, beam_seed_he_mask, cutoff_mm, max_hops)

    has_nonseed = (~seed_mask[f]).any(axis=1)
    bnd_seeds = np.intersect1d(seeds, np.unique(f[has_nonseed]))
    _propagate_intrinsic_cones(mesh, n, f, d, corner_best_d, corner_best_dir,
                               bnd_seeds, cutoff_mm, max_hops, seed_he_mask, tri_all_seed_edges)

    ew = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
    lim = cutoff_mm * _DIJKSTRA_CUT_FACTOR
    saddle_mask = mesh["is_saddle"] & (~seed_mask)
    prev_d = np.full(n, np.inf, dtype=np.float64)

    for _ in range(_KS_MAX_ITERS):
        for _ in range(max_hops):
            du = d[edges[:, 0]]
            dv = d[edges[:, 1]]
            c_v = du + ew
            c_u = dv + ew
            upd_v = (c_v <= lim) & (c_v < dv - _KS_TOL)
            upd_u = (c_u <= lim) & (c_u < du - _KS_TOL)
            if not (np.any(upd_v) or np.any(upd_u)):
                break
            if np.any(upd_v):
                np.minimum.at(d, edges[upd_v, 1], c_v[upd_v])
            if np.any(upd_u):
                np.minimum.at(d, edges[upd_u, 0], c_u[upd_u])
            d[seeds] = 0.0
        else:
            raise CrownBottomError(f"giãn cạnh trắc địa không hội tụ sau {max_hops} vòng")

        changed_saddles = np.flatnonzero(saddle_mask & (d < prev_d - _KS_TOL) & (d < cutoff_mm))
        if len(changed_saddles) == 0:
            break
        prev_d[changed_saddles] = d[changed_saddles]
        _propagate_intrinsic_cones(mesh, n, f, d, corner_best_d, corner_best_dir,
                                   changed_saddles, cutoff_mm, max_hops)
    else:
        raise CrownBottomError(f"cập nhật tam giác không hội tụ sau {_KS_MAX_ITERS} vòng")

    d[seeds] = 0.0
    return d


def _distance_mesh(V: Any, F: Any) -> Tuple[np.ndarray, np.ndarray]:
    try:
        v, f = _check_mesh(V, F)
    except (MeshError, TypeError, ValueError, OverflowError) as exc:
        raise CrownBottomError(f"invalid distance mesh: {exc}") from exc
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.isfinite(area2).all() or np.any(area2 <= 0):
        raise CrownBottomError("degenerate distance triangle")
    return v, f


def geodesic_from_margin(V: Any, F: Any, seed_vertex_ids: Any = None, *, cutoff_mm: float,
                         method: str, selection_scalars: Any = None) -> np.ndarray:
    """Khoảng cách trắc địa xấp xỉ từ tập đỉnh nguồn (khoảng cách 0), cắt ở ``cutoff_mm`` (xa hơn: inf).

    Dùng đúng một nguồn. ID vòng K21 trên mesh gốc, hoặc mọi đỉnh có scalar chọn
    hữu hạn ≤ 0 trên mesh đã có vùng đệm (CAD 1800fc800). Không suy vùng đệm.
    Với ID tạo vòng cạnh kín theo thứ tự truyền, chỉ nội suy hai nguồn
    dọc cạnh của vòng, kể cả cạnh nối cuối với đầu. Tập scalar không có thứ tự.
    ``dijkstra``: đường đi theo cạnh (cận trên của trắc địa thật).
    ``dijkstra_ks``: khởi tạo bằng Dijkstra rồi tinh chỉnh bằng trải phẳng nội tại 2D (dải pháp tuyến cạnh nguồn biên +
    nón đỉnh nguồn/yên ngựa có lọc Chen-Han, Bellman và khử lặp cửa sổ bị lấn át trên cùng nửa cạnh có hướng, kèm
    giãn cạnh đơn điệu ``w(v) <= w(u) + |v - u|``). Khử mặt lặp đúng bộ ba chỉ số đỉnh (không gộp đỉnh), bỏ qua tam
    giác nằm trọn trong miền nguồn 0, từ chối cạnh không đa tạp (> 2 mặt phân biệt) và ném ``CrownBottomError`` trước
    khi cấp phát nếu tổng cửa sổ dự kiến vượt ``_MAX_ACTIVE_WINDOWS`` hoặc không hội tụ.
    """
    v, f = _distance_mesh(V, F)
    if (seed_vertex_ids is None) == (selection_scalars is None):
        raise CrownBottomError("supply exactly one geodesic seed source")
    ordered = None
    if selection_scalars is not None:
        try:
            mask = _selection_mask(selection_scalars)
        except MarginLineError as exc:
            raise CrownBottomError(str(exc)) from exc
        if len(mask) != len(v):
            raise CrownBottomError("one selection scalar required per vertex")
        seeds = np.flatnonzero(mask)
    else:
        try:
            raw = np.asarray(seed_vertex_ids)
        except (TypeError, ValueError) as exc:
            raise CrownBottomError("invalid seed IDs") from exc
        # NumPy coerces a mixed Python sequence such as [False, 2] to integers.
        if (raw.ndim != 1 or raw.dtype.kind not in "iu"
                or (not isinstance(seed_vertex_ids, np.ndarray)
                    and any(isinstance(i, (bool, np.bool_)) for i in seed_vertex_ids))):
            raise CrownBottomError("seed IDs must be a vector of integers")
        seeds, first = np.unique(raw, return_index=True)
        ordered = raw[np.sort(first)].astype(np.int64, copy=False)
    if method not in _GEODESIC_METHODS:
        raise CrownBottomError(f"geodesic_method phải thuộc {_GEODESIC_METHODS}")
    if (isinstance(cutoff_mm, (bool, np.bool_))
            or not isinstance(cutoff_mm, (int, float, np.integer, np.floating))
            or not (math.isfinite(cutoff_mm) and cutoff_mm > 0)):
        raise CrownBottomError("cutoff_mm phải hữu hạn và > 0")
    if seeds.size == 0 or int(seeds.min()) < 0 or int(seeds.max()) >= v.shape[0]:
        raise CrownBottomError("đỉnh nguồn rỗng hoặc ngoài phạm vi")
    seeds = seeds.astype(np.int64, copy=False)
    graph, edges = _edge_graph(v, f)
    if np.any(np.diff(graph.indptr)[seeds] == 0):
        raise CrownBottomError("isolated geodesic seed")
    if not np.isfinite(graph.data).all() or np.any(graph.data <= 0):
        raise CrownBottomError("invalid geodesic edge length")
    lim = cutoff_mm * _DIJKSTRA_CUT_FACTOR
    d = dijkstra(graph, directed=False, indices=seeds, min_only=True, limit=lim)
    d = np.asarray(d, dtype=np.float64)
    if method == "dijkstra_ks":
        margin_next = None
        if ordered is not None and len(ordered) >= 3 and np.all(graph[ordered, np.roll(ordered, -1)] > 0):
            margin_next = np.full(len(v), -1, dtype=np.int64)
            margin_next[ordered] = np.roll(ordered, -1)
        d = _intrinsic_unfolded_geodesic(v, f, edges, d, seeds, float(cutoff_mm), margin_next)
    d = np.where(d > cutoff_mm, np.inf, d)
    return d


def assess_steep_surface(
    V: Any,
    F: Any,
    seed_vertex_ids: Any = None,
    *,
    cutoff_mm: Optional[float] = None,
    steep_dihedral_deg: float = DEFAULT_STEEP_DIHEDRAL_WARNING_DEG,
    selection_scalars: Any = None,
    active_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Đánh giá định lượng độ gập/độ dốc bề mặt cho bước nội suy KS (``AUDIT-V207R`` P2 / R-12-02).

    Đo góc nhị diện (độ, bất biến ``SE(3)``) trên mọi cạnh trong vùng tác động (hoặc toàn lưới nếu không
    truyền nguồn/``active_mask``). Đặt ``steep_surface_warning = True`` khi có cạnh với góc nhị diện
    ``>= steep_dihedral_deg``, đồng thời tính chỉ số sai số bậc một của KS ``max(h * (1 - cos(theta/2)))``.
    Từ chối fail-closed lưới lỗi, cạnh > 2 mặt kề, hoặc tham số không hợp lệ.
    """
    v, f = _distance_mesh(V, F)
    if (isinstance(steep_dihedral_deg, (bool, np.bool_, str, bytes))
            or not isinstance(steep_dihedral_deg, (int, float, np.integer, np.floating))
            or not (math.isfinite(float(steep_dihedral_deg)) and 0.0 < float(steep_dihedral_deg) < 180.0)):
        raise CrownBottomError(f"steep_dihedral_deg phải trong (0, 180), nhận {steep_dihedral_deg!r}")
    thresh = float(steep_dihedral_deg)

    if seed_vertex_ids is not None and selection_scalars is not None:
        raise CrownBottomError("chỉ truyền tối đa một trong seed_vertex_ids hoặc selection_scalars")

    if active_mask is not None:
        act = np.asarray(active_mask, dtype=bool)
        if act.ndim != 1 or len(act) != len(v):
            raise CrownBottomError("active_mask phải là mảng bool 1 chiều khớp số đỉnh")
    elif seed_vertex_ids is not None or selection_scalars is not None:
        if (cutoff_mm is None or isinstance(cutoff_mm, (bool, np.bool_, str, bytes))
                or not isinstance(cutoff_mm, (int, float, np.integer, np.floating))
                or not (math.isfinite(float(cutoff_mm)) and float(cutoff_mm) > 0.0)):
            raise CrownBottomError("cutoff_mm phải hữu hạn và > 0 khi truyền nguồn")
        cut = float(cutoff_mm)
        ordered = None
        if selection_scalars is not None:
            try:
                mask = _selection_mask(selection_scalars)
            except MarginLineError as exc:
                raise CrownBottomError(str(exc)) from exc
            if len(mask) != len(v):
                raise CrownBottomError("one selection scalar required per vertex")
            seeds = np.flatnonzero(mask)
        else:
            try:
                raw = np.asarray(seed_vertex_ids)
            except (TypeError, ValueError) as exc:
                raise CrownBottomError("invalid seed IDs") from exc
            if (raw.ndim != 1 or raw.dtype.kind not in "iu"
                    or (not isinstance(seed_vertex_ids, np.ndarray)
                        and any(isinstance(i, (bool, np.bool_)) for i in seed_vertex_ids))):
                raise CrownBottomError("seed IDs must be a vector of integers")
            seeds, first = np.unique(raw, return_index=True)
            ordered = raw[np.sort(first)].astype(np.int64, copy=False)
        if seeds.size == 0 or int(seeds.min()) < 0 or int(seeds.max()) >= len(v):
            raise CrownBottomError("đỉnh nguồn rỗng hoặc ngoài phạm vi")
        if ordered is not None and len(ordered) >= 3:
            graph, _ = _edge_graph(v, f)
            if np.all(graph[ordered, np.roll(ordered, -1)] > 0):
                act = np.isfinite(_euclid_to_margin(v, v[ordered], cut))
            else:
                act = cKDTree(v[seeds]).query(v)[0] <= cut
        else:
            act = cKDTree(v[seeds]).query(v)[0] <= cut
    else:
        act = np.ones(len(v), dtype=bool)

    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    fn_norm = np.linalg.norm(fn, axis=1)
    fn = fn / fn_norm[:, None]

    gu = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    gw = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    opp = np.concatenate([f[:, 2], f[:, 0], f[:, 1]])
    fid = np.concatenate([np.arange(len(f), dtype=np.int64)] * 3)
    lo = np.minimum(gu, gw)
    hi = np.maximum(gu, gw)
    order = np.lexsort((hi, lo))
    slo, shi = lo[order], hi[order]
    diff_e = (slo[1:] != slo[:-1]) | (shi[1:] != shi[:-1]) if len(order) > 1 else np.empty(0, dtype=bool)
    starts = np.flatnonzero(np.r_[True, diff_e, True])
    counts = np.diff(starts)
    if np.any(counts > 2):
        raise CrownBottomError("lưới không đa tạp: cạnh có > 2 mặt kề")

    g2 = starts[:-1][counts == 2]
    if len(g2) == 0:
        return {
            "steep_surface_warning": False,
            "steep_dihedral_threshold_deg": thresh,
            "n_active_interior_edges": 0,
            "n_steep_edges": 0,
            "steep_edge_fraction": 0.0,
            "max_dihedral_deg": 0.0,
            "max_convex_dihedral_deg": 0.0,
            "max_concave_dihedral_deg": 0.0,
            "max_steep_edge_length_mm": 0.0,
            "ks_fold_error_indicator_mm": 0.0,
            "audit_ref": "AUDIT-V207R P2 (R-12-02)",
        }

    h1 = order[g2]
    h2 = order[g2 + 1]
    in_act = act[gu[h1]] | act[gw[h1]]
    h1 = h1[in_act]
    h2 = h2[in_act]
    n_act = int(len(h1))
    if n_act == 0:
        return {
            "steep_surface_warning": False,
            "steep_dihedral_threshold_deg": thresh,
            "n_active_interior_edges": 0,
            "n_steep_edges": 0,
            "steep_edge_fraction": 0.0,
            "max_dihedral_deg": 0.0,
            "max_convex_dihedral_deg": 0.0,
            "max_concave_dihedral_deg": 0.0,
            "max_steep_edge_length_mm": 0.0,
            "ks_fold_error_indicator_mm": 0.0,
            "audit_ref": "AUDIT-V207R P2 (R-12-02)",
        }

    n1 = fn[fid[h1]]
    n2 = fn[fid[h2]]
    same_dir = gu[h1] == gu[h2]
    if np.any(same_dir):
        n2 = np.where(same_dir[:, None], -n2, n2)
    dot = np.clip(np.einsum("ij,ij->i", n1, n2), -1.0, 1.0)
    dihedral_rad = np.arccos(dot)
    dihedral_deg = np.degrees(dihedral_rad)

    scale = max(1.0, float(np.abs(v).max()))
    conc = np.einsum("ij,ij->i", v[opp[h2]] - v[gu[h1]], n1) > 1e-12 * scale
    elen = np.linalg.norm(v[gw[h1]] - v[gu[h1]], axis=1)
    steep = dihedral_deg >= thresh
    n_steep = int(np.count_nonzero(steep))
    ks_ind = elen * (1.0 - np.cos(0.5 * dihedral_rad))

    return {
        "steep_surface_warning": bool(n_steep > 0),
        "steep_dihedral_threshold_deg": thresh,
        "n_active_interior_edges": n_act,
        "n_steep_edges": n_steep,
        "steep_edge_fraction": float(n_steep / n_act),
        "max_dihedral_deg": float(dihedral_deg.max()),
        "max_convex_dihedral_deg": float(dihedral_deg[~conc].max()) if np.any(~conc) else 0.0,
        "max_concave_dihedral_deg": float(dihedral_deg[conc].max()) if np.any(conc) else 0.0,
        "max_steep_edge_length_mm": float(elen[steep].max()) if n_steep > 0 else 0.0,
        "ks_fold_error_indicator_mm": float(ks_ind.max()),
        "audit_ref": "AUDIT-V207R P2 (R-12-02)",
    }


# --------------------------------------------------------------------------------------------------
# Điểm gần nhất chính xác + tọa độ trọng tâm
# --------------------------------------------------------------------------------------------------
def closest_on_mesh(V: Any, F: Any, points: Any, *, knn: int = 8, _cache: Optional[Dict[str, Any]] = None):
    """Với mỗi điểm: (khoảng cách chính xác tới mặt, chỉ số tam giác gần nhất, tọa độ trọng tâm (3) của điểm gần nhất).

    KD-tree trên tâm tam giác; xác nhận chính xác: tam giác ngoài ``knn`` láng giềng có khoảng cách >=
    d_k - r_max; điểm chưa được xác nhận quét lại bằng truy vấn bán kính (kết quả luôn chính xác).
    """
    v, f = _distance_mesh(V, F)
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        raise CrownBottomError("points: cần (K,3) hữu hạn")
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cent = (a + b + c) / 3.0
    rad = np.max(np.stack([np.linalg.norm(x - cent, axis=1) for x in (a, b, c)]), axis=0)
    # tam giác "lớn" (quạt nắp phẳng...) làm rmax toàn cục phình to: xử lý riêng bằng vét cạn
    med = float(np.median(rad))
    big = rad > 4.0 * med
    if int(big.sum()) > 5000:
        big = np.zeros_like(big)
    small_ids = np.nonzero(~big)[0]
    big_ids = np.nonzero(big)[0]
    rmax = float(rad[small_ids].max())
    tree = cKDTree(cent[small_ids])
    nt = small_ids.shape[0]
    k = max(1, min(int(knn), nt))
    dist = np.empty(pts.shape[0])
    tri = np.empty(pts.shape[0], dtype=np.int64)
    qpt = np.empty((pts.shape[0], 3))
    step = 20000

    def tri_closest(p, t):
        q = _point_tri_closest(p, a[t], b[t], c[t])
        diff = p - q
        return np.einsum("ij,ij->i", diff, diff), q

    for s0 in range(0, pts.shape[0], step):
        p = pts[s0:s0 + step]
        dk, nn = tree.query(p, k=k)
        nn = small_ids[np.asarray(nn).reshape(p.shape[0], k)]
        dk = np.asarray(dk).reshape(p.shape[0], k)
        best = np.full(p.shape[0], np.inf)
        bt = np.zeros(p.shape[0], dtype=np.int64)
        bq = np.zeros((p.shape[0], 3))
        for j in range(k):
            t = nn[:, j]
            d2, q = tri_closest(p, t)
            m = d2 < best
            best[m] = d2[m]
            bt[m] = t[m]
            bq[m] = q[m]
        for tb in big_ids:
            lo_b = np.minimum(np.minimum(a[tb], b[tb]), c[tb])
            hi_b = np.maximum(np.maximum(a[tb], b[tb]), c[tb])
            gap_box = np.maximum(np.maximum(lo_b - p, p - hi_b), 0.0)
            near = np.nonzero(np.einsum("ij,ij->i", gap_box, gap_box) < best)[0]
            if near.size == 0:
                continue
            t = np.full(near.size, tb, dtype=np.int64)
            d2, q = tri_closest(p[near], t)
            m = d2 < best[near]
            sel = near[m]
            best[sel] = d2[m]
            bt[sel] = tb
            bq[sel] = q[m]
        ub = np.sqrt(best)
        exact_ok = (k >= nt) | (ub <= dk[:, -1] - rmax)
        if not np.all(exact_ok):
            ii = np.nonzero(~exact_ok)[0]
            cand = tree.query_ball_point(p[ii], r=ub[ii] + rmax, return_sorted=False)
            lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(cand))
            if lens.sum():
                qi = np.repeat(ii, lens)
                ti = small_ids[np.concatenate([np.asarray(x, dtype=np.int64) for x in cand])]
                d2, q = tri_closest(p[qi], ti)
                order = np.lexsort((d2, qi))  # theo điểm, rồi khoảng cách tăng
                qs = qi[order]
                first = np.concatenate([[True], qs[1:] != qs[:-1]])
                sel = order[first]
                pi = qi[sel]
                m = d2[sel] < best[pi]
                pi, sel = pi[m], sel[m]
                best[pi] = d2[sel]
                bt[pi] = ti[sel]
                bq[pi] = q[sel]
        dist[s0:s0 + step] = np.sqrt(best)
        tri[s0:s0 + step] = bt
        qpt[s0:s0 + step] = bq
    # tọa độ trọng tâm của điểm gần nhất
    A0, B0, C0 = a[tri], b[tri], c[tri]
    v0, v1, v2 = B0 - A0, C0 - A0, qpt - A0
    d00 = np.einsum("ij,ij->i", v0, v0)
    d01 = np.einsum("ij,ij->i", v0, v1)
    d11 = np.einsum("ij,ij->i", v1, v1)
    d20 = np.einsum("ij,ij->i", v2, v0)
    d21 = np.einsum("ij,ij->i", v2, v1)
    den = d00 * d11 - d01 * d01
    if not np.isfinite(den).all() or np.any(den <= 0):
        raise CrownBottomError("degenerate barycentric denominator")
    bv = (d11 * d20 - d01 * d21) / den
    bw = (d00 * d21 - d01 * d20) / den
    bary = np.stack([1.0 - bv - bw, bv, bw], axis=1)
    if not np.isfinite(bary).all() or not np.isfinite(dist).all():
        raise CrownBottomError("nonfinite nearest point")
    bary = np.clip(bary, 0.0, None)
    bary /= bary.sum(axis=1, keepdims=True)
    return dist, tri, bary


def _interp(values: np.ndarray, F: np.ndarray, tri: np.ndarray, bary: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", values[F[tri]], bary)


# --------------------------------------------------------------------------------------------------
# Kiểm tra đầu vào
# --------------------------------------------------------------------------------------------------
def _check_margin(V: np.ndarray, F: np.ndarray, ids: Any) -> np.ndarray:
    try:
        m = np.asarray(ids)
    except Exception as exc:  # pragma: no cover
        raise CrownBottomError("margin_vertex_ids không chuyển được thành mảng") from exc
    if m.ndim != 1 or m.size < 3 or m.dtype.kind not in "iu":
        raise CrownBottomError("margin_vertex_ids: cần mảng nguyên 1 chiều >= 3 đỉnh (vòng khép kín)")
    m = m.astype(np.int64)
    if m.min() < 0 or m.max() >= V.shape[0]:
        raise CrownBottomError("margin: chỉ số đỉnh ngoài mesh (margin không nằm trên mesh)")
    if np.unique(m).size != m.size:
        raise CrownBottomError("margin: đỉnh lặp trong vòng (không phải vòng đơn)")
    if np.unique(V[m], axis=0).shape[0] != m.size:
        raise CrownBottomError("margin: repeated coordinates")
    return m


def _check_params_vs_mesh(p: CrownBottomParams) -> Tuple[float, float]:
    """Cận lưới theo K17 (sai số đỉnh iso <= sqrt(3)/2 s, nhân hệ Lipschitz của trường khe); trả (cận, khe nhỏ nhất)."""
    A = float(p.cement_spacer_mm)
    smax = _max_slope_s(p.profile, p.bias_c)
    lip = 1.0 + A * smax / float(p.transition_len_mm)
    gaps = [A]
    if p.min_thickness is not None:
        a = float(p.min_thickness.a_mm)
        gaps.append(a)
        lip += a * smax / float(p.min_thickness.T_mm)
    min_gap = min(gaps)
    bound = (math.sqrt(3.0) / 2.0) * float(p.spacing_mm) * lip
    if bound >= float(p.max_grid_to_gap_ratio) * min_gap:
        raise CrownBottomError(
            f"cận lưới {bound:.4g} mm >= {p.max_grid_to_gap_ratio} x khe nhỏ nhất khác 0 ({min_gap:.4g} mm): "
            "giảm spacing_mm hoặc nới tỉ lệ (có chủ đích)"
        )
    return bound, min_gap


# --------------------------------------------------------------------------------------------------
# Dựng
# --------------------------------------------------------------------------------------------------
def _remap_threshold(w_vertex: np.ndarray, g: float, L: float) -> np.ndarray:
    return transition_weight(w_vertex, g, L)



# --------------------------------------------------------------------------------------------------
# Cổng đầu vào + kiểm độc lập trắc địa (K23R H1, M4, L5)
# --------------------------------------------------------------------------------------------------
def _euclid_to_margin(V: np.ndarray, margin_pts: np.ndarray, r_max: float) -> np.ndarray:
    """Khoảng cách Euclid CHÍNH XÁC từ mỗi đỉnh tới đa tuyến margin (khép kín); inf nếu > ``r_max``.
    Là cận dưới của trắc địa trên mặt, độc lập với đồ thị cạnh/lưới tam giác."""
    a = margin_pts
    b = np.roll(margin_pts, -1, axis=0)
    mid = (a + b) / 2.0
    seg_len = np.linalg.norm(b - a, axis=1)
    rad = r_max + float(seg_len.max())
    tree = cKDTree(mid)
    cand = tree.query_ball_point(V, r=rad, return_sorted=False)
    out = np.full(V.shape[0], np.inf)
    lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(cand))
    if lens.sum() == 0:
        return out
    vi = np.repeat(np.arange(V.shape[0]), lens)
    si = np.concatenate([np.asarray(x, dtype=np.int64) for x in cand])
    ab = (b - a)[si]
    ap = V[vi] - a[si]
    t = np.clip(np.einsum("ij,ij->i", ap, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300), 0.0, 1.0)
    d = np.linalg.norm(ap - ab * t[:, None], axis=1)
    np.minimum.at(out, vi, d)
    return np.where(out <= r_max, out, np.inf)


def _slope_gap(p: CrownBottomParams) -> float:
    """Cận Lipschitz của khe theo w (mm khe / mm trắc địa) = A smax / L (+ a smax / T khi có bề dày tối thiểu)."""
    smax = _max_slope_s(p.profile, p.bias_c)
    sl = float(p.cement_spacer_mm) * smax / float(p.transition_len_mm)
    if p.min_thickness is not None:
        sl += float(p.min_thickness.a_mm) * smax / float(p.min_thickness.T_mm)
    return sl


def _input_gates(V: np.ndarray, F: np.ndarray, margin: np.ndarray, p: CrownBottomParams, reach: float) -> np.ndarray:
    """Kiểm đầu vào fail-closed; trả E (Euclid tới margin, inf ngoài ``reach``)."""
    rep = mesh_topology_report(V, F)
    if rep.n_components != 1:
        raise CrownBottomError(f"mesh đầu vào có {rep.n_components} thành phần (cần 1)")
    if margin.size < int(p.min_margin_vertices):
        raise CrownBottomError(f"margin chỉ có {margin.size} đỉnh < min_margin_vertices {p.min_margin_vertices}")
    mp = V[margin]
    perim = float(np.linalg.norm(np.roll(mp, -1, axis=0) - mp, axis=1).sum())
    if perim < float(p.min_margin_perimeter_mm):
        raise CrownBottomError(f"chu vi margin {perim:.4g} mm < min_margin_perimeter_mm {p.min_margin_perimeter_mm}")
    E = _euclid_to_margin(V, mp, reach)
    act = np.isfinite(E)
    # cạnh mesh trong vùng tác động quá dài so với L (và g > 0): nội suy f/trắc địa không còn đáng tin
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    ln = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    on = act[e[:, 0]] | act[e[:, 1]]
    scale = float(p.transition_len_mm)
    if float(p.no_cement_gap_mm) > 0.0:
        scale = min(scale, float(p.no_cement_gap_mm))
    if np.any(on):
        emax = float(ln[on].max())
        if emax > float(p.max_edge_to_transition_ratio) * scale:
            raise CrownBottomError(
                f"cạnh mesh dài nhất trong vùng tác động {emax:.4g} mm > {p.max_edge_to_transition_ratio} x "
                f"{scale:.4g} mm: chia nhỏ mesh (vd. subdivide_long_edges của K21) trước khi dựng")
    # góc lõm trong vùng tác động (trường phi gián đoạn ở trục trung gian: K23R M4)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    fn /= np.linalg.norm(fn, axis=1)[:, None]
    ed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]])
    fid = np.concatenate([np.arange(F.shape[0])] * 3)
    key = np.minimum(ed[:, 0], ed[:, 1]) * V.shape[0] + np.maximum(ed[:, 0], ed[:, 1])
    order = np.argsort(key, kind="stable")
    k1, k2 = order[0::2], order[1::2]
    if not np.array_equal(key[k1], key[k2]):  # pragma: no cover (mesh đã kiểm kín/đa tạp)
        raise CrownBottomError("không ghép được cạnh hai mặt")
    u = ed[k1, 0]
    conc = np.einsum("ij,ij->i", V[opp[k2]] - V[u], fn[fid[k1]]) > 1e-12 * max(1.0, float(np.abs(V).max()))
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fn[fid[k1]], fn[fid[k2]]), -1.0, 1.0)))
    in_act = act[ed[k1, 0]] | act[ed[k1, 1]]
    bad = conc & in_act & (ang > float(p.max_concave_dihedral_deg))
    if np.any(bad):
        raise CrownBottomError(
            f"{int(bad.sum())} cạnh lõm trong vùng tác động có góc tới {float(ang[bad].max()):.3g} độ > "
            f"max_concave_dihedral_deg {p.max_concave_dihedral_deg}: khe không xác định tốt ở góc lõm (K23R M4)")
    return E


def _check_geodesic_independent(E: np.ndarray, w: np.ndarray, p: CrownBottomParams, reach: float) -> float:
    """So trắc địa với cận dưới Euclid (độc lập đồ thị). Trả ``w_err_est`` = max(w - E) trên đỉnh tới được trong
    vùng tác động (cận trên ước lượng của sai số trắc địa; gồm cả độ cong thật nên bảo thủ).
    Raise: w < E (không thể), đỉnh có E << reach mà không tới được (không gán khe A một cách im lặng)."""
    act = np.isfinite(E)
    fin = np.isfinite(w)
    slope = _slope_gap(p)
    tol_w = float(p.gap_tol_mm) / slope
    with np.errstate(invalid="ignore"):
        low = act & fin & (w < E - (1e-6 + 0.01 * E))
    if np.any(low):
        raise CrownBottomError(f"trắc địa < khoảng cách Euclid tại {int(low.sum())} đỉnh (không thể): trắc địa sai")
    miss = act & ~fin & (E <= reach - tol_w)
    if np.any(miss):
        raise CrownBottomError(
            f"{int(miss.sum())} đỉnh cách margin (Euclid) <= {reach - tol_w:.4g} mm nhưng trắc địa không tới được: "
            "mesh thưa/đứt đoạn hoặc cạnh quá dài; không gán khe A cho các đỉnh này")
    use = act & fin
    est = float(np.max(w[use] - E[use])) if np.any(use) else 0.0
    if slope * est > float(p.gap_tol_mm):
        raise CrownBottomError(
            f"sai số trắc địa ước lượng {est:.4g} mm (so với cận dưới Euclid) x độ dốc khe {slope:.3g} = "
            f"{slope * est:.4g} mm > gap_tol_mm {p.gap_tol_mm}: trắc địa không đủ tin cậy trên mesh này")
    return est


def _angle_weighted_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(V)
    for i in range(3):
        a, b, c = V[F[:, i]], V[F[:, (i + 1) % 3]], V[F[:, (i + 2) % 3]]
        e1, e2 = b - a, c - a
        n = np.cross(e1, e2)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
        cosang = np.einsum("ij,ij->i", e1, e2) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-300)
        ang = np.arccos(np.clip(cosang, -1.0, 1.0))
        np.add.at(vn, F[:, i], n * ang[:, None])
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-300)[:, None]


def _signed(V: np.ndarray, F: np.ndarray, pts: np.ndarray, dist: np.ndarray, tri: np.ndarray, bary: np.ndarray) -> np.ndarray:
    """Khoảng cách CÓ DẤU tới mesh kín hướng ra ngoài (âm = trong): dấu theo pháp tuyến mặt (điểm gần nhất ở
    giữa mặt) hoặc pháp tuyến đỉnh trọng số góc nội suy (ở cạnh/đỉnh)."""
    a, b, c = V[F[tri, 0]], V[F[tri, 1]], V[F[tri, 2]]
    q = a * bary[:, :1] + b * bary[:, 1:2] + c * bary[:, 2:3]
    fn = np.cross(b - a, c - a)
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-300)[:, None]
    vn = _angle_weighted_vertex_normals(V, F)
    nv = (vn[F[tri, 0]] * bary[:, :1] + vn[F[tri, 1]] * bary[:, 1:2] + vn[F[tri, 2]] * bary[:, 2:3])
    n = np.where((bary.min(axis=1) > 1e-6)[:, None], fn, nv)
    side = np.einsum("ij,ij->i", pts - q, n)
    return np.where(side < 0.0, -dist, dist)


def _sample_points(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    cent = (a + b + c) / 3.0
    mids = np.concatenate([(a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0])
    return np.concatenate([verts, mids, cent])


def _check_result_mesh(name: str, verts: np.ndarray, faces: np.ndarray, vol_in: float) -> float:
    rep = mesh_topology_report(verts, faces)
    if not (rep.is_closed_manifold and rep.is_watertight and rep.is_oriented):
        raise CrownBottomError(f"{name}: mesh kết quả không kín/đa tạp/định hướng nhất quán")
    if rep.n_components != 1:
        raise CrownBottomError(f"{name}: mesh kết quả có {rep.n_components} thành phần (cần 1)")
    if rep.signed_volume is None or not math.isfinite(rep.signed_volume) or rep.signed_volume <= vol_in:
        raise CrownBottomError(f"{name}: thể tích có dấu {rep.signed_volume} không lớn hơn mesh gốc ({vol_in}): offset sai chiều")
    if rep.n_zero_area_faces > 0:
        raise CrownBottomError(f"{name}: mesh kết quả có {rep.n_zero_area_faces} mặt diện tích 0")
    return float(rep.signed_volume)


def _verify_surface(name: str, verts: np.ndarray, faces: np.ndarray, V: np.ndarray, F: np.ndarray,
                    f_g: np.ndarray, f_T: Optional[np.ndarray], p: CrownBottomParams, grid_bound: float,
                    geo_err_mm: float = 0.0, intaglio: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> Dict[str, Any]:
    """Đo khe thực tại vertex + trung điểm cạnh + tâm mặt bằng khoảng cách chính xác tới mesh gốc (không dùng lưới)."""
    pts = _sample_points(verts, faces)
    dist, tri, bary = closest_on_mesh(V, F, pts, knn=p.knn)
    A, g, L = float(p.cement_spacer_mm), float(p.no_cement_gap_mm), float(p.transition_len_mm)
    fg = _interp(f_g, F, tri, bary)
    exp = gap_from_weight(fg, A, p.profile, p.bias_c)
    if f_T is not None:
        ft = _interp(f_T, F, tri, bary)
        a = float(p.min_thickness.a_mm)  # type: ignore[union-attr]
        exp = exp + gap_from_weight(ft, a, p.profile, p.bias_c)
    sd = _signed(V, F, pts, dist, tri, bary)
    err = sd - exp
    tol = float(p.gap_tol_mm)
    max_abs = float(np.max(np.abs(err)))
    slope = _slope_gap(p)
    est_total = max_abs + slope * geo_err_mm  # ƯỚC LƯỢNG, không phải cận (K23R2-1)
    min_sd = float(sd.min())
    rep: Dict[str, Any] = {
        "surface": name,
        "n_samples": int(pts.shape[0]),
        "gap_tol_mm": tol,
        "grid_bound_estimate_mm": grid_bound,
        "max_abs_gap_error_mm": max_abs,
        "mean_abs_gap_error_mm": float(np.mean(np.abs(err))),
        "rms_gap_error_mm": float(math.sqrt(float(np.mean(err * err)))),
        "min_signed_distance_mm": min_sd,
        "max_penetration_mm": float(p.max_penetration_mm),
        "estimated_geodesic_error_mm": float(geo_err_mm),
        "estimated_gap_error_incl_geodesic_mm": est_total,
        "note_error": "ƯỚC LƯỢNG, KHÔNG phải cận: max_abs_gap_error đo khe thật nhưng dùng f của chính trắc địa; estimated_* = max_abs + độ dốc khe x (max(w - Euclid)). Cổng an toàn chỉ dựa trên đo trực tiếp mesh kết quả (khoảng cách có dấu: max_penetration_mm, gap_tol_mm).",
    }
    if min_sd < -float(p.max_penetration_mm):
        raise CrownBottomError(
            f"{name}: mặt xuyên vào mesh gốc {-min_sd:.4g} mm > max_penetration_mm {p.max_penetration_mm}")
    if max_abs > tol:
        raise CrownBottomError(f"{name}: khe đo lại lệch khe mong muốn {max_abs:.4g} mm > cận {tol:.4g} mm")
    if est_total > tol:
        raise CrownBottomError(
            f"{name}: khe ước lượng {est_total:.4g} mm (đo {max_abs:.4g} + độ dốc {slope:.3g} x sai số trắc địa "
            f"ước lượng {geo_err_mm:.4g} mm) > cận {tol:.4g} mm")
    seal = fg >= 1.0 - 1e-12
    far = fg <= 1e-12
    rep["n_seal_zone"] = int(np.count_nonzero(seal))
    rep["n_far_zone"] = int(np.count_nonzero(far))
    if f_T is None:
        rep["max_gap_in_seal_zone_mm"] = float(np.abs(sd[seal]).max()) if np.any(seal) else None
        rep["max_abs_dev_from_A_in_far_zone_mm"] = float(np.abs(sd[far] - A).max()) if np.any(far) else None
        if rep["max_gap_in_seal_zone_mm"] is not None and rep["max_gap_in_seal_zone_mm"] > tol:
            raise CrownBottomError(f"{name}: khe trong dải g = {rep['max_gap_in_seal_zone_mm']:.4g} mm > cận {tol:.4g} mm")
        if rep["max_abs_dev_from_A_in_far_zone_mm"] is not None and rep["max_abs_dev_from_A_in_far_zone_mm"] > tol:
            raise CrownBottomError(f"{name}: khe vùng xa lệch A {rep['max_abs_dev_from_A_in_far_zone_mm']:.4g} mm > cận {tol:.4g} mm")
        # đơn điệu theo w nội suy tại điểm gần nhất (dải chuyển)
        # f nội suy -> w tương đương: dùng chính f (đơn điệu giảm theo w) để chia khoảng
        trans = (fg > 1e-12) & (fg < 1.0 - 1e-12)
        nb = int(p.n_monotone_bins)
        med = []
        if np.any(trans):
            edges = np.linspace(0.0, 1.0, nb + 1)
            bi = np.clip(np.digitize(fg[trans], edges) - 1, 0, nb - 1)
            dd = sd[trans]
            for k in range(nb):
                sel = bi == k
                med.append(float(np.median(dd[sel])) if np.any(sel) else None)
        # khe phải GIẢM khi f tăng (w giảm): các bin theo f tăng -> median giảm (cho phép lệch tol)
        vals = [m for m in med if m is not None]
        mono = all(vals[i + 1] <= vals[i] + tol for i in range(len(vals) - 1)) if vals else True
        rep["transition_bin_median_gap_mm_by_increasing_f"] = med
        rep["monotone_ok"] = bool(mono)
        if not mono:
            raise CrownBottomError(f"{name}: khe không đơn điệu trong dải chuyển (cận {tol:.4g} mm)")
    if f_T is not None and intaglio is not None:
        # bề dày tối thiểu: khoảng cách thật tới mặt trong mão >= delta = a(1-S(f_T)) - tol (K23R M3)
        dd, _, _ = closest_on_mesh(intaglio[0], intaglio[1], pts, knn=p.knn)
        delta = gap_from_weight(ft, float(p.min_thickness.a_mm), p.profile, p.bias_c)  # type: ignore[union-attr]
        deficit = float(np.max(delta - dd))
        rep["min_thickness_max_deficit_mm"] = deficit
        rep["envelope_to_intaglio_distance_min_mm"] = float(dd.min())
        rep["envelope_to_intaglio_distance_max_mm"] = float(dd.max())
        if deficit > tol:
            raise CrownBottomError(
                f"{name}: bề dày thật thấp hơn a(1-S) tới {deficit:.4g} mm > cận {tol:.4g} mm (bề dày tối thiểu không đạt)")
    return rep


def build_crown_bottom(
    vertices: Any,
    faces: Any,
    margin_vertex_ids: Any,
    params: CrownBottomParams,
) -> CrownBottomResult:
    """Dựng mặt trong mão (và đường bao bề dày tối thiểu nếu bật) từ mesh trụ/abutment KÍN và vòng margin.

    ``margin_vertex_ids``: chỉ số đỉnh của vòng margin TRÊN CHÍNH mesh này (K21: ``MarginLineResult.vertex_ids``
    kèm ``V``/``F`` của kết quả đó, hoặc dùng :func:`crown_bottom_from_margin`).
    """
    if not isinstance(params, CrownBottomParams):
        raise CrownBottomError("params phải là CrownBottomParams")
    params.validate()
    try:
        V, F, vol_in = validate_closed_mesh(vertices, faces)
    except MeshOffsetError as exc:
        raise CrownBottomError(f"mesh đầu vào không hợp lệ (cần mesh kín, đa tạp, pháp tuyến ra ngoài): {exc}") from exc
    margin = _check_margin(V, F, margin_vertex_ids)
    grid_bound, _ = _check_params_vs_mesh(params)

    A, g, L = float(params.cement_spacer_mm), float(params.no_cement_gap_mm), float(params.transition_len_mm)
    s = float(params.spacing_mm)
    mt = params.min_thickness
    reach = g + L
    if mt is not None:
        reach = max(reach, float(mt.T_mm))
    E = _input_gates(V, F, margin, params, reach)
    steep_rep = assess_steep_surface(
        V,
        F,
        steep_dihedral_deg=float(params.steep_dihedral_warning_deg),
        active_mask=np.isfinite(E),
    )
    if params.fail_on_steep_surface and steep_rep["steep_surface_warning"]:
        raise CrownBottomError(
            f"bề mặt đáy mão gấp gắt trong vùng tác động: {steep_rep['n_steep_edges']} cạnh có góc nhị diện tới "
            f"{steep_rep['max_dihedral_deg']:.2f}° >= {steep_rep['steep_dihedral_threshold_deg']:.2f}° "
            "(AUDIT-V207R fail_on_steep_surface)"
        )
    try:
        partition = _partition_margin(V, F, margin)
    except MarginLineError as exc:
        raise CrownBottomError(str(exc)) from exc
    w_vertex = geodesic_from_margin(V, F, margin, cutoff_mm=reach, method=params.geodesic_method)
    geo_err = _check_geodesic_independent(E, w_vertex, params, reach)
    f_g = _remap_threshold(w_vertex, g, L)
    f_T = None
    if mt is not None:
        T = float(mt.T_mm)
        f_T = _remap_threshold(w_vertex, 0.0, T)
    gap_max = A + (float(mt.a_mm) if mt is not None else 0.0)

    band = gap_max + 3.0 * s
    margin_box = band + 2.0 * s
    lo = V.min(axis=0) - margin_box - _ORIGIN_JITTER * s
    hi = V.max(axis=0) + margin_box
    shape_f = np.ceil((hi - lo) / s) + 1.0
    n_vox = float(np.prod(shape_f))
    if not math.isfinite(n_vox) or n_vox > float(params.max_voxels):
        raise CrownBottomError(f"lưới {n_vox:.3g} nút vượt giới hạn {params.max_voxels}: tăng spacing_mm")
    shape = tuple(int(x) for x in shape_f)
    try:
        sdg = signed_distance_grid(V, F, origin=lo, shape=shape, spacing_mm=s, band_mm=band,
                                   max_voxels=params.max_voxels, max_pair_evals=params.max_pair_evals)
    except MeshOffsetError as exc:
        raise CrownBottomError(f"SDF thất bại: {exc}") from exc
    phi0 = sdg.phi
    flat = phi0.reshape(-1)
    inband = np.abs(flat) < np.float32(band) * np.float32(1.0 - 1e-6)
    ids = np.nonzero(inband)[0]
    ny, nz = shape[1], shape[2]
    gi = ids // (ny * nz)
    gj = (ids // nz) % ny
    gk = ids % nz
    pos = np.stack([lo[0] + gi * s, lo[1] + gj * s, lo[2] + gk * s], axis=1)
    dist, tri, bary = closest_on_mesh(V, F, pos, knn=params.knn)
    sign = np.where(flat[ids] < 0, -1.0, 1.0)
    fg_n = _interp(f_g, F, tri, bary)
    gap_n = gap_from_weight(fg_n, A, params.profile, params.bias_c)
    gap_env_n = gap_n.copy()
    if mt is not None:
        ft_n = _interp(f_T, F, tri, bary)  # type: ignore[arg-type]
        gap_env_n = gap_n + gap_from_weight(ft_n, float(mt.a_mm), params.profile, params.bias_c)

    def make_phi(gap_nodes: np.ndarray, gmax: float) -> np.ndarray:
        phi = np.where(flat < 0, -np.float32(band) - np.float32(gmax), np.float32(band) - np.float32(gmax)).astype(np.float32)
        phi[ids] = (sign * dist - gap_nodes).astype(np.float32)
        return phi.reshape(shape)

    out: Dict[str, Any] = {}
    phi_a = make_phi(gap_n, A)
    try:
        verts, fcs, _closed, _euler = iso_surface_closed(phi_a, s, lo, empty_msg="iso-surface mặt trong mão rỗng")
    except MeshOffsetError as exc:
        raise CrownBottomError(f"dựng mặt trong mão thất bại (fail closed): {exc}") from exc
    _check_result_mesh("intaglio", verts, fcs, vol_in)
    ver_a = _verify_surface("intaglio", verts, fcs, V, F, f_g, None, params, grid_bound, geo_err)
    ver_a["steep_surface_warning"] = bool(steep_rep["steep_surface_warning"])
    ver_a["max_active_dihedral_deg"] = float(steep_rep["max_dihedral_deg"])
    env_v = env_f = None
    verification: Dict[str, Any] = {
        "intaglio": ver_a,
        "steep_surface_warning": bool(steep_rep["steep_surface_warning"]),
        "steep_surface": steep_rep,
    }
    if mt is not None:
        phi_b = make_phi(gap_env_n, gap_max)
        try:
            env_v, env_f, _c2, _e2 = iso_surface_closed(phi_b, s, lo, empty_msg="iso-surface đường bao rỗng")
        except MeshOffsetError as exc:
            raise CrownBottomError(f"dựng đường bao bề dày tối thiểu thất bại (fail closed): {exc}") from exc
        _check_result_mesh("envelope", env_v, env_f, vol_in)
        ver_b = _verify_surface("envelope", env_v, env_f, V, F, f_g, f_T, params, grid_bound, geo_err,
                                intaglio=(verts, fcs))
        verification["envelope"] = ver_b
    prov = {
        "module": "ivn.crown_bottom (K23)",
        "formula": "gap = A*(1-S(f)); f(w) = 1 (w<=g) | 1-(w-g)/L | 0; surface = {d_signed = gap}",
        "profile": params.profile,
        "geodesic_method": params.geodesic_method,
        "seed_source": "margin_vertex_ids",
        "seed_count": int(margin.size),
        "margin_partition": partition,
        "geodesic_is_exact": False,
        "grid_bound_estimate_mm": grid_bound,
        "grid_shape": [int(x) for x in shape],
        "n_band_nodes": int(ids.size),
        "n_unreached_vertices": int(np.count_nonzero(~np.isfinite(w_vertex))),
        "synthetic_only": True,
        "label": "RESEARCH ONLY - KHÔNG DÙNG ĐIỀU TRỊ",
        "geodesic_error_estimate_mm": geo_err,
        "steep_surface_warning": bool(steep_rep["steep_surface_warning"]),
        "steep_surface_max_dihedral_deg": float(steep_rep["max_dihedral_deg"]),
        "note": "mô phỏng công thức BSR (R_G2 §1,§2,§4,§5), không phải chạy BlueSky; hằng là giá trị người gọi đặt",
    }
    return CrownBottomResult(
        vertices=verts, faces=fcs, envelope_vertices=env_v, envelope_faces=env_f,
        w_vertex=w_vertex, f_vertex=f_g, verification=verification, provenance=prov,
    )


def crown_bottom_from_margin(margin_result: Any, params: CrownBottomParams) -> CrownBottomResult:
    """Tiện ích: dùng ``MarginLineResult`` của ``ivn.margin_line`` (mesh ``V``/``F`` đã dùng + ``vertex_ids``)."""
    for attr in ("V", "F", "vertex_ids"):
        if not hasattr(margin_result, attr):
            raise CrownBottomError(f"margin_result thiếu thuộc tính {attr}")
    if getattr(margin_result, "closed", True) is not True:
        raise CrownBottomError("open margin")
    if isinstance(margin_result, MarginLineResult):
        # After clean/remesh even an in-range ID can point at a different sheet.
        v, f, ids = margin_result.V, margin_result.F, margin_result.vertex_ids
        if (margin_result.provenance.get("margin_mesh_sha256") != _margin_digest(v, f, ids)
                or not np.array_equal(v[ids], margin_result.points)):
            raise CrownBottomError("margin mesh or vertex IDs changed, trace again")
    return build_crown_bottom(margin_result.V, margin_result.F, margin_result.vertex_ids, params)


@dataclass(frozen=True)
class CervicalJoin:
    """Designated crown faces to retain and a fixed, oriented open bottom patch.

    Faces are selected by the caller before deformation. No plane, automatic
    trimming threshold or inferred intaglio is substituted for that cut.
    """
    outer_face_ids: Any
    bottom_vertices_lps: Any
    bottom_faces: Any


def stitch_cervical_band(vertices, faces, join: CervicalJoin, axis):
    """Join two oriented boundaries in CBCT_LPS without resampling.

    The polar sweep consumes one edge at a time (DentCraft crown.rs).
    Return the assembled envelope and indices of its original basal rim.
    """
    from .crown import _MeshQueryAccel, _surface_crossing, _unit_direction

    if not isinstance(join, CervicalJoin):
        raise CrownBottomError("CervicalJoin required")
    ids = np.asarray(join.outer_face_ids)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or ids.min() < 0
            or ids.max() >= len(faces) or len(np.unique(ids)) != len(ids)):
        raise CrownBottomError("Invalid outer face selection")

    def patch(v, f):
        report = mesh_topology_report(v, f)
        if (report.n_components != 1 or len(report.boundary_loops) != 1
                or not report.boundary_loops[0].simple or report.n_nonmanifold_edges
                or report.n_nonmanifold_vertices or not report.is_oriented
                or report.n_index_degenerate_faces or report.n_zero_area_faces):
            raise CrownBottomError("Expected a single oriented patch with one simple rim")
        used = np.unique(f)
        return (np.asarray(v, float)[used], np.searchsorted(used, f),
                np.searchsorted(used, report.boundary_loops[0].vertices))

    bottom, bf, lower = patch(join.bottom_vertices_lps, join.bottom_faces)
    top, tf, upper = patch(vertices, np.asarray(faces)[ids])
    if _surface_crossing(_MeshQueryAccel(bottom, bf), _MeshQueryAccel(top, tf), include_touch=True):
        raise CrownBottomError("Cervical patches intersect before stitching")
    axis = _unit_direction(axis, "occlusal direction")
    origin = bottom[lower].mean(axis=0)
    radial = bottom[lower[0]] - origin
    x = _unit_direction(radial - axis * (radial @ axis), "margin radius")
    y = np.cross(axis, x)

    def ordered(v, ring):
        p = v[ring] - origin
        angle = np.arctan2(p @ y, p @ x)
        steps = np.mod(np.roll(angle, -1) - angle + np.pi, 2 * np.pi) - np.pi
        if np.any(np.abs(steps) >= np.pi) or round(steps.sum() / (2 * np.pi)) != 1:
            raise CrownBottomError("Rim winding or angular order is invalid")
        if np.any(steps <= 0):
            return None
        # Advance at the angular bisector of each edge. Using its endpoint
        # can fold a coplanar strip back over a much denser inner polygon.
        angle = np.mod(angle - np.roll(steps, 1) / 2, 2 * np.pi)
        start = np.argmin(angle)
        ring = np.roll(ring, -start)
        angle = np.roll(angle, -start)
        # Start both walks just before the same angular seam, even
        # when the first vertices do not have the same polar angle.
        return np.r_[ring[-1], ring], angle

    def by_length(v, ring, start):
        ring = np.roll(ring, -start)
        walk = np.r_[ring, ring[0]]
        lengths = np.linalg.norm(np.diff(v[walk], axis=0), axis=1)
        return walk, (np.cumsum(lengths) - lengths / 2) / lengths.sum()

    low, high = ordered(bottom, lower[::-1]), ordered(top, upper)
    if low is None or high is None:
        # Voxel cuts may double back in angle. Only bridge axially separated
        # rims, retaining their exact directed edge walks and one full turn.
        if (bottom[lower] @ axis).max() >= (top[upper] @ axis).min():
            raise CrownBottomError("Nonpolar rims require axial separation")
        start = np.argmin(np.linalg.norm(top[upper] - bottom[lower[0]], axis=1))
        low = by_length(bottom, np.roll(lower[::-1], 1), 0)
        high = by_length(top, upper, start)
    a, ta = low
    b, tb = high
    b += len(bottom)
    i = j = 0
    strip = []
    for advance_lower in np.argsort(np.r_[ta, tb], kind="stable") < len(ta):
        left, right = a[i], b[j]
        if advance_lower:
            i += 1
            tip = a[i]
        else:
            j += 1
            tip = b[j]
        strip.append((left, tip, right))
    v = np.vstack((bottom, top))
    f = np.vstack((bf, tf + len(bottom), strip))
    report = mesh_topology_report(v, f)
    if (not report.is_closed_manifold or report.n_components != 1 or report.n_duplicate_vertices
            or report.n_zero_area_faces or not np.isfinite(report.signed_volume) or report.signed_volume <= 0):
        raise CrownBottomError("Invalid stitched material boundary")
    # Incidence and signed volume alone cannot detect a folded band. Keep
    # original indices so the intersection test can distinguish seam edges
    # from penetrations into either patch or another part of the band.
    if _surface_crossing(_MeshQueryAccel(v, f[-len(strip):]), _MeshQueryAccel(v, f),
                         include_touch=True, shared_indices=True):
        raise CrownBottomError("Self-intersection at cervical band")
    return v, f, lower, len(strip)


# --------------------------------------------------------------------------------------------------
# V2-76 (AUDIT-V272 P2-1): Kiểm đóng / không suy biến / không tự cắt & bám trắc địa vòng margin
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MarginSnapResult:
    """Kết quả bám vòng điểm điều khiển margin (>= 3 mốc) bằng trắc địa nội tại ``dijkstra_ks`` (NHÁP)."""

    control_points_lps: np.ndarray
    curve_points_lps: np.ndarray
    vertex_ids: np.ndarray
    control_vertex_ids: np.ndarray
    leg_geodesic_lengths_mm: Tuple[float, ...]
    total_length_mm: float
    geodesic_method: str
    steep_surface_warning: bool
    max_dihedral_deg: float
    closed: bool = True
    status: str = field(init=False, default="ESTIMATED")
    label: str = field(init=False, default="RESEARCH ONLY")
    requires_doctor_confirmation: bool = field(init=False, default=True)
    review_status: str = field(init=False, default="draft")
    frame: str = field(init=False, default="CBCT_LPS")


def _has_bool_nested(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.dtype == np.dtype(object):
            return any(_has_bool_nested(x) for x in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_nested(x) for x in obj)
    return False


def _positive_scalar_cb(name: str, value: Any) -> float:
    if isinstance(value, (bool, np.bool_, str, bytes)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise CrownBottomError(f"{name}: cần số thực hữu hạn > 0")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise CrownBottomError(f"{name}: cần số thực hữu hạn > 0, nhận {value!r}")
    return out


def _orient2d_exact_sign(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> int:
    ax, ay = float(a[0]), float(a[1])
    bx, by = float(b[0]), float(b[1])
    cx, cy = float(c[0]), float(c[1])
    ux, uy = bx - ax, by - ay
    vx, vy = cx - ax, cy - ay
    det = ux * vy - uy * vx
    err_bound = 16.0 * np.finfo(np.float64).eps * (abs(ux * vy) + abs(uy * vx))
    if abs(det) > err_bound:
        return 1 if det > 0.0 else -1
    exact = (Fraction(bx) - Fraction(ax)) * (Fraction(cy) - Fraction(ay)) - (
        Fraction(by) - Fraction(ay)
    ) * (Fraction(cx) - Fraction(ax))
    if exact > 0:
        return 1
    if exact < 0:
        return -1
    return 0


def _on_segment_exact_2d(a: np.ndarray, p: np.ndarray, b: np.ndarray) -> bool:
    ax, ay = Fraction(float(a[0])), Fraction(float(a[1]))
    bx, by = Fraction(float(b[0])), Fraction(float(b[1]))
    px, py = Fraction(float(p[0])), Fraction(float(p[1]))
    return min(ax, bx) <= px <= max(ax, bx) and min(ay, by) <= py <= max(ay, by)


def _pt_seg_dist2_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab0 = float(b[0] - a[0])
    ab1 = float(b[1] - a[1])
    ap0 = float(p[0] - a[0])
    ap1 = float(p[1] - a[1])
    denom = ab0 * ab0 + ab1 * ab1
    if denom <= 0.0:
        return ap0 * ap0 + ap1 * ap1
    t = (ap0 * ab0 + ap1 * ab1) / denom
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    dx = ap0 - t * ab0
    dy = ap1 - t * ab1
    return dx * dx + dy * dy


def _segments_intersect_2d_exact(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray, touch_tol: float
) -> bool:
    s1 = _orient2d_exact_sign(p1, p2, p3)
    s2 = _orient2d_exact_sign(p1, p2, p4)
    s3 = _orient2d_exact_sign(p3, p4, p1)
    s4 = _orient2d_exact_sign(p3, p4, p2)
    if (s1 * s2 < 0) and (s3 * s4 < 0):
        return True
    if s1 == 0 and _on_segment_exact_2d(p1, p3, p2):
        return True
    if s2 == 0 and _on_segment_exact_2d(p1, p4, p2):
        return True
    if s3 == 0 and _on_segment_exact_2d(p3, p1, p4):
        return True
    if s4 == 0 and _on_segment_exact_2d(p3, p2, p4):
        return True
    tol2 = touch_tol * touch_tol
    return (
        _pt_seg_dist2_2d(p3, p1, p2) <= tol2
        or _pt_seg_dist2_2d(p4, p1, p2) <= tol2
        or _pt_seg_dist2_2d(p1, p3, p4) <= tol2
        or _pt_seg_dist2_2d(p2, p3, p4) <= tol2
    )


def _closed_polygon_has_self_intersection_2d(uv: np.ndarray) -> bool:
    """Kiểm tự cắt cạnh không kề trên đa giác khép kín 2D (bất biến SO(2), đối xứng xoay vòng & đảo chiều)."""
    m = len(uv)
    if m < 4:
        return False
    p1 = uv
    p2 = np.roll(uv, -1, axis=0)
    min_x = np.minimum(p1[:, 0], p2[:, 0])
    max_x = np.maximum(p1[:, 0], p2[:, 0])
    min_y = np.minimum(p1[:, 1], p2[:, 1])
    max_y = np.maximum(p1[:, 1], p2[:, 1])
    scale = max(1.0, float(np.max(np.hypot(uv[:, 0], uv[:, 1]))))
    touch_tol = max(1e-12, 64.0 * np.finfo(np.float64).eps * scale)
    order = np.argsort(min_x, kind="mergesort")
    for pos_a in range(m):
        i = int(order[pos_a])
        hi_x = float(max_x[i]) + touch_tol
        lo_y = float(min_y[i]) - touch_tol
        hi_y = float(max_y[i]) + touch_tol
        for pos_b in range(pos_a + 1, m):
            j = int(order[pos_b])
            if float(min_x[j]) > hi_x:
                break
            diff = abs(i - j)
            if diff <= 1 or diff == m - 1:
                continue
            if float(max_y[j]) < lo_y or float(min_y[j]) > hi_y:
                continue
            if _segments_intersect_2d_exact(p1[i], p2[i], p1[j], p2[j], touch_tol):
                return True
    return False


def validate_closed_margin_loop(
    points: Any,
    *,
    vertex_ids: Any = None,
    name: str = "margin",
) -> np.ndarray:
    """Xác minh vòng biên margin 3D khép kín hợp lệ (bất biến SE(3), đối xứng dịch vòng & đảo thứ tự).

    Từ chối fail-closed (:class:`CrownBottomError`):
    - Đầu vào ``bool`` / ``NaN`` / ``Inf`` / ``< 3`` đỉnh hoặc chỉ số đỉnh lặp (vòng gập đôi / đi chung đỉnh).
    - Đỉnh trùng nhau trong 3D hoặc hai cạnh kề gập ngược ``>= 170°``.
    - Cấu hình đồng tuyến / suy biến diện tích ~0 (tỉ số trị riêng PCA ``w[1]/w[2] <= 1e-4`` hoặc tỉ số đẳng chu
      Stokes 3D ``4*pi*||A||/P^2 < 0.015``).
    - Vòng tự cắt / thứ tự chéo hình nơ (``A-C-B-D``) trên mặt phẳng PCA chính và mặt phẳng pháp tuyến diện tích Stokes.
    """
    if points is None or isinstance(points, (str, bytes)) or _has_bool_nested(points):
        raise CrownBottomError(f"{name}: tọa độ điểm vòng margin không hợp lệ (không nhận bool/chuỗi/None)")
    try:
        arr = np.asarray(points)
    except (TypeError, ValueError) as exc:
        raise CrownBottomError(f"{name}: không chuyển được thành mảng điểm 3D") from exc
    if arr.dtype == np.dtype(bool) or np.iscomplexobj(arr) or arr.dtype.kind not in "fiu":
        raise CrownBottomError(f"{name}: tọa độ điểm vòng margin phải là số thực hữu hạn")
    pts = arr.astype(np.float64, copy=True)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 3 or not np.all(np.isfinite(pts)):
        raise CrownBottomError(f"{name}: vòng margin khép kín cần >= 3 điểm 3D hữu hạn")
    m = int(pts.shape[0])

    if vertex_ids is not None:
        if isinstance(vertex_ids, (str, bytes)) or _has_bool_nested(vertex_ids):
            raise CrownBottomError(f"{name}: chỉ số đỉnh vòng margin không hợp lệ")
        try:
            vids = np.asarray(vertex_ids)
        except (TypeError, ValueError) as exc:
            raise CrownBottomError(f"{name}: chỉ số đỉnh vòng margin không hợp lệ") from exc
        if vids.ndim != 1 or vids.size != m or vids.dtype.kind not in "iu":
            raise CrownBottomError(f"{name}: vertex_ids phải là mảng nguyên 1 chiều khớp số điểm vòng ({m})")
        if int(vids.min()) < 0:
            raise CrownBottomError(f"{name}: vertex_ids không được chứa chỉ số đỉnh âm")
        if np.unique(vids).size != m:
            raise CrownBottomError(f"{name}: vòng margin đi qua đỉnh lặp (gập đôi hoặc tự cắt trên lưới)")

    # Khử trung bình hai lượt để bất biến tịnh tiến SE(3) ở ||t|| >= 1000 mm
    q = pts - pts.mean(axis=0)
    q = q - q.mean(axis=0)

    seg_vecs = np.roll(q, -1, axis=0) - q
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    perim = float(seg_lens.sum())
    if not math.isfinite(perim) or perim <= 1e-6:
        raise CrownBottomError(f"{name}: chu vi vòng margin suy biến")
    min_seg_tol = max(1e-9, 1e-7 * (perim / float(m)))
    if np.any(seg_lens <= min_seg_tol):
        raise CrownBottomError(f"{name}: hai điểm liên tiếp trên vòng margin bị trùng nhau")

    pair_dists, _ = cKDTree(q).query(q, k=2)
    if float(np.min(pair_dists[:, 1])) <= min_seg_tol:
        raise CrownBottomError(f"{name}: vòng margin có hai trạm không kề trùng tọa độ 3D (nút thắt / tự chạm)")

    seg_dirs = seg_vecs / seg_lens[:, None]
    prev_dirs = np.roll(seg_dirs, 1, axis=0)
    if np.any(np.sum(prev_dirs * seg_dirs, axis=1) <= -0.985):
        raise CrownBottomError(f"{name}: vòng margin có bước gập ngược hairpin >= 170°")

    cov = (q.T @ q) / float(m)
    w, v = np.linalg.eigh(cov)
    if not np.all(np.isfinite(w)) or float(w[2]) <= 1e-18 or float(w[1]) <= 1e-4 * float(w[2]):
        raise CrownBottomError(f"{name}: các điểm vòng margin đồng tuyến hoặc suy biến thành dải diện tích ~0")

    # Diện tích vector Stokes 3D & tỉ số đẳng chu 4*pi*||A||/P^2 (bất biến SE(3), dịch vòng & đảo thứ tự).
    # Chặn vòng gập đôi diện tích 0 và hình nơ đối xứng (hai thùy ngược dấu tự triệt tiêu A_vec = 0).
    area_vec = 0.5 * np.cross(q, np.roll(q, -1, axis=0)).sum(axis=0)
    area_norm = float(np.linalg.norm(area_vec))
    q_iso = 4.0 * math.pi * area_norm / (perim * perim)
    if not math.isfinite(q_iso) or q_iso < 0.015:
        raise CrownBottomError(
            f"{name}: vòng margin khép kín suy biến diện tích gần 0 hoặc chéo tự triệt tiêu (Q_iso={q_iso:.4g})"
        )

    # Chiếu trực giao lên mặt phẳng vuông góc pháp tuyến diện tích Stokes n_area = A_vec / ||A_vec||
    # (dựng cơ sở trực chuẩn nội tại từ trục PCA v[:, 2]/v[:, 1] để bất biến SE(3) tuyệt đối).
    # Theo định lý đường cong Jordan: nếu hình chiếu phẳng uv_area là đa giác đơn không tự cắt và có diện tích
    # dương (||A_vec||), đường cong 3D là đồ thị đơn trị trên biên đĩa tô-pô (hỗ trợ cả đường hoàn tất yên ngựa
    # 3D cao ở kẽ răng mà mặt chiếu bên PCA bị chồng vách má-lưỡi, đồng thời chặn 100% hình nơ bất đối xứng / sao).
    n_area = area_vec / area_norm
    cand_e1 = v[:, 2] - float(v[:, 2] @ n_area) * n_area
    if float(np.linalg.norm(cand_e1)) <= 1e-6:
        cand_e1 = v[:, 1] - float(v[:, 1] @ n_area) * n_area
    e1_a = cand_e1 / float(np.linalg.norm(cand_e1))
    e2_a = np.cross(n_area, e1_a)
    uv_area = np.column_stack((q @ e1_a, q @ e2_a))
    if _closed_polygon_has_self_intersection_2d(uv_area):
        raise CrownBottomError(f"{name}: vòng margin khép kín tự cắt (thứ tự chéo hình nơ / figure-8)")

    # Khi vòng gần phẳng (w[0] <= 0.15 * w[1]), bắt buộc kiểm thêm hình chiếu trên mặt phẳng PCA chính (v[:, 2], v[:, 1])
    # để chặn hình nơ lệch 3D [[-2,-2,0],[2,2,0],[2,-2,z0],[-2,2,z0]] (diện tích XY tự triệt tiêu làm n_area lật ngang
    # sang mặt bên), trong khi vẫn bảo toàn 100% đường biên yên ngựa 3D cao (w[0]/w[1] ~ 0.605 > 0.15).
    if float(w[0]) <= 0.15 * float(w[1]):
        uv_pca = np.column_stack((q @ v[:, 2], q @ v[:, 1]))
        if _closed_polygon_has_self_intersection_2d(uv_pca):
            raise CrownBottomError(
                f"{name}: vòng margin gần phẳng tự cắt trên mặt phẳng PCA chính (thứ tự chéo hình nơ 3D)"
            )

    return pts


def _extract_geodesic_leg(graph: Any, w: np.ndarray, src: int, dst: int) -> List[int]:
    """Lần ngược đường trắc địa dốc nhất từ ``dst`` về ``src`` trên đồ thị cạnh theo trường V2-49 ``w``."""
    indptr = graph.indptr
    indices = graph.indices
    data = graph.data
    n = len(w)
    cur = int(dst)
    path_rev = [cur]
    visited = {cur}
    while cur != src:
        s0, s1 = int(indptr[cur]), int(indptr[cur + 1])
        nbs = indices[s0:s1]
        lens = data[s0:s1]
        w_cur = float(w[cur])
        best_nb = -1
        best_score = -math.inf
        best_w = math.inf
        for k in range(len(nbs)):
            nb = int(nbs[k])
            elen = float(lens[k])
            if nb == src and w_cur <= elen + 1e-9:
                best_nb = src
                break
            if nb in visited:
                continue
            w_nb = float(w[nb])
            if not math.isfinite(w_nb) or w_nb >= w_cur - 1e-12:
                continue
            slope = (w_cur - w_nb) / max(elen, 1e-15)
            if (
                slope > best_score + 1e-12
                or (
                    abs(slope - best_score) <= 1e-12
                    and (w_nb < best_w - 1e-12 or (abs(w_nb - best_w) <= 1e-12 and nb < best_nb))
                )
            ):
                best_score = slope
                best_w = w_nb
                best_nb = nb
        if best_nb < 0 or len(path_rev) >= n:
            raise CrownBottomError("Không lần ngược được đường trắc địa K21 liên tục giữa hai mốc")
        path_rev.append(best_nb)
        visited.add(best_nb)
        cur = best_nb
    path_rev.reverse()
    return path_rev


def snap_margin_curve_geodesic(
    vertices: Any,
    faces: Any,
    control_points: Any,
    *,
    max_control_distance_mm: float = 5.0,
    roi_padding_mm: Optional[float] = None,
    steep_dihedral_deg: float = DEFAULT_STEEP_DIHEDRAL_WARNING_DEG,
) -> MarginSnapResult:
    """Bám vòng điểm điều khiển margin (>= 3 mốc, ``CBCT_LPS``) lên mặt lưới bằng trắc địa nội tại ``dijkstra_ks``.

    Kiểm fail-closed (:class:`CrownBottomError`) cả trên đa giác mốc đầu vào lẫn trên vòng đỉnh trắc địa
    kết quả: từ chối mốc đồng tuyến / suy biến diện tích ~0, vòng gập đôi lặp đỉnh, hoặc thứ tự chéo hình nơ
    tự cắt (bất biến ``SE(3)`` & đối xứng dịch vòng / đảo chiều).
    """
    if vertices is None or faces is None or _has_bool_nested(vertices) or _has_bool_nested(faces):
        raise CrownBottomError("bề mặt margin: mảng đỉnh/mặt không hợp lệ (không nhận bool/None)")
    try:
        v_raw = np.asarray(vertices)
        f_raw = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise CrownBottomError("bề mặt margin: mảng đỉnh/mặt không hợp lệ") from exc
    if v_raw.dtype.kind not in "fiu" or f_raw.dtype.kind not in "iu":
        raise CrownBottomError("bề mặt margin: kiểu dữ liệu đỉnh/mặt không hợp lệ")
    v_all = v_raw.astype(np.float64, copy=False)
    f_all = f_raw.astype(np.int64, copy=False)
    if v_all.ndim != 2 or v_all.shape[1] != 3 or v_all.shape[0] < 4 or not np.all(np.isfinite(v_all)):
        raise CrownBottomError("bề mặt margin: cần >= 4 đỉnh 3D hữu hạn")
    if f_all.ndim != 2 or f_all.shape[1] != 3 or f_all.shape[0] < 4:
        raise CrownBottomError("bề mặt margin: cần >= 4 mặt tam giác")
    if int(f_all.min()) < 0 or int(f_all.max()) >= v_all.shape[0]:
        raise CrownBottomError("bề mặt margin: chỉ số tam giác vượt ngoài phạm vi đỉnh")

    max_dist = _positive_scalar_cb("max_control_distance_mm", max_control_distance_mm)
    pad_override = (
        _positive_scalar_cb("roi_padding_mm", roi_padding_mm) if roi_padding_mm is not None else None
    )
    if (
        isinstance(steep_dihedral_deg, (bool, np.bool_, str, bytes))
        or not isinstance(steep_dihedral_deg, (int, float, np.integer, np.floating))
        or not (math.isfinite(float(steep_dihedral_deg)) and 0.0 < float(steep_dihedral_deg) < 180.0)
    ):
        raise CrownBottomError("Ngưỡng góc nhị diện cảnh báo phải nằm trong (0, 180)")

    ctrl = validate_closed_margin_loop(control_points, name="điểm điều khiển margin")
    chords = np.linalg.norm(np.roll(ctrl, -1, axis=0) - ctrl, axis=1)

    pad = pad_override if pad_override is not None else max(3.0, 1.5 * float(chords.max()) + max_dist)
    lo = ctrl.min(axis=0) - pad
    hi = ctrl.max(axis=0) + pad
    v_in = (
        (v_all[:, 0] >= lo[0]) & (v_all[:, 0] <= hi[0])
        & (v_all[:, 1] >= lo[1]) & (v_all[:, 1] <= hi[1])
        & (v_all[:, 2] >= lo[2]) & (v_all[:, 2] <= hi[2])
    )
    f_mask = v_in[f_all[:, 0]] | v_in[f_all[:, 1]] | v_in[f_all[:, 2]]
    f_cand = f_all[f_mask]
    if f_cand.shape[0] < 4:
        raise CrownBottomError("Không có bề mặt lưới trong vùng lân cận điểm điều khiển margin")

    a, b, c = v_all[f_cand[:, 0]], v_all[f_cand[:, 1]], v_all[f_cand[:, 2]]
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    f_cand = f_cand[np.isfinite(area2) & (area2 > 0.0)]
    if f_cand.shape[0] < 4:
        raise CrownBottomError("Vùng lân cận điểm điều khiển margin không có tam giác hợp lệ")

    orig_vids = np.unique(f_cand)
    roi_v = v_all[orig_vids]
    roi_f = np.searchsorted(orig_vids, f_cand)

    surf_dist, tri_ids, _ = closest_on_mesh(roi_v, roi_f, ctrl)
    if float(surf_dist.max()) > max_dist:
        raise CrownBottomError(
            f"Điểm điều khiển margin cách mặt lưới {float(surf_dist.max()):.2f} mm > giới hạn {max_dist:.2f} mm"
        )

    ctrl_roi_vids: List[int] = []
    for i in range(len(ctrl)):
        tri_verts = roi_f[int(tri_ids[i])]
        dists = np.linalg.norm(roi_v[tri_verts] - ctrl[i], axis=1)
        ctrl_roi_vids.append(int(tri_verts[int(np.argmin(dists))]))
    if len(set(ctrl_roi_vids)) != len(ctrl_roi_vids):
        raise CrownBottomError("Hai điểm điều khiển margin bám vào cùng một đỉnh trên lưới")

    # Kiểm hình học đa giác mốc sau khi bám đỉnh để chặn cấu hình suy biến trên mặt lưới thô
    validate_closed_margin_loop(
        roi_v[np.asarray(ctrl_roi_vids, dtype=np.int64)],
        vertex_ids=np.asarray(ctrl_roi_vids, dtype=np.int64),
        name="điểm điều khiển margin sau bám lưới",
    )

    graph, _ = _edge_graph(roi_v, roi_f)
    loop_roi: List[int] = []
    leg_lengths: List[float] = []
    n_ctrl = len(ctrl_roi_vids)
    for k in range(n_ctrl):
        u = ctrl_roi_vids[k]
        dst = ctrl_roi_vids[(k + 1) % n_ctrl]
        chord = float(np.linalg.norm(roi_v[dst] - roi_v[u]))
        w: Optional[np.ndarray] = None
        for cut in (max(2.0 * chord + 1.0, 3.0), max(4.0 * chord + 2.0, 12.0)):
            w_cand = geodesic_from_margin(roi_v, roi_f, [u], cutoff_mm=cut, method="dijkstra_ks")
            if math.isfinite(float(w_cand[dst])):
                w = w_cand
                break
        if w is None:
            raise CrownBottomError("Không tìm được đường trắc địa K21 khép kín giữa các mốc trên mặt lưới")
        leg = _extract_geodesic_leg(graph, w, u, dst)
        loop_roi.extend(leg[:-1])
        leg_lengths.append(float(w[dst]))

    if len(loop_roi) < 3:
        raise CrownBottomError("Vòng margin sau bám trắc địa có ít hơn 3 đỉnh")
    roi_loop_arr = np.asarray(loop_roi, dtype=np.int64)
    orig_loop_vids = orig_vids[roi_loop_arr]
    orig_ctrl_vids = orig_vids[np.asarray(ctrl_roi_vids, dtype=np.int64)]
    curve_pts = v_all[orig_loop_vids]
    ctrl_snapped = v_all[orig_ctrl_vids]

    # Cổng cốt lõi AUDIT-V272 P2-1: kiểm vòng trắc địa không lặp đỉnh, không gập đôi diện tích 0, không tự cắt
    validate_closed_margin_loop(
        curve_pts,
        vertex_ids=orig_loop_vids,
        name="vòng margin trắc địa",
    )

    total_len = float(np.linalg.norm(np.roll(curve_pts, -1, axis=0) - curve_pts, axis=1).sum())
    if not math.isfinite(total_len) or total_len <= 0.0:
        raise CrownBottomError("Vòng margin có chiều dài không hợp lệ")

    steep = assess_steep_surface(
        roi_v,
        roi_f,
        np.unique(roi_loop_arr),
        cutoff_mm=min(1.5, max(0.5, total_len / 6.0)),
        steep_dihedral_deg=float(steep_dihedral_deg),
    )

    return MarginSnapResult(
        control_points_lps=ctrl_snapped,
        curve_points_lps=curve_pts,
        vertex_ids=orig_loop_vids,
        control_vertex_ids=orig_ctrl_vids,
        leg_geodesic_lengths_mm=tuple(leg_lengths),
        total_length_mm=total_len,
        geodesic_method="dijkstra_ks",
        steep_surface_warning=bool(steep["steep_surface_warning"]),
        max_dihedral_deg=float(steep["max_dihedral_deg"]),
    )


# ==================================================================================================
# V2-100 (BSP-M7): Crown Emergence Profile Angle & Cervical Margin Adaptation QC
# ==================================================================================================
import heapq as _heapq_em
import re as _re_em
import unicodedata as _unicodedata_em
from collections.abc import Iterable as _Iterable_em, Mapping as _Mapping_em

from scipy.sparse.csgraph import connected_components as _connected_components_em

from ivn.bone_quality import (
    BoneQualityError as _BoneQualityError_em,
    reject_quantitative_density as _reject_quantitative_density_em,
)
from ivn.mesh_selfint import (
    TriangleBVH as _TriangleBVH_em,
    _BoundsTree as _BoundsTree_em,
    self_intersections as _self_intersections_em,
)
from ivn.phi_f06_guard import (
    PhiF06GuardError as _PhiF06GuardError_em,
    validate_clean_identifier as _validate_clean_identifier_em,
    validate_closed_failure_reasons as _validate_closed_failure_reasons_em,
    validate_strict_dataclass_dict as _validate_strict_dataclass_dict_em,
)

_EM_MAX_FINITE_MAGNITUDE = 1e30
_EM_MAX_CONTAINER_NODES = 2_000_000
_EM_MAX_CONTAINER_DEPTH = 8
_EM_N_SLICES = 32
_EM_F64_EPS = float(np.finfo(np.float64).eps)


def _em_is_forbidden_uint64_dtype(dt: np.dtype) -> bool:
    return dt.kind == "u" and dt.itemsize == 8


_EM_ALLOWED_NUMPY_REAL_TYPES: Tuple[type, ...] = tuple(
    dict.fromkeys(
        t
        for t in (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
            np.intc,
            np.int_,
            np.longlong,
            np.uint8,
            np.uint16,
            np.uint32,
            np.uintc,
            np.float16,
            np.float32,
            np.float64,
        )
        if not _em_is_forbidden_uint64_dtype(np.dtype(t))
    )
)
_EM_ALLOWED_REAL_TYPES: Tuple[type, ...] = (int, float) + _EM_ALLOWED_NUMPY_REAL_TYPES
_EM_ALLOWED_INT_TYPES: Tuple[type, ...] = (int,) + tuple(
    t for t in _EM_ALLOWED_NUMPY_REAL_TYPES if np.dtype(t).kind in "iu"
)

_EM_FAILURE_REASON_ALLOWLIST: Tuple[str, ...] = (
    "emergence_angle_exceeds_max",
    "margin_gap_exceeds_max",
    "cervical_collar_height_below_min",
)
_EM_FAILURE_REASON_SET = frozenset(_EM_FAILURE_REASON_ALLOWLIST)
_EM_QC_FIELDS = frozenset(
    {
        "crown_id",
        "max_emergence_angle_deg_measured",
        "mean_emergence_angle_deg_measured",
        "max_emergence_angle_deg_threshold",
        "max_margin_gap_mm_measured",
        "rms_margin_gap_mm_measured",
        "max_margin_gap_mm_threshold",
        "cervical_collar_height_mm_measured",
        "min_cervical_collar_height_mm_threshold",
        "emergence_zone_height_mm",
        "n_margin_samples",
        "n_emergence_samples",
        "status",
        "passed",
        "failure_reasons",
        "measurement_label",
        "review_status",
        "requires_doctor_confirmation",
    }
)

_EM_PATH_OR_META_RE = _re_em.compile(
    r"[/\\]|file:[/]{2,}|[~][/\\]|(?<!\w)[A-Za-z]:|\.\.|[@{}\[\]<>\"'`;|=]"
)
_EM_SEP_STRIP_RE = _re_em.compile(r"[_.\-\s()+,:;|/]+")
_EM_NINE_DIGITS_RE = _re_em.compile(r"\d{9,}")
_EM_LATIN_FOLD_MAP = str.maketrans(
    {
        "\u0110": "D",
        "\u0111": "d",
        "\u0130": "I",
        "\u0131": "i",
        "\u0141": "L",
        "\u0142": "l",
        "\u00d8": "O",
        "\u00f8": "o",
        "\u00df": "ss",
        "\u017f": "s",
    }
)
_EM_FORBIDDEN_LITERALS = frozenset(
    {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "true", "false", "null", "none"}
)
_EM_CROWN_EXTRA_PHI_RE = _re_em.compile(
    r"accession|sopinstanceuid",
    _re_em.IGNORECASE,
)
_EM_CROWN_EXTRA_BN_RE = _re_em.compile(r"(?<=[A-Z])BN(?=\d|[\W_]|$)")
_EM_VI_TITLE_HU_RE = _re_em.compile(
    r"(?:^|(?<=[\s_.:(),-]))(?:Ch|Kh|Nh|Ph|Th)([ùúủũụưừứửữự])(?:$|(?=[\s_.:(),-]))"
)
_EM_ASCII_HU_GV_UPPER_RE = _re_em.compile(r"(?:HU|GV|Hu|Gv|hU|gV)(?:[\s_.-]*\d+|(?![A-Za-z]))")
_EM_ASCII_HU_GV_DIGIT_RE = _re_em.compile(
    r"(?:hu|gv)[\s._:(),-]*\d|\d[\s._:(),-]*(?:hu|gv)", _re_em.IGNORECASE
)
_EM_N_ENC_RAYS = 24
_EM_ENC_COS_SIN: Tuple[Tuple[float, float], ...] = tuple(
    (
        math.cos(2.0 * math.pi * float(k) / float(_EM_N_ENC_RAYS)),
        math.sin(2.0 * math.pi * float(k) / float(_EM_N_ENC_RAYS)),
    )
    for k in range(_EM_N_ENC_RAYS)
)


def _em_fold_latin_ascii(raw: str) -> str:
    nfkd = _unicodedata_em.normalize("NFKD", raw)
    stripped = "".join(ch for ch in nfkd if _unicodedata_em.category(ch) != "Mn")
    return stripped.translate(_EM_LATIN_FOLD_MAP)


def _em_normalize_vi_titlecase_hu_syllables(raw: str) -> Optional[str]:
    """Thay duy nhất âm tiết tiếng Việt thật viết hoa đầu chữ dạng (Ch|Kh|Nh|Ph|Th)<u/ư-có-dấu>
    sang chữ thường sau khi chuẩn hóa NFC và từ chối ngay nếu còn dấu tổ hợp Mn."""
    if type(raw) is not str:
        return None
    nfc = _unicodedata_em.normalize("NFC", raw)
    if _unicodedata_em.normalize("NFKC", raw) != nfc:
        return None
    if any(_unicodedata_em.category(ch) in ("Mn", "Mc", "Me") for ch in nfc):
        return None
    replaced = False

    def _repl(m: Any) -> str:
        nonlocal replaced
        replaced = True
        return m.group(0).lower()

    out = _EM_VI_TITLE_HU_RE.sub(_repl, nfc)
    return out if replaced else None


def _em_is_safe_titlecase_vi_crown_id(raw: str) -> bool:
    """Cho phép đúng âm tiết tiếng Việt viết hoa đầu chữ có dấu nguyên âm 'u' (vd. 'Thử_răng_46')
    khi bản chỉ hạ thường đúng âm tiết đó vượt qua 100% bộ canh chuẩn ivn.phi_f06_guard."""
    norm_raw = _em_normalize_vi_titlecase_hu_syllables(raw)
    if norm_raw is None:
        return False
    folded = _em_fold_latin_ascii(norm_raw)
    if not folded.isascii():
        return False
    if _EM_ASCII_HU_GV_UPPER_RE.search(folded) is not None or _EM_ASCII_HU_GV_DIGIT_RE.search(folded) is not None:
        return False
    try:
        _validate_clean_identifier_em(norm_raw, field_name="crown_id", max_len=64, allow_iso_utc=False)
    except _PhiF06GuardError_em:
        return False
    try:
        _reject_quantitative_density_em(raw)
        _reject_quantitative_density_em(norm_raw)
        _reject_quantitative_density_em(folded)
    except _BoneQualityError_em:
        return False
    return True


def _em_safe_fsum(values: Any) -> float:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        raise CrownBottomError("Phát hiện giá trị không hữu hạn khi cộng tổng hình học")
    if float(np.max(np.abs(arr))) > _EM_MAX_FINITE_MAGNITUDE * _EM_MAX_FINITE_MAGNITUDE:
        raise CrownBottomError("Giá trị hình học vượt ngưỡng an toàn hữu hạn")
    try:
        total = float(math.fsum(arr.tolist()))
    except (OverflowError, ValueError) as exc:
        raise CrownBottomError("Tràn số khi cộng tổng hình học") from exc
    if not math.isfinite(total):
        raise CrownBottomError("Tổng hình học không hữu hạn")
    return total


def _em_validate_crown_id(crown_id: Any) -> Optional[str]:
    """Xác thực crown_id qua bộ canh chuẩn ivn.phi_f06_guard + ràng buộc riêng của mão (G13, 0 echo)."""
    if crown_id is None:
        return None
    if type(crown_id) is not str:
        raise CrownBottomError("crown_id phải là chuỗi str thuần")
    if not crown_id or crown_id != crown_id.strip() or len(crown_id) > 64:
        raise CrownBottomError("crown_id rỗng, có khoảng trắng đầu/cuối hoặc vượt 64 ký tự")
    for ch in crown_id:
        cat = _unicodedata_em.category(ch)
        if cat in ("Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp") or ord(ch) < 32 or ord(ch) == 127:
            raise CrownBottomError("crown_id chứa ký tự điều khiển, ẩn hoặc định dạng bị cấm")
        if ch.isspace() and ch != " ":
            raise CrownBottomError("crown_id chứa ký tự khoảng trắng không hợp lệ")
        if ord(ch) > 126:
            if cat == "Mn":
                if not (0x0300 <= ord(ch) <= 0x036F):
                    raise CrownBottomError("crown_id chứa dấu tổ hợp ngoài phạm vi Latin")
                continue
            cname = _unicodedata_em.name(ch, "")
            if (
                not cat.startswith("L")
                or "LATIN" not in cname
                or "FULLWIDTH" in cname
                or "HALFWIDTH" in cname
                or _unicodedata_em.normalize("NFKC", ch) != _unicodedata_em.normalize("NFC", ch)
            ):
                raise CrownBottomError("crown_id chứa ký tự ngoài bảng chữ cái Latin/ASCII bị cấm")

    folded = _em_fold_latin_ascii(crown_id)
    if not folded.isascii():
        raise CrownBottomError("crown_id chứa ký tự không chuyển chuẩn hóa được sang Latin/ASCII")
    if folded.lower() in _EM_FORBIDDEN_LITERALS:
        raise CrownBottomError("crown_id không được là từ khóa đặc biệt")
    if _EM_PATH_OR_META_RE.search(folded) is not None:
        raise CrownBottomError("crown_id chứa ký tự đường dẫn, email hoặc siêu ký tự bị cấm")
    compact = _EM_SEP_STRIP_RE.sub("", folded)
    if _EM_NINE_DIGITS_RE.search(compact) is not None:
        raise CrownBottomError("crown_id chứa chuỗi >= 9 chữ số nghi ngờ PII/PHI")
    if (
        _EM_CROWN_EXTRA_PHI_RE.search(folded) is not None
        or _EM_CROWN_EXTRA_PHI_RE.search(compact) is not None
        or _EM_CROWN_EXTRA_BN_RE.search(folded) is not None
    ):
        raise CrownBottomError("crown_id chứa dấu hiệu định danh bệnh nhân hoặc DICOM bị cấm (PHI)")

    # AUDIT-V2118R P1-3: invariant bất biến, không phụ thuộc việc guard trung tâm có ném F06 hay không.
    if _EM_ASCII_HU_GV_UPPER_RE.search(folded) is not None or _EM_ASCII_HU_GV_DIGIT_RE.search(folded) is not None:
        raise CrownBottomError("crown_id chứa dấu hiệu PHI/DICOM/F06 hoặc ký tự không hợp lệ")

    try:
        _validate_clean_identifier_em(crown_id, field_name="crown_id", max_len=64, allow_iso_utc=False)
    except _PhiF06GuardError_em as exc:
        if not ("F06_DENSITY_CLAIM_DETECTED" in str(exc) and _em_is_safe_titlecase_vi_crown_id(crown_id)):
            raise CrownBottomError("crown_id chứa dấu hiệu PHI/DICOM/F06 hoặc ký tự không hợp lệ") from None
    return crown_id


def _em_coerce_real_scalar(val: Any, name: str, *, allow_zero: bool = True, allow_negative: bool = True) -> float:
    if type(val) not in _EM_ALLOWED_REAL_TYPES:
        raise CrownBottomError(f"{name}: yêu cầu số thực hợp lệ (từ chối bool/uint64/lớp con)")
    try:
        out = float(val)
    except (OverflowError, ValueError, TypeError) as exc:
        raise CrownBottomError(f"{name}: tràn số hoặc không chuyển được sang float hữu hạn") from exc
    if not math.isfinite(out) or abs(out) > _EM_MAX_FINITE_MAGNITUDE:
        raise CrownBottomError(f"{name}: giá trị phải hữu hạn trong phạm vi an toàn")
    if not allow_negative and out < 0.0:
        raise CrownBottomError(f"{name}: giá trị phải >= 0")
    if not allow_zero and out <= 0.0:
        raise CrownBottomError(f"{name}: giá trị phải > 0")
    return out


def _em_coerce_int_scalar(val: Any, name: str) -> int:
    if type(val) not in _EM_ALLOWED_INT_TYPES:
        raise CrownBottomError(f"{name}: yêu cầu số nguyên hợp lệ (từ chối bool/uint64/float/lớp con)")
    try:
        out = int(val)
    except (OverflowError, ValueError, TypeError) as exc:
        raise CrownBottomError(f"{name}: không chuyển được sang số nguyên") from exc
    if abs(out) > 2**62:
        raise CrownBottomError(f"{name}: chỉ số vượt phạm vi số nguyên an toàn")
    return out


def _em_materialize_real_nested(obj: Any, name: str, *, depth: int, counter: List[int]) -> Any:
    counter[0] += 1
    if counter[0] > _EM_MAX_CONTAINER_NODES:
        raise CrownBottomError(f"{name}: số nút vùng chứa vượt giới hạn xử lý an toàn")
    if depth > _EM_MAX_CONTAINER_DEPTH:
        raise CrownBottomError(f"{name}: độ sâu lồng nhau vượt giới hạn")
    if isinstance(obj, (str, bytes, bytearray, _Mapping_em, set, frozenset)) or obj is None:
        raise CrownBottomError(f"{name}: kiểu vùng chứa không hợp lệ")
    if type(obj) in _EM_ALLOWED_REAL_TYPES:
        return _em_coerce_real_scalar(obj, name)
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise CrownBottomError(f"{name}: không chấp nhận lớp con của ndarray")
        if (
            obj.dtype == np.dtype(bool)
            or _em_is_forbidden_uint64_dtype(obj.dtype)
            or np.iscomplexobj(obj)
            or obj.dtype.kind not in "fiu"
        ):
            raise CrownBottomError(f"{name}: dtype mảng không hợp lệ (từ chối bool/uint64/object/complex)")
        counter[0] += int(obj.size)
        if counter[0] > _EM_MAX_CONTAINER_NODES:
            raise CrownBottomError(f"{name}: số phần tử vượt giới hạn xử lý an toàn")
        arr = obj.astype(np.float64, copy=True)
        if not np.all(np.isfinite(arr)) or (arr.size > 0 and float(np.max(np.abs(arr))) > _EM_MAX_FINITE_MAGNITUDE):
            raise CrownBottomError(f"{name}: chứa NaN/Inf hoặc biên độ vượt ngưỡng an toàn")
        return arr.tolist()
    if isinstance(obj, _Iterable_em):
        out_list: List[Any] = []
        for item in obj:
            out_list.append(_em_materialize_real_nested(item, name, depth=depth + 1, counter=counter))
        return out_list
    raise CrownBottomError(f"{name}: phần tử không phải số thực hợp lệ")


def _em_materialize_int_nested(obj: Any, name: str, *, depth: int, counter: List[int]) -> Any:
    counter[0] += 1
    if counter[0] > _EM_MAX_CONTAINER_NODES:
        raise CrownBottomError(f"{name}: số nút vùng chứa vượt giới hạn xử lý an toàn")
    if depth > _EM_MAX_CONTAINER_DEPTH:
        raise CrownBottomError(f"{name}: độ sâu lồng nhau vượt giới hạn")
    if isinstance(obj, (str, bytes, bytearray, _Mapping_em, set, frozenset)) or obj is None:
        raise CrownBottomError(f"{name}: kiểu vùng chứa không hợp lệ")
    if type(obj) in _EM_ALLOWED_INT_TYPES:
        return _em_coerce_int_scalar(obj, name)
    if isinstance(obj, np.ndarray):
        if type(obj) is not np.ndarray:
            raise CrownBottomError(f"{name}: không chấp nhận lớp con của ndarray")
        if obj.dtype == np.dtype(bool) or _em_is_forbidden_uint64_dtype(obj.dtype) or obj.dtype.kind not in "iu":
            raise CrownBottomError(f"{name}: dtype mảng chỉ số không hợp lệ (từ chối bool/uint64/float/object)")
        counter[0] += int(obj.size)
        if counter[0] > _EM_MAX_CONTAINER_NODES:
            raise CrownBottomError(f"{name}: số phần tử vượt giới hạn xử lý an toàn")
        return obj.astype(np.int64, copy=True).tolist()
    if isinstance(obj, _Iterable_em):
        out_list: List[Any] = []
        for item in obj:
            out_list.append(_em_materialize_int_nested(item, name, depth=depth + 1, counter=counter))
        return out_list
    raise CrownBottomError(f"{name}: phần tử không phải số nguyên hợp lệ")


def _em_coerce_vec3(vec: Any, name: str) -> np.ndarray:
    if type(vec) is np.ndarray:
        if (
            vec.dtype == np.dtype(bool)
            or _em_is_forbidden_uint64_dtype(vec.dtype)
            or np.iscomplexobj(vec)
            or vec.dtype.kind not in "fiu"
        ):
            raise CrownBottomError(f"{name}: dtype vector 3D không hợp lệ")
        arr = vec.astype(np.float64, copy=True)
    else:
        raw = _em_materialize_real_nested(vec, name, depth=0, counter=[0])
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CrownBottomError(f"{name}: không chuyển được sang vector 3D") from exc
    if arr.shape != (3,) or not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _EM_MAX_FINITE_MAGNITUDE:
        raise CrownBottomError(f"{name}: cần vector 3D hữu hạn có shape (3,)")
    return arr


def _em_coerce_points_n3(pts: Any, name: str, *, min_rows: int = 3) -> np.ndarray:
    if type(pts) is np.ndarray:
        if (
            pts.dtype == np.dtype(bool)
            or _em_is_forbidden_uint64_dtype(pts.dtype)
            or np.iscomplexobj(pts)
            or pts.dtype.kind not in "fiu"
        ):
            raise CrownBottomError(f"{name}: dtype mảng điểm không hợp lệ (từ chối bool/uint64/object/complex)")
        if pts.size > _EM_MAX_CONTAINER_NODES:
            raise CrownBottomError(f"{name}: số phần tử vượt giới hạn xử lý an toàn")
        arr = pts.astype(np.float64, copy=True)
    else:
        raw = _em_materialize_real_nested(pts, name, depth=0, counter=[0])
        try:
            arr = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise CrownBottomError(f"{name}: mảng điểm không đồng đều hoặc không phải (N,3)") from exc
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < min_rows:
        raise CrownBottomError(f"{name}: cần mảng điểm shape (N, 3) với N >= {min_rows}")
    if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > _EM_MAX_FINITE_MAGNITUDE:
        raise CrownBottomError(f"{name}: tọa độ chứa NaN/Inf hoặc biên độ vượt ngưỡng an toàn")
    return arr


def _em_coerce_faces_m3(faces: Any, n_verts: int, name: str) -> np.ndarray:
    if type(faces) is np.ndarray:
        if faces.dtype == np.dtype(bool) or _em_is_forbidden_uint64_dtype(faces.dtype) or faces.dtype.kind not in "iu":
            raise CrownBottomError(f"{name}: dtype mảng mặt không hợp lệ (từ chối bool/uint64/float/object)")
        if faces.size > _EM_MAX_CONTAINER_NODES:
            raise CrownBottomError(f"{name}: số phần tử mặt vượt giới hạn xử lý an toàn")
        arr = faces.astype(np.int64, copy=True)
    else:
        raw = _em_materialize_int_nested(faces, name, depth=0, counter=[0])
        try:
            arr = np.asarray(raw, dtype=np.int64)
        except (TypeError, ValueError) as exc:
            raise CrownBottomError(f"{name}: mảng mặt không đồng đều hoặc không phải (M,3)") from exc
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] < 1:
        raise CrownBottomError(f"{name}: cần mảng mặt tam giác shape (M, 3) với M >= 1")
    if int(arr.min()) < 0 or int(arr.max()) >= n_verts:
        raise CrownBottomError(f"{name}: chỉ số đỉnh mặt nằm ngoài phạm vi [0, {n_verts - 1}]")
    if np.any((arr[:, 0] == arr[:, 1]) | (arr[:, 1] == arr[:, 2]) | (arr[:, 2] == arr[:, 0])):
        raise CrownBottomError(f"{name}: mặt tam giác chứa chỉ số đỉnh lặp")
    return arr


def _em_unit_axis(axis_raw: np.ndarray, name: str) -> np.ndarray:
    nrm = math.hypot(float(axis_raw[0]), float(axis_raw[1]), float(axis_raw[2]))
    if not math.isfinite(nrm) or nrm <= 1e-12:
        raise CrownBottomError(f"{name}: trục không được có độ dài ~0")
    u = np.array(
        [float(axis_raw[0]) / nrm, float(axis_raw[1]) / nrm, float(axis_raw[2]) / nrm],
        dtype=np.float64,
    )
    if not np.all(np.isfinite(u)):
        raise CrownBottomError(f"{name}: chuẩn hóa trục không hữu hạn")
    return u


def _em_orthonormal_plane_basis(u_occ: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(u_occ, ref))) > 0.9:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1 = ref - float(np.dot(ref, u_occ)) * u_occ
    n1 = math.hypot(float(e1[0]), float(e1[1]), float(e1[2]))
    e1 = e1 / n1
    e2 = np.cross(u_occ, e1)
    n2 = math.hypot(float(e2[0]), float(e2[1]), float(e2[2]))
    e2 = e2 / n2
    return e1, e2


def _em_seg_seg_dist2_batch(
    p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray
) -> np.ndarray:
    """Khoảng cách bình phương chính xác giữa từng cặp đoạn 3D [p0, p1] và [q0, q1] (vector hóa)."""
    u = p1 - p0
    v = q1 - q0
    w = p0 - q0
    a = np.einsum("ij,ij->i", u, u)
    b = np.einsum("ij,ij->i", u, v)
    c = np.einsum("ij,ij->i", v, v)
    d = np.einsum("ij,ij->i", u, w)
    e = np.einsum("ij,ij->i", v, w)
    det = a * c - b * b
    par = det <= 1e-24 * np.maximum(a * c, 1.0)

    s_n = np.where(par, 0.0, b * e - c * d)
    s_d = np.where(par, 1.0, det)
    t_n = np.where(par, e, a * e - b * d)
    t_d = np.where(par, c, det)

    s_lo = s_n < 0.0
    s_n = np.where(s_lo, 0.0, s_n)
    t_n = np.where(s_lo, e, t_n)
    t_d = np.where(s_lo, c, t_d)

    s_hi = (~s_lo) & (s_n > s_d)
    s_n = np.where(s_hi, s_d, s_n)
    t_n = np.where(s_hi, e + b, t_n)
    t_d = np.where(s_hi, c, t_d)

    t_lo = t_n < 0.0
    t_n = np.where(t_lo, 0.0, t_n)
    s_n = np.where(t_lo, np.clip(-d, 0.0, a), s_n)
    s_d = np.where(t_lo, a, s_d)

    t_hi = (~t_lo) & (t_n > t_d)
    t_n = np.where(t_hi, t_d, t_n)
    s_n = np.where(t_hi, np.clip(-d + b, 0.0, a), s_n)
    s_d = np.where(t_hi, a, s_d)

    sc = np.where(s_d > 1e-30, np.clip(s_n / np.where(s_d > 1e-30, s_d, 1.0), 0.0, 1.0), 0.0)
    tc = np.where(t_d > 1e-30, np.clip(t_n / np.where(t_d > 1e-30, t_d, 1.0), 0.0, 1.0), 0.0)
    diff = w + sc[:, None] * u - tc[:, None] * v
    return np.einsum("ij,ij->i", diff, diff)


def _em_check_non_incident_contacts(v_topo: np.ndarray, f_topo: np.ndarray, contact_eps: float) -> None:
    """Từ chối mọi tiếp xúc điểm hoặc cạnh giữa hai tam giác không chung cạnh (G06)."""
    if f_topo.shape[0] < 2:
        return
    tri = v_topo[f_topo]
    pairs = _BoundsTree_em(tri)._pairs(None, contact_eps)
    if pairs.shape[0] == 0:
        return
    tlo = tri.min(axis=1)
    thi = tri.max(axis=1)
    box_ok = (tlo[pairs[:, 0]] <= thi[pairs[:, 1]] + contact_eps).all(axis=1) & (
        tlo[pairs[:, 1]] <= thi[pairs[:, 0]] + contact_eps
    ).all(axis=1)
    pairs = pairs[box_ok]
    if pairs.shape[0] == 0:
        return

    fa = f_topo[pairs[:, 0]]
    fb = f_topo[pairs[:, 1]]
    shared = (fa[:, :, None] == fb[:, None, :]).sum(axis=(1, 2))
    eps2 = contact_eps * contact_eps
    chunk = 80_000

    # 1. Cặp không chung đỉnh (shared == 0): 6 đỉnh-tam giác + 9 cạnh-cạnh
    p0_all = pairs[shared == 0]
    for s0 in range(0, p0_all.shape[0], chunk):
        pp = p0_all[s0:s0 + chunk]
        tA = tri[pp[:, 0]]
        tB = tri[pp[:, 1]]
        for k in range(3):
            q1 = _point_tri_closest(tA[:, k], tB[:, 0], tB[:, 1], tB[:, 2])
            if np.any(np.einsum("ij,ij->i", tA[:, k] - q1, tA[:, k] - q1) <= eps2):
                raise CrownBottomError("Lưới mão có hai tam giác không kề tiếp xúc điểm/mặt (non-incident contact)")
            q2 = _point_tri_closest(tB[:, k], tA[:, 0], tA[:, 1], tA[:, 2])
            if np.any(np.einsum("ij,ij->i", tB[:, k] - q2, tB[:, k] - q2) <= eps2):
                raise CrownBottomError("Lưới mão có hai tam giác không kề tiếp xúc điểm/mặt (non-incident contact)")
        for ea in range(3):
            pa0, pa1 = tA[:, ea], tA[:, (ea + 1) % 3]
            for eb in range(3):
                pb0, pb1 = tB[:, eb], tB[:, (eb + 1) % 3]
                if np.any(_em_seg_seg_dist2_batch(pa0, pa1, pb0, pb1) <= eps2):
                    raise CrownBottomError("Lưới mão có hai tam giác không kề tiếp xúc cạnh (non-incident edge contact)")

    # 2. Cặp chỉ chung đúng 1 đỉnh (shared == 1): kiểm 4 đỉnh không chung & 5 cặp cạnh không kề tại đỉnh chung
    p1_all = pairs[shared == 1]
    for s0 in range(0, p1_all.shape[0], chunk):
        pp = p1_all[s0:s0 + chunk]
        fA = f_topo[pp[:, 0]]
        fB = f_topo[pp[:, 1]]
        eq = fA[:, :, None] == fB[:, None, :]
        ia = np.argmax(eq.any(axis=2), axis=1)
        ib = np.argmax(eq.any(axis=1), axis=1)
        rows = np.arange(pp.shape[0], dtype=np.int64)
        tA = tri[pp[:, 0]]
        tB = tri[pp[:, 1]]
        vs = tA[rows, ia]
        a1 = tA[rows, (ia + 1) % 3]
        a2 = tA[rows, (ia + 2) % 3]
        b1 = tB[rows, (ib + 1) % 3]
        b2 = tB[rows, (ib + 2) % 3]
        for pt, o0, o1, o2 in (
            (a1, vs, b1, b2),
            (a2, vs, b1, b2),
            (b1, vs, a1, a2),
            (b2, vs, a1, a2),
        ):
            q = _point_tri_closest(pt, o0, o1, o2)
            if np.any(np.einsum("ij,ij->i", pt - q, pt - q) <= eps2):
                raise CrownBottomError("Lưới mão có cặp tam giác chung đỉnh tiếp xúc ngoài đỉnh chung (non-incident contact)")
        for e0, e1, f0, f1_ in (
            (a1, a2, vs, b1),
            (a1, a2, vs, b2),
            (a1, a2, b1, b2),
            (b1, b2, vs, a1),
            (b1, b2, vs, a2),
        ):
            if np.any(_em_seg_seg_dist2_batch(e0, e1, f0, f1_) <= eps2):
                raise CrownBottomError("Lưới mão có cặp tam giác chung đỉnh tiếp xúc cạnh đối diện (non-incident contact)")


def _em_check_mesh_topology_and_selfint(
    v_rel: np.ndarray, f: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kiểm định toàn diện tô-pô & tự cắt lưới mão (P1-3, G05, G06): hợp nhất đỉnh trùng, đa tạp, liên kết đỉnh, thể tích từng thành phần kín, 0 tự cắt/tiếp xúc."""
    m = int(f.shape[0])
    n_v = int(v_rel.shape[0])
    mesh_scale = max(1.0, float(np.max(v_rel.max(axis=0) - v_rel.min(axis=0))))

    # 0. G05: Hợp nhất các đỉnh tham chiếu trùng tọa độ trước khi đếm cạnh & kiểm thể tích kín
    coinc_tol = max(1e-12, 1e-11 * mesh_scale)
    coinc_pairs = cKDTree(v_rel).query_pairs(r=coinc_tol)
    if coinc_pairs:
        parent = list(range(n_v))

        def _uf_find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a_i, b_i in coinc_pairs:
            ra, rb = _uf_find(int(a_i)), _uf_find(int(b_i))
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
        roots = np.array([_uf_find(i) for i in range(n_v)], dtype=np.int64)
        uniq_roots, canon = np.unique(roots, return_inverse=True)
        n_vc = int(uniq_roots.size)
        v_topo = np.zeros((n_vc, 3), dtype=np.float64)
        counts_v = np.zeros(n_vc, dtype=np.int64)
        np.add.at(v_topo, canon, v_rel)
        np.add.at(counts_v, canon, 1)
        v_topo = v_topo / counts_v[:, None]
        f_topo = canon[f].astype(np.int64, copy=False)
        if np.any((f_topo[:, 0] == f_topo[:, 1]) | (f_topo[:, 1] == f_topo[:, 2]) | (f_topo[:, 2] == f_topo[:, 0])):
            raise CrownBottomError("Lưới mão chứa tam giác suy biến sau hợp nhất đỉnh trùng tọa độ")
    else:
        v_topo = v_rel
        f_topo = f
        n_vc = n_v

    # Kiểm mặt tam giác trùng lặp trên tô-pô đã hợp nhất
    f_sorted = np.sort(f_topo, axis=1)
    fs_ord = np.lexsort((f_sorted[:, 2], f_sorted[:, 1], f_sorted[:, 0]))
    fs_s = f_sorted[fs_ord]
    if m > 1 and np.any(
        (fs_s[1:, 0] == fs_s[:-1, 0]) & (fs_s[1:, 1] == fs_s[:-1, 1]) & (fs_s[1:, 2] == fs_s[:-1, 2])
    ):
        raise CrownBottomError("Lưới mão chứa mặt tam giác trùng lặp sau chuẩn hóa đỉnh")

    gu = np.concatenate((f_topo[:, 0], f_topo[:, 1], f_topo[:, 2]))
    gw = np.concatenate((f_topo[:, 1], f_topo[:, 2], f_topo[:, 0]))
    fid = np.concatenate((np.arange(m, dtype=np.int64), np.arange(m, dtype=np.int64), np.arange(m, dtype=np.int64)))

    # 1. Kiểm cạnh không đa tạp (count > 2)
    lo = np.minimum(gu, gw)
    hi = np.maximum(gu, gw)
    order = np.lexsort((hi, lo))
    slo, shi = lo[order], hi[order]
    diff_e = (slo[1:] != slo[:-1]) | (shi[1:] != shi[:-1]) if len(order) > 1 else np.empty(0, dtype=bool)
    starts = np.flatnonzero(np.r_[True, diff_e, True])
    counts = np.diff(starts)
    if np.any(counts > 2):
        raise CrownBottomError("Lưới mão chứa cạnh không đa tạp (> 2 mặt kề)")

    # 2. Kiểm bán cạnh có hướng trùng lặp (phát hiện mặt bị lật cục bộ / không định hướng nhất quán)
    d_ord = np.lexsort((gw, gu))
    d_u, d_w = gu[d_ord], gw[d_ord]
    if len(d_ord) > 1 and np.any((d_u[1:] == d_u[:-1]) & (d_w[1:] == d_w[:-1])):
        raise CrownBottomError("Lưới mão có hai mặt kề bị ngược chiều pháp tuyến (duplicate directed half-edge)")

    # 3. Phân tách thành phần liên thông theo cạnh chia sẻ (count == 2)
    g2 = starts[:-1][counts == 2]
    f1 = fid[order[g2]] if g2.size else np.empty(0, dtype=np.int64)
    f2 = fid[order[g2 + 1]] if g2.size else np.empty(0, dtype=np.int64)
    if f1.size:
        rows = np.concatenate((f1, f2))
        cols = np.concatenate((f2, f1))
        adj = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(m, m))
    else:
        adj = coo_matrix((m, m), dtype=np.int8)
    n_comp, comp_labels = _connected_components_em(adj, directed=False)

    g1 = starts[:-1][counts == 1]
    has_bnd_face = np.zeros(m, dtype=bool)
    if g1.size:
        has_bnd_face[fid[order[g1]]] = True
    comp_has_bnd = np.zeros(n_comp, dtype=bool)
    np.logical_or.at(comp_has_bnd, comp_labels, has_bnd_face)
    in_closed_comp = ~comp_has_bnd[comp_labels]

    # 4. G06: Kiểm liên kết đỉnh (vertex link phải là 1 chu trình kín hoặc 1 đường biên đơn)
    links: List[Dict[int, List[int]]] = [{} for _ in range(n_vc)]
    v_in_closed = np.zeros(n_vc, dtype=bool)
    for fi_idx, (va_i, vb_i, vc_i) in enumerate(f_topo.tolist()):
        if in_closed_comp[fi_idx]:
            v_in_closed[va_i] = True
            v_in_closed[vb_i] = True
            v_in_closed[vc_i] = True
        for u_v, n1_v, n2_v in ((va_i, vb_i, vc_i), (vb_i, vc_i, va_i), (vc_i, va_i, vb_i)):
            lu = links[u_v]
            lu.setdefault(n1_v, []).append(n2_v)
            lu.setdefault(n2_v, []).append(n1_v)

    for u_v, lu in enumerate(links):
        if not lu:
            continue
        seen_l: set = set()
        link_comps: List[Tuple[int, bool]] = []
        for s_node in lu:
            if s_node in seen_l:
                continue
            comp_nodes: List[int] = []
            stack_l = [s_node]
            while stack_l:
                cur_n = stack_l.pop()
                if cur_n in seen_l:
                    continue
                seen_l.add(cur_n)
                comp_nodes.append(cur_n)
                stack_l.extend(lu[cur_n])
            is_cycle = all(len(lu[x]) == 2 for x in comp_nodes)
            link_comps.append((len(comp_nodes), is_cycle))
        if len(link_comps) > 1:
            any_cycle = any(ic for _, ic in link_comps)
            # Chỉ miễn trừ đúng trường hợp biên cắt hở 2 tam giác chạm 1 đỉnh ngoài biên (scan ROI cắt trụ hở)
            open_single_tri_kiss = (
                (not bool(v_in_closed[u_v]))
                and (not any_cycle)
                and len(link_comps) == 2
                and max(sz for sz, _ in link_comps) == 2
            )
            if not open_single_tri_kiss:
                raise CrownBottomError("Lưới mão chứa đỉnh không đa tạp / thắt nút (vertex link có nhiều thành phần tách rời)")

    # 5. G05: Kiểm thể tích có dấu từng thành phần kín trên tô-pô đã hợp nhất (trước mọi chỉnh hướng mở)
    for cid in range(int(n_comp)):
        if comp_has_bnd[cid]:
            continue
        f_c = f_topo[comp_labels == cid]
        verts_c = v_topo[np.unique(f_c.ravel())]
        c = verts_c.mean(axis=0)
        c = c + (verts_c - c).mean(axis=0)
        v0 = v_topo[f_c[:, 0]] - c
        v1 = v_topo[f_c[:, 1]] - c
        v2 = v_topo[f_c[:, 2]] - c
        vol6 = np.einsum("ij,ij->i", v0, np.cross(v1, v2))
        if not np.all(np.isfinite(vol6)):
            raise CrownBottomError("Thể tích có dấu thành phần lưới mão kín không hữu hạn")
        signed_vol = _em_safe_fsum(vol6) / 6.0
        if signed_vol <= 1e-12:
            raise CrownBottomError("Thành phần lưới mão kín bị đảo chiều pháp tuyến hoặc có thể tích có dấu <= 0")

    # 6. Từ chối lưới mão tự cắt (Möller) & G06 tiếp xúc điểm/cạnh giữa tam giác không kề
    try:
        n_si, _ = _self_intersections_em(v_topo, f_topo, backend="numpy", check_patch=True)
    except (ValueError, TypeError) as exc:
        raise CrownBottomError(f"Không kiểm tra được tự cắt lưới mão: {exc}") from exc
    if n_si > 0:
        raise CrownBottomError("Lưới mão bị tự cắt (self-intersection)")

    contact_eps = max(1e-10, 1e-9 * mesh_scale)
    _em_check_non_incident_contacts(v_topo, f_topo, contact_eps)

    return f1, f2, comp_labels, in_closed_comp


def _em_ray_3d_segments_profile(
    dirs_h: np.ndarray,
    seg_a_3d: np.ndarray,
    seg_b_3d: np.ndarray,
    u_occ: np.ndarray,
    *,
    pick: str = "max_r",
    detect_multi: bool = False,
    return_hit_seg: bool = False,
) -> Tuple[Any, ...]:
    """Giao tia phương vị d_hat trong u_occ^perp với các đoạn 3D (bất biến SO(3)), trả (r_hit, z_hit, hit_mask[, ...])."""
    k = dirs_h.shape[0]
    if k == 0 or seg_a_3d.shape[0] == 0:
        z_arr = np.zeros(k, dtype=np.float64)
        b_arr = np.zeros(k, dtype=bool)
        if return_hit_seg:
            j_arr = np.full(k, -1, dtype=np.int64)
            return z_arr.copy(), z_arr.copy(), b_arr.copy(), j_arr, z_arr.copy()
        if detect_multi:
            return z_arr.copy(), z_arr.copy(), b_arr.copy(), b_arr.copy()
        return z_arr.copy(), z_arr.copy(), b_arr.copy()
    za = seg_a_3d @ u_occ
    zb = seg_b_3d @ u_occ
    ha = seg_a_3d - za[:, None] * u_occ[None, :]
    hb = seg_b_3d - zb[:, None] * u_occ[None, :]
    seg_e = hb - ha
    ae_dot_u = np.cross(ha, seg_e) @ u_occ  # (M,)

    e1, e2 = _em_orthonormal_plane_basis(u_occ)
    a2 = np.column_stack((ha @ e1, ha @ e2))
    e2_seg = np.column_stack((seg_e @ e1, seg_e @ e2))
    d2 = np.column_stack((dirs_h @ e1, dirs_h @ e2))

    out_r = np.zeros(k, dtype=np.float64)
    out_z = np.zeros(k, dtype=np.float64)
    out_hit = np.zeros(k, dtype=bool)
    out_multi = np.zeros(k, dtype=bool)
    out_j = np.full(k, -1, dtype=np.int64)
    out_s = np.zeros(k, dtype=np.float64)
    dz_seg = zb - za

    chunk = 512
    for start in range(0, k, chunk):
        end = min(k, start + chunk)
        dc = d2[start:end]  # (B, 2)
        denom = dc[:, 0:1] * e2_seg[None, :, 1] - dc[:, 1:2] * e2_seg[None, :, 0]
        num_s = a2[None, :, 0] * dc[:, 1:2] - a2[None, :, 1] * dc[:, 0:1]
        non_par = np.abs(denom) > 1e-13
        safe_denom = np.where(non_par, denom, 1.0)
        t_val = np.where(non_par, ae_dot_u[None, :] / safe_denom, -1.0)
        s_val = np.where(non_par, num_s / safe_denom, -1.0)
        hit = non_par & (s_val >= -1e-7) & (s_val <= 1.0 + 1e-7) & (t_val > 1e-9)
        any_h = np.any(hit, axis=1)
        if not np.any(any_h):
            continue
        s_clip = np.clip(s_val, 0.0, 1.0)
        z_hit = za[None, :] + s_clip * dz_seg[None, :]
        if pick == "min_z":
            score = np.where(hit, z_hit, np.inf)
            best_j = np.argmin(score, axis=1)
        else:
            score = np.where(hit, t_val, -np.inf)
            best_j = np.argmax(score, axis=1)
        rows = np.arange(end - start, dtype=np.int64)
        out_r[start:end][any_h] = t_val[rows[any_h], best_j[any_h]]
        out_z[start:end][any_h] = z_hit[rows[any_h], best_j[any_h]]
        out_hit[start:end] = any_h
        if return_hit_seg:
            out_j[start:end][any_h] = best_j[any_h]
            out_s[start:end][any_h] = s_clip[rows[any_h], best_j[any_h]]
        if detect_multi:
            n_hits = hit.sum(axis=1)
            for row_i in np.flatnonzero(n_hits > 1).tolist():
                js = np.flatnonzero(hit[row_i])
                r_js = t_val[row_i, js]
                z_js = z_hit[row_i, js]
                r0, z0 = float(r_js[0]), float(z_js[0])
                if np.any((np.abs(r_js - r0) > 1e-5) | (np.abs(z_js - z0) > 1e-5)):
                    out_multi[start + row_i] = True
    if return_hit_seg:
        return out_r, out_z, out_hit, out_j, out_s
    if detect_multi:
        return out_r, out_z, out_hit, out_multi
    return out_r, out_z, out_hit


def _em_ray_margin_profile_with_fallback(
    dirs_h: np.ndarray,
    m_rel: np.ndarray,
    u_occ: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Lấy (r_m(d_hat), z_m(d_hat)) từ vòng margin 3D khép kín (kèm fallback bất biến SO(3) nếu lệch tâm)."""
    m_a = m_rel
    m_b = np.roll(m_rel, -1, axis=0)
    r_h, z_h, hit = _em_ray_3d_segments_profile(dirs_h, m_a, m_b, u_occ, pick="max_r")
    if np.all(hit):
        return r_h, z_h
    miss = ~hit
    mz = m_rel @ u_occ
    mh = m_rel - mz[:, None] * u_occ[None, :]
    mr = np.linalg.norm(mh, axis=1)
    valid_m = mr > 1e-9
    if not np.any(valid_m):
        return r_h, z_h
    m_dirs = mh[valid_m] / mr[valid_m, None]
    mr_v = mr[valid_m]
    mz_v = mz[valid_m]
    cos_sim = dirs_h[miss] @ m_dirs.T
    max_cos = np.max(cos_sim, axis=1, keepdims=True)
    near_best = cos_sim >= (max_cos - 1e-12)
    # Phá hòa bất biến SO(3) bằng bán kính lớn nhất
    score_r = np.where(near_best, mr_v[None, :], -1.0)
    best_idx = np.argmax(score_r, axis=1)
    r_h[miss] = mr_v[best_idx]
    z_h[miss] = mz_v[best_idx]
    return r_h, z_h


def _em_extract_boundary_segments(v: np.ndarray, f_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Trích xuất mọi cạnh biên (count == 1) của tập mặt con f_sub."""
    if f_sub.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    gu = np.concatenate((f_sub[:, 0], f_sub[:, 1], f_sub[:, 2]))
    gw = np.concatenate((f_sub[:, 1], f_sub[:, 2], f_sub[:, 0]))
    lo = np.minimum(gu, gw)
    hi = np.maximum(gu, gw)
    order = np.lexsort((hi, lo))
    slo, shi = lo[order], hi[order]
    diff_e = (slo[1:] != slo[:-1]) | (shi[1:] != shi[:-1]) if len(order) > 1 else np.empty(0, dtype=bool)
    starts = np.flatnonzero(np.r_[True, diff_e, True])
    counts = np.diff(starts)
    g1 = starts[:-1][counts == 1]
    if g1.size == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    idx = order[g1]
    return v[gu[idx]], v[gw[idx]]


def _em_extract_boundary_edges_with_opp_idx(
    f_sub: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trích xuất chỉ số đỉnh (va, vb, vopp) của mọi cạnh biên (count == 1) trong tập mặt con f_sub."""
    if f_sub.shape[0] == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy(), empty.copy()
    gu = np.concatenate((f_sub[:, 0], f_sub[:, 1], f_sub[:, 2]))
    gw = np.concatenate((f_sub[:, 1], f_sub[:, 2], f_sub[:, 0]))
    gopp = np.concatenate((f_sub[:, 2], f_sub[:, 0], f_sub[:, 1]))
    lo = np.minimum(gu, gw)
    hi = np.maximum(gu, gw)
    order = np.lexsort((hi, lo))
    slo, shi = lo[order], hi[order]
    diff_e = (slo[1:] != slo[:-1]) | (shi[1:] != shi[:-1]) if len(order) > 1 else np.empty(0, dtype=bool)
    starts = np.flatnonzero(np.r_[True, diff_e, True])
    counts = np.diff(starts)
    g1 = starts[:-1][counts == 1]
    if g1.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy(), empty.copy()
    idx = order[g1]
    return gu[idx].astype(np.int64), gw[idx].astype(np.int64), gopp[idx].astype(np.int64)


def _em_extract_boundary_segments_with_opp(
    v: np.ndarray, f_sub: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Trích xuất mọi cạnh biên (count == 1) của tập mặt con f_sub kèm đỉnh đối diện của tam giác chứa cạnh."""
    va_i, vb_i, vopp_i = _em_extract_boundary_edges_with_opp_idx(f_sub)
    if va_i.size == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty.copy(), empty.copy()
    return v[va_i], v[vb_i], v[vopp_i]


def _em_annulus_support_faces(
    vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray, pool: np.ndarray,
    adj_a: np.ndarray, adj_b: np.ndarray, mesh_scale: float, area2: np.ndarray, err_len: float,
) -> np.ndarray:
    """Recover the three corners of a subdivided planar triangle for rim tests only.

    A chord sampled at an interior point need not interpolate the same height
    as the triangle. Keep the original topology for reachability and require
    every recovered corner to pass the same tests as an unsplit face.
    """
    pairs = pool[adj_a] & pool[adj_b]
    a, b = adj_a[pairs], adj_b[pairs]
    # With a shared base, larger area means greater altitude and a more
    # stable plane. The other apex is h*sin(dihedral) from that plane,
    # avoiding division of coordinate roundoff by a sliver's tiny h.
    eps = 1e-10 * mesh_scale
    plane_tol = min(err_len, eps)
    use_a = area2[a] >= area2[b]
    ref, other = np.where(use_a, a, b), np.where(use_a, b, a)
    delta = vertices[faces[other]] - vertices[faces[ref, 0]][:, None, :]
    distances = np.einsum("ijk,ik->ij", delta, normals[ref])
    same_side = np.einsum("ij,ij->i", normals[a], normals[b]) > 0.0
    coplanar = same_side & np.all(np.abs(distances) <= plane_tol, axis=1)
    if not np.any(coplanar):
        return faces
    graph: Dict[int, List[int]] = {}
    for i, j in zip(a[coplanar].tolist(), b[coplanar].tolist()):
        graph.setdefault(i, []).append(j)
        graph.setdefault(j, []).append(i)

    support = faces.copy()
    for seed in list(graph):
        if seed not in graph:
            continue
        stack = [seed]
        patch = []
        while stack:
            i = stack.pop()
            if i in graph:
                patch.append(i)
                stack.extend(graph.pop(i))
        tris = faces[patch]
        # Prevent drift across a strip even when the seed is a sliver.
        anchor = patch[int(np.argmax(area2[patch]))]
        delta = vertices[tris.ravel()] - vertices[faces[anchor, 0]]
        if np.any(np.abs(delta @ normals[anchor]) > plane_tol):
            continue
        va, vb, _ = _em_extract_boundary_edges_with_opp_idx(tris)
        if va.size < 3 or np.unique(va).size != va.size:
            continue
        # Match each incoming boundary edge to its outgoing edge. Only
        # collinear points strictly between their neighbours may disappear.
        prev = va[np.argsort(vb)]
        order = np.argsort(va)
        curr, nxt = va[order], vb[order]
        left = vertices[curr] - vertices[prev]
        right = vertices[nxt] - vertices[curr]
        straight = (np.einsum("ij,ij->i", left, right) > 0.0) & (
            np.linalg.norm(np.cross(left, right), axis=1) <= eps * np.linalg.norm(left + right, axis=1)
        )
        corners = curr[~straight]
        if corners.size == 3:
            support[patch] = corners
    return support


def _em_collapse_collinear_rim_edges(
    vertices: np.ndarray,
    va: np.ndarray,
    vb: np.ndarray,
    tol: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Collapse collinear degree-2 interior vertices along straight 3D rim chords.

    Preserves true corner vertices, open endpoints and junctions (degree != 2),
    half-edge directions, and zero sagitta on flat rims while checking global
    perpendicular chord deviation so curved rims never drift into straight chords.
    """
    if va.size <= 1:
        return va, vb
    nbrs: Dict[int, List[int]] = {}
    edge_dir: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for a_i, b_i in zip(va.tolist(), vb.tolist()):
        if a_i == b_i:
            continue
        ekey = (a_i, b_i) if a_i < b_i else (b_i, a_i)
        if ekey in edge_dir:
            continue
        edge_dir[ekey] = (a_i, b_i)
        nbrs.setdefault(a_i, []).append(b_i)
        nbrs.setdefault(b_i, []).append(a_i)
    if len(edge_dir) <= 1:
        if not edge_dir:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty.copy()
        only_a, only_b = next(iter(edge_dir.values()))
        return np.array([only_a], dtype=np.int64), np.array([only_b], dtype=np.int64)

    deg2_v = [vid for vid, ns in nbrs.items() if len(ns) == 2 and ns[0] != ns[1]]
    if not deg2_v:
        return va, vb
    v_mid = np.asarray(deg2_v, dtype=np.int64)
    v_prev = np.asarray([nbrs[vid][0] for vid in deg2_v], dtype=np.int64)
    v_next = np.asarray([nbrs[vid][1] for vid in deg2_v], dtype=np.int64)
    left = vertices[v_mid] - vertices[v_prev]
    right = vertices[v_next] - vertices[v_mid]
    chord_loc = left + right
    c_norm = np.linalg.norm(chord_loc, axis=1)
    is_straight = (
        (c_norm > 1e-15)
        & (np.einsum("ij,ij->i", left, right) > 0.0)
        & (np.linalg.norm(np.cross(left, right), axis=1) <= tol * c_norm)
    )
    if not np.any(is_straight):
        return va, vb
    straight_v = set(v_mid[is_straight].tolist())

    def _simplify(chain: List[int], forward: bool) -> List[Tuple[int, int]]:
        if len(chain) <= 2:
            return [(chain[0], chain[1]) if forward else (chain[1], chain[0])]
        if chain[0] == chain[-1]:
            rel_loop = vertices[np.asarray(chain[1:-1], dtype=np.int64)] - vertices[chain[0]]
            far_i = 1 + int(np.argmax(np.linalg.norm(rel_loop, axis=1)))
            return _simplify(chain[: far_i + 1], forward) + _simplify(chain[far_i:], forward)
        p0 = vertices[chain[0]]
        pk = vertices[chain[-1]]
        ch = pk - p0
        clen2 = float(np.dot(ch, ch))
        clen = math.sqrt(clen2)
        if clen <= 1e-15:
            return [
                (chain[i], chain[i + 1]) if forward else (chain[i + 1], chain[i])
                for i in range(len(chain) - 1)
            ]
        rel = vertices[np.asarray(chain[1:-1], dtype=np.int64)] - p0
        proj = rel @ ch
        devs = np.linalg.norm(np.cross(rel, ch), axis=1) / clen
        mono_ok = bool(
            proj[0] > 0.0
            and proj[-1] < clen2
            and (proj.size == 1 or np.all(np.diff(proj) > 0.0))
        )
        max_rel = int(np.argmax(devs))
        if mono_ok and float(devs[max_rel]) <= tol:
            return [(chain[0], chain[-1]) if forward else (chain[-1], chain[0])]
        split_i = (max_rel + 1) if float(devs[max_rel]) > tol else (len(chain) // 2)
        return _simplify(chain[: split_i + 1], forward) + _simplify(chain[split_i:], forward)

    visited_edges: set = set()
    anchors = sorted(vid for vid in nbrs if vid not in straight_v)
    out_edges: List[Tuple[int, int]] = []
    for a0 in anchors:
        for nb in nbrs[a0]:
            ekey0 = (a0, nb) if a0 < nb else (nb, a0)
            if ekey0 in visited_edges:
                continue
            forward0 = edge_dir[ekey0] == (a0, nb)
            chain = [a0, nb]
            visited_edges.add(ekey0)
            prev_v, cur_v = a0, nb
            while cur_v in straight_v:
                ns_c = nbrs[cur_v]
                nxt_v = ns_c[1] if ns_c[0] == prev_v else ns_c[0]
                ekey_c = (cur_v, nxt_v) if cur_v < nxt_v else (nxt_v, cur_v)
                if ekey_c in visited_edges:
                    break
                visited_edges.add(ekey_c)
                chain.append(nxt_v)
                prev_v, cur_v = cur_v, nxt_v
            out_edges.extend(_simplify(chain, forward0))

    for ekey_rem, dir_pair in edge_dir.items():
        if ekey_rem not in visited_edges:
            out_edges.append(dir_pair)

    out_edges.sort(key=lambda pair: (pair[0], pair[1]) if pair[0] < pair[1] else (pair[1], pair[0]))
    arr = np.asarray(out_edges, dtype=np.int64)
    return arr[:, 0], arr[:, 1]


class _EmHeightIndex:
    """Index half-open [min z, max z) face spans on the sorted vertex levels.

    Each span is stored in disjoint segment-tree nodes. A point query visits
    one ancestor path, reporting each active face exactly once in O(log N + K).
    """

    def __init__(self, levels: np.ndarray, low: np.ndarray, high: np.ndarray):
        self.size = 1 << int(levels.size).bit_length()
        self.nodes: Dict[int, List[int]] = {}
        starts = np.searchsorted(levels, low, side="right") + self.size
        stops = np.searchsorted(levels, high, side="right") + self.size
        for i, (left, right) in enumerate(zip(starts.tolist(), stops.tolist())):
            while left < right:
                if left % 2:
                    self.nodes.setdefault(left, []).append(i)
                    left += 1
                if right % 2:
                    right -= 1
                    self.nodes.setdefault(right, []).append(i)
                left //= 2
                right //= 2

    def active(self, level: int) -> np.ndarray:
        node = self.size + level
        ids: List[int] = []
        while node:
            ids.extend(self.nodes.get(node, ()))
            node //= 2
        return np.asarray(ids, dtype=np.int64)


def _em_simple_bore_slab(
    triangles: np.ndarray, heights: np.ndarray, radii: np.ndarray, radial_dot: np.ndarray,
    z: float, p1: np.ndarray, p2: np.ndarray,
) -> bool:
    """Prove a single unobstructed bore throughout a vertex-free z interval.

    Between vertex events the same edges connect the slice segments. A strict
    radial normal sign on every point of a triangle forces monotone azimuth.
    A closed loop with that sign and one turn intersects each ray exactly once.
    Check both turns on an already verified slice, and bound clearance over
    the *whole* triangles. Folds, slots and ambiguous cases use exact queries.
    """
    r_max = radii.max(axis=1)
    # n_h dot p_h is affine, |p_h| is convex. The extrema below therefore
    # bound normal incidence and outer radius from below over the whole face.
    inside = radial_dot.max(axis=1) < -np.maximum(1e-7, 1e-3 * r_max)
    outside = radial_dot.min(axis=1) > 1e-3 * r_max
    if not (np.all(inside | outside) and np.any(inside) and np.any(outside)):
        return False
    if radial_dot[outside].min() <= r_max[inside].max() + 1e-4 + 1e-7:
        return False
    # Require genuine shared indices even where topology checks welded a seam.
    above = heights > z
    crossed = above != np.roll(above, -1, axis=1)
    ends = np.column_stack((triangles[crossed], np.roll(triangles, -1, axis=1)[crossed]))
    _, counts = np.unique(np.sort(ends, axis=1), axis=0, return_counts=True)
    if not np.all(counts == 2):
        return False
    cross = p1[:, 0] * p2[:, 1] - p1[:, 1] * p2[:, 0]
    turns = np.arctan2(np.abs(cross), np.einsum("ij,ij->i", p1, p2))
    return all(abs(float(turns[mask].sum()) - 2.0 * math.pi) < 1e-9 for mask in (inside, outside))


def _em_slice_horizontal_plane_2d(
    vx_2d: np.ndarray,
    vy_2d: np.ndarray,
    crown_z: np.ndarray,
    f_u: np.ndarray,
    fn_nx2: np.ndarray,
    fn_ny2: np.ndarray,
    z_slice: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cắt lưới tam giác theo mặt phẳng ngang z = z_slice trong tọa độ 2D bất biến quay quanh u_occ."""
    fa = crown_z[f_u] > z_slice
    n_ab = fa.sum(axis=1)
    strad_idx = np.flatnonzero((n_ab == 1) | (n_ab == 2))
    if strad_idx.size == 0:
        empty2 = np.empty((0, 2), dtype=np.float64)
        return np.empty(0, dtype=np.int64), empty2, empty2.copy(), empty2.copy()
    fs = f_u[strad_idx]
    fas = fa[strad_idx]
    lone_flag = np.where((n_ab[strad_idx] == 1)[:, None], fas, ~fas)
    ord_c = np.argsort(~lone_flag, axis=1, kind="stable")
    rows_s = np.arange(strad_idx.size, dtype=np.int64)[:, None]
    v0 = fs[rows_s, ord_c[:, 0:1]].ravel()
    v1 = fs[rows_s, ord_c[:, 1:2]].ravel()
    v2 = fs[rows_s, ord_c[:, 2:3]].ravel()
    z0 = crown_z[v0]
    z1 = crown_z[v1]
    z2 = crown_z[v2]
    t1 = np.clip((z_slice - z0) / (z1 - z0), 0.0, 1.0)
    t2 = np.clip((z_slice - z0) / (z2 - z0), 0.0, 1.0)
    p1 = np.column_stack(
        (vx_2d[v0] + t1 * (vx_2d[v1] - vx_2d[v0]), vy_2d[v0] + t1 * (vy_2d[v1] - vy_2d[v0]))
    )
    p2 = np.column_stack(
        (vx_2d[v0] + t2 * (vx_2d[v2] - vx_2d[v0]), vy_2d[v0] + t2 * (vy_2d[v2] - vy_2d[v0]))
    )
    n2 = np.column_stack((fn_nx2[strad_idx], fn_ny2[strad_idx]))
    return strad_idx.astype(np.int64), p1, p2, n2


def _em_intervals_cover_full_circle(lo_arr: np.ndarray, hi_arr: np.ndarray, tol: float = 1e-7) -> bool:
    """Kiểm tra hợp các cung [lo, hi] trong [-pi, pi] có phủ kín tuyệt đối 360° không (0 khe hở)."""
    if lo_arr.size == 0:
        return False
    ord_i = np.argsort(lo_arr)
    ls = lo_arr[ord_i]
    hs = hi_arr[ord_i]
    if float(ls[0]) > -math.pi + tol:
        return False
    cur_end = float(hs[0])
    for idx_i in range(1, int(ls.size)):
        if float(ls[idx_i]) > cur_end + tol:
            return False
        h_val = float(hs[idx_i])
        if h_val > cur_end:
            cur_end = h_val
    return cur_end >= math.pi - tol


def _em_slice_encloses_origin_bore(p1: np.ndarray, p2: np.ndarray, n2: np.ndarray) -> bool:
    """Xác minh liên tục 360° (0 điểm mù góc) gốc (0, 0) nằm trọn trong lòng bore kín tại lát cắt z:
    mọi tia phương vị đều chạm gần nhất mặt hướng vào trong (dot < -1e-3, không trùng mặt hướng ngoài)
    và có vách cameo hướng ra ngoài xa hơn (t > t_nearest + 1e-5, dot > +1e-3)."""
    if p1.shape[0] < 6:
        return False
    e = p2 - p1
    e2 = e[:, 0] * e[:, 0] + e[:, 1] * e[:, 1]
    keep_len = e2 > 1e-24
    if not np.any(keep_len):
        return False
    if not bool(np.all(keep_len)):
        p1 = p1[keep_len]
        p2 = p2[keep_len]
        n2 = n2[keep_len]
        e = e[keep_len]
        e2 = e2[keep_len]
    if p1.shape[0] < 6:
        return False

    proj = np.clip(-(p1[:, 0] * e[:, 0] + p1[:, 1] * e[:, 1]) / e2, 0.0, 1.0)
    cx = p1[:, 0] + proj * e[:, 0]
    cy = p1[:, 1] + proj * e[:, 1]
    if np.any(cx * cx + cy * cy <= 1e-14):
        return False

    c_signed = 0.5 * (
        (p1[:, 0] * n2[:, 0] + p1[:, 1] * n2[:, 1]) + (p2[:, 0] * n2[:, 0] + p2[:, 1] * n2[:, 1])
    )
    th1 = np.arctan2(p1[:, 1], p1[:, 0])
    th2 = np.arctan2(p2[:, 1], p2[:, 0])
    dth = (th2 - th1 + math.pi) % (2.0 * math.pi) - math.pi

    iv_lo: List[float] = []
    iv_hi: List[float] = []
    iv_seg: List[int] = []
    iv_sgn: List[int] = []
    pi_val = math.pi
    two_pi = 2.0 * math.pi

    for k in range(int(p1.shape[0])):
        dt = float(dth[k])
        if abs(dt) <= 1e-12:
            continue
        t1 = float(th1[k])
        t2 = float(th2[k])
        if dt > 0.0:
            a, b = t1, t1 + dt
        else:
            a, b = t2, t2 - dt
        ck = float(c_signed[k])
        sgn = -1 if ck < 0.0 else (1 if ck > 0.0 else 0)
        if b > pi_val:
            if pi_val - a > 1e-12:
                iv_lo.append(a)
                iv_hi.append(pi_val)
                iv_seg.append(k)
                iv_sgn.append(sgn)
            b_wrap = b - two_pi
            if b_wrap - (-pi_val) > 1e-12:
                iv_lo.append(-pi_val)
                iv_hi.append(b_wrap)
                iv_seg.append(k)
                iv_sgn.append(sgn)
        elif a < -pi_val:
            a_wrap = a + two_pi
            if pi_val - a_wrap > 1e-12:
                iv_lo.append(a_wrap)
                iv_hi.append(pi_val)
                iv_seg.append(k)
                iv_sgn.append(sgn)
            if b - (-pi_val) > 1e-12:
                iv_lo.append(-pi_val)
                iv_hi.append(b)
                iv_seg.append(k)
                iv_sgn.append(sgn)
        else:
            iv_lo.append(a)
            iv_hi.append(b)
            iv_seg.append(k)
            iv_sgn.append(sgn)

    if not iv_lo:
        return False
    lo_arr = np.asarray(iv_lo, dtype=np.float64)
    hi_arr = np.asarray(iv_hi, dtype=np.float64)
    sgn_arr = np.asarray(iv_sgn, dtype=np.int8)

    # Kiểm tra nhanh O(M log M) phủ kín 360° cho cả vách hướng vào trong lẫn vách hướng ra ngoài
    in_mask = sgn_arr < 0
    out_mask = sgn_arr > 0
    if not _em_intervals_cover_full_circle(lo_arr[in_mask], hi_arr[in_mask]):
        return False
    if not _em_intervals_cover_full_circle(lo_arr[out_mask], hi_arr[out_mask]):
        return False

    # Quét đường sweep-line trên mọi cung phương vị sơ cấp (0 điểm mù góc với mọi khe hẹp)
    raw_ang = np.sort(np.concatenate((lo_arr, hi_arr, np.array([-pi_val, pi_val], dtype=np.float64))))
    keep_c = np.empty(raw_ang.size, dtype=bool)
    keep_c[0] = True
    last_a = float(raw_ang[0])
    for i_a in range(1, int(raw_ang.size)):
        cur_a = float(raw_ang[i_a])
        if cur_a - last_a > 1e-12:
            keep_c[i_a] = True
            last_a = cur_a
        else:
            keep_c[i_a] = False
    crit = raw_ang[keep_c]
    if crit[-1] < pi_val - 1e-12:
        crit = np.append(crit, pi_val)
    n_crit = int(crit.size)
    if n_crit < 2:
        return False

    def _nearest_crit(vals: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(crit, vals, side="left")
        idx_hi = np.minimum(idx, n_crit - 1)
        idx_lo = np.maximum(idx - 1, 0)
        pick_lo = np.abs(vals - crit[idx_lo]) <= np.abs(crit[idx_hi] - vals)
        return np.where(pick_lo, idx_lo, idx_hi)

    ia_arr = _nearest_crit(lo_arr).tolist()
    ib_arr = _nearest_crit(hi_arr).tolist()
    add_at: List[List[int]] = [[] for _ in range(n_crit)]
    rem_at: List[List[int]] = [[] for _ in range(n_crit)]
    for ia, ib, k_seg in zip(ia_arr, ib_arr, iv_seg):
        if ia < ib:
            add_at[ia].append(k_seg)
            rem_at[ib].append(k_seg)

    p1x = p1[:, 0]
    p1y = p1[:, 1]
    ex = e[:, 0]
    ey = e[:, 1]
    n2x = n2[:, 0]
    n2y = n2[:, 1]
    p1_cross_e = p1x * ey - p1y * ex

    active: set = set()
    for j in range(n_crit - 1):
        for k_rem in rem_at[j]:
            active.discard(k_rem)
        for k_add in add_at[j]:
            active.add(k_add)
        a_lo = float(crit[j])
        a_hi = float(crit[j + 1])
        if a_hi - a_lo <= 1e-8:
            continue
        if not active:
            return False
        ang_mid = 0.5 * (a_lo + a_hi)
        dx = math.cos(ang_mid)
        dy = math.sin(ang_mid)

        t_nearest = math.inf
        dot_nearest = 0.0
        hits_td: List[Tuple[float, float]] = []
        for k in active:
            denom = dx * float(ey[k]) - dy * float(ex[k])
            if abs(denom) <= 1e-15:
                continue
            t_k = float(p1_cross_e[k]) / denom
            if t_k <= 1e-7:
                continue
            dot_k = float(n2x[k]) * dx + float(n2y[k]) * dy
            hits_td.append((t_k, dot_k))
            if t_k < t_nearest:
                t_nearest = t_k
                dot_nearest = dot_k
        if not hits_td or dot_nearest >= -1e-3:
            return False
        has_far_out = False
        for t_k, dot_k in hits_td:
            if t_k <= t_nearest + 1e-7 and dot_k > 1e-3:
                return False
            if t_k > t_nearest + 1e-5 and dot_k > 1e-3:
                has_far_out = True
        if not has_far_out:
            return False
    return True


def _em_slice_check_radial_inner_face(
    fi_c: int,
    r_cur: float,
    eps_r: float,
    dx: float,
    dy: float,
    seg_fi: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    n2: np.ndarray,
) -> bool:
    """Kiểm tra trên lát cắt ngang 2D: đoạn p_in->p_axis thông thoáng và tia p_out->+d_c trúng vách cameo hướng ngoài."""
    other = seg_fi != fi_c
    if not np.any(other):
        return False
    pa = p1[other]
    e = p2[other] - pa
    n_o = n2[other]
    denom = dx * e[:, 1] - dy * e[:, 0]
    non_par = np.abs(denom) > 1e-13
    if not np.any(non_par):
        return False
    pa = pa[non_par]
    e = e[non_par]
    n_o = n_o[non_par]
    denom = denom[non_par]
    s_val = (pa[:, 0] * dy - pa[:, 1] * dx) / denom
    t_val = (pa[:, 0] * e[:, 1] - pa[:, 1] * e[:, 0]) / denom
    hit = (s_val >= -1e-7) & (s_val <= 1.0 + 1e-7) & (t_val > 1e-7)
    if not np.any(hit):
        return False
    t_h = t_val[hit]
    r_in_lim = r_cur - eps_r
    if r_in_lim > 1e-9:
        if np.any((t_h > 1e-7 * r_in_lim) & (t_h < (1.0 - 1e-7) * r_in_lim)):
            return False
    dots_h = n_o[hit, 0] * dx + n_o[hit, 1] * dy
    return bool(np.any((t_h > r_cur + eps_r + 1e-7) & (dots_h > 1e-3)))


def _em_precompute_axis_hit_intervals(
    vx_2d: np.ndarray,
    vy_2d: np.ndarray,
    crown_z: np.ndarray,
    f_u: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tính sẵn các khoảng cao độ [z_lo, z_hi] nơi lưới tam giác cắt trục r = 0 (bất biến SE(3))."""
    fx = vx_2d[f_u]
    fy = vy_2d[f_u]
    cand = np.flatnonzero(
        (fx.min(axis=1) <= 1e-7)
        & (fx.max(axis=1) >= -1e-7)
        & (fy.min(axis=1) <= 1e-7)
        & (fy.max(axis=1) >= -1e-7)
    )
    if cand.size == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy()
    lo_list: List[float] = []
    hi_list: List[float] = []
    for fi in cand.tolist():
        i0, i1, i2 = int(f_u[fi, 0]), int(f_u[fi, 1]), int(f_u[fi, 2])
        x0, y0, z0 = float(vx_2d[i0]), float(vy_2d[i0]), float(crown_z[i0])
        x1, y1, z1 = float(vx_2d[i1]), float(vy_2d[i1]), float(crown_z[i1])
        x2, y2, z2 = float(vx_2d[i2]), float(vy_2d[i2]), float(crown_z[i2])
        d01 = x0 * y1 - y0 * x1
        d12 = x1 * y2 - y1 * x2
        d20 = x2 * y0 - y2 * x0
        area2d = d01 + d12 + d20
        if abs(area2d) > 1e-12:
            w0 = d12 / area2d
            w1 = d20 / area2d
            w2 = d01 / area2d
            if w0 >= -1e-7 and w1 >= -1e-7 and w2 >= -1e-7:
                zh = w0 * z0 + w1 * z1 + w2 * z2
                lo_list.append(zh)
                hi_list.append(zh)
        else:
            # Mặt đứng đồng phẳng với trục: kiểm tra gốc (0, 0) có nằm trên hình chiếu đoạn 2D không
            hit_edge = False
            for ax, ay, bx, by in ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0)):
                ex_e, ey_e = bx - ax, by - ay
                le2 = ex_e * ex_e + ey_e * ey_e
                if le2 <= 1e-24:
                    if ax * ax + ay * ay <= 1e-14:
                        hit_edge = True
                        break
                else:
                    pr = max(0.0, min(1.0, -(ax * ex_e + ay * ey_e) / le2))
                    cx_e, cy_e = ax + pr * ex_e, ay + pr * ey_e
                    if cx_e * cx_e + cy_e * cy_e <= 1e-14:
                        hit_edge = True
                        break
            if hit_edge:
                lo_list.append(min(z0, z1, z2))
                hi_list.append(max(z0, z1, z2))
    return np.asarray(lo_list, dtype=np.float64), np.asarray(hi_list, dtype=np.float64)


def _em_extract_cervical_rim_above_z0(
    v: np.ndarray,
    f_sub: np.ndarray,
    u_occ: np.ndarray,
    *,
    z_max_exclude: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trích xuất đường viền cổ răng cameo đã cắt tuyến tính chính xác trên mặt phẳng platform z = 0 (P1-3R, G02)."""
    if f_sub.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    seg_a_parts: List[np.ndarray] = []
    seg_b_parts: List[np.ndarray] = []

    # 1. Các cạnh biên gốc nằm trong nửa không gian z >= 0 (loại biên trên cùng nơi đỉnh nội tại thấp hơn hoàn toàn cạnh biên)
    ea, eb, eopp = _em_extract_boundary_segments_with_opp(v, f_sub)
    if ea.shape[0] > 0:
        za = ea @ u_occ
        zb = eb @ u_occ
        zopp = eopp @ u_occ
        not_top = zopp >= np.minimum(za, zb) - 1e-6
        if z_max_exclude is not None:
            not_top = not_top & (~((za >= z_max_exclude - 1e-5) & (zb >= z_max_exclude - 1e-5)))
        ea, eb, za, zb = ea[not_top], eb[not_top], za[not_top], zb[not_top]
        if ea.shape[0] > 0:
            both_ge = (za >= -1e-9) & (zb >= -1e-9)
            if np.any(both_ge):
                seg_a_parts.append(ea[both_ge])
                seg_b_parts.append(eb[both_ge])
            a_neg_b_pos = (za < -1e-9) & (zb > 1e-9)
            if np.any(a_neg_b_pos):
                ta = np.clip(-za[a_neg_b_pos] / (zb[a_neg_b_pos] - za[a_neg_b_pos]), 0.0, 1.0)
                p0 = ea[a_neg_b_pos] + ta[:, None] * (eb[a_neg_b_pos] - ea[a_neg_b_pos])
                seg_a_parts.append(p0)
                seg_b_parts.append(eb[a_neg_b_pos])
            b_neg_a_pos = (zb < -1e-9) & (za > 1e-9)
            if np.any(b_neg_a_pos):
                tb = np.clip(-zb[b_neg_a_pos] / (za[b_neg_a_pos] - zb[b_neg_a_pos]), 0.0, 1.0)
                p0 = eb[b_neg_a_pos] + tb[:, None] * (ea[b_neg_a_pos] - eb[b_neg_a_pos])
                seg_a_parts.append(ea[b_neg_a_pos])
                seg_b_parts.append(p0)

    # 2. Các đoạn giao tuyến chính xác trên mặt phẳng z = 0 của mọi tam giác cameo vắt qua z = 0
    zv = v @ u_occ
    zf = zv[f_sub]
    neg_mask = zf < -1e-9
    pos_mask = zf > 1e-9
    straddle = np.any(neg_mask, axis=1) & np.any(pos_mask, axis=1)
    if np.any(straddle):
        fs = f_sub[straddle]
        zs = zf[straddle]
        ns = neg_mask[straddle]
        n_neg = ns.sum(axis=1)

        one_neg = n_neg == 1
        if np.any(one_neg):
            f1 = fs[one_neg]
            z1 = zs[one_neg]
            n1 = ns[one_neg]
            # Sắp xếp để cột 0 là đỉnh âm duy nhất, cột 1 và 2 là 2 đỉnh >= 0
            ord1 = np.argsort(~n1, axis=1, kind="stable")
            rows1 = np.arange(f1.shape[0], dtype=np.int64)[:, None]
            f1s = f1[rows1, ord1]
            z1s = z1[rows1, ord1]
            va = v[f1s[:, 0]]
            vb = v[f1s[:, 1]]
            vc = v[f1s[:, 2]]
            za_1, zb_1, zc_1 = z1s[:, 0], z1s[:, 1], z1s[:, 2]
            dab = np.where((zb_1 - za_1) > 1e-15, zb_1 - za_1, 1.0)
            dac = np.where((zc_1 - za_1) > 1e-15, zc_1 - za_1, 1.0)
            p_ab = va + np.clip(-za_1 / dab, 0.0, 1.0)[:, None] * (vb - va)
            p_ac = va + np.clip(-za_1 / dac, 0.0, 1.0)[:, None] * (vc - va)
            keep1 = np.linalg.norm(p_ac - p_ab, axis=1) > 1e-12
            if np.any(keep1):
                seg_a_parts.append(p_ab[keep1])
                seg_b_parts.append(p_ac[keep1])

        two_neg = n_neg == 2
        if np.any(two_neg):
            f2 = fs[two_neg]
            z2 = zs[two_neg]
            n2 = ns[two_neg]
            # Sắp xếp để cột 0 và 1 là 2 đỉnh âm, cột 2 là đỉnh dương duy nhất
            ord2 = np.argsort(~n2, axis=1, kind="stable")
            rows2 = np.arange(f2.shape[0], dtype=np.int64)[:, None]
            f2s = f2[rows2, ord2]
            z2s = z2[rows2, ord2]
            va = v[f2s[:, 0]]
            vb = v[f2s[:, 1]]
            vc = v[f2s[:, 2]]
            za_2, zb_2, zc_2 = z2s[:, 0], z2s[:, 1], z2s[:, 2]
            dac = np.where((zc_2 - za_2) > 1e-15, zc_2 - za_2, 1.0)
            dbc = np.where((zc_2 - zb_2) > 1e-15, zc_2 - zb_2, 1.0)
            p_ac = va + np.clip(-za_2 / dac, 0.0, 1.0)[:, None] * (vc - va)
            p_bc = vb + np.clip(-zb_2 / dbc, 0.0, 1.0)[:, None] * (vc - vb)
            keep2 = np.linalg.norm(p_bc - p_ac, axis=1) > 1e-12
            if np.any(keep2):
                seg_a_parts.append(p_ac[keep2])
                seg_b_parts.append(p_bc[keep2])

    if not seg_a_parts:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
    return np.vstack(seg_a_parts), np.vstack(seg_b_parts)


def _em_clip_2d_seg_ge(
    a_rz: Tuple[float, float],
    b_rz: Tuple[float, float],
    axis: int,
    bound: float,
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    va, vb = a_rz[axis], b_rz[axis]
    if va < bound and vb < bound:
        return None
    if va >= bound and vb >= bound:
        return a_rz, b_rz
    den = vb - va
    if abs(den) <= 1e-18:
        return None
    t = max(0.0, min(1.0, (bound - va) / den))
    mid = (a_rz[0] + t * (b_rz[0] - a_rz[0]), a_rz[1] + t * (b_rz[1] - a_rz[1]))
    if axis == 0:
        mid = (bound, mid[1])
    else:
        mid = (mid[0], bound)
    return (mid, b_rz) if va < bound else (a_rz, mid)


def _em_pt_seg_dist_2d(rq: float, zq: float, segs: np.ndarray) -> np.ndarray:
    """Khoảng cách 2D chính xác từ (rq, zq) tới mảng đoạn shape (K, 2, 2)."""
    a = segs[:, 0, :]
    b = segs[:, 1, :]
    ab = b - a
    ap0 = rq - a[:, 0]
    ap1 = zq - a[:, 1]
    ab2 = ab[:, 0] * ab[:, 0] + ab[:, 1] * ab[:, 1]
    t = np.where(ab2 > 1e-24, np.clip((ap0 * ab[:, 0] + ap1 * ab[:, 1]) / np.where(ab2 > 1e-24, ab2, 1.0), 0.0, 1.0), 0.0)
    dx = ap0 - t * ab[:, 0]
    dy = ap1 - t * ab[:, 1]
    return np.hypot(dx, dy)


def _em_group_2d_segments(segs: np.ndarray, tol: float = 1e-5) -> Tuple[List[List[int]], np.ndarray]:
    """Nhóm các đoạn 2D (K, 2, 2) thành các thành phần liên thông theo đầu mút gần nhau (<= tol)."""
    k = int(segs.shape[0])
    if k == 0:
        return [], np.empty(0, dtype=np.int64)
    pts = segs.reshape(2 * k, 2)
    parent = list(range(2 * k))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            if rx < ry:
                parent[ry] = rx
            else:
                parent[rx] = ry

    for si in range(k):
        _union(2 * si, 2 * si + 1)
    for i_p, j_p in cKDTree(pts).query_pairs(r=tol):
        _union(int(i_p), int(j_p))

    comp_map: Dict[int, List[int]] = {}
    seg_comp = np.empty(k, dtype=np.int64)
    for si in range(k):
        r = _find(2 * si)
        if r not in comp_map:
            comp_map[r] = []
        comp_map[r].append(si)
    comps = list(comp_map.values())
    for cid, seg_ids in enumerate(comps):
        for si in seg_ids:
            seg_comp[si] = cid
    return comps, seg_comp


def _em_slice_cameo_halfplane(
    v_u: np.ndarray,
    f_cameo: np.ndarray,
    u_occ: np.ndarray,
    d_hat: np.ndarray,
    plane_eps: float,
) -> np.ndarray:
    """Cắt lưới cameo bằng nửa mặt phẳng phương vị Pi(d_hat) = {p . (u_occ x d_hat) == 0, p . d_hat > 0}, trả đoạn (K, 2, 2) theo (r, z)."""
    if f_cameo.shape[0] == 0:
        return np.empty((0, 2, 2), dtype=np.float64)
    n_p = np.cross(u_occ, d_hat)
    n_len = math.hypot(float(n_p[0]), float(n_p[1]), float(n_p[2]))
    if n_len <= 1e-12:
        return np.empty((0, 2, 2), dtype=np.float64)
    n_p = n_p / n_len

    tri = v_u[f_cameo]  # (K, 3, 3)
    sf = np.einsum("ijk,k->ij", tri, n_p)
    sf = np.where(np.abs(sf) <= plane_eps, 0.0, sf)
    rf = np.einsum("ijk,k->ij", tri, d_hat)
    cand = (sf.min(axis=1) <= 0.0) & (sf.max(axis=1) >= 0.0) & (rf.max(axis=1) > 1e-9)
    if not np.any(cand):
        return np.empty((0, 2, 2), dtype=np.float64)

    cand_idx = np.flatnonzero(cand)
    sf_c = sf[cand_idx]
    rf_c = rf[cand_idx]
    zf_c = np.einsum("ijk,k->ij", tri[cand_idx], u_occ)

    segs_out: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    for k_i in range(int(cand_idx.size)):
        s0, s1, s2 = float(sf_c[k_i, 0]), float(sf_c[k_i, 1]), float(sf_c[k_i, 2])
        p0 = (float(rf_c[k_i, 0]), float(zf_c[k_i, 0]))
        p1 = (float(rf_c[k_i, 1]), float(zf_c[k_i, 1]))
        p2 = (float(rf_c[k_i, 2]), float(zf_c[k_i, 2]))
        pts_tri = (p0, p1, p2)
        s_tri = (s0, s1, s2)
        zeros = [idx for idx in range(3) if s_tri[idx] == 0.0]
        raw_pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        if len(zeros) == 3:
            raw_pairs.extend([(p0, p1), (p1, p2), (p2, p0)])
        elif len(zeros) == 2:
            raw_pairs.append((pts_tri[zeros[0]], pts_tri[zeros[1]]))
        elif len(zeros) == 1:
            z_i = zeros[0]
            o_a, o_b = (z_i + 1) % 3, (z_i + 2) % 3
            if s_tri[o_a] * s_tri[o_b] < 0.0:
                t = -s_tri[o_a] / (s_tri[o_b] - s_tri[o_a])
                pm = (
                    pts_tri[o_a][0] + t * (pts_tri[o_b][0] - pts_tri[o_a][0]),
                    pts_tri[o_a][1] + t * (pts_tri[o_b][1] - pts_tri[o_a][1]),
                )
                raw_pairs.append((pts_tri[z_i], pm))
        else:
            cross_pts: List[Tuple[float, float]] = []
            for a_k, b_k in ((0, 1), (1, 2), (2, 0)):
                if s_tri[a_k] * s_tri[b_k] < 0.0:
                    t = -s_tri[a_k] / (s_tri[b_k] - s_tri[a_k])
                    cross_pts.append(
                        (
                            pts_tri[a_k][0] + t * (pts_tri[b_k][0] - pts_tri[a_k][0]),
                            pts_tri[a_k][1] + t * (pts_tri[b_k][1] - pts_tri[a_k][1]),
                        )
                    )
            if len(cross_pts) == 2:
                raw_pairs.append((cross_pts[0], cross_pts[1]))
        for pa, pb in raw_pairs:
            clipped = _em_clip_2d_seg_ge(pa, pb, axis=0, bound=1e-9)
            if clipped is not None:
                c0, c1 = clipped
                if math.hypot(c1[0] - c0[0], c1[1] - c0[1]) > 1e-12:
                    segs_out.append((c0, c1))
    if not segs_out:
        return np.empty((0, 2, 2), dtype=np.float64)
    return np.asarray(segs_out, dtype=np.float64)


def _em_resolve_branch_base_for_point(
    rq: float,
    zq: float,
    segs_all: np.ndarray,
    comps_all: List[List[int]],
    seg_comp_all: np.ndarray,
    branch_tol: float,
) -> Tuple[float, float]:
    """Khớp điểm (rq, zq) vào đúng nhánh liên thông trên mặt cắt Pi(d_hat) và lấy mốc cổ răng duy nhất (G02)."""
    if segs_all.shape[0] == 0:
        raise CrownBottomError("Mặt cắt phương vị đa nhánh không chứa giao tuyến cameo")
    dists = _em_pt_seg_dist_2d(rq, zq, segs_all)
    near_mask = dists <= branch_tol
    if not np.any(near_mask):
        raise CrownBottomError("Không khớp được điểm vách ngoài với nhánh mặt cắt phương vị đa nhánh")
    hit_cids = sorted(set(int(seg_comp_all[i]) for i in np.flatnonzero(near_mask).tolist()))

    resolved: List[Tuple[float, float]] = []
    for cid in hit_cids:
        b_segs = segs_all[comps_all[cid]]
        # Cắt nhánh hiện tại lên nửa mặt phẳng z >= 0 (tuyến tính tại z = 0)
        z_ge_list: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
        for s_row in b_segs:
            c_seg = _em_clip_2d_seg_ge(
                (float(s_row[0, 0]), float(s_row[0, 1])),
                (float(s_row[1, 0]), float(s_row[1, 1])),
                axis=1,
                bound=0.0,
            )
            if c_seg is not None:
                z_ge_list.append(c_seg)
        if not z_ge_list:
            resolved.append((rq, 0.0))
            continue
        z_segs = np.asarray(z_ge_list, dtype=np.float64)
        sub_comps, sub_seg_comp = _em_group_2d_segments(z_segs, tol=1e-5)
        if len(sub_comps) == 1:
            target_sub = z_segs
        else:
            zq_cl = max(zq, 0.0)
            sd = _em_pt_seg_dist_2d(rq, zq_cl, z_segs)
            sub_hits = sorted(set(int(sub_seg_comp[i]) for i in np.flatnonzero(sd <= branch_tol).tolist()))
            if not sub_hits:
                sub_hits = [int(sub_seg_comp[int(np.argmin(sd))])]
            if len(sub_hits) > 1:
                raise CrownBottomError("Điểm trên mặt cắt đa nhánh nằm trên ranh giới nhiều nhánh cổ răng xung đột")
            target_sub = z_segs[sub_comps[sub_hits[0]]]

        pts_sub = target_sub.reshape(-1, 2)
        z_min = float(np.min(pts_sub[:, 1]))
        low_pts = pts_sub[pts_sub[:, 1] <= z_min + 1e-5]
        r_span = float(np.max(low_pts[:, 0]) - np.min(low_pts[:, 0]))
        if r_span <= 1e-4:
            resolved.append((float(np.mean(low_pts[:, 0])), max(z_min, 0.0)))
            continue

        # Nhiều đáy cùng z_min trên cùng 1 nhánh: dò khả năng đi xuống đơn điệu từ (rq, max(zq, 0))
        k_s = int(target_sub.shape[0])
        pts_u = target_sub.reshape(2 * k_s, 2)
        p_par = list(range(2 * k_s))

        def _uf(x: int) -> int:
            while p_par[x] != x:
                p_par[x] = p_par[p_par[x]]
                x = p_par[x]
            return x

        for i_p, j_p in cKDTree(pts_u).query_pairs(r=1e-5):
            ra, rb = _uf(int(i_p)), _uf(int(j_p))
            if ra != rb:
                p_par[max(ra, rb)] = min(ra, rb)
        root_ids = sorted(set(_uf(i) for i in range(2 * k_s)))
        rmap = {r: idx for idx, r in enumerate(root_ids)}
        n_nodes = len(root_ids)
        node_rz = np.zeros((n_nodes, 2), dtype=np.float64)
        node_cnt = np.zeros(n_nodes, dtype=np.int64)
        for i in range(2 * k_s):
            ni = rmap[_uf(i)]
            node_rz[ni] += pts_u[i]
            node_cnt[ni] += 1
        node_rz /= node_cnt[:, None]

        down_adj: List[List[int]] = [[] for _ in range(n_nodes)]
        full_adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_nodes)]
        sd_sub = _em_pt_seg_dist_2d(rq, max(zq, 0.0), target_sub)
        start_nodes: set = set()
        for si in range(k_s):
            na = rmap[_uf(2 * si)]
            nb = rmap[_uf(2 * si + 1)]
            za_n, zb_n = float(node_rz[na, 1]), float(node_rz[nb, 1])
            w_len = math.hypot(float(node_rz[nb, 0] - node_rz[na, 0]), zb_n - za_n)
            full_adj[na].append((nb, w_len))
            full_adj[nb].append((na, w_len))
            if zb_n <= za_n + 1e-6:
                down_adj[na].append(nb)
            if za_n <= zb_n + 1e-6:
                down_adj[nb].append(na)
            if sd_sub[si] <= branch_tol:
                start_nodes.add(na)
                start_nodes.add(nb)
        if not start_nodes:
            si_min = int(np.argmin(sd_sub))
            start_nodes.add(rmap[_uf(2 * si_min)])
            start_nodes.add(rmap[_uf(2 * si_min + 1)])
        vis: set = set()
        st = list(start_nodes)
        while st:
            cur = st.pop()
            if cur in vis:
                continue
            vis.add(cur)
            for nb in down_adj[cur]:
                if nb not in vis:
                    st.append(nb)
        reach_low = [node_rz[ni] for ni in vis if float(node_rz[ni, 1]) <= z_min + 1e-5]
        if reach_low:
            r_vals = [float(p[0]) for p in reach_low]
            if max(r_vals) - min(r_vals) <= 1e-4:
                resolved.append((float(sum(r_vals) / len(r_vals)), max(z_min, 0.0)))
                continue

        # Khi 1 nhánh liên thông có nhiều chân đáy tại z_min (hoặc điểm nằm trong hõm nhai cục bộ):
        # đo khoảng cách trắc địa 2D dọc đường cắt nhánh; từ chối fail-closed nếu hai đáy khác nhau hòa nhau đối xứng!
        zq_cl = max(zq, 0.0)
        dist_g = [math.inf] * n_nodes
        pq: List[Tuple[float, int]] = []
        for sn in start_nodes:
            d0 = math.hypot(float(node_rz[sn, 0]) - rq, float(node_rz[sn, 1]) - zq_cl)
            dist_g[sn] = d0
            _heapq_em.heappush(pq, (d0, sn))
        while pq:
            d_cur, u_n = _heapq_em.heappop(pq)
            if d_cur > dist_g[u_n] + 1e-12:
                continue
            for v_n, w_uv in full_adj[u_n]:
                nd = d_cur + w_uv
                if nd < dist_g[v_n]:
                    dist_g[v_n] = nd
                    _heapq_em.heappush(pq, (nd, v_n))
        low_nodes = [ni for ni in range(n_nodes) if float(node_rz[ni, 1]) <= z_min + 1e-5 and math.isfinite(dist_g[ni])]
        if not low_nodes:
            raise CrownBottomError("Mặt cắt phương vị đa nhánh không xác định duy nhất đường cổ răng")
        d_min_low = min(dist_g[ni] for ni in low_nodes)
        best_low = [node_rz[ni] for ni in low_nodes if dist_g[ni] <= d_min_low + 1e-4]
        r_best = [float(p[0]) for p in best_low]
        if max(r_best) - min(r_best) > 1e-4:
            raise CrownBottomError("Mặt cắt phương vị đa nhánh không xác định duy nhất đường cổ răng (nhiều đáy xung đột)")
        resolved.append((float(sum(r_best) / len(r_best)), max(z_min, 0.0)))

    r0, z0 = resolved[0]
    for ri, zi in resolved[1:]:
        if abs(ri - r0) > 1e-4 or abs(zi - z0) > 1e-4:
            raise CrownBottomError("Mặt cắt phương vị đa nhánh có nhiều nhánh cổ răng xung đột tại điểm truy vấn")
    return r0, z0


def _em_continuous_margin_gap(
    v_u: np.ndarray,
    f_cameo: np.ndarray,
    m_rel: np.ndarray,
    max_gap_thr: float,
) -> Tuple[float, float, int]:
    """Đo khe hở margin liên tục bằng chia đôi 1-Lipschitz + cận lồi tam giác trên vách ngoài cameo và tích phân RMS theo độ dài cung (G03, G04)."""
    a = v_u[f_cameo[:, 0]]
    b = v_u[f_cameo[:, 1]]
    c = v_u[f_cameo[:, 2]]
    cent = (a + b + c) / 3.0
    rad = np.max(np.stack([np.linalg.norm(x - cent, axis=1) for x in (a, b, c)]), axis=0)
    med = float(np.median(rad))
    big = rad > 4.0 * med
    if int(big.sum()) > 5000:
        big = np.zeros_like(big)
    small_ids = np.nonzero(~big)[0]
    big_ids = np.nonzero(big)[0]
    rmax = float(rad[small_ids].max()) if small_ids.size else 0.0
    tree = cKDTree(cent[small_ids]) if small_ids.size else None
    nt = int(small_ids.shape[0])
    k_nn = max(1, min(8, nt)) if nt > 0 else 0

    def _tri_d2(p: np.ndarray, t: np.ndarray) -> np.ndarray:
        q = _point_tri_closest(p, a[t], b[t], c[t])
        diff = p - q
        return np.einsum("ij,ij->i", diff, diff)

    def _query_batch(pts_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nq = int(pts_q.shape[0])
        if nq == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.int64)
        best = np.full(nq, np.inf, dtype=np.float64)
        bt = np.zeros(nq, dtype=np.int64)
        dk_last = np.full(nq, np.inf, dtype=np.float64)
        if tree is not None and nt > 0:
            dk, nn = tree.query(pts_q, k=k_nn)
            nn = small_ids[np.asarray(nn).reshape(nq, k_nn)]
            dk = np.asarray(dk).reshape(nq, k_nn)
            dk_last = dk[:, -1]
            for j in range(k_nn):
                t = nn[:, j]
                d2 = _tri_d2(pts_q, t)
                msk = d2 < best
                best[msk] = d2[msk]
                bt[msk] = t[msk]
        for tb in big_ids:
            lo_b = np.minimum(np.minimum(a[tb], b[tb]), c[tb])
            hi_b = np.maximum(np.maximum(a[tb], b[tb]), c[tb])
            gap_box = np.maximum(np.maximum(lo_b - pts_q, pts_q - hi_b), 0.0)
            near = np.nonzero(np.einsum("ij,ij->i", gap_box, gap_box) < best)[0]
            if near.size == 0:
                continue
            t = np.full(near.size, tb, dtype=np.int64)
            d2 = _tri_d2(pts_q[near], t)
            msk = d2 < best[near]
            sel = near[msk]
            best[sel] = d2[msk]
            bt[sel] = tb
        ub = np.sqrt(np.maximum(best, 0.0))
        if tree is not None and nt > 0 and k_nn < nt:
            exact_ok = ub <= dk_last - rmax
            if not np.all(exact_ok):
                ii = np.nonzero(~exact_ok)[0]
                cand = tree.query_ball_point(pts_q[ii], r=ub[ii] + rmax, return_sorted=False)
                lens = np.fromiter((len(x) for x in cand), dtype=np.int64, count=len(cand))
                if int(lens.sum()) > 0:
                    qi = np.repeat(ii, lens)
                    ti = small_ids[np.concatenate([np.asarray(x, dtype=np.int64) for x in cand])]
                    d2 = _tri_d2(pts_q[qi], ti)
                    order = np.lexsort((d2, qi))
                    qs = qi[order]
                    first = np.concatenate(([True], qs[1:] != qs[:-1]))
                    sel = order[first]
                    pi = qi[sel]
                    msk = d2[sel] < best[pi]
                    pi, sel = pi[msk], sel[msk]
                    best[pi] = d2[sel]
                    bt[pi] = ti[sel]
        dists = np.sqrt(np.maximum(best, 0.0))
        if not np.all(np.isfinite(dists)):
            raise CrownBottomError("Khoảng cách margin tới vách ngoài cameo không hữu hạn")
        return dists, bt

    n_m = int(m_rel.shape[0])
    mid_pts = 0.5 * (m_rel + np.roll(m_rel, -1, axis=0))
    init_pts = np.empty((2 * n_m, 3), dtype=np.float64)
    init_pts[0::2] = m_rel
    init_pts[1::2] = mid_pts
    d_init, t_init = _query_batch(init_pts)

    p0 = init_pts
    p1 = np.roll(init_pts, -1, axis=0)
    d0 = d_init
    d1 = np.roll(d_init, -1)
    t0 = t_init
    t1 = np.roll(t_init, -1)

    def _seg_upper(sp0: np.ndarray, sp1: np.ndarray, sd0: np.ndarray, sd1: np.ndarray, st0: np.ndarray, st1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lens = np.linalg.norm(sp1 - sp0, axis=1)
        u_lip = 0.5 * (sd0 + sd1 + lens)
        d1_t0 = np.sqrt(np.maximum(_tri_d2(sp1, st0), 0.0))
        d0_t1 = np.sqrt(np.maximum(_tri_d2(sp0, st1), 0.0))
        u_tri = np.minimum(np.maximum(sd0, d1_t0), np.maximum(sd1, d0_t1))
        return lens, np.minimum(u_lip, u_tri)

    best_max = float(max(np.max(d0), np.max(d1)))
    gap_eps = max(1e-7, 1e-6 * max_gap_thr)
    rms_eps = max(1e-4, 1e-3 * max_gap_thr)
    max_segs = 65_536

    for _ in range(24):
        seg_l, seg_u = _seg_upper(p0, p1, d0, d1, t0, t1)
        split_max = seg_u > best_max + gap_eps
        split_thr = (best_max <= max_gap_thr) & (seg_u > max_gap_thr)
        if int(p0.shape[0]) < 8192:
            split_rms = ((seg_u - np.maximum(d0, d1)) > rms_eps) & (seg_l > 1e-5)
        else:
            split_rms = np.zeros(p0.shape[0], dtype=bool)
        need = split_max | split_thr | split_rms
        n_need = int(need.sum())
        if n_need == 0:
            break
        if int(p0.shape[0]) + n_need > max_segs:
            break
        keep = ~need
        pmid = 0.5 * (p0[need] + p1[need])
        dmid, tmid = _query_batch(pmid)
        if dmid.size:
            cand_max = float(np.max(dmid))
            if cand_max > best_max:
                best_max = cand_max
        p0 = np.vstack((p0[keep], p0[need], pmid))
        p1 = np.vstack((p1[keep], pmid, p1[need]))
        d0 = np.concatenate((d0[keep], d0[need], dmid))
        d1 = np.concatenate((d1[keep], dmid, d1[need]))
        t0 = np.concatenate((t0[keep], t0[need], tmid))
        t1 = np.concatenate((t1[keep], tmid, t1[need]))

    seg_l, seg_u = _seg_upper(p0, p1, d0, d1, t0, t1)
    if best_max <= max_gap_thr and np.any(seg_u > max_gap_thr):
        raise CrownBottomError("Không hội tụ đủ độ chính xác khoảng cách margin liên tục quanh ngưỡng max_margin_gap_mm")
    if np.any(seg_u > best_max + max(1e-4, 1e-3 * max_gap_thr)):
        raise CrownBottomError("Không hội tụ đủ độ chính xác khoảng cách margin cực đại liên tục")

    total_len = _em_safe_fsum(seg_l)
    if total_len <= 1e-12:
        raise CrownBottomError("Tổng chiều dài cung vòng margin suy biến ~0")
    int_d2 = _em_safe_fsum((seg_l / 3.0) * (d0 * d0 + d0 * d1 + d1 * d1))
    rms_gap = math.sqrt(max(0.0, int_d2 / total_len))
    if not math.isfinite(rms_gap):
        raise CrownBottomError("Giá trị RMS khe hở margin không hữu hạn")
    if rms_gap > best_max and rms_gap <= best_max + 1e-12:
        rms_gap = best_max
    return float(best_max), float(rms_gap), int(2 * n_m)


def _em_clip_poly_scalar(
    pts: List[np.ndarray], vals: List[float], bound: float, *, keep_ge: bool
) -> Tuple[List[np.ndarray], List[float]]:
    """Cắt đa giác lồi 3D theo nửa không gian tuyến tính h >= bound (hoặc h <= bound) (G07)."""
    n_p = len(pts)
    if n_p == 0:
        return [], []
    out_p: List[np.ndarray] = []
    out_v: List[float] = []
    for i in range(n_p):
        p_a, v_a = pts[i], vals[i]
        p_b, v_b = pts[(i + 1) % n_p], vals[(i + 1) % n_p]
        in_a = (v_a >= bound) if keep_ge else (v_a <= bound)
        in_b = (v_b >= bound) if keep_ge else (v_b <= bound)
        if in_a:
            out_p.append(p_a)
            out_v.append(v_a)
        if in_a != in_b:
            dv = v_b - v_a
            if abs(dv) > 1e-18:
                t = max(0.0, min(1.0, (bound - v_a) / dv))
                dup_a = in_a and (t <= 1e-12 or abs(v_a - bound) <= 1e-10)
                dup_b = in_b and (t >= 1.0 - 1e-12 or abs(v_b - bound) <= 1e-10)
                if not (dup_a or dup_b):
                    out_p.append(p_a + t * (p_b - p_a))
                    out_v.append(bound)
    return out_p, out_v


def _em_record_boundary_err(threshold: float) -> float:
    return 64.0 * _EM_F64_EPS * max(1.0, abs(threshold))


def _em_eval_emergence_decision(
    *,
    max_em: float,
    max_em_thr: float,
    max_gap: float,
    max_gap_thr: float,
    collar_h: float,
    min_collar_thr: float,
    err_em: Optional[float] = None,
    err_gap: Optional[float] = None,
    err_collar: Optional[float] = None,
) -> Tuple[Tuple[str, ...], bool, str]:
    """Quy tắc quyết định ngưỡng có biên sai số tiến (G08), dùng chung cho evaluator, record và UI."""
    e_em = _em_record_boundary_err(max_em_thr) if err_em is None else max(float(err_em), _em_record_boundary_err(max_em_thr))
    e_gap = _em_record_boundary_err(max_gap_thr) if err_gap is None else max(float(err_gap), _em_record_boundary_err(max_gap_thr))
    e_col = _em_record_boundary_err(min_collar_thr) if err_collar is None else max(float(err_collar), _em_record_boundary_err(min_collar_thr))

    if abs(max_em - max_em_thr) <= e_em:
        raise CrownBottomError("max_emergence_angle_deg_measured nằm trong vùng bất định làm tròn tại đúng ngưỡng")
    if abs(max_gap - max_gap_thr) <= e_gap:
        raise CrownBottomError("max_margin_gap_mm_measured nằm trong vùng bất định làm tròn tại đúng ngưỡng")
    if min_collar_thr > 0.0 and abs(collar_h - min_collar_thr) <= e_col:
        raise CrownBottomError("cervical_collar_height_mm_measured nằm trong vùng bất định làm tròn tại đúng ngưỡng")

    reasons: List[str] = []
    if max_em > max_em_thr + e_em:
        reasons.append("emergence_angle_exceeds_max")
    if max_gap > max_gap_thr + e_gap:
        reasons.append("margin_gap_exceeds_max")
    if min_collar_thr > 0.0 and collar_h < min_collar_thr - e_col:
        reasons.append("cervical_collar_height_below_min")
    r_tuple = tuple(reasons)
    passed = len(r_tuple) == 0
    return r_tuple, passed, ("PASS" if passed else "FAIL")


@dataclass(frozen=True)
class EmergenceProfileQC:
    """Báo cáo QC góc emergence cổ răng và độ khít đường hoàn tất margin 3D (BSP-M7 / V2-100)."""

    crown_id: Optional[str]
    max_emergence_angle_deg_measured: float
    mean_emergence_angle_deg_measured: float
    max_emergence_angle_deg_threshold: float
    max_margin_gap_mm_measured: float
    rms_margin_gap_mm_measured: float
    max_margin_gap_mm_threshold: float
    cervical_collar_height_mm_measured: float
    min_cervical_collar_height_mm_threshold: float
    emergence_zone_height_mm: float
    n_margin_samples: int
    n_emergence_samples: int
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    measurement_label: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        EmergenceProfileQC.validate(self)

    def validate(self) -> None:
        try:
            snap = _validate_strict_dataclass_dict_em(
                self,
                _EM_QC_FIELDS,
                label="emergence_qc",
                expected_type=EmergenceProfileQC,
            )
        except _PhiF06GuardError_em:
            raise CrownBottomError(
                "EmergenceProfileQC không chấp nhận lớp con, lớp con dict, thuộc tính lạ hoặc descriptor giả mạo"
            ) from None

        _em_validate_crown_id(snap["crown_id"])

        def _req_float(val: Any, name: str) -> float:
            if type(val) is not float or not math.isfinite(val) or abs(val) > _EM_MAX_FINITE_MAGNITUDE:
                raise CrownBottomError(f"{name}: phải là float hữu hạn thuần")
            return val

        def _req_int(val: Any, name: str) -> int:
            if type(val) is not int or val < 0 or val > 10_000_000:
                raise CrownBottomError(f"{name}: phải là int thuần trong phạm vi hợp lệ")
            return val

        max_em = _req_float(snap["max_emergence_angle_deg_measured"], "max_emergence_angle_deg_measured")
        mean_em = _req_float(snap["mean_emergence_angle_deg_measured"], "mean_emergence_angle_deg_measured")
        max_em_thr = _req_float(snap["max_emergence_angle_deg_threshold"], "max_emergence_angle_deg_threshold")
        max_gap = _req_float(snap["max_margin_gap_mm_measured"], "max_margin_gap_mm_measured")
        rms_gap = _req_float(snap["rms_margin_gap_mm_measured"], "rms_margin_gap_mm_measured")
        max_gap_thr = _req_float(snap["max_margin_gap_mm_threshold"], "max_margin_gap_mm_threshold")
        collar_h = _req_float(snap["cervical_collar_height_mm_measured"], "cervical_collar_height_mm_measured")
        min_collar_thr = _req_float(
            snap["min_cervical_collar_height_mm_threshold"], "min_cervical_collar_height_mm_threshold"
        )
        zone_h = _req_float(snap["emergence_zone_height_mm"], "emergence_zone_height_mm")
        n_m = _req_int(snap["n_margin_samples"], "n_margin_samples")
        n_e = _req_int(snap["n_emergence_samples"], "n_emergence_samples")

        if not (0.0 <= max_em <= 90.0):
            raise CrownBottomError("max_emergence_angle_deg_measured phải thuộc [0, 90]")
        if not (0.0 <= mean_em <= max_em + 1e-9):
            raise CrownBottomError("mean_emergence_angle_deg_measured phải thuộc [0, max_emergence_angle_deg_measured]")
        if not (0.0 < max_em_thr < 90.0):
            raise CrownBottomError("max_emergence_angle_deg_threshold phải thuộc (0, 90)")
        if max_gap < 0.0 or rms_gap < 0.0:
            raise CrownBottomError("Khe hở margin đo được không được âm")
        if rms_gap > max_gap + 1e-9:
            raise CrownBottomError("rms_margin_gap_mm_measured không được lớn hơn max_margin_gap_mm_measured")
        if max_gap > 1e-12 and rms_gap <= 0.0:
            raise CrownBottomError("rms_margin_gap_mm_measured không thể bằng 0 khi max_margin_gap_mm_measured > 0")
        if max_gap_thr <= 0.0:
            raise CrownBottomError("max_margin_gap_mm_threshold phải > 0")
        if collar_h < 0.0 or min_collar_thr < 0.0:
            raise CrownBottomError("Chiều cao cổ cervical phải >= 0")
        if zone_h <= 0.0:
            raise CrownBottomError("emergence_zone_height_mm phải > 0")
        if n_m < 6 or (n_m % 2 != 0) or n_e < 3:
            raise CrownBottomError("Số mẫu margin phải chẵn >= 6 và số mẫu emergence phải >= 3")

        status_val = snap["status"]
        passed_val = snap["passed"]
        if type(status_val) is not str or type(passed_val) is not bool:
            raise CrownBottomError("status/passed không đúng kiểu thuần")
        try:
            reasons_val = _validate_closed_failure_reasons_em(
                snap["failure_reasons"],
                _EM_FAILURE_REASON_SET,
                field_name="failure_reasons",
            )
        except _PhiF06GuardError_em:
            raise CrownBottomError("failure_reasons chứa kiểu hoặc mã không nằm trong danh sách cho phép") from None

        expected_tuple, expected_passed, expected_status = _em_eval_emergence_decision(
            max_em=max_em,
            max_em_thr=max_em_thr,
            max_gap=max_gap,
            max_gap_thr=max_gap_thr,
            collar_h=collar_h,
            min_collar_thr=min_collar_thr,
        )
        if reasons_val != expected_tuple or passed_val is not expected_passed or status_val != expected_status:
            raise CrownBottomError("Trạng thái PASS/FAIL hoặc failure_reasons không khớp ngưỡng đo")

        if type(snap["measurement_label"]) is not str or snap["measurement_label"] != "ESTIMATED":
            raise CrownBottomError("measurement_label phải là 'ESTIMATED'")
        if type(snap["review_status"]) is not str or snap["review_status"] != "draft_ai":
            raise CrownBottomError("review_status phải là 'draft_ai'")
        if snap["requires_doctor_confirmation"] is not True:
            raise CrownBottomError("requires_doctor_confirmation phải là True")


def evaluate_crown_emergence_profile_and_margin_fit(
    crown_v: Any,
    crown_f: Any,
    margin_loop_lps: Any,
    *,
    implant_platform_lps: Any,
    occlusal_axis_lps: Any,
    max_emergence_angle_deg: float,
    max_margin_gap_mm: float,
    min_cervical_collar_height_mm: float,
    emergence_zone_height_mm: float,
    crown_id: Optional[str] = None,
) -> EmergenceProfileQC:
    """Đánh giá QC góc emergence cổ răng và độ khít đường hoàn tất margin 3D bất biến SE(3) 1000 mm.

    Mọi ngưỡng đánh giá là tham số bắt buộc (0 ngưỡng lâm sàng mặc định). Từ chối fail-closed:
    mão kín đảo chiều pháp tuyến, tam giác suy biến, vòng margin tự cắt/gập ngược, margin thấp hơn
    platform (z < 0), bool/uint64/NaN/Inf/10**400/1e200/lớp con số/chuỗi, và PHI/F06 trong crown_id.
    """
    cid = _em_validate_crown_id(crown_id)
    max_em_thr = _em_coerce_real_scalar(max_emergence_angle_deg, "max_emergence_angle_deg", allow_zero=False, allow_negative=False)
    if not (0.0 < max_em_thr < 90.0):
        raise CrownBottomError("max_emergence_angle_deg phải nằm trong khoảng mở (0, 90)")
    max_gap_thr = _em_coerce_real_scalar(max_margin_gap_mm, "max_margin_gap_mm", allow_zero=False, allow_negative=False)
    min_collar_thr = _em_coerce_real_scalar(
        min_cervical_collar_height_mm, "min_cervical_collar_height_mm", allow_zero=True, allow_negative=False
    )
    zone_h = _em_coerce_real_scalar(emergence_zone_height_mm, "emergence_zone_height_mm", allow_zero=False, allow_negative=False)

    platform = _em_coerce_vec3(implant_platform_lps, "implant_platform_lps")
    u_occ = _em_unit_axis(_em_coerce_vec3(occlusal_axis_lps, "occlusal_axis_lps"), "occlusal_axis_lps")

    v_raw = _em_coerce_points_n3(crown_v, "crown_v", min_rows=3)
    f = _em_coerce_faces_m3(crown_f, int(v_raw.shape[0]), "crown_f")
    m_raw = _em_coerce_points_n3(margin_loop_lps, "margin_loop_lps", min_rows=3)

    # Quy tâm về implant_platform_lps ngay lập tức để triệt tiêu dịch chuyển SE(3) 1000 mm
    v_rel = v_raw - platform[None, :]
    m_rel = m_raw - platform[None, :]
    if not np.all(np.isfinite(v_rel)) or not np.all(np.isfinite(m_rel)):
        raise CrownBottomError("Tọa độ quy tâm về platform không hữu hạn")

    # Rút gọn về đúng các đỉnh được tham chiếu bởi crown_f (P2-2: loại bỏ đỉnh mồ côi sau khi đã kiểm tính hữu hạn)
    used_v, inv_f = np.unique(f.ravel(), return_inverse=True)
    v_u = v_rel[used_v]
    f_u = inv_f.reshape(-1, 3).astype(np.int64)

    # Kiểm tra tam giác không suy biến, đa tạp, định hướng nhất quán, thể tích từng thành phần kín & 0 tự cắt (P1-3)
    e1_tri = v_u[f_u[:, 1]] - v_u[f_u[:, 0]]
    e2_tri = v_u[f_u[:, 2]] - v_u[f_u[:, 0]]
    fn_raw = np.cross(e1_tri, e2_tri)
    area2 = np.linalg.norm(fn_raw, axis=1)
    if not np.all(np.isfinite(area2)) or np.any(area2 <= 1e-12):
        raise CrownBottomError("Lưới mão chứa mặt tam giác suy biến diện tích ~0")
    fn_unit = fn_raw / area2[:, None]
    tri_area = 0.5 * area2
    adj_f1, adj_f2, comp_labels, in_closed_comp = _em_check_mesh_topology_and_selfint(v_u, f_u)

    # Xác minh vòng margin 3D khép kín không tự cắt (cả hình chiếu trục nhai lẫn kiểm định 3D)
    validate_closed_margin_loop(m_rel, name="margin_loop_lps")
    e1_p, e2_p = _em_orthonormal_plane_basis(u_occ)
    m_q = m_rel - m_rel.mean(axis=0)
    m_q = m_q - m_q.mean(axis=0)
    uv_occ = np.column_stack((m_q @ e1_p, m_q @ e2_p))
    if _closed_polygon_has_self_intersection_2d(uv_occ):
        raise CrownBottomError("margin_loop_lps tự cắt trên mặt phẳng vuông góc trục nhai")
    area2d = 0.5 * _em_safe_fsum(uv_occ[:, 0] * np.roll(uv_occ[:, 1], -1) - uv_occ[:, 1] * np.roll(uv_occ[:, 0], -1))
    if abs(area2d) <= 1e-12:
        raise CrownBottomError("Hình chiếu margin_loop_lps vuông góc trục nhai suy biến diện tích ~0")

    # 1. Chiều cao cổ răng từ platform z=0 tới điểm thấp nhất của margin_loop_lps
    raw_scale = max(
        1.0,
        float(np.max(np.abs(v_raw))),
        float(np.max(np.abs(m_raw))),
        float(np.max(np.abs(platform))),
    )
    err_len = 64.0 * _EM_F64_EPS * raw_scale
    err_angle = 64.0 * _EM_F64_EPS * max(90.0, raw_scale)

    margin_z = m_rel @ u_occ
    if not np.all(np.isfinite(margin_z)):
        raise CrownBottomError("Cao độ trục của vòng margin không hữu hạn")
    collar_min = float(np.min(margin_z))
    if collar_min < -max(1e-9, err_len):
        raise CrownBottomError("Vòng margin nằm thấp hơn mặt phẳng implant platform (z < 0)")
    cervical_collar_h = 0.0 if collar_min < 0.0 else collar_min

    # 2. Phân loại mặt cameo / hốc intaglio / nắp đáy / nắp mặt nhai TRƯỚC khi đo khe hở margin (G01, G04)
    crown_z = v_u @ u_occ
    if not np.all(np.isfinite(crown_z)):
        raise CrownBottomError("Cao độ trục lưới mão không hữu hạn")
    z_min_crown = float(np.min(crown_z))
    z_max_crown = float(np.max(crown_z))
    dz_min = max(1e-3, 1e-3 * zone_h)
    margin_z_max = float(np.max(margin_z))
    if z_max_crown <= dz_min:
        raise CrownBottomError("Lưới mão không có hình học phía trên mặt phẳng platform")
    if z_min_crown >= max(zone_h, margin_z_max + zone_h) - dz_min:
        raise CrownBottomError("Lưới mão không đi qua vùng emergence profile")

    h_v = v_u - crown_z[:, None] * u_occ[None, :]
    r_v = np.linalg.norm(h_v, axis=1)
    zf = crown_z[f_u]
    rf = r_v[f_u]
    z_lo_f = zf.min(axis=1)
    z_hi_f = zf.max(axis=1)
    r_min_f = rf.min(axis=1)
    pc_f = (v_u[f_u[:, 0]] + v_u[f_u[:, 1]] + v_u[f_u[:, 2]]) / 3.0
    zc_f = pc_f @ u_occ
    hc_f = pc_f - zc_f[:, None] * u_occ[None, :]
    rc_f = np.linalg.norm(hc_f, axis=1)
    valid_dc = rc_f > 1e-9
    dc_f = np.zeros_like(hc_f)
    dc_f[valid_dc] = hc_f[valid_dc] / rc_f[valid_dc, None]

    # Định hướng pháp tuyến nhất quán ra ngoài cho từng thành phần hở (thành phần kín đã đảm bảo hướng ngoài ở G05)
    nr_raw = np.einsum("ij,ij->i", fn_unit, dc_f)
    if not bool(np.all(in_closed_comp)):
        for cid_c in np.unique(comp_labels[~in_closed_comp]):
            cmask = comp_labels == cid_c
            score_out = _em_safe_fsum(tri_area[cmask] * nr_raw[cmask])
            if score_out < 0.0:
                fn_unit[cmask] = -fn_unit[cmask]

    nz_f = fn_unit @ u_occ
    nh_norm_f = np.linalg.norm(np.cross(fn_unit, u_occ), axis=1)
    nr_f = np.einsum("ij,ij->i", fn_unit, dc_f)

    # G01 & P2-1: Xác minh lòng trong intaglio bằng lát cắt ngang 2D liên tục 360° (0 điểm mù góc với mọi khe hẹp,
    # điểm chạm gần nhất hướng vào trong & có vách cameo hướng ra ngoài xa hơn; bắt buộc margin bao kín trục),
    # bảo toàn tuyệt đối mọi vách ngoại biên lõm/rãnh, mão đặc nghiêng/lượn sóng, mão chữ C và mão có khe hẹp < 15°!
    mesh_scale = max(1.0, float(z_max_crown - z_min_crown), float(2.0 * np.max(r_v)))
    n_faces = int(f_u.shape[0])
    inner_cand = valid_dc & (nr_f < -1e-3) & (nz_f >= -0.5)
    inner_mask = np.zeros(n_faces, dtype=bool)
    bvh: Optional[_TriangleBVH_em] = None
    # Kiểm tra vòng đường hoàn tất margin chiếu phẳng vuông góc u_occ có bao quanh trục r=0 không (bất biến SE(3))
    m_x2 = m_rel @ e1_p
    m_y2 = m_rel @ e2_p
    m_r2 = np.hypot(m_x2, m_y2)
    margin_encloses_axis = False
    if bool(np.all(m_r2 > 1e-9)):
        m_x_next = np.roll(m_x2, -1)
        m_y_next = np.roll(m_y2, -1)
        ang_steps = np.arctan2(m_x2 * m_y_next - m_y2 * m_x_next, m_x2 * m_x_next + m_y2 * m_y_next)
        margin_encloses_axis = abs(_em_safe_fsum(ang_steps)) > math.pi

    vx_2d = v_u @ e1_p
    vy_2d = v_u @ e2_p
    if np.any(inner_cand) and margin_encloses_axis:
        fn_nx2 = fn_unit @ e1_p
        fn_ny2 = fn_unit @ e2_p
        z_verts_sorted = np.sort(crown_z)
        z_scallop_ref = min(z_max_crown - max(1e-4, 1e-5 * mesh_scale), margin_z_max + max(1e-3, 1e-4 * mesh_scale))
        ax_hit_lo, ax_hit_hi = _em_precompute_axis_hit_intervals(vx_2d, vy_2d, crown_z, f_u)

        height_index = _EmHeightIndex(z_verts_sorted, z_lo_f, z_hi_f)
        radial_dot = np.einsum("ij,ikj->ik", fn_unit, h_v[f_u])
        simple_slabs: set = set()

        def _slice_at(z: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            level = int(np.searchsorted(z_verts_sorted, z, side="right"))
            ids = height_index.active(level)
            local, p1, p2, n2 = _em_slice_horizontal_plane_2d(
                vx_2d, vy_2d, crown_z, f_u[ids], fn_nx2[ids], fn_ny2[ids], z
            )
            return ids[local], p1, p2, n2

        def _eval_z_slice(
            z_q: float,
        ) -> Tuple[bool, bool, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
            """Return enclosure, proven radial clearance, and any slices needed for exact ray tests."""
            pos = int(np.searchsorted(z_verts_sorted, z_q))
            d_near = math.inf
            if pos < z_verts_sorted.size:
                d_near = min(d_near, abs(float(z_verts_sorted[pos]) - z_q))
            if pos > 0:
                d_near = min(d_near, abs(z_q - float(z_verts_sorted[pos - 1])))
            if d_near >= 1e-8:
                if pos in simple_slabs:
                    return True, True, []
                sl = _slice_at(z_q)
                ids = sl[0]
                enc_res = _em_slice_encloses_origin_bore(sl[1], sl[2], sl[3])
                if enc_res and np.all(in_closed_comp[ids]) and _em_simple_bore_slab(
                    f_u[ids], zf[ids], rf[ids], radial_dot[ids], z_q, sl[1], sl[2]
                ):
                    simple_slabs.add(pos)
                    return True, True, []
                res_slices = [sl]
            else:
                # Tách cao độ an toàn khỏi mặt phẳng đỉnh đồng cao độ (bảo toàn bất biến SE(3) & fail-closed khe hở)
                pos_hi = int(np.searchsorted(z_verts_sorted, z_q + 1e-9, side="right"))
                z_hi_v = float(z_verts_sorted[pos_hi]) if pos_hi < z_verts_sorted.size else z_max_crown
                pos_lo = int(np.searchsorted(z_verts_sorted, z_q - 1e-9, side="left")) - 1
                z_lo_v = float(z_verts_sorted[pos_lo]) if pos_lo >= 0 else z_min_crown
                eps_up = min(1e-5, 0.25 * max(z_hi_v - z_q, 0.0))
                eps_dn = min(1e-5, 0.25 * max(z_q - z_lo_v, 0.0))
                res_slices = []
                enc_flags: List[bool] = []
                if eps_up > 1e-9:
                    sl_u = _slice_at(z_q + eps_up)
                    res_slices.append(sl_u)
                    enc_flags.append(_em_slice_encloses_origin_bore(sl_u[1], sl_u[2], sl_u[3]))
                if eps_dn > 1e-9:
                    sl_d = _slice_at(z_q - eps_dn)
                    res_slices.append(sl_d)
                    enc_flags.append(_em_slice_encloses_origin_bore(sl_d[1], sl_d[2], sl_d[3]))
                if not res_slices:
                    sl_0 = _slice_at(z_q)
                    res_slices.append(sl_0)
                    enc_flags.append(_em_slice_encloses_origin_bore(sl_0[1], sl_0[2], sl_0[3]))
                enc_res = all(enc_flags)
            return enc_res, False, res_slices

        scallop_enc_cached: Optional[bool] = None
        cand_idx = np.flatnonzero(inner_cand)
        # Gom nhóm cao độ zc_f trong 1e-9 để mọi mặt cùng vành chia sẻ đúng 1 cao độ chuẩn (bất biến SE(3))
        z_cand = zc_f[cand_idx]
        ord_zc = np.argsort(z_cand)
        z_rep_for_cand = np.empty(cand_idx.size, dtype=np.float64)
        cl_start = 0
        while cl_start < int(ord_zc.size):
            cl_end = cl_start + 1
            z_anchor = float(z_cand[ord_zc[cl_start]])
            while cl_end < int(ord_zc.size) and float(z_cand[ord_zc[cl_end]]) - z_anchor <= 1e-9:
                cl_end += 1
            z_mean = float(np.mean(z_cand[ord_zc[cl_start:cl_end]]))
            z_rep_for_cand[ord_zc[cl_start:cl_end]] = z_mean
            cl_start = cl_end

        dc_x2 = dc_f[cand_idx] @ e1_p
        dc_y2 = dc_f[cand_idx] @ e2_p

        # Sorted queries share one slice per height. Keep only the current
        # geometry, even when every inner face has a distinct centroid height.
        last_z = -math.inf
        for loc_k in ord_zc.tolist():
            fi_c = int(cand_idx[loc_k])
            z_cur = float(z_rep_for_cand[loc_k])
            if z_cur != last_z:
                last_z = z_cur
                slice_enclosed, radial_clear, cur_slices = _eval_z_slice(z_cur)
            if slice_enclosed and radial_clear:
                # Both 360 degree coverage and radial clearance are proven.
                inner_mask[fi_c] = True
                continue
            axis_enclosed = slice_enclosed
            if (
                not axis_enclosed
                and float(zc_f[fi_c]) <= margin_z_max + 1e-4
                and z_scallop_ref > float(zc_f[fi_c])
            ):
                if scallop_enc_cached is None:
                    scallop_enc_cached, _, _ = _eval_z_slice(float(z_scallop_ref))
                if scallop_enc_cached:
                    z_a = float(zc_f[fi_c])
                    z_b = float(z_scallop_ref)
                    dz_ax = z_b - z_a
                    if dz_ax > 1e-9 and ax_hit_lo.size > 0:
                        dz_eps = 1e-7 * dz_ax
                        ax_clear = not bool(np.any((ax_hit_hi > z_a + dz_eps) & (ax_hit_lo < z_b - dz_eps)))
                    else:
                        ax_clear = True
                    if ax_clear:
                        axis_enclosed = True
            if not axis_enclosed:
                continue

            r_cur = float(rc_f[fi_c])
            eps_r = min(1e-4, 0.05 * r_cur)
            dx_c = float(dc_x2[loc_k])
            dy_c = float(dc_y2[loc_k])
            if len(cur_slices) == 1:
                sl_use = cur_slices[0]
                radial_ok = _em_slice_check_radial_inner_face(
                    fi_c, r_cur, eps_r, dx_c, dy_c, sl_use[0], sl_use[1], sl_use[2], sl_use[3]
                )
            else:
                picked_sl = None
                for sl_cand in cur_slices:
                    if np.any(sl_cand[0] == fi_c):
                        picked_sl = sl_cand
                        break
                if picked_sl is not None:
                    radial_ok = _em_slice_check_radial_inner_face(
                        fi_c, r_cur, eps_r, dx_c, dy_c, picked_sl[0], picked_sl[1], picked_sl[2], picked_sl[3]
                    )
                else:
                    if bvh is None:
                        bvh = _TriangleBVH_em(v_u, f_u)
                    p_c = pc_f[fi_c]
                    d_c = dc_f[fi_c]
                    p_in = p_c - eps_r * d_c
                    p_axis = float(zc_f[fi_c]) * u_occ
                    in_dir = p_axis - p_in
                    radial_ok = True
                    if float(np.linalg.norm(in_dir)) > 1e-9:
                        hit_ids_in, hit_t_in = bvh.intersections(p_in, in_dir, mode="segment")
                        if np.any((hit_ids_in != fi_c) & (hit_t_in > 1e-7) & (hit_t_in < 1.0 - 1e-7)):
                            radial_ok = False
                    if radial_ok:
                        p_out = p_c + eps_r * d_c
                        hit_ids_out, hit_t_out = bvh.intersections(p_out, d_c, mode="ray")
                        valid_out = (hit_ids_out != fi_c) & (hit_t_out > 1e-7)
                        if not np.any(valid_out) or not np.any((fn_unit[hit_ids_out[valid_out]] @ d_c) > 1e-3):
                            radial_ok = False
            if radial_ok:
                inner_mask[fi_c] = True

    # Trần hốc intaglio chỉ lan truyền từ biên TRÊN của inner_mask đã xác minh (không bao giờ ăn xuống viền đáy
    # bờ dao knife-edge), phải kín trên (trúng mái), thông tới trục bên dưới và có vách bore + cameo bao ngoài.
    intaglio_roof_mask = np.zeros(n_faces, dtype=bool)
    if np.any(inner_mask) and adj_f1.size:
        adj_to_inner_top = np.zeros(n_faces, dtype=bool)
        for u_e, w_e in zip(adj_f1.tolist(), adj_f2.tolist()):
            if bool(inner_mask[u_e]) == bool(inner_mask[w_e]):
                continue
            fi_in, fi_out = (u_e, w_e) if inner_mask[u_e] else (w_e, u_e)
            row_in_e = f_u[fi_in]
            row_out_set = {int(f_u[fi_out, 0]), int(f_u[fi_out, 1]), int(f_u[fi_out, 2])}
            shared_z: List[float] = []
            opp_z: Optional[float] = None
            for vid_e in row_in_e.tolist():
                if vid_e in row_out_set:
                    shared_z.append(float(crown_z[vid_e]))
                else:
                    opp_z = float(crown_z[vid_e])
            if len(shared_z) == 2 and opp_z is not None and opp_z < 0.5 * (shared_z[0] + shared_z[1]) - 1e-6:
                adj_to_inner_top[fi_out] = True

        roof_cand = (~inner_mask) & (nr_f <= 1e-3) & (nz_f < -1e-3)
        roof_seeds = roof_cand & adj_to_inner_top
        if np.any(roof_seeds):
            # Chỉ kiểm BVH trên thành phần liên thông của roof_cand chạm roof_seeds
            rc_adj: List[List[int]] = [[] for _ in range(n_faces)]
            for u_e, w_e in zip(adj_f1.tolist(), adj_f2.tolist()):
                if roof_cand[u_e] and roof_cand[w_e]:
                    rc_adj[u_e].append(w_e)
                    rc_adj[w_e].append(u_e)
            roof_reach = roof_seeds.copy()
            rc_stk = np.flatnonzero(roof_reach).tolist()
            while rc_stk:
                cur_rc = rc_stk.pop()
                for nb_rc in rc_adj[cur_rc]:
                    if not roof_reach[nb_rc]:
                        roof_reach[nb_rc] = True
                        rc_stk.append(nb_rc)

            if bvh is None:
                bvh = _TriangleBVH_em(v_u, f_u)
            eps_z = min(1e-4, 1e-5 * mesh_scale)
            roof_verified = np.zeros(n_faces, dtype=bool)
            for fi_r in np.flatnonzero(roof_reach).tolist():
                p_r = pc_f[fi_r]
                p_below = p_r - eps_z * u_occ
                p_axis_b = (float(zc_f[fi_r]) - eps_z) * u_occ
                in_dir_r = p_axis_b - p_below
                if float(np.linalg.norm(in_dir_r)) > 1e-9:
                    h_in, t_in = bvh.intersections(p_below, in_dir_r, mode="segment")
                    if np.any((h_in != fi_r) & (t_in > 1e-7) & (t_in < 1.0 - 1e-7)):
                        continue
                h_up, t_up = bvh.intersections(p_r + eps_z * u_occ, u_occ, mode="ray")
                if not np.any((h_up != fi_r) & (t_up > 1e-7)):
                    continue
                if valid_dc[fi_r]:
                    d_r = dc_f[fi_r]
                    h_out, t_out = bvh.intersections(p_below, d_r, mode="ray")
                    valid_ho = t_out > 1e-7
                    if not np.any(valid_ho):
                        continue
                    ho_ids = h_out[valid_ho]
                    ho_t = t_out[valid_ho]
                    ho_dots = fn_unit[ho_ids] @ d_r
                    near_ho = int(np.argmin(ho_t))
                    t_near_ho = float(ho_t[near_ho])
                    if float(ho_dots[near_ho]) >= -1e-3:
                        continue
                    if not np.any((ho_t > t_near_ho + 1e-5) & (ho_dots > 1e-3)):
                        continue
                roof_verified[fi_r] = True

            v_seeds = roof_seeds & roof_verified
            if np.any(v_seeds):
                intaglio_roof_mask = v_seeds.copy()
                r_stack = np.flatnonzero(intaglio_roof_mask).tolist()
                while r_stack:
                    cur = r_stack.pop()
                    for nb in rc_adj[cur]:
                        if roof_verified[nb] and not intaglio_roof_mask[nb]:
                            intaglio_roof_mask[nb] = True
                            r_stack.append(nb)

    inner_v_mask = np.zeros(v_u.shape[0], dtype=bool)
    if np.any(inner_mask):
        inner_v_mask[f_u[inner_mask]] = True
    f_in_v = inner_v_mask[f_u]
    has_in_and_out_v = np.any(f_in_v, axis=1) & np.any(~f_in_v, axis=1)

    flat_bottom_cap = (
        (~inner_mask)
        & (~intaglio_roof_mask)
        & (nz_f < -0.95)
        & (z_hi_f <= z_min_crown + 1e-5)
    )
    axis_bottom_fan = (
        (~inner_mask)
        & (~intaglio_roof_mask)
        & (nz_f < -0.5)
        & np.any((rf <= 1e-4) & (zf <= z_min_crown + 1e-4), axis=1)
        & (z_hi_f <= margin_z_max + 1e-4)
    )
    # P1-1: Loại vòng đáy ngang/lượn sóng nhiều vành (kể cả lưới lệch pha / chia lại) nối bore trong ra vách ngoài
    # bằng tiêu chí phẳng kinh tuyến tại phương vị trung gian (nz_mid < -0.90, nr_mid <= 0.015), độ võng dây cung
    # theo độ cong thực viền bore (bằng 0 trên viền phẳng/thẳng hàng nên giữ trọn vẹn bờ dao knife-edge 80-89.5°),
    # và lan truyền BFS qua các vành đáy liền kề dừng tại mép vách cameo ngoài.
    intaglio_bottom_annulus = np.zeros(n_faces, dtype=bool)
    ann_pool = (~inner_mask) & (~intaglio_roof_mask) & (nz_f < -0.5) & np.any(~f_in_v, axis=1)
    if np.any(ann_pool & has_in_and_out_v):
        valid_dv = r_v > 1e-9
        d_v = np.zeros_like(h_v)
        d_v[valid_dv] = h_v[valid_dv] / r_v[valid_dv, None]

        ann_support = _em_annulus_support_faces(
            v_u, f_u, fn_unit, ann_pool, adj_f1, adj_f2, mesh_scale, area2, err_len
        )
        pool_idx = np.flatnonzero(ann_pool)
        f_pool = ann_support[pool_idx]
        all_vdv = np.all(valid_dv[f_pool], axis=1)
        pool_idx = pool_idx[all_vdv]
        f_pool = f_pool[all_vdv]

        ann_flat = np.zeros(n_faces, dtype=bool)
        if pool_idx.size > 0:
            d0 = d_v[f_pool[:, 0]]
            d1 = d_v[f_pool[:, 1]]
            d2 = d_v[f_pool[:, 2]]
            s01 = np.cross(d0, d1) @ u_occ
            s12 = np.cross(d1, d2) @ u_occ
            s20 = np.cross(d2, d0) @ u_occ
            mid_score = np.column_stack((s20 * s01, s01 * s12, s12 * s20))
            mid_col = np.argmax(mid_score, axis=1)
            d_mid = np.where(
                (mid_col == 0)[:, None],
                d0,
                np.where((mid_col == 1)[:, None], d1, d2),
            )
            nr_mid = np.einsum("ij,ij->i", fn_unit[pool_idx], d_mid)
            nz_mid = nz_f[pool_idx]
            nm_len = np.hypot(nr_mid, nz_mid)
            safe_nm = np.maximum(nm_len, 1e-15)
            flat_ok = (nm_len > 1e-12) & ((nz_mid / safe_nm) < -0.90) & ((nr_mid / safe_nm) <= 0.015)
            ann_flat[pool_idx[flat_ok]] = True

        flat_seeds = ann_flat & has_in_and_out_v
        if np.any(flat_seeds):
            # Tìm các mặt phẳng kinh tuyến kết nối tới hạt đáy bore (hỗ trợ vòng đáy 1..K vành chia lại)
            ann_adj: List[List[int]] = [[] for _ in range(n_faces)]
            if adj_f1.size:
                for u_e, w_e in zip(adj_f1.tolist(), adj_f2.tolist()):
                    if ann_flat[u_e] and ann_flat[w_e]:
                        ann_adj[u_e].append(w_e)
                        ann_adj[w_e].append(u_e)
            reach_mask = flat_seeds.copy()
            r_stk = np.flatnonzero(reach_mask).tolist()
            while r_stk:
                cur_f = r_stk.pop()
                for nb_f in ann_adj[cur_f]:
                    if not reach_mask[nb_f]:
                        reach_mask[nb_f] = True
                        r_stk.append(nb_f)

            in_va, in_vb, in_vopp = _em_extract_boundary_edges_with_opp_idx(f_u[inner_mask])
            in_ea = np.empty((0, 3), dtype=np.float64)
            in_eb = np.empty((0, 3), dtype=np.float64)
            in_edge_sag = np.empty(0, dtype=np.float64)
            if in_va.size > 0:
                in_evec = v_u[in_vb] - v_u[in_va]
                in_oppv = v_u[in_vopp] - v_u[in_va]
                in_el2 = np.einsum("ij,ij->i", in_evec, in_evec)
                safe_in_el2 = np.maximum(in_el2, 1e-30)
                in_alt = in_oppv - (np.einsum("ij,ij->i", in_oppv, in_evec) / safe_in_el2)[:, None] * in_evec
                in_alt_len = np.linalg.norm(in_alt, axis=1)
                in_low_keep = (in_el2 > 1e-24) & (in_alt_len > 1e-15) & ((in_alt @ u_occ) > 1e-3 * in_alt_len)
                in_va = in_va[in_low_keep]
                in_vb = in_vb[in_low_keep]
                if in_va.size > 0:
                    in_va, in_vb = _em_collapse_collinear_rim_edges(
                        v_u, in_va, in_vb, max(1e-10 * mesh_scale, 4.0 * err_len)
                    )
                if in_va.size > 0:
                    in_ea = v_u[in_va]
                    in_eb = v_u[in_vb]
                    rim_nbrs: Dict[int, List[int]] = {}
                    for a_id, b_id in zip(in_va.tolist(), in_vb.tolist()):
                        rim_nbrs.setdefault(a_id, []).append(b_id)
                        rim_nbrs.setdefault(b_id, []).append(a_id)
                    v_kdown: Dict[int, float] = {}
                    for vid_r, nbrs_r in rim_nbrs.items():
                        if len(nbrs_r) == 2 and nbrs_r[0] != nbrs_r[1]:
                            u1, u2 = nbrs_r[0], nbrs_r[1]
                            dh1 = h_v[vid_r] - h_v[u1]
                            dh2 = h_v[u2] - h_v[vid_r]
                            l1 = math.hypot(float(dh1[0]), float(dh1[1]), float(dh1[2]))
                            l2 = math.hypot(float(dh2[0]), float(dh2[1]), float(dh2[2]))
                            if l1 > 1e-9 and l2 > 1e-9:
                                m1 = (float(crown_z[vid_r]) - float(crown_z[u1])) / l1
                                m2 = (float(crown_z[u2]) - float(crown_z[vid_r])) / l2
                                k_down = 2.0 * (m1 - m2) / (l1 + l2)
                                if k_down > 0.0:
                                    v_kdown[vid_r] = k_down
                    in_edge_dh = h_v[in_vb] - h_v[in_va]
                    in_edge_len2 = np.einsum("ij,ij->i", in_edge_dh, in_edge_dh)
                    in_edge_sag = np.array(
                        [
                            0.125
                            * float(in_edge_len2[k_e])
                            * max(v_kdown.get(int(a_id), 0.0), v_kdown.get(int(b_id), 0.0))
                            for k_e, (a_id, b_id) in enumerate(zip(in_va.tolist(), in_vb.tolist()))
                        ],
                        dtype=np.float64,
                    )

            reach_idx = np.flatnonzero(reach_mask)
            support_v = np.unique(ann_support[reach_idx])
            out_v_unique = support_v[~inner_v_mask[support_v]]
            out_v_unique = out_v_unique[valid_dv[out_v_unique]]
            out_rim_map: Dict[int, Tuple[float, float, bool, float]] = {}
            if out_v_unique.size > 0 and in_ea.shape[0] > 0:
                r_ir, z_ir, hit_ir, j_ir, s_ir = _em_ray_3d_segments_profile(
                    d_v[out_v_unique], in_ea, in_eb, u_occ, pick="min_z", return_hit_seg=True
                )
                for k_u, vid_u in enumerate(out_v_unique.tolist()):
                    if bool(hit_ir[k_u]):
                        j_hit = int(j_ir[k_u])
                        s_hit = float(s_ir[k_u])
                        sag_u = 4.0 * s_hit * (1.0 - s_hit) * float(in_edge_sag[j_hit]) if j_hit >= 0 else 0.0
                        out_rim_map[int(vid_u)] = (float(r_ir[k_u]), float(z_ir[k_u]), True, sag_u)
                    else:
                        out_rim_map[int(vid_u)] = (0.0, 0.0, False, 0.0)

            ann_face_ok = np.zeros(n_faces, dtype=bool)
            for fi_a in reach_idx.tolist():
                row_v = ann_support[fi_a]
                row_in = inner_v_mask[row_v]
                in_vs = row_v[row_in].tolist()
                out_vs = row_v[~row_in].tolist()
                z_in_max_local = max(float(crown_z[vi_k]) for vi_k in in_vs) if in_vs else -math.inf
                r_in_min_local = min(float(r_v[vi_k]) for vi_k in in_vs) if in_vs else math.inf
                outer_ok = True
                for vo_k in out_vs:
                    r_ref, z_ref, hit_ref, sag_u = out_rim_map.get(int(vo_k), (0.0, 0.0, False, 0.0))
                    r_vo = float(r_v[vo_k])
                    z_vo = float(crown_z[vo_k])
                    if hit_ref:
                        dr_pos = r_vo - r_ref
                        if dr_pos <= 1e-5:
                            outer_ok = False
                            break
                        tol_z = min(0.015 * dr_pos, 1.5 * sag_u) + 1e-4
                        if z_vo > z_ref + tol_z:
                            outer_ok = False
                            break
                    elif in_vs:
                        if r_vo <= r_in_min_local + 1e-5 or z_vo > z_in_max_local + 1e-4:
                            outer_ok = False
                            break
                    else:
                        outer_ok = False
                        break
                if outer_ok:
                    ann_face_ok[fi_a] = True

            ann_verified_seeds = ann_face_ok & has_in_and_out_v
            if np.any(ann_verified_seeds):
                intaglio_bottom_annulus = ann_verified_seeds.copy()
                a_stk = np.flatnonzero(intaglio_bottom_annulus).tolist()
                while a_stk:
                    cur_a = a_stk.pop()
                    for nb_a in ann_adj[cur_a]:
                        if ann_face_ok[nb_a] and not intaglio_bottom_annulus[nb_a]:
                            intaglio_bottom_annulus[nb_a] = True
                            a_stk.append(nb_a)
    bottom_cap_mask = flat_bottom_cap | axis_bottom_fan | intaglio_bottom_annulus
    top_cap_mask = (nz_f > 0.95) & (z_lo_f >= z_max_crown - 1e-5)
    cameo_mask = (~inner_mask) & (~intaglio_roof_mask) & (~bottom_cap_mask) & (~top_cap_mask)
    if not np.any(cameo_mask):
        raise CrownBottomError("Không tìm thấy mặt vách ngoài (cameo) hợp lệ trong lưới mão")

    f_cameo = f_u[cameo_mask]

    # 3. G03 & G04: Khe hở thích nghi margin 3D liên tục (1-Lipschitz bisection + RMS tích phân độ dài cung)
    # đo chặt chẽ trên vách ngoài cameo (loại trừ nắp đáy phẳng, nắp nhai và lòng intaglio)
    max_gap, rms_gap, n_margin_samples = _em_continuous_margin_gap(v_u, f_cameo, m_rel, max_gap_thr)

    # 4. G02: Đường viền cổ răng cameo cắt tuyến tính trên z = 0 + đối chiếu nhánh liên thông trên mặt cắt đa nhánh
    m_h_all = m_rel - margin_z[:, None] * u_occ[None, :]
    r_m_min_global = float(np.min(np.linalg.norm(m_h_all, axis=1)))
    cameo_f_above0 = f_u[cameo_mask & (z_hi_f > 1e-6)]
    rim_a, rim_b = _em_extract_cervical_rim_above_z0(
        v_u, cameo_f_above0, u_occ, z_max_exclude=z_max_crown
    )
    # Dựng chỉ mục 360 cung phương vị (1°/ô, bảo toàn 100% mọi mặt giao nửa mặt phẳng Pi(d_hat)) cho lát cắt đa nhánh nhanh
    n_az_bins = 360
    v_th = np.arctan2(vy_2d, vx_2d)
    az_bins: List[List[int]] = [[] for _ in range(n_az_bins)]
    az_wide: List[int] = []
    f_r_all = r_v[f_cameo]
    f_th_all = v_th[f_cameo]
    bin_scale = float(n_az_bins) / (2.0 * math.pi)
    for loc_fi in range(int(f_cameo.shape[0])):
        r0, r1, r2 = float(f_r_all[loc_fi, 0]), float(f_r_all[loc_fi, 1]), float(f_r_all[loc_fi, 2])
        if min(r0, r1, r2) <= 1e-5:
            az_wide.append(loc_fi)
            continue
        t0 = float(f_th_all[loc_fi, 0])
        t1 = float(f_th_all[loc_fi, 1])
        t2 = float(f_th_all[loc_fi, 2])
        d1 = (t1 - t0 + math.pi) % (2.0 * math.pi) - math.pi
        d2 = (t2 - t0 + math.pi) % (2.0 * math.pi) - math.pi
        t_lo = t0 + min(0.0, d1, d2)
        t_hi = t0 + max(0.0, d1, d2)
        if (t_hi - t_lo) >= 0.49 * math.pi:
            az_wide.append(loc_fi)
            continue
        b0 = int(math.floor((t_lo - 1e-3 + math.pi) * bin_scale))
        b1 = int(math.floor((t_hi + 1e-3 + math.pi) * bin_scale))
        for b in range(b0, b1 + 1):
            az_bins[b % n_az_bins].append(loc_fi)
    az_bin_arrs = [
        f_cameo[np.asarray(az_bins[b] + az_wide, dtype=np.int64)]
        if (az_bins[b] or az_wide)
        else np.empty((0, 3), dtype=np.int64)
        for b in range(n_az_bins)
    ]

    plane_eps = max(1e-11, 1e-11 * mesh_scale)
    branch_tol = max(1e-4, 1e-4 * mesh_scale)
    slice_buckets: Dict[int, List[Tuple[np.ndarray, np.ndarray, List[List[int]], np.ndarray]]] = {}

    def _get_cached_slice(d_hat: np.ndarray) -> Tuple[np.ndarray, List[List[int]], np.ndarray]:
        ang = math.atan2(float(d_hat @ e2_p), float(d_hat @ e1_p))
        bkey = int(round(ang * 1e6))
        for bk in (bkey - 1, bkey, bkey + 1):
            for c_d, c_segs, c_comps, c_scomp in slice_buckets.get(bk, ()):
                if float(np.dot(c_d, d_hat)) >= 1.0 - 1e-12:
                    return c_segs, c_comps, c_scomp
        az_b = int(math.floor((ang + math.pi) * bin_scale)) % n_az_bins
        segs = _em_slice_cameo_halfplane(v_u, az_bin_arrs[az_b], u_occ, d_hat, plane_eps)
        comps, scomp = _em_group_2d_segments(segs, tol=1e-5)
        slice_buckets.setdefault(bkey, []).append((d_hat.copy(), segs, comps, scomp))
        return segs, comps, scomp

    def _lookup_cervical_base_pts(pts_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        nq = int(pts_q.shape[0])
        if nq == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        qz = pts_q @ u_occ
        qh = pts_q - qz[:, None] * u_occ[None, :]
        qr = np.linalg.norm(qh, axis=1)
        valid_q = qr > 1e-9
        rb_out = np.full(nq, r_m_min_global, dtype=np.float64)
        zb_out = np.full(nq, max(collar_min, 0.0), dtype=np.float64)
        if not np.any(valid_q):
            return rb_out, zb_out

        v_idx = np.flatnonzero(valid_q)
        dirs_q = qh[v_idx] / qr[v_idx, None]
        if rim_a.shape[0] > 0:
            rb_h, zb_h, hit_h, multi_h = _em_ray_3d_segments_profile(
                dirs_q, rim_a, rim_b, u_occ, pick="min_z", detect_multi=True
            )
        else:
            rb_h = np.zeros(v_idx.size, dtype=np.float64)
            zb_h = np.zeros(v_idx.size, dtype=np.float64)
            hit_h = np.zeros(v_idx.size, dtype=bool)
            multi_h = np.zeros(v_idx.size, dtype=bool)

        miss_h = ~hit_h
        if np.any(miss_h):
            rm_fb, zm_fb = _em_ray_margin_profile_with_fallback(dirs_q[miss_h], m_rel, u_occ)
            rb_h[miss_h] = rm_fb
            zb_h[miss_h] = zm_fb

        if np.any(multi_h):
            for loc_i in np.flatnonzero(multi_h).tolist():
                gi = int(v_idx[loc_i])
                d_hat = dirs_q[loc_i]
                segs_s, comps_s, scomp_s = _get_cached_slice(d_hat)
                if (
                    segs_s.shape[0] > 0
                    and float(np.min(_em_pt_seg_dist_2d(float(qr[gi]), float(qz[gi]), segs_s))) <= branch_tol
                ):
                    r_res, z_res = _em_resolve_branch_base_for_point(
                        float(qr[gi]), float(qz[gi]), segs_s, comps_s, scomp_s, branch_tol
                    )
                else:
                    # Đỉnh tiếp tuyến (silhouette/tip) chỉ chạm mặt phẳng Pi(d_hat) tại 1 điểm: dò hai phía ±1e-5 rad
                    n_p = np.cross(u_occ, d_hat)
                    n_len = math.hypot(float(n_p[0]), float(n_p[1]), float(n_p[2]))
                    if n_len <= 1e-12:
                        raise CrownBottomError("Không dựng được pháp tuyến mặt cắt phương vị đa nhánh")
                    n_p = n_p / n_len
                    cand_res: List[Tuple[float, float]] = []
                    p_gi = pts_q[gi]
                    for sgn in (1.0, -1.0):
                        d_p = d_hat + sgn * 1e-5 * n_p
                        d_p = d_p / math.hypot(float(d_p[0]), float(d_p[1]), float(d_p[2]))
                        rq_p = float(p_gi @ d_p)
                        segs_p, comps_p, scomp_p = _get_cached_slice(d_p)
                        if (
                            segs_p.shape[0] > 0
                            and float(np.min(_em_pt_seg_dist_2d(rq_p, float(qz[gi]), segs_p))) <= branch_tol
                        ):
                            cand_res.append(
                                _em_resolve_branch_base_for_point(
                                    rq_p, float(qz[gi]), segs_p, comps_p, scomp_p, branch_tol
                                )
                            )
                    if not cand_res:
                        raise CrownBottomError("Không khớp được điểm vách ngoài với nhánh mặt cắt phương vị đa nhánh")
                    if len(cand_res) == 2:
                        if abs(cand_res[0][0] - cand_res[1][0]) > 1e-3 or abs(cand_res[0][1] - cand_res[1][1]) > 1e-3:
                            raise CrownBottomError("Điểm tiếp tuyến đa nhánh có hai nhánh cổ răng xung đột")
                        r_res = 0.5 * (cand_res[0][0] + cand_res[1][0])
                        z_res = 0.5 * (cand_res[0][1] + cand_res[1][1])
                    else:
                        r_res, z_res = cand_res[0]
                rb_h[loc_i] = r_res
                zb_h[loc_i] = z_res

        rb_out[v_idx] = rb_h
        zb_out[v_idx] = np.maximum(zb_h, 0.0)
        return rb_out, zb_out

    # 5. G07: Cắt tam giác cameo chính xác theo cao độ cục bộ h = z - z_base(v) trong [0, zone_h] & trọng số theo diện tích cắt thực
    cameo_idx = np.flatnonzero(cameo_mask)
    if float(np.min(z_lo_f[cameo_idx])) >= max(zone_h, margin_z_max + zone_h) - dz_min:
        raise CrownBottomError("Vách ngoài mão không đi qua vùng emergence profile")

    cameo_vids, cameo_f_local = np.unique(f_cameo.ravel(), return_inverse=True)
    cameo_f_local = cameo_f_local.reshape(-1, 3)
    _, zb_cv = _lookup_cervical_base_pts(v_u[cameo_vids])
    hv_cv = crown_z[cameo_vids] - zb_cv

    hf_c = hv_cv[cameo_f_local]  # (K, 3)
    h_lo_c = hf_c.min(axis=1)
    h_hi_c = hf_c.max(axis=1)
    zlo_c = z_lo_f[cameo_idx]
    zhi_c = z_hi_f[cameo_idx]
    is_horiz_c = ((zhi_c - zlo_c) <= 1e-6) & ((h_hi_c - h_lo_c) <= 1e-6)
    h_mid_c = hf_c.mean(axis=1)

    clipped_areas = np.zeros(cameo_idx.size, dtype=np.float64)
    active_c = np.zeros(cameo_idx.size, dtype=bool)
    secant_pts_parts: List[np.ndarray] = []

    # (i) Gờ ngang: hoạt động nếu nằm trong (1e-6, zone_h + 1e-6]
    horiz_act = is_horiz_c & (h_mid_c >= 1e-6) & (h_mid_c <= zone_h + 1e-6)
    if np.any(horiz_act):
        active_c[horiz_act] = True
        clipped_areas[horiz_act] = tri_area[cameo_idx[horiz_act]]

    # (ii) Tam giác nghiêng/đứng nằm trọn trong [0, zone_h]
    full_in = (~is_horiz_c) & (h_lo_c >= -1e-12) & (h_hi_c <= zone_h + 1e-12)
    if np.any(full_in):
        active_c[full_in] = True
        clipped_areas[full_in] = tri_area[cameo_idx[full_in]]
        fi_vids = np.unique(f_cameo[full_in].ravel())
        if fi_vids.size:
            secant_pts_parts.append(v_u[fi_vids])

    # (iii) Tam giác vắt qua h = 0 hoặc h = zone_h: cắt đa giác 3D Sutherland-Hodgman & tính diện tích cắt thực
    straddle_c = (~is_horiz_c) & (~full_in) & (h_hi_c > 1e-12) & (h_lo_c < zone_h - 1e-12)
    clipped_verts_list: List[np.ndarray] = []
    if np.any(straddle_c):
        for loc_k in np.flatnonzero(straddle_c).tolist():
            f_row = f_cameo[loc_k]
            pts_t = [v_u[int(f_row[0])], v_u[int(f_row[1])], v_u[int(f_row[2])]]
            vals_t = [float(hf_c[loc_k, 0]), float(hf_c[loc_k, 1]), float(hf_c[loc_k, 2])]
            pts_t, vals_t = _em_clip_poly_scalar(pts_t, vals_t, 0.0, keep_ge=True)
            if len(pts_t) < 3:
                continue
            pts_t, vals_t = _em_clip_poly_scalar(pts_t, vals_t, zone_h, keep_ge=False)
            if len(pts_t) < 3:
                continue
            p_base = pts_t[0]
            area_poly = 0.0
            for pk in range(1, len(pts_t) - 1):
                cr = np.cross(pts_t[pk] - p_base, pts_t[pk + 1] - p_base)
                area_poly += 0.5 * math.hypot(float(cr[0]), float(cr[1]), float(cr[2]))
            a_tol = max(1e-12, 1e-9 * float(tri_area[cameo_idx[loc_k]]))
            if area_poly > a_tol:
                active_c[loc_k] = True
                clipped_areas[loc_k] = area_poly
                clipped_verts_list.extend(pts_t)

    if not np.any(active_c):
        raise CrownBottomError("Không có mặt vách ngoài (cameo) trong vùng emergence profile")

    act_faces = cameo_idx[active_c]
    face_w = clipped_areas[active_c]
    total_w = _em_safe_fsum(face_w)
    if total_w <= 1e-12:
        raise CrownBottomError("Diện tích vách ngoài cameo trong vùng emergence suy biến ~0")

    # (A) Góc dốc / bậc thềm cục bộ trên từng mặt cameo hoạt động (kể cả vách lõm/reentrant & gờ ngang 90°)
    act_nz = nz_f[act_faces]
    act_nh = nh_norm_f[act_faces]
    theta_face = np.where(act_nz < 0.0, np.degrees(np.arctan2(-act_nz, act_nh)), 0.0)
    if not np.all(np.isfinite(theta_face)):
        raise CrownBottomError("Góc dốc vách ngoài cameo không hữu hạn")

    mean_angle = _em_safe_fsum(face_w * theta_face) / total_w
    max_angle = float(np.max(theta_face))
    n_em_samples = int(act_faces.size)

    # (B) Góc cát tuyến theo phương vị trên đỉnh hoạt động & đỉnh đa giác đã cắt (khớp nhánh G02)
    if np.any(horiz_act):
        hz_vids = np.unique(f_cameo[horiz_act].ravel())
        if hz_vids.size:
            secant_pts_parts.append(v_u[hz_vids])
    if clipped_verts_list:
        secant_pts_parts.append(np.asarray(clipped_verts_list, dtype=np.float64))

    if secant_pts_parts:
        sample_pts = np.vstack(secant_pts_parts)
        sp_z = sample_pts @ u_occ
        sp_h = sample_pts - sp_z[:, None] * u_occ[None, :]
        sp_r = np.linalg.norm(sp_h, axis=1)
        valid_sp = sp_r > 1e-9
        if np.any(valid_sp):
            pts_v = sample_pts[valid_sp]
            sp_z_v = sp_z[valid_sp]
            sp_r_v = sp_r[valid_sp]
            rb_sp, zb_sp = _lookup_cervical_base_pts(pts_v)
            dz_sp = sp_z_v - zb_sp
            keep_sp = (dz_sp >= dz_min) & (dz_sp <= zone_h + 1e-6)
            if np.any(keep_sp):
                dr_sp = np.maximum(sp_r_v[keep_sp] - rb_sp[keep_sp], 0.0)
                ang_sp = np.degrees(np.arctan2(dr_sp, dz_sp[keep_sp]))
                if not np.all(np.isfinite(ang_sp)):
                    raise CrownBottomError("Góc cát tuyến emergence không hữu hạn")
                sec_max = float(np.max(ang_sp))
                if sec_max > max_angle:
                    max_angle = sec_max
                n_em_samples += int(ang_sp.size)

    if n_em_samples < 3:
        raise CrownBottomError("Không đủ mẫu hình học trong vùng emergence để đo góc")
    if not (math.isfinite(max_angle) and math.isfinite(mean_angle)):
        raise CrownBottomError("Kết quả góc emergence không hữu hạn")
    if mean_angle > max_angle and mean_angle <= max_angle + 1e-12:
        mean_angle = max_angle
    max_angle = min(90.0, max(0.0, max_angle))
    mean_angle = min(max_angle, max(0.0, mean_angle))

    # G08: Quyết định ngưỡng dùng chung có biên sai số tiến từ thang tọa độ gốc
    reasons_tuple, passed, status_str = _em_eval_emergence_decision(
        max_em=max_angle,
        max_em_thr=max_em_thr,
        max_gap=max_gap,
        max_gap_thr=max_gap_thr,
        collar_h=cervical_collar_h,
        min_collar_thr=min_collar_thr,
        err_em=err_angle,
        err_gap=err_len,
        err_collar=err_len,
    )

    return EmergenceProfileQC(
        crown_id=cid,
        max_emergence_angle_deg_measured=float(max_angle),
        mean_emergence_angle_deg_measured=float(mean_angle),
        max_emergence_angle_deg_threshold=float(max_em_thr),
        max_margin_gap_mm_measured=float(max_gap),
        rms_margin_gap_mm_measured=float(rms_gap),
        max_margin_gap_mm_threshold=float(max_gap_thr),
        cervical_collar_height_mm_measured=float(cervical_collar_h),
        min_cervical_collar_height_mm_threshold=float(min_collar_thr),
        emergence_zone_height_mm=float(zone_h),
        n_margin_samples=int(n_margin_samples),
        n_emergence_samples=int(n_em_samples),
        status=status_str,
        passed=bool(passed),
        failure_reasons=reasons_tuple,
        measurement_label="ESTIMATED",
        review_status="draft_ai",
        requires_doctor_confirmation=True,
    )


__all__.extend(
    [
        "EmergenceProfileQC",
        "evaluate_crown_emergence_profile_and_margin_fit",
    ]
)
