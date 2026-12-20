"""K18 - thân (vỏ) máng hướng dẫn phẫu thuật từ mesh răng/niêm mạc: SDF lưới + iso-surface (opt-in).

NGHIÊN CỨU, KHÔNG DÙNG LÀM MÁNG PHẪU THUẬT. Đầu ra STL luôn gắn nhãn RESEARCH ONLY (``write_guide_body_stl``).
Mức kiểm chứng: SYNTHETIC. Không tuyên bố an toàn/dùng được lâm sàng.

Pipeline (độc lập; đối chiếu BSR/DenCT/Slicer-FSP ở docs/knowledge/K18.md):
1. Khung (u, v, w): w = hướng chèn của máng (từ phía miệng về phía mô), footprint = đa giác trong mặt phẳng (u, v)
   chiếu dọc w, cắt theo [w_min, w_max]. Lưới đều bước ``spacing_mm`` bao footprint + các ống + lề.
2. D = SDF có dấu chính xác tới mesh giải phẫu (``mesh_offset.signed_distance_grid``; âm = trong).
3. Vỏ: {offset <= D <= offset + thickness} giao footprint. Trường F = max(offset - D, D - offset - thickness, F_footprint)
   (âm = trong vật liệu; mọi toán tử là min/max của hàm 1-Lipschitz nên iso F = 0 giữ cận sai số lưới).
4. Loại undercut (``undercut="block"``): thay D bằng D_sw(x) = min_{t>=0} D(x - t w) = khoảng cách chính xác tới vật S_sw =
   giải phẫu quét theo hướng chèn (khoảng cách tới hợp = min khoảng cách; = min chạy theo cột lưới). Vỏ ôm S_sw (như
   đắp sáp chặn undercut) nên độ dày vỏ không bị cắt mỏng.
5. Hợp ống: F = min(F, F_ống) với F_ống là SDF chính xác của vật tròn xoay đặc (``guide._signed_distance``: thân sleeve +
   lip); trừ lỗ khoan: F = max(F, r_bore - rho), rho = khoảng cách tới trục sleeve (trụ vô hạn, đồng trục implant),
   r_bore = (inner_diameter + bore_gap) / 2.
5b. (A11-05, dossier R-02 §1-§3) Hốc sleeve bậc thang ``SleeveSeatSpec``: kênh (trụ vô hạn) + hốc seat (trụ NỬA VÔ HẠN
   từ vai về phía mở) đều là "TRỪ CỨNG" (``BSP!0x140df77c0`` bước 1). Cửa sổ ``WindowSpec`` = hộp có hướng
   (``guide::CBoxGenerator``) trừ ở mức TRƯỜNG trước iso-surface (bước 2: thắng thân/ống, chỉ thua trừ cứng). Thứ tự ưu
   tiên 9 bước của BSR viết thành CSG trường: F = max(F_trừ_cứng, F_cửa_sổ, min(F_ống, F_vỏ)); vì max giao hoán nên
   "cửa sổ xóa vật liệu ống, lỗ khoan vẫn thông" đúng như BSR.
6. Iso-surface (``mesh_offset.iso_surface``: FlyingEdges VTK khi chạy trong Slicer, ngược lại marching tets), Taubin tùy chọn (``mesh_ops``), decimation
   quadric tùy chọn (``mesh_decimate``), làm khít (``guide_hug``). Đo lại bề mặt và tự giao sau xử lý.
7. Kiểm in trên mesh CUỐI: kín/đa tạp/một thành phần/thể tích dương, khe hở thực đo >= offset - cận, lỗ khoan sạch,
   độ dày tối thiểu đo bằng tia pháp tuyến vào trong >= thickness - cận. Sai -> ``GuideBodyError`` (fail closed).

Mọi tham số hình học là BẮT BUỘC (không mặc định lâm sàng): thickness, offset (khe hở), spacing, footprint, sleeve,
bore_gap, undercut. Cận số: dung sai lưới sqrt(3)/2 * spacing + độ lệch hậu xử lý ĐO THẬT (Taubin/decimation/hugging).
Giá trị BSR (Taubin 15 vòng, lambda = 0.35 + 0.0333 res, mu = -lambda - 0.01; decimation 75%) chỉ là "giá trị quan sát":
``bsr_observed_taubin`` trả chúng để so sánh, KHÔNG phải mặc định.

Python 3.9, numpy, scipy; không GPU.
"""
from __future__ import annotations

import dataclasses
import hashlib
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.frames import FrameError, assert_rigid
from ivn.guide import FixationPinSpec, GuideError, SleevePlacement, _signed_distance
from ivn.guide_hug import ORTHOGONAL_FOLD_DEG, TriIndex, surface_feature_locks
from ivn.insertion import InsertionError, _VerifiedStlSelfInt, check_prepared_surface
from ivn.mesh_decimate import decimate_quadric
from ivn.mesh_io import write_stl_binary
from ivn.mesh_offset import (MAX_PAIR_EVALS_DEFAULT, MAX_VOXELS_DEFAULT, _min_unsigned_distance_pair,
                             iso_surface, signed_distance_grid, unsigned_distance_to_mesh,
                             validate_closed_mesh, min_unsigned_distance_to_mesh,
                             closest_point_on_triangles, vtk_available)
from ivn.mesh_ops import component_face_report, mesh_topology_report, taubin_smooth
from ivn.mesh_qc import MeshError

__all__ = [
    "GuideBodyError", "FootprintSpec", "SmoothSpec", "DecimateSpec", "HuggingContext", "GuideBodyResult",
    "WindowSpec", "SleeveSeatSpec", "seat_spec_bsr", "WINDOW_LIMIT_MM", "SEAT_OPENING_SIDES",
    "build_guide_body", "build_fixation_pin_boss_mesh", "write_guide_body_stl", "bsr_observed_taubin", "min_wall_thickness",
    "morphological_opening_field", "drop_thin_islands", "default_opening_radius",
]

# Giới hạn HỢP LỆ DỮ LIỆU cửa sổ của BSR (không phải ngưỡng lâm sàng): ``BSP!0x140b27cc0`` — mỗi thành phần tịnh tiến
# |t_i| <= 1000.0 (double ``BSP!0x14279fab0``) và mỗi kích thước 0 < size <= 1000.0 (float ``BSP!0x14279fcb8``).
WINDOW_LIMIT_MM = 1000.0
SEAT_OPENING_SIDES = ("coronal", "apical")

_BOUND = math.sqrt(3.0) / 2.0     # cận sai số phi tại đỉnh theo spacing (K17)
_MIN_RES_SHELL = 2.0              # độ phân giải số: thickness >= 2*spacing, r_bore >= 2*spacing
_PROTECT_BAND = math.sqrt(3.0)    # (theo spacing) đỉnh gần thành lỗ khoan hơn mức này được bảo vệ khỏi Taubin/decimation
_ISO_SHIFT = 1e-3                 # (theo spacing) dời iso vào trong để tách đỉnh khỏi nút lưới khi hình học thẳng hàng lưới
_RAY_EPS = 0.05                     # (theo spacing) A11-26: chỉ để ĐẾM hit ngắn (``n_sub_eps``), KHÔNG còn bỏ hit
_RAY_SEGMENTS = 4                  # A11-21: số đoạn broadphase của tia đo độ dày (min_wall_thickness)
_CONE_DEG = 20.0                   # độ mở nón đo lại mẫu nghi mỏng
_RAY_T_MIN = 1e-9                  # (theo đường chéo lưới) chỉ để loại giao điểm trùng gốc tia; tự chạm mặt chứa gốc loại bằng CHỈ SỐ mặt
_RAY_REACH = (1.25, 4.0)           # (theo cap) tầm tia lượt 1, 2; lượt cuối = đường chéo lưới (mọi tia phải tìm được mặt đầu tiên)
_OPPOSING_COS = 0.96               # mặt thoát song song ngược (<= ~16°) với một mặt tại gốc = thành đối diện: số đo CHẮC, không đo lại
_SHEET_COS = 0.866                  # mặt cùng "tấm" với mặt thoát (vành 1, lệch <= 30°) khi tìm điểm thật gần nhất
_RETRY_MIN_COS = 0.1               # tia đo lại phải đi VÀO vật rắn so với MỌI mặt kề gốc (-d.n >= mức này): tia tiếp tuyến mặt kề không phải bề dày
_RIM_PATCH_FACES = 48              # giới hạn chi phí tìm hướng, không giới hạn các mặt kiểm khoảng cách
_RIM_DIRECTIONS = 32


class GuideBodyError(GuideError):
    """Đầu vào không hợp lệ hoặc thân không đạt kiểm tra (fail closed)."""


# ---------------------------------------------------------------------------- thông số


def _num(x: Any, name: str, *, positive: bool = True) -> float:
    if isinstance(x, (bool, np.bool_, str, bytes)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise GuideBodyError(f"{name}: {x!r} phải là số hữu hạn")
    try:
        v = float(x)
    except (OverflowError, ValueError) as exc:
        raise GuideBodyError(f"{name}: số vượt phạm vi float") from exc
    if not math.isfinite(v):
        raise GuideBodyError(f"{name}: {x!r} không hữu hạn")
    if positive and v <= 0.0:
        raise GuideBodyError(f"{name}: {v} phải > 0")
    if not positive and v < 0.0:
        raise GuideBodyError(f"{name}: {v} phải >= 0")
    return v


def _vec3(x: Any, name: str) -> np.ndarray:
    try:
        a = np.asarray(x, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise GuideBodyError(f"{name}: cần 3 số") from exc
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise GuideBodyError(f"{name}: cần 3 số hữu hạn")
    return a


@dataclass(frozen=True)
class FootprintSpec:
    """Vùng phủ của máng. Mọi trường bắt buộc.

    ``polygon_uv_mm`` (N>=3, 2): đa giác đơn (không tự cắt) trong mặt phẳng (u, v) của khung gốc ``origin_lps``.
    ``insertion_axis_lps``: hướng w (vector khác 0, được chuẩn hóa) = hướng máng chuyển động khi đặt xuống (phía miệng
    -> phía mô); ``u_axis_lps`` (tùy chọn): hướng u (được chiếu vuông góc w); v = w x u (khung thuận).
    ``w_min_mm``/``w_max_mm``: giới hạn vỏ theo w (w tăng = về phía mô); giải phẫu phía miệng w_min vẫn được tính
    cho bóng undercut (lưới mở rộng tới đó).
    """

    polygon_uv_mm: Any
    origin_lps: Any
    insertion_axis_lps: Any
    w_min_mm: float
    w_max_mm: float
    u_axis_lps: Any = None

    def __post_init__(self) -> None:
        try:
            poly = np.asarray(self.polygon_uv_mm, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise GuideBodyError("polygon_uv_mm: cần mảng (N,2) số") from exc
        _validate_polygon(poly)
        o = _vec3(self.origin_lps, "origin_lps")
        w = _vec3(self.insertion_axis_lps, "insertion_axis_lps")
        nw = float(np.linalg.norm(w))
        if nw <= 1e-12:
            raise GuideBodyError("insertion_axis_lps: vector 0")
        w = w / nw
        if self.u_axis_lps is None:
            ref = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        else:
            ref = _vec3(self.u_axis_lps, "u_axis_lps")
        u = ref - (ref @ w) * w
        nu = float(np.linalg.norm(u))
        if nu <= 1e-9:
            raise GuideBodyError("u_axis_lps song song insertion_axis_lps")
        u = u / nu
        wmin = _num(self.w_min_mm, "w_min_mm", positive=False) if self.w_min_mm >= 0 else _num_any(self.w_min_mm, "w_min_mm")
        wmax = _num_any(self.w_max_mm, "w_max_mm")
        wmin = _num_any(self.w_min_mm, "w_min_mm")
        if wmax <= wmin:
            raise GuideBodyError("w_max_mm phải > w_min_mm")
        object.__setattr__(self, "polygon_uv_mm", poly)
        object.__setattr__(self, "origin_lps", o)
        object.__setattr__(self, "insertion_axis_lps", w)
        object.__setattr__(self, "u_axis_lps", u)
        object.__setattr__(self, "w_min_mm", wmin)
        object.__setattr__(self, "w_max_mm", wmax)

    def rotation(self) -> np.ndarray:
        """Ma trận 3x3, hàng = (u, v, w): x_khung = R (x_lps - origin)."""
        w, u = self.insertion_axis_lps, self.u_axis_lps
        v = np.cross(w, u)
        return np.stack([u, v / np.linalg.norm(v), w])


def _num_any(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_, str, bytes)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise GuideBodyError(f"{name}: {x!r} phải là số hữu hạn")
    v = float(x)
    if not math.isfinite(v):
        raise GuideBodyError(f"{name}: {x!r} không hữu hạn")
    return v


def _validate_polygon(poly: np.ndarray) -> None:
    if poly.ndim != 2 or poly.shape[1] != 2 or poly.shape[0] < 3 or not np.all(np.isfinite(poly)):
        raise GuideBodyError("polygon_uv_mm: cần (N>=3, 2) số hữu hạn")
    x, y = (poly - poly[0]).T
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if not math.isfinite(area) or abs(area) <= 1e-12:
        raise GuideBodyError("polygon_uv_mm: diện tích 0")
    if not _simple_polygon(poly):
        raise GuideBodyError("polygon_uv_mm: đa giác tự cắt")


def _simple_polygon(p: np.ndarray) -> bool:
    """Reject touches and backtracking, allow disjoint collinear segments."""
    q = np.roll(p, -1, axis=0)
    edges = q - p
    scale = np.linalg.norm(np.ptp(p, axis=0))
    eps = 64 * np.finfo(float).eps * scale
    area_eps = eps * scale

    def cross(a, b):
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    prev = np.roll(edges, 1, axis=0)
    if (np.any(np.linalg.norm(edges, axis=1) <= eps)
            or np.any((np.abs(cross(prev, edges)) <= area_eps) & ((prev * edges).sum(axis=1) < 0))):
        return False
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    for i in range(len(p) - 2):
        j = np.arange(i + 2, len(p) - int(i == 0))
        j = j[((lo[i] <= hi[j] + eps) & (lo[j] <= hi[i] + eps)).all(axis=1)]
        if not len(j):
            continue
        a, b = cross(edges[i], p[j] - p[i]), cross(edges[i], q[j] - p[i])
        c, d = cross(edges[j], p[i] - p[j]), cross(edges[j], q[i] - p[j])
        if np.any((np.minimum(a, b) <= area_eps) & (np.maximum(a, b) >= -area_eps)
                  & (np.minimum(c, d) <= area_eps) & (np.maximum(c, d) >= -area_eps)):
            return False
    return True


@dataclass(frozen=True)
class SmoothSpec:
    """Taubin: cả ba trường bắt buộc (0 < lam < -mu)."""

    iterations: int
    lam: float
    mu: float


@dataclass(frozen=True)
class DecimateSpec:
    """Decimation quadric: giữ ``keep_fraction`` số mặt, không vượt ``max_error_mm`` (cận theo mặt phẳng)."""

    keep_fraction: float
    max_error_mm: float
    crease_angle_deg: float = ORTHOGONAL_FOLD_DEG


def _collapse_locks(v, f, protected, *, crease_angle_deg=ORTHOGONAL_FOLD_DEG):
    """Only persistent constraints. The decimator rechecks each changed one-ring."""
    return protected | surface_feature_locks(v, f, crease_angle_deg=crease_angle_deg)


def bsr_observed_taubin(res_vox_per_mm: float) -> SmoothSpec:
    """Lịch Taubin QUAN SÁT ở BSR (R-E #10-12): lam = 0.35 + 0.0333 res, mu = -lam - 0.01, 15 vòng.

    Chỉ để đối chiếu/benchmark. ``res`` = voxel/mm theo giả thuyết [S] (9/12/15 ở BSR); KHÔNG phải mặc định.
    """
    r = _num(res_vox_per_mm, "res_vox_per_mm")
    lam = 0.35 + 0.0333 * r
    return SmoothSpec(15, lam, -lam - 0.01)


@dataclass(frozen=True)
class HuggingContext:
    """Dữ liệu làm khít, kèm vùng khóa và phạm vi kiểm lại của bộ dựng."""

    target_vertices: np.ndarray     # mesh giải phẫu (LPS)
    target_faces: np.ndarray
    offset_mm: float
    thickness_mm: float
    spacing_mm: float
    protected: np.ndarray           # bool (V,): đỉnh trong vùng ống/lỗ khoan, không được dịch
    checked_by_builder: bool = False


def _iso_self_intersection_count(vertices_lps: np.ndarray, faces: np.ndarray) -> int:
    """Self-intersecting face pairs of an iso-surface, measured on the float32 STL coordinates.

    Đo trên đúng tọa độ sẽ GHI: STL là float32, hai tấm chạm nhau trong ~1e-5 mm bị làm tròn thành
    cắt nhau (đo ca thật: 2 cặp chỉ hiện ở file STL). Wave19-Geom P2-1: dùng CÙNG vị từ với cổng cuối
    (``insertion.check_prepared_surface`` -> ``mesh_ops._brush_intersection_count``, tức
    ``self_intersections(..., check_patch=True)`` + lọc dấu chính xác), nên chồng đồng phẳng có diện tích
    dương (tấm kép) cũng bị đếm, trước đây ``check_patch=False`` bỏ qua. ``cops`` KHÔNG cộng vào: ở chế độ
    ``check_patch=True`` nó đếm mọi cặp đồng phẳng (kể cả hàng xóm phẳng sạch), còn chồng lấn thật đã nằm
    trong số cặp cắt.
    """
    from ivn.mesh_ops import _brush_intersection_count

    rounded = np.asarray(vertices_lps, dtype=np.float64).astype(np.float32).astype(np.float64)
    return int(_brush_intersection_count(rounded, np.asarray(faces)))


def _mesh_sha256(vertices: np.ndarray, faces: np.ndarray) -> str:
    """Cryptographic digest binding exact float64 vertices and int64 faces."""
    v_c = np.ascontiguousarray(vertices, dtype=np.float64)
    f_c = np.ascontiguousarray(faces, dtype=np.int64)
    h = hashlib.sha256()
    h.update(f"V:{v_c.shape[0]}x{v_c.shape[1]};F:{f_c.shape[0]}x{f_c.shape[1]};".encode("ascii"))
    h.update(v_c.tobytes())
    h.update(f_c.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class GuideBodyResult:
    vertices: np.ndarray            # (V,3) LPS mm, pháp tuyến hướng ra ngoài (read-only copy)
    faces: np.ndarray               # (F,3) int64 (read-only copy)
    label: str
    params: Dict[str, Any]
    grid_shape: Tuple[int, int, int]
    n_vertices_iso: int
    n_faces_iso: int
    checks: Dict[str, Any]
    timings_s: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        v_own = np.array(self.vertices, dtype=np.float64, copy=True, order="C")
        f_own = np.array(self.faces, dtype=np.int64, copy=True, order="C")
        v_own.setflags(write=False)
        f_own.setflags(write=False)
        object.__setattr__(self, "vertices", v_own)
        object.__setattr__(self, "faces", f_own)


LABEL = "RESEARCH ONLY - NOT FOR CLINICAL USE"


# ---------------------------------------------------------------------------- A11-05: cửa sổ + hốc bậc thang


@dataclass(frozen=True)
class WindowSpec:
    """Cửa sổ kiểm tra = hộp có hướng trừ ở mức trường (dossier R-02 §1.2, ``guide::CBoxGenerator``).

    ``matrix_lps`` (4x4, cứng, qua ``frames.assert_rigid``): khung cục bộ hộp -> LPS (cột 0..2 = trục X/Y/Z, cột 3 = tâm).
    ``size_mm`` (X, Y, Z): kích thước TOÀN PHẦN; nửa kích thước h = 0.5·(X, Y, Z) (BSR nhân 0.5 qua ``0x14027a7f0``).
    Hợp lệ (``BSP!0x140b27cc0``): |t_i| <= 1000, 0 < size <= 1000; BSR bỏ qua cửa sổ sai (đếm, không dừng) — ImplantVN
    FAIL CLOSED (``GuideBodyError``) để người dùng không tưởng đã có cửa sổ. Mọi trường BẮT BUỘC, không mặc định.

    Phép thử của BSR (``BSP!0x140e0f650``) là NGHIÊM NGẶT |x| < h. Ở đây dùng SDF hộp chính xác (âm trong hộp) và trừ
    F = max(F, -sd): biên hộp có độ đo 0 nên "nghiêm ngặt hay không" chỉ đổi giá trị tại các nút nằm đúng trên mặt hộp;
    vị trí mặt cắt sau iso vẫn trong cận lưới sqrt(3)/2·s (lệch có lý do: SDF cho mặt cắt chính xác hơn phân loại voxel
    nhị phân — K18 §5).
    """

    matrix_lps: Any
    size_mm: Any

    def __post_init__(self) -> None:
        try:
            m = np.asarray(self.matrix_lps, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise GuideBodyError("WindowSpec.matrix_lps: cần ma trận 4x4 số") from exc
        if m.shape != (4, 4) or not np.all(np.isfinite(m)):
            raise GuideBodyError("WindowSpec.matrix_lps: cần ma trận 4x4 hữu hạn")
        try:
            assert_rigid(m, name="WindowSpec.matrix_lps")
        except FrameError as exc:
            raise GuideBodyError(str(exc)) from exc
        if np.any(np.abs(m[:3, 3]) > WINDOW_LIMIT_MM):
            raise GuideBodyError(f"WindowSpec: tịnh tiến vượt giới hạn hợp lệ BSR |t| <= {WINDOW_LIMIT_MM} mm")
        if isinstance(self.size_mm, (str, bytes)):
            raise GuideBodyError("WindowSpec.size_mm: cần 3 số")
        try:
            sz = [float(_num_any(x, "WindowSpec.size_mm")) for x in self.size_mm]
        except TypeError as exc:
            raise GuideBodyError("WindowSpec.size_mm: cần 3 số") from exc
        if len(sz) != 3:
            raise GuideBodyError("WindowSpec.size_mm: cần đúng 3 số (X, Y, Z)")
        for k, x in zip("XYZ", sz):
            if not (0.0 < x <= WINDOW_LIMIT_MM):
                raise GuideBodyError(f"WindowSpec.size_mm {k} = {x}: phải trong (0, {WINDOW_LIMIT_MM}] (BSP!0x140b27cc0)")
        object.__setattr__(self, "matrix_lps", m)
        object.__setattr__(self, "size_mm", (sz[0], sz[1], sz[2]))

    @property
    def half_mm(self) -> np.ndarray:
        return 0.5 * np.asarray(self.size_mm, dtype=np.float64)

    def local(self, pts_lps: Any) -> np.ndarray:
        """Tọa độ trong khung hộp: q = M^-1 p (M cứng nên M^-1 = [R^T | -R^T t])."""
        p = np.atleast_2d(np.asarray(pts_lps, dtype=np.float64))
        return (p - self.matrix_lps[:3, 3]) @ self.matrix_lps[:3, :3]

    def signed_distance(self, pts_lps: Any) -> np.ndarray:
        """SDF chính xác tới hộp (âm trong hộp)."""
        return _box_sd(self.local(pts_lps), self.half_mm)

    def corners_lps(self) -> np.ndarray:
        h = self.half_mm
        c = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64) * h
        return c @ self.matrix_lps[:3, :3].T + self.matrix_lps[:3, 3]


def _box_sd(q: np.ndarray, h: np.ndarray) -> np.ndarray:
    d = np.abs(q) - h
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=-1)
    inside = np.minimum(d.max(axis=-1), 0.0)
    return outside + inside


@dataclass(frozen=True)
class SleeveSeatSpec:
    """Hốc sleeve bậc thang (dossier R-02 §2.1, §3.1; DenCT ``planSleeveSeat`` chỉ đối chiếu).

    Hai trụ đồng trục sleeve, cả hai là "TRỪ CỨNG" (BSR danh sách ``+0x4e8``, bước 1 của ``BSP!0x140df77c0``: không gì
    lấp được):
    - kênh (channel) Ø ``channel_diameter_mm``: trụ VÔ HẠN (đường khoan luôn thông; BSR: trừ mềm d₂+g ``+0x500`` bị
      phần tử ống r=1 che, lòng ống do mã r=3 của chính phần tử ống — ImplantVN gộp thành trừ cứng vô hạn như lỗ khoan K18,
      lệch có lý do: an toàn hơn, đường khoan không bao giờ bị lấp);
    - hốc seat Ø ``seat_diameter_mm``: trụ NỬA VÔ HẠN (``BSP!0x140df9b50`` không chặn: (p-P₀)·u <= 0) bắt đầu ở VAI.
    ``opening_side``: "coronal" (seat mở về phía miệng, -trục implant) hoặc "apical". BẮT BUỘC vì dấu của u trong BSR
    chưa probe (dossier §8, [CXM]) — không đoán.
    ``shoulder_from_bottom_mm``: vị trí vai đo dọc phía coronal (-trục) từ tâm mặt dưới sleeve (``bottom_center_lps``),
    trong [0, tổng chiều cao sleeve]. BẮT BUỘC: BSR đặt P₀ = tâm - u·h₈ với h₈ = float ``+8`` của bản ghi sleeve catalog
    (R-F §3) mà nghĩa của ``+8`` chưa xác minh [CXM] — người gọi phải cho rõ, không tự chế.
    Công thức đường kính sát BSR có ở :func:`seat_spec_bsr`.
    """

    seat_diameter_mm: float
    channel_diameter_mm: float
    opening_side: str
    shoulder_from_bottom_mm: float

    def __post_init__(self) -> None:
        seat = _num(self.seat_diameter_mm, "seat_diameter_mm")
        ch = _num(self.channel_diameter_mm, "channel_diameter_mm")
        if not seat > ch:
            raise GuideBodyError(f"seat_diameter_mm {seat} phải > channel_diameter_mm {ch} (hốc bậc thang)")
        if self.opening_side not in SEAT_OPENING_SIDES:
            raise GuideBodyError(f"opening_side phải là một trong {SEAT_OPENING_SIDES} (bắt buộc; dấu trục BSR [CXM])")
        sh = _num(self.shoulder_from_bottom_mm, "shoulder_from_bottom_mm", positive=False)
        object.__setattr__(self, "seat_diameter_mm", seat)
        object.__setattr__(self, "channel_diameter_mm", ch)
        object.__setattr__(self, "shoulder_from_bottom_mm", sh)


def bore_diameter_mm(inner_mm: float, gap_mm: float) -> float:
    """Diametral clearance, independent of radial wall and axial lip height."""
    return _num(inner_mm, "inner_mm") + _num(gap_mm, "gap_mm", positive=False)


def seat_spec_bsr(d1_mm: float, d2_mm: float, g_mm: float, lip_mm: float, *, opening_side: str,
                  shoulder_from_bottom_mm: float) -> SleeveSeatSpec:
    """Đường kính hốc theo BSR (``BSP!0x140b13140``, dossier §3.1): seat (trừ cứng) D = d₁ + g + 2·lip; kênh D = d₂ + g.

    d₁, d₂ = float ``+0xc``/``+0x10`` của bản ghi sleeve catalog; g = ``GuideTubeDistance`` (quan sát 0.2, nối ``+0x578`` [S]);
    lip = ``DrillLipWidth`` (0.5 khi bật lip, 0 khi tắt). Mọi tham số bắt buộc (giá trị quan sát ở
    ``config/presets/guide_bsr_observed.json``, cần bác sĩ xác nhận). Trường hợp drill-stop (``BSP!0x140b595d0``:
    D = 2·f₄₀₀ + d₁, f₄₀₀ chưa tìm thấy nơi ghi [CXM]) KHÔNG hỗ trợ ở đây — xem ``ivn.guide_window`` (fail closed).
    """
    d1 = _num(d1_mm, "d1_mm")
    d2 = _num(d2_mm, "d2_mm")
    g = _num(g_mm, "g_mm", positive=False)
    lip = _num(lip_mm, "lip_mm", positive=False)
    return SleeveSeatSpec(d1 + g + 2.0 * lip, bore_diameter_mm(d2, g), opening_side, shoulder_from_bottom_mm)


def _seat_sd(rho: np.ndarray, t_cor: np.ndarray, r_seat: float, shoulder: float, opening: str) -> np.ndarray:
    """SDF chính xác của trụ nửa vô hạn {rho < r_seat, s' > 0}, s' = khoảng cách vào hốc tính từ vai."""
    sp = (t_cor - shoulder) if opening == "coronal" else (shoulder - t_cor)
    dx = rho - r_seat
    dy = -sp
    return np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0)


# ---------------------------------------------------------------------------- hình học phụ


def default_opening_radius(thickness_mm: float, spacing_mm: float) -> float:
    """Bán kính mở hình thái mặc định = thickness/2 - 0.6*spacing (K28). Xói mòn dùng độ sâu liên tục ``-fld`` nên tấm vỏ dày đúng
    ``thickness`` luôn có nút sâu >= thickness/2 - spacing/2 > r (không bị xóa hết, mọi pha lưới); phần giữ lại có bóng nội tiếp bán kính
    >= r nên dày >= 2r = thickness - 1.2*spacing, nằm trên ngưỡng cổng độ dày cuối (thickness - 2*cận = thickness - 1.73*spacing; cổng
    KHÔNG đổi) một khoảng ~0.5*spacing để bù sai số lưới của phép mở."""
    return 0.5 * float(thickness_mm) - 0.6 * float(spacing_mm)


def morphological_opening_field(fld: np.ndarray, spacing_mm: float, radius_mm: float) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Mở hình thái (xói mòn rồi giãn, bóng cầu bán kính ``radius_mm``) trên miền vật liệu ``fld < 0`` của lưới đều ``spacing_mm``.

    ``phi_open = dilate(erode(phi))`` chính xác dưới ô lưới. ``fld`` là hàm 1-Lipschitz (max/min của khoảng cách) nên ``-fld`` là độ sâu liên tục
    tới biên. Xói mòn: tập tâm ``C = {fld < -r}``; mỗi tâm c có bóng nội tiếp ``B(c, rho(c))``, ``rho = -fld(c)``, nằm trọn trong vật liệu. Mở = hợp các bóng
    đó, SDF của hợp là ``phi_open(x) = min_c (|x - c| - rho(c))`` (>= fld vì độ sâu 1-Lipschitz; mở là phản mở rộng) nên phần giữ lại dày >= 2r và mặt
    cắt trơn, khớp tiếp tuyến với mặt gốc (không bậc thang lưới).
    Cách tính: (1) EDT chính xác (``scipy.ndimage``) tới tâm gần nhất cho phép thử nhanh "x nằm trong hợp bóng nở thêm nửa ô"; tập nút bị loại theo phép thử = R
    (rỗng -> trả nguyên trường: mặt phẳng/cong lớn hơn r không đổi). (2) Chỉ quanh R (nở 3 ô) mới tính ``phi_open`` chính xác bằng KD-tree trên các tâm và
    thay ``fld`` bằng ``max(fld, phi_open)``; mọi nút khác GIỮ NGUYÊN ``fld`` (mặt giải phẫu và khe hở không dịch).
    Trả ``(fld_mới, thông tin)``; ``thông tin`` có số nút bị xóa và thể tích bị xóa (mm³)."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    s = float(spacing_mm)
    r = float(radius_mm)
    if not math.isfinite(r) or r <= 0.0 or not math.isfinite(s) or s <= 0.0:
        raise GuideBodyError("bán kính mở hình thái và bước lưới phải hữu hạn và dương")
    inside = fld < 0
    n_in = int(np.count_nonzero(inside))
    info: Dict[str, Any] = {"radius_mm": r, "nodes_before": n_in, "nodes_removed": 0, "volume_removed_mm3": 0.0, "volume_before_mm3": n_in * s ** 3,
                            "n_centers": 0, "n_exact_nodes": 0}
    if n_in == 0:
        return fld, info
    pad = int(math.ceil(r / s)) + 3
    idx = np.argwhere(inside)
    lo = np.maximum(idx.min(axis=0) - pad, 0)
    hi = np.minimum(idx.max(axis=0) + pad + 1, np.asarray(fld.shape))
    sl = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    sub = inside[sl]
    f_sub = fld[sl]
    centers = f_sub < -r
    out = fld.copy()
    view = out[sl]
    if not centers.any():                                     # không đâu dày >= 2r: mở xóa hết
        view[sub] = np.maximum(view[sub], np.float32(0.5 * s))
        info.update(nodes_removed=n_in, volume_removed_mm3=n_in * s ** 3)
        return out, info
    dist, near = ndimage.distance_transform_edt(~centers, sampling=s, return_indices=True)
    flat = np.ravel_multi_index(tuple(near), f_sub.shape)
    del near
    radius_c = -f_sub.ravel()[flat].reshape(f_sub.shape)             # bán kính bóng nội tiếp của tâm gần nhất
    removed = sub & ~(dist <= radius_c + 0.5 * s)
    del dist, flat, radius_c
    n_rm = int(np.count_nonzero(removed))
    if n_rm == 0:
        return fld, info
    zone = ndimage.binary_dilation(removed, structure=np.ones((3, 3, 3), dtype=bool), iterations=3) & sub
    c_ijk = np.argwhere(centers)
    rho = -f_sub[centers].astype(np.float64)
    tree = cKDTree(c_ijk * s)
    q_ijk = np.argwhere(zone)
    r_q = float(rho.max()) + s
    phi = np.full(len(q_ijk), np.inf)
    for k0 in range(0, len(q_ijk), 20000):
        q_tree = cKDTree(q_ijk[k0:k0 + 20000] * s)
        sp = q_tree.sparse_distance_matrix(tree, r_q, output_type="coo_matrix")
        if sp.nnz == 0:
            continue
        # sparse_distance_matrix bỏ khoảng cách đúng 0 khỏi kho thưa: tâm trùng nút truy vấn -> thêm lại bằng so khớp chỉ số
        val = sp.data - rho[sp.col]
        order = np.argsort(sp.row, kind="stable")
        rows, val = sp.row[order], val[order]
        first = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
        mins = np.minimum.reduceat(val, first)
        seg = phi[k0:k0 + 20000]
        seg[rows[first]] = np.minimum(seg[rows[first]], mins)
    # nút trùng tâm (khoảng cách 0): phi = -rho(c) (khoảng cách 0 không nằm trong ma trận thưa)
    on_center = centers[tuple(q_ijk.T)]
    if on_center.any():
        sel = np.flatnonzero(on_center)
        rho_here = -f_sub[tuple(q_ijk[sel].T)].astype(np.float64)
        phi[sel] = np.minimum(phi[sel], -rho_here)
    phi = np.where(np.isfinite(phi), phi, r_q)
    cur = view[tuple(q_ijk.T)]
    view[tuple(q_ijk.T)] = np.maximum(cur, phi.astype(np.float32))
    after = (out < 0)
    n_after = int(np.count_nonzero(after))
    info.update(nodes_removed=n_in - n_after, volume_removed_mm3=(n_in - n_after) * s ** 3, n_centers=int(len(c_ijk)), n_exact_nodes=int(len(q_ijk)))
    return out, info


def drop_thin_islands(fld: np.ndarray, radius_mm: float, iso_shift_mm: float = 0.0, *,
                      protected: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Dọn mảnh vụn mỏng hơn ~2r của trường CUỐI (sau hợp ống, trừ lỗ khoan, cửa sổ), cùng tiêu chí với :func:`morphological_opening_field`:
    (a) cụm vật liệu rời (``fld < -iso_shift_mm``, liên thông 6) KHÔNG chứa nổi quả cầu nội tiếp bán kính ``radius_mm`` (``max(-fld) < radius_mm``) bị bỏ;
    (b) khoang kín (vùng NGOÀI liên thông 6 không chạm biên lưới) cũng không chứa nổi quả cầu ``radius_mm`` thì được lấp. Mép ống chạm vỏ có thể để lại
    một-hai nút rời hoặc bọt khí một nút; iso-surface biến chúng thành thành phần rời nên cổng "một mảnh" cuối sẽ từ chối. Cụm/khoang đủ lớn KHÔNG bị đụng:
    vỏ rời thật hay khoang thật vẫn bị cổng cuối từ chối. Giữ nguyên mọi cụm/khoang chạm vùng bảo vệ ống
    và mọi cụm lớn nhất theo số nút, kể cả khi hòa. Không dùng tỷ lệ số mặt để xóa."""
    from scipy import ndimage

    fld = np.asarray(fld)
    if fld.ndim != 3 or not fld.size or fld.dtype.kind != "f" or not np.isfinite(fld).all():
        raise GuideBodyError("Cần trường 3D số thực hữu hạn")
    radius_mm = _num(radius_mm, "radius_mm")
    sh = _num_any(iso_shift_mm, "iso_shift_mm")
    if protected is not None:
        protected = np.asarray(protected)
        if protected.shape != fld.shape or protected.dtype.kind != "b":
            raise GuideBodyError("Cần mặt nạ bảo vệ bool cùng kích thước trường")
    lvl = np.float32(-sh)                 # iso_surface cộng ``iso_shift`` vào trường: bề mặt thật ở fld = -iso_shift (nút -iso_shift <= fld < 0 là NGOÀI)
    neg = fld < lvl
    info: Dict[str, Any] = {"islands_removed": 0, "island_nodes_removed": 0, "cavities_filled": 0, "cavity_nodes_filled": 0,
                            "components_before": 0, "components_after": 0, "protected_islands": 0}
    if not neg.any():
        return fld, info
    out = fld
    lab, n = ndimage.label(neg)
    info["components_before"] = int(n)
    if n > 1:
        depth = np.asarray(ndimage.maximum(-fld - sh, lab, index=np.arange(1, n + 1)))
        sizes = np.bincount(lab.ravel())[1:]
        thin = np.flatnonzero((depth < radius_mm) & (sizes < sizes.max())) + 1
        if protected is not None:
            keep = np.unique(lab[protected])
            info["protected_islands"] = int(np.intersect1d(thin, keep).size)
            thin = np.setdiff1d(thin, keep)
        if thin.size:
            kill = np.isin(lab, thin)
            out = fld.copy()
            out[kill] = np.maximum(out[kill], np.float32(1e-3 + abs(sh)))
            info.update(islands_removed=int(thin.size), island_nodes_removed=int(np.count_nonzero(kill)))
    pos = ~(out < lvl)
    labp, m = ndimage.label(pos)
    if m > 1:
        border = np.zeros(labp.shape, dtype=bool)
        for ax in range(3):
            idx = [slice(None)] * 3
            idx[ax] = 0
            border[tuple(idx)] = True
            idx[ax] = -1
            border[tuple(idx)] = True
        outside = np.unique(labp[border & pos])
        cav = np.setdiff1d(np.arange(1, m + 1), outside)
        if cav.size:
            dd = np.asarray(ndimage.maximum(out + sh, labp, index=cav))        # độ sâu khoang (>= 0 trong khoang): max(fld + shift)
            fill_ids = cav[dd < float(radius_mm)]
            if protected is not None:
                fill_ids = np.setdiff1d(fill_ids, np.unique(labp[protected]))
            if fill_ids.size:
                fill = np.isin(labp, fill_ids)
                if out is fld:
                    out = fld.copy()
                out[fill] = np.minimum(out[fill], np.float32(-sh - 1e-3))
                info.update(cavities_filled=int(fill_ids.size), cavity_nodes_filled=int(np.count_nonzero(fill)))
    info["components_after"] = int(ndimage.label(out < lvl)[1]) if info["cavities_filled"] else int(n - info["islands_removed"])
    return out, info


def _polygon_sd(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """SDF 2D chính xác tới đa giác (âm = trong) tại lưới (px[:,None], py[None,:]) -> (nx, ny) float32."""
    X, Y = np.meshgrid(px, py, indexing="ij")
    best = np.full(X.shape, np.inf)
    inside = np.zeros(X.shape, dtype=bool)
    n = poly.shape[0]
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = np.clip(((X - x0) * dx + (Y - y0) * dy) / L2, 0.0, 1.0) if L2 > 0 else np.zeros_like(X)
        np.minimum(best, np.hypot(X - (x0 + t * dx), Y - (y0 + t * dy)), out=best)
        cond = ((y0 > Y) != (y1 > Y)) & (X < (x1 - x0) * (Y - y0) / ((y1 - y0) if y1 != y0 else 1.0) + x0)
        inside ^= cond
    return np.where(inside, -best, best).astype(np.float32)


def _rho(pts: np.ndarray, p: np.ndarray, a: np.ndarray) -> np.ndarray:
    d = pts - p
    t = d @ a
    return np.sqrt(np.maximum(np.einsum("ij,ij->i", d, d) - t * t, 0.0))


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)           # diện tích x 2, hướng ra
    vn = np.zeros_like(v)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    ln = np.linalg.norm(vn, axis=1)
    ln[ln == 0.0] = 1.0
    return vn / ln[:, None]


def _surface_samples(v: np.ndarray, f: np.ndarray, h_mm: float, max_order: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Mẫu dày đặc TRONG mặt tam giác (không tính đỉnh): lưới trọng tâm bậc n = ceil(cạnh dài nhất / h) (1..max_order);
    n=1 -> trọng tâm. Trả (điểm, chỉ số mặt). Tất định, không ngẫu nhiên."""
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    lmax = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                            np.linalg.norm(a - c, axis=1)]), axis=0)
    order = np.clip(np.ceil(lmax / h_mm - 1e-9).astype(np.int64), 1, int(max_order))
    pts, idx = [], []
    for n in np.unique(order):
        fi = np.flatnonzero(order == n)
        if n == 1:
            bary = [(1.0 / 3, 1.0 / 3, 1.0 / 3)]
        else:
            bary = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i) if i + j <= n]
            bary = [w for w in bary if max(w) < 1.0 - 1e-12]   # bỏ đỉnh; giữ điểm cạnh + trong
        for (wa, wb, wc) in bary:
            pts.append(wa * a[fi] + wb * b[fi] + wc * c[fi])
            idx.append(fi)
    if not pts:
        return np.empty((0, 3)), np.empty(0, dtype=np.int64)
    return np.concatenate(pts), np.concatenate(idx)


_LOG = logging.getLogger("ivn.guide_body")
_DISABLE_NATIVE_BVH_ENV = "IVN_DISABLE_NATIVE_BVH"
_DISABLE_NATIVE_BVH_VALUES = ("1", "true", "yes", "on")


def _native_bvh_module() -> Any:
    """Return ``ivn._bvh_native`` when enabled and loadable, else ``None``."""
    if os.environ.get(_DISABLE_NATIVE_BVH_ENV, "").strip().lower() in _DISABLE_NATIVE_BVH_VALUES:
        return None
    from ivn import _bvh_native

    try:
        if not _bvh_native.bvh_available():
            return None
    except (_bvh_native.BVHUnavailableError, OSError) as exc:
        _LOG.debug("native ivn_bvh unavailable (%s); falling back to Python", exc)
        return None
    return _bvh_native


def _winding_numbers(points: np.ndarray, v: np.ndarray, f: np.ndarray, budget: int = 3_000_000) -> np.ndarray:
    """Số quấn tổng quát (Van Oosterom-Strackee) của mesh quanh từng điểm: ~1 trong vật rắn, ~0 ngoài.
    Độc lập hoàn toàn với ``_rho``/SDF lưới (dùng làm phép đo lỗ khoan độc lập)."""
    if points.shape[0] > 0 and f.shape[0] > 0:
        native_bvh = _native_bvh_module()
        if native_bvh is not None:
            try:
                return native_bvh.winding_numbers_native(v, f, points, n_threads=0)
            except native_bvh.BVHUnavailableError as exc:
                _LOG.debug("native winding_numbers unavailable (%s); falling back to NumPy", exc)
    a = np.asarray(v[f[:, 0]], dtype=np.float64)
    b = np.asarray(v[f[:, 1]], dtype=np.float64)
    c = np.asarray(v[f[:, 2]], dtype=np.float64)
    fn = np.cross(b - a, c - a)
    out = np.empty(points.shape[0])
    step = max(1, budget // max(1, f.shape[0]))
    for s0 in range(0, points.shape[0], step):
        p = points[s0:s0 + step]
        A, B, C = a[None] - p[:, None], b[None] - p[:, None], c[None] - p[:, None]
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (A, B, C))
        num = np.einsum("pfi,fi->pf", A, fn)
        den = la * lb * lc + np.einsum("pfi,pfi->pf", A, B) * lc + np.einsum("pfi,pfi->pf", B, C) * la \
            + np.einsum("pfi,pfi->pf", C, A) * lb
        out[s0:s0 + step] = np.arctan2(num, den).sum(axis=1) / (2.0 * math.pi)
    return out


def _seg_min_dist0_2d(a: np.ndarray, b: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Khoảng cách nhỏ nhất từ gốc 2D tới đoạn a + lam*(b-a), lam trong [lo, hi] (vector hóa; lo>hi -> +inf)."""
    valid = lo <= hi
    lo = np.where(valid, lo, 0.0)
    hi = np.where(valid, hi, 0.0)
    d = b - a
    dd = np.einsum("ij,ij->i", d, d)
    lam = np.where(dd > 0, -np.einsum("ij,ij->i", a, d) / np.where(dd > 0, dd, 1.0), 0.0)
    lam = np.clip(lam, lo, hi)
    pt = a + lam[:, None] * d
    out = np.linalg.norm(pt, axis=1)
    return np.where(valid, out, np.inf)


def min_rho_clipped(vertices: np.ndarray, faces: np.ndarray, p0: np.ndarray, u: np.ndarray, t0: float, t1: float) -> float:
    """Khoảng cách NHỎ NHẤT CHÍNH XÁC (liên tục, không lấy mẫu) từ trục (p0, u) tới phần bề mặt mesh nằm trong lát t0 <= t <= t1.

    rho (khoảng cách tới đường thẳng) là hàm lồi nên cực tiểu trên đa giác (tam giác ∩ lát) nằm trên biên hoặc bằng 0 nếu trục
    xuyên qua nó: xét (i) 3 cạnh tam giác cắt lát (khoảng đóng, kể cả cạnh song song mặt lát/nằm trong mặt lát), (ii) các điểm
    cạnh cắt mặt t=t0, t=t1 (đỉnh nằm đúng trên mặt lát coi là điểm cắt; tam giác đồng phẳng với mặt lát được phủ bởi (i) và
    (iii)), (iii) đường thẳng trục đâm tam giác tại t trong [t0, t1] (kiểm tra bao hàm đóng, dung sai tương đối 1e-12).
    Mọi so sánh dùng bất đẳng thức ĐÓNG với dung sai ε (thiên về báo gần hơn: lệch an toàn, không bỏ sót). Trả +inf nếu không có gì
    trong lát.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    u = np.asarray(u, dtype=np.float64) / np.linalg.norm(u)
    e1 = np.cross(u, [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    d = v - np.asarray(p0, dtype=np.float64)
    t = d @ u
    x2 = np.stack([d @ e1, d @ e2], axis=1)
    ext = max(1.0, abs(float(t0)), abs(float(t1)), float(np.abs(t).max()) if t.size else 1.0)
    eps = 1e-12 * ext
    tt = t[f]
    keep = (tt.max(axis=1) >= t0 - eps) & (tt.min(axis=1) <= t1 + eps)
    if not np.any(keep):
        return float("inf")
    fk = f[keep]
    tk = t[fk]                                  # (m,3)
    pk = x2[fk]                                 # (m,3,2)
    best = np.inf
    # (i) cạnh tam giác ∩ lát (khoảng đóng)
    for i in range(3):
        j = (i + 1) % 3
        ta, tb = tk[:, i], tk[:, j]
        a, b = pk[:, i], pk[:, j]
        dt = tb - ta
        par = np.abs(dt) <= eps
        with np.errstate(divide="ignore", invalid="ignore"):
            l0 = np.where(par, 0.0, (t0 - ta) / np.where(par, 1.0, dt))
            l1 = np.where(par, 0.0, (t1 - ta) / np.where(par, 1.0, dt))
        in_par = (ta >= t0 - eps) & (ta <= t1 + eps)
        lo = np.where(par, np.where(in_par, 0.0, np.inf), np.maximum(np.minimum(l0, l1), 0.0))
        hi = np.where(par, np.where(in_par, 1.0, -np.inf), np.minimum(np.maximum(l0, l1), 1.0))
        touch = np.isfinite(lo) & np.isfinite(hi) & (lo > hi) & (lo - hi <= 1e-12)
        hi = np.where(touch, lo, hi)
        best = min(best, float(_seg_min_dist0_2d(a, b, lo, hi).min()))
    # (ii) điểm cạnh cắt mặt t=c (đóng): đỉnh trên mặt cũng là điểm cắt; nối mọi cặp điểm + từng điểm riêng
    for c in (t0, t1):
        pts = []
        for i in range(3):
            j = (i + 1) % 3
            ra, rb = tk[:, i] - c, tk[:, j] - c
            flag = ((ra <= eps) & (rb >= -eps)) | ((ra >= -eps) & (rb <= eps))
            den = ra - rb
            with np.errstate(divide="ignore", invalid="ignore"):
                lam = np.where(np.abs(den) > 0, ra / np.where(np.abs(den) > 0, den, 1.0), 0.0)
            lam = np.clip(lam, 0.0, 1.0)
            pt = pk[:, i] + lam[:, None] * (pk[:, j] - pk[:, i])
            pts.append((flag, pt))
            if np.any(flag):
                best = min(best, float(np.linalg.norm(pt[flag], axis=1).min()))
        for (ia, ib) in ((0, 1), (1, 2), (0, 2)):
            both = pts[ia][0] & pts[ib][0]
            if np.any(both):
                n_b = int(both.sum())
                best = min(best, float(_seg_min_dist0_2d(pts[ia][1][both], pts[ib][1][both],
                                                         np.zeros(n_b), np.ones(n_b)).min()))
    # (iii) trục (gốc 2D) nằm trong hình chiếu tam giác, giao điểm có t trong lát (bao hàm đóng)
    a, b, c = pk[:, 0], pk[:, 1], pk[:, 2]

    def cr(p, q):
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]
    o = np.zeros_like(a)
    area = cr(b - a, c - a)
    scale2 = max(1.0, float(np.abs(pk).max())) ** 2
    ok = np.abs(area) > 1e-18 * scale2
    if np.any(ok):
        idx = np.flatnonzero(ok)
        ar = area[idx]
        w0 = cr(b[idx] - o[idx], c[idx] - o[idx]) / ar          # tọa độ trọng tâm của gốc
        w1 = cr(c[idx] - o[idx], a[idx] - o[idx]) / ar
        w2 = 1.0 - w0 - w1
        ins = (w0 >= -1e-12) & (w1 >= -1e-12) & (w2 >= -1e-12)
        if np.any(ins):
            ii = idx[ins]
            tc = w0[ins] * tk[ii, 0] + w1[ins] * tk[ii, 1] + w2[ins] * tk[ii, 2]
            if np.any((tc >= t0 - eps) & (tc <= t1 + eps)):
                return 0.0
    return best


def _axis_probe_points(sp: SleevePlacement, vw: np.ndarray, r_ring: float, spacing_mm: float,
                       max_axis_samples: int = 120) -> np.ndarray:
    """Điểm kiểm lỗ khoan độc lập: dọc TRỤC (và vòng bán kính ``r_ring``, 4 hướng) trên đoạn trục phủ bbox mesh."""
    a = np.asarray(sp.axis_lps, dtype=np.float64)
    p0 = np.asarray(sp.bottom_center_lps, dtype=np.float64)
    t = (vw - p0) @ a
    t0, t1 = float(t.min()), float(t.max())
    n = int(min(max_axis_samples, max(2, math.ceil((t1 - t0) / spacing_mm))))
    ts = np.linspace(t0, t1, n)
    e1 = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    base = p0[None, :] + ts[:, None] * a[None, :]
    pts = [base]
    for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        pts.append(base + r_ring * (math.cos(ang) * e1 + math.sin(ang) * e2)[None, :])
    return np.concatenate(pts)


_SDF_CACHE: Dict[str, Any] = {}


def _cached_sdf(Vr: np.ndarray, F: np.ndarray, lo: np.ndarray, shape: Tuple[int, int, int], s: float, band: float,
                max_voxels: Any, max_pair_evals: Any):
    """``signed_distance_grid`` có nhớ MỘT kết quả gần nhất (A11-21): quét cấu hình mở (``final_opening`` True rồi False) dựng lại cùng thân với
    CÙNG lưới + cùng mesh, nên SDF (3-5 s) giống hệt; khóa = băm byte của đỉnh/mặt + hộp lưới + tham số. Mảng trả về chỉ-đọc (mọi bước sau chỉ tạo mảng mới)."""
    import hashlib

    h = hashlib.sha1()
    for a in (np.ascontiguousarray(Vr, dtype=np.float64), np.ascontiguousarray(F, dtype=np.int64), np.asarray(lo, dtype=np.float64)):
        h.update(a.tobytes())
    h.update(repr((tuple(shape), float(s), float(band), max_voxels, max_pair_evals)).encode())
    key = h.hexdigest()
    hit = _SDF_CACHE.get(key)
    if hit is not None:
        return hit
    sdg = signed_distance_grid(Vr, F, origin=lo, shape=shape, spacing_mm=s, band_mm=band, max_voxels=max_voxels, max_pair_evals=max_pair_evals)
    sdg.phi.setflags(write=False)
    _SDF_CACHE.clear()
    _SDF_CACHE[key] = sdg
    return sdg


def clear_sdf_cache() -> None:
    """Giải phóng SDF nhớ tạm của :func:`_cached_sdf` (~vài chục MB)."""
    _SDF_CACHE.clear()


class _BigOnly:
    """Khung nhìn của ``TriIndex`` chỉ giữ nhánh tam giác lớn (duyệt vét cạn): dùng lại ``TriIndex.pairs`` mà không đụng KD-tree."""

    def __init__(self, idx: TriIndex):
        self.tree = None
        self.big_idx, self.cent, self.rad = idx.big_idx, idx.cent, idx.rad


def _vtk_ray_candidates(v: np.ndarray, f: np.ndarray, pad: float):
    """Broadphase only. Keep both sides and all hits, including ties at shared edges."""
    try:
        from vtkmodules.util import numpy_support as ns
        from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData, vtkStaticCellLocator
    except ImportError:
        return None

    points = vtkPoints()
    points.SetData(ns.numpy_to_vtk(np.ascontiguousarray(v), deep=True))
    cells = vtkCellArray()
    conn = np.column_stack((np.full(len(f), 3, dtype=np.int64), f))
    cells.ImportLegacyFormat(ns.numpy_to_vtkIdTypeArray(conn.ravel(), deep=True))
    poly = vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    locator = vtkStaticCellLocator()
    locator.SetDataSet(poly)
    locator.SetNumberOfCellsPerNode(2)
    locator.BuildLocator()
    ids = vtkIdList()

    def candidates(p: np.ndarray, d: np.ndarray, reach: float):
        find, get = locator.FindCellsAlongLine, ids.GetId
        lengths, faces = [], []
        for start, end in zip(p.tolist(), (p + d * reach).tolist()):
            find(start, end, pad, ids)
            n = ids.GetNumberOfIds()
            lengths.append(n)
            faces.extend([get(i) for i in range(n)])
        return np.repeat(np.arange(len(p)), lengths), np.asarray(faces, dtype=np.int64)

    return candidates


def min_wall_thickness(
    vertices: np.ndarray, faces: np.ndarray, *, cap_mm: float, spacing_mm: float,
    fail_below_mm: Optional[float] = None, chunk: int = 4000, sample_spacing_mm: Optional[float] = None,
    fail_fast: bool = False, stats: Optional[Dict[str, int]] = None,
) -> Tuple[float, np.ndarray]:
    """Độ dày cục bộ tại MỌI đỉnh (và mẫu mặt/cạnh): bề dày CHIẾU VUÔNG GÓC ``t_perp = t * (d . n_g)`` của tia theo
    -pháp tuyến tới mặt ĐẦU TIÊN, chặn ở ``cap_mm``. Mesh phải kín, pháp tuyến hướng ra (A11-26, R-07 §3 W-1..W-4).

    - W-1: mặt thoát là THÀNH ĐỐI DIỆN (song song ngược <= ~16° với một mặt tại gốc) -> ``t_perp = t*(d.n_g)``: tia xiên qua
      tấm phẳng dày tau dài tau/cos(phi) nhưng ``t_perp = tau``; số đo này CHẮC, không tia nào khác được che. Khi dưới
      ngưỡng, kiểm bằng điểm THẬT trên tấm thoát (vành 1) để không ngoại suy mặt phẳng. Mặt thoát khác (thành bên ở
      mép/vành, mặt xiên) không định nghĩa bề dày -> dây cung ``t``, được đo lại.
    - W-2: không bỏ hit ngắn (``t > 1e-9 * đường chéo``); mặt chứa chính đỉnh gốc (mẫu: mặt chủ) bị loại bằng chỉ số.
    - W-3/W-4: xét CẢ HAI chiều mặt. Mặt đầu tiên là mặt VÀO hoặc không gặp mặt nào (đến tận đường chéo lưới) => tia không
      đi trong vật rắn => phép đo KHÔNG hợp lệ (không bao giờ trả ``cap_mm``). ``cap_mm`` chỉ khi đã xác nhận mặt đầu tiên là
      mặt thoát và ``t_perp >= cap_mm``.
    - Đo lại (đỉnh/mẫu không hợp lệ, hoặc < ``fail_below_mm`` mà KHÔNG chắc) theo pháp tuyến mặt kề / đỉnh mặt chủ + nón.
      Giữ số đo CHẮC nhỏ nhất nếu có, nếu không lấy dây cung lớn nhất. Ở mép gần vuông còn nghi ngờ, chỉ thử phân
      giác hướng vào có bóng nội tiếp kiểm trên lưới thật. Không bao giờ thay số đo CHẮC bằng đường chéo.
    - Vẫn không hợp lệ sau đo lại: giá trị = cận bảo thủ (khoảng cách tới mặt quay ngược gần nhất, ngoài vành-2; không có
      thì 0) và đếm ``n_invalid`` -> người gọi phải fail closed.
    ``stats`` (tùy chọn, ghi vào): ``n_invalid``, ``n_sub_eps`` (hit < 0.05*spacing, vẫn lấy giá trị thật), ``n_unbounded``
    (đạt ``cap_mm``). ``fail_fast``: dừng ngay sau bước đỉnh khi đã dưới ``fail_below_mm`` (min đầy đủ chỉ có thể nhỏ hơn).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    n_v = _vertex_normals(v, f)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    area2 = np.linalg.norm(fn, axis=1)
    fn_u = fn / np.where(area2 > 0, area2, 1.0)[:, None]
    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0))) if len(v) else 1.0
    t_min = _RAY_T_MIN * max(diag, 1.0)
    cnt = {"n_invalid": 0, "n_sub_eps": 0, "n_unbounded": 0}
    # vành đỉnh -> mặt (CSR) để kiểm tia đo lại và loại vành-2 ở cận bảo thủ
    vf_order = np.argsort(f.ravel(), kind="stable")
    vf_face = vf_order // 3
    vf_start = np.concatenate([[0], np.cumsum(np.bincount(f.ravel(), minlength=len(v)))])

    seg_len = cap_mm / _RAY_SEGMENTS
    full_reach = diag * 1.01 + seg_len
    native_bvh = _native_bvh_module()
    py_ray_state: Optional[Tuple[TriIndex, Callable[..., Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]] = None

    def _ensure_py_ray_state() -> Tuple[TriIndex, Callable[..., Tuple[np.ndarray, np.ndarray]], np.ndarray, np.ndarray]:
        nonlocal py_ray_state
        if py_ray_state is not None:
            return py_ray_state
        # A11-21: broadphase theo đoạn tia: tầm L chia các đoạn dài cap/K, mỗi đoạn một quả cầu quanh trung điểm (hợp các cầu phủ trọn đoạn tia),
        # truy vấn bằng ``sparse_distance_matrix``, lọc tâm tam giác cách đường tia <= bán kính tam giác rồi mới Moller-Trumbore.
        from scipy.spatial import cKDTree

        index = TriIndex(a, b, c)
        e1, e2 = b - a, c - a
        r_seg = seg_len / 2.0

        def kd_candidates(p: np.ndarray, d: np.ndarray, reach: float):
            n_seg = max(1, int(math.ceil(reach / seg_len - 1e-9)))
            qs, ts = [], []
            if index.tree is not None:
                qpts = (p[:, None, :] + d[:, None, :] * ((np.arange(n_seg) + 0.5) * seg_len)[None, :, None]).reshape(-1, 3)
                sp = cKDTree(qpts).sparse_distance_matrix(index.tree, r_seg + index.rmax_small, output_type="ndarray")
                ti = index.small_idx[sp["j"]]
                keep = sp["v"] - index.rad[ti] <= r_seg
                qs.append(sp["i"][keep] // n_seg)
                ts.append(ti[keep])
            if index.big_idx.size:
                half = n_seg * seg_len / 2.0
                qi, ti = TriIndex.pairs(_BigOnly(index), p + d * half, half)
                qs.append(qi)
                ts.append(ti)
            if not qs:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
            return np.concatenate(qs), np.concatenate(ts)

        # The barycentric test accepts two weights as low as -1e-9. Pad the
        # broadphase by their maximum extrapolation. Keep the same narrowphase.
        candidates = _vtk_ray_candidates(v, f, 2e-9 * max(diag, 1.0)) if len(f) >= chunk else None
        if candidates is None:
            candidates = kd_candidates
        py_ray_state = (index, candidates, e1, e2)
        return py_ray_state

    def first_hits(p: np.ndarray, d: np.ndarray, reach: float, own_v: Optional[np.ndarray], own_f: Optional[np.ndarray]):
        """(t đầu tiên <= reach hoặc inf, mặt THOÁT tại t đó hoặc -1)."""
        index, candidates, e1, e2 = _ensure_py_ray_state()
        t1 = np.full(p.shape[0], np.inf)
        face = np.full(p.shape[0], -1, dtype=np.int64)
        qi, ti = candidates(p, d, reach)
        if qi.size == 0:
            return t1, face
        rel = index.cent[ti] - p[qi]
        dd = d[qi]
        sproj = np.einsum("ij,ij->i", rel, dd)
        perp2 = np.einsum("ij,ij->i", rel, rel) - sproj * sproj
        keep = perp2 <= (index.rad[ti] * (1.0 + 1e-9) + 1e-9) ** 2
        if own_v is not None:
            keep &= ~(f[ti] == own_v[qi][:, None]).any(axis=1)
        if own_f is not None:
            keep &= ti != own_f[qi]
        qi, ti, dd = qi[keep], ti[keep], dd[keep]
        pvec = np.cross(dd, e2[ti])
        det = np.einsum("ij,ij->i", e1[ti], pvec)
        ok = np.abs(det) > 1e-14
        qi, ti, dd, pvec, det = qi[ok], ti[ok], dd[ok], pvec[ok], det[ok]
        inv = 1.0 / det
        tvec = p[qi] - a[ti]
        u = np.einsum("ij,ij->i", tvec, pvec) * inv
        qv = np.cross(tvec, e1[ti])
        w = np.einsum("ij,ij->i", dd, qv) * inv
        tt = np.einsum("ij,ij->i", e2[ti], qv) * inv
        hit = (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1.0 + 1e-9) & (tt > t_min) & (tt <= reach)
        qi, ti, dd, tt = qi[hit], ti[hit], dd[hit], tt[hit]
        np.minimum.at(t1, qi, tt)
        cos = np.einsum("ij,ij->i", dd, fn_u[ti])
        first = (tt <= t1[qi] + t_min) & (cos > 0.0)        # mặt thoát tại giao điểm đầu tiên (kể cả trùng cạnh chung)
        qi, ti, cos = qi[first], ti[first], cos[first]
        order = np.lexsort((cos, qi))                       # mỗi tia: mặt thoát có cos nhỏ nhất
        qi, ti = qi[order], ti[order]
        head = np.ones(qi.size, dtype=bool)
        head[1:] = qi[1:] != qi[:-1]
        face[qi[head]] = ti[head]
        return t1, face

    def sheet_distance(p: np.ndarray, face: np.ndarray, own_v: Optional[np.ndarray], own_f: Optional[np.ndarray]) -> np.ndarray:
        """Khoảng cách THẬT từ p tới phần "tấm" quanh mặt thoát (mặt đó + vành 1 cùng hướng)."""
        fv = f[face].ravel()
        ln = vf_start[fv + 1] - vf_start[fv]
        qi = np.repeat(np.repeat(np.arange(face.size), 3), ln)
        fi = vf_face[np.repeat(vf_start[fv] - (np.cumsum(ln) - ln), ln) + np.arange(int(ln.sum()))]
        keep = np.einsum("ij,ij->i", fn_u[fi], fn_u[face[qi]]) >= _SHEET_COS
        if own_v is not None:
            keep &= ~(f[fi] == own_v[qi][:, None]).any(axis=1)
        if own_f is not None:
            keep &= fi != own_f[qi]
        qi, fi = qi[keep], fi[keep]
        near = closest_point_on_triangles(p[qi], a[fi], b[fi], c[fi])
        out = np.full(face.size, np.inf)
        np.minimum.at(out, qi, np.linalg.norm(near - p[qi], axis=1))
        return out

    def rays(p_all: np.ndarray, d_all: np.ndarray, own_v: Optional[np.ndarray] = None,
             own_f: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
        """(bề dày từng tia chặn ở cap, cờ CHẮC). NaN = không hợp lệ (mặt đầu tiên là mặt vào / không gặp mặt nào).
        CHẮC = mặt thoát là thành đối diện của một mặt tại gốc: giá trị = ``t_perp`` (kiểm bằng điểm thật trên tấm khi nghi
        mỏng). Không chắc (thành bên ở mép/vành, mặt xiên): giá trị = dây cung ``t``, được phép đo lại."""
        nonlocal native_bvh
        out = np.full(p_all.shape[0], np.nan)
        firm = np.zeros(p_all.shape[0], dtype=bool)
        if p_all.shape[0] == 0:
            return out, firm
        todo = np.arange(p_all.shape[0])
        refine_below = cap_mm if fail_below_mm is None else min(float(fail_below_mm), cap_mm)

        def _apply_hits(sel: np.ndarray, t1: np.ndarray, face: np.ndarray,
                        ov: Optional[np.ndarray], of: Optional[np.ndarray]) -> np.ndarray:
            found = np.isfinite(t1)
            good = np.flatnonzero(found & (face >= 0))
            if good.size:
                g = face[good]
                t = t1[good]
                if of is not None:
                    anti = -np.einsum("ij,ij->i", fn_u[g], fn_u[of[good]])
                else:                                   # gốc là đỉnh: so với mọi mặt kề
                    ids = ov[good]
                    ln = vf_start[ids + 1] - vf_start[ids]
                    qi = np.repeat(np.arange(ids.size), ln)
                    fi = vf_face[np.repeat(vf_start[ids] - (np.cumsum(ln) - ln), ln) + np.arange(int(ln.sum()))]
                    anti = np.full(ids.size, -1.0)
                    np.maximum.at(anti, qi, -np.einsum("ij,ij->i", fn_u[g][qi], fn_u[fi]))
                opp = anti >= _OPPOSING_COS
                val = np.where(opp, t * np.einsum("ij,ij->i", d_all[sel[good]], fn_u[g]), t)
                chk = np.flatnonzero(opp & (val < refine_below) & (val < t - t_min))
                if chk.size:
                    j = good[chk]
                    sd = sheet_distance(p_all[sel[j]], g[chk], None if ov is None else ov[j], None if of is None else of[j])
                    val[chk] = np.clip(sd, val[chk], t[chk])
                out[sel[good]] = np.minimum(val, cap_mm)
                firm[sel[good]] = opp
                cnt["n_sub_eps"] += int(np.count_nonzero(t < _RAY_EPS * spacing_mm))
            return sel[~found]

        if native_bvh is not None and f.shape[0] > 0 and v.shape[0] > 0 and not (
            math.isfinite(full_reach) and math.isfinite(t_min) and full_reach <= t_min
        ):
            try:
                t1, face = native_bvh.batch_ray_first_hit(
                    v, f, p_all, d_all,
                    t_min=t_min, reach=full_reach,
                    own_vertex=own_v, own_face=own_f, n_threads=0,
                )
            except native_bvh.BVHUnavailableError:
                native_bvh = None
            else:
                _apply_hits(todo, t1, face, own_v, own_f)
                return out, firm

        reaches = [k * cap_mm for k in _RAY_REACH if k * cap_mm < diag] + [full_reach]
        for reach in reaches:
            step = max(1, int(chunk * _RAY_REACH[0] * cap_mm / max(reach, cap_mm)))
            miss = []
            for s0 in range(0, todo.size, step):
                sel = todo[s0:s0 + step]
                ov = None if own_v is None else own_v[sel]
                of = None if own_f is None else own_f[sel]
                t1, face = first_hits(p_all[sel], d_all[sel], reach, ov, of)
                miss.append(_apply_hits(sel, t1, face, ov, of))
            todo = np.concatenate(miss) if miss else todo[:0]
            if todo.size == 0:
                break
        return out, firm

    def inward(d: np.ndarray, vids: np.ndarray) -> np.ndarray:
        """Tia d[i] từ đỉnh vids[i] đi vào vật rắn so với mọi mặt kề (điều kiện cho tia CỨU phép đo không hợp lệ)."""
        ln = vf_start[vids + 1] - vf_start[vids]
        qi = np.repeat(np.arange(vids.size), ln)
        fi = vf_face[np.repeat(vf_start[vids] - (np.cumsum(ln) - ln), ln) + np.arange(int(ln.sum()))]
        bad = (np.einsum("ij,ij->i", d[qi], fn_u[fi]) > -_RETRY_MIN_COS) & (area2[fi] > 0)
        ok = np.ones(vids.size, dtype=bool)
        ok[qi[bad]] = False
        return ok

    def combine(best: np.ndarray, certain: np.ndarray, ids: np.ndarray, r: np.ndarray, opp: np.ndarray) -> None:
        # W-1 applies to retries too. A longer chord (or a second, more distant
        # opposing sheet) must never overwrite the nearest confirmed sheet.
        np.fmax.at(best, ids, r)
        fixed = ids[opp]
        best[fixed] = np.inf
        np.minimum.at(best, fixed, r[opp])
        certain[fixed] = True

    def rim_retry(best: np.ndarray, ids: np.ndarray, points: np.ndarray, owners: Optional[np.ndarray] = None) -> None:
        """Only unresolved, non-firm origins. No material certificate -> leave the original result untouched."""
        if not ids.size or not 0.0 < limit <= cap_mm:
            return
        from scipy.spatial import cKDTree

        # One-ring faces can all be on the same side of a one-voxel bevel.
        # Use nearby faces only to propose directions, never as a distance
        # bound. Limit the search to two grid steps and at most one radius.
        radius = limit / 2.0
        patch = cKDTree((a + b + c) / 3.0)
        near = min(2.0 * spacing_mm, radius)
        side_cos = math.sqrt(1.0 - _OPPOSING_COS ** 2)  # same angular band about 90° as W-1 about 180°
        # In a right wedge the centre of a ball tangent to both planes is
        # sqrt(2)*R from the edge. Probe at 3R/2, strictly inside the wedge
        # (3/(2*sqrt(2)) > 1), still local even for a long thin protrusion.
        reach = 1.5 * radius
        rows, directions = [], []
        for i in ids:
            p = points[i]
            local = np.asarray(patch.query_ball_point(p, near), dtype=np.int64)
            local = local[area2[local] > 0.0]
            if local.size < 2:
                continue
            # Bound work on highly subdivided meshes. Larger faces are less
            # sensitive to interpolation slivers. Pruning can only deny a retry.
            local = local[np.argsort(-area2[local], kind="stable")[:_RIM_PATCH_FACES]]
            normals = fn_u[local]
            alignment = np.abs(normals @ normals.T)
            j, k = np.nonzero(np.triu(alignment <= side_cos, k=1))
            if not j.size:
                continue
            # d = -(n_j+n_k)/|n_j+n_k| has d.n_j = d.n_k =
            # -sqrt((1+n_j.n_k)/2). Verify inwardness at the actual origin
            # as well, including BOTH incident faces of an edge sample.
            d = -(normals[j] + normals[k])
            d /= np.linalg.norm(d, axis=1)[:, None]
            if owners is None:
                incident = vf_face[vf_start[i]:vf_start[i + 1]]
            else:
                face = owners[i]
                incident = np.array([face])
                tri = v[f[face]] - p
                cross = np.cross(tri, np.roll(tri, -1, axis=0))
                edge = np.flatnonzero(np.linalg.norm(cross, axis=1) <= _RAY_T_MIN * area2[face])
                if edge.size:
                    u, w = f[face, edge[0]], f[face, (edge[0] + 1) % 3]
                    fan = vf_face[vf_start[u]:vf_start[u + 1]]
                    incident = fan[np.any(f[fan] == w, axis=1)]
            incident = incident[area2[incident] > 0.0]
            ok = np.flatnonzero(np.all(d @ fn_u[incident].T <= -_RETRY_MIN_COS, axis=1))
            if ok.size:
                # Prefer large faces close to perpendicular over the bevel itself.
                weight = area2[local[j[ok]]] * area2[local[k[ok]]]
                weight *= side_cos - alignment[j[ok], k[ok]]
                sel = ok[np.argsort(-weight, kind="stable")[:_RIM_DIRECTIONS]]
                directions.append(d[sel])
                rows.extend([i] * len(sel))
        if not rows:
            return
        q = np.asarray(rows, dtype=np.int64)
        d = np.concatenate(directions)
        # The first exit must be beyond the centre: the open segment is in
        # solid material by inwardness and W-3/W-4. A ball there of radius
        # dist(centre, ALL triangles) cannot cross any boundary, including
        # cavities. Also require a half-size ball halfway in, so a thin neck
        # cannot be rescued just by reaching a thick block. A parallel slab
        # of width w has clearance <= w/2 everywhere, regardless of ray angle.
        step = reach * d
        centres = np.concatenate((points[q] + step, points[q] + 0.5 * step))
        full, half = np.split(unsigned_distance_to_mesh(v, f, centres), 2)
        diameter = np.minimum(2.0 * full, 4.0 * half)
        eligible = np.flatnonzero(diameter >= limit)
        if not eligible.size:
            return
        # Cast only the best supported bisector per origin. A failed ray
        # cannot establish that the candidate balls are inside the solid.
        order = eligible[np.lexsort((-diameter[eligible], q[eligible]))]
        chosen = order[np.r_[True, np.diff(q[order]) != 0]]
        ii = q[chosen]
        r, opp = rays(points[ii], d[chosen], own_v=ii if owners is None else None,
                      own_f=None if owners is None else owners[ii])
        valid = (r >= limit) | opp
        best[ii[valid]] = np.minimum(r[valid], diameter[chosen[valid]])

    def bound(points: np.ndarray, normals: np.ndarray, ring_seed: np.ndarray) -> np.ndarray:
        """Cận bảo thủ cho phép đo không hợp lệ: khoảng cách tới mặt quay ngược gần nhất ngoài vành-2; không có -> 0."""
        out = np.zeros(points.shape[0])
        for i in range(points.shape[0]):
            ring = np.zeros(v.shape[0], dtype=bool)
            ring[ring_seed[i]] = True
            for _ in range(2):
                ring[f[ring[f].any(axis=1)].ravel()] = True
            sel = (~ring[f].any(axis=1)) & (fn_u @ normals[i] < 0.0)
            if np.any(sel):
                out[i] = min(float(unsigned_distance_to_mesh(v, f[sel], points[i:i + 1])[0]), cap_mm)
        return out

    def finish(per: np.ndarray) -> Tuple[float, np.ndarray]:
        cnt["n_unbounded"] = int(np.count_nonzero(per >= cap_mm))
        if stats is not None:
            stats.update(cnt)
        return float(per.min()), per

    limit = -np.inf if fail_below_mm is None else float(fail_below_mm)
    vid = np.arange(v.shape[0])
    used = vf_start[1:] > vf_start[:-1]
    per = np.full(v.shape[0], float(cap_mm))        # đỉnh không thuộc mặt nào: không phải bề mặt
    firm = np.zeros(v.shape[0], dtype=bool)
    per[used], firm[used] = rays(v[used], -n_v[used], own_v=vid[used])
    invalid = np.isnan(per)
    sus = np.flatnonzero(invalid | ((per < limit) & ~firm))
    if sus.size:
        best = np.where(np.isnan(per), -np.inf, per)
        is_sus = np.zeros(v.shape[0], dtype=bool)
        is_sus[sus] = True
        fi = np.flatnonzero((is_sus[f[:, 0]] | is_sus[f[:, 1]] | is_sus[f[:, 2]]) & (area2 > 0))
        p_parts: List[np.ndarray] = []
        d_parts: List[np.ndarray] = []
        v_parts: List[np.ndarray] = []
        for k in range(3):
            sel = fi[is_sus[f[fi, k]]]
            if not sel.size:
                continue
            vi = f[sel, k]
            d = -fn_u[sel]
            ok = ~invalid[vi] | inward(d, vi)
            if not np.any(ok):
                continue
            v_ok = vi[ok]
            p_parts.append(v[v_ok])
            d_parts.append(d[ok])
            v_parts.append(v_ok)
        if v_parts:
            v_cat = np.concatenate(v_parts)
            r, opp = rays(np.concatenate(p_parts), np.concatenate(d_parts), own_v=v_cat)
            combine(best, firm, v_cat, r, opp)
        rim_retry(best, sus[(best[sus] < limit) & ~firm[sus]], v)
        bad = np.flatnonzero(best == -np.inf)
        if bad.size:
            cnt["n_invalid"] += int(bad.size)
            best[bad] = bound(v[bad], n_v[bad], bad[:, None])
        per = best
    if fail_fast and fail_below_mm is not None and float(per.min()) < fail_below_mm:
        # A11-21: các mẫu dày đặc phía sau chỉ THÊM giá trị vào ``per`` nên ``per.min()`` chỉ có thể giảm: đã dưới ngưỡng ở bước đỉnh thì cổng chắc
        # chắn từ chối. Giá trị trả về là min trên đỉnh (>= min đầy đủ).
        return finish(per)
    if sample_spacing_mm is not None:
        # mẫu dày đặc trong mặt/cạnh: tia theo -pháp tuyến MẶT (không có mép nêm giả vì dùng pháp tuyến mặt)
        sp_, sf_ = _surface_samples(v, f, float(sample_spacing_mm))
        if sp_.shape[0]:
            keep = area2[sf_] > 0
            sp_, sf_ = sp_[keep], sf_[keep]
        if sp_.shape[0]:
            per_s, firm_s = rays(sp_, -fn_u[sf_], own_f=sf_)
            inv_s = np.isnan(per_s)
            sus_s = np.flatnonzero(inv_s | ((per_s < limit) & ~firm_s))
            if sus_s.size:
                # mẫu nghi (thường ở nếp gấp/mép: tia pháp tuyến MẶT sượt mặt kề): đo lại theo pháp tuyến 3 đỉnh của mặt chủ và nón
                best = np.where(inv_s[sus_s], -np.inf, per_s[sus_s])
                nf = -fn_u[sf_[sus_s]]
                e1_ = np.cross(nf, np.where(np.abs(nf[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]])))
                e1_ /= np.linalg.norm(e1_, axis=1)[:, None]
                e2_ = np.cross(nf, e1_)
                ca, sa = math.cos(math.radians(_CONE_DEG)), math.sin(math.radians(_CONE_DEG))
                dirs = [-n_v[f[sf_[sus_s], k]] for k in range(3)]
                dirs += [ca * nf + sa * (math.cos(ph) * e1_ + math.sin(ph) * e2_) for ph in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi)]
                sp_sus = sp_[sus_s]
                sf_sus = sf_[sus_s]
                p_parts_s: List[np.ndarray] = []
                d_parts_s: List[np.ndarray] = []
                f_parts_s: List[np.ndarray] = []
                i_parts_s: List[np.ndarray] = []
                for d in dirs:
                    ok = np.einsum("ij,ij->i", d, nf) >= _RETRY_MIN_COS
                    if not np.any(ok):
                        continue
                    oi = np.flatnonzero(ok)
                    p_parts_s.append(sp_sus[oi])
                    d_parts_s.append(d[oi])
                    f_parts_s.append(sf_sus[oi])
                    i_parts_s.append(oi)
                certain = np.zeros(sus_s.size, dtype=bool)
                if i_parts_s:
                    i_cat = np.concatenate(i_parts_s)
                    r, opp = rays(np.concatenate(p_parts_s), np.concatenate(d_parts_s), own_f=np.concatenate(f_parts_s))
                    combine(best, certain, i_cat, r, opp)
                rim_retry(best, np.flatnonzero((best < limit) & ~certain), sp_sus, sf_sus)
                bad = np.flatnonzero(best == -np.inf)
                if bad.size:
                    cnt["n_invalid"] += int(bad.size)
                    best[bad] = bound(sp_[sus_s][bad], -nf[bad], f[sf_[sus_s][bad]])
                per_s[sus_s] = best
            per = np.concatenate([per, per_s])
    return finish(per)


# ---------------------------------------------------------------------------- pipeline


def _housing_field(points: np.ndarray, sp: SleevePlacement, inflate: float) -> np.ndarray:
    """BSR BSP!0x140b0f150 radial allowance, with rounded ends inside the axial limits.

    Dilate a cylinder shortened at both ends by the same radius. This retains
    the nominal flat annulus and adds material outside it, without raising the
    top plane, lowering the bottom or moving the seat or channel.
    """
    if inflate == 0.0:
        return _signed_distance(points, sp)
    axis = np.asarray(sp.axis_lps)
    core = dataclasses.replace(
        sp, sleeve=dataclasses.replace(sp.sleeve, height_mm=sp.sleeve.height_mm - 2.0 * inflate),
        bottom_center_lps=tuple(np.asarray(sp.bottom_center_lps) - inflate * axis),
        top_center_lps=tuple(np.asarray(sp.top_center_lps) + inflate * axis),
        reference_point_lps=tuple(np.asarray(sp.reference_point_lps) + inflate * axis),
    )
    return _signed_distance(points, core) - inflate


def _smooth_opening(fld: np.ndarray, s: float) -> np.ndarray:
    """Regularize the medial-ball seams before extracting the zero set.

    Filter a signed band of three grid steps (the opening's exact zone).
    Two standard deviations span that band. Reapply the hard constraints
    after filtering so no smoothing can fill a bore or cross the IOS.
    """
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(np.clip(fld, -3.0 * s, 3.0 * s), sigma=1.5)


_DISABLE_NATIVE_GUIDE_VOX_ENV = "IVN_DISABLE_NATIVE_GUIDE_VOX"


def _native_guide_vox_module() -> Any:
    """Return ``ivn._guide_vox_native`` when enabled and loadable, else ``None``."""
    if os.environ.get(_DISABLE_NATIVE_GUIDE_VOX_ENV, "").strip().lower() in ("1", "true", "yes", "on"):
        return None
    try:
        from ivn import _guide_vox_native as gv
    except Exception:  # noqa: BLE001 - optional native wrapper fallback
        return None
    try:
        if not gv.guide_vox_available():
            return None
    except Exception:  # noqa: BLE001 - optional native library fallback
        return None
    return gv


def _build_sleeve_csg_spec(
    gv: Any,
    pb: np.ndarray,
    a_r: np.ndarray,
    sp: SleevePlacement,
    *,
    bore_radius: float,
    seat_spec: Optional[SleeveSeatSpec],
) -> Any:
    """Build a grid-frame ``SleeveCSGSpec`` matching ``_signed_distance`` + hard bore/seat."""
    ax_cor = -np.asarray(a_r, dtype=np.float64)
    nrm = float(np.linalg.norm(ax_cor))
    if not math.isfinite(nrm) or nrm <= 1e-12:
        raise GuideBodyError("Trục sleeve suy biến khi dựng thông số CSG")
    ax_cor = ax_cor / nrm
    lip = sp.sleeve.lip
    try:
        return gv.SleeveCSGSpec(
            bottom_center=(float(pb[0]), float(pb[1]), float(pb[2])),
            coronal_axis=(float(ax_cor[0]), float(ax_cor[1]), float(ax_cor[2])),
            outer_radius=0.5 * float(sp.sleeve.outer_diameter_mm),
            height=float(sp.sleeve.height_mm),
            lip_radius=0.5 * float(lip.diameter_mm) if lip is not None else 0.0,
            lip_height=float(lip.height_mm) if lip is not None else 0.0,
            bore_radius=float(bore_radius),
            seat_radius=0.5 * float(seat_spec.seat_diameter_mm) if seat_spec is not None else 0.0,
            seat_shoulder=float(seat_spec.shoulder_from_bottom_mm) if seat_spec is not None else 0.0,
            seat_opening_side=seat_spec.opening_side if seat_spec is not None else "coronal",
        )
    except (ValueError, RuntimeError) as exc:
        raise GuideBodyError(f"thông số CSG sleeve không hợp lệ: {exc}") from exc


def _build_window_csg_spec(gv: Any, wsp: WindowSpec, R: np.ndarray, org: np.ndarray) -> Any:
    """Build a grid-frame cuboid ``WindowCSGSpec`` matching ``WindowSpec.signed_distance``."""
    cen = R @ (np.asarray(wsp.matrix_lps[:3, 3], dtype=np.float64) - org)
    rot = R @ np.asarray(wsp.matrix_lps[:3, :3], dtype=np.float64)
    half = wsp.half_mm
    try:
        return gv.WindowCSGSpec(
            center=(float(cen[0]), float(cen[1]), float(cen[2])),
            axis_x=(float(rot[0, 0]), float(rot[1, 0]), float(rot[2, 0])),
            axis_y=(float(rot[0, 1]), float(rot[1, 1]), float(rot[2, 1])),
            axis_z=(float(rot[0, 2]), float(rot[1, 2]), float(rot[2, 2])),
            half_extents=(float(half[0]), float(half[1]), float(half[2])),
            kind="cuboid",
        )
    except (ValueError, RuntimeError) as exc:
        raise GuideBodyError(f"thông số CSG cửa sổ không hợp lệ: {exc}") from exc


def _extract_native_mt(gv: Any, fld: np.ndarray, s: float, lo: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a watertight Kuhn Marching Tetrahedra mesh via native C++17 kernel."""
    try:
        vi, fi = gv.marching_tets(
            fld,
            (float(lo[0]), float(lo[1]), float(lo[2])),
            (float(s), float(s), float(s)),
            iso_level=0.0,
            pad_boundary=False,
        )
    except gv.GuideVoxUnavailableError:
        raise
    except (ValueError, RuntimeError) as exc:
        raise GuideBodyError(f"iso-surface (native marching_tets) thất bại: {exc}") from exc
    if vi.shape[0] == 0 or fi.shape[0] == 0:
        raise GuideBodyError("iso-surface rỗng")
    return vi, fi


def _condition_iso_nodes(fld: np.ndarray, s: float) -> None:
    """Condition edge interpolation in-place without changing any cell sign.

    A cut at fraction q from a grid corner can give a triangle with
    squared area of order q**4 in cell units. Use float32 precision (STL)
    to regularize the near-zero field samples before interpolation. Keep
    the extractor's outside convention for exact ties. No vertex welding.
    """
    floor = np.float32(s * np.finfo(np.float32).eps ** 0.25)
    near = np.abs(fld) < floor
    fld[near] = np.where(fld[near] < 0, -floor, floor)


def build_guide_body(
    vertices: Any,
    faces: Any,
    *,
    footprint: FootprintSpec,
    sleeves: Sequence[SleevePlacement],
    thickness_mm: float,
    offset_mm: float,
    spacing_mm: float,
    bore_gap_mm: float,
    undercut: str,
    axis_unit_tol: float,
    max_grid_bound_fraction: float,
    smooth: Optional[SmoothSpec] = None,
    decimate: Optional[DecimateSpec] = None,
    hugging: Optional[Callable[[np.ndarray, np.ndarray, HuggingContext], np.ndarray]] = None,
    max_voxels: int = MAX_VOXELS_DEFAULT,
    max_pair_evals: int = MAX_PAIR_EVALS_DEFAULT,
    windows: Optional[Sequence[WindowSpec]] = None,
    seats: Optional[Sequence[Optional[SleeveSeatSpec]]] = None,
    iso_method: Optional[str] = None,
    opening_radius_mm: Optional[float] = None,
    final_opening: bool = True,
) -> GuideBodyResult:
    """Dựng thân máng (xem docstring module). Mọi tham số hình học bắt buộc; fail closed bằng ``GuideBodyError``.

    ``axis_unit_tol`` (BẮT BUỘC): sai lệch tối đa của |axis_lps| so với 1 (axis ngoài dung sai -> lỗi; trong dung sai -> chuẩn hóa).
    ``max_grid_bound_fraction`` (BẮT BUỘC, 0 < f <= 1): lỗi nếu cận đo (lưới + lệch hậu xử lý) > f*offset hoặc > f*thickness;
    giá trị là lựa chọn của người gọi, KHÔNG phải mặc định hay ngưỡng lâm sàng.
    ``windows`` (A11-05): dãy ``WindowSpec`` trừ ở mức trường (None/rỗng = không cửa sổ; không có cửa sổ ngầm).
    ``seats`` (A11-05): None hoặc dãy cùng độ dài ``sleeves``, phần tử ``SleeveSeatSpec`` hoặc None (None = lỗ khoan K18
    bán kính (inner + bore_gap)/2). ``iso_method``: backend iso (None = tự động: FlyingEdges VTK khi có, xem
    ``mesh_offset.iso_surface``); backend đã dùng ghi ở ``checks["iso_method"]``.
    ``opening_radius_mm`` (A11-20, K28; None = tắt): mở hình thái bán kính này trên vỏ ∩ footprint TRƯỚC khi hợp ống/trừ lỗ (xem
    ``morphological_opening_field``; bán kính gợi ý ``default_opening_radius``): xóa nêm/gai mỏng ở tường lăng trụ cắt xiên vỏ để cổng độ dày
    cuối (KHÔNG đổi) đạt vì phần mỏng đã biến mất. A11-29: làm trơn trường sau mở, gia cường ngoài ống có hốc và không lip
    thêm 1.1 bước lưới theo bán kính (khi chiều cao đủ cho hai mép bo), giữ mặt đáy, vai và lỗ. Ghi ở ``checks["thin_opening"]``.
    ``undercut``: ``"block"`` (loại vật liệu trong bóng giải phẫu theo hướng chèn; ống trong bóng -> lỗi) hoặc ``"none"``
    (không xử lý; máng có thể không đặt được nếu giải phẫu có undercut theo hướng chèn). ``hugging``: callable
    ``(V, F, HuggingContext) -> V'`` gắn sau decimation (mặc định không có); kết quả vẫn qua mọi kiểm tra cuối.
    """
    t_all = time.perf_counter()
    tm: Dict[str, float] = {}
    try:
        return _build(vertices, faces, footprint, sleeves, thickness_mm, offset_mm, spacing_mm, bore_gap_mm,
                      undercut, axis_unit_tol, max_grid_bound_fraction, smooth, decimate, hugging, max_voxels,
                      max_pair_evals, tm, t_all, windows, seats, iso_method, opening_radius_mm, final_opening)
    except GuideBodyError:
        raise
    except MeshError as exc:
        raise GuideBodyError(f"{type(exc).__name__}: {exc}") from exc


def _build(vertices, faces, footprint, sleeves, thickness_mm, offset_mm, spacing_mm, bore_gap_mm, undercut,
           axis_unit_tol, max_grid_bound_fraction, smooth, decimate, hugging, max_voxels, max_pair_evals, tm, t_all,
           windows=None, seats=None, iso_method=None, opening_radius_mm=None, final_opening=True):
    if not isinstance(footprint, FootprintSpec):
        raise GuideBodyError("footprint phải là FootprintSpec")
    if isinstance(sleeves, (str, bytes)) or not hasattr(sleeves, "__len__") or len(sleeves) == 0:
        raise GuideBodyError("sleeves: cần dãy SleevePlacement không rỗng")
    for sp in sleeves:
        if not isinstance(sp, SleevePlacement):
            raise GuideBodyError("sleeves: phần tử phải là SleevePlacement")
    aut = _num(axis_unit_tol, "axis_unit_tol")
    if aut >= 1.0:
        raise GuideBodyError("axis_unit_tol phải < 1")
    frac = _num(max_grid_bound_fraction, "max_grid_bound_fraction")
    if frac > 1.0:
        raise GuideBodyError("max_grid_bound_fraction phải trong (0, 1]")
    fixed = []
    for i, sp in enumerate(sleeves):
        ax = np.asarray(sp.axis_lps, dtype=np.float64)
        if ax.shape != (3,) or not np.all(np.isfinite(ax)):
            raise GuideBodyError(f"ống {i}: axis_lps phải là vector 3 hữu hạn")
        for nm in ("bottom_center_lps", "reference_point_lps"):
            q = np.asarray(getattr(sp, nm), dtype=np.float64)
            if q.shape != (3,) or not np.all(np.isfinite(q)):
                raise GuideBodyError(f"ống {i}: {nm} phải là vector 3 hữu hạn")
        nrm = float(np.linalg.norm(ax))
        if abs(nrm - 1.0) > aut:
            raise GuideBodyError(f"ống {i}: |axis_lps| = {nrm:.6g} lệch 1 quá axis_unit_tol {aut} (không tự sửa vector không đơn vị)")
        fixed.append(dataclasses.replace(sp, axis_lps=tuple(float(x) for x in ax / nrm)))
    sleeves = fixed
    T = _num(thickness_mm, "thickness_mm")
    off = _num(offset_mm, "offset_mm", positive=False)
    s = _num(spacing_mm, "spacing_mm")
    gap = _num(bore_gap_mm, "bore_gap_mm", positive=False)
    if undercut not in ("block", "none"):
        raise GuideBodyError("undercut phải là 'block' hoặc 'none' (bắt buộc, không mặc định)")
    if smooth is not None and not isinstance(smooth, SmoothSpec):
        raise GuideBodyError("smooth phải là SmoothSpec hoặc None")
    if decimate is not None and not isinstance(decimate, DecimateSpec):
        raise GuideBodyError("decimate phải là DecimateSpec hoặc None")
    if T < _MIN_RES_SHELL * s:
        raise GuideBodyError(f"thickness_mm {T} < {_MIN_RES_SHELL}*spacing_mm: lưới quá thô để phân giải vỏ (giảm spacing)")
    win_list: List[WindowSpec] = []
    if windows is not None:
        if isinstance(windows, (str, bytes, WindowSpec)) or not hasattr(windows, "__len__"):
            raise GuideBodyError("windows: cần dãy WindowSpec (hoặc None)")
        for k, wsp in enumerate(windows):
            if not isinstance(wsp, WindowSpec):
                raise GuideBodyError(f"windows[{k}]: phải là WindowSpec")
            if min(wsp.size_mm) < _MIN_RES_SHELL * s:
                raise GuideBodyError(f"cửa sổ {k}: kích thước nhỏ nhất {min(wsp.size_mm)} < {_MIN_RES_SHELL}*spacing_mm: "
                                     f"lưới quá thô để phân giải cửa sổ (giảm spacing)")
            win_list.append(wsp)
    if seats is None:
        seat_list: List[Optional[SleeveSeatSpec]] = [None] * len(sleeves)
    else:
        if isinstance(seats, (str, bytes, SleeveSeatSpec)) or not hasattr(seats, "__len__") or len(seats) != len(sleeves):
            raise GuideBodyError("seats: cần dãy cùng độ dài sleeves (phần tử SleeveSeatSpec hoặc None)")
        seat_list = list(seats)
        for k, st in enumerate(seat_list):
            if st is not None and not isinstance(st, SleeveSeatSpec):
                raise GuideBodyError(f"seats[{k}]: phải là SleeveSeatSpec hoặc None")
    bore_r = []
    seat_r: List[Optional[float]] = []
    for i, (sp, st) in enumerate(zip(sleeves, seat_list)):
        if st is None:
            bore_r.append(0.5 * bore_diameter_mm(sp.sleeve.inner_diameter_mm, gap))
            seat_r.append(None)
            continue
        rc, rs = 0.5 * st.channel_diameter_mm, 0.5 * st.seat_diameter_mm
        if st.channel_diameter_mm < sp.sleeve.inner_diameter_mm - 1e-12:
            raise GuideBodyError(
                f"hốc {i}: đường kính kênh seat {st.channel_diameter_mm:.4g} mm < "
                f"đường kính trong sleeve {sp.sleeve.inner_diameter_mm:.4g} mm (hẹp hơn lỗ sleeve/mũi khoan)"
            )
        if rs - rc < _MIN_RES_SHELL * s:
            raise GuideBodyError(f"hốc {i}: bậc (r_seat - r_kênh = {rs - rc:.4g}) < {_MIN_RES_SHELL}*spacing_mm: lưới quá thô")
        if rs >= 0.5 * sp.sleeve.outer_diameter_mm:
            raise GuideBodyError(f"hốc {i}: bán kính seat {rs:.4g} >= bán kính ngoài ống {0.5 * sp.sleeve.outer_diameter_mm:.4g}"
                                 " (hốc xóa hết thành ống)")
        if st.shoulder_from_bottom_mm > sp.sleeve.total_height_mm:
            raise GuideBodyError(f"hốc {i}: vai {st.shoulder_from_bottom_mm} mm nằm ngoài sleeve (0..{sp.sleeve.total_height_mm})")
        if st.opening_side == "coronal":
            socket_depth = sp.sleeve.total_height_mm - st.shoulder_from_bottom_mm
            channel_depth = st.shoulder_from_bottom_mm
        else:
            socket_depth = st.shoulder_from_bottom_mm
            channel_depth = sp.sleeve.total_height_mm - st.shoulder_from_bottom_mm
        if not math.isfinite(socket_depth) or socket_depth <= 0.0 or socket_depth < _MIN_RES_SHELL * s:
            raise GuideBodyError(
                f"hốc {i}: chiều sâu khả dụng của hốc {socket_depth:.4g} mm < {_MIN_RES_SHELL}*spacing_mm "
                f"(hốc rỗng chiều sâu 0 hoặc lưới quá thô để phân giải hốc bậc thang)"
            )
        if not math.isfinite(channel_depth) or channel_depth <= 0.0 or channel_depth < _MIN_RES_SHELL * s:
            raise GuideBodyError(
                f"hốc {i}: chiều sâu đoạn kênh dưới vai {channel_depth:.4g} mm < {_MIN_RES_SHELL}*spacing_mm "
                f"(không đủ chiều cao tạo vai bậc thang)"
            )
        bore_r.append(rc)
        seat_r.append(rs)
    for i, r in enumerate(bore_r):
        if r < _MIN_RES_SHELL * s:
            raise GuideBodyError(f"lỗ khoan {i}: bán kính {r:.4g} < {_MIN_RES_SHELL}*spacing_mm: lưới quá thô")
        if r >= 0.5 * sleeves[i].sleeve.outer_diameter_mm:
            raise GuideBodyError(f"lỗ khoan {i}: bán kính >= bán kính ngoài sleeve (bore_gap_mm quá lớn)")

    bound0 = _BOUND * s * (1.0 + 1e-6) + _ISO_SHIFT * s
    if off > 0.0 and bound0 > frac * off:
        raise GuideBodyError(f"cận lưới {bound0:.4f} mm > max_grid_bound_fraction {frac} * offset {off} mm: giảm spacing_mm")
    if bound0 > frac * T:
        raise GuideBodyError(f"cận lưới {bound0:.4f} mm > max_grid_bound_fraction {frac} * thickness {T} mm: giảm spacing_mm")

    t0 = time.perf_counter()
    V, F, _ = validate_closed_mesh(vertices, faces)
    R = footprint.rotation()
    org = footprint.origin_lps
    Vr = (V - org) @ R.T
    poly = footprint.polygon_uv_mm
    margin = off + T + 3.0 * s
    band = off + T + 2.0 * s

    # Only the material surrounding an unflanged seat is reinforced. Plain
    # sleeves and explicit lip profiles retain their specified outer surface.
    allowance = 1.1 * s
    housing_inflate = [allowance if opening_radius_mm is not None and st is not None
                       and sp.sleeve.lip is None and sp.sleeve.height_mm > 2.0 * allowance else 0.0
                       for sp, st in zip(sleeves, seat_list)]

    # --- hộp lưới trong khung (u, v, w)
    lo = np.array([poly[:, 0].min() - margin, poly[:, 1].min() - margin, footprint.w_min_mm - margin])
    hi = np.array([poly[:, 0].max() + margin, poly[:, 1].max() + margin, footprint.w_max_mm + margin])
    tube_geo = []
    for sp, inflate in zip(sleeves, housing_inflate):
        a_w = np.asarray(sp.axis_lps, dtype=np.float64)
        pb = R @ (np.asarray(sp.bottom_center_lps) - org)
        pr = R @ (np.asarray(sp.reference_point_lps) - org)
        rr = 0.5 * (sp.sleeve.lip.diameter_mm if sp.sleeve.lip is not None else sp.sleeve.outer_diameter_mm)
        # The existing two-step pad contains the radial allowance. Keep
        # the sampling lattice anchored to the nominal housing.
        tlo = np.minimum(pb, pr) - rr - 2.0 * s
        thi = np.maximum(pb, pr) + rr + 2.0 * s
        tube_geo.append((pb, R @ a_w, tlo - inflate, thi + inflate))
        lo = np.minimum(lo, tlo)
        hi = np.maximum(hi, thi)
    if undercut == "block":
        tri = Vr[F]
        tmin, tmax = tri.min(axis=1), tri.max(axis=1)
        inter = (tmax[:, 0] >= lo[0]) & (tmin[:, 0] <= hi[0]) & (tmax[:, 1] >= lo[1]) & (tmin[:, 1] <= hi[1])
        if np.any(inter):
            lo[2] = min(lo[2], float(tmin[inter, 2].min()) - margin)
    shape_f = np.ceil((hi - lo) / s) + 1.0
    n_vox_f = float(np.prod(shape_f))
    if not math.isfinite(n_vox_f) or n_vox_f > float(max_voxels):
        raise GuideBodyError(f"lưới {n_vox_f:.3g} nút vượt giới hạn bộ nhớ {int(max_voxels)}: tăng spacing_mm hoặc thu nhỏ footprint")
    shape = (int(shape_f[0]), int(shape_f[1]), int(shape_f[2]))
    xs = lo[0] + s * np.arange(shape[0])
    ys = lo[1] + s * np.arange(shape[1])
    zs = lo[2] + s * np.arange(shape[2])

    sdg = _cached_sdf(Vr, F, lo, shape, s, band, max_voxels, max_pair_evals)
    D = sdg.phi
    sdf_backend_used = sdg.backend  # provenance (A11-08)
    tm["sdf"] = time.perf_counter() - t0

    native_vox = _native_guide_vox_module()
    csg_backend_used = "python"
    iso_backend_used = ""
    guide_vox_native_used = False

    def carve_bores_and_seats(fld_arr: np.ndarray, with_seats: bool) -> None:
        for i, (pb, a_r, _, _) in enumerate(tube_geo):
            r = np.float32(bore_r[i])
            DY, DZ = np.meshgrid(ys - pb[1], zs - pb[2], indexing="ij")
            dyz2 = DY * DY + DZ * DZ
            tt_yz = DY * a_r[1] + DZ * a_r[2]
            st_i = seat_list[i] if (with_seats and seat_r[i] is not None) else None
            sr_i = seat_r[i] if st_i is not None else None
            for ix in range(shape[0]):
                dx = xs[ix] - pb[0]
                tt = dx * a_r[0] + tt_yz
                rho = np.sqrt(np.maximum(dx * dx + dyz2 - tt * tt, 0.0)).astype(np.float32)
                np.maximum(fld_arr[ix], r - rho, out=fld_arr[ix])
                if st_i is not None and sr_i is not None:
                    sd = _seat_sd(rho.astype(np.float64), -tt, sr_i, st_i.shoulder_from_bottom_mm, st_i.opening_side)
                    np.maximum(fld_arr[ix], (-sd).astype(np.float32), out=fld_arr[ix])

    # --- vỏ ∩ footprint; block: vỏ của vật "đã chặn undercut" S_sw (giải phẫu quét theo +w)
    t0 = time.perf_counter()
    Dsh = D
    if undercut == "block":
        # khoảng cách tới S_sw = min_{t>=0} D(x - t w) (khoảng cách tới hợp = min khoảng cách) = min chạy theo cột
        Dsh = np.minimum.accumulate(D, axis=2)
    polygon = _polygon_sd(xs, ys, poly)[:, :, None]
    zlo = (np.float32(footprint.w_min_mm) - zs.astype(np.float32))[None, None, :]
    zhi = (zs.astype(np.float32) - np.float32(footprint.w_max_mm))[None, None, :]

    def constrain_shell(fld: np.ndarray) -> None:
        np.maximum(fld, np.float32(off) - Dsh, out=fld)
        np.maximum(fld, polygon, out=fld)
        np.maximum(fld, zlo, out=fld)
        np.maximum(fld, zhi, out=fld)

    Fld = Dsh - np.float32(off + T)
    constrain_shell(Fld)
    # Finding #5: reject an empty clipped intaglio shell BEFORE unioning sleeve housings,
    # and preserve the shell support mask through every subsequent cut and opening.
    shell_support_mask = Fld < 0
    if not np.any(shell_support_mask):
        raise GuideBodyError(
            "vỏ máng rỗng trước khi ghép ống: footprint/w-range không giao với vùng giải phẫu [offset, offset+thickness]"
        )
    thin_info: Optional[Dict[str, Any]] = None
    if opening_radius_mm is not None:
        if not final_opening:
            # Shell-only pass: cut before opening, otherwise the channel
            # creates an unprocessed knife edge under the housing.
            carve_bores_and_seats(Fld, with_seats=True)
        Fld, thin_info = morphological_opening_field(Fld, s, float(opening_radius_mm))
        thin_info["housing_inflate_mm"] = housing_inflate
        if not np.any(Fld < 0):
            raise GuideBodyError("vỏ máng rỗng sau khi mở hình thái trước khi ghép ống")
    tm["shell"] = time.perf_counter() - t0

    # --- ống: trường, kiểm va chạm trên hộp con
    t0 = time.perf_counter()
    cap = np.float32(2.0 * s)
    all_uninflated = all(inflate == 0.0 for inflate in housing_inflate)
    csg_full_specs: List[Any] = []
    tubes: List[Tuple[Tuple[slice, slice, slice], np.ndarray, np.ndarray]] = []
    for i, (sp, (pb, a_r, tlo, thi), inflate) in enumerate(zip(sleeves, tube_geo, housing_inflate)):
        i0 = np.maximum(np.floor((tlo - lo) / s).astype(int), 0)
        i1 = np.minimum(np.ceil((thi - lo) / s).astype(int) + 1, np.asarray(shape))
        sl = (slice(i0[0], i1[0]), slice(i0[1], i1[1]), slice(i0[2], i1[2]))
        sub_shape = (int(i1[0] - i0[0]), int(i1[1] - i0[1]), int(i1[2] - i0[2]))
        ft: Optional[np.ndarray] = None
        if native_vox is not None and inflate == 0.0 and all(d > 0 for d in sub_shape):
            try:
                h_spec = _build_sleeve_csg_spec(
                    native_vox, pb, a_r, sp, bore_radius=0.0, seat_spec=None
                )
                sub_lo = (float(xs[sl[0].start]), float(ys[sl[1].start]), float(zs[sl[2].start]))
                ft_buf = np.full(sub_shape, cap, dtype=np.float32)
                native_vox.eval_sleeve_csg(
                    ft_buf, sub_lo, (float(s), float(s), float(s)), [h_spec], n_threads=0, inplace=True
                )
                ft = ft_buf
                guide_vox_native_used = True
            except native_vox.GuideVoxUnavailableError:
                native_vox = None
            except (ValueError, RuntimeError) as exc:
                raise GuideBodyError(f"eval_sleeve_csg thất bại: {exc}") from exc
        if ft is None:
            gx, gy, gz = np.meshgrid(xs[sl[0]], ys[sl[1]], zs[sl[2]], indexing="ij")
            pr_pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
            pw = pr_pts @ R + org
            ft = np.minimum(_housing_field(pw, sp, inflate), float(cap)).astype(np.float32).reshape(gx.shape)
        ii, jj, kk = np.nonzero(ft < 0)
        if ii.size == 0:
            raise GuideBodyError(f"ống {i}: nằm ngoài lưới/không có thể tích (spacing quá thô?)")
        pts_solid = np.stack([xs[sl[0]][ii], ys[sl[1]][jj], zs[sl[2]][kk]], axis=1)
        tubes.append((sl, ft, (ii, jj, kk, pts_solid)))
    if native_vox is not None and all_uninflated:
        csg_full_specs = [
            _build_sleeve_csg_spec(
                native_vox, pb, a_r, sp, bore_radius=bore_r[i], seat_spec=seat_list[i]
            )
            for i, (sp, (pb, a_r, _, _)) in enumerate(zip(sleeves, tube_geo))
        ]
    for i, (sp, (pb, a_r, _, _)) in enumerate(zip(sleeves, tube_geo)):
        sl, ft, (ii, jj, kk, pts_solid) = tubes[i]
        rho_i = _rho(pts_solid, pb, a_r)
        in_bore = rho_i < bore_r[i]
        Dsub = D[sl][ii, jj, kk]
        ann = ~in_bore
        if np.any(ann & (Dsh[sl][ii, jj, kk] < np.float32(off))):
            raise GuideBodyError(f"ống {i} chạm giải phẫu (hoặc nằm trong bóng undercut khi block): "
                                 f"có điểm thân ống cách mesh < khe hở {off} mm")
        if np.any(in_bore & (Dsub < 0)):
            raise GuideBodyError(f"lỗ khoan {i} bị chặn: giải phẫu nằm trong đường khoan tại vùng sleeve")
        for j, (spj, (pbj, aj, _, _)) in enumerate(zip(sleeves, tube_geo)):
            if j == i:
                continue
            if np.any(_rho(pts_solid, pbj, aj) < bore_r[j]):
                raise GuideBodyError(f"lỗ khoan {j} bị ống {i} chặn")
            slj, ftj, _ = tubes[j]
            lo_i = [max(sl[k].start, slj[k].start) for k in range(3)]
            hi_i = [min(sl[k].stop, slj[k].stop) for k in range(3)]
            if all(hi_i[k] > lo_i[k] for k in range(3)):
                a_ = ft[lo_i[0] - sl[0].start:hi_i[0] - sl[0].start, lo_i[1] - sl[1].start:hi_i[1] - sl[1].start,
                        lo_i[2] - sl[2].start:hi_i[2] - sl[2].start]
                b_ = ftj[lo_i[0] - slj[0].start:hi_i[0] - slj[0].start, lo_i[1] - slj[1].start:hi_i[1] - slj[1].start,
                         lo_i[2] - slj[2].start:hi_i[2] - slj[2].start]
                if j > i and np.any((a_ < 0) & (b_ < 0)):
                    raise GuideBodyError(f"ống {i} và {j} chồng lấn")
    # đường khoan vs giải phẫu: đo LIÊN TỤC (chính xác, không lấy mẫu lưới) trên mesh răng đầu vào dọc đoạn sleeve; bắt vật mỏng
    # hơn bước lưới nằm lọt giữa hai lớp nút trong lòng lỗ (lưới chỉ thấy nút có D<0)
    for i, sp in enumerate(sleeves):
        pb_w = np.asarray(sp.bottom_center_lps, dtype=np.float64)
        up = np.asarray(sp.reference_point_lps, dtype=np.float64) - pb_w
        L_i = float(np.linalg.norm(up))
        rm = min_rho_clipped(V, F, pb_w, up, 0.0, L_i)
        if rm < bore_r[i]:
            raise GuideBodyError(f"lỗ khoan {i} bị giải phẫu chặn (đo liên tục trên mesh răng): khoảng cách tối thiểu "
                                 f"từ trục tới mesh trong đoạn sleeve {rm:.4f} mm < bán kính lỗ {bore_r[i]:.4f} mm")
    # hợp ống rồi trừ lỗ khoan (+ cửa sổ nếu truyền csg_windows)
    def apply_housings(
        fld: np.ndarray,
        *,
        csg_windows: Optional[Sequence[Any]] = None,
        local_housing_cap: bool = False,
    ) -> bool:
        nonlocal native_vox, csg_backend_used, guide_vox_native_used
        if local_housing_cap:
            for sl, ft, _ in tubes:
                np.minimum(fld[sl], ft, out=fld[sl])
        if native_vox is not None and all_uninflated and csg_full_specs:
            if local_housing_cap and csg_windows is None:
                # Match Python's narrow-band housing cap (ft <= 2*s inside each sleeve bbox)
                # before _smooth_opening clips at +/-3*s, while keeping native bore/seat carving.
                f_min = float(np.min(fld))
                max_depth = max(
                    max(
                        0.5 * float(sp.sleeve.outer_diameter_mm),
                        0.5 * float(sp.sleeve.lip.diameter_mm) if sp.sleeve.lip is not None else 0.0,
                        float(sp.sleeve.total_height_mm),
                    )
                    for sp in sleeves
                )
                base_lo = min(f_min, -max_depth)
                cand_lo = base_lo - max(1.0, abs(base_lo) * 1e-3)
                if math.isfinite(cand_lo) and abs(cand_lo) < float(np.finfo(np.float32).max) * 0.5:
                    lo_val = np.float32(cand_lo)
                    if math.isfinite(float(lo_val)) and float(lo_val) < base_lo:
                        try:
                            hard_buf = np.full(fld.shape, lo_val, dtype=np.float32)
                            native_vox.eval_sleeve_csg(
                                hard_buf,
                                (float(lo[0]), float(lo[1]), float(lo[2])),
                                (float(s), float(s), float(s)),
                                csg_full_specs,
                                windows=None,
                                n_threads=0,
                                inplace=True,
                            )
                            np.maximum(fld, hard_buf, out=fld)
                            csg_backend_used = "native_cpp"
                            guide_vox_native_used = True
                            return False
                        except native_vox.GuideVoxUnavailableError:
                            native_vox = None
                        except (ValueError, RuntimeError) as exc:
                            raise GuideBodyError(f"eval_sleeve_csg thất bại: {exc}") from exc
            elif not local_housing_cap:
                try:
                    if not fld.flags.c_contiguous or not fld.flags.aligned or fld.dtype != np.float32:
                        fld_c = np.ascontiguousarray(fld, dtype=np.float32)
                        native_vox.eval_sleeve_csg(
                            fld_c,
                            (float(lo[0]), float(lo[1]), float(lo[2])),
                            (float(s), float(s), float(s)),
                            csg_full_specs,
                            windows=csg_windows,
                            n_threads=0,
                            inplace=True,
                        )
                        fld[...] = fld_c
                    else:
                        native_vox.eval_sleeve_csg(
                            fld,
                            (float(lo[0]), float(lo[1]), float(lo[2])),
                            (float(s), float(s), float(s)),
                            csg_full_specs,
                            windows=csg_windows,
                            n_threads=0,
                            inplace=True,
                        )
                    csg_backend_used = "native_cpp"
                    guide_vox_native_used = True
                    return csg_windows is not None
                except native_vox.GuideVoxUnavailableError:
                    native_vox = None
                except (ValueError, RuntimeError) as exc:
                    raise GuideBodyError(f"eval_sleeve_csg thất bại: {exc}") from exc
        if not local_housing_cap:
            for sl, ft, _ in tubes:
                np.minimum(fld[sl], ft, out=fld[sl])
        carve_bores_and_seats(fld, with_seats=True)
        csg_backend_used = "python" if all_uninflated else "python_inflated"
        return False

    apply_housings(Fld, local_housing_cap=(opening_radius_mm is not None))
    tm["tubes_bores"] = time.perf_counter() - t0
    # --- cửa sổ: hộp có hướng trừ ở trường (BSR bước 2), chỉ tính trên hộp con bao cửa sổ + 3 ô (ngoài đó -sd < -3s
    # nên max(F, -sd) không đổi dấu tại bất kỳ cạnh lưới nào cắt mức 0)
    def _local_patch_euler(sub_fld: np.ndarray, *, ignore_closed_micro: bool = False) -> int:
        from ivn.mesh_offset import _TIE_EPS, _extract_isosurface

        phi = sub_fld.astype(np.float32) + np.float32(_ISO_SHIFT * s)
        tie = phi == 0
        if np.any(tie):
            phi[tie] = np.float32(_TIE_EPS * s)
        pv, pf = _extract_isosurface(phi, s, np.zeros(3, dtype=np.float64))
        if pf.shape[0] == 0:
            return 0
        nv = int(pv.shape[0])
        ed = np.concatenate([pf[:, [0, 1]], pf[:, [1, 2]], pf[:, [2, 0]]], axis=0)
        elo = np.minimum(ed[:, 0], ed[:, 1]).astype(np.int64)
        ehi = np.maximum(ed[:, 0], ed[:, 1]).astype(np.int64)
        ekey = elo * max(1, nv) + ehi
        u_ekey, e_cnt = np.unique(ekey, return_counts=True)
        if not ignore_closed_micro:
            return int(int(np.unique(pf).shape[0]) - int(u_ekey.shape[0]) + int(pf.shape[0]))
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        g = coo_matrix((np.ones(ed.shape[0], dtype=np.int8), (ed[:, 0], ed[:, 1])), shape=(nv, nv))
        ncomp, lab = connected_components(g, directed=False)
        v_cnt = np.bincount(lab[np.unique(pf)], minlength=ncomp)
        f_cnt = np.bincount(lab[pf[:, 0]], minlength=ncomp)
        u_e0 = u_ekey // max(1, nv)
        e_comp = np.bincount(lab[u_e0], minlength=ncomp)
        bnd_e0 = u_e0[e_cnt == 1]
        bnd_comp = np.bincount(lab[bnd_e0], minlength=ncomp) if bnd_e0.size else np.zeros(ncomp, dtype=np.int64)
        chi_comp = v_cnt - e_comp + f_cnt
        keep = (f_cnt > 0) & ~((bnd_comp == 0) & (chi_comp == 2) & (f_cnt < 32))
        return int(chi_comp[keep].sum())

    t0 = time.perf_counter()
    win_checks: List[Dict[str, Any]] = []
    window_cuts = []
    window_hits_housing: List[bool] = []
    win_expected_delta_genus: List[int] = []
    pre_win_patches: List[np.ndarray] = []
    if win_list:
        pre_housings_mask = np.zeros(shape, dtype=bool)
        for sl_t, ft_t, _ in tubes:
            pre_housings_mask[sl_t] |= ft_t < 0
    for k, wsp in enumerate(win_list):
        cf = (wsp.corners_lps() - org) @ R.T
        i0 = np.maximum(np.floor((cf.min(axis=0) - 3.0 * s - lo) / s).astype(int), 0)
        i1 = np.minimum(np.ceil((cf.max(axis=0) + 3.0 * s - lo) / s).astype(int) + 1, np.asarray(shape))
        if np.any(i1 <= i0):
            raise GuideBodyError(f"cửa sổ {k} nằm ngoài lưới thân máng (không cắt gì): kiểm vị trí cửa sổ")
        gx, gy, gz = np.meshgrid(xs[i0[0]:i1[0]], ys[i0[1]:i1[1]], zs[i0[2]:i1[2]], indexing="ij")
        pf = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        sd = wsp.signed_distance(pf @ R + org).reshape(gx.shape)
        sl = tuple(slice(int(a), int(b)) for a, b in zip(i0, i1))
        cut = (-sd).astype(np.float32)
        window_cuts.append((sl, cut))
        window_hits_housing.append(bool(np.any(pre_housings_mask[sl] & (cut > 0))))
        pre_win_patches.append(Fld[sl].copy())
    if win_list:
        del pre_housings_mask
    ignore_micro_patch = opening_radius_mm is not None
    for k, (wsp, (sl, cut), hits_h, base_patch) in enumerate(
        zip(win_list, window_cuts, window_hits_housing, pre_win_patches)
    ):
        sub = Fld[sl]
        before = int(np.count_nonzero(sub < 0))
        if int(np.count_nonzero(np.maximum(base_patch, cut) < 0)) == int(np.count_nonzero(base_patch < 0)):
            raise GuideBodyError(f"cửa sổ {k} không cắt vật liệu máng nào (đặt sai chỗ?): từ chối thay vì bỏ qua âm thầm")
        chi_base = _local_patch_euler(base_patch, ignore_closed_micro=ignore_micro_patch)
        chi_ind = _local_patch_euler(np.maximum(base_patch, cut), ignore_closed_micro=ignore_micro_patch)
        d_chi_ind = chi_ind - chi_base
        chi_prev = _local_patch_euler(sub, ignore_closed_micro=ignore_micro_patch)
        np.maximum(sub, cut, out=sub)
        if before == int(np.count_nonzero(sub < 0)):
            raise GuideBodyError(f"cửa sổ {k} không cắt vật liệu máng nào (đặt sai chỗ?): từ chối thay vì bỏ qua âm thầm")
        chi_seq = _local_patch_euler(sub, ignore_closed_micro=ignore_micro_patch)
        d_chi_seq = chi_seq - chi_prev
        if not hits_h:
            if d_chi_ind != -2 or d_chi_seq != -2:
                raise GuideBodyError(
                    f"cửa sổ {k} không tạo đủ lỗ xuyên kín hoặc cắt khuyết mép ngoài "
                    f"(delta_euler={d_chi_ind}/{d_chi_seq}, kỳ vọng -2)"
                )
        else:
            if d_chi_ind > -2 or d_chi_seq > -2 or (d_chi_seq % 2) != 0:
                raise GuideBodyError(
                    f"cửa sổ {k} chạm ống nhưng không tạo đủ lỗ xuyên kín "
                    f"(delta_euler={d_chi_ind}/{d_chi_seq})"
                )
        d_gen = (-d_chi_seq) // 2
        win_expected_delta_genus.append(int(d_gen))
        win_checks.append({
            "size_mm": list(wsp.size_mm),
            "center_lps": [float(x) for x in wsp.matrix_lps[:3, 3]],
            "nodes_removed": before - int(np.count_nonzero(sub < 0)),
            "hits_housing": hits_h,
            "delta_genus": int(d_gen),
        })
    del pre_win_patches
    tm["windows"] = time.perf_counter() - t0

    if opening_radius_mm is not None:
        # Reconstruct the analytic housing instead of splicing two unrelated
        # fields at a binary mask. The old splice left sub-cell folds at the
        # bottom edge. Restore all hard cuts in the original CSG order.
        if final_opening:
            Fld, thin_info["final"] = morphological_opening_field(Fld, s, float(opening_radius_mm))
        Fld = _smooth_opening(Fld, s)
        constrain_shell(Fld)
        csg_win_specs = (
            [_build_window_csg_spec(native_vox, wsp, R, org) for wsp in win_list]
            if (native_vox is not None and all_uninflated and win_list)
            else None
        )
        windows_applied = apply_housings(Fld, csg_windows=csg_win_specs)
        if not windows_applied:
            for sl, cut in window_cuts:
                np.maximum(Fld[sl], cut, out=Fld[sl])
        # Full cell diagonal around the analytic housing, including seat and bore.
        sleeve_nodes = np.zeros(shape, dtype=bool)
        for sl, ft, _ in tubes:
            sleeve_nodes[sl] |= ft <= _PROTECT_BAND * s
        Fld, isl = drop_thin_islands(Fld, float(opening_radius_mm), _ISO_SHIFT * s, protected=sleeve_nodes)
        del sleeve_nodes
        thin_info = {**(thin_info or {}), **isl, "final_opening": bool(final_opening)}
    edge_neg = (Fld[0] < 0).any() or (Fld[-1] < 0).any() or (Fld[:, 0] < 0).any() or (Fld[:, -1] < 0).any() \
        or (Fld[:, :, 0] < 0).any() or (Fld[:, :, -1] < 0).any()
    if edge_neg:
        raise GuideBodyError("vật liệu chạm biên lưới (bất thường): từ chối")
    if not np.any(Fld < 0):
        raise GuideBodyError("thân rỗng: footprint/w-range không giao với vùng cách mesh [offset, offset+thickness]")

    # Finding #5: verify surviving intaglio shell support outside housing-only regions AND
    # positive-volume continuous 6-connected attachment from EVERY sleeve housing to that support.
    final_solid_mask = (Fld + np.float32(_ISO_SHIFT * s)) < 0
    all_housings_mask = np.zeros(shape, dtype=bool)
    for sl, ft, _ in tubes:
        all_housings_mask[sl] |= ft < 0
    surviving_shell = final_solid_mask & shell_support_mask
    surviving_shell_non_housing = surviving_shell & ~all_housings_mask
    shell_support_voxels = int(np.count_nonzero(surviving_shell_non_housing))
    if shell_support_voxels == 0:
        raise GuideBodyError(
            "không còn phần vỏ tựa giải phẫu trong dải [offset, offset+thickness] sau khi cắt/mở "
            "(từ chối ống nổi đơn độc không có thân máng tựa răng/niêm mạc)"
        )
    from scipy.ndimage import label as _nd_label

    solid_labels, _ = _nd_label(final_solid_mask)
    shell_comp_ids = {int(c) for c in np.unique(solid_labels[surviving_shell_non_housing]) if c > 0}
    for i, (sl, ft, _) in enumerate(tubes):
        h_solid = final_solid_mask[sl] & (ft < 0)
        if not np.any(h_solid):
            raise GuideBodyError(f"ống {i}: không còn thể tích thân ống sau khi cắt/mở")
        h_comp_ids = {int(c) for c in np.unique(solid_labels[sl][h_solid]) if c > 0}
        if not (h_comp_ids & shell_comp_ids):
            raise GuideBodyError(
                f"ống {i} tách rời: không gắn liên tục có thể tích dương vào phần vỏ tựa giải phẫu sau mọi phép cắt"
            )
    del final_solid_mask, all_housings_mask, surviving_shell, surviving_shell_non_housing, solid_labels, shell_support_mask

    t0 = time.perf_counter()
    # Apply the same inward shift exactly once, including on the tets retry.
    Fld += np.float32(_ISO_SHIFT * s)
    if opening_radius_mm is not None:
        _condition_iso_nodes(Fld, s)
    # Backend selection (measured on real_lower / real_upper 1.5M-voxel grids):
    # - Explicit "marching_tets", or "auto"/None without VTK: prefer native C++17 Kuhn MT
    #   (20-21x faster than NumPy MT, watertight, bitwise deterministic).
    # - "auto"/None WITH VTK (PythonSlicer): prefer vtkFlyingEdges3D first because Kuhn MT
    #   emits ~3.3x more triangles (slowing self-int & wall-thickness checks ~2x end-to-end),
    #   and automatically retry native C++17 Kuhn MT if FlyingEdges is non-closed/self-intersecting.
    iso_res = None
    vi: np.ndarray
    fi: np.ndarray
    iso_method_used = ""
    has_vtk = vtk_available()
    prefer_native_mt = native_vox is not None and (
        iso_method == "marching_tets"
        or (iso_method in (None, "auto") and not has_vtk)
    )
    if prefer_native_mt:
        try:
            vi, fi = _extract_native_mt(native_vox, Fld, s, lo)
            iso_method_used = "marching_tets"
            iso_backend_used = "native_cpp"
            guide_vox_native_used = True
        except native_vox.GuideVoxUnavailableError:
            native_vox = None
    if not iso_method_used:
        fe_failed = False
        if iso_method in (None, "auto") and has_vtk and native_vox is not None:
            try:
                iso_res = iso_surface(Fld, s, lo, empty_msg="iso-surface rỗng", method="flying_edges")
                vi, fi = iso_res.vertices, iso_res.faces
                iso_method_used = iso_res.method
                iso_backend_used = "vtk_flying_edges"
            except MeshError as exc:
                if "không kín" not in str(exc) and "Euler" not in str(exc):
                    raise
                fe_failed = True
                try:
                    vi, fi = _extract_native_mt(native_vox, Fld, s, lo)
                    iso_method_used = "marching_tets"
                    iso_backend_used = "native_cpp"
                    guide_vox_native_used = True
                except native_vox.GuideVoxUnavailableError:
                    native_vox = None
        if not iso_method_used:
            fallback_method = "marching_tets" if fe_failed else iso_method
            iso_res = iso_surface(Fld, s, lo, empty_msg="iso-surface rỗng", method=fallback_method)
            vi, fi = iso_res.vertices, iso_res.faces
            iso_method_used = iso_res.method
            iso_backend_used = "vtk_flying_edges" if iso_res.method == "flying_edges" else "python_marching_tets"
    tm["iso_extract"] = time.perf_counter() - t0
    # tự cắt: hai tấm bề mặt gần chạm nhau (khe/nêm dưới một ô lưới) làm iso-surface cắt chính nó dù đóng kín/đa tạp. Kiểm NGAY (mẫu hẹp, rẻ); nếu có và backend tự
    # động thì thử lại bằng marching tets (không có ca mơ hồ của marching cubes) trên CÙNG trường; còn tự cắt -> từ chối (không xuất mesh tự cắt).
    t0_si = time.perf_counter()
    def _n_self_int(vv: np.ndarray, ff: np.ndarray) -> _VerifiedStlSelfInt:
        wl = vv @ R + org
        ff_i = np.asarray(ff, dtype=np.int64)
        rd = np.asarray(wl, dtype=np.float64).astype(np.float32).astype(np.float64)
        cnt = _iso_self_intersection_count(wl, ff_i)
        return _VerifiedStlSelfInt(rd, ff_i, cnt)

    iso_si_cert = _n_self_int(vi, fi)
    si_iso = iso_si_cert.count
    iso_si_info: Dict[str, Any] = {"method": iso_method_used, "self_intersections": si_iso}
    if si_iso > 0 and iso_method in (None, "auto") and iso_method_used != "marching_tets":
        alt_v: Optional[np.ndarray] = None
        alt_f: Optional[np.ndarray] = None
        alt_backend = "python_marching_tets"
        if native_vox is not None:
            try:
                alt_v, alt_f = _extract_native_mt(native_vox, Fld, s, lo)
                alt_backend = "native_cpp"
                guide_vox_native_used = True
            except native_vox.GuideVoxUnavailableError:
                native_vox = None
        if alt_v is None or alt_f is None:
            alt = iso_surface(Fld, s, lo, empty_msg="iso-surface rỗng", method="marching_tets")
            alt_v, alt_f = alt.vertices, alt.faces
        alt_cert = _n_self_int(alt_v, alt_f)
        si_alt = alt_cert.count
        iso_si_info.update(retry_method="marching_tets", retry_self_intersections=si_alt)
        if si_alt < si_iso:
            vi, fi = alt_v, alt_f
            iso_method_used = "marching_tets"
            iso_backend_used = alt_backend
            iso_si_info["used"] = "marching_tets"
            iso_si_cert = alt_cert
            si_iso = si_alt
    tm["iso_self_int"] = time.perf_counter() - t0_si
    del Fld, D
    if si_iso > 0:
        raise GuideBodyError(f"iso-surface tự cắt {si_iso} cặp tam giác (thử lại marching tets: {iso_si_info.get('retry_self_intersections', 'không thử')}): "
                             "từ chối xuất mesh tự cắt")
    tm["iso"] = time.perf_counter() - t0
    n_iso_v, n_iso_f = int(vi.shape[0]), int(fi.shape[0])
    vw = vi @ R + org                      # về LPS
    v_iso, f_iso = vw.copy(), fi.copy()

    # --- bảo vệ đỉnh gần lỗ khoan
    def protected_mask(vv: np.ndarray) -> np.ndarray:
        m = np.zeros(vv.shape[0], dtype=bool)
        for i, sp in enumerate(sleeves):
            r_prot = seat_r[i] if seat_r[i] is not None else bore_r[i]
            m |= _rho(vv, np.asarray(sp.bottom_center_lps), np.asarray(sp.axis_lps)) <= r_prot + _PROTECT_BAND * s
        return m

    def component_check(vv, ff):
        near = protected_mask(vv)
        for sp, inflate in zip(sleeves, housing_inflate):
            near |= _housing_field(vv, sp, inflate) <= _PROTECT_BAND * s
        info = component_face_report(vv, ff, protected=near)
        if info["n_components"] != 1:
            raise GuideBodyError(f"thân gồm {info['n_components']} mảnh rời (ống không nối thân hoặc vỏ bị tách), "
                                 f"số mặt {info['face_counts']}, gần ống {info['protected_ids']}, "
                                 f"dưới ngưỡng BSR {info['below_cutoff_ids']}, không xóa theo số mặt")
        return info

    stages: Dict[str, Any] = {}

    def measure(stage, vv, ff, previous=None, _verified_stl=None):
        from scipy.ndimage import map_coordinates

        if _verified_stl is not None and (stage != "block_out" or previous is not None):
            raise GuideBodyError(f"{stage}: chỉ cho phép _verified_stl ở block_out gốc")
        try:
            report = check_prepared_surface(
                (vv, ff),
                previous_vertices=previous,
                _verified_stl=_verified_stl,
            )
        except InsertionError as exc:
            raise GuideBodyError(f"{stage}: không thể loại trừ thân mỏng hoặc gập — {exc}") from exc
        if undercut == "block":
            # Measure against the swept field, not just the unswept anatomy.
            # Include face interiors and edges where a chord can enter a recess.
            samples, _ = _surface_samples(vv, ff, s)
            coords = ((np.vstack((vv, samples)) - org) @ R.T - lo) / s
            gap = float(map_coordinates(Dsh, coords.T, order=1, mode="constant", cval=np.nan).min())
            if not math.isfinite(gap) or gap < off - bound0:
                raise GuideBodyError(f"{stage}: khe hở sau block-out {gap:.6g} mm ngoài cận lưới")
            report["min_blockout_gap_mm"] = gap
        stages[stage] = report

    components = component_check(vw, fi)
    if undercut == "block":
        measure("block_out", vw, fi, _verified_stl=iso_si_cert)
    del iso_si_cert

    smooth_disp = 0.0
    t0 = time.perf_counter()
    if smooth is not None:
        sr = taubin_smooth(vw, fi, iterations=smooth.iterations, lam=smooth.lam, mu=smooth.mu,
                           fixed_vertices=np.flatnonzero(protected_mask(vw)))
        vw = sr.vertices
        smooth_disp = float(sr.max_displacement)
    tm["smooth"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    dec_info: Dict[str, Any] = {}
    if decimate is not None:
        locks = _collapse_locks(vw, fi, protected_mask(vw), crease_angle_deg=decimate.crease_angle_deg)
        dr = decimate_quadric(vw, fi, keep_fraction=decimate.keep_fraction, max_error_mm=decimate.max_error_mm,
                              protected_vertices=np.flatnonzero(locks), preserve_stl=True)
        if locks.any():
            from scipy.spatial import cKDTree
            if np.any(cKDTree(dr.vertices).query(vw[locks])[0] != 0):
                raise GuideBodyError("Giảm mặt làm mất đỉnh khóa")
        vw, fi = dr.vertices, dr.faces
        components = component_check(vw, fi)
        measure("decimate", vw, fi)
        dec_info = {"faces_before": dr.faces_before, "faces_after": dr.faces_after, "stopped_by": dr.stopped_by,
                    "requested_fraction": float(decimate.keep_fraction), "achieved_fraction": dr.faces_after / dr.faces_before,
                    "target_reached": dr.stopped_by == "target", "crease_angle_deg": float(decimate.crease_angle_deg),
                    "max_collapse_error_mm": dr.max_collapse_error_mm, "n_locked": int(locks.sum())}
    tm["decimate"] = time.perf_counter() - t0
    if hugging is not None:
        ctx = HuggingContext(V, F, off, T, s, protected_mask(vw), checked_by_builder=True)
        try:
            vh = np.asarray(hugging(vw.copy(), fi.copy(), ctx), dtype=np.float64)
        except GuideBodyError:
            raise
        except GuideError as exc:
            raise GuideBodyError(f"hugging thất bại: {exc}") from exc
        if vh.shape != vw.shape or not np.all(np.isfinite(vh)):
            raise GuideBodyError("hugging trả về đỉnh sai hình dạng hoặc không hữu hạn")
        measure("hug", vh, fi, vw)
        vw = vh
    elif smooth is not None and decimate is None:
        measure("smooth", vw, fi, v_iso)
    del Dsh
    if not np.all(np.isfinite(vw)):
        raise GuideBodyError("đỉnh không hữu hạn sau hậu xử lý")

    # --- kiểm tra cuối trên mesh cuối
    t0 = time.perf_counter()
    dev = 0.0
    sp_pts, _sp_idx = _surface_samples(vw, fi, s)         # điểm trong mặt/cạnh (dày đặc), ngoài các đỉnh
    if smooth is not None or decimate is not None or hugging is not None:
        dev = float(max(unsigned_distance_to_mesh(v_iso, f_iso, vw).max(),
                        unsigned_distance_to_mesh(v_iso, f_iso, sp_pts).max() if sp_pts.shape[0] else 0.0))
    tol = _BOUND * s * (1.0 + 1e-6) + _ISO_SHIFT * s + dev
    rep = mesh_topology_report(vw, fi)
    if not rep.is_closed_manifold or rep.signed_volume is None or rep.signed_volume <= 0.0:
        raise GuideBodyError("mesh cuối không phải đa tạp kín định hướng ra ngoài (kiểm in thất bại)")
    if rep.n_components != 1:
        raise GuideBodyError(f"thân gồm {rep.n_components} mảnh rời (ống không nối thân hoặc vỏ bị tách)")
    if rep.n_zero_area_faces:
        raise GuideBodyError(f"mesh cuối có {rep.n_zero_area_faces} mặt diện tích 0")
    if off > 0.0 and tol >= off:
        raise GuideBodyError(f"cận {tol:.4f} mm >= khe hở {off} mm: không kiểm được khe hở (giảm spacing_mm hoặc hậu xử lý)")
    if off > 0.0 and tol > frac * off:
        raise GuideBodyError(f"cận {tol:.4f} mm > max_grid_bound_fraction {frac} * offset {off} mm")
    if tol > frac * T:
        raise GuideBodyError(f"cận {tol:.4f} mm > max_grid_bound_fraction {frac} * thickness {T} mm")
    # khe hở: đỉnh + mẫu dày đặc trong mặt/cạnh (một lần dựng cây chính xác float64 cho cả hai tập)
    min_gap_vertices, min_gap = _min_unsigned_distance_pair(V, F, vw, sp_pts)
    min_gap_vertices = float(min_gap_vertices)
    min_gap = float(min_gap)
    if min_gap < off - tol:
        raise GuideBodyError(f"khe hở đo được {min_gap:.4f} mm < offset {off} mm - cận {tol:.4f} mm")
    # lỗ khoan: (a) bán kính theo công thức trụ trên đỉnh + mẫu dày đặc; (b) ĐỘC LẬP: số quấn của mesh cuối dọc trục + vòng
    bore_min = []
    bore_axis_wn = []
    bore_exact = []
    all_pts = np.concatenate([vw, sp_pts]) if sp_pts.shape[0] else vw
    for i, sp in enumerate(sleeves):
        rho = _rho(all_pts, np.asarray(sp.bottom_center_lps), np.asarray(sp.axis_lps))
        rmin = float(rho.min())
        bore_min.append(rmin)
        if rmin < bore_r[i] - tol:
            raise GuideBodyError(f"lỗ khoan {i} bị chặn/hẹp: bán kính đo {rmin:.4f} < {bore_r[i]:.4f} - cận {tol:.4f}")
        a_u = np.asarray(sp.axis_lps, dtype=np.float64)
        tproj = (vw - np.asarray(sp.bottom_center_lps)) @ a_u
        rho_exact = min_rho_clipped(vw, fi, np.asarray(sp.bottom_center_lps), a_u, float(tproj.min()) - 1.0, float(tproj.max()) + 1.0)
        bore_exact.append(float(rho_exact))
        if rho_exact < bore_r[i] - tol:
            raise GuideBodyError(f"lỗ khoan {i} bị chặn (đo liên tục theo trục trên mesh guide): rho min {rho_exact:.4f} < "
                                 f"{bore_r[i]:.4f} - cận {tol:.4f}")
        probe = _axis_probe_points(sp, vw, 0.5 * max(bore_r[i] - tol, 0.0), s)
        wn = _winding_numbers(probe, vw, fi)
        wmax = float(np.abs(wn).max())
        bore_axis_wn.append(wmax)
        if wmax > 0.5:
            raise GuideBodyError(f"lỗ khoan {i} không thông theo phép đo độc lập: có vật liệu trên trục/trong lòng lỗ "
                                 f"(số quấn {wmax:.2f} > 0.5)")
    # cửa sổ: không còn vật liệu bên trong hộp quá cận (đo độc lập trên đỉnh + mẫu dày đặc của mesh cuối)
    for k, wsp in enumerate(win_list):
        sdv = float(wsp.signed_distance(all_pts).min())
        win_checks[k]["min_signed_distance_mm"] = sdv
        if sdv < -tol:
            raise GuideBodyError(f"cửa sổ {k}: còn mặt máng sâu {-sdv:.4f} mm trong hộp (> cận {tol:.4f})")
    # P2-2: direct build_guide_body(..., windows=[...]) enforces per-window perforation delta,
    # unconditional float32 STL manifold/genus preservation, and 4-edge closed rim checks on
    # every non-housing window so multi-window genus cancellation or housing-slot co-Windows
    # can never smuggle exterior rim notches.
    if win_list:
        expected_final_genus = len(sleeves) + sum(win_expected_delta_genus)
        if rep.genus != expected_final_genus:
            raise GuideBodyError(
                f"cửa sổ không tạo đủ lỗ xuyên kín hoặc cắt khuyết mép ngoài "
                f"(genus={rep.genus}, kỳ vọng {expected_final_genus})"
            )
        v_f32 = vw.astype(np.float32).astype(np.float64)
        topo_f32 = mesh_topology_report(v_f32, fi)
        if (
            not topo_f32.is_closed_manifold
            or topo_f32.n_components != 1
            or topo_f32.n_zero_area_faces
            or topo_f32.signed_volume is None
            or topo_f32.signed_volume <= 0.0
            or topo_f32.genus != expected_final_genus
        ):
            raise GuideBodyError(
                f"lưới STL làm tròn mất lỗ xuyên cửa sổ hoặc hỏng đa tạp "
                f"(genus={topo_f32.genus}, kỳ vọng {expected_final_genus})"
            )
        if any(not h for h in window_hits_housing):
            from ivn.guide_window import GuideWindowError, _verify_window_opening

            for k_w, (wsp_w, hits_h) in enumerate(zip(win_list, window_hits_housing)):
                if hits_h:
                    continue
                try:
                    _verify_window_opening(vw, fi, wsp_w, tol)
                    _verify_window_opening(v_f32, fi, wsp_w, tol)
                except GuideWindowError as exc:
                    raise GuideBodyError(
                        f"cửa sổ {k_w} không tạo đủ lỗ xuyên kín hoặc cắt khuyết mép ngoài — {exc}"
                    ) from exc
    # hốc seat: đo LIÊN TỤC trên tam giác trong khoảng sâu đã xác minh (không chấp nhận +inf/NaN,
    # bắt buộc có thành ngồi bao quanh trục và vai bậc thang đo được — Finding #6).
    seat_checks: List[Optional[Dict[str, Any]]] = []
    for i, sp in enumerate(sleeves):
        st = seat_list[i]
        if st is None:
            seat_checks.append(None)
            continue
        a_u = np.asarray(sp.axis_lps, dtype=np.float64)
        p0 = np.asarray(sp.bottom_center_lps, dtype=np.float64)
        u_cor = -a_u
        L_h = float(sp.sleeve.total_height_mm)
        if st.opening_side == "coronal":
            usable_depth = L_h - float(st.shoulder_from_bottom_mm)
            t_s0, t_s1 = float(st.shoulder_from_bottom_mm) + tol, L_h - tol
        else:
            usable_depth = float(st.shoulder_from_bottom_mm)
            t_s0, t_s1 = tol, float(st.shoulder_from_bottom_mm) - tol
        if not math.isfinite(usable_depth) or usable_depth <= 0.0 or t_s1 <= t_s0:
            raise GuideBodyError(
                f"hốc {i}: chiều sâu khả dụng {usable_depth:.4f} mm không đủ phân giải ngoài cận lưới {tol:.4f} mm"
            )
        rmin = float(min_rho_clipped(vw, fi, p0, u_cor, t_s0, t_s1))
        if not math.isfinite(rmin):
            raise GuideBodyError(
                f"hốc {i}: không đo được thành hốc seat (seat_radius_min_mm không hữu hạn trong [{t_s0:.3f}, {t_s1:.3f}] mm)"
            )
        if rmin < seat_r[i] - tol:
            raise GuideBodyError(f"hốc {i}: bán kính seat đo {rmin:.4f} < {seat_r[i]:.4f} - cận {tol:.4f}")
        if rmin > 0.5 * sp.sleeve.outer_diameter_mm + tol:
            raise GuideBodyError(f"hốc {i}: thiếu thành bao hốc seat (rmin={rmin:.4f} > bán kính ngoài ống)")

        # Verify circumferential seating wall AND measurable stepped shoulder around axis.
        d_all = all_pts - p0
        t_cor = d_all @ u_cor
        rho_all = np.linalg.norm(d_all - t_cor[:, None] * u_cor, axis=1)
        e1 = np.cross(u_cor, [1.0, 0.0, 0.0] if abs(u_cor[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(u_cor, e1)

        wall_msk = (t_cor >= t_s0) & (t_cor <= t_s1) & (np.abs(rho_all - seat_r[i]) <= tol + 0.5 * s)
        if not np.any(wall_msk):
            raise GuideBodyError(f"hốc {i}: không đo được mặt thành hốc seat trong khoảng sâu khả dụng")
        wall_ang = np.arctan2(d_all[wall_msk] @ e2, d_all[wall_msk] @ e1)
        wall_quads = len({int(q) % 4 for q in np.floor((wall_ang + math.pi) / (0.5 * math.pi))})
        if wall_quads < 4:
            raise GuideBodyError(f"hốc {i}: thành ngồi hốc seat không khép kín quanh trục (chỉ có {wall_quads}/4 góc phần tư)")

        sh_msk = (
            (np.abs(t_cor - float(st.shoulder_from_bottom_mm)) <= tol + 0.5 * s)
            & (rho_all >= bore_r[i] - tol)
            & (rho_all <= seat_r[i] + tol)
        )
        if not np.any(sh_msk):
            raise GuideBodyError(f"hốc {i}: không đo được mặt vai bậc thang tại {st.shoulder_from_bottom_mm:.3f} mm")
        sh_ang = np.arctan2(d_all[sh_msk] @ e2, d_all[sh_msk] @ e1)
        sh_quads = len({int(q) % 4 for q in np.floor((sh_ang + math.pi) / (0.5 * math.pi))})
        if sh_quads < 4:
            raise GuideBodyError(f"hốc {i}: vai bậc thang không đủ vòng tựa quanh trục (chỉ có {sh_quads}/4 góc phần tư)")

        seat_checks.append({
            "seat_radius_nominal_mm": seat_r[i],
            "seat_radius_min_mm": rmin,
            "channel_radius_nominal_mm": bore_r[i],
            "opening_side": st.opening_side,
            "shoulder_from_bottom_mm": st.shoulder_from_bottom_mm,
            "usable_depth_mm": float(usable_depth),
        })
    tol_t = 2.0 * tol
    if tol_t >= T:
        raise GuideBodyError(f"cận đo độ dày {tol_t:.4f} mm >= thickness {T}: giảm spacing_mm để kiểm được")
    wall_stats: Dict[str, int] = {}
    tmin, _ = min_wall_thickness(vw, fi, cap_mm=T, spacing_mm=s, fail_below_mm=T - tol_t, sample_spacing_mm=s, fail_fast=True,
                                 stats=wall_stats)
    if tmin < T - tol_t:
        raise GuideBodyError(f"thân mỏng hơn thickness: đo {tmin:.4f} mm < {T} mm - cận {tol_t:.4f} mm")
    if wall_stats["n_invalid"]:
        raise GuideBodyError(f"không đo được độ dày tại {wall_stats['n_invalid']} điểm (tia không đi trong vật rắn): fail closed")
    tm["final_checks"] = time.perf_counter() - t0
    tm["total"] = time.perf_counter() - t_all

    checks: Dict[str, Any] = {
        "components": components, "surface_stages": stages,
        "closed_manifold": True, "n_components": 1, "genus": rep.genus, "signed_volume_mm3": float(rep.signed_volume),
        "surface_area_mm2": float(rep.surface_area),
        "min_gap_mm": min_gap, "min_gap_vertices_only_mm": min_gap_vertices, "gap_required_mm": off,
        "n_dense_samples": int(sp_pts.shape[0]), "bore_axis_winding_max": bore_axis_wn,
        "max_grid_bound_fraction": frac, "axis_unit_tol": aut,
        "tolerance_mm": tol, "grid_bound_mm": _BOUND * s, "post_process_dev_mm": dev, "taubin_max_displacement_mm": smooth_disp,
        "bore_radius_min_mm": bore_min, "bore_rho_exact_min_mm": bore_exact, "bore_radius_nominal_mm": list(bore_r),
        "min_thickness_mm": tmin, "thickness_required_mm": T, "thickness_tolerance_mm": tol_t, "thickness_stats": wall_stats,
        "undercut_mode": undercut, "decimation": dec_info, "hugging": _hug_summary(hugging),
        "bore_scope": "trụ vô hạn đồng trục sleeve",
        "windows": win_checks, "seats": seat_checks, "shell_support_voxels": shell_support_voxels,
        "mesh_sha256": _mesh_sha256(vw, fi),
        "thin_opening": thin_info, "iso_self_intersection": iso_si_info,
        "iso_method": iso_method_used, "iso_backend": iso_backend_used,
        "csg_backend": csg_backend_used, "guide_vox_native": guide_vox_native_used,
        "sdf_backend": sdf_backend_used,
    }
    params = {"thickness_mm": T, "offset_mm": off, "spacing_mm": s, "bore_gap_mm": gap, "undercut": undercut,
              "n_sleeves": len(sleeves), "n_windows": len(win_list),
              "seats": [None if st is None else dataclasses.asdict(st) for st in seat_list]}
    return GuideBodyResult(vw, fi, LABEL, params, shape, n_iso_v, n_iso_f, checks, tm)


def _hug_summary(h: Any) -> Any:
    last = getattr(h, "last", None)
    if h is None:
        return False
    if last is None:
        return True
    return {"iterations": last.iterations, "exit_reason": last.exit_reason, "converged": last.converged, "rms_gap_mm": last.rms_gap_mm,
            "n_locked": last.n_locked, "n_pulled_last": last.n_pulled_last, "initial_rms_gap_mm": last.initial_rms_gap_mm,
            "max_displacement_mm": last.max_displacement_mm, "n_huggable": last.n_huggable}


def write_guide_body_stl(path: "str | Path", result: GuideBodyResult) -> int:
    """Ghi STL nhị phân của thân máng; header gắn nhãn RESEARCH ONLY - NOT FOR CLINICAL USE."""
    if not isinstance(result, GuideBodyResult):
        raise GuideBodyError("result phải là GuideBodyResult")
    return write_stl_binary(path, result.vertices, result.faces, note="K18 guide body")


_MAX_BOSS_SEGMENTS = 512  # giới hạn số phân đoạn lưới CAD chống cạn bộ nhớ / tràn số (không phải ngưỡng lâm sàng)


def build_fixation_pin_boss_mesh(
    pin: FixationPinSpec,
    *,
    boss_outer_radius_mm: float,
    bore_radius_mm: float,
    boss_length_mm: float,
    n_segments: int = 36,
) -> Tuple[np.ndarray, np.ndarray]:
    """Dựng mesh trụ rỗng (boss + lỗ dẫn chốt cố định) kín, đa tạp, định hướng ra ngoài.

    - Tô-pô hình xuyến (4 vòng x ``n_segments``): ``V = 4n``, ``F = 8n``, ``E = 12n``,
      đặc trưng Euler ``V - E + F == 0`` (genus 1), ``0`` cạnh biên/non-manifold,
      ``0`` tam giác suy biến, thể tích tứ diện có dấu dương, bất biến ``SE(3)`` ở ``1000 mm``.
    - Định hướng chính xác dọc trục chốt (từ ``entry - sleeve_offset * axis`` đi dọc ``-axis``
      một đoạn ``boss_length_mm``).
    - Fail closed (:class:`GuideBodyError`, con của :class:`GuideError`) nếu
      ``bore_radius_mm >= boss_outer_radius_mm``, có ``NaN``/``Inf``/``bool``/``np.bool_``,
      ``n_segments`` ngoài ``[8, 512]``, hoặc ``pin`` suy biến.
    """
    if not isinstance(pin, FixationPinSpec):
        raise GuideBodyError("pin phải là FixationPinSpec")
    r_out = _num(boss_outer_radius_mm, "boss_outer_radius_mm", positive=True)
    r_in = _num(bore_radius_mm, "bore_radius_mm", positive=True)
    length = _num(boss_length_mm, "boss_length_mm", positive=True)
    if r_in >= r_out or (r_out - r_in) <= 1e-9:
        raise GuideBodyError("bore_radius_mm phải nhỏ hơn boss_outer_radius_mm")
    if isinstance(n_segments, (bool, np.bool_)) or not isinstance(n_segments, (int, np.integer)):
        raise GuideBodyError(f"n_segments phải là số nguyên trong [8, {_MAX_BOSS_SEGMENTS}]")
    try:
        n = int(n_segments)
    except (OverflowError, ValueError) as exc:
        raise GuideBodyError("n_segments vượt phạm vi số nguyên hợp lệ") from exc
    if n < 8 or n > _MAX_BOSS_SEGMENTS:
        raise GuideBodyError(f"n_segments phải nằm trong [8, {_MAX_BOSS_SEGMENTS}]")

    # Kiểm tra lại dữ liệu của pin ở chế độ fail closed (chặn dữ liệu bị sửa hoặc bool/NaN).
    vec_checks = [("pin.entry_lps", pin.entry_lps), ("pin.axis_lps", pin.axis_lps)]
    if pin.u_axis_lps is not None:
        vec_checks.append(("pin.u_axis_lps", pin.u_axis_lps))
    for coord_name, raw_vec in vec_checks:
        if isinstance(raw_vec, np.ndarray) and (raw_vec.dtype == object or raw_vec.dtype.kind not in "fiu"):
            raise GuideBodyError(f"{coord_name}: phải là vector 3 số hữu hạn")
        if not isinstance(raw_vec, np.ndarray):
            try:
                elems = tuple(raw_vec)
            except TypeError as exc:
                raise GuideBodyError(f"{coord_name}: phải là vector 3 số hữu hạn") from exc
            if len(elems) != 3 or any(
                isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, float, np.integer, np.floating))
                for c in elems
            ):
                raise GuideBodyError(f"{coord_name}: phải là vector 3 số hữu hạn")
    entry = _vec3(pin.entry_lps, "pin.entry_lps")
    axis_raw = _vec3(pin.axis_lps, "pin.axis_lps")
    ax_norm = float(np.linalg.norm(axis_raw))
    if not math.isfinite(ax_norm) or ax_norm <= 1e-9:
        raise GuideBodyError("pin.axis_lps: vector hướng suy biến")
    axis = axis_raw / ax_norm
    offset = _num(pin.sleeve_offset_mm, "pin.sleeve_offset_mm", positive=False)
    pin_diam = _num(pin.diameter_mm, "pin.diameter_mm", positive=True)
    pin_rad = 0.5 * pin_diam
    if r_in < pin_rad - 1e-12:
        raise GuideBodyError("bore_radius_mm phải >= bán kính chốt cố định (va chạm lỗ dẫn chốt)")
    cos_half = math.cos(math.pi / float(n))
    # Continuous monotonic circumradius floor keeps inscribed apothem >= pin_rad for all r_in >= pin_rad
    # with zero non-monotonic drops (and preserves exact vertex radius when r_in * cos(pi/n) >= pin_rad).
    r_in_eff = max(r_in, pin_rad / cos_half)
    if not math.isfinite(r_in_eff) or r_in_eff >= r_out or (r_out - r_in_eff) <= 1e-9:
        raise GuideBodyError(
            "n_segments quá thô khiến lỗ đa giác nội tiếp nhỏ hơn bán kính chốt hoặc chạm thành ngoài boss"
        )

    # Khung trực chuẩn thuận tay phải (e1, e2, e3) với e3 = -axis (phía thân máng / coronal).
    e3 = -axis
    if pin.u_axis_lps is not None:
        u_raw = _vec3(pin.u_axis_lps, "pin.u_axis_lps")
        u_proj = u_raw - float(u_raw @ e3) * e3
        u_norm = float(np.linalg.norm(u_proj))
        if not math.isfinite(u_norm) or u_norm <= 1e-9:
            raise GuideBodyError("pin.u_axis_lps cộng tuyến với trục chốt")
        e1 = u_proj / u_norm
    else:
        k_min = int(np.argmin(np.abs(e3)))
        ref = np.zeros(3, dtype=np.float64)
        ref[k_min] = 1.0
        e1 = ref - float(ref @ e3) * e3
        e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(e3, e1)
    e2 = e2 / float(np.linalg.norm(e2))

    # Dựng đỉnh trong hệ cục bộ quanh gốc (0, 0, 0) trước khi tịnh tiến để tránh triệt tiêu số học ở 1000 mm.
    origin = entry + offset * e3
    if not np.all(np.isfinite(origin)) or not np.all(np.isfinite(origin + length * e3)):
        raise GuideBodyError("Tọa độ boss chốt cố định không hữu hạn")

    loop = ((r_in_eff, 0.0), (r_out, 0.0), (r_out, length), (r_in_eff, length))
    ang = (2.0 * math.pi / float(n)) * np.arange(n, dtype=np.float64)
    ca = np.cos(ang)[:, None]
    sa = np.sin(ang)[:, None]
    radial = ca * e1[None, :] + sa * e2[None, :]

    local_verts = np.empty((4 * n, 3), dtype=np.float64)
    for k, (rad, axial_t) in enumerate(loop):
        local_verts[k * n:(k + 1) * n] = axial_t * e3[None, :] + rad * radial

    idx = np.arange(n, dtype=np.int64)
    idx_next = (idx + 1) % n
    face_blocks = []
    for k in range(4):
        k2 = (k + 1) % 4
        a = k * n + idx
        b = k * n + idx_next
        c = k2 * n + idx_next
        d = k2 * n + idx
        face_blocks.append(np.stack((a, b, c), axis=1))
        face_blocks.append(np.stack((a, c, d), axis=1))
    faces = np.ascontiguousarray(np.vstack(face_blocks), dtype=np.int64)

    # Bảo đảm thể tích tứ diện có dấu dương tuyệt đối trong hệ cục bộ (không mất chính xác ở 1000 mm).
    tris_local = local_verts[faces]
    signed_vol = float(np.einsum("ij,ij->i", tris_local[:, 0], np.cross(tris_local[:, 1], tris_local[:, 2])).sum() / 6.0)
    if not math.isfinite(signed_vol) or abs(signed_vol) <= 0.0:
        raise GuideBodyError("Thể tích boss chốt cố định suy biến")
    if signed_vol < 0.0:
        faces = np.ascontiguousarray(faces[:, ::-1], dtype=np.int64)

    verts = np.ascontiguousarray(origin[None, :] + local_verts, dtype=np.float64)
    if not np.all(np.isfinite(verts)):
        raise GuideBodyError("Đỉnh mesh boss chốt cố định chứa NaN/Inf")
    areas = 0.5 * np.linalg.norm(
        np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]]),
        axis=1,
    )
    if not np.all(np.isfinite(areas)) or np.any(areas <= 0.0):
        raise GuideBodyError("Mesh boss chốt cố định chứa tam giác diện tích bằng 0")
    return verts, faces
