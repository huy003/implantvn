"""K24 (I2) - trục implant ỨNG VIÊN suy ra từ mesh mão bằng PCA trọng số diện tích (OPT-IN, chỉ là ứng viên).

NGHIÊN CỨU, KHÔNG DÙNG ĐIỀU TRỊ. Mức kiểm chứng: SYNTHETIC (đáp án giải tích trong ``tests/test_k24_crown_axis.py``).

Ý tưởng (viết độc lập, chỉ lấy ý tưởng PCA từ DenCT ``toothSetup.ts``, MIT, xem ``THIRD_PARTY.md``)
-------------------------------------------------------------------------------------------------
1. Hiệp phương sai của BỀ MẶT mão, tích phân chính xác trên từng tam giác: với tam giác đỉnh ``v0,v1,v2``,
   diện tích ``A``, ``S = v0+v1+v2``:  ``∫ x xᵀ dA = A/12 (Σ vᵢvᵢᵀ + S Sᵀ)``.
   Kết quả KHÔNG phụ thuộc cách chia lưới (PCA theo đỉnh thì phụ thuộc mật độ đỉnh).
2. Chọn trục theo ``axis_rule``:
   ``max_var``  - vector riêng ứng với trị riêng lớn nhất (DenCT; SAI với mão răng hàm rộng hơn cao);
   ``min_var``  - trị riêng nhỏ nhất (mão thấp-rộng: chiều cao là chiều nhỏ nhất);
   ``nearest_to_reference`` - vector riêng gần ``reference_axis_lps`` nhất (theo |cos|).
3. Cổng fail-closed: khoảng cách trị riêng (eigengap) của trục được chọn so với các trị riêng còn lại
   (chia ``λ_max``) phải >= ``min_eigengap_ratio`` (cầu/lập phương -> trục không xác định -> từ chối);
   kích thước mão theo trục <= ``max_extent_mm``.
4. Định hướng chóp bằng MASK XƯƠNG (không dùng cường độ xám): từ hai đầu mão (tâm + hình chiếu cực trị
   dọc trục) bắn hai tia ra ngoài, đếm tỉ lệ mẫu thuộc ``bone`` trên mỗi tia. Phía có tỉ lệ cao hơn là
   phía chóp (trục hướng VÀO xương, cùng quy ước ``ProstheticTarget.ideal_axis_lps``). Nếu chênh lệch
   < ``min_bone_fraction_diff`` -> raise (KHÔNG mặc định chọn +axis như DenCT).
5. Trục phải lệch ``reference_axis_lps`` < ``max_angle_to_reference_deg`` (< 90°, tương thích
   ``plan_refine.pose_from_plan``), nếu không -> raise.

Không đặt platform theo ``centroid + extent/2`` (lỗi DenCT: chỉ đúng khi tập điểm đối xứng quanh tâm; với nón
cao h lệch h/4). Platform của planner vẫn là ``ideal_platform_lps``; module này chỉ trả TRỤC và, để tham khảo,
hai đầu mão ``centroid + t_extreme * axis`` (``coronal_end_lps`` / ``apical_end_lps``), KHÔNG dùng để đặt platform.

Không có hằng số lâm sàng mặc định: mọi ngưỡng ở ``CrownAxisConfig`` đều bắt buộc.
Trục mão không phải trục implant lý tưởng (lỗ vặn vít, abutment góc, sai số đăng ký mão->CBCT truyền thẳng
thành sai số góc): kết quả chỉ được đưa vào ``SearchGridConfig.extra_axes_lps`` (nhãn nguồn ``crown_pca``),
đi qua đầy đủ đo đạc của planner và ``decide``; không bao giờ thay ``ideal_axis_lps``.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .crown import CrownError, _MeshQueryAccel
from .crown_tibase import CrownTiBaseResult
from .geom.grid import LabelMap
from .mesh_offset import _point_tri_closest
from .mesh_ops import mesh_topology_report
from .mesh_qc import MeshError, check_mesh

AXIS_RULES: tuple[str, ...] = ("max_var", "min_var", "nearest_to_reference")
SOURCE_TAG = "crown_pca"


class CrownAxisError(CrownError, ValueError):
    """Không suy ra được trục mão một cách đáng tin - fail closed."""


def _finite_pos(value: object, name: str, *, upper: float | None = None, upper_open: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CrownAxisError(f"{name}: phải là số thực, nhận {value!r}")
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise CrownAxisError(f"{name}: phải là số hữu hạn > 0, nhận {value!r}")
    if upper is not None and (v >= upper if upper_open else v > upper):
        raise CrownAxisError(f"{name}: phải {'<' if upper_open else '<='} {upper}, nhận {value!r}")
    return v


@dataclass(frozen=True)
class CrownAxisConfig:
    """Tham số BẮT BUỘC (không có mặc định). Giá trị do người duyệt cấu hình, không phải ngưỡng lâm sàng."""

    axis_rule: str
    min_eigengap_ratio: float
    max_extent_mm: float
    max_angle_to_reference_deg: float
    min_bone_fraction_diff: float
    ray_length_mm: float
    ray_step_mm: float

    def __post_init__(self) -> None:
        if self.axis_rule not in AXIS_RULES:
            raise CrownAxisError(f"axis_rule: phải thuộc {AXIS_RULES}, nhận {self.axis_rule!r}")
        object.__setattr__(
            self, "min_eigengap_ratio", _finite_pos(self.min_eigengap_ratio, "min_eigengap_ratio", upper=1.0, upper_open=False)
        )
        object.__setattr__(self, "max_extent_mm", _finite_pos(self.max_extent_mm, "max_extent_mm"))
        object.__setattr__(
            self,
            "max_angle_to_reference_deg",
            _finite_pos(self.max_angle_to_reference_deg, "max_angle_to_reference_deg", upper=90.0),
        )
        object.__setattr__(
            self,
            "min_bone_fraction_diff",
            _finite_pos(self.min_bone_fraction_diff, "min_bone_fraction_diff", upper=1.0, upper_open=False),
        )
        ray_len = _finite_pos(self.ray_length_mm, "ray_length_mm")
        ray_step = _finite_pos(self.ray_step_mm, "ray_step_mm")
        if ray_step > ray_len:
            raise CrownAxisError(f"ray_step_mm ({ray_step}) không được lớn hơn ray_length_mm ({ray_len})")
        object.__setattr__(self, "ray_length_mm", ray_len)
        object.__setattr__(self, "ray_step_mm", ray_step)


@dataclass(frozen=True)
class CrownAxisResult:
    """Trục ứng viên (đơn vị, hướng vào xương) + bằng chứng."""

    axis_lps: tuple[float, float, float]
    eigenvalues: tuple[float, float, float]  # giảm dần, mm^2
    eigengap_ratio: float
    axis_rule: str
    extent_mm: float
    angle_to_reference_deg: float
    bone_fraction_apical: float
    bone_fraction_coronal: float
    centroid_lps: tuple[float, float, float]
    coronal_end_lps: tuple[float, float, float]
    apical_end_lps: tuple[float, float, float]
    provenance: dict[str, Any]

    def extra_axes_lps(self) -> tuple[tuple[float, float, float], ...]:
        """Giá trị gán vào ``SearchGridConfig.extra_axes_lps``."""
        return (self.axis_lps,)


def _validate_mesh(vertices: object, faces: object) -> tuple[np.ndarray, np.ndarray]:
    try:
        v = np.array(vertices, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise CrownAxisError(f"vertices: không chuyển được sang float64: {exc}") from exc
    if v.ndim != 2 or v.shape[1] != 3 or v.shape[0] < 3:
        raise CrownAxisError(f"vertices: phải có shape (n>=3, 3), nhận {v.shape}")
    if not np.all(np.isfinite(v)):
        raise CrownAxisError("vertices: chứa NaN/Inf")
    f_raw = np.asarray(faces)
    if f_raw.ndim != 2 or f_raw.shape[1] != 3 or f_raw.shape[0] < 1:
        raise CrownAxisError(f"faces: phải có shape (m>=1, 3), nhận {f_raw.shape}")
    if not np.issubdtype(f_raw.dtype, np.integer):
        raise CrownAxisError(f"faces: phải là số nguyên, nhận dtype {f_raw.dtype}")
    f = f_raw.astype(np.int64)
    if f.min() < 0 or f.max() >= v.shape[0]:
        raise CrownAxisError("faces: chỉ số đỉnh ngoài phạm vi")
    return v, f


def surface_pca(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """PCA bề mặt trọng số diện tích: trả ``(centroid, eigenvalues giảm dần, eigenvectors theo cột, tổng diện tích)``."""
    v, f = _validate_mesh(vertices, faces)
    # Dịch về gần gốc để giảm sai số số học (kết quả bất biến theo tịnh tiến).
    shift = v.mean(axis=0)
    p = v - shift
    t0, t1, t2 = p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(t1 - t0, t2 - t0), axis=1)
    total = float(area.sum())
    if not math.isfinite(total) or total <= 1e-12:
        raise CrownAxisError("mesh mão suy biến: tổng diện tích ~ 0")
    s = t0 + t1 + t2
    mu = (area[:, None] * (s / 3.0)).sum(axis=0) / total
    # ∫ x xᵀ dA = A/12 (Σ vᵢvᵢᵀ + S Sᵀ)
    outer = (
        np.einsum("ni,nj->nij", t0, t0)
        + np.einsum("ni,nj->nij", t1, t1)
        + np.einsum("ni,nj->nij", t2, t2)
        + np.einsum("ni,nj->nij", s, s)
    )
    second = (area[:, None, None] * outer).sum(axis=0) / 12.0 / total
    cov = second - np.outer(mu, mu)
    cov = 0.5 * (cov + cov.T)
    w, vec = np.linalg.eigh(cov)
    order = np.argsort(w)[::-1]
    return mu + shift, w[order], vec[:, order], total


def _bone_fraction(
    bone: LabelMap, origin: np.ndarray, direction: np.ndarray, length_mm: float, step_mm: float
) -> float:
    n = int(math.floor(length_mm / step_mm + 1e-9))
    if n < 1:
        raise CrownAxisError("tia lấy mẫu không có mẫu nào")
    ks = np.arange(1, n + 1, dtype=np.float64) * step_mm
    pts = origin[None, :] + ks[:, None] * direction[None, :]
    inv = np.linalg.inv(bone.affine)
    idx = pts @ inv[:3, :3].T + inv[:3, 3]
    ijk = np.rint(idx).astype(np.int64)
    nk, nj, ni = bone.data.shape
    inside = (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < ni) & (ijk[:, 1] >= 0) & (ijk[:, 1] < nj) & (ijk[:, 2] >= 0) & (ijk[:, 2] < nk)
    )
    if not bool(np.all(inside)):
        raise CrownAxisError("tia định hướng chóp ra ngoài FOV của mask xương: không kết luận được")
    hits = bone.data[ijk[:, 2], ijk[:, 1], ijk[:, 0]]
    return float(np.count_nonzero(hits)) / float(n)


def estimate_crown_axis(
    crown_vertices_lps: object,
    crown_faces: object,
    reference_axis_lps: object,
    bone: LabelMap,
    config: CrownAxisConfig,
) -> CrownAxisResult:
    """Trục ứng viên từ mesh mão (LPS mm). Raise ``CrownAxisError`` khi không đáng tin; không trả mặc định."""
    if not isinstance(config, CrownAxisConfig):
        raise CrownAxisError("config: phải là CrownAxisConfig")
    if not isinstance(bone, LabelMap):
        raise CrownAxisError("bone: phải là LabelMap (mask xương trên cùng lưới CBCT)")
    try:
        ref = np.array(reference_axis_lps, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise CrownAxisError(f"reference_axis_lps: không hợp lệ: {exc}") from exc
    if ref.shape != (3,) or not np.all(np.isfinite(ref)):
        raise CrownAxisError("reference_axis_lps: phải là vector 3 hữu hạn")
    rn = float(np.linalg.norm(ref))
    if rn < 1e-9:
        raise CrownAxisError("reference_axis_lps: vector suy biến")
    ref = ref / rn

    verts, faces = _validate_mesh(crown_vertices_lps, crown_faces)
    centroid, w, vec, total_area = surface_pca(verts, faces)
    lam_max = float(w[0])
    if not math.isfinite(lam_max) or lam_max <= 0.0:
        raise CrownAxisError("mesh mão suy biến: phương sai lớn nhất ~ 0")

    if config.axis_rule == "max_var":
        j = 0
    elif config.axis_rule == "min_var":
        j = 2
    else:
        j = int(np.argmax(np.abs(vec.T @ ref)))
    others = [abs(float(w[j]) - float(w[k])) for k in range(3) if k != j]
    gap_ratio = min(others) / lam_max
    if gap_ratio < config.min_eigengap_ratio:
        raise CrownAxisError(
            f"eigengap {gap_ratio:.6g} < min_eigengap_ratio {config.min_eigengap_ratio:.6g}: "
            f"trục theo quy tắc {config.axis_rule!r} không xác định (mão gần đẳng hướng)"
        )
    axis = vec[:, j].copy()
    axis /= float(np.linalg.norm(axis))

    proj = (verts - centroid) @ axis
    t_hi, t_lo = float(proj.max()), float(proj.min())
    extent = t_hi - t_lo
    if extent > config.max_extent_mm:
        raise CrownAxisError(f"kích thước mão theo trục {extent:.4g} mm > max_extent_mm {config.max_extent_mm:.4g}")

    f_plus = _bone_fraction(bone, centroid + t_hi * axis, axis, config.ray_length_mm, config.ray_step_mm)
    f_minus = _bone_fraction(bone, centroid + t_lo * axis, -axis, config.ray_length_mm, config.ray_step_mm)
    diff = f_plus - f_minus
    if abs(diff) < config.min_bone_fraction_diff:
        raise CrownAxisError(
            f"định hướng chóp mơ hồ: |f(+)-f(-)|={abs(diff):.4g} < min_bone_fraction_diff "
            f"{config.min_bone_fraction_diff:.4g} (f+={f_plus:.4g}, f-={f_minus:.4g})"
        )
    if diff < 0.0:
        axis = -axis
        t_hi, t_lo = -t_lo, -t_hi
        f_apical, f_coronal = f_minus, f_plus
    else:
        f_apical, f_coronal = f_plus, f_minus

    cos_ref = float(np.clip(np.dot(axis, ref), -1.0, 1.0))
    angle = math.degrees(math.acos(cos_ref))
    if not angle < config.max_angle_to_reference_deg:
        raise CrownAxisError(
            f"trục (hướng vào xương) lệch trục tham chiếu {angle:.4g}° >= max_angle_to_reference_deg "
            f"{config.max_angle_to_reference_deg:.4g}°"
        )

    prov: dict[str, Any] = {
        "source": SOURCE_TAG,
        "method": "area_weighted_surface_pca_exact_triangle_integral",
        "axis_rule": config.axis_rule,
        "n_vertices": int(verts.shape[0]),
        "n_faces": int(faces.shape[0]),
        "total_area_mm2": total_area,
        "eigenvalues_desc": [float(x) for x in w],
        "chosen_eigen_index": j,
        "config": {
            "min_eigengap_ratio": config.min_eigengap_ratio,
            "max_extent_mm": config.max_extent_mm,
            "max_angle_to_reference_deg": config.max_angle_to_reference_deg,
            "min_bone_fraction_diff": config.min_bone_fraction_diff,
            "ray_length_mm": config.ray_length_mm,
            "ray_step_mm": config.ray_step_mm,
        },
        "platform_not_derived": True,
        "candidate_only_never_replaces_ideal_axis": True,
        "reference": "DenCT toothSetup.ts (MIT) - chỉ ý tưởng PCA; viết lại độc lập",
    }
    cen_t = (float(centroid[0]), float(centroid[1]), float(centroid[2]))
    cor = centroid + t_lo * axis
    api = centroid + t_hi * axis
    return CrownAxisResult(
        axis_lps=(float(axis[0]), float(axis[1]), float(axis[2])),
        eigenvalues=(float(w[0]), float(w[1]), float(w[2])),
        eigengap_ratio=gap_ratio,
        axis_rule=config.axis_rule,
        extent_mm=extent,
        angle_to_reference_deg=angle,
        bone_fraction_apical=f_apical,
        bone_fraction_coronal=f_coronal,
        centroid_lps=cen_t,
        coronal_end_lps=(float(cor[0]), float(cor[1]), float(cor[2])),
        apical_end_lps=(float(api[0]), float(api[1]), float(api[2])),
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# V2-88 (BSP-M7): Deterministic SE(3)-invariant screw-channel emergence QC
# ---------------------------------------------------------------------------

_LATERAL_COS_CUTOFF = math.cos(math.radians(45.0))
_RAY_EDGE_TOL = 1e-9
_RAY_MIN_T = 1e-9
_RAY_DET_REL_TOL = 1e-12


def _has_bool_nested(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.ndim == 0 and isinstance(obj.item(), (bool, np.bool_)):
            return True
        if obj.dtype == object:
            return any(_has_bool_nested(x) for x in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_nested(x) for x in obj)
    return False


def _clean_zero(value: float) -> float:
    val = float(value)
    return 0.0 if val == 0.0 else val


def _strict_pos_real(
    value: object, name: str, *, upper: float | None = None, upper_open: bool = False
) -> float:
    if _has_bool_nested(value) or isinstance(value, (str, bytes, Mapping, list, tuple, complex, np.complexfloating)):
        raise CrownAxisError(f"{name}: must be a finite real number > 0, got {value!r}")
    if isinstance(value, np.ndarray):
        if value.ndim != 0:
            raise CrownAxisError(f"{name}: must be scalar, got shape {value.shape}")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise CrownAxisError(f"{name}: bool is not allowed")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise CrownAxisError(f"{name}: must be a finite real number > 0, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v <= 0.0:
        raise CrownAxisError(f"{name}: must be finite > 0, got {value!r}")
    if upper is not None and (v >= upper if upper_open else v > upper):
        raise CrownAxisError(f"{name}: must be {'<' if upper_open else '<='} {upper}, got {value!r}")
    return _clean_zero(v)


def _strict_vec3(value: object, name: str) -> np.ndarray:
    if value is None or isinstance(value, (str, bytes, Mapping)) or _has_bool_nested(value):
        raise CrownAxisError(f"{name}: must be a finite 3-element numeric vector")
    if isinstance(value, (list, tuple)) and len(value) != 3:
        raise CrownAxisError(f"{name}: must have length 3, got {len(value)}")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise CrownAxisError(f"{name}: invalid numeric vector") from exc
    if raw.dtype == object or raw.dtype.kind not in "fiu" or raw.ndim != 1 or raw.shape[0] != 3:
        raise CrownAxisError(f"{name}: must have numeric shape (3,), got shape={raw.shape}, dtype={raw.dtype}")
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise CrownAxisError(f"{name}: must be finite")
    return arr


def _strict_unit_vec3(value: object, name: str) -> np.ndarray:
    arr = _strict_vec3(value, name)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-9:
        raise CrownAxisError(f"{name}: zero or degenerate direction vector")
    return arr / norm


def _validate_channel_mesh(crown_mesh: object) -> tuple[np.ndarray, np.ndarray, bool]:
    is_tibase = isinstance(crown_mesh, CrownTiBaseResult)
    if is_tibase:
        if not crown_mesh.closed or crown_mesh.frame != "CBCT_LPS":
            raise CrownAxisError("crown_mesh: Ti-base crown must be closed and in CBCT_LPS")
        raw_v, raw_f = crown_mesh.vertices_lps, crown_mesh.faces
    else:
        if (
            crown_mesh is None
            or isinstance(crown_mesh, (str, bytes, Mapping, bool, np.bool_))
            or not isinstance(crown_mesh, (tuple, list))
            or len(crown_mesh) != 2
        ):
            raise CrownAxisError("crown_mesh: must be a (vertices, faces) pair")
        raw_v, raw_f = crown_mesh
    if _has_bool_nested(raw_v) or _has_bool_nested(raw_f):
        raise CrownAxisError("crown_mesh: vertices/faces must not contain boolean values")
    try:
        v_arr = np.asarray(raw_v)
        f_arr = np.asarray(raw_f)
    except (TypeError, ValueError) as exc:
        raise CrownAxisError("crown_mesh: invalid mesh arrays") from exc
    if v_arr.dtype == object or v_arr.dtype.kind not in "fiu" or v_arr.ndim != 2 or v_arr.shape[1] != 3 or v_arr.shape[0] < 3:
        raise CrownAxisError("crown_mesh: vertices must have numeric shape (N>=3, 3)")
    if f_arr.dtype == object or f_arr.dtype.kind not in "iu" or f_arr.ndim != 2 or f_arr.shape[1] != 3 or f_arr.shape[0] < 1:
        raise CrownAxisError("crown_mesh: faces must have integer shape (M>=1, 3)")
    v = np.ascontiguousarray(v_arr, dtype=np.float64)
    f = np.ascontiguousarray(f_arr, dtype=np.int64)
    if not np.all(np.isfinite(v)):
        raise CrownAxisError("crown_mesh: vertices contain NaN/Inf")
    if int(f.min()) < 0 or int(f.max()) >= len(v):
        raise CrownAxisError("crown_mesh: face indices out of range")
    try:
        qc = check_mesh(v, f)
        report = mesh_topology_report(v, f)
    except (MeshError, TypeError, ValueError) as exc:
        raise CrownAxisError(f"crown_mesh: invalid surface: {exc}") from exc
    if not qc["ok"] or report.n_nonmanifold_vertices > 0 or not report.is_oriented:
        raise CrownAxisError("crown_mesh: degenerate, non-manifold, or unoriented mesh")
    if report.is_watertight and not is_tibase:
        if len(f) < 4:
            raise CrownAxisError("crown_mesh: closed mesh must have >= 4 faces")
        origin = v[int(f[0, 0])]
        a = v[f[:, 0]] - origin
        b = v[f[:, 1]] - origin
        c = v[f[:, 2]] - origin
        vol = float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)
        if not math.isfinite(vol) or vol <= 1e-15:
            raise CrownAxisError("crown_mesh: closed mesh must have outward normals (positive volume)")
    return v, f, bool(report.is_watertight)


def _moller_trumbore_origin_ray(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, ray_dir: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized Möller-Trumbore for ray ``t * ray_dir`` (origin at 0, shifted frame).

    Returns ``(hit_face_indices, hit_t_values)`` for all hits with ``t >= -_RAY_EDGE_TOL``.
    """
    e1 = p1 - p0
    e2 = p2 - p0
    h = np.cross(ray_dir[None, :], e2)
    det = np.einsum("ij,ij->i", e1, h)
    scale = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    non_parallel = np.abs(det) > (_RAY_DET_REL_TOL * np.maximum(scale, 1e-30))
    cand = np.flatnonzero(non_parallel)
    if len(cand) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64)

    inv_det = 1.0 / det[cand]
    s = -p0[cand]
    u = np.einsum("ij,ij->i", s, h[cand]) * inv_det
    q = np.cross(s, e1[cand])
    v = np.einsum("j,ij->i", ray_dir, q) * inv_det
    t = np.einsum("ij,ij->i", e2[cand], q) * inv_det

    mask = (
        np.isfinite(t)
        & (u >= -_RAY_EDGE_TOL)
        & (v >= -_RAY_EDGE_TOL)
        & ((u + v) <= 1.0 + _RAY_EDGE_TOL)
        & (t >= -_RAY_EDGE_TOL)
    )
    if not np.any(mask):
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64)
    hit_t = np.maximum(0.0, t[mask])
    return cand[mask], hit_t


def _clip_triangles_forward_halfspace(
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, axis_dir: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Sutherland-Hodgman clip of triangles against ``x . axis_dir >= 0``."""
    if len(v0) == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty
    h0 = v0 @ axis_dir
    h1 = v1 @ axis_dir
    h2 = v2 @ axis_dir
    eps = -1e-12
    in0 = h0 >= eps
    in1 = h1 >= eps
    in2 = h2 >= eps
    n_in = in0.astype(np.int8) + in1.astype(np.int8) + in2.astype(np.int8)

    out_a: list[np.ndarray] = []
    out_b: list[np.ndarray] = []
    out_c: list[np.ndarray] = []

    all_in = n_in == 3
    if np.any(all_in):
        out_a.append(v0[all_in])
        out_b.append(v1[all_in])
        out_c.append(v2[all_in])

    one_in = np.flatnonzero(n_in == 1)
    if len(one_in):
        a_list = np.empty((len(one_in), 3), dtype=np.float64)
        b_list = np.empty((len(one_in), 3), dtype=np.float64)
        c_list = np.empty((len(one_in), 3), dtype=np.float64)
        for idx_out, k in enumerate(one_in):
            pts = (v0[k], v1[k], v2[k])
            hs = (float(h0[k]), float(h1[k]), float(h2[k]))
            ins = (bool(in0[k]), bool(in1[k]), bool(in2[k]))
            pos = ins.index(True)
            ia, ib, ic = pos, (pos + 1) % 3, (pos + 2) % 3
            ha, hb, hc = hs[ia], hs[ib], hs[ic]
            pab = pts[ia] + (ha / (ha - hb)) * (pts[ib] - pts[ia])
            pac = pts[ia] + (ha / (ha - hc)) * (pts[ic] - pts[ia])
            a_list[idx_out] = pts[ia]
            b_list[idx_out] = pab
            c_list[idx_out] = pac
        out_a.append(a_list)
        out_b.append(b_list)
        out_c.append(c_list)

    two_in = np.flatnonzero(n_in == 2)
    if len(two_in):
        a_list = np.empty((2 * len(two_in), 3), dtype=np.float64)
        b_list = np.empty((2 * len(two_in), 3), dtype=np.float64)
        c_list = np.empty((2 * len(two_in), 3), dtype=np.float64)
        for idx_out, k in enumerate(two_in):
            pts = (v0[k], v1[k], v2[k])
            hs = (float(h0[k]), float(h1[k]), float(h2[k]))
            ins = (bool(in0[k]), bool(in1[k]), bool(in2[k]))
            out_pos = ins.index(False)
            ia, ib, ic = (out_pos + 1) % 3, (out_pos + 2) % 3, out_pos
            ha, hb, hc = hs[ia], hs[ib], hs[ic]
            pac = pts[ia] + (ha / (ha - hc)) * (pts[ic] - pts[ia])
            pbc = pts[ib] + (hb / (hb - hc)) * (pts[ic] - pts[ib])
            a_list[2 * idx_out] = pts[ia]
            b_list[2 * idx_out] = pts[ib]
            c_list[2 * idx_out] = pbc
            a_list[2 * idx_out + 1] = pts[ia]
            b_list[2 * idx_out + 1] = pbc
            c_list[2 * idx_out + 1] = pac
        out_a.append(a_list)
        out_b.append(b_list)
        out_c.append(c_list)

    if not out_a:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty
    return np.vstack(out_a), np.vstack(out_b), np.vstack(out_c)


def _min_axis_perp_distance_to_tris(
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, axis_dir: np.ndarray
) -> float:
    """Exact minimum perpendicular distance from the ray axis through 0 to triangles ``(v0, v1, v2)``."""
    a_perp = v0 - (v0 @ axis_dir)[:, None] * axis_dir[None, :]
    b_perp = v1 - (v1 @ axis_dir)[:, None] * axis_dir[None, :]
    c_perp = v2 - (v2 @ axis_dir)[:, None] * axis_dir[None, :]
    zeros = np.zeros_like(a_perp)
    closest = _point_tri_closest(zeros, a_perp, b_perp, c_perp)
    d2 = np.einsum("ij,ij->i", closest, closest)
    return float(np.sqrt(max(0.0, float(np.min(d2)))))


def _has_axis_cavity(
    accel: _MeshQueryAccel,
    axis_dir: np.ndarray,
    hit_t: np.ndarray,
    s_min_lat: float,
    t_exit: float,
) -> bool:
    """Detect whether the channel axis passes through an inner crown cavity before exiting."""
    uniq_t = []
    for val in np.sort(hit_t):
        if not uniq_t or abs(float(val) - uniq_t[-1]) > 1e-6:
            uniq_t.append(float(val))
    probes_s: list[float] = []
    lo = max(0.0, s_min_lat)
    if uniq_t and uniq_t[0] > lo + 1e-5:
        probes_s.append(0.5 * (lo + uniq_t[0]))
    for a, b in zip(uniq_t[:-1], uniq_t[1:]):
        if b - a > 1e-5:
            probes_s.append(0.5 * (a + b))
    if not probes_s and t_exit > lo + 1e-5:
        probes_s.append(0.5 * (lo + t_exit))
    if not probes_s:
        return False
    probe_pts = np.asarray(probes_s, dtype=np.float64)[:, None] * axis_dir[None, :]
    wn = accel.winding_numbers(probe_pts)
    return bool(np.any(wn < 0.5))


@dataclass(frozen=True)
class ScrewChannelEmergenceQC:
    """Deterministic SE(3)-invariant screw-channel emergence & radial wall-thickness QC in CBCT_LPS (mm)."""

    exit_point_lps: tuple[float, float, float]
    ray_exit_distance_mm: float
    angulation_deg: float
    min_wall_thickness_mm: float
    outer_radial_clearance_mm: float
    channel_radius_mm: float
    max_angulation_deg: float
    required_min_wall_thickness_mm: float
    lateral_wall_perforation: bool
    angulation_ok: bool
    wall_thickness_ok: bool
    emergence_zone: str
    buccal_exit_offset_mm: float | None
    status: str
    frame: str = "CBCT_LPS"


def evaluate_screw_channel_emergence(
    crown_mesh: object,
    *,
    implant_platform_lps: object,
    implant_axis_lps: object,
    crown_occlusal_axis_lps: object,
    channel_radius_mm: float,
    max_angulation_deg: float,
    min_wall_thickness_mm: float,
    buccal_dir_lps: object = None,
) -> ScrewChannelEmergenceQC:
    """Evaluate screw-channel coronal emergence, angulation, and radial crown wall thickness.

    Uses exact SE(3)-invariant Möller-Trumbore ray-triangle intersection of the coronal ray
    ``(implant_platform_lps, +implant_axis_lps)`` in platform-shifted coordinates and exact
    orthogonal-projection triangle distance for radial wall thickness around the cylindrical
    screw access channel of radius ``channel_radius_mm`` (supporting solid and hollow crowns).
    """
    r_ch = _strict_pos_real(channel_radius_mm, "channel_radius_mm")
    max_ang = _strict_pos_real(max_angulation_deg, "max_angulation_deg", upper=180.0, upper_open=False)
    req_wall = _strict_pos_real(min_wall_thickness_mm, "min_wall_thickness_mm")

    platform = _strict_vec3(implant_platform_lps, "implant_platform_lps")
    u_imp = _strict_unit_vec3(implant_axis_lps, "implant_axis_lps")
    u_occ = _strict_unit_vec3(crown_occlusal_axis_lps, "crown_occlusal_axis_lps")

    b_hat: np.ndarray | None = None
    if buccal_dir_lps is not None:
        b_raw = _strict_unit_vec3(buccal_dir_lps, "buccal_dir_lps")
        b_perp = b_raw - float(np.dot(b_raw, u_occ)) * u_occ
        b_norm = float(np.linalg.norm(b_perp))
        if not math.isfinite(b_norm) or b_norm <= 1e-6:
            raise CrownAxisError("buccal_dir_lps: collinear with crown_occlusal_axis_lps")
        b_hat = b_perp / b_norm

    crown_v, crown_f, is_closed = _validate_channel_mesh(crown_mesh)

    # Shift mesh into platform-centered coordinates so ||t|| = 1000 mm cancels exactly.
    p = np.ascontiguousarray(crown_v - platform[None, :], dtype=np.float64)
    p0 = p[crown_f[:, 0]]
    p1 = p[crown_f[:, 1]]
    p2 = p[crown_f[:, 2]]

    hit_faces, hit_t = _moller_trumbore_origin_ray(p0, p1, p2, u_imp)
    forward_mask = hit_t > _RAY_MIN_T
    if not np.any(forward_mask):
        raise CrownAxisError("Coronal screw-channel ray misses crown_mesh")

    t_exit = float(np.max(hit_t[forward_mask]))
    exit_local = t_exit * u_imp
    exit_lps = platform + exit_local

    # Face geometry in platform-shifted coordinates.
    n2 = np.cross(p1 - p0, p2 - p0)
    n2_norm = np.linalg.norm(n2, axis=1)
    areas = 0.5 * n2_norm
    total_area = float(np.sum(areas))
    if not math.isfinite(total_area) or total_area <= 1e-12:
        raise CrownAxisError("crown_mesh: degenerate surface area")
    unit_normals = n2 / n2_norm[:, None]
    centroids = (p0 + p1 + p2) / 3.0
    crown_centroid_local = np.sum(areas[:, None] * centroids, axis=0) / total_area

    # Average normals of triangles tied at the exact emergence exit point (SO(3)-invariant).
    exit_tie = forward_mask & (np.abs(hit_t - t_exit) <= 1e-7)
    exit_n_sum = np.sum(unit_normals[hit_faces[exit_tie]], axis=0)
    exit_n_len = float(np.linalg.norm(exit_n_sum))
    exit_normal = (exit_n_sum / exit_n_len) if exit_n_len > 1e-12 else unit_normals[hit_faces[int(np.argmax(hit_t))]]

    # Exact angulation delta deg == acos(dot(u_imp, u_occ)) computed stably via atan2.
    cross_norm = float(np.linalg.norm(np.cross(u_imp, u_occ)))
    dot_axes = float(np.clip(np.dot(u_imp, u_occ), -1.0, 1.0))
    angulation_deg = _clean_zero(math.degrees(math.atan2(cross_norm, dot_axes)))

    # Classify lateral wall triangles (excluding occlusal/cervical caps relative to u_occ).
    n_dot_occ = unit_normals @ u_occ
    lateral_mask = np.abs(n_dot_occ) < _LATERAL_COS_CUTOFF
    if not np.any(lateral_mask):
        # Fallback for unusual polyhedra without near-vertical lateral facets.
        n_perp_norm = np.linalg.norm(unit_normals - (unit_normals @ u_imp)[:, None] * u_imp[None, :], axis=1)
        lateral_mask = n_perp_norm > 1e-6
        if not np.any(lateral_mask):
            raise CrownAxisError("crown_mesh: no lateral wall facets available for radial thickness QC")

    lateral_ids = np.flatnonzero(lateral_mask)
    c_lat = centroids[lateral_ids]
    n_lat = unit_normals[lateral_ids]
    c_perp = c_lat - (c_lat @ u_imp)[:, None] * u_imp[None, :]
    n_perp = n_lat - (n_lat @ u_imp)[:, None] * u_imp[None, :]
    radial_sign = np.einsum("ij,ij->i", c_perp, n_perp)

    accel_full = _MeshQueryAccel(p, crown_f) if is_closed else None
    lat_verts_proj = np.concatenate((p0[lateral_ids] @ u_imp, p1[lateral_ids] @ u_imp, p2[lateral_ids] @ u_imp))
    s_min_lat = float(np.min(lat_verts_proj))

    has_cavity = False
    if is_closed and accel_full is not None:
        has_cavity = _has_axis_cavity(accel_full, u_imp, hit_t, s_min_lat, t_exit)
    elif np.any(radial_sign < -1e-9) and np.any(radial_sign > 1e-9):
        has_cavity = True

    if has_cavity and np.any(radial_sign > 1e-9):
        outer_lat_ids = lateral_ids[radial_sign > 1e-9]
        inner_lat_ids = lateral_ids[radial_sign < -1e-9]
    else:
        outer_lat_ids = lateral_ids
        inner_lat_ids = np.empty((0,), dtype=np.int64)

    # Check if the coronal ray directly exits through an outer lateral wall (immediate perforation).
    exit_hits_outer_lat = bool(np.any(np.isin(hit_faces[exit_tie], outer_lat_ids)))
    if exit_hits_outer_lat:
        outer_radial_clearance_mm = 0.0
    else:
        c0, c1, c2 = _clip_triangles_forward_halfspace(
            p0[outer_lat_ids], p1[outer_lat_ids], p2[outer_lat_ids], u_imp
        )
        if len(c0) == 0:
            raise CrownAxisError("crown_mesh: no coronal lateral wall intersects forward half-space")
        outer_radial_clearance_mm = _clean_zero(_min_axis_perp_distance_to_tris(c0, c1, c2, u_imp))

    wall_from_channel = _clean_zero(outer_radial_clearance_mm - r_ch)
    min_wall_mm = wall_from_channel
    if len(inner_lat_ids) > 0:
        outer_faces = crown_f[outer_lat_ids]
        inner_faces = crown_f[inner_lat_ids]
        outer_accel = _MeshQueryAccel(p, outer_faces)
        outer_vset = set(np.unique(outer_faces).tolist())
        inner_unique_v = np.unique(inner_faces)
        non_shared_v = np.array([vi for vi in inner_unique_v.tolist() if vi not in outer_vset], dtype=np.int64)
        sample_blocks = [centroids[inner_lat_ids]]
        if len(non_shared_v) > 0:
            sample_blocks.append(p[non_shared_v])
        inner_samples = np.vstack(sample_blocks)
        inner_samples = inner_samples[(inner_samples @ u_imp) >= -1e-9]
        if len(inner_samples) > 0:
            inner_dists, _ = outer_accel.closest_points(inner_samples)
            hollow_wall_mm = _clean_zero(float(np.min(inner_dists)))
            min_wall_mm = _clean_zero(min(wall_from_channel, hollow_wall_mm))

    lateral_perforation = bool(exit_hits_outer_lat or outer_radial_clearance_mm <= r_ch)
    angulation_ok = bool(angulation_deg <= max_ang)
    wall_ok = bool((not lateral_perforation) and (min_wall_mm >= req_wall))

    buccal_offset_mm: float | None = None
    if b_hat is not None:
        buccal_offset_mm = _clean_zero(float(np.dot(exit_local - crown_centroid_local, b_hat)))
        proj_b = (p - crown_centroid_local[None, :]) @ b_hat
        buccal_extent_mm = float(np.max(proj_b))
        sin_buccal = float(np.dot(u_imp, b_hat))
        exits_facial_wall = (buccal_offset_mm > 0.0) and (
            float(np.dot(exit_normal, b_hat)) > max(0.0, float(np.dot(exit_normal, u_occ)))
        )
        thin_facial_rim = (buccal_offset_mm > 0.0) and (
            (buccal_extent_mm - buccal_offset_mm - r_ch) < req_wall
        )
        past_facial_mid = (buccal_offset_mm > 0.0) and (
            buccal_extent_mm > 1e-9 and buccal_offset_mm > 0.5 * buccal_extent_mm
        )
        excess_facial_tilt = (sin_buccal > 1e-6) and (angulation_deg > max_ang)
        if exits_facial_wall or thin_facial_rim or past_facial_mid or excess_facial_tilt:
            emergence_zone = "facial_incisal_risk"
        else:
            emergence_zone = "occlusal_cingulum"
    else:
        if (not lateral_perforation) and angulation_ok and float(np.dot(exit_normal, u_occ)) >= _LATERAL_COS_CUTOFF:
            emergence_zone = "occlusal_cingulum"
        else:
            emergence_zone = "UNKNOWN"

    status = "PASS" if (angulation_ok and wall_ok and emergence_zone != "facial_incisal_risk") else "FAIL"

    return ScrewChannelEmergenceQC(
        exit_point_lps=(_clean_zero(exit_lps[0]), _clean_zero(exit_lps[1]), _clean_zero(exit_lps[2])),
        ray_exit_distance_mm=_clean_zero(t_exit),
        angulation_deg=angulation_deg,
        min_wall_thickness_mm=min_wall_mm,
        outer_radial_clearance_mm=outer_radial_clearance_mm,
        channel_radius_mm=r_ch,
        max_angulation_deg=max_ang,
        required_min_wall_thickness_mm=req_wall,
        lateral_wall_perforation=lateral_perforation,
        angulation_ok=angulation_ok,
        wall_thickness_ok=wall_ok,
        emergence_zone=emergence_zone,
        buccal_exit_offset_mm=buccal_offset_mm,
        status=status,
    )


__all__ = [
    "AXIS_RULES",
    "SOURCE_TAG",
    "CrownAxisConfig",
    "CrownAxisError",
    "CrownAxisResult",
    "ScrewChannelEmergenceQC",
    "estimate_crown_axis",
    "evaluate_screw_channel_emergence",
    "surface_pca",
]
