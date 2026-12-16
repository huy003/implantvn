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
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise CrownAxisError(f"{name}: phải là số thực, nhận {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownAxisError(f"{name}: phải là số hữu hạn > 0, nhận {value!r}") from exc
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

_OCCLUSAL_EXIT_COS = math.cos(math.radians(45.0))
_OCCLUSAL_CAP_NORMAL_COS = _OCCLUSAL_EXIT_COS
_CAVITY_AZIMUTH_RAYS = 24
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
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownAxisError(f"{name}: must be finite > 0, got {value!r}") from exc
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
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownAxisError(f"{name}: invalid numeric vector") from exc
    if raw.dtype == object or raw.dtype.kind not in "fiu" or raw.ndim != 1 or raw.shape[0] != 3:
        raise CrownAxisError(f"{name}: must have numeric shape (3,), got shape={raw.shape}, dtype={raw.dtype}")
    try:
        arr = np.ascontiguousarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownAxisError(f"{name}: invalid numeric vector") from exc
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
    try:
        v = np.ascontiguousarray(v_arr, dtype=np.float64)
        f = np.ascontiguousarray(f_arr, dtype=np.int64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CrownAxisError("crown_mesh: invalid numeric values") from exc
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
    if report.is_watertight:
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
    """Exact Sutherland-Hodgman clip of triangles against ``x . axis_dir >= 0.0`` (clamped in [0, 1])."""
    if len(v0) == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty
    h0 = v0 @ axis_dir
    h1 = v1 @ axis_dir
    h2 = v2 @ axis_dir
    in0 = h0 >= 0.0
    in1 = h1 >= 0.0
    in2 = h2 >= 0.0
    n_in = in0.astype(np.int8) + in1.astype(np.int8) + in2.astype(np.int8)

    out_a: list[np.ndarray] = []
    out_b: list[np.ndarray] = []
    out_c: list[np.ndarray] = []

    all_in = n_in == 3
    if np.any(all_in):
        out_a.append(v0[all_in])
        out_b.append(v1[all_in])
        out_c.append(v2[all_in])

    def _lerp_zero(pa: np.ndarray, pb: np.ndarray, ha: float, hb: float) -> np.ndarray:
        denom = ha - hb
        if denom <= 0.0:
            return pa.copy()
        alpha = min(max(ha / denom, 0.0), 1.0)
        return pa + alpha * (pb - pa)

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
            a_list[idx_out] = pts[ia]
            b_list[idx_out] = _lerp_zero(pts[ia], pts[ib], ha, hb)
            c_list[idx_out] = _lerp_zero(pts[ia], pts[ic], ha, hc)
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
            pac = _lerp_zero(pts[ia], pts[ic], ha, hc)
            pbc = _lerp_zero(pts[ib], pts[ic], hb, hc)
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


def _count_distinct_ray_hits(
    origin: np.ndarray,
    direction: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    min_t: float = 1e-5,
) -> int:
    """Count distinct forward intersection distances along ``origin + t * direction``."""
    _, hit_t = _moller_trumbore_origin_ray(p0 - origin[None, :], p1 - origin[None, :], p2 - origin[None, :], direction)
    fwd = np.sort(hit_t[hit_t > min_t])
    if len(fwd) == 0:
        return 0
    count = 1
    prev = float(fwd[0])
    for val in fwd[1:]:
        fval = float(val)
        if fval - prev > 1e-5:
            count += 1
            prev = fval
    return count


def _occlusal_cap_face_mask(
    faces: np.ndarray,
    unit_normals: np.ndarray,
    seed_faces: np.ndarray,
    u_occ: np.ndarray,
) -> np.ndarray:
    """Region growing from ``seed_faces`` across edge-connected occlusal faces (``n . u_occ >= cos(45 deg)``).

    Stops at the lateral wall rim (``n . u_occ < cos(45 deg)``), while cleanly traversing
    anatomical occlusal cusps and central fossa grooves (e.g. +-20 deg / 40 deg dihedral).
    """
    n_faces = len(faces)
    mask = np.zeros(n_faces, dtype=bool)
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi in range(n_faces):
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            edge_to_faces.setdefault(key, []).append(fi)

    queue: list[int] = []
    for sf in seed_faces.tolist():
        if float(np.dot(unit_normals[sf], u_occ)) >= _OCCLUSAL_CAP_NORMAL_COS and not mask[sf]:
            mask[sf] = True
            queue.append(sf)

    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        i0, i1, i2 = int(faces[cur, 0]), int(faces[cur, 1]), int(faces[cur, 2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            for nb in edge_to_faces.get(key, ()):
                if mask[nb]:
                    continue
                if float(np.dot(unit_normals[nb], u_occ)) >= _OCCLUSAL_CAP_NORMAL_COS:
                    mask[nb] = True
                    queue.append(nb)
    return mask


def _cervical_entry_cap_mask(
    p: np.ndarray,
    faces: np.ndarray,
    centroids: np.ndarray,
    unit_normals: np.ndarray,
    hit_faces: np.ndarray,
    hit_t: np.ndarray,
    u_imp: np.ndarray,
    u_occ: np.ndarray,
) -> np.ndarray:
    """Exclude ONLY flat horizontal cervical bases / flat cavity roofs (``n . u_occ <= -0.999``).

    Never excludes sloped cervical emergence / beveled walls (30..89 deg flare).
    """
    n_faces = len(faces)
    mask = np.zeros(n_faces, dtype=bool)
    n_dot_occ = unit_normals @ u_occ

    # 1. Faces coplanar with a strictly flat horizontal downward-facing entry hit (flat base or flat cavity roof).
    for hf, ht in zip(hit_faces.tolist(), hit_t.tolist()):
        n_hit = unit_normals[hf]
        if float(np.dot(n_hit, u_occ)) <= -0.999:
            hit_pt = float(ht) * u_imp
            same_normal = (unit_normals @ n_hit) > 0.999
            in_plane = np.abs((centroids - hit_pt[None, :]) @ n_hit) <= 1e-4
            mask |= same_normal & in_plane

    # 2. Purely flat horizontal bottom ring lying on the minimum cervical plane along u_occ.
    v_occ = p @ u_occ
    z_min = float(np.min(v_occ[np.unique(faces)]))
    face_v_occ = v_occ[faces]
    flat_bottom = (n_dot_occ <= -0.999) & np.all((face_v_occ - z_min) <= 1e-4, axis=1)
    mask |= flat_bottom
    return mask


def _classify_inner_cavity_walls(
    wall_ids: np.ndarray,
    p: np.ndarray,
    faces: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    centroids: np.ndarray,
    unit_normals: np.ndarray,
    u_occ: np.ndarray,
    is_closed: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate true inner intaglio cavity faces from outer exterior crown walls on closed crowns.

    An open single-shell crown never drops faces into inner_wall_ids. On a closed crown,
    a wall face is an inner intaglio cavity wall iff ALL THREE hold from ``q = c_f + eps * n_f``:
      1. Shooting along ``+n_f`` hits >= 2 distinct surfaces (crosses cavity and exits opposite wall),
      2. Shooting coronally along ``+u_occ`` hits >= 2 distinct surfaces (enclosed under occlusal hood), AND
      3. All 24 evenly spaced horizontal azimuth rays perpendicular to ``u_occ`` hit >= 1 surface
         (360-deg horizontal enclosure — escapes to infinity out any exterior buccal groove beneath an overhang).
    """
    if not is_closed or len(wall_ids) == 0:
        return wall_ids, np.empty((0,), dtype=np.int64)

    # Canonical fallback horizontal basis if a wall face has near-zero horizontal normal component.
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64) if abs(float(u_occ[0])) < 0.9 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    e1_fb = ref - float(np.dot(ref, u_occ)) * u_occ
    e1_fb /= float(np.linalg.norm(e1_fb))
    e2_fb = np.cross(u_occ, e1_fb)

    angles = np.linspace(0.0, 2.0 * math.pi, _CAVITY_AZIMUTH_RAYS, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    inner_list: list[int] = []
    outer_list: list[int] = []
    used_v = p[np.unique(faces)]
    eps = 1e-4
    for fi in wall_ids.tolist():
        c_f = centroids[fi]
        n_f = unit_normals[fi]
        max_ahead = float(np.max((used_v - c_f[None, :]) @ n_f))
        if max_ahead <= 1e-4:
            outer_list.append(fi)
            continue
        q = c_f + eps * n_f
        n_hits = _count_distinct_ray_hits(q, n_f, p0, p1, p2, min_t=1e-5)
        if n_hits >= 2:
            occ_hits = _count_distinct_ray_hits(q, u_occ, p0, p1, p2, min_t=1e-5)
            if occ_hits >= 2:
                # Build SO(3)-equivariant horizontal frame per face from n_f perpendicular to u_occ.
                n_h = n_f - float(np.dot(n_f, u_occ)) * u_occ
                n_h_len = float(np.linalg.norm(n_h))
                if n_h_len > 1e-9:
                    e1 = n_h / n_h_len
                    e2 = np.cross(u_occ, e1)
                else:
                    e1, e2 = e1_fb, e2_fb
                enclosed_360 = True
                for ca, sa in zip(cos_a.tolist(), sin_a.tolist()):
                    d_az = ca * e1 + sa * e2
                    if _count_distinct_ray_hits(q, d_az, p0, p1, p2, min_t=1e-5) < 1:
                        enclosed_360 = False
                        break
                if enclosed_360:
                    inner_list.append(fi)
                    continue
        outer_list.append(fi)

    if not outer_list:
        return wall_ids, np.empty((0,), dtype=np.int64)
    return np.asarray(outer_list, dtype=np.int64), np.asarray(inner_list, dtype=np.int64)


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

    # Direct non-occlusal / lateral / cervical ray-exit detection (P0-1 & P1-3):
    # if the channel axis does not travel coronally (dot(u_imp, u_occ) <= 0, e.g. 90 deg or 180 deg)
    # OR the coronal exit triangle itself is a lateral/cervical wall (dot(exit_normal, u_occ) < cos(45 deg)),
    # the channel axis directly perforates a non-occlusal wall -> outer_radial_clearance_mm = 0.0, FAIL.
    exit_seed_faces = np.unique(hit_faces[exit_tie])
    exit_faces_occlusal = float(np.dot(exit_normal, u_occ)) >= _OCCLUSAL_EXIT_COS
    ray_exits_non_occlusal = bool((dot_axes <= 0.0) or (not exit_faces_occlusal))

    if ray_exits_non_occlusal:
        outer_radial_clearance_mm = 0.0
        min_wall_mm = _clean_zero(-r_ch)
        lateral_perforation = True
    else:
        # Exclude ONLY the smooth occlusal exit cap (dihedral < 25 deg from exit face)
        # and flat cervical entry bases / cavity roofs; retain all lateral & >= 45 deg sloped walls (P0-2).
        occ_cap_mask = _occlusal_cap_face_mask(crown_f, unit_normals, exit_seed_faces, u_occ)
        cerv_cap_mask = _cervical_entry_cap_mask(
            p, crown_f, centroids, unit_normals, hit_faces, hit_t, u_imp, u_occ
        )
        wall_mask = ~(occ_cap_mask | cerv_cap_mask)
        if not np.any(wall_mask):
            wall_mask = ~occ_cap_mask
            if not np.any(wall_mask):
                raise CrownAxisError("crown_mesh: no wall facets available for radial thickness QC")
        wall_ids = np.flatnonzero(wall_mask)

        outer_wall_ids, inner_wall_ids = _classify_inner_cavity_walls(
            wall_ids, p, crown_f, p0, p1, p2, centroids, unit_normals, u_occ, is_closed
        )
        c0, c1, c2 = _clip_triangles_forward_halfspace(
            p0[outer_wall_ids], p1[outer_wall_ids], p2[outer_wall_ids], u_imp
        )
        if len(c0) == 0:
            raise CrownAxisError("crown_mesh: no coronal outer wall intersects forward half-space")
        outer_radial_clearance_mm = _clean_zero(_min_axis_perp_distance_to_tris(c0, c1, c2, u_imp))
        wall_from_channel = _clean_zero(outer_radial_clearance_mm - r_ch)
        min_wall_mm = wall_from_channel

        if len(inner_wall_ids) > 0:
            outer_faces = crown_f[outer_wall_ids]
            inner_faces = crown_f[inner_wall_ids]
            outer_accel = _MeshQueryAccel(p, outer_faces)
            outer_vset = set(np.unique(outer_faces).tolist())
            inner_unique_v = np.unique(inner_faces)
            non_shared_v = np.array([vi for vi in inner_unique_v.tolist() if vi not in outer_vset], dtype=np.int64)
            non_shared_face_mask = np.array(
                [
                    (int(tri[0]) not in outer_vset)
                    and (int(tri[1]) not in outer_vset)
                    and (int(tri[2]) not in outer_vset)
                    for tri in inner_faces
                ],
                dtype=bool,
            )
            sample_blocks = []
            if len(non_shared_v) > 0:
                sample_blocks.append(p[non_shared_v])
                if np.any(non_shared_face_mask):
                    sample_blocks.append(centroids[inner_wall_ids[non_shared_face_mask]])
            else:
                sample_blocks.append(centroids[inner_wall_ids])
            inner_samples = np.vstack(sample_blocks)
            inner_samples = inner_samples[(inner_samples @ u_imp) >= 0.0]
            if len(inner_samples) > 0:
                inner_dists, _ = outer_accel.closest_points(inner_samples)
                hollow_wall_mm = _clean_zero(float(np.min(inner_dists)))
                min_wall_mm = _clean_zero(min(wall_from_channel, hollow_wall_mm))

        lateral_perforation = bool(outer_radial_clearance_mm <= r_ch)

    angulation_ok = bool(angulation_deg <= max_ang)
    wall_ok = bool((not lateral_perforation) and (min_wall_mm >= req_wall))
    non_occlusal_failure = bool(ray_exits_non_occlusal or lateral_perforation)

    buccal_offset_mm: float | None = None
    if b_hat is not None:
        buccal_offset_mm = _clean_zero(float(np.dot(exit_local - crown_centroid_local, b_hat)))
        proj_b = (p[np.unique(crown_f)] - crown_centroid_local[None, :]) @ b_hat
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
        elif non_occlusal_failure:
            emergence_zone = "non_occlusal_lateral_or_cervical"
        else:
            emergence_zone = "occlusal_cingulum"
    else:
        if non_occlusal_failure:
            emergence_zone = "non_occlusal_lateral_or_cervical"
        elif angulation_ok:
            emergence_zone = "occlusal_cingulum"
        else:
            emergence_zone = "UNKNOWN"

    status = (
        "PASS"
        if (angulation_ok and wall_ok and (not non_occlusal_failure) and emergence_zone == "occlusal_cingulum")
        else "FAIL"
    )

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
