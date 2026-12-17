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

from .crown import (
    CrownError,
    _MeshQueryAccel,
    _closest_points_segments_pairs,
    _extract_unique_edges,
)
from .crown_tibase import CrownTiBaseResult
from .geom.grid import LabelMap
from .mesh_offset import _point_tri_closest
from .mesh_ops import mesh_topology_report
from .mesh_qc import MeshError, check_mesh
from .mesh_selfint import self_intersections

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


def _validate_channel_mesh(crown_mesh: object) -> tuple[np.ndarray, np.ndarray, bool, bool]:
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
        if int(report.n_components) <= 1:
            origin = v[int(f[0, 0])]
            a = v[f[:, 0]] - origin
            b = v[f[:, 1]] - origin
            c = v[f[:, 2]] - origin
            vol = float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)
            if not math.isfinite(vol) or vol <= 1e-15:
                raise CrownAxisError("crown_mesh: closed mesh must have outward normals (positive volume)")
        else:
            n_f = len(f)
            he_f = np.repeat(np.arange(n_f, dtype=np.int64), 3)
            he_a = f.ravel()
            he_b = np.roll(f, -1, axis=1).ravel()
            e_lo = np.minimum(he_a, he_b)
            e_hi = np.maximum(he_a, he_b)
            e_ord = np.lexsort((e_hi, e_lo))
            s_lo = e_lo[e_ord]
            s_hi = e_hi[e_ord]
            s_f = he_f[e_ord]
            pair_idx = np.flatnonzero((s_lo[:-1] == s_lo[1:]) & (s_hi[:-1] == s_hi[1:]))
            adj_f: list[list[int]] = [[] for _ in range(n_f)]
            for fa_i, fb_i in zip(s_f[pair_idx].tolist(), s_f[pair_idx + 1].tolist()):
                adj_f[fa_i].append(fb_i)
                adj_f[fb_i].append(fa_i)
            comp_labels = np.full(n_f, -1, dtype=np.int64)
            n_comp = 0
            for seed_f in range(n_f):
                if comp_labels[seed_f] >= 0:
                    continue
                comp_labels[seed_f] = n_comp
                q_c = [seed_f]
                h_c = 0
                while h_c < len(q_c):
                    cur_f = q_c[h_c]
                    h_c += 1
                    for nb_f in adj_f[cur_f]:
                        if comp_labels[nb_f] < 0:
                            comp_labels[nb_f] = n_comp
                            q_c.append(nb_f)
                n_comp += 1

            comp_vols: list[float] = []
            comp_faces_list: list[np.ndarray] = []
            comp_verts_list: list[np.ndarray] = []
            comp_boxes: list[tuple[np.ndarray, np.ndarray]] = []
            for cid in range(n_comp):
                cf = f[comp_labels == cid]
                if len(cf) < 4:
                    raise CrownAxisError("crown_mesh: closed mesh component must have >= 4 faces")
                origin = v[int(cf[0, 0])]
                a = v[cf[:, 0]] - origin
                b = v[cf[:, 1]] - origin
                c = v[cf[:, 2]] - origin
                vol_c = float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)
                if not math.isfinite(vol_c):
                    raise CrownAxisError("crown_mesh: non-finite enclosed volume")
                used_c = v[np.unique(cf)]
                comp_vols.append(vol_c)
                comp_faces_list.append(cf)
                comp_verts_list.append(used_c)
                comp_boxes.append((used_c.min(axis=0), used_c.max(axis=0)))

            total_vol = float(sum(comp_vols))
            if not math.isfinite(total_vol) or total_vol <= 1e-15:
                raise CrownAxisError("crown_mesh: closed mesh must have outward normals (positive volume)")

            if any(vc <= 1e-15 for vc in comp_vols):
                # A single parity probe represents a connected shell only after
                # ruling out crossings (including faces with all vertices inside).
                inward_faces = np.flatnonzero(np.asarray(comp_vols)[comp_labels] <= 1e-15)
                _, _, hits = self_intersections(
                    v, f, query=inward_faces, backend="bvh", check_patch=True, return_pairs=True
                )
                if np.any(comp_labels[hits[:, 0]] != comp_labels[hits[:, 1]]):
                    raise CrownAxisError("crown_mesh: intersecting shell components")
                pos_accels: dict[int, _MeshQueryAccel] = {}
                ray_dirs_chk = (
                    np.array([1.0, 0.3713906763541037, 0.24253562503633297], dtype=np.float64),
                    np.array([-0.31622776601683794, 1.0, -0.19611613513818404], dtype=np.float64),
                    np.array([0.2182178902359924, -0.4364357804719848, 1.0], dtype=np.float64),
                )
                ray_dirs_chk = tuple(d / float(np.linalg.norm(d)) for d in ray_dirs_chk)
                for idx, vol_c in enumerate(comp_vols):
                    if vol_c > 1e-15:
                        continue
                    lo_i, hi_i = comp_boxes[idx]
                    used_i = comp_verts_list[idx]
                    rep_pt = used_i[0]
                    strictly_enclosed = False
                    for j in range(n_comp):
                        if j == idx or comp_vols[j] <= 1e-15:
                            continue
                        lo_j, hi_j = comp_boxes[j]
                        if not (bool(np.all(lo_j < lo_i - 1e-6)) and bool(np.all(hi_i < hi_j - 1e-6))):
                            continue
                        acc_j = pos_accels.get(j)
                        if acc_j is None:
                            acc_j = _MeshQueryAccel(v, comp_faces_list[j])
                            pos_accels[j] = acc_j
                        d_ij, _ = acc_j.closest_points(used_i)
                        if float(np.min(d_ij)) <= 1e-6:
                            continue
                        cf_j = comp_faces_list[j]
                        q0_j = v[cf_j[:, 0]]
                        q1_j = v[cf_j[:, 1]]
                        q2_j = v[cf_j[:, 2]]
                        odd_votes = sum(
                            (_count_distinct_ray_hits(rep_pt, rd, q0_j, q1_j, q2_j, min_t=1e-7) % 2) == 1
                            for rd in ray_dirs_chk
                        )
                        if odd_votes >= 2:
                            strictly_enclosed = True
                            break
                    if not strictly_enclosed:
                        raise CrownAxisError("crown_mesh: closed mesh component has inward normals")
    return v, f, bool(report.is_watertight), bool(int(report.n_components) <= 1)


def _cross3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast 3D cross product for (K, 3) arrays without np.cross moveaxis overhead."""
    return np.column_stack(
        (
            a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
            a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
            a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0],
        )
    )


def _moller_trumbore_origin_ray(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, ray_dir: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized Möller-Trumbore for ray ``t * ray_dir`` (origin at 0, shifted frame).

    Returns ``(hit_face_indices, hit_t_values)`` for all hits with ``t >= -_RAY_EDGE_TOL``.
    """
    e1 = p1 - p0
    e2 = p2 - p0
    rx, ry, rz = float(ray_dir[0]), float(ray_dir[1]), float(ray_dir[2])
    hx = ry * e2[:, 2] - rz * e2[:, 1]
    hy = rz * e2[:, 0] - rx * e2[:, 2]
    hz = rx * e2[:, 1] - ry * e2[:, 0]
    det = e1[:, 0] * hx + e1[:, 1] * hy + e1[:, 2] * hz
    e1_sq = e1[:, 0] * e1[:, 0] + e1[:, 1] * e1[:, 1] + e1[:, 2] * e1[:, 2]
    e2_sq = e2[:, 0] * e2[:, 0] + e2[:, 1] * e2[:, 1] + e2[:, 2] * e2[:, 2]
    scale = np.sqrt(e1_sq * e2_sq)
    non_parallel = np.abs(det) > (_RAY_DET_REL_TOL * np.maximum(scale, 1e-30))
    cand = np.flatnonzero(non_parallel)
    if len(cand) == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.float64)

    inv_det = 1.0 / det[cand]
    s = -p0[cand]
    u = (s[:, 0] * hx[cand] + s[:, 1] * hy[cand] + s[:, 2] * hz[cand]) * inv_det
    e1c = e1[cand]
    qx = s[:, 1] * e1c[:, 2] - s[:, 2] * e1c[:, 1]
    qy = s[:, 2] * e1c[:, 0] - s[:, 0] * e1c[:, 2]
    qz = s[:, 0] * e1c[:, 1] - s[:, 1] * e1c[:, 0]
    v = (rx * qx + ry * qy + rz * qz) * inv_det
    e2c = e2[cand]
    t = (e2c[:, 0] * qx + e2c[:, 1] * qy + e2c[:, 2] * qz) * inv_det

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


_CERVICAL_SEED_COS = math.cos(math.radians(30.0))
_CERVICAL_GROW_COS = math.cos(math.radians(20.0))
_CERVICAL_COPLANAR_COS = math.cos(math.radians(3.0))


def _max_azimuth_gap_deg(angles: np.ndarray) -> float:
    if len(angles) < 3:
        return 360.0
    sa = np.sort(angles)
    diffs = np.diff(sa)
    wrap = (sa[0] + 2.0 * math.pi) - sa[-1]
    return math.degrees(max(float(np.max(diffs)), float(wrap)))


def _cervical_entry_cap_and_normal(
    p: np.ndarray,
    faces: np.ndarray,
    unit_normals: np.ndarray,
    u_occ: np.ndarray,
    *,
    areas: np.ndarray | None = None,
    u_imp: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Detect the SO(3)-invariant cervical basal margin cap ring/disk and its outward unit normal.

    Supports flat, angulated (``u_imp != u_occ`` or tilted cervical margin plane), marching-tets
    rippled (``build_crown_on_tibase``), and mildly scalloped CEJ margins without absorbing
    exterior coronal overhangs or conical/flared lateral emergence walls.
    """
    n_faces = len(faces)
    empty_mask = np.zeros(n_faces, dtype=bool)
    if n_faces == 0:
        return empty_mask, None

    if areas is None:
        n2_loc = np.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        areas = 0.5 * np.linalg.norm(n2_loc, axis=1)

    n_dot_occ = unit_normals @ u_occ
    apical = n_dot_occ <= -_CERVICAL_SEED_COS
    broad_ap = n_dot_occ <= -_OCCLUSAL_EXIT_COS
    if u_imp is not None and float(np.dot(u_imp, u_occ)) > 0.0:
        n_dot_imp = unit_normals @ u_imp
        apical = apical | ((n_dot_imp <= -_CERVICAL_SEED_COS) & (n_dot_occ <= -_OCCLUSAL_EXIT_COS))
        broad_ap = broad_ap | ((n_dot_imp <= -_OCCLUSAL_EXIT_COS) & (n_dot_occ <= -0.5))
    if not np.any(apical):
        return empty_mask, None

    used_v = np.unique(faces)
    p_used = p[used_v]
    ap_ids = np.flatnonzero(apical)

    base_axes = [-u_occ]
    if u_imp is not None and float(np.dot(u_imp, u_occ)) > 0.0:
        base_axes.append(-u_imp)
    cand_dirs: list[np.ndarray] = list(base_axes)

    # Also include area-dominant apical normal cluster and support-extreme incident apical normals.
    dom_fi = int(ap_ids[int(np.argmax(areas[ap_ids]))])
    n_dom0 = unit_normals[dom_fi]
    cand_dirs.append(n_dom0)
    co_dom = ap_ids[(unit_normals[ap_ids] @ n_dom0) >= _CERVICAL_COPLANAR_COS]
    nm_dom = np.sum(areas[co_dom, None] * unit_normals[co_dom], axis=0)
    nn_dom = float(np.linalg.norm(nm_dom))
    if nn_dom > 1e-12:
        cand_dirs.append(nm_dom / nn_dom)

    ap_f = faces[ap_ids]
    for d_ax in base_axes:
        s_v = p_used @ d_ax
        s_hi = float(np.max(s_v))
        ext_mask = np.zeros(len(p), dtype=bool)
        ext_mask[used_v[s_v >= s_hi - 1e-4]] = True
        inc_sub = ext_mask[ap_f[:, 0]] | ext_mask[ap_f[:, 1]] | ext_mask[ap_f[:, 2]]
        if np.any(inc_sub):
            inc_arr = ap_ids[inc_sub]
            best_fi = int(inc_arr[int(np.argmax(areas[inc_arr]))])
            n_b = unit_normals[best_fi]
            cand_dirs.append(n_b)
            co = inc_arr[(unit_normals[inc_arr] @ n_b) >= _CERVICAL_COPLANAR_COS]
            nm = np.sum(areas[co, None] * unit_normals[co], axis=0)
            nn = float(np.linalg.norm(nm))
            if nn > 1e-12:
                cand_dirs.append(nm / nn)

    uniq_dirs: list[np.ndarray] = []
    for d_cand in cand_dirs:
        if not any(float(np.dot(d_cand, u_prev)) >= 1.0 - 1e-9 for u_prev in uniq_dirs):
            uniq_dirs.append(d_cand)

    broad_ids = np.flatnonzero(broad_ap)
    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi in broad_ids.tolist():
        i0, i1, i2 = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            key = (a, b) if a < b else (b, a)
            edge_to_faces.setdefault(key, []).append(fi)

    d_mat = np.asarray(uniq_dirs, dtype=np.float64)
    proj_used = p_used @ d_mat.T
    s_max_all = np.max(proj_used, axis=0)
    s_min_all = np.min(proj_used, axis=0)

    best_mask: np.ndarray | None = None
    best_n: np.ndarray | None = None
    best_score = -math.inf

    for allow_partial_seed in (False, True):
        if allow_partial_seed and best_mask is not None:
            break
        for k, n_s in enumerate(uniq_dirs):
            s_max = float(s_max_all[k])
            span_s = max(s_max - float(s_min_all[k]), 1e-6)
            v_s = p @ n_s
            fv_s = v_s[faces]
            seed_tol = max(1e-4, 0.01 * span_s)
            scallop_tol = max(1e-4, 0.12 * span_s)
            if not allow_partial_seed:
                seed_k = (
                    apical
                    & ((unit_normals @ n_s) >= _CERVICAL_COPLANAR_COS)
                    & np.all((s_max - fv_s) <= 1e-4, axis=1)
                )
            else:
                seed_k = (
                    apical
                    & ((unit_normals @ n_s) >= _CERVICAL_COPLANAR_COS)
                    & np.any((s_max - fv_s) <= 1e-4, axis=1)
                    & np.all((s_max - fv_s) <= seed_tol, axis=1)
                )
            if not np.any(seed_k):
                continue

            # Check whether the flat hull-extreme seed_k already wraps 360 deg around the basal band centroid;
            # always compute the reference centroid over the full scallop_tol basal band (area-weighted when
            # faces exist) so a partial 1-sided scalloped trough cannot appear to wrap 360 deg around itself.
            band_faces_k = np.all((s_max - fv_s) <= scallop_tol, axis=1)
            if np.any(band_faces_k) and float(np.sum(areas[band_faces_k])) > 1e-12:
                bf_k = faces[band_faces_k]
                bf_c = (p[bf_k[:, 0]] + p[bf_k[:, 1]] + p[bf_k[:, 2]]) / 3.0
                c_bas_k = np.sum(areas[band_faces_k, None] * bf_c, axis=0) / float(np.sum(areas[band_faces_k]))
            else:
                basal_pts = p_used[(s_max - proj_used[:, k]) <= scallop_tol]
                if len(basal_pts) < 3:
                    continue
                c_bas_k = np.mean(basal_pts, axis=0)

            def _wraps_basal_360(face_mask_chk: np.ndarray, n_ref_chk: np.ndarray) -> bool:
                mf_c = faces[face_mask_chk]
                pa_c, pb_c, pc_c = p[mf_c[:, 0]], p[mf_c[:, 1]], p[mf_c[:, 2]]
                if len(mf_c) >= 16:
                    s_pts = (pa_c + pb_c + pc_c) / 3.0 - c_bas_k[None, :]
                else:
                    s_pts = (
                        np.vstack(
                            (
                                pa_c,
                                pb_c,
                                pc_c,
                                0.5 * (pa_c + pb_c),
                                0.5 * (pb_c + pc_c),
                                0.5 * (pc_c + pa_c),
                                (pa_c + pb_c + pc_c) / 3.0,
                            )
                        )
                        - c_bas_k[None, :]
                    )
                s_perp = s_pts - (s_pts @ n_ref_chk)[:, None] * n_ref_chk[None, :]
                n_perp = np.linalg.norm(s_perp, axis=1)
                ok_p = n_perp > 1e-7
                if int(np.sum(ok_p)) < 4:
                    return False
                sp_ok = s_perp[ok_p]
                e1_c = sp_ok[int(np.argmax(n_perp[ok_p]))]
                e1_c = e1_c / float(np.linalg.norm(e1_c))
                e2_c = np.cross(-n_ref_chk, e1_c)
                return _max_azimuth_gap_deg(np.arctan2(sp_ok @ e2_c, sp_ok @ e1_c)) < 150.0

            seed_n_raw = np.sum(areas[seed_k, None] * unit_normals[seed_k], axis=0)
            seed_n_len = float(np.linalg.norm(seed_n_raw))
            if seed_n_len <= 1e-12:
                continue
            seed_n = seed_n_raw / seed_n_len

            seed_wraps = _wraps_basal_360(seed_k, seed_n)
            ripple_tol = seed_tol if seed_wraps else scallop_tol
            grow_cos = -0.99 if seed_wraps else _CERVICAL_GROW_COS
            if seed_wraps:
                cand_k = (~seed_k) & ((unit_normals @ seed_n) >= 0.99) & np.all((s_max - fv_s) <= ripple_tol, axis=1)
            else:
                cand_k = broad_ap & ((unit_normals @ n_s) >= grow_cos) & np.all((s_max - fv_s) <= ripple_tol, axis=1)

            mask_k = seed_k.copy()
            if np.any(cand_k & (~seed_k)):
                queue = np.flatnonzero(seed_k).tolist()
                head = 0
                while head < len(queue):
                    cur = queue[head]
                    head += 1
                    i0, i1, i2 = int(faces[cur, 0]), int(faces[cur, 1]), int(faces[cur, 2])
                    for a, b in ((i0, i1), (i1, i2), (i2, i0)):
                        key = (a, b) if a < b else (b, a)
                        for nb in edge_to_faces.get(key, ()):
                            if not mask_k[nb] and cand_k[nb]:
                                if seed_wraps or float(np.dot(unit_normals[cur], unit_normals[nb])) >= _CERVICAL_GROW_COS:
                                    mask_k[nb] = True
                                    queue.append(nb)

            if seed_wraps:
                n_mean = seed_n
            else:
                n_mean_raw = np.sum(areas[mask_k, None] * unit_normals[mask_k], axis=0)
                n_mean_len = float(np.linalg.norm(n_mean_raw))
                if n_mean_len <= 1e-12:
                    continue
                n_mean = n_mean_raw / n_mean_len
            if float(np.dot(n_mean, u_occ)) > -_OCCLUSAL_EXIT_COS:
                continue

            if (not seed_wraps) and (not _wraps_basal_360(mask_k, n_mean)):
                continue

            area_k = float(np.sum(areas[mask_k]))
            align_occ = float(np.dot(n_mean, -u_occ))
            align_imp = float(np.dot(n_mean, -u_imp)) if u_imp is not None else align_occ
            score = (10000.0 if seed_wraps else 0.0) + max(align_occ, align_imp) * 1000.0 + align_occ * 100.0 + math.log1p(area_k)
            if score > best_score:
                best_score = score
                best_mask = mask_k
                best_n = n_mean

    if best_mask is None or best_n is None:
        return empty_mask, None
    return best_mask, best_n


def _cervical_entry_cap_mask(
    p: np.ndarray,
    faces: np.ndarray,
    unit_normals: np.ndarray,
    u_occ: np.ndarray,
    *,
    areas: np.ndarray | None = None,
    u_imp: np.ndarray | None = None,
) -> np.ndarray:
    """Exclude ONLY the cervical bottom margin ring/disk (including angulated, rippled, or mildly scalloped margins)."""
    mask, _ = _cervical_entry_cap_and_normal(p, faces, unit_normals, u_occ, areas=areas, u_imp=u_imp)
    return mask


def _ray_aabb_mask(
    q_uvw: tuple[float, float, float],
    d_uvw: tuple[float, float, float],
    u_min: np.ndarray,
    u_max: np.ndarray,
    v_min: np.ndarray,
    v_max: np.ndarray,
    w_min: np.ndarray,
    w_max: np.ndarray,
    *,
    min_t: float = 1e-5,
    pad: float = 1e-6,
) -> np.ndarray:
    """Exact conservative vectorized ray-AABB slab filter in orthonormal (U, V, W) coordinates."""
    t_near = np.full(len(u_min), min_t - pad, dtype=np.float64)
    t_far = np.full(len(u_min), np.inf, dtype=np.float64)
    for coord, d_c, lo, hi in (
        (q_uvw[0], d_uvw[0], u_min, u_max),
        (q_uvw[1], d_uvw[1], v_min, v_max),
        (q_uvw[2], d_uvw[2], w_min, w_max),
    ):
        if abs(d_c) < 1e-15:
            ok = (coord >= lo - pad) & (coord <= hi + pad)
            t_far = np.where(ok, t_far, -1.0)
        else:
            inv = 1.0 / d_c
            t1 = (lo - pad - coord) * inv
            t2 = (hi + pad - coord) * inv
            if inv >= 0.0:
                t_near = np.maximum(t_near, t1)
                t_far = np.minimum(t_far, t2)
            else:
                t_near = np.maximum(t_near, t2)
                t_far = np.minimum(t_far, t1)
    return t_near <= t_far


_ENCLOSURE_PLANE_TOL = 1e-12
_ENCLOSURE_GAP_TOL = 1e-6
_EDGE_PAIR_BATCH_TARGET = 262_144


def _is_enclosed_in_2d_section_contours(
    qu: float,
    qv: float,
    qw: float,
    slab_idx: np.ndarray,
    f0: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    u_coords: np.ndarray,
    v_coords: np.ndarray,
    w_coords: np.ndarray,
    n_verts: int,
) -> bool:
    """Exact topological 2D section-contour nesting test on horizontal plane ``W == qw + 0^+``.

    Slices every W-slab triangle of the closed oriented 2-manifold using Simulation of Simplicity
    (``w > qw`` vs ``w <= qw``), chains exact directed solid-on-left segments by undirected integer
    mesh edge IDs into closed simple 2D contours, and computes each contour's exact Dan Sunday
    winding number around ``(qu, qv)``.

    Returns True iff every contour closes cleanly, ``(qu, qv)`` lies strictly off the boundary in
    air (``sum(wn) == 0``), and at least one CCW outer solid contour strictly encloses ``(qu, qv)``
    (``wn > 0``). Points in the unbounded exterior complement — including arbitrarily bent L/U/spiral
    exterior slots under a roof — have ``wn == 0`` for every contour and return False (outer wall).
    """
    if len(slab_idx) == 0:
        return False

    v0 = f0[slab_idx]
    v1 = f1[slab_idx]
    v2 = f2[slab_idx]
    w0 = w_coords[v0]
    w1 = w_coords[v1]
    w2 = w_coords[v2]

    p0 = w0 > qw
    p1 = w1 > qw
    p2 = w2 > qw
    cross_mask = (p0 != p1) | (p0 != p2)
    if not np.any(cross_mask):
        return False

    v0c = v0[cross_mask]
    v1c = v1[cross_mask]
    v2c = v2[cross_mask]
    p0c = p0[cross_mask]
    p1c = p1[cross_mask]
    p2c = p2[cross_mask]

    # Identify lone vertex L and cyclic successors (O1, O2) of each crossed triangle.
    lone0 = (p0c != p1c) & (p0c != p2c)
    lone1 = (p1c != p0c) & (p1c != p2c)
    vl = np.where(lone0, v0c, np.where(lone1, v1c, v2c))
    vo1 = np.where(lone0, v1c, np.where(lone1, v2c, v0c))
    vo2 = np.where(lone0, v2c, np.where(lone1, v0c, v1c))
    s_lone = np.where(lone0, p0c, np.where(lone1, p1c, p2c))

    # Undirected integer mesh edge keys: guaranteed unique 1-regular directed permutation on closed manifolds.
    # Interpolate each crossed edge canonically from (e_lo -> e_hi) so adjacent triangles sharing an edge
    # produce bit-identical 2D vertices (zero ULP seam drift at ray-vertex ties in Dan Sunday's rule).
    e1_lo = np.minimum(vl, vo1)
    e1_hi = np.maximum(vl, vo1)
    e2_lo = np.minimum(vl, vo2)
    e2_hi = np.maximum(vl, vo2)

    w1_lo = w_coords[e1_lo]
    w1_hi = w_coords[e1_hi]
    t1 = (qw - w1_lo) / (w1_hi - w1_lo)
    p1u = u_coords[e1_lo] + t1 * (u_coords[e1_hi] - u_coords[e1_lo])
    p1v = v_coords[e1_lo] + t1 * (v_coords[e1_hi] - v_coords[e1_lo])

    w2_lo = w_coords[e2_lo]
    w2_hi = w_coords[e2_hi]
    t2 = (qw - w2_lo) / (w2_hi - w2_lo)
    p2u = u_coords[e2_lo] + t2 * (u_coords[e2_hi] - u_coords[e2_lo])
    p2v = v_coords[e2_lo] + t2 * (v_coords[e2_hi] - v_coords[e2_lo])

    stride = int(n_verts)
    if stride < (1 << 31):
        e1_key = e1_lo.astype(np.int64) * stride + e1_hi.astype(np.int64)
        e2_key = e2_lo.astype(np.int64) * stride + e2_hi.astype(np.int64)
    else:
        e1_key = [int(a) * stride + int(b) for a, b in zip(e1_lo.tolist(), e1_hi.tolist())]
        e2_key = [int(a) * stride + int(b) for a, b in zip(e2_lo.tolist(), e2_hi.tolist())]

    # Outward-normal solid-on-left orientation: s_lone=True -> P1->P2 (e1->e2); s_lone=False -> P2->P1 (e2->e1).
    au = np.where(s_lone, p1u, p2u) - qu
    av = np.where(s_lone, p1v, p2v) - qv
    bu = np.where(s_lone, p2u, p1u) - qu
    bv = np.where(s_lone, p2v, p1v) - qv

    # Reject conservatively (keep outer) if query point sits on/within 1e-11 mm of any section edge.
    du = bu - au
    dv = bv - av
    dd = du * du + dv * dv
    safe_dd = np.where(dd > 1e-24, dd, 1.0)
    s_proj = np.clip(-(au * du + av * dv) / safe_dd, 0.0, 1.0)
    px = au + s_proj * du
    py = av + s_proj * dv
    if bool(np.any((px * px + py * py) <= 1e-22)):
        return False

    # Vectorized exact Dan Sunday winding-number increments across the +U ray.
    cross = au * bv - av * bu
    dw = ((av <= 0.0) & (bv > 0.0) & (cross > 0.0)).astype(np.int8) - (
        (bv <= 0.0) & (av > 0.0) & (cross < 0.0)
    ).astype(np.int8)

    # Exact vectorized early exit: enclosed air requires total_wn == 0 AND at least one +1 crossing.
    if int(dw.sum()) != 0 or not bool(np.any(dw > 0)):
        return False

    if isinstance(e1_key, np.ndarray):
        tail_list = np.where(s_lone, e1_key, e2_key).tolist()
        head_list = np.where(s_lone, e2_key, e1_key).tolist()
    else:
        s_list = s_lone.tolist()
        tail_list = [k1 if sl else k2 for k1, k2, sl in zip(e1_key, e2_key, s_list)]
        head_list = [k2 if sl else k1 for k1, k2, sl in zip(e1_key, e2_key, s_list)]

    nxt: dict[int, tuple[int, int]] = {}
    for tk, hk, dwi in zip(tail_list, head_list, dw.tolist()):
        if tk in nxt:
            return False
        nxt[tk] = (hk, dwi)

    visited: set[int] = set()
    has_enclosing_outer = False
    total_wn = 0
    for start in nxt:
        if start in visited:
            continue
        cur = start
        loop_wn = 0
        while cur not in visited:
            visited.add(cur)
            step = nxt.get(cur)
            if step is None:
                return False
            nxt_k, dwi = step
            loop_wn += dwi
            cur = nxt_k
        if cur != start:
            return False
        if loop_wn > 0:
            has_enclosing_outer = True
        total_wn += loop_wn

    return bool(has_enclosing_outer and total_wn == 0)


def _extract_forward_non_shared_edges(
    p: np.ndarray,
    faces: np.ndarray,
    shared_vset: set[int],
    u_imp: np.ndarray,
    v_dists: dict[int, float],
    ub_d: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique non-shared edges clipped to ``x . u_imp >= 0``, pruned by exact Stewart bound."""
    edges = _extract_unique_edges(faces, len(p))
    if len(edges) == 0:
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty

    if shared_vset:
        keep_ns = np.array(
            [(int(e[0]) not in shared_vset) and (int(e[1]) not in shared_vset) for e in edges],
            dtype=bool,
        )
        edges = edges[keep_ns]
        if len(edges) == 0:
            empty = np.empty((0, 3), dtype=np.float64)
            return empty, empty, empty

    ia = edges[:, 0]
    ib = edges[:, 1]
    pa = p[ia]
    pb = p[ib]
    ha = pa @ u_imp
    hb = pb @ u_imp

    both_neg = (ha < -1e-9) & (hb < -1e-9)
    if np.all(both_neg):
        empty = np.empty((0, 3), dtype=np.float64)
        return empty, empty, empty

    keep_fwd = ~both_neg
    ia = ia[keep_fwd]
    ib = ib[keep_fwd]
    pa = pa[keep_fwd].copy()
    pb = pb[keep_fwd].copy()
    ha = ha[keep_fwd]
    hb = hb[keep_fwd]

    clipped_pts: list[np.ndarray] = []
    cross_a = (ha < 0.0) & (hb >= 0.0)
    if np.any(cross_a):
        denom = hb[cross_a] - ha[cross_a]
        alpha = np.where(denom > 0.0, np.clip(-ha[cross_a] / denom, 0.0, 1.0), 0.0)
        new_a = pa[cross_a] + alpha[:, None] * (pb[cross_a] - pa[cross_a])
        pa[cross_a] = new_a
        clipped_pts.append(new_a)
    cross_b = (hb < 0.0) & (ha >= 0.0)
    if np.any(cross_b):
        denom = ha[cross_b] - hb[cross_b]
        alpha = np.where(denom > 0.0, np.clip(-hb[cross_b] / denom, 0.0, 1.0), 0.0)
        new_b = pb[cross_b] + alpha[:, None] * (pa[cross_b] - pb[cross_b])
        pb[cross_b] = new_b
        clipped_pts.append(new_b)

    # Exact Stewart's theorem pruning: for any y in opposite surface and x on [a, b],
    # ||x - y||^2 >= min(d(a), d(b))^2 - 0.25 * ||b - a||^2.
    unclipped = (~cross_a) & (~cross_b)
    if math.isfinite(ub_d) and v_dists:
        ub2 = ub_d * ub_d
        slack2 = 1e-9 * max(ub2, 1.0)
        edge_len2 = np.einsum("ij,ij->i", pb - pa, pb - pa)
        keep_stewart = np.ones(len(pa), dtype=bool)
        for idx in np.flatnonzero(unclipped).tolist():
            da = v_dists.get(int(ia[idx]))
            db = v_dists.get(int(ib[idx]))
            if da is not None and db is not None:
                d_min = da if da < db else db
                if (d_min * d_min - 0.25 * float(edge_len2[idx])) > ub2 + slack2:
                    keep_stewart[idx] = False
        pa = pa[keep_stewart]
        pb = pb[keep_stewart]

    c_pts = np.vstack(clipped_pts) if clipped_pts else np.empty((0, 3), dtype=np.float64)
    return pa, pb, c_pts


def _min_non_shared_edge_clearance(
    p: np.ndarray,
    inner_faces: np.ndarray,
    outer_faces: np.ndarray,
    shared_vset: set[int],
    u_imp: np.ndarray,
    inner_v_dists: dict[int, float],
    outer_v_dists: dict[int, float],
    outer_accel: _MeshQueryAccel,
    inner_accel: _MeshQueryAccel,
    ub_d: float,
) -> float:
    """Exact minimum edge-to-edge clearance between non-shared forward edges of inner & outer walls."""
    best_d = float(ub_d)
    ap, aq, in_clip = _extract_forward_non_shared_edges(p, inner_faces, shared_vset, u_imp, inner_v_dists, best_d)
    bp, bq, out_clip = _extract_forward_non_shared_edges(p, outer_faces, shared_vset, u_imp, outer_v_dists, best_d)

    if len(in_clip) > 0:
        d_ic, _ = outer_accel.closest_points(in_clip)
        best_d = min(best_d, float(np.min(d_ic)))
    if len(out_clip) > 0:
        d_oc, _ = inner_accel.closest_points(out_clip)
        best_d = min(best_d, float(np.min(d_oc)))

    n_a = len(ap)
    n_b = len(bp)
    if n_a == 0 or n_b == 0 or best_d <= 0.0:
        return best_d

    best_d2 = best_d * best_d
    a_min = np.minimum(ap, aq)
    a_max = np.maximum(ap, aq)
    b_min = np.minimum(bp, bq)
    b_max = np.maximum(bp, bq)

    chunk_size = max(1, _EDGE_PAIR_BATCH_TARGET // max(n_b, 1))
    for start in range(0, n_a, chunk_size):
        end = min(n_a, start + chunk_size)
        cmn = a_min[start:end]
        cmx = a_max[start:end]
        dx = np.maximum(0.0, np.maximum(cmn[:, None, 0] - b_max[None, :, 0], b_min[None, :, 0] - cmx[:, None, 0]))
        dy = np.maximum(0.0, np.maximum(cmn[:, None, 1] - b_max[None, :, 1], b_min[None, :, 1] - cmx[:, None, 1]))
        dz = np.maximum(0.0, np.maximum(cmn[:, None, 2] - b_max[None, :, 2], b_min[None, :, 2] - cmx[:, None, 2]))
        aabb_d2 = dx * dx + dy * dy + dz * dz

        slack = 1e-12 + 1e-12 * best_d2
        ia, ib = np.nonzero(aabb_d2 <= best_d2 + slack)
        if len(ia) == 0:
            continue
        ga = start + ia
        _, _, d2 = _closest_points_segments_pairs(ap[ga], aq[ga], bp[ib], bq[ib])
        local_d2 = float(np.min(d2))
        if local_d2 < best_d2:
            best_d2 = max(0.0, local_d2)
            if best_d2 <= 0.0:
                return 0.0
    return math.sqrt(max(0.0, best_d2))


def _all_rays_hit_batched(
    q: np.ndarray,
    dirs: np.ndarray,
    s0: np.ndarray,
    te1: np.ndarray,
    te2: np.ndarray,
    c_det: np.ndarray,
    scale_tol: np.ndarray,
    min_t: float = 1e-5,
) -> bool:
    """Exact batched Möller-Trumbore via scalar triple products: True iff every ray in ``dirs`` hits >= 1 tri."""
    if len(s0) == 0:
        return False
    neg_p0 = q[None, :] - s0
    c_u = _cross3(te2, neg_p0)
    c_v = _cross3(neg_p0, te1)
    t_num = (te2[:, 0] * c_v[:, 0] + te2[:, 1] * c_v[:, 1] + te2[:, 2] * c_v[:, 2])[:, None]

    det = c_det @ dirs.T
    non_par = np.abs(det) > scale_tol[:, None]
    safe_det = np.where(non_par, det, 1.0)
    inv_det = 1.0 / safe_det
    u = (c_u @ dirs.T) * inv_det
    v = (c_v @ dirs.T) * inv_det
    t = t_num * inv_det

    hits = (
        non_par
        & np.isfinite(t)
        & (u >= -_RAY_EDGE_TOL)
        & (v >= -_RAY_EDGE_TOL)
        & ((u + v) <= 1.0 + _RAY_EDGE_TOL)
        & (t > min_t)
    )
    return bool(np.all(np.any(hits, axis=0)))


def _count_vertical_occ_hits(
    qu: float,
    qv: float,
    qw: float,
    u0: np.ndarray,
    v0: np.ndarray,
    w0: np.ndarray,
    du1: np.ndarray,
    dv1: np.ndarray,
    dw1: np.ndarray,
    du2: np.ndarray,
    dv2: np.ndarray,
    dw2: np.ndarray,
    det2d: np.ndarray,
    det_tol: np.ndarray,
    min_t: float = 1e-5,
) -> int:
    """Exact +W vertical ray-triangle intersection count in (U, V, W) (algebraically identical to Möller-Trumbore)."""
    non_par = np.abs(det2d) > det_tol
    if not np.any(non_par):
        return 0
    inv = 1.0 / det2d[non_par]
    su = qu - u0[non_par]
    sv = qv - v0[non_par]
    bu = (su * dv2[non_par] - sv * du2[non_par]) * inv
    bv = (du1[non_par] * sv - dv1[non_par] * su) * inv
    in_tri = (bu >= -_RAY_EDGE_TOL) & (bv >= -_RAY_EDGE_TOL) & ((bu + bv) <= 1.0 + _RAY_EDGE_TOL)
    if not np.any(in_tri):
        return 0
    idx = np.flatnonzero(non_par)[in_tri]
    t = (w0[idx] + bu[in_tri] * dw1[idx] + bv[in_tri] * dw2[idx]) - qw
    fwd = np.sort(t[t > min_t])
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
    *,
    occ_cap_mask: np.ndarray | None = None,
    cerv_cap_mask: np.ndarray | None = None,
    cerv_normal: np.ndarray | None = None,
    u_imp: np.ndarray | None = None,
    is_single_component: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Separate true bottom-opening cervical intaglio cavity faces from outer exterior crown walls.

    An open single-shell crown never drops faces into ``inner_wall_ids``. On a closed oriented
    2-manifold crown, combines:
      1. 3D non-basal manifold cavity topology: groups ``wall_ids`` across mesh edges above the
         cervical margin cap ``cerv_cap_mask`` (or sharp hairpin knife-edge basal rim). A component
         can only be an internal intaglio socket if it lies on the main crown shell component, its
         3D boundary ``dC`` is non-empty, disjoint from the occlusal exit cap, and opens strictly
         through ``cerv_cap_mask`` / cervical margin (rejecting 3D Z-bent lateral recesses and
         sealed internal voids).
      2. Per-face local enclosure along the cervical-base-aligned cavity axis ``u_slice``:
         ``occ_hits(+u_slice) >= 2``, ``n_hits(+n_f) >= 2`` (above cervical rim), and exact
         Simulation-of-Simplicity 2D section-contour winding nesting at heights strictly above
         ``w_cerv_rim_max`` across both face test points and critical mesh W-event midpoints,
         with 3D component propagation so any unenclosed face marks its entire component exterior.
    """
    if not is_closed or len(wall_ids) == 0:
        return wall_ids, np.empty((0,), dtype=np.int64)

    n_tris = len(faces)
    if cerv_cap_mask is None:
        cerv_mask, detected_cerv_n = _cervical_entry_cap_and_normal(
            p, faces, unit_normals, u_occ, u_imp=u_imp
        )
        if cerv_normal is None:
            cerv_normal = detected_cerv_n
    else:
        cerv_mask = cerv_cap_mask
        if cerv_normal is None and bool(np.any(cerv_mask)):
            n_sum_c = np.sum(unit_normals[cerv_mask], axis=0)
            n_len_c = float(np.linalg.norm(n_sum_c))
            if n_len_c > 1e-12:
                cerv_normal = n_sum_c / n_len_c

    has_cerv_cap = bool(np.any(cerv_mask))

    # Build full-mesh undirected edge pairs once (used for main-shell check, knife-edge rim, and nc_adj).
    he_f = np.repeat(np.arange(n_tris, dtype=np.int64), 3)
    he_a = faces.ravel()
    he_b = np.roll(faces, -1, axis=1).ravel()
    e_lo = np.minimum(he_a, he_b)
    e_hi = np.maximum(he_a, he_b)
    e_ord = np.lexsort((e_hi, e_lo))
    s_lo = e_lo[e_ord]
    s_hi = e_hi[e_ord]
    s_f = he_f[e_ord]
    pair_idx = np.flatnonzero((s_lo[:-1] == s_lo[1:]) & (s_hi[:-1] == s_hi[1:]))
    ea_f = s_f[pair_idx]
    eb_f = s_f[pair_idx + 1]
    e_va = s_lo[pair_idx]
    e_vb = s_hi[pair_idx]

    # Restrict candidate inner cavity walls strictly to the main crown shell component containing occ_cap_mask
    # (prevents disconnected sealed internal void bubbles from ever entering inner_wall_ids).
    in_main_shell = np.ones(n_tris, dtype=bool)
    if (not is_single_component) and occ_cap_mask is not None and bool(np.any(occ_cap_mask)):
        full_adj: list[list[int]] = [[] for _ in range(n_tris)]
        for fa_i, fb_i in zip(ea_f.tolist(), eb_f.tolist()):
            full_adj[fa_i].append(fb_i)
            full_adj[fb_i].append(fa_i)
        in_main_shell = np.zeros(n_tris, dtype=bool)
        q_shell = np.flatnonzero(occ_cap_mask).tolist()
        for sf_i in q_shell:
            in_main_shell[sf_i] = True
        h_sh = 0
        while h_sh < len(q_shell):
            cur_sh = q_shell[h_sh]
            h_sh += 1
            for nb_sh in full_adj[cur_sh]:
                if not in_main_shell[nb_sh]:
                    in_main_shell[nb_sh] = True
                    q_shell.append(nb_sh)

    used_v = np.unique(faces) if is_single_component else (np.unique(faces[in_main_shell]) if bool(np.any(in_main_shell)) else np.unique(faces))

    # Choose cavity slicing axis u_slice perpendicular to the cervical margin plane (supports angulated u_imp != u_occ).
    u_slice = u_occ
    if has_cerv_cap and cerv_normal is not None:
        n_c_len = float(np.linalg.norm(cerv_normal))
        if n_c_len > 1e-12 and float(np.dot(-cerv_normal / n_c_len, u_occ)) > 0.0:
            u_slice = -cerv_normal / n_c_len
    elif (not has_cerv_cap) and u_imp is not None and float(np.dot(u_imp, u_occ)) > 0.0 and len(ea_f) > 0:
        # 1D knife-edge hollow crown (zero flat bottom cap faces): prefer axis whose basal plane hosts a sharp hairpin rim.
        hairpin_mask = np.einsum("ij,ij->i", unit_normals[ea_f], unit_normals[eb_f]) <= -0.5
        if bool(np.any(hairpin_mask)):
            hp_va = e_va[hairpin_mask]
            hp_vb = e_vb[hairpin_mask]
            best_hp_cnt = -1
            for ax_cand in (u_occ, u_imp):
                w_cand = p @ ax_cand
                wb_c = float(np.min(w_cand[used_v]))
                wt_c = max(float(np.max(w_cand[used_v])) - wb_c, 1e-6)
                bt_c = max(1e-4, 1e-5 * wt_c)
                cnt_c = int(np.sum(np.maximum(w_cand[hp_va], w_cand[hp_vb]) <= wb_c + bt_c))
                if cnt_c > best_hp_cnt:
                    best_hp_cnt = cnt_c
                    if cnt_c >= 3:
                        u_slice = ax_cand

    # Orthonormal basis (e1_fb, e2_fb, u_slice) for exact conservative XY-AABB & W-slab prefiltering.
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(u_slice[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    e1_fb = ref - float(np.dot(ref, u_slice)) * u_slice
    e1_fb /= float(np.linalg.norm(e1_fb))
    e2_fb = np.cross(u_slice, e1_fb)

    u_coords = p @ e1_fb
    v_coords = p @ e2_fb
    w_coords = p @ u_slice
    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    u0_a, u1_a, u2_a = u_coords[f0], u_coords[f1], u_coords[f2]
    v0_a, v1_a, v2_a = v_coords[f0], v_coords[f1], v_coords[f2]
    w0_a, w1_a, w2_a = w_coords[f0], w_coords[f1], w_coords[f2]
    du1_a, du2_a = u1_a - u0_a, u2_a - u0_a
    dv1_a, dv2_a = v1_a - v0_a, v2_a - v0_a
    dw1_a, dw2_a = w1_a - w0_a, w2_a - w0_a
    det2d_a = du1_a * dv2_a - dv1_a * du2_a
    u_min = np.minimum(np.minimum(u0_a, u1_a), u2_a)
    u_max = np.maximum(np.maximum(u0_a, u1_a), u2_a)
    v_min = np.minimum(np.minimum(v0_a, v1_a), v2_a)
    v_max = np.maximum(np.maximum(v0_a, v1_a), v2_a)
    w_min = np.minimum(np.minimum(w0_a, w1_a), w2_a)
    w_max = np.maximum(np.maximum(w0_a, w1_a), w2_a)

    # Precompute vertical-ray scale tolerance once.
    te1_all = p1 - p0
    te2_all = p2 - p0
    scale_tol_all = _RAY_DET_REL_TOL * np.maximum(
        np.linalg.norm(te1_all, axis=1) * np.linalg.norm(te2_all, axis=1), 1e-30
    )

    pad = 1e-6
    n_tris = len(faces)
    g_xy = min(32, max(1, int(math.sqrt(n_tris)) // 2))
    b_w = min(64, max(1, n_tris // 32))

    u_lo = float(np.min(u_min)) - pad
    u_hi = float(np.max(u_max)) + pad
    v_lo = float(np.min(v_min)) - pad
    v_hi = float(np.max(v_max)) + pad
    w_lo = float(np.min(w_min)) - pad
    w_hi = float(np.max(w_max)) + pad
    u_span = max(u_hi - u_lo, 1e-12)
    v_span = max(v_hi - v_lo, 1e-12)
    w_span = max(w_hi - w_lo, 1e-12)

    xy_bins: list[np.ndarray] | None = None
    if g_xy > 1:
        xy_lists: list[list[int]] = [[] for _ in range(g_xy * g_xy)]
        iu0 = np.clip(np.floor((u_min - pad - u_lo) / u_span * g_xy).astype(np.int64), 0, g_xy - 1)
        iu1 = np.clip(np.floor((u_max + pad - u_lo) / u_span * g_xy).astype(np.int64), 0, g_xy - 1)
        iv0 = np.clip(np.floor((v_min - pad - v_lo) / v_span * g_xy).astype(np.int64), 0, g_xy - 1)
        iv1 = np.clip(np.floor((v_max + pad - v_lo) / v_span * g_xy).astype(np.int64), 0, g_xy - 1)
        for ti in range(n_tris):
            a0, a1 = int(iu0[ti]), int(iu1[ti])
            b0, b1 = int(iv0[ti]), int(iv1[ti])
            for ix in range(a0, a1 + 1):
                row_off = ix * g_xy
                for iy in range(b0, b1 + 1):
                    xy_lists[row_off + iy].append(ti)
        xy_bins = [np.asarray(lst, dtype=np.int64) for lst in xy_lists]

    w_bins: list[np.ndarray] | None = None
    if b_w > 1:
        w_lists: list[list[int]] = [[] for _ in range(b_w)]
        iw0 = np.clip(np.floor((w_min - pad - w_lo) / w_span * b_w).astype(np.int64), 0, b_w - 1)
        iw1 = np.clip(np.floor((w_max + pad - w_lo) / w_span * b_w).astype(np.int64), 0, b_w - 1)
        for ti in range(n_tris):
            for iw in range(int(iw0[ti]), int(iw1[ti]) + 1):
                w_lists[iw].append(ti)
        w_bins = [np.asarray(lst, dtype=np.int64) for lst in w_lists]

    # 2-level coarse block AABBs (sorted spatially along W) for O(M/128) ray-AABB prefiltering of +n_f rays.
    blk_size = 128
    blk_order: np.ndarray | None = None
    blk_u_min = blk_u_max = blk_v_min = blk_v_max = blk_w_min = blk_w_max = None
    if n_tris > blk_size * 2:
        blk_order = np.argsort(w_min, kind="mergesort")
        n_blk = (n_tris + blk_size - 1) // blk_size
        blk_u_min = np.empty(n_blk, dtype=np.float64)
        blk_u_max = np.empty(n_blk, dtype=np.float64)
        blk_v_min = np.empty(n_blk, dtype=np.float64)
        blk_v_max = np.empty(n_blk, dtype=np.float64)
        blk_w_min = np.empty(n_blk, dtype=np.float64)
        blk_w_max = np.empty(n_blk, dtype=np.float64)
        for bi in range(n_blk):
            seg = blk_order[bi * blk_size : min(n_tris, (bi + 1) * blk_size)]
            blk_u_min[bi] = float(np.min(u_min[seg]))
            blk_u_max[bi] = float(np.max(u_max[seg]))
            blk_v_min[bi] = float(np.min(v_min[seg]))
            blk_v_max[bi] = float(np.max(v_max[seg]))
            blk_w_min[bi] = float(np.min(w_min[seg]))
            blk_w_max[bi] = float(np.max(w_max[seg]))

    # 3D non-basal manifold face-component topology & critical mesh W-events along u_slice.
    w_used = w_coords[used_v]
    w_base = float(np.min(w_used))
    w_top = float(np.max(w_used))
    w_true_span = max(w_top - w_base, 1e-6)
    basal_tol = max(1e-4, 1e-5 * w_true_span)
    if has_cerv_cap:
        cerv_shell_mask = cerv_mask & in_main_shell
        cerv_use = cerv_shell_mask if bool(np.any(cerv_shell_mask)) else cerv_mask
        w_cerv_rim_max = float(np.max(w_coords[np.unique(faces[cerv_use])]))
    else:
        w_cerv_rim_max = w_base
    w_slice_floor = w_cerv_rim_max + basal_tol

    w_sorted = np.sort(w_used)
    if len(w_sorted) > 1:
        keep_ev = np.empty(len(w_sorted), dtype=bool)
        keep_ev[0] = True
        keep_ev[1:] = np.diff(w_sorted) > 1e-6
        w_events = w_sorted[keep_ev]
    else:
        w_events = w_sorted

    in_wall = np.zeros(n_tris, dtype=bool)
    in_wall[wall_ids] = True
    in_wall &= in_main_shell

    e_w_max = np.maximum(w_coords[e_va], w_coords[e_vb])
    e_n_dot = np.einsum("ij,ij->i", unit_normals[ea_f], unit_normals[eb_f]) if len(ea_f) > 0 else np.empty((0,), dtype=np.float64)

    nc_adj: dict[int, list[int]] = {}
    has_bnd_edge = np.zeros(n_tris, dtype=bool)
    has_non_cerv_bnd = np.zeros(n_tris, dtype=bool)

    for fa_i, fb_i, ew, ndot in zip(ea_f.tolist(), eb_f.tolist(), e_w_max.tolist(), e_n_dot.tolist()):
        wa = bool(in_wall[fa_i])
        wb = bool(in_wall[fb_i])
        is_knife_basal_rim = (ew <= w_base + basal_tol) and (ndot <= -0.5)
        if wa and wb and (not is_knife_basal_rim):
            nc_adj.setdefault(fa_i, []).append(fb_i)
            nc_adj.setdefault(fb_i, []).append(fa_i)
        else:
            if wa:
                has_bnd_edge[fa_i] = True
                occ_nb = occ_cap_mask is not None and bool(occ_cap_mask[fb_i])
                cerv_ok = (not occ_nb) and (bool(cerv_mask[fb_i]) or is_knife_basal_rim)
                if not cerv_ok:
                    has_non_cerv_bnd[fa_i] = True
            if wb:
                has_bnd_edge[fb_i] = True
                occ_nb = occ_cap_mask is not None and bool(occ_cap_mask[fa_i])
                cerv_ok = (not occ_nb) and (bool(cerv_mask[fa_i]) or is_knife_basal_rim)
                if not cerv_ok:
                    has_non_cerv_bnd[fb_i] = True

    def _slab_at_w(w_q: float) -> np.ndarray:
        if w_q < w_lo or w_q > w_hi:
            return np.empty((0,), dtype=np.int64)
        if w_bins is not None:
            iw_q = min(b_w - 1, max(0, int((w_q - w_lo) / w_span * b_w)))
            wc_q = w_bins[iw_q]
            if len(wc_q) == 0:
                return np.empty((0,), dtype=np.int64)
            return wc_q[(w_min[wc_q] <= w_q + 1e-9) & (w_max[wc_q] >= w_q - 1e-9)]
        return np.flatnonzero((w_min <= w_q + 1e-9) & (w_max >= w_q - 1e-9))

    n_v_total = len(p)
    eps = 1e-4

    def _is_face_locally_enclosed(fi: int, comp_len: int) -> tuple[bool, bool]:
        c_f = centroids[fi]
        n_f = unit_normals[fi]
        n_dot_slice = float(np.dot(n_f, u_slice))
        q = c_f + eps * n_f
        qu = float(np.dot(q, e1_fb))
        qv = float(np.dot(q, e2_fb))
        qw = float(np.dot(q, u_slice))

        # 1. Required for all inner cavity faces: +u_slice ray hits >= 2 distinct surfaces (XY-AABB prefiltered).
        if qu < u_lo or qu > u_hi or qv < v_lo or qv > v_hi:
            return False, False
        if xy_bins is not None:
            ix = min(g_xy - 1, max(0, int((qu - u_lo) / u_span * g_xy)))
            iy = min(g_xy - 1, max(0, int((qv - v_lo) / v_span * g_xy)))
            cand = xy_bins[ix * g_xy + iy]
            if len(cand) == 0:
                return False, False
            occ_sub = (
                (u_min[cand] <= qu + pad)
                & (u_max[cand] >= qu - pad)
                & (v_min[cand] <= qv + pad)
                & (v_max[cand] >= qv - pad)
                & (w_max[cand] >= qw + 1e-5 - pad)
            )
            occ_idx = cand[occ_sub]
        else:
            occ_idx = np.flatnonzero(
                (u_min <= qu + pad)
                & (u_max >= qu - pad)
                & (v_min <= qv + pad)
                & (v_max >= qv - pad)
                & (w_max >= qw + 1e-5 - pad)
            )
        if len(occ_idx) < 2:
            return False, False
        if (
            _count_vertical_occ_hits(
                qu,
                qv,
                qw,
                u0_a[occ_idx],
                v0_a[occ_idx],
                w0_a[occ_idx],
                du1_a[occ_idx],
                dv1_a[occ_idx],
                dw1_a[occ_idx],
                du2_a[occ_idx],
                dv2_a[occ_idx],
                dw2_a[occ_idx],
                det2d_a[occ_idx],
                scale_tol_all[occ_idx],
                min_t=1e-5,
            )
            < 2
        ):
            return False, False

        slab_idx: np.ndarray | None = None

        # 2. Fast 1-ray filter for lateral/vertical faces (avoiding downward escape right at basal rim):
        if n_dot_slice >= 0.0 or (n_dot_slice > -1e-2 and qw > w_slice_floor + 0.05 * w_true_span):
            du = float(np.dot(n_f, e1_fb))
            dv = float(np.dot(n_f, e2_fb))
            dw = n_dot_slice
            if abs(dw) <= 1e-9:
                slab_idx = _slab_at_w(qw)
                if len(slab_idx) == 0:
                    return False, False
                n_sub = _ray_aabb_mask(
                    (qu, qv, qw),
                    (du, dv, dw),
                    u_min[slab_idx],
                    u_max[slab_idx],
                    v_min[slab_idx],
                    v_max[slab_idx],
                    w_min[slab_idx],
                    w_max[slab_idx],
                    min_t=1e-5,
                    pad=pad,
                )
                n_idx = slab_idx[n_sub]
            elif blk_order is not None:
                assert blk_u_min is not None and blk_u_max is not None
                assert blk_v_min is not None and blk_v_max is not None
                assert blk_w_min is not None and blk_w_max is not None
                hit_blks = np.flatnonzero(
                    _ray_aabb_mask(
                        (qu, qv, qw),
                        (du, dv, dw),
                        blk_u_min,
                        blk_u_max,
                        blk_v_min,
                        blk_v_max,
                        blk_w_min,
                        blk_w_max,
                        min_t=1e-5,
                        pad=pad,
                    )
                )
                if len(hit_blks) == 0:
                    n_idx = np.empty((0,), dtype=np.int64)
                else:
                    cand_n = np.concatenate(
                        [blk_order[int(bi) * blk_size : min(n_tris, (int(bi) + 1) * blk_size)] for bi in hit_blks]
                    )
                    n_sub = _ray_aabb_mask(
                        (qu, qv, qw),
                        (du, dv, dw),
                        u_min[cand_n],
                        u_max[cand_n],
                        v_min[cand_n],
                        v_max[cand_n],
                        w_min[cand_n],
                        w_max[cand_n],
                        min_t=1e-5,
                        pad=pad,
                    )
                    n_idx = cand_n[n_sub]
            else:
                n_mask = _ray_aabb_mask(
                    (qu, qv, qw),
                    (du, dv, dw),
                    u_min,
                    u_max,
                    v_min,
                    v_max,
                    w_min,
                    w_max,
                    min_t=1e-5,
                    pad=pad,
                )
                n_idx = np.flatnonzero(n_mask)
            if len(n_idx) < 2:
                return False, False
            if _count_distinct_ray_hits(q, n_f, p0[n_idx], p1[n_idx], p2[n_idx], min_t=1e-5) < 2:
                return False, False

        # 3. Exact topological 2D section-contour enclosure (direct at qw, or above non-planar scalloped rim).
        tv = (p0[fi], p1[fi], p2[fi])
        tw = (float(w0_a[fi]), float(w1_a[fi]), float(w2_a[fi]))
        ord_v = sorted((0, 1, 2), key=lambda idx: tw[idx])
        v_lo_pt, v_md_pt, v_hi_pt = tv[ord_v[0]], tv[ord_v[1]], tv[ord_v[2]]
        w_a, w_b, w_c = tw[ord_v[0]], tw[ord_v[1]], tw[ord_v[2]]

        if slab_idx is None:
            slab_idx = _slab_at_w(qw)
        direct_ok = len(slab_idx) > 0 and _is_enclosed_in_2d_section_contours(
            qu,
            qv,
            qw,
            slab_idx,
            f0,
            f1,
            f2,
            u_coords,
            v_coords,
            w_coords,
            n_v_total,
        )
        verified_2d = direct_ok
        if not direct_ok:
            if qw > w_slice_floor:
                return False, False
            if w_c > w_slice_floor + 1e-4 and (w_c - w_a) > 1e-6:
                w_probe = 0.5 * (w_slice_floor + w_c)
                t_ac_p = (w_probe - w_a) / (w_c - w_a)
                pt_1_p = v_lo_pt + t_ac_p * (v_hi_pt - v_lo_pt)
                if w_probe <= w_b:
                    pt_2_p = (
                        v_lo_pt + ((w_probe - w_a) / (w_b - w_a)) * (v_md_pt - v_lo_pt)
                        if (w_b - w_a) > 1e-12
                        else v_md_pt
                    )
                else:
                    pt_2_p = (
                        v_md_pt + ((w_probe - w_b) / (w_c - w_b)) * (v_hi_pt - v_md_pt)
                        if (w_c - w_b) > 1e-12
                        else v_md_pt
                    )
                q_p = 0.5 * (pt_1_p + pt_2_p) + min(eps, 0.25 * (w_c - w_slice_floor)) * n_f
                qu_p = float(np.dot(q_p, e1_fb))
                qv_p = float(np.dot(q_p, e2_fb))
                qw_p = float(np.dot(q_p, u_slice))
                s_p = _slab_at_w(qw_p)
                if len(s_p) == 0 or not _is_enclosed_in_2d_section_contours(
                    qu_p,
                    qv_p,
                    qw_p,
                    s_p,
                    f0,
                    f1,
                    f2,
                    u_coords,
                    v_coords,
                    w_coords,
                    n_v_total,
                ):
                    return False, False
                verified_2d = True

        # 4. Critical mesh W-event interval midpoints strictly inside (max(w_a, w_slice_floor), w_c)
        #    so no lateral window of any height above the cervical rim can ever be straddled.
        f_w_span = float(w_c - w_a)
        if n_dot_slice > -1e-2 and ((comp_len <= 512 and f_w_span > 1e-5) or f_w_span > 0.45):
            w_lo_eff = max(w_a, w_slice_floor)
            if w_c - w_lo_eff > 1e-6:
                i_ev0 = int(np.searchsorted(w_events, w_lo_eff + 1e-6, side="right"))
                i_ev1 = int(np.searchsorted(w_events, w_c - 1e-6, side="left"))
                int_evs = w_events[i_ev0:i_ev1]
                if len(int_evs) > 31:
                    sel = np.linspace(0, len(int_evs) - 1, 15, dtype=np.int64)
                    int_evs = int_evs[np.unique(sel)]
                cuts = [w_lo_eff, *int_evs.tolist(), w_c]
                for ev_lo, ev_hi in zip(cuts[:-1], cuts[1:]):
                    gap_ev = ev_hi - ev_lo
                    if gap_ev <= 1e-7:
                        continue
                    w_mid = 0.5 * (ev_lo + ev_hi)
                    if w_mid <= w_slice_floor:
                        continue
                    t_ac = (w_mid - w_a) / (w_c - w_a)
                    pt_1 = v_lo_pt + t_ac * (v_hi_pt - v_lo_pt)
                    if w_mid <= w_b:
                        pt_2 = (
                            v_lo_pt + ((w_mid - w_a) / (w_b - w_a)) * (v_md_pt - v_lo_pt)
                            if (w_b - w_a) > 1e-12
                            else v_md_pt
                        )
                    else:
                        pt_2 = (
                            v_md_pt + ((w_mid - w_b) / (w_c - w_b)) * (v_hi_pt - v_md_pt)
                            if (w_c - w_b) > 1e-12
                            else v_md_pt
                        )
                    eps_loc = min(eps, 0.25 * gap_ev)
                    q_alt = 0.5 * (pt_1 + pt_2) + eps_loc * n_f
                    au_q = float(np.dot(q_alt, e1_fb))
                    av_q = float(np.dot(q_alt, e2_fb))
                    aw_q = float(np.dot(q_alt, u_slice))
                    if aw_q <= w_slice_floor:
                        continue
                    s_alt = _slab_at_w(aw_q)
                    if not _is_enclosed_in_2d_section_contours(
                        au_q,
                        av_q,
                        aw_q,
                        s_alt,
                        f0,
                        f1,
                        f2,
                        u_coords,
                        v_coords,
                        w_coords,
                        n_v_total,
                    ):
                        return False, False
                if len(int_evs) == 0 and f_w_span > 0.45:
                    for q_alt in (
                        0.80 * v_lo_pt + 0.10 * v_md_pt + 0.10 * v_hi_pt + eps * n_f,
                        0.10 * v_lo_pt + 0.10 * v_md_pt + 0.80 * v_hi_pt + eps * n_f,
                    ):
                        aw_q = float(np.dot(q_alt, u_slice))
                        if aw_q <= w_slice_floor:
                            continue
                        au_q = float(np.dot(q_alt, e1_fb))
                        av_q = float(np.dot(q_alt, e2_fb))
                        s_alt = _slab_at_w(aw_q)
                        if not _is_enclosed_in_2d_section_contours(
                            au_q,
                            av_q,
                            aw_q,
                            s_alt,
                            f0,
                            f1,
                            f2,
                            u_coords,
                            v_coords,
                            w_coords,
                            n_v_total,
                        ):
                            return False, False
        return True, verified_2d

    visited_wall = np.zeros(n_tris, dtype=bool)
    is_inner_face = np.zeros(n_tris, dtype=bool)

    for seed_fi in wall_ids.tolist():
        if not bool(in_wall[seed_fi]) or visited_wall[seed_fi]:
            continue
        comp: list[int] = [seed_fi]
        visited_wall[seed_fi] = True
        head = 0
        comp_has_bnd = False
        comp_has_non_cerv = False
        comp_w_max = -math.inf
        while head < len(comp):
            cur = comp[head]
            head += 1
            if float(w_max[cur]) > comp_w_max:
                comp_w_max = float(w_max[cur])
            if has_bnd_edge[cur]:
                comp_has_bnd = True
            if has_non_cerv_bnd[cur]:
                comp_has_non_cerv = True
            for nb in nc_adj.get(cur, ()):
                if not visited_wall[nb]:
                    visited_wall[nb] = True
                    comp.append(nb)

        # Must open strictly through cervical base (non-empty dC, zero non-cervical/occlusal boundary edges).
        if (not comp_has_bnd) or comp_has_non_cerv:
            continue

        comp_len = len(comp)
        comp_ok = True
        has_verified_2d = False
        for fi in comp:
            f_ok, f_2d = _is_face_locally_enclosed(fi, comp_len)
            if not f_ok:
                comp_ok = False
                break
            if f_2d:
                has_verified_2d = True
        if comp_ok and has_verified_2d:
            for fi in comp:
                is_inner_face[fi] = True

    outer_mask_w = ~is_inner_face[wall_ids]
    if bool(np.all(outer_mask_w)):
        return wall_ids, np.empty((0,), dtype=np.int64)
    if not bool(np.any(outer_mask_w)):
        return wall_ids, np.empty((0,), dtype=np.int64)
    return wall_ids[outer_mask_w], wall_ids[~outer_mask_w]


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

    crown_v, crown_f, is_closed, is_single_comp = _validate_channel_mesh(crown_mesh)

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
        cerv_cap_mask, cerv_normal = _cervical_entry_cap_and_normal(
            p, crown_f, unit_normals, u_occ, areas=areas, u_imp=u_imp
        )
        wall_mask = ~(occ_cap_mask | cerv_cap_mask)
        if not np.any(wall_mask):
            wall_mask = ~occ_cap_mask
            if not np.any(wall_mask):
                raise CrownAxisError("crown_mesh: no wall facets available for radial thickness QC")
        wall_ids = np.flatnonzero(wall_mask)

        outer_wall_ids, inner_wall_ids = _classify_inner_cavity_walls(
            wall_ids,
            p,
            crown_f,
            p0,
            p1,
            p2,
            centroids,
            unit_normals,
            u_occ,
            is_closed,
            occ_cap_mask=occ_cap_mask,
            cerv_cap_mask=cerv_cap_mask,
            cerv_normal=cerv_normal,
            u_imp=u_imp,
            is_single_component=is_single_comp,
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
            inner_accel = _MeshQueryAccel(p, inner_faces)

            outer_unique_v = np.unique(outer_faces)
            inner_unique_v = np.unique(inner_faces)
            outer_vset = set(outer_unique_v.tolist())
            inner_vset = set(inner_unique_v.tolist())
            shared_vset = outer_vset & inner_vset

            def _eval_wall_side(
                src_face_ids: np.ndarray,
                src_faces: np.ndarray,
                src_unique_v: np.ndarray,
                other_vset: set[int],
                dst_accel: _MeshQueryAccel,
            ) -> tuple[float, dict[int, float]]:
                non_shared_v = np.array([vi for vi in src_unique_v.tolist() if vi not in other_vset], dtype=np.int64)
                v_dists: dict[int, float] = {}
                min_d = math.inf
                if len(non_shared_v) > 0:
                    pts_v = p[non_shared_v]
                    fwd_v = (pts_v @ u_imp) >= -1e-9
                    if np.any(fwd_v):
                        fwd_ids = non_shared_v[fwd_v]
                        d_v, _ = dst_accel.closest_points(pts_v[fwd_v])
                        min_d = min(min_d, float(np.min(d_v)))
                        for vi, dv in zip(fwd_ids.tolist(), d_v.tolist()):
                            v_dists[vi] = dv
                    if len(non_shared_v) <= 512:
                        ns_face_mask = np.array(
                            [
                                (int(tri[0]) not in other_vset)
                                and (int(tri[1]) not in other_vset)
                                and (int(tri[2]) not in other_vset)
                                for tri in src_faces
                            ],
                            dtype=bool,
                        )
                        if np.any(ns_face_mask):
                            ns_f = src_faces[ns_face_mask]
                            extra_pts = np.vstack(
                                (
                                    centroids[src_face_ids[ns_face_mask]],
                                    0.5 * (p[ns_f[:, 0]] + p[ns_f[:, 1]]),
                                    0.5 * (p[ns_f[:, 1]] + p[ns_f[:, 2]]),
                                    0.5 * (p[ns_f[:, 2]] + p[ns_f[:, 0]]),
                                )
                            )
                            extra_pts = extra_pts[(extra_pts @ u_imp) >= -1e-9]
                            if len(extra_pts) > 0:
                                d_ex, _ = dst_accel.closest_points(extra_pts)
                                min_d = min(min_d, float(np.min(d_ex)))
                else:
                    c_pts = centroids[src_face_ids]
                    c_pts = c_pts[(c_pts @ u_imp) >= -1e-9]
                    if len(c_pts) > 0:
                        d_c, _ = dst_accel.closest_points(c_pts)
                        min_d = min(min_d, float(np.min(d_c)))
                return min_d, v_dists

            d_in_out, inner_v_dists = _eval_wall_side(
                inner_wall_ids, inner_faces, inner_unique_v, outer_vset, outer_accel
            )
            d_out_in, outer_v_dists = _eval_wall_side(
                outer_wall_ids, outer_faces, outer_unique_v, inner_vset, inner_accel
            )
            hollow_wall_mm = min(d_in_out, d_out_in)

            ub_edge = min(wall_from_channel, hollow_wall_mm) if math.isfinite(hollow_wall_mm) else wall_from_channel
            if math.isfinite(ub_edge) and ub_edge > 0.0:
                edge_clear_mm = _min_non_shared_edge_clearance(
                    p,
                    inner_faces,
                    outer_faces,
                    shared_vset,
                    u_imp,
                    inner_v_dists,
                    outer_v_dists,
                    outer_accel,
                    inner_accel,
                    ub_edge,
                )
                if math.isfinite(edge_clear_mm):
                    hollow_wall_mm = min(hollow_wall_mm, edge_clear_mm)

            if math.isfinite(hollow_wall_mm):
                min_wall_mm = _clean_zero(min(wall_from_channel, _clean_zero(hollow_wall_mm)))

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
