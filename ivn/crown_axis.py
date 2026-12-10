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
from dataclasses import dataclass
from typing import Any

import numpy as np

from .geom.grid import LabelMap

AXIS_RULES: tuple[str, ...] = ("max_var", "min_var", "nearest_to_reference")
SOURCE_TAG = "crown_pca"


class CrownAxisError(Exception):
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


__all__ = [
    "AXIS_RULES",
    "SOURCE_TAG",
    "CrownAxisConfig",
    "CrownAxisError",
    "CrownAxisResult",
    "estimate_crown_axis",
    "surface_pca",
]
