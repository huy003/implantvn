"""F06 — Form đánh giá chất lượng/hình thái xương định tính (WP-06 / A9-03).

Nguyên tắc an toàn lâm sàng:
- CBCT gray value không phải Hounsfield Unit (HU) chuẩn hóa.
- Cấm tuyệt đối xuất hoặc nhận mật độ xương định lượng (HU, Hounsfield, Misch D1–D4,
  Lekholm–Zarb type 1–4) như kết quả từ ảnh CBCT.
- Chỉ lưu 3 chỉ báo cố định (không thể ghi đè) cùng đánh giá định tính của bác sĩ.
- Fail closed: từ chối mọi trường lạ, mọi bypass HU/D1–D4, người đánh giá AI/agent,
  hoặc timestamp không phải ISO-8601 UTC hợp lệ.
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import MappingProxyType

import numpy as np

from ivn.frames import assert_rigid


class BoneQualityError(Exception):
    """Lỗi xác thực đánh giá chất lượng xương định tính (F06)."""


# Display only. Keep voxel readings outside the signed F06 assessment.
GRAY_VALUE_LABEL = "GV chưa hiệu chuẩn · UNVERIFIED / ESTIMATED · cần bác sĩ duyệt"
UNCALIBRATED_GV_UNIT = "GV chưa hiệu chuẩn (uncalibrated GV)"
CONCENTRIC_GV_LAYER_RATIOS: tuple[float, float, float] = (0.0, 0.6, 1.0)
CONCENTRIC_GV_LAYER_LABELS_VI: tuple[str, str, str] = (
    "Tâm trục (r = 0)",
    "Vòng giữa (r = 0.6·R)",
    "Vỏ ngoài (r = 1.0·R)",
)
_TRILINEAR_FOV_EPS = 1e-11


@dataclass(frozen=True)
class GrayProfile:
    depths_mm: tuple[float, ...]
    axis_gv: tuple[float, ...]
    ring_mean_gv: tuple[float, ...]
    ring_radius_mm: float


@dataclass(frozen=True)
class ConcentricGvProfile:
    """Profile GV chưa hiệu chuẩn tại 11 mức độ sâu trên 3 lớp đồng tâm quanh trụ (F06).

    Chỉ hiển thị tham khảo hình thái — KHÔNG hiệu chuẩn, KHÔNG suy diễn mật độ định lượng,
    và KHÔNG đưa vào bản đánh giá hình thái đã ký.
    """

    depths_mm: tuple[float, ...]
    axis_gv: tuple[float, ...]
    mid_ring_gv: tuple[float, ...]
    outer_ring_gv: tuple[float, ...]
    mid_radius_mm: float
    outer_radius_mm: float
    ring_samples: int = 4
    interpolation: str = "trilinear"
    unit_label: str = UNCALIBRATED_GV_UNIT
    disclaimer_label: str = GRAY_VALUE_LABEL
    calibrated: bool = False
    requires_doctor_confirmation: bool = True

    @property
    def layer_ratios(self) -> tuple[float, float, float]:
        return CONCENTRIC_GV_LAYER_RATIOS

    @property
    def layer_labels_vi(self) -> tuple[str, str, str]:
        return CONCENTRIC_GV_LAYER_LABELS_VI

    @property
    def gv_min(self) -> float:
        return float(min(self.axis_gv + self.mid_ring_gv + self.outer_ring_gv))

    @property
    def gv_max(self) -> float:
        return float(max(self.axis_gv + self.mid_ring_gv + self.outer_ring_gv))

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "depths_mm": list(self.depths_mm),
            "axis_gv": list(self.axis_gv),
            "mid_ring_gv": list(self.mid_ring_gv),
            "outer_ring_gv": list(self.outer_ring_gv),
            "mid_radius_mm": float(self.mid_radius_mm),
            "outer_radius_mm": float(self.outer_radius_mm),
            "layer_ratios": list(CONCENTRIC_GV_LAYER_RATIOS),
            "layer_labels_vi": list(CONCENTRIC_GV_LAYER_LABELS_VI),
            "ring_samples": int(self.ring_samples),
            "interpolation": self.interpolation,
            "unit_label": self.unit_label,
            "disclaimer_label": self.disclaimer_label,
            "calibrated": bool(self.calibrated),
            "requires_doctor_confirmation": bool(self.requires_doctor_confirmation),
        }
        reject_quantitative_density(payload)
        try:
            json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise BoneQualityError("Hồ sơ GV đồng tâm chứa giá trị không hữu hạn (NaN/Inf)") from exc
        return payload


def _scaled_mean(values: np.ndarray, *, axis: int = 0) -> np.ndarray:
    """Tính trung bình không tràn số bằng cách chia chuẩn ``max(|x|)`` trước khi cộng."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise BoneQualityError("Giá trị xám chứa NaN/Inf hoặc rỗng khi tính trung bình vòng")
    scale = np.max(np.abs(arr), axis=axis, keepdims=True)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    mean_scaled = np.clip(np.mean(arr / safe_scale, axis=axis), -1.0, 1.0)
    reduced = mean_scaled * np.squeeze(scale, axis=axis)
    if not np.isfinite(reduced).all():
        raise BoneQualityError("Kết quả trung bình vòng GV không hữu hạn")
    return reduced


def _validate_cbct_affine(affine_ijk_to_lps: object) -> np.ndarray:
    try:
        affine = np.asarray(affine_ijk_to_lps, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BoneQualityError("Ma trận affine CBCT không hợp lệ") from exc
    if affine.shape != (4, 4) or not np.isfinite(affine).all():
        raise BoneQualityError("Ma trận affine CBCT phải là 4×4 hữu hạn")
    if not np.allclose(affine[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9, rtol=0.0):
        raise BoneQualityError("Hàng cuối ma trận affine CBCT phải là [0, 0, 0, 1]")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0.0):
        raise BoneQualityError("Spacing CBCT phải hữu hạn và dương")
    orientation = affine.copy()
    orientation[:3, :3] /= spacing
    assert_rigid(orientation, name="cbct_affine_lps")
    return affine


def trilinear_sample_gv(
    volume_kji: np.ndarray,
    affine_ijk_to_lps: np.ndarray,
    points_lps: np.ndarray,
) -> np.ndarray:
    """Nội suy trilinear chính xác theo ``affine_ijk_to_lps`` trên ``volume_kji[k, j, i]`` (bất biến SE(3)).

    Fail closed: từ chối volume không hợp lệ, affine suy biến/phản chiếu, điểm ngoài FOV,
    hoặc bất kỳ góc voxel nào chứa ``NaN``/``Inf`` (không bao giờ trả giá trị mặc định ngoài FOV).
    """
    data = np.asarray(volume_kji)
    if data.ndim != 3 or data.size == 0 or data.dtype.kind not in "fiu":
        raise BoneQualityError("Cần volume CBCT 3D dạng số [k, j, i]")
    affine = _validate_cbct_affine(affine_ijk_to_lps)
    raw_pts = np.asarray(points_lps)
    if raw_pts.ndim < 1 or raw_pts.shape[-1] != 3 or raw_pts.size == 0 or raw_pts.dtype.kind not in "fiu":
        raise BoneQualityError("Tọa độ lấy mẫu phải là mảng số hữu hạn dạng (..., 3)")
    pts = np.asarray(raw_pts, dtype=np.float64)
    if not np.isfinite(pts).all():
        raise BoneQualityError("Tọa độ lấy mẫu chứa giá trị không hữu hạn")

    orig_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 3)
    ijk = np.linalg.solve(affine[:3, :3], (flat - affine[:3, 3]).T).T
    if not np.isfinite(ijk).all():
        raise BoneQualityError("Không đổi được tọa độ lấy mẫu sang chỉ số voxel")

    nk, nj, ni = data.shape
    hi_bound = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    if np.any(ijk < -_TRILINEAR_FOV_EPS) or np.any(ijk > hi_bound + _TRILINEAR_FOV_EPS):
        raise BoneQualityError("Có điểm lấy mẫu GV chưa hiệu chuẩn nằm ngoài phạm vi ảnh CBCT")

    ijk_c = np.clip(ijk, 0.0, hi_bound)
    ic, jc, kc = ijk_c[:, 0], ijk_c[:, 1], ijk_c[:, 2]
    i0 = np.floor(ic).astype(np.intp)
    j0 = np.floor(jc).astype(np.intp)
    k0 = np.floor(kc).astype(np.intp)
    i1 = np.minimum(i0 + 1, ni - 1)
    j1 = np.minimum(j0 + 1, nj - 1)
    k1 = np.minimum(k0 + 1, nk - 1)

    di = ic - i0
    dj = jc - j0
    dk = kc - k0
    omi = 1.0 - di
    omj = 1.0 - dj
    omk = 1.0 - dk

    corners = (
        data[k0, j0, i0].astype(np.float64, copy=False),
        data[k0, j0, i1].astype(np.float64, copy=False),
        data[k0, j1, i0].astype(np.float64, copy=False),
        data[k0, j1, i1].astype(np.float64, copy=False),
        data[k1, j0, i0].astype(np.float64, copy=False),
        data[k1, j0, i1].astype(np.float64, copy=False),
        data[k1, j1, i0].astype(np.float64, copy=False),
        data[k1, j1, i1].astype(np.float64, copy=False),
    )
    if any(not np.isfinite(corner).all() for corner in corners):
        raise BoneQualityError("Volume CBCT chứa giá trị không hữu hạn tại vùng lấy mẫu GV chưa hiệu chuẩn")

    c000, c001, c010, c011, c100, c101, c110, c111 = corners
    c_scale = np.maximum.reduce([np.abs(c) for c in corners])
    safe_c_scale = np.where(c_scale > 0.0, c_scale, 1.0)
    s000 = c000 / safe_c_scale
    s001 = c001 / safe_c_scale
    s010 = c010 / safe_c_scale
    s011 = c011 / safe_c_scale
    s100 = c100 / safe_c_scale
    s101 = c101 / safe_c_scale
    s110 = c110 / safe_c_scale
    s111 = c111 / safe_c_scale
    c00 = s000 * omi + s001 * di
    c01 = s010 * omi + s011 * di
    c10 = s100 * omi + s101 * di
    c11 = s110 * omi + s111 * di
    c0 = c00 * omj + c01 * dj
    c1 = c10 * omj + c11 * dj
    values = np.clip(c0 * omk + c1 * dk, -1.0, 1.0) * c_scale
    if not np.isfinite(values).all():
        raise BoneQualityError("Kết quả nội suy GV chưa hiệu chuẩn không hữu hạn")
    return values.reshape(orig_shape)


def _require_positive_implant_dimension(value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise BoneQualityError("Kích thước implant phải hữu hạn và dương")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BoneQualityError("Kích thước implant phải hữu hạn và dương") from exc
    if not math.isfinite(out) or out <= 0.0:
        raise BoneQualityError("Kích thước implant phải hữu hạn và dương")
    return out


def implant_concentric_gv_profile(
    volume_kji: np.ndarray,
    affine_ijk_to_lps: np.ndarray,
    implant_to_lps: np.ndarray,
    length_mm: float,
    diameter_mm: float,
    *,
    n_depths: int = 11,
    ring_samples: int = 4,
) -> ConcentricGvProfile:
    """Lấy mẫu GV chưa hiệu chuẩn tại 11 mức độ sâu trên 3 lớp đồng tâm quanh trụ (F06).

    3 lớp đồng tâm theo bán kính trụ ``R = diameter_mm / 2``:
    (1) tâm trục ``r = 0``, (2) vòng giữa ``r = 0.6 · R``, (3) vỏ ngoài ``r = 1.0 · R``.
    Dùng nội suy trilinear chính xác theo ``affine_ijk_to_lps`` (bất biến ``SE(3)``),
    fail closed khi thiếu dữ liệu, ``NaN``/``Inf`` hoặc bất kỳ điểm nào ngoài FOV.
    """
    try:
        frame = np.asarray(implant_to_lps, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BoneQualityError("Tọa độ implant phải là ma trận 4×4 hữu hạn") from exc
    if frame.shape != (4, 4) or not np.isfinite(frame).all():
        raise BoneQualityError("Tọa độ implant phải là ma trận 4×4 hữu hạn")
    assert_rigid(frame, name="implant_to_lps")
    length = _require_positive_implant_dimension(length_mm)
    diameter = _require_positive_implant_dimension(diameter_mm)
    if isinstance(n_depths, bool) or not isinstance(n_depths, (int, np.integer)) or int(n_depths) < 2:
        raise BoneQualityError("Số mức độ sâu phải là số nguyên >= 2")
    if isinstance(ring_samples, bool) or not isinstance(ring_samples, (int, np.integer)) or int(ring_samples) < 4:
        raise BoneQualityError("Số điểm trên mỗi vòng đồng tâm phải là số nguyên >= 4")

    n_dep = int(n_depths)
    n_ang = int(ring_samples)
    radius = diameter / 2.0
    r_mid = 0.6 * radius
    r_outer = 1.0 * radius

    depths = np.linspace(0.0, length, n_dep, dtype=np.float64)
    u, v, axis, origin = frame[:3].T
    if n_ang == 4:
        dirs = (u, v, -u, -v)
    else:
        angles = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False, dtype=np.float64)
        dirs = tuple(np.cos(a) * u + np.sin(a) * v for a in angles)

    starts = [origin]
    starts.extend(origin + r_mid * d for d in dirs)
    starts.extend(origin + r_outer * d for d in dirs)
    starts_arr = np.asarray(starts, dtype=np.float64)  # (1 + 2 * n_ang, 3)
    points = starts_arr[:, None, :] + depths[None, :, None] * axis[None, None, :]
    sampled = trilinear_sample_gv(volume_kji, affine_ijk_to_lps, points)

    axis_arr = sampled[0]
    if not np.isfinite(axis_arr).all():
        raise BoneQualityError("Giá trị xám dọc trục chứa NaN/Inf")
    mid_arr = _scaled_mean(sampled[1:1 + n_ang], axis=0)
    outer_arr = _scaled_mean(sampled[1 + n_ang:], axis=0)
    axis_gv = tuple(float(x) for x in axis_arr)
    mid_ring_gv = tuple(float(x) for x in mid_arr)
    outer_ring_gv = tuple(float(x) for x in outer_arr)
    return ConcentricGvProfile(
        depths_mm=tuple(float(d) for d in depths),
        axis_gv=axis_gv,
        mid_ring_gv=mid_ring_gv,
        outer_ring_gv=outer_ring_gv,
        mid_radius_mm=r_mid,
        outer_radius_mm=r_outer,
        ring_samples=n_ang,
        interpolation="trilinear",
        unit_label=UNCALIBRATED_GV_UNIT,
        disclaimer_label=GRAY_VALUE_LABEL,
        calibrated=False,
        requires_doctor_confirmation=True,
    )


def implant_gray_profile(
    implant_to_lps: np.ndarray, length_mm: float, diameter_mm: float,
    sample_column: Callable[[np.ndarray, np.ndarray, np.ndarray], Sequence[float]],
) -> GrayProfile:
    """Sample platform through apex at the 11 Step 5 depths in CBCT_LPS.

    Four perpendicular offsets at 60% of the radius (DenCT boneQuality.ts).
    Use the same voxel sampler on every ray. Never average a partial ring.
    """
    try:
        frame = np.asarray(implant_to_lps, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BoneQualityError("Tọa độ implant phải hữu hạn") from exc
    if not np.isfinite(frame).all():
        raise BoneQualityError("Tọa độ implant phải hữu hạn")
    assert_rigid(frame, name="implant_to_lps")
    length = _require_positive_implant_dimension(length_mm)
    diameter = _require_positive_implant_dimension(diameter_mm)
    depths = np.linspace(0.0, length, 11)
    u, v, axis, origin = frame[:3].T
    radius = 0.6 * diameter / 2.0
    starts = (origin, origin + radius * u, origin - radius * u, origin + radius * v, origin - radius * v)
    values = np.asarray([sample_column(p, axis, depths) for p in starts], dtype=float)
    if values.shape != (5, len(depths)) or not np.isfinite(values).all():
        raise BoneQualityError("Thiếu giá trị xám dọc trục hoặc quanh implant")
    ring_mean = _scaled_mean(values[1:], axis=0)
    return GrayProfile(
        tuple(float(d) for d in depths),
        tuple(float(x) for x in values[0]),
        tuple(float(x) for x in ring_mean),
        float(radius),
    )


FIXED_INDICATORS: Mapping[str, str] = MappingProxyType({
    "morphology_assessable": "hình thái đánh giá được",
    "quantitative_density_status": "mật độ định lượng chưa xác thực",
    "primary_stability_status": "độ ổn định không khẳng định từ ảnh",
})

FIXED_INDICATOR_CODES: Mapping[str, str] = MappingProxyType({
    "morphology_assessable": "assessable",
    "quantitative_density_status": "unvalidated",
    "primary_stability_status": "not_asserted_from_imaging",
})

CORTICAL_OPTIONS: tuple[str, ...] = (
    "thick",
    "moderate",
    "thin",
    "not_assessable",
)

TRABECULAR_OPTIONS: tuple[str, ...] = (
    "dense_visual",
    "moderate_visual",
    "sparse_visual",
    "not_assessable",
)

DEFECT_OPTIONS: tuple[str, ...] = (
    "none_observed",
    "buccal_concavity",
    "crestal_narrowing",
    "fenestration_suspected",
    "dehiscence_suspected",
    "other_qualitative",
)

_REQUIRED_FIELDS = frozenset({
    "cortical",
    "trabecular",
    "defect",
    "notes",
    "assessor",
    "assessed_at",
})
_ALLOWED_FIELDS = _REQUIRED_FIELDS | frozenset({"indicators"})

# Ranh giới chữ cái Unicode (loại chữ số và '_'): tránh khớp nhầm tiếng Việt
# (vd: "chủ", "hướng", "thử", "dự", "như", "đủ", "thủ", "dùng", "phẫu thuật"),
# nhưng vẫn bắt được "HU", "650 HU", "800HU", "hu_mean", "mean_hu", "hu=400".
_NOT_LETTER_BEFORE = r"(?<![^\W\d_])"
_NOT_ALNUM_BEFORE = r"(?<![^\W_])"
_NOT_LETTER_AFTER = r"(?![^\W\d_])"
_NOT_ALNUM_AFTER = r"(?![^\W\d_0-9])"

# Bảng ánh xạ homoglyph Cyrillic/Greek/Armenian/IPA/Latin-mở-rộng về ASCII (đồng bộ với _VENDOR_CONFUSABLE_BASE)
_CONFUSABLE_MAP = str.maketrans({
    # Extended Latin & Turkish (giữ thường '\u0111' cho xử lý riêng tránh nhầm đơn vị tiền 'đ', nhưng ánh xạ '\u0110' -> 'D')
    "\u0110": "D", "\u0126": "H", "\u0127": "h",
    "\u0130": "I", "\u0131": "i", "\u0141": "L", "\u0142": "l",
    "\u00d8": "O", "\u00f8": "o", "\u017f": "s",
    "\u0189": "D", "\u018a": "D", "\u018b": "D", "\u018c": "d",
    "\u0193": "G", "\u0194": "G", "\u01e4": "G", "\u01e5": "g", "\u01e6": "G", "\u01e7": "g",
    "\u01b2": "V", "\u0244": "U", "\u0245": "V", "\u0256": "d", "\u0257": "d",
    "\u0263": "g", "\u0266": "h", "\u0289": "u", "\u028a": "u",
    "\u021e": "H", "\u021f": "h", "\u2c67": "H", "\u2c68": "h",
    "\u2c71": "v", "\u2c74": "v",
    "\ua726": "H", "\ua727": "h", "\ua75e": "V", "\ua75f": "v",
    "\ua779": "D", "\ua77a": "d", "\ua77e": "G", "\ua77f": "g",
    "\ua7a0": "G", "\ua7a1": "g", "\ua7aa": "H", "\ua7ac": "G", "\ua7ae": "I",
    "\ua7f5": "H", "\ua7f6": "h", "\ua7f8": "H",
    # Cyrillic uppercase
    "\u0401": "E", "\u0405": "S", "\u0406": "I", "\u0407": "I", "\u0408": "J",
    "\u0410": "A", "\u0412": "B", "\u0413": "G", "\u0421": "C", "\u0415": "E",
    "\u041d": "H", "\u04ba": "H", "\u04a2": "H", "\u04a4": "H", "\u04c7": "H", "\u04c9": "H", "\u0528": "H",
    "\u0419": "I", "\u041a": "K", "\u049a": "K",
    "\u041c": "M", "\u041e": "O", "\u0420": "P",
    "\u0422": "T", "\u0423": "Y", "\u04ae": "Y", "\u0425": "X",
    "\u0474": "V", "\u0476": "V", "\u04c0": "I",
    "\u0490": "G", "\u0492": "G", "\u0500": "D", "\u0502": "D", "\u050c": "G",
    # Cyrillic lowercase
    "\u0430": "a", "\u0432": "b", "\u0433": "g", "\u0441": "c", "\u0435": "e", "\u0451": "e", "\u0454": "e",
    "\u043d": "h", "\u04bb": "h", "\u04a3": "h", "\u04c8": "h", "\u04ca": "h", "\u0527": "h", "\u0529": "h",
    "\u0456": "i", "\u0457": "i", "\u0439": "i",
    "\u043a": "k", "\u049b": "k", "\u043c": "m", "\u043e": "o", "\u0440": "p",
    "\u0455": "s", "\u0442": "t", "\u0443": "y", "\u04af": "y", "\u0445": "x",
    "\u0475": "v", "\u0477": "v", "\u0458": "j", "\u04cf": "l",
    "\u0491": "g", "\u0493": "g", "\u0501": "d", "\u0503": "d", "\u050d": "g", "\u051b": "q", "\u051d": "w",
    # Greek uppercase
    "\u0391": "A", "\u0392": "B", "\u0393": "G", "\u0394": "D", "\u0395": "E", "\u0396": "Z",
    "\u0397": "H", "\u0399": "I", "\u039a": "K", "\u039c": "M",
    "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T",
    "\u03a5": "U", "\u03a7": "X", "\u03f9": "C",
    # Greek lowercase
    "\u03b1": "a", "\u03b2": "b", "\u03b3": "g", "\u03b4": "d", "\u03b5": "e", "\u03b7": "n",
    "\u03b9": "i", "\u03ba": "k", "\u03bc": "m", "\u03bd": "v", "\u03bf": "o",
    "\u03c1": "p", "\u03c2": "s", "\u03c3": "s", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
    "\u03f2": "c", "\u03f3": "j",
    # Armenian uppercase & lowercase lookalikes
    "\u0533": "G", "\u0534": "D", "\u0540": "H", "\u054d": "U", "\u054e": "V", "\u0555": "O",
    "\u0561": "a", "\u0563": "g", "\u0564": "d", "\u0570": "h", "\u0575": "j", "\u0578": "n",
    "\u057d": "u", "\u057e": "v", "\u0585": "o",
    # IPA / Latin-extended & phonetic small-caps lookalikes (never touches standard Latin / Vietnamese vowels)
    "\u0261": "g", "\u0260": "g", "\u026a": "I",
    "\u0280": "R", "\u0299": "B", "\u029c": "H", "\u0251": "a",
    "\u025b": "e", "\u027e": "r", "\u028b": "v", "\u028c": "v",
    "\u0262": "G", "\u0274": "N", "\u029f": "L",
    "\u1d00": "A", "\u1d04": "C", "\u1d05": "D", "\u1d07": "E",
    "\u1d0b": "K", "\u1d0d": "M", "\u1d0f": "O", "\u1d18": "P",
    "\u1d1b": "T", "\u1d1c": "U", "\u1d20": "V", "\u1d22": "Z",
    "\ua731": "S",
})

# Chuẩn hóa mọi biến thể gạch ngang Unicode (U+2010..U+2015, U+2212, v.v.) và dấu chấm giữa về ASCII
_DASH_AND_SEP_MAP = str.maketrans({
    **{chr(cp): "-" for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)},
    "\u00b7": ".",
    "\u0387": ".",
    "\u2022": ".",
    "\u2024": ".",
    "\u2027": ".",
    "\u2218": ".",
    "\u2219": ".",
    "\u22c5": ".",
    "\u2981": ".",
    "\u2e31": ".",
    "\u30fb": ".",
    "\ufe52": ".",
})

# Mọi ký tự phi chữ-số (gồm khoảng trắng, dấu câu, ngoặc nhọn/nhọn, dấu nháy, toán tử '×', gạch dưới...)
# làm ký tự phân tách tiềm ẩn giữa H..U, G..V, D..1-5 (không giới hạn {0,3}).
_F06_SEP = r"[\W_]"
_F06_TECH_PREFIX = (
    r"(?:cbct|ct|bone|roi|voxel|cortical|trabecular|implant|axis|ring|peri"
    r"|raw|mean|min|max|avg|average|std|med|median|val|values?|units?"
    r"|scores?|levels?|scale|index|idx|cal|calibrated|map|density|est)"
)
_F06_TECH_SUFFIX = (
    r"(?:cbct|ct|bone|roi|voxel|cortical|trabecular|implant|axis|ring|peri"
    r"|raw|mean|min|max|avg|average|std|med|median|val|values?|units?"
    r"|scores?|levels?|scale|index|idx|cal|calibrated|map|density|est|s)"
)
_F06_D_PREFIX = r"(?:bone|type|class|grade|misch|density|quality|cbct|cortical|trabecular|xuong|loai)"

_F06_STRIP_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_F06_STRIPPED_UNAMBIGUOUS_RE = re.compile(r"(?:hounsfield|misch|lekholm|zarb)")

_QUANTITATIVE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HU", re.compile(rf"{_NOT_LETTER_BEFORE}h{_F06_SEP}{{0,12}}u\.?{_NOT_LETTER_AFTER}", re.IGNORECASE)),
    ("HU/GV suffixed", re.compile(rf"{_NOT_LETTER_BEFORE}(?:hu|gv){_F06_TECH_SUFFIX}{_NOT_LETTER_AFTER}", re.IGNORECASE)),
    ("HU/GV prefixed", re.compile(rf"{_NOT_LETTER_BEFORE}{_F06_TECH_PREFIX}(?:hu|gv){_NOT_LETTER_AFTER}", re.IGNORECASE)),
    ("HU/GV upper+suffix", re.compile(r"(?<![A-Za-z])(?:HU|GV)[a-z][A-Za-z0-9_]*")),
    ("HU/GV (camelCase)", re.compile(r"(?<=[a-z])(?:HU|GV)")),
    ("Hu/Gv (camelCase)", re.compile(rf"(?<=[a-z])(?:Hu|Gv){_NOT_LETTER_AFTER}(?![a-z])")),
    ("hu/gv (camelCase)", re.compile(rf"{_NOT_LETTER_BEFORE}(?:hu|gv)(?=[A-Z0-9])")),
    ("Hounsfield", re.compile(r"hounsfield", re.IGNORECASE)),
    (
        "D1-D5",
        re.compile(
            rf"{_NOT_ALNUM_BEFORE}(?:d|(?<!\d\s)(?<!\d)\u0111){_F06_SEP}{{0,12}}[1-5]{_NOT_ALNUM_AFTER}",
            re.IGNORECASE,
        ),
    ),
    (
        "D1-D5 (compound)",
        re.compile(
            rf"{_NOT_LETTER_BEFORE}{_F06_D_PREFIX}d{_F06_SEP}{{0,12}}[1-5]{_NOT_ALNUM_AFTER}",
            re.IGNORECASE,
        ),
    ),
    ("D1-D5 (camelCase)", re.compile(rf"(?<=[a-z])D{_F06_SEP}{{0,12}}[1-5]{_NOT_ALNUM_AFTER}")),
    ("Misch", re.compile(rf"{_NOT_LETTER_BEFORE}misch{_NOT_LETTER_AFTER}", re.IGNORECASE)),
    ("Lekholm-Zarb", re.compile(rf"{_NOT_LETTER_BEFORE}(?:lekholm|zarb){_NOT_LETTER_AFTER}", re.IGNORECASE)),
    ("Q&B", re.compile(rf"{_NOT_LETTER_BEFORE}q\s*&\s*b{_NOT_LETTER_AFTER}", re.IGNORECASE)),
    ("BMD", re.compile(rf"{_NOT_LETTER_BEFORE}(?:bmd|bone[\s_-]+mineral[\s_-]+density){_NOT_LETTER_AFTER}", re.IGNORECASE)),
    (
        "bone/density class/type 1-5",
        re.compile(
            rf"{_NOT_LETTER_BEFORE}(?:bone|density|quality|misch|lekholm|zarb)[_\s-]+(?:class|type|grade)[_\s-]*(?:[1-5]|i{{1,3}}|iv|v){_NOT_ALNUM_AFTER}",
            re.IGNORECASE,
        ),
    ),
    (
        "xương loại 1-5",
        re.compile(
            rf"{_NOT_LETTER_BEFORE}(?:xương[_\s-]+loại|loại[_\s-]+xương)[_\s-]*(?:[1-5]|i{{1,3}}|iv|v){_NOT_ALNUM_AFTER}",
            re.IGNORECASE,
        ),
    ),
    (
        "gray/grey value",
        re.compile(
            rf"{_NOT_LETTER_BEFORE}(?:"
            r"gr[ae]y[\s_-]*_[\s_-]*values?"
            r"|(?:mean[_\s-]+)?gr[ae]y\s*[:=~]\s*[-+]?\d"
            rf"|\d+(?:[.,]\d+)?[\s_-]*g{_F06_SEP}{{0,12}}v"
            rf"|g{_F06_SEP}{{0,12}}v[\s_-]*(?:[:=~]\s*)?[-+]?\d+"
            rf"|g{_F06_SEP}{{1,12}}v"
            rf"){_NOT_LETTER_AFTER}",
            re.IGNORECASE,
        ),
    ),
    (
        "quantitative density value",
        re.compile(
            rf"{_NOT_LETTER_BEFORE}(?:(?:bone|cbct|ct|voxel|quantitative|mean)[_\s-]+)*(?:radio[_\s-]*)?density(?:\s*[:=~]\s*|\s+)[-+]?\d+(?:[.,]\d+)?",
            re.IGNORECASE,
        ),
    ),
)

_QUANTITATIVE_FOLDED_VI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "xương loại 1-5 (folded)",
        re.compile(
            r"(?<![a-z0-9])(?:xuong[_\s-]+loai|loai[_\s-]+xuong)[_\s-]*(?:[1-5]|i{1,3}|iv|v)(?![a-z0-9])",
            re.IGNORECASE,
        ),
    ),
)

_F06_CLAUSE_SPLIT_RE = re.compile(r"(?<!\d)\.(?!\d)|[;!?\n]+")
_F06_CAL_SUBCLAUSE_SPLIT_RE = re.compile(
    r"[,()\[\]{}]|--|[ \t]+-[ \t]+|\b(?:nhung|tuy[\s_-]+nhien|tuy[\s_-]+vay|song|ngoai[\s_-]+tru|tru[\s_-]+khi"
    r"|but|however|(?<!not )(?<!never )(?<!n't )yet|except|unless|instead|whereas|while|although|though)\b",
    re.IGNORECASE,
)
_F06_VI_DENSITY_HEAD = (
    r"(?:mat[\s_-]+do|do[\s_-]+xam|gia[\s_-]+tri[\s_-]+xam|muc[\s_-]+xam"
    r"|t[yi][\s_-]+trong(?:[\s_-]+xuong)?|do[\s_-]+can[\s_-]+quang(?:[\s_-]+xuong)?|gv)"
)
_F06_EN_DENSITY_HEAD = (
    r"(?:(?:(?:bone|cbct|ct|voxel|cortical|trabecular|mean|quantitative)[\s_-]+)*(?:radio[\s_-]*)?density"
    r"|radiodensity"
    r"|ct[\s_-]+(?:numbers?|values?)"
    r"|(?:bone|cbct|ct|voxel|x[\s_-]*ray)[\s_-]+attenuation"
    r"|gr[ae]y[\s_-]*(?:levels?|scales?|values?|intensit(?:y|ies)))"
)
_F06_VI_CALIBRATED_FWD_RE = re.compile(
    r"(?<![a-z0-9])"
    + _F06_VI_DENSITY_HEAD
    + r"(?:[\s_-]+[a-z0-9]+){0,6}[\s_-]+(?P<cal>(?:da[\s_-]+(?:duoc[\s_-]+)?)?hieu[\s_-]+chuan)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_VI_CALIBRATED_REV_RE = re.compile(
    r"(?<![a-z0-9])(?P<cal>(?:da[\s_-]+(?:duoc[\s_-]+)?|duoc[\s_-]+)?hieu[\s_-]+chuan)"
    r"(?:[\s_-]+[a-z0-9]+){0,6}[\s_-]+"
    + _F06_VI_DENSITY_HEAD
    + r"(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_VI_LOCAL_NEG_BEFORE_CAL_RE = re.compile(
    r"(?<![a-z0-9])(?:chua|khong|chang|phi)(?:[\s_-]+(?:duoc|he|tung|bao[\s_-]+gio|co|the)){0,2}[\s_-]+$",
    re.IGNORECASE,
)
_F06_VI_DOUBLE_NEG_BEFORE_CAL_RE = re.compile(
    r"(?<![a-z0-9])(?:khong|chang|chua)[\s_-]+(?:phai|the|he|bao[\s_-]+gio|tung)(?:[\s_-]+duoc)?[\s_-]+(?:chua|khong)[\s_-]+$",
    re.IGNORECASE,
)
_F06_VI_LOCAL_NEG_BEFORE_DA_CAL_RE = re.compile(
    r"(?<![a-z0-9])(?:khong[\s_-]+phai|chua[\s_-]+tung|khong[\s_-]+he)[\s_-]+$",
    re.IGNORECASE,
)
_F06_EN_CALIBRATED_FWD_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    + _F06_EN_DENSITY_HEAD
    + r"|gv)(?:[\s_-]+[a-z0-9]+){0,5}[\s_-]+(?P<cal>calibrated)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_CALIBRATED_REV_RE = re.compile(
    r"(?<![a-z0-9])(?P<cal>calibrated)(?:[\s_-]+[a-z0-9]+){0,4}[\s_-]+(?:"
    + _F06_EN_DENSITY_HEAD
    + r"|gv)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_LOCAL_NEG_BEFORE_CAL_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:not|never|no|non|without|neither|nor|cannot)"
    r"|(?:is|are|was|were|has|have|had|can|could|must|should|would|will|does|do|did)n't"
    r"|won't"
    r")(?:[\s_-]+(?:yet|ever|been|be|being|fully|properly|clinically|phantom|any)){0,3}[\s_-]+$",
    re.IGNORECASE,
)
_F06_EN_ANY_CALIBRATED_RE = re.compile(
    r"(?<![a-z0-9])(?P<cal>calibrat(?:ed|es|ing|e))(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_AFFIRM_CALIBRATION_FWD_RE = re.compile(
    r"(?<![a-z0-9])(?P<cal>calibration)(?:"
    r"(?:[\s_-]+(?!calibrat)[a-z0-9']+){0,7}[\s_-]+"
    r"(?:verified|applied|performed|confirmed|completed|done|validated|established"
    r"|active|enabled|available|present|valid|passed|ok|achieved|obtained|used|calibrated)"
    r"|\s*[:=~]\s*(?:yes|true|ok|1|on|done|verified|applied|performed|confirmed|valid|active)"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_CALIBRATION_NOUN_RE = re.compile(
    r"(?<![a-z0-9])(?P<cal>calibration)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_CALIBRATION_SHORTHAND_RE = re.compile(
    r"^\s*[:=~]\s*(?:yes|true|ok|1|on|done|verified|applied|performed|confirmed|valid|active)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_AFFIRM_PRED_RE = re.compile(
    r"(?<![a-z0-9])(?:verified|applied|performed|confirmed|completed|done|validated|established"
    r"|active|activated|enabled|available|present|valid|passed|ok|achieved|obtained|used|finished|calibrated)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_NO_ERROR_MODIFIER_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:with[\s_-]+)?(?:no|zero|without)(?:[\s_-]+(?:a(?:[\s_-]+single)?|an|any|single|further|detected|measurable|significant|apparent|known|major|minor|clinical|registration|systematic|residual|reported|recorded|observable))?"
    r"[\s_-]+(?:errors?(?![\s_-]+budget\b)|faults?|failures?|fail|issues?|problems?|warnings?|deviations?|artifacts?|artefacts?|bias(?:es)?|drifts?|defects?|glitches?|incidents?|difficult(?:y|ies)|exceptions?)"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_VI_NO_ERROR_MODIFIER_RE = re.compile(
    r"(?<![a-z0-9])(?:khong|chua)[\s_-]+(?:co[\s_-]+)?(?:bat[\s_-]+ky[\s_-]+)?(?:loi|sai[\s_-]+sot|sai[\s_-]+lech|su[\s_-]+co|van[\s_-]+de|canh[\s_-]+bao)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_TEMPORAL_PIVOT_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"until|till"
    r"|and(?:[\s_-]+(?:then|later|subsequently|independently|still|already|now|here|properly|successfully|fully|clinically)){0,2}"
    r"[\s_-]+(?:is|are|was|were|has|have|had)"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_VI_TEMPORAL_PIVOT_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:cho[\s_-]+)?(?:toi|den)[\s_-]+khi"
    r"|va(?:[\s_-]+(?:sau[\s_-]+do|tiep[\s_-]+theo|doc[\s_-]+lap))?[\s_-]+(?:da(?:[\s_-]+duoc)?|duoc)"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_VI_AFFIRM_PRED_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"hieu[\s_-]+chuan|chuan[\s_-]+hoa"
    r"|xac[\s_-]+minh|xac[\s_-]+nhan|ap[\s_-]+dung|hoan[\s_-]+tat|hoan[\s_-]+thanh"
    r"|thuc[\s_-]+hien|kich[\s_-]+hoat|kiem[\s_-]+chung|kiem[\s_-]+dinh|hieu[\s_-]+luc"
    r"|su[\s_-]+dung|dat[\s_-]+chuan"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_VI_NEG_WORD_INSIDE_RE = re.compile(
    r"(?<![a-z0-9])(?:khong|chua|chang|phi)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_NON_CAL_SUBJECT_RE = re.compile(
    r"(?<![a-z0-9])(?:plan|implant|guide|surgery|prosthesis|crown|canal|sinus|root)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_VI_NON_CAL_SUBJECT_RE = re.compile(
    r"(?<![a-z0-9])(?:ke[\s_-]+hoach|tru|mang|phau[\s_-]+thuat|ong[\s_-]+than[\s_-]+kinh|day[\s_-]+xoang|chan[\s_-]+rang)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_CAL_WORD_SPAN_RE = re.compile(
    r"^(?:[\s_-]+(?!calibrat)[a-z0-9']+)*[\s_-]+$",
    re.IGNORECASE,
)
# "until verified" starts a new predicate even without a repeated auxiliary.
# Plain "and"/"or" can still share the negation in "not performed or verified".
_F06_EN_NEW_PREDICATE_RE = re.compile(
    r"(?<![a-z0-9])(?:until|till|and(?:[\s_-]+(?:then|later|subsequently|independently|still|already|now|here|properly|successfully|fully|clinically)){0,2}"
    r"[\s_-]+(?:is|are|was|were|has|have|had))(?P<after>(?:[\s_-]+(?!calibrat)[a-z0-9']+){0,4}[\s_-]*)$",
    re.IGNORECASE,
)
_F06_EN_AFFIRM_CALIBRATION_REV_RE = re.compile(
    r"(?<![a-z0-9])(?P<cal>(?:verified|applied|performed|confirmed|completed|validated|established"
    r"|uses?|using|used|with|has|have|had|under|via|through|after)"
    r"(?:[\s_-]+(?!calibrat)[a-z0-9']+){0,4}[\s_-]+calibration)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_LOCAL_NEG_BEFORE_CALIBRATION_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"(?:not|never|no|non|without|neither|nor|cannot|lack(?:s|ed|ing)?|absent|missing)"
    r"|(?:is|are|was|were|has|have|had|can|could|must|should|would|will|does|do|did)n't"
    r"|won't"
    r")(?:[\s_-]+(?:any|a|the|phantom|clinical|clinically|valid|verified|proper|properly|full|fully|been|be|being)){0,3}[\s_-]+$",
    re.IGNORECASE,
)
_F06_EN_NEG_WORD_INSIDE_RE = re.compile(
    r"(?<![a-z0-9])(?:"
    r"no|not|never|non|without|neither|nor|zero|none|absent|missing|lack(?:s|ed|ing)?|cannot"
    r"|unverified|invalid|inactive|disabled|unvalidated|unavailable|failed|unapplied"
    r"|(?:is|are|was|were|has|have|had|can|could|must|should|would|will|does|do|did)n't"
    r"|won't"
    r")(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_VI_ANY_CALIBRATED_RE = re.compile(
    r"(?<![a-z0-9])(?P<cal>(?:da[\s_-]+(?:duoc[\s_-]+)?|duoc[\s_-]+)?(?:hieu[\s_-]+chuan|chuan[\s_-]+hoa))(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_CONTRASTIVE_PIVOT_RE = re.compile(
    r"(?<![a-z0-9])(?:but|however|though|although|whereas|except|tuy[\s_-]+nhien|tuy[\s_-]+vay|ngoai[\s_-]+tru)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_YET_TOKEN_RE = re.compile(r"(?<![a-z0-9])yet(?![a-z0-9])", re.IGNORECASE)
_F06_NEG_BEFORE_YET_RE = re.compile(
    r"(?<![a-z0-9])(?:not|never|(?:is|are|was|were|has|have|had|does|do|did)n't)[\s_-]+$",
    re.IGNORECASE,
)
_F06_VI_CONTRASTIVE_PIVOT_RE = re.compile(
    r"(?<![a-zà-ỹ0-9])(?:nhưng|nhung|song(?![\s_-]+(?:song|hàm|ham)\b))(?![a-zà-ỹ0-9])",
    re.IGNORECASE,
)
_F06_ANY_CAL_TERM_RE = re.compile(
    r"(?<![a-z0-9])(?:calibrat(?:ed|es|ing|e|ion)|uncalibrated|non[\s_-]+calibrated|hieu[\s_-]+chuan|chuan[\s_-]+hoa)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_GRAY_VALUE_PHRASE_RE = re.compile(
    r"(?<![a-z0-9])gr[ae]y[\s-]+values?(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_UNCALIBRATED_BEFORE_GRAY_RE = re.compile(
    r"(?<![a-z0-9])(?:uncalibrated|non[\s-]+calibrated)(?:[\s-]+[a-z0-9]+){0,3}[\s-]+$",
    re.IGNORECASE,
)
_F06_EN_UNCALIBRATED_AFTER_GRAY_RE = re.compile(
    r"^(?:[\s-]+[a-z0-9]+){0,4}[\s-]+(?:uncalibrated|non[\s-]+calibrated)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_NEG_CAL_AFTER_GRAY_RE = re.compile(
    r"^(?:[\s-]+[a-z0-9]+){0,5}[\s-]+(?P<cal>calibrated)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_EN_DOUBLE_NEG_BEFORE_RE = re.compile(
    r"(?<![a-z0-9])(?:not|never|no[\s_-]+longer|cannot|can't|isn't|aren't|wasn't|weren't)"
    r"(?:[\s_-]+(?:be|been|being|yet|ever)){0,2}[\s_-]+(?:not|never)[\s_-]+$",
    re.IGNORECASE,
)
_F06_QUANT_HEAD_FOLDED_RE = re.compile(
    r"(?<![a-z0-9])(?:" + _F06_VI_DENSITY_HEAD + r"|" + _F06_EN_DENSITY_HEAD + r")(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_NUM_TOKEN_RE = re.compile(
    r"(?<![a-z0-9])[-+]?(?:\d{1,3}(?:[.\s]\d{3})+(?![.,]\d)|\d+(?:[.,]\d+)?)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_NON_DENSITY_AFTER_NUM_RE = re.compile(
    r"^\s*(?:mm[23]?|cm[23]?|deg|°|vnd|d(?![a-z0-9])|%)(?![a-z0-9])",
    re.IGNORECASE,
)
_F06_TOOTH_PREFIX_BEFORE_NUM_RE = re.compile(
    r"(?<![a-z0-9])(?:rang(?:\s+so)?|tooth|fdi|phuong\s+an|lua\s+chon|buoc|phan|muc|option|step|section)\s*[:=#]?\s*$",
    re.IGNORECASE,
)
_F06_AFTER_NUM_TO_HEAD_RE = re.compile(
    r"^(?:\s*[:=~-]\s*|\s+)"
    r"(?:(?:la|is|was|are|equals?|bang|cho|cua|doi|ung|voi|theo|don[\s_-]+vi|gia[\s_-]+tri|muc|chi[\s_-]+so"
    r"|units?|values?|levels?|scores?|of|for|in)\s+){0,4}"
    r"(?:" + _F06_VI_DENSITY_HEAD + r"|" + _F06_EN_DENSITY_HEAD + r")(?![a-z0-9])",
    re.IGNORECASE,
)

_FORBIDDEN_KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("gray/grey key", re.compile(rf"{_NOT_LETTER_BEFORE}gr[ae]y{_NOT_LETTER_AFTER}|gr[ae]y[_\s-]*value", re.IGNORECASE)),
    ("density key", re.compile(r"density", re.IGNORECASE)),
    ("ct number/value key", re.compile(r"(?<![a-z])ct[_\s-]*(?:number|value)s?(?![a-z])", re.IGNORECASE)),
    ("bone attenuation key", re.compile(r"(?:bone|cbct|ct|voxel|x[_\s-]*ray)[_\s-]*attenuation", re.IGNORECASE)),
)

_AI_ASSESSOR_TOKENS = re.compile(
    rf"{_NOT_LETTER_BEFORE}(?:ai|agent|llm|gemini|claude|auto|bot|gpt|chatgpt|openai|anthropic|copilot|system){_NOT_LETTER_AFTER}",
    re.IGNORECASE,
)

_ISO_UTC_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]00:00)$"
)


def _normalize_text(text: str) -> str:
    """Loại ký tự ẩn (Cf), phân rã NFD + bỏ dấu tổ hợp TRƯỚC NFKC, ánh xạ homoglyph/gạch ngang/chấm giữa, rồi NFKC + bỏ dấu & Lm.

    Quy trình ``NFD -> strip Mn/Mc/Me -> map -> NFKC -> map -> NFD -> strip Mn/Mc/Me/Lm`` chặn trọn vẹn các dấu tổ hợp
    tự gom thành chữ dựng sẵn (``H\\u0302U``, ``HU\\u0304``, ``G\\u0307V``, ``D\\u03072``) và ký tự bổ trợ ``Lm``
    (``H\\u02bcU``, ``H\\u02c6U``) mà vẫn giữ nguyên các ký tự bổ trợ phân rã được qua NFKC (``H\\u1d58`` -> ``Hu``)
    và không khớp nhầm tiếng Việt (``chủ``, ``hướng``, ``thử``, ``như``, ``đủ``, ``3D 1``, ``ID1``).
    """
    no_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    nfd1 = unicodedata.normalize("NFD", no_cf)
    stripped1 = "".join(ch for ch in nfd1 if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))
    mapped1 = stripped1.translate(_CONFUSABLE_MAP).translate(_DASH_AND_SEP_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped1).translate(_CONFUSABLE_MAP).translate(_DASH_AND_SEP_MAP)
    nfd2 = unicodedata.normalize("NFD", nfkc)
    return "".join(ch for ch in nfd2 if unicodedata.category(ch) not in ("Mn", "Mc", "Me", "Lm"))


def _normalize_assessor_text(text: str) -> str:
    """Chuẩn hóa tên người đánh giá để chặn 'a\\u200bi'/'\\u0430i' mà vẫn giữ nguyên tên bác sĩ tiếng Việt như 'BS. Ái'."""
    no_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    mapped = no_cf.translate(_CONFUSABLE_MAP).translate(_DASH_AND_SEP_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped).translate(_CONFUSABLE_MAP).translate(_DASH_AND_SEP_MAP)
    return "".join(ch for ch in nfkc if unicodedata.category(ch) not in ("Mn", "Mc", "Me"))


def _fold_ascii_for_f06(norm: str) -> str:
    nfd = unicodedata.normalize("NFD", norm)
    no_marks = "".join(ch for ch in nfd if unicodedata.category(ch) not in ("Mn", "Mc", "Me", "Lm"))
    return no_marks.replace("\u0111", "d").replace("\u0110", "D")


def _normalize_preserve_vi_tones(text: str) -> str:
    """Chuẩn hóa confusable/Cf/Lm/NFKC nhưng giữ thanh điệu tiếng Việt để phân biệt ``nhưng`` vs ``những`` và ``song`` vs ``sống``."""
    no_cf = "".join(ch for ch in text if unicodedata.category(ch) not in ("Cf", "Lm"))
    mapped = no_cf.translate(_CONFUSABLE_MAP).translate(_DASH_AND_SEP_MAP)
    nfkc = unicodedata.normalize("NFKC", mapped).translate(_CONFUSABLE_MAP).translate(_DASH_AND_SEP_MAP)
    return unicodedata.normalize("NFC", nfkc).lower()


def _has_contrastive_pivot(raw_text: str, folded: str) -> bool:
    """Phát hiện liên từ đối lập / ngoại lệ (EN/VI) ở cấp toàn văn bản (trừ ``not yet`` / ``những`` / ``sống hàm``)."""
    if _F06_EN_CONTRASTIVE_PIVOT_RE.search(folded) is not None:
        return True
    for ym in _F06_YET_TOKEN_RE.finditer(folded):
        before_y = folded[max(0, ym.start() - 16) : ym.start()]
        if _F06_NEG_BEFORE_YET_RE.search(before_y) is None:
            return True
    vi_norm = _normalize_preserve_vi_tones(raw_text)
    if _F06_VI_CONTRASTIVE_PIVOT_RE.search(vi_norm) is not None:
        return True
    return False


def _is_vi_cal_match_negated(sub: str, m: re.Match[str]) -> bool:
    cal_tok = m.group("cal").strip().lower()
    cal_start = m.start("cal")
    before_cal = sub[max(0, cal_start - 48) : cal_start]
    if cal_tok.startswith("da") and not cal_tok.startswith("dax"):
        return _F06_VI_LOCAL_NEG_BEFORE_DA_CAL_RE.search(before_cal) is not None
    if _F06_VI_DOUBLE_NEG_BEFORE_CAL_RE.search(before_cal) is not None:
        return False
    return _F06_VI_LOCAL_NEG_BEFORE_CAL_RE.search(before_cal) is not None


def _is_en_cal_match_negated(sub: str, m: re.Match[str]) -> bool:
    cal_start = m.start("cal")
    before_cal = sub[max(0, cal_start - 48) : cal_start]
    if _F06_EN_DOUBLE_NEG_BEFORE_RE.search(before_cal) is not None:
        return False
    return _F06_EN_LOCAL_NEG_BEFORE_CAL_RE.search(before_cal) is not None


_F06_EN_NOT_UNCALIBRATED_RE = re.compile(
    r"(?<![a-z0-9])(?:not|never|no[\s_-]+longer|isn't|aren't|wasn't|weren't)"
    r"(?:[\s_-]+(?:be|been|being|yet|ever)){0,2}[\s_-]+(?:uncalibrated|non[\s_-]+calibrated)(?![a-z0-9])",
    re.IGNORECASE,
)


def _strip_en_no_error_modifiers(text: str) -> str:
    """Loại cụm phủ định lỗi (``without error``, ``with no errors``, ``zero errors``...)
    vì chúng phủ định lỗi chứ KHÔNG phủ định khẳng định hiệu chuẩn."""
    return _F06_EN_NO_ERROR_MODIFIER_RE.sub(" ", text)


def _strip_vi_no_error_modifiers(text: str) -> str:
    """Loại cụm phủ định lỗi tiếng Việt (``khong co loi``, ``khong sai sot``...)."""
    return _F06_VI_NO_ERROR_MODIFIER_RE.sub(" ", text)


def _has_temporal_reversal_calibration_claim(clause: str) -> bool:
    """Phát hiện khẳng định hiệu chuẩn đảo ngược theo thời gian trên toàn câu TRƯỚC khi tách dấu phẩy
    (vd ``not calibrated until verified and applied``, ``calibration wasn't active, until verified ...``,
    ``no calibration was active until verified and applied``, và tiếng Việt ``cho tới khi được hiệu chuẩn /
    xác minh và áp dụng``).
    """
    if _F06_ANY_CAL_TERM_RE.search(clause) is None:
        return False

    for m_piv in _F06_EN_TEMPORAL_PIVOT_RE.finditer(clause):
        after = clause[m_piv.end() :]
        for m_pred in _F06_EN_AFFIRM_PRED_RE.finditer(after):
            gap_clean = _strip_en_no_error_modifiers(after[: m_pred.start()])
            gap_clean = re.sub(r"^\s*,\s*(?:,\s*)*", " ", gap_clean)
            if "," in gap_clean:
                break
            if len(re.findall(r"[a-z0-9']+", gap_clean)) > 7:
                break
            if _F06_EN_NON_CAL_SUBJECT_RE.search(gap_clean) is not None:
                continue
            if _F06_EN_NEG_WORD_INSIDE_RE.search(gap_clean) is None:
                return True

    for m_piv in _F06_VI_TEMPORAL_PIVOT_RE.finditer(clause):
        after = clause[m_piv.end() :]
        for m_pred in _F06_VI_AFFIRM_PRED_RE.finditer(after):
            gap_clean = _strip_vi_no_error_modifiers(after[: m_pred.start()])
            gap_clean = re.sub(r"^\s*,\s*(?:,\s*)*", " ", gap_clean)
            if "," in gap_clean:
                break
            if len(re.findall(r"[a-z0-9']+", gap_clean)) > 7:
                break
            if _F06_VI_NON_CAL_SUBJECT_RE.search(gap_clean) is not None:
                continue
            if _F06_VI_NEG_WORD_INSIDE_RE.search(gap_clean) is None:
                return True

    return False


def _has_unnegated_en_calibration_fwd(cal_sub: str) -> bool:
    """Đánh giá phủ định riêng theo từng vị ngữ sau ``calibration`` trong ``cal_sub``.

    Tránh khớp tham lam xuyên qua vị ngữ khẳng định đầu (vd ``completed`` / ``verified``)
    tới vị ngữ sau rồi đếm nhầm ``without error`` / ``with no errors`` thành phủ định hiệu chuẩn.
    """
    cal_matches = list(_F06_EN_CALIBRATION_NOUN_RE.finditer(cal_sub))
    for idx, m_cal in enumerate(cal_matches):
        cal_start = m_cal.start("cal")
        cal_end = m_cal.end("cal")
        before_clean = _strip_en_no_error_modifiers(cal_sub[max(0, cal_start - 48) : cal_start])
        has_double_neg_before = _F06_EN_DOUBLE_NEG_BEFORE_RE.search(before_clean) is not None
        has_single_neg_before = (
            not has_double_neg_before
            and _F06_EN_LOCAL_NEG_BEFORE_CALIBRATION_RE.search(before_clean) is not None
        )

        next_cal_start = cal_matches[idx + 1].start("cal") if idx + 1 < len(cal_matches) else len(cal_sub)
        tail = cal_sub[cal_end:next_cal_start]

        if _F06_EN_CALIBRATION_SHORTHAND_RE.match(tail) is not None:
            if not has_single_neg_before:
                return True
            continue

        preds = list(_F06_EN_AFFIRM_PRED_RE.finditer(tail))
        if not preds:
            continue

        first_pred = preds[0]
        span_0 = tail[: first_pred.start()]
        if _F06_EN_CAL_WORD_SPAN_RE.fullmatch(span_0) is None:
            continue
        span_0_clean = _strip_en_no_error_modifiers(span_0)
        if len(re.findall(r"[a-z0-9']+", span_0_clean)) > 7:
            continue
        restart = _F06_EN_NEW_PREDICATE_RE.search(span_0_clean)
        if restart and not _F06_EN_NEG_WORD_INSIDE_RE.search(restart.group("after")):
            return True
        neg_0 = len(_F06_EN_NEG_WORD_INSIDE_RE.findall(span_0_clean))
        first_is_single_negated = (
            (neg_0 == 1 and not has_single_neg_before and not has_double_neg_before)
            or (neg_0 == 0 and has_single_neg_before)
        )
        if not first_is_single_negated:
            return True

        prev_end = first_pred.end()
        for next_pred in preds[1:]:
            between = tail[prev_end : next_pred.start()]
            prev_end = next_pred.end()
            if _F06_EN_CAL_WORD_SPAN_RE.fullmatch(between) is None:
                break
            between_clean = _strip_en_no_error_modifiers(between)
            if len(re.findall(r"[a-z0-9']+", between_clean)) > 7:
                break
            restart = _F06_EN_NEW_PREDICATE_RE.search(between_clean)
            if restart and not _F06_EN_NEG_WORD_INSIDE_RE.search(restart.group("after")):
                return True
    return False


def _has_unnegated_calibration_claim(folded: str) -> bool:
    """Kiểm tra toàn văn bản (xuyên mọi ranh giới câu/mệnh đề, ``but``/``however``/``yet``/``except``/``nhưng``/``tuy nhiên``/``.``/``;``)
    xem có bất kỳ khẳng định hiệu chuẩn nào không bị phủ định cục bộ hay không (fail-closed cho F06).
    """
    for clause in _F06_CLAUSE_SPLIT_RE.split(folded):
        if not clause.strip():
            continue
        if _has_temporal_reversal_calibration_claim(clause):
            return True
        for cal_sub in _F06_CAL_SUBCLAUSE_SPLIT_RE.split(clause):
            if not cal_sub.strip():
                continue
            if _F06_EN_NOT_UNCALIBRATED_RE.search(cal_sub) is not None:
                return True
            for m_vi in _F06_VI_ANY_CALIBRATED_RE.finditer(cal_sub):
                if not _is_vi_cal_match_negated(cal_sub, m_vi):
                    return True
            for m_en in _F06_EN_ANY_CALIBRATED_RE.finditer(cal_sub):
                if not _is_en_cal_match_negated(cal_sub, m_en):
                    return True
            if _has_unnegated_en_calibration_fwd(cal_sub):
                return True
            for m_cr in _F06_EN_AFFIRM_CALIBRATION_REV_RE.finditer(cal_sub):
                cal_cr_clean = _strip_en_no_error_modifiers(m_cr.group("cal"))
                neg_inside_r = len(_F06_EN_NEG_WORD_INSIDE_RE.findall(cal_cr_clean))
                before_cr_clean = _strip_en_no_error_modifiers(
                    cal_sub[max(0, m_cr.start("cal") - 48) : m_cr.start("cal")]
                )
                has_double_neg_before_r = _F06_EN_DOUBLE_NEG_BEFORE_RE.search(before_cr_clean) is not None
                has_single_neg_before_r = (
                    not has_double_neg_before_r
                    and _F06_EN_LOCAL_NEG_BEFORE_CALIBRATION_RE.search(before_cr_clean) is not None
                )
                is_single_negated_r = (
                    (neg_inside_r == 1 and not has_single_neg_before_r and not has_double_neg_before_r)
                    or (neg_inside_r == 0 and has_single_neg_before_r)
                )
                if not is_single_negated_r:
                    return True
    return False


def _is_gray_value_explicit_non_cal_disclaimer(
    cal_sub: str,
    gm: re.Match[str],
    *,
    full_folded: str | None = None,
    full_has_contrastive: bool = False,
) -> bool:
    """Chỉ miễn trừ cụm ``gray/grey value(s)`` khi đi kèm tuyên bố phủ định hiệu chuẩn tường minh
    trực tiếp trong cùng vế câu (vd ``CBCT gray values are not calibrated`` / ``uncalibrated CBCT gray values``)
    VÀ toàn bộ văn bản không chứa liên từ đối lập (``but``/``however``/``yet``/``though``/``although``/``whereas``/
    ``except``/``nhưng``/``tuy nhiên``/``ngoại trừ``/``song``) hay bất kỳ khẳng định hiệu chuẩn nào.
    Mọi nhắc rời (``gray value``), khẳng định hiệu chuẩn, phủ định kép hoặc có giá trị số đều bị chặn."""
    if full_has_contrastive:
        return False
    if full_folded is not None and _has_unnegated_calibration_claim(full_folded):
        return False
    if _F06_EN_NOT_UNCALIBRATED_RE.search(cal_sub) is not None:
        return False
    after_gm = cal_sub[gm.end() :]
    m_after_cal = _F06_EN_NEG_CAL_AFTER_GRAY_RE.match(after_gm)
    if m_after_cal is not None:
        between = after_gm[: m_after_cal.start("cal")]
        cal_abs_start = gm.end() + m_after_cal.start("cal")
        before_cal = cal_sub[max(0, cal_abs_start - 48) : cal_abs_start]
        if (
            _F06_EN_DOUBLE_NEG_BEFORE_RE.search(before_cal) is None
            and _F06_EN_LOCAL_NEG_BEFORE_CAL_RE.search(between) is not None
        ):
            return True
    before_gm = cal_sub[: gm.start()]
    if _F06_EN_UNCALIBRATED_BEFORE_GRAY_RE.search(before_gm) is not None:
        return True
    if _F06_EN_UNCALIBRATED_AFTER_GRAY_RE.match(after_gm) is not None:
        return True
    return False


def _check_folded_quantitative_clauses(
    folded: str,
    *,
    path: str,
    has_contrastive: bool = False,
) -> None:
    """Kiểm tra cấu trúc theo mệnh đề cho tuyên bố mật độ/độ xám định lượng và hiệu chuẩn (VI & EN)."""
    has_any_density_head = _F06_QUANT_HEAD_FOLDED_RE.search(folded) is not None
    doc_has_unnegated_cal = _has_unnegated_calibration_claim(folded)
    if has_any_density_head and doc_has_unnegated_cal:
        raise BoneQualityError(
            f"Cấm chỉ số định lượng (calibrated density/gray value) tại {path}: phát hiện vi phạm F06"
        )
    if has_any_density_head and has_contrastive and _F06_ANY_CAL_TERM_RE.search(folded) is not None:
        raise BoneQualityError(
            f"Cấm chỉ số định lượng (contrastive calibration override) tại {path}: phát hiện vi phạm F06"
        )
    for clause in _F06_CLAUSE_SPLIT_RE.split(folded):
        if not clause.strip():
            continue
        for cal_sub in _F06_CAL_SUBCLAUSE_SPLIT_RE.split(clause):
            if not cal_sub.strip():
                continue
            for rx_vi in (_F06_VI_CALIBRATED_FWD_RE, _F06_VI_CALIBRATED_REV_RE):
                for m_vi in rx_vi.finditer(cal_sub):
                    if not _is_vi_cal_match_negated(cal_sub, m_vi):
                        raise BoneQualityError(
                            f"Cấm chỉ số định lượng (mật độ/độ xám đã hiệu chuẩn) tại {path}: phát hiện vi phạm F06"
                        )
            for rx_en in (_F06_EN_CALIBRATED_FWD_RE, _F06_EN_CALIBRATED_REV_RE):
                for m_en in rx_en.finditer(cal_sub):
                    if not _is_en_cal_match_negated(cal_sub, m_en):
                        raise BoneQualityError(
                            f"Cấm chỉ số định lượng (calibrated density/gray value) tại {path}: phát hiện vi phạm F06"
                        )
            if _F06_EN_NOT_UNCALIBRATED_RE.search(cal_sub) is not None:
                raise BoneQualityError(
                    f"Cấm chỉ số định lượng (calibrated density/gray value) tại {path}: phát hiện vi phạm F06"
                )
            for gm in _F06_GRAY_VALUE_PHRASE_RE.finditer(cal_sub):
                if not _is_gray_value_explicit_non_cal_disclaimer(
                    cal_sub,
                    gm,
                    full_folded=folded,
                    full_has_contrastive=has_contrastive,
                ):
                    raise BoneQualityError(
                        f"Cấm chỉ số định lượng (gray/grey value) tại {path}: phát hiện vi phạm F06"
                    )

        for nm_rev in _F06_NUM_TOKEN_RE.finditer(clause):
            before_num = clause[: nm_rev.start()]
            after_num_rev = clause[nm_rev.end() :]
            if _F06_TOOTH_PREFIX_BEFORE_NUM_RE.search(before_num) is not None:
                continue
            if _F06_NON_DENSITY_AFTER_NUM_RE.search(after_num_rev) is not None:
                continue
            if _F06_AFTER_NUM_TO_HEAD_RE.search(after_num_rev) is not None:
                raise BoneQualityError(
                    f"Cấm chỉ số định lượng (mật độ/độ xám định lượng số) tại {path}: phát hiện vi phạm F06"
                )

        for hm in _F06_QUANT_HEAD_FOLDED_RE.finditer(clause):
            tail = clause[hm.end() :]
            for nm in _F06_NUM_TOKEN_RE.finditer(tail):
                between = tail[: nm.start()]
                words_between = re.findall(r"[a-z0-9]+", between.lower())
                if len(words_between) > 16:
                    break
                after_num = tail[nm.end() :]
                if _F06_NON_DENSITY_AFTER_NUM_RE.search(after_num) is not None:
                    continue
                if _F06_TOOTH_PREFIX_BEFORE_NUM_RE.search(between) is not None:
                    continue
                raise BoneQualityError(
                    f"Cấm chỉ số định lượng (mật độ/độ xám định lượng số) tại {path}: phát hiện vi phạm F06"
                )


def _check_string_for_quantitative(text: str, *, path: str) -> None:
    norm = _normalize_text(text)
    for label, pattern in _QUANTITATIVE_PATTERNS:
        m = pattern.search(norm)
        if m is not None:
            raise BoneQualityError(
                f"Cấm chỉ số định lượng ({label}) tại {path}: phát hiện vi phạm F06"
            )
    folded = _fold_ascii_for_f06(norm)
    for label, pattern in _QUANTITATIVE_FOLDED_VI_PATTERNS:
        if pattern.search(folded) is not None:
            raise BoneQualityError(
                f"Cấm chỉ số định lượng ({label}) tại {path}: phát hiện vi phạm F06"
            )
    _check_folded_quantitative_clauses(
        folded,
        path=path,
        has_contrastive=_has_contrastive_pivot(text, folded),
    )
    stripped = _F06_STRIP_NON_ALNUM_RE.sub("", folded.lower())
    if _F06_STRIPPED_UNAMBIGUOUS_RE.search(stripped) is not None:
        raise BoneQualityError(
            f"Cấm chỉ số định lượng (Hounsfield/Misch/Lekholm-Zarb) tại {path}: phát hiện vi phạm F06"
        )


def _check_key_for_quantitative(key: str, *, path: str) -> None:
    norm = _normalize_text(key)
    lowered = norm.strip().lower()
    if lowered != "quantitative_density_status":
        for label, pattern in _FORBIDDEN_KEY_PATTERNS:
            if pattern.search(norm) is not None:
                raise BoneQualityError(f"Cấm khóa mật độ/gray value ({label}) tại {path}: {key!r}")
    _check_string_for_quantitative(norm, path=path)


def reject_quantitative_density(payload: object, *, _path: str = "root") -> None:
    """Đệ quy kiểm tra và từ chối mọi khóa/giá trị mang tính HU, Hounsfield, D1–D4, Misch."""
    if payload is None or isinstance(payload, (bool, int, float)):
        return
    if isinstance(payload, BoneQualityAssessment):
        for field_name in _REQUIRED_FIELDS:
            reject_quantitative_density(
                getattr(payload, field_name),
                _path=f"{_path}.{field_name}",
            )
        reject_quantitative_density(payload.indicators, _path=f"{_path}.indicators")
        return
    if isinstance(payload, str):
        _check_string_for_quantitative(payload, path=_path)
        return
    if isinstance(payload, (bytes, bytearray)):
        decoded = bytes(payload).decode("utf-8", errors="replace")
        _check_string_for_quantitative(decoded, path=_path)
        return
    if isinstance(payload, Mapping):
        for raw_key, value in payload.items():
            key_str = raw_key if isinstance(raw_key, str) else str(raw_key)
            key_path = f"{_path}.{key_str}"
            _check_key_for_quantitative(key_str, path=key_path)
            reject_quantitative_density(value, _path=key_path)
        return
    if isinstance(payload, Sequence):
        for idx, item in enumerate(payload):
            reject_quantitative_density(item, _path=f"{_path}[{idx}]")
        return
    if isinstance(payload, (set, frozenset)):
        for idx, item in enumerate(sorted(payload, key=repr)):
            reject_quantitative_density(item, _path=f"{_path}{{{idx}}}")


def _validate_choice(value: object, allowed: tuple[str, ...], field_name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise BoneQualityError(
            f"{field_name} không hợp lệ: {value!r} (chỉ chấp nhận {allowed})"
        )
    return value


def _validate_assessor(assessor: object) -> str:
    if not isinstance(assessor, str) or not assessor.strip():
        raise BoneQualityError("assessor phải là tên/mã bác sĩ không rỗng")
    cleaned = _normalize_assessor_text(assessor).strip()
    if _AI_ASSESSOR_TOKENS.search(cleaned) or cleaned.lower().startswith("agent"):
        raise BoneQualityError(
            f"AI/agent không được phép đứng tên người đánh giá xương: {assessor!r}"
        )
    _check_string_for_quantitative(assessor, path="assessor")
    return assessor


def _validate_utc_timestamp(value: object) -> str:
    if not isinstance(value, str) or not _ISO_UTC_RE.fullmatch(value):
        raise BoneQualityError(
            f"assessed_at phải là ISO-8601 UTC (vd 2026-12-05T03:00:00Z hoặc +00:00), nhận {value!r}"
        )
    iso_for_310 = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        dt = datetime.fromisoformat(iso_for_310)
    except ValueError as exc:
        raise BoneQualityError(f"assessed_at không phải thời điểm hợp lệ: {value!r}") from exc
    if dt.tzinfo is None or dt.utcoffset() != timedelta(0):
        raise BoneQualityError(f"assessed_at bắt buộc phải ở múi giờ UTC: {value!r}")
    return value


def _validate_indicators(indicators: object) -> dict[str, str]:
    if not isinstance(indicators, Mapping):
        raise BoneQualityError("indicators phải là mapping 3 trạng thái cố định")
    if set(indicators.keys()) != set(FIXED_INDICATORS.keys()):
        raise BoneQualityError(
            "Không được thêm/bớt khóa trong chỉ báo 3 trạng thái cố định"
        )
    for key, expected_val in FIXED_INDICATORS.items():
        if indicators.get(key) != expected_val:
            raise BoneQualityError(
                f"Cấm ghi đè chỉ báo cố định {key!r}: phải là {expected_val!r}, nhận {indicators.get(key)!r}"
            )
    return dict(FIXED_INDICATORS)


def utc_now_iso() -> str:
    """Trả về chuỗi ISO-8601 UTC hiện tại."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class BoneQualityAssessment:
    """Đánh giá hình thái xương định tính (F06), gắn 3 chỉ báo cố định không thể ghi đè."""

    cortical: str
    trabecular: str
    defect: str
    notes: str
    assessor: str
    assessed_at: str
    indicators: dict[str, str] = field(default_factory=lambda: dict(FIXED_INDICATORS))

    def __post_init__(self) -> None:
        _validate_choice(self.cortical, CORTICAL_OPTIONS, "cortical")
        _validate_choice(self.trabecular, TRABECULAR_OPTIONS, "trabecular")
        _validate_choice(self.defect, DEFECT_OPTIONS, "defect")
        if not isinstance(self.notes, str):
            raise BoneQualityError("notes phải là chuỗi văn bản")
        _check_string_for_quantitative(self.notes, path="notes")
        _validate_assessor(self.assessor)
        _validate_utc_timestamp(self.assessed_at)
        validated_indicators = _validate_indicators(self.indicators)
        object.__setattr__(self, "indicators", validated_indicators)

    def to_dict(self) -> dict[str, object]:
        return to_dict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "BoneQualityAssessment":
        return from_dict(data)


def from_dict(data: dict[str, object]) -> BoneQualityAssessment:
    """Khởi tạo BoneQualityAssessment từ dict; từ chối khóa lạ và mọi dữ liệu HU/D1–D4."""
    if not isinstance(data, dict):
        raise BoneQualityError("Dữ liệu đầu vào phải là dict")
    non_str_keys = [k for k in data.keys() if not isinstance(k, str)]
    if non_str_keys:
        raise BoneQualityError(f"Mọi khóa phải là chuỗi str, nhận: {non_str_keys!r}")
    reject_quantitative_density(data)

    extra = sorted(set(data.keys()) - _ALLOWED_FIELDS)
    if extra:
        raise BoneQualityError(f"Từ chối khóa không hợp lệ: {extra}")

    missing = sorted(_REQUIRED_FIELDS - set(data.keys()))
    if missing:
        raise BoneQualityError(f"Thiếu trường bắt buộc: {missing}")

    indicators = (
        _validate_indicators(data["indicators"])
        if "indicators" in data
        else dict(FIXED_INDICATORS)
    )

    return BoneQualityAssessment(
        cortical=data["cortical"],  # type: ignore[arg-type]
        trabecular=data["trabecular"],  # type: ignore[arg-type]
        defect=data["defect"],  # type: ignore[arg-type]
        notes=data["notes"],  # type: ignore[arg-type]
        assessor=data["assessor"],  # type: ignore[arg-type]
        assessed_at=data["assessed_at"],  # type: ignore[arg-type]
        indicators=indicators,
    )


def to_dict(assessment: BoneQualityAssessment) -> dict[str, object]:
    """Chuyển sang dict; xác minh lại 3 chỉ báo cố định và không có HU/D1–D4 trước khi trả."""
    if not isinstance(assessment, BoneQualityAssessment):
        raise BoneQualityError("Đối tượng phải là BoneQualityAssessment")
    indicators = _validate_indicators(assessment.indicators)
    payload: dict[str, object] = {
        "cortical": assessment.cortical,
        "trabecular": assessment.trabecular,
        "defect": assessment.defect,
        "notes": assessment.notes,
        "assessor": assessment.assessor,
        "assessed_at": assessment.assessed_at,
        "indicators": indicators,
    }
    reject_quantitative_density(payload)
    return payload


def to_json(assessment: BoneQualityAssessment) -> str:
    """Xuất JSON UTF-8 với ensure_ascii=False sau khi qua toàn bộ kiểm tra F06."""
    return json.dumps(to_dict(assessment), ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# F06 intensity calibration provenance & calibrated-HU / Misch guard (V2-86)
# ---------------------------------------------------------------------------

INTENSITY_UNIT_HU_CALIBRATED_CT = "HU_calibrated_CT"
INTENSITY_UNIT_GV_UNCALIBRATED = "GV_uncalibrated"
VALID_CALIBRATION_INTENSITY_UNITS: frozenset[str] = frozenset({
    INTENSITY_UNIT_HU_CALIBRATED_CT,
    INTENSITY_UNIT_GV_UNCALIBRATED,
})

CBCT_VENDOR_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "planmeca": (
        "planmeca",
        "promax",
        "romexis",
        "viso",
        "visog1",
        "visog3",
        "visog5",
        "visog7",
        "viso3d",
        "visocbct",
    ),
    "carestream": (
        "carestream",
        "kodak",
        "cs 8100",
        "cs 8200",
        "cs 9000",
        "cs 9300",
        "cs 9600",
        "cs8100",
        "cs8200",
        "cs9000",
        "cs9300",
        "cs9600",
    ),
    "newtom": ("newtom", "qr s.r.l", "qr srl", "cefla", "vgievo"),
    "morita": ("morita", "accuitomo", "veraview"),
    "vatech": (
        "vatech",
        "pax-i",
        "paxi",
        "paxi3d",
        "paxiplus",
        "paxinsight",
        "paxflex",
        "paxduo",
        "paxprimo",
        "paxuni",
        "paxreve",
        "paxzenith",
        "paxsmart",
        "pax3d",
        "ez3d",
        "green ct",
        "green x",
    ),
    "icat": (
        "i-cat",
        "icat",
        "icatflx",
        "icatnext",
        "icat1719",
        "icatvision",
        "icatclassic",
        "icatprecise",
        "icatmv",
        "icat3d",
        "icatcbct",
        "icatcone",
        "imaging sciences",
        "kavo",
        "dexis",
        "gendex",
        "orthopantomograph",
        "op3d",
    ),
    "cbct_other": (
        "cbct",
        "cone beam",
        "cone-beam",
        "conebeam",
        "dental",
        "sirona",
        "dentsply",
        "galileos",
        "orthophos",
        "axeos",
        "acteon",
        "instrumentarium",
        "soredex",
        "cranex",
        "scanora",
        "myray",
        "owandy",
        "rayscan",
        "prexion",
        "largev",
        "woodpecker",
        "eighteeth",
        "genoray",
        "papaya3d",
        "hdxwill",
        "dentri",
        "xmindtrium",
        "xmindprime",
        "hyperionx5",
        "hyperionx9",
    ),
})

ALLOWED_CALIBRATION_MODALITIES: frozenset[str] = frozenset({
    "CT",
    "CBCT",
    "DX",
    "PX",
    "CR",
    "MR",
    "OT",
    "PT",
    "SC",
    "US",
    "XA",
    "IO",
    "RF",
    "NM",
    "MG",
    "RG",
    "UNKNOWN",
    "OTHER_NON_CT",
})
ALLOWED_RESCALE_TYPES: frozenset[str] = frozenset({"HU", "US", "OD", "OTHER"})
ALLOWED_VENDOR_FAMILIES: frozenset[str] = frozenset(CBCT_VENDOR_ALIASES.keys()) | frozenset({"unknown"})
ALLOWED_CALIBRATION_REASON_CODES: frozenset[str] = frozenset({
    "CT_HU_TAG_CONFIRMED",
    "CT_PHANTOM_CALIBRATED",
    "NON_CT_MODALITY",
    "CBCT_VENDOR_UNCALIBRATED",
    "MISSING_OR_NON_HU_RESCALE_TYPE",
    "NON_ASCII_MANUFACTURER_UNVERIFIED",
    "UNVERIFIED_CT_DEVICE",
})

# Bảng homoglyph riêng cho chuẩn hóa tên hãng/modality DICOM (Turkish/Cyrillic/Greek/extended Latin)
_VENDOR_CONFUSABLE_BASE: dict[str, str] = {
    # Turkish & extended Latin
    "\u0130": "i", "\u0131": "i",
    "\u0141": "l", "\u0142": "l",
    "\u00d8": "o", "\u00f8": "o",
    "\u0110": "d", "\u0111": "d",
    "\u00df": "ss", "\u017f": "s",
    # Cyrillic uppercase & lowercase
    "\u0410": "a", "\u0430": "a",
    "\u0412": "b", "\u0432": "b",
    "\u0421": "c", "\u0441": "c",
    "\u0415": "e", "\u0435": "e", "\u0401": "e", "\u0451": "e",
    "\u041d": "h", "\u043d": "h", "\u04ba": "h", "\u04bb": "h",
    "\u0406": "i", "\u0456": "i", "\u0407": "i", "\u0457": "i",
    "\u0419": "i", "\u0439": "i",
    "\u0408": "j", "\u0458": "j",
    "\u041a": "k", "\u043a": "k", "\u049a": "k", "\u049b": "k",
    "\u04cf": "l", "\u04c0": "i",
    "\u041c": "m", "\u043c": "m",
    "\u041e": "o", "\u043e": "o",
    "\u0420": "p", "\u0440": "p",
    "\u0405": "s", "\u0455": "s",
    "\u0422": "t", "\u0442": "t",
    "\u0423": "y", "\u0443": "y", "\u04ae": "y", "\u04af": "y",
    "\u0425": "x", "\u0445": "x",
    "\u0474": "v", "\u0475": "v",
    "\u0501": "d", "\u051b": "q", "\u051d": "w",
    # Greek uppercase & lowercase
    "\u0391": "a", "\u03b1": "a",
    "\u0392": "b", "\u03b2": "b",
    "\u0395": "e", "\u03b5": "e",
    "\u0396": "z", "\u03b6": "z",
    "\u0397": "h", "\u03b7": "n",
    "\u0399": "i", "\u03b9": "i",
    "\u039a": "k", "\u03ba": "k",
    "\u039c": "m", "\u03bc": "m",
    "\u039d": "n", "\u03bd": "v",
    "\u039f": "o", "\u03bf": "o",
    "\u03a1": "p", "\u03c1": "p",
    "\u03a4": "t", "\u03c4": "t",
    "\u03a5": "u", "\u03c5": "u",
    "\u03a7": "x", "\u03c7": "x",
    "\u03f2": "c", "\u03f9": "c",
    "\u03f3": "j",
    "\u03c3": "s", "\u03c2": "s",
    # Armenian common lookalikes
    "\u0561": "a", "\u0570": "h", "\u0575": "j", "\u0578": "n", "\u057d": "u", "\u0585": "o",
}
_VENDOR_CONFUSABLE_MAP = str.maketrans(_VENDOR_CONFUSABLE_BASE)
_VENDOR_CONFUSABLE_MAP_ALT = str.maketrans({
    **_VENDOR_CONFUSABLE_BASE,
    "\u04cf": "i", "\u04c0": "l",
    "\u0406": "l", "\u0456": "l",
    "\u0399": "l", "\u03b9": "l",
    "\u03b7": "h", "\u03bd": "n",
})
_VENDOR_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

# Token ngắn cần ranh giới từ để tránh khớp nhầm chuỗi CT y khoa (vd 'Application' != 'i-CAT'),
# đồng thời nhận diện đúng biến thể model viết liền không dấu ngăn (vd 'i-CATFLX', 'iCATFLX', 'VISOG7', 'OP3D').
_BOUNDARY_VENDOR_PATTERNS: Mapping[str, tuple[re.Pattern[str], ...]] = MappingProxyType({
    "planmeca": (
        re.compile(r"(?:^|[^a-z])v[^a-z0-9]*i[^a-z0-9]*s[^a-z0-9]*o(?:$|[^a-z]|g[0-9]|3d|cbct)"),
    ),
    "vatech": (
        re.compile(
            r"(?:^|[^a-z])p[^a-z0-9]*a[^a-z0-9]*x(?:$|[^a-z]|[^a-z0-9]*i(?:$|[^a-z]|3d|plus|insight|flex|duo|primo|uni|reve|smart|zenith)|3d|flex|duo|primo|uni|reve|smart|zenith)"
        ),
    ),
    "icat": (
        re.compile(
            r"(?:^|[^a-z])i(?:[^a-z0-9]+c[^a-z0-9]*a[^a-z0-9]*t|[^a-z0-9]*c[^a-z0-9]*a[^a-z0-9]*t(?:$|[^a-z]|flx|next|vision|classic|precise|3d|cbct|cone|mv|1719|v\d))"
        ),
        re.compile(r"(?:^|[^a-z])o[^a-z0-9]*p[^a-z0-9]*3[^a-z0-9]*d"),
    ),
})
_BOUNDARY_HANDLED_TOKENS: frozenset[str] = frozenset({"viso", "pax-i", "paxi", "i-cat", "icat", "op3d"})
_COMPACT_VENDOR_TOKENS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    family: tuple(
        dict.fromkeys(
            _VENDOR_NON_ALNUM_RE.sub("", tok.lower())
            for tok in tokens
            if tok not in _BOUNDARY_HANDLED_TOKENS
        )
    )
    for family, tokens in CBCT_VENDOR_ALIASES.items()
})

# Danh sách hãng & dòng máy CT y khoa truyền thống (fan-beam / helical) đã được nhận diện dương tính.
# Chỉ dùng khi Modality == 'CT' ASCII thuần và KHÔNG khớp bất kỳ dấu hiệu CBCT nha khoa nào.
_CONVENTIONAL_CT_COMPACT_TOKENS: tuple[str, ...] = (
    "siemens",
    "somatom",
    "naeotom",
    "gemedical",
    "gehealthcare",
    "generalelectric",
    "lightspeed",
    "brightspeed",
    "optima",
    "discovery",
    "revolution",
    "philips",
    "brilliance",
    "ingenuity",
    "iqon",
    "incisive",
    "mx8000",
    "canon",
    "toshiba",
    "aquilion",
    "asteion",
    "alexion",
    "activion",
    "hitachi",
    "scenaria",
    "supria",
    "fujifilm",
    "neusoft",
    "neuviz",
    "unitedimaging",
    "shimadzu",
    "picker",
    "marconi",
    "elscint",
    "neurologica",
    "bodytom",
    "ceretom",
)
_CONVENTIONAL_CT_BOUNDARY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[^a-z])ge(?:$|[^a-z])"),
    re.compile(r"(?:^|[^a-z])uct[\s_-]*\d"),
)


def _is_verified_conventional_ct_device(manufacturer: str | None) -> bool:
    """Trả True chỉ khi có bằng chứng dương tính về hãng/model CT y khoa truyền thống (ASCII, không phải CBCT)."""
    if manufacturer is None or not manufacturer.strip() or not manufacturer.isascii():
        return False
    if detect_cbct_vendor_family(manufacturer) != "unknown":
        return False
    if _is_cbct_modality_text(manufacturer):
        return False
    for clean, compact in _normalize_vendor_variants(manufacturer):
        if any(tok in compact for tok in _CONVENTIONAL_CT_COMPACT_TOKENS):
            return True
        if any(pat.search(clean) is not None for pat in _CONVENTIONAL_CT_BOUNDARY_PATTERNS):
            return True
    return False


def _normalize_vendor_variants(text: str) -> tuple[tuple[str, str], ...]:
    """Chuẩn hóa NFKD + bỏ dấu tổ hợp Mn + ánh xạ homoglyph Turkish/Cyrillic/Greek -> (lower, compact)."""
    no_cf = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    nfkd = unicodedata.normalize("NFKD", no_cf)
    stripped_mn = "".join(ch for ch in nfkd if unicodedata.category(ch) != "Mn")
    variants: list[tuple[str, str]] = []
    for cmap in (_VENDOR_CONFUSABLE_MAP, _VENDOR_CONFUSABLE_MAP_ALT):
        mapped = stripped_mn.translate(cmap).lower()
        clean = "".join(ch for ch in unicodedata.normalize("NFKD", mapped) if unicodedata.category(ch) != "Mn")
        compact = _VENDOR_NON_ALNUM_RE.sub("", clean)
        pair = (clean, compact)
        if pair not in variants:
            variants.append(pair)
    return tuple(variants)


def _is_cbct_modality_text(text: str) -> bool:
    for _clean, compact in _normalize_vendor_variants(text):
        if "cbct" in compact or "conebeam" in compact:
            return True
    return False


def _require_exact_str(value: object, field_name: str, *, allow_none: bool = False) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise BoneQualityError(f"{field_name} phải là chuỗi str thuần, nhận None")
    if type(value) is not str:
        raise BoneQualityError(
            f"{field_name} phải là chuỗi str thuần (từ chối lớp con str/bool/số), nhận {type(value).__name__}"
        )
    return value


def _require_exact_bool(value: object, field_name: str) -> bool:
    if type(value) is not bool:
        raise BoneQualityError(
            f"{field_name} phải là bool thuần, nhận {type(value).__name__}"
        )
    return value


def _require_finite_nonbool_float(
    value: object,
    field_name: str,
    *,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise BoneQualityError(f"{field_name} không được là bool/np.bool_")
    if not isinstance(value, (int, float, Decimal, np.integer, np.floating)):
        raise BoneQualityError(
            f"{field_name} phải là số thực hữu hạn, nhận {type(value).__name__}"
        )
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BoneQualityError(f"{field_name} không chuyển được sang float hợp lệ") from exc
    if not math.isfinite(out):
        raise BoneQualityError(f"{field_name} chứa giá trị không hữu hạn (NaN/Inf)")
    if strictly_positive and out <= 0.0:
        raise BoneQualityError(f"{field_name} phải > 0, nhận {out}")
    return out


def detect_cbct_vendor_family(
    manufacturer: str | None,
    model_name: str | None = None,
) -> str:
    """Ánh xạ nhà sản xuất/model sang nhóm hãng CBCT chuẩn hóa (chỉ enum, không rò PHI)."""
    mfr = _require_exact_str(manufacturer, "manufacturer", allow_none=True)
    mdl = _require_exact_str(model_name, "model_name", allow_none=True)
    parts = [p for p in (mfr, mdl) if p and p.strip()]
    if not parts:
        return "unknown"
    variants = _normalize_vendor_variants(" ".join(parts))
    for family in CBCT_VENDOR_ALIASES:
        compact_tokens = _COMPACT_VENDOR_TOKENS[family]
        boundary_pats = _BOUNDARY_VENDOR_PATTERNS.get(family, ())
        for clean, compact in variants:
            if any(tok in compact for tok in compact_tokens):
                return family
            if any(pat.search(clean) is not None for pat in boundary_pats):
                return family
    return "unknown"


def _validate_calibration_provenance(provenance: CalibrationProvenance) -> tuple[float, float]:
    """Kiểm định toàn bộ bất biến F06 của CalibrationProvenance (chống giả mạo & object.__setattr__)."""
    if type(provenance) is not CalibrationProvenance:
        raise BoneQualityError(
            "Vi phạm F06: thiếu CalibrationProvenance chính xác (từ chối lớp con hoặc đối tượng giả mạo)"
        )
    unit = _require_exact_str(provenance.intensity_unit, "intensity_unit")
    if unit not in VALID_CALIBRATION_INTENSITY_UNITS:
        raise BoneQualityError(f"Vi phạm F06: intensity_unit không hợp lệ: {unit!r}")
    allows_misch = _require_exact_bool(
        provenance.allows_misch_hu_classification, "allows_misch_hu_classification"
    )
    req_disc = _require_exact_bool(
        provenance.requires_cbct_gv_disclaimer, "requires_cbct_gv_disclaimer"
    )
    mod = _require_exact_str(provenance.modality, "modality")
    if mod not in ALLOWED_CALIBRATION_MODALITIES:
        raise BoneQualityError(f"Vi phạm F06: modality không thuộc danh mục chuẩn: {mod!r}")
    rt = _require_exact_str(provenance.rescale_type, "rescale_type", allow_none=True)
    if rt is not None and rt not in ALLOWED_RESCALE_TYPES:
        raise BoneQualityError(f"Vi phạm F06: rescale_type không thuộc danh mục chuẩn: {rt!r}")
    pcal = _require_exact_bool(provenance.phantom_calibrated, "phantom_calibrated")
    vfam = _require_exact_str(provenance.vendor_family, "vendor_family")
    if vfam not in ALLOWED_VENDOR_FAMILIES:
        raise BoneQualityError(f"Vi phạm F06: vendor_family không thuộc danh mục chuẩn: {vfam!r}")
    is_cbct = _require_exact_bool(provenance.is_cbct_device, "is_cbct_device")
    slope = _require_finite_nonbool_float(
        provenance.rescale_slope, "rescale_slope", strictly_positive=True
    )
    intercept = _require_finite_nonbool_float(
        provenance.rescale_intercept, "rescale_intercept", strictly_positive=False
    )
    reason = _require_exact_str(provenance.reason_code, "reason_code")
    if reason not in ALLOWED_CALIBRATION_REASON_CODES:
        raise BoneQualityError(f"Vi phạm F06: reason_code không thuộc danh mục chuẩn: {reason!r}")
    disc = _require_exact_str(provenance.disclaimer_label, "disclaimer_label")

    expected_is_cbct = (vfam != "unknown") or (mod == "CBCT")
    if is_cbct is not expected_is_cbct:
        raise BoneQualityError(
            "Vi phạm F06: is_cbct_device phải khớp tuyệt đối với (vendor_family != 'unknown' hoặc modality == 'CBCT')"
        )

    if vfam != "unknown" or is_cbct:
        if unit != INTENSITY_UNIT_GV_UNCALIBRATED or allows_misch or not req_disc:
            raise BoneQualityError(
                "Vi phạm F06: thiết bị/hãng CBCT bắt buộc khóa về GV_uncalibrated và cấm Misch HU"
            )

    if unit == INTENSITY_UNIT_GV_UNCALIBRATED:
        if allows_misch or not req_disc:
            raise BoneQualityError(
                "Vi phạm F06: GV_uncalibrated bắt buộc cấm Misch HU và bật cảnh báo CBCT"
            )
        if disc != GRAY_VALUE_LABEL:
            raise BoneQualityError(
                "Vi phạm F06: GV_uncalibrated bắt buộc gắn nhãn cảnh báo chuẩn (từ chối chuỗi tùy ý)"
            )
        if reason in ("CT_HU_TAG_CONFIRMED", "CT_PHANTOM_CALIBRATED"):
            raise BoneQualityError(
                f"Vi phạm F06: reason_code={reason!r} không hợp lệ cho GV_uncalibrated"
            )
        if mod != "CT":
            if vfam == "unknown" and reason != "NON_CT_MODALITY":
                raise BoneQualityError(
                    f"Vi phạm F06: modality={mod!r} không khớp reason_code={reason!r}"
                )
            if reason not in ("NON_CT_MODALITY", "CBCT_VENDOR_UNCALIBRATED"):
                raise BoneQualityError(
                    f"Vi phạm F06: modality={mod!r} không khớp reason_code={reason!r}"
                )
        elif vfam != "unknown":
            if reason != "CBCT_VENDOR_UNCALIBRATED":
                raise BoneQualityError(
                    f"Vi phạm F06: vendor_family={vfam!r} bắt buộc reason_code='CBCT_VENDOR_UNCALIBRATED'"
                )
        else:
            if reason not in (
                "MISSING_OR_NON_HU_RESCALE_TYPE",
                "NON_ASCII_MANUFACTURER_UNVERIFIED",
                "UNVERIFIED_CT_DEVICE",
            ):
                raise BoneQualityError(
                    f"Vi phạm F06: CT GV_uncalibrated không khớp reason_code={reason!r}"
                )
            if reason == "MISSING_OR_NON_HU_RESCALE_TYPE" and (rt == "HU" or pcal):
                raise BoneQualityError(
                    "Vi phạm F06: reason_code='MISSING_OR_NON_HU_RESCALE_TYPE' xung đột với RescaleType=HU/phantom"
                )
    else:
        if mod != "CT" or vfam != "unknown" or is_cbct or not allows_misch or req_disc:
            raise BoneQualityError(
                "Vi phạm F06: HU_calibrated_CT chỉ hợp lệ cho CT không phải CBCT và vendor_family='unknown'"
            )
        if not (rt == "HU" or pcal):
            raise BoneQualityError(
                "Vi phạm F06: HU_calibrated_CT cần RescaleType=HU hoặc phantom_calibrated=True"
            )
        if disc != "":
            raise BoneQualityError(
                "Vi phạm F06: disclaimer_label phải rỗng đối với CT đã xác nhận hiệu chuẩn HU"
            )
        if reason == "CT_HU_TAG_CONFIRMED":
            if rt != "HU":
                raise BoneQualityError(
                    "Vi phạm F06: reason_code='CT_HU_TAG_CONFIRMED' đòi hỏi rescale_type='HU'"
                )
        elif reason == "CT_PHANTOM_CALIBRATED":
            if not pcal:
                raise BoneQualityError(
                    "Vi phạm F06: reason_code='CT_PHANTOM_CALIBRATED' đòi hỏi phantom_calibrated=True"
                )
        else:
            raise BoneQualityError(
                f"Vi phạm F06: reason_code={reason!r} không hợp lệ cho HU_calibrated_CT"
            )

    return slope, intercept


validate_calibration_provenance = _validate_calibration_provenance


@dataclass(frozen=True)
class CalibrationProvenance:
    """Nguồn gốc hiệu chuẩn cường độ ảnh (F06): tách rạch ròi HU CT hiệu chuẩn và GV CBCT."""

    intensity_unit: str
    allows_misch_hu_classification: bool
    requires_cbct_gv_disclaimer: bool
    modality: str
    rescale_type: str | None
    phantom_calibrated: bool
    vendor_family: str
    is_cbct_device: bool
    rescale_slope: float
    rescale_intercept: float
    reason_code: str
    disclaimer_label: str

    def __post_init__(self) -> None:
        slope, intercept = _validate_calibration_provenance(self)
        object.__setattr__(self, "rescale_slope", slope)
        object.__setattr__(self, "rescale_intercept", intercept)

    def to_dict(self) -> dict[str, object]:
        slope, intercept = _validate_calibration_provenance(self)
        payload: dict[str, object] = {
            "intensity_unit": self.intensity_unit,
            "allows_misch_hu_classification": self.allows_misch_hu_classification,
            "requires_cbct_gv_disclaimer": self.requires_cbct_gv_disclaimer,
            "modality": self.modality,
            "rescale_type": self.rescale_type,
            "phantom_calibrated": self.phantom_calibrated,
            "vendor_family": self.vendor_family,
            "is_cbct_device": self.is_cbct_device,
            "rescale_slope": float(slope),
            "rescale_intercept": float(intercept),
            "reason_code": self.reason_code,
            "disclaimer_label": self.disclaimer_label,
        }
        json.dumps(payload, allow_nan=False)
        return payload


def classify_intensity_calibration(
    modality: str,
    rescale_type: str | None = None,
    phantom_calibrated: bool = False,
    manufacturer: str | None = None,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
) -> CalibrationProvenance:
    """Phân loại hiệu chuẩn cường độ ảnh theo luật F06 (fail closed về GV_uncalibrated).

    Chỉ gắn ``intensity_unit="HU_calibrated_CT"`` khi ``modality`` là đúng ``"CT"``
    (ASCII thuần, không phải CBCT / cone-beam / hãng CBCT nha khoa / nhà sản xuất chứa ký tự
    non-ASCII chưa xác minh) VÀ ``rescale_type`` xác nhận ``"HU"`` (hoặc ``phantom_calibrated=True``
    với ``rescale_slope > 0`` hữu hạn, không phải bool).
    Mọi trường hợp khác tự động khóa an toàn về ``"GV_uncalibrated"`` với
    ``allows_misch_hu_classification=False`` và ``requires_cbct_gv_disclaimer=True``.
    """
    raw_mod = _require_exact_str(modality, "modality", allow_none=False)
    raw_rt = _require_exact_str(rescale_type, "rescale_type", allow_none=True)
    pcal = _require_exact_bool(phantom_calibrated, "phantom_calibrated")
    raw_mfr = _require_exact_str(manufacturer, "manufacturer", allow_none=True)
    slope = _require_finite_nonbool_float(
        rescale_slope, "rescale_slope", strictly_positive=True
    )
    intercept = _require_finite_nonbool_float(
        rescale_intercept, "rescale_intercept", strictly_positive=False
    )

    assert raw_mod is not None
    mod_stripped = raw_mod.strip()
    is_exact_ct = mod_stripped.isascii() and mod_stripped.upper() == "CT"
    if is_exact_ct:
        modality_enum = "CT"
    else:
        mod_norm = _normalize_text(mod_stripped).upper()
        if not mod_norm:
            modality_enum = "UNKNOWN"
        elif _is_cbct_modality_text(mod_stripped):
            modality_enum = "CBCT"
        elif mod_stripped.isascii() and mod_stripped.upper() in ALLOWED_CALIBRATION_MODALITIES:
            modality_enum = mod_stripped.upper()
        else:
            modality_enum = "OTHER_NON_CT"

    if raw_rt is None or not raw_rt.strip():
        rt_enum: str | None = None
        is_exact_hu = False
    else:
        rt_stripped = raw_rt.strip()
        is_exact_hu = rt_stripped.isascii() and rt_stripped.upper() == "HU"
        if rt_stripped.isascii() and rt_stripped.upper() in ("HU", "US", "OD"):
            rt_enum = rt_stripped.upper()
        else:
            rt_enum = "OTHER"

    vendor_family = detect_cbct_vendor_family(raw_mfr)
    is_cbct_vendor = vendor_family != "unknown"
    is_cbct_device = (modality_enum == "CBCT") or is_cbct_vendor
    has_non_ascii_mfr = raw_mfr is not None and not raw_mfr.isascii()

    if not is_exact_ct:
        return CalibrationProvenance(
            intensity_unit=INTENSITY_UNIT_GV_UNCALIBRATED,
            allows_misch_hu_classification=False,
            requires_cbct_gv_disclaimer=True,
            modality=modality_enum,
            rescale_type=rt_enum,
            phantom_calibrated=pcal,
            vendor_family=vendor_family,
            is_cbct_device=is_cbct_device,
            rescale_slope=slope,
            rescale_intercept=intercept,
            reason_code="NON_CT_MODALITY",
            disclaimer_label=GRAY_VALUE_LABEL,
        )

    if is_cbct_vendor:
        return CalibrationProvenance(
            intensity_unit=INTENSITY_UNIT_GV_UNCALIBRATED,
            allows_misch_hu_classification=False,
            requires_cbct_gv_disclaimer=True,
            modality=modality_enum,
            rescale_type=rt_enum,
            phantom_calibrated=pcal,
            vendor_family=vendor_family,
            is_cbct_device=True,
            rescale_slope=slope,
            rescale_intercept=intercept,
            reason_code="CBCT_VENDOR_UNCALIBRATED",
            disclaimer_label=GRAY_VALUE_LABEL,
        )

    if has_non_ascii_mfr:
        return CalibrationProvenance(
            intensity_unit=INTENSITY_UNIT_GV_UNCALIBRATED,
            allows_misch_hu_classification=False,
            requires_cbct_gv_disclaimer=True,
            modality=modality_enum,
            rescale_type=rt_enum,
            phantom_calibrated=pcal,
            vendor_family="unknown",
            is_cbct_device=False,
            rescale_slope=slope,
            rescale_intercept=intercept,
            reason_code="NON_ASCII_MANUFACTURER_UNVERIFIED",
            disclaimer_label=GRAY_VALUE_LABEL,
        )

    if not is_exact_hu and not pcal:
        return CalibrationProvenance(
            intensity_unit=INTENSITY_UNIT_GV_UNCALIBRATED,
            allows_misch_hu_classification=False,
            requires_cbct_gv_disclaimer=True,
            modality=modality_enum,
            rescale_type=rt_enum,
            phantom_calibrated=False,
            vendor_family=vendor_family,
            is_cbct_device=False,
            rescale_slope=slope,
            rescale_intercept=intercept,
            reason_code="MISSING_OR_NON_HU_RESCALE_TYPE",
            disclaimer_label=GRAY_VALUE_LABEL,
        )

    is_verified_ct = _is_verified_conventional_ct_device(raw_mfr)
    if is_exact_hu and is_verified_ct:
        return CalibrationProvenance(
            intensity_unit=INTENSITY_UNIT_HU_CALIBRATED_CT,
            allows_misch_hu_classification=True,
            requires_cbct_gv_disclaimer=False,
            modality=modality_enum,
            rescale_type=rt_enum,
            phantom_calibrated=pcal,
            vendor_family=vendor_family,
            is_cbct_device=False,
            rescale_slope=slope,
            rescale_intercept=intercept,
            reason_code="CT_HU_TAG_CONFIRMED",
            disclaimer_label="",
        )

    if pcal:
        return CalibrationProvenance(
            intensity_unit=INTENSITY_UNIT_HU_CALIBRATED_CT,
            allows_misch_hu_classification=True,
            requires_cbct_gv_disclaimer=False,
            modality=modality_enum,
            rescale_type=rt_enum,
            phantom_calibrated=True,
            vendor_family=vendor_family,
            is_cbct_device=False,
            rescale_slope=slope,
            rescale_intercept=intercept,
            reason_code="CT_PHANTOM_CALIBRATED",
            disclaimer_label="",
        )

    return CalibrationProvenance(
        intensity_unit=INTENSITY_UNIT_GV_UNCALIBRATED,
        allows_misch_hu_classification=False,
        requires_cbct_gv_disclaimer=True,
        modality=modality_enum,
        rescale_type=rt_enum,
        phantom_calibrated=False,
        vendor_family=vendor_family,
        is_cbct_device=False,
        rescale_slope=slope,
        rescale_intercept=intercept,
        reason_code="UNVERIFIED_CT_DEVICE",
        disclaimer_label=GRAY_VALUE_LABEL,
    )


def guard_hu_calibration_claim(provenance: CalibrationProvenance) -> None:
    """Chặn phát hành HU hiệu chuẩn / Misch D1–D4 khi không phải CT hiệu chuẩn (F06)."""
    _validate_calibration_provenance(provenance)
    if (
        provenance.intensity_unit != INTENSITY_UNIT_HU_CALIBRATED_CT
        or provenance.allows_misch_hu_classification is not True
        or provenance.requires_cbct_gv_disclaimer is not False
        or provenance.is_cbct_device is not False
        or provenance.vendor_family != "unknown"
        or provenance.modality != "CT"
        or provenance.disclaimer_label != ""
        or not (provenance.rescale_type == "HU" or provenance.phantom_calibrated is True)
    ):
        raise BoneQualityError(
            "Vi phạm F06: không được phát hành mật độ HU hiệu chuẩn hoặc phân loại Misch D1–D4 "
            f"cho ảnh chưa hiệu chuẩn ({provenance.intensity_unit}, reason={provenance.reason_code})"
        )
