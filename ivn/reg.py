"""F07 — Đăng ký cứng (rigid SE(3)) lưới IOS -> CBCT trong hệ tọa độ chuẩn CBCT_LPS (mm).

Cài đặt thuần ``numpy`` + ``scipy`` (WP A3-03 / I013), tương thích Python 3.9+ và
NumPy 1.26+ (3D Slicer >= 5.8 trên Windows x64 và macOS ARM64).

Quy ước bắt buộc (AGENTS.md, ENVIRONMENT.md & I008):
1. **Hệ tọa độ duy nhất:** Đầu ra ``transform_ios_to_cbct`` biểu diễn phép biến đổi
   cứng thuận (forward point transform) đưa điểm từ không gian IOS về ``CBCT_LPS``
   (mm): ``p_cbct_lps = ivn.frames.apply(transform_ios_to_cbct, p_ios)``.
   Mọi kiểm chứng rigid và biến đổi điểm đi qua ``ivn.frames``; không tự nhân ``-1``
   lên tọa độ để đổi RAS/LPS.
2. **Bất biến SE(3):** ``transform_ios_to_cbct`` là ma trận 4x4 trực chuẩn thuận tay
   phải (``det(R) = +1``), luôn vượt qua ``ivn.frames.assert_rigid``.
3. **Không ngưỡng lâm sàng mặc định (``THAM_SO_MO``):** Mọi ngưỡng cổng chất lượng
   trong :class:`RegistrationConfig` đều là trường BẮT BUỘC không có giá trị mặc định.
4. **Không hardcode ngưỡng cường độ HU/kim loại:** Giá trị xám CBCT không phải HU đã
   hiệu chuẩn. :func:`register_ios_to_cbct` nhận tham số tường minh tùy chọn
   ``metal_gray_threshold``; khi ``None``, bộ trích bề mặt CBCT dùng ước lượng thống kê
   bất biến dịch chuyển/tỷ lệ tuyến tính cường độ (affine intensity invariant) neo quanh
   ``fit_landmarks_cbct`` trong vùng ROI đã cắt (tuân thủ giới hạn RAM 16 GB).
5. **Fail closed & không rò rỉ landmark kiểm định:**
   - Đầu vào rỗng, ``NaN``/``Inf``, ``bool``, sai shape, lệch cặp landmark hoặc cấu hình
     không hợp lệ -> raise :class:`RegistrationError`.
   - ``eval_landmarks_*`` tuyệt đối không được dùng trong bất kỳ bước khởi tạo, trích
     bề mặt hay tối ưu ICP nào; chỉ dùng sau khi ``transform_ios_to_cbct`` đã khóa cứng.
   - Vi phạm cổng chất lượng -> trả :class:`RegistrationResult` với ``gate.passed=False``
     và danh sách cổng lỗi trong ``gate.failed_gates``.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import math
import os
import threading

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ivn.frames import FrameError
from ivn.frames import apply as apply_transform
from ivn.frames import assert_rigid
from ivn.geom.dicom_io import Volume
from ivn.geom.grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine


class RegistrationError(Exception):
    """Lỗi fail-closed khi dữ liệu đầu vào hoặc phép đăng ký không hợp lệ."""


class _AmbiguousToothPose(RegistrationError):
    """Planar centers cannot distinguish a reflected arch from a rigid flip."""


FIXED_POSE_REQUIRES_STABILITY = "fixed_pose_requires_stability"


@dataclass(frozen=True)
class RegistrationConfig:
    """Tham số cổng kiểm định chất lượng registration — TẤT CẢ đều BẮT BUỘC.

    Mọi ngưỡng dưới đây là ``THAM_SO_MO`` (không đặt mặc định trong code); phải
    được cung cấp tường minh từ cấu hình lâm sàng đã được bác sĩ / Lead duyệt.

    Attributes:
        max_heldout_tre_mm: Ngưỡng tối đa cho Target Registration Error (RMS, mm)
            trên tập landmark giữ lại (``eval_landmarks_*`` không dùng để fit).
        max_surface_rms_mm: Ngưỡng tối đa cho sai số bề mặt RMS (mm) sau ICP.
        min_icp_fitness: Tỷ lệ điểm khớp hợp lệ tối thiểu trong ICP (``(0, 1]``).
        max_landmark_drift_mm: Độ trôi tối đa cho phép (mm) của ``fit_landmarks``
            sau tinh chỉnh ICP so với bước khởi tạo landmark.
        min_landmark_pairs: Số cặp landmark tối thiểu để khởi tạo đăng ký (≥ 3,
            khuyến nghị ≥ 4 khi có lọc ngoại lai).
        min_landmark_spread_ratio: Tỷ số độ trải SVD tối thiểu (``σ₂ / σ₁``) của
            tập landmark nhằm phát hiện bộ điểm gần thẳng hàng / suy biến.
        max_scale_deviation: Độ lệch tỷ lệ đẳng hướng đối xứng tối đa so với ``1.0``
            theo công thức ``max(estimated_scale, 1.0 / estimated_scale) - 1.0 <= max_scale_deviation``
            (với ``estimated_scale = d_cbct / d_ios``), chặn đồng thời sai đơn vị
            (vd m/mm ``~1000``, inch/mm ``~25.4``, µm/mm ``~0.001``) lẫn méo tỷ lệ (``1.15×``).
        min_reference_teeth: Số răng tham chiếu tối thiểu có mặt trên cung hàm
            để cho phép đăng ký tự động an toàn.
    """

    max_heldout_tre_mm: float
    max_surface_rms_mm: float
    min_icp_fitness: float
    max_landmark_drift_mm: float
    min_landmark_pairs: int
    min_landmark_spread_ratio: float
    max_scale_deviation: float
    min_reference_teeth: int


@dataclass(frozen=True)
class GateReport:
    """Kết quả tổng hợp các cổng kiểm định an toàn (fail-closed)."""

    passed: bool
    failed_gates: tuple[str, ...]
    metrics: dict[str, float | int | bool | None]


@dataclass(frozen=True)
class LandmarkSupport:
    """Per-pair CBCT evidence in input order. Intensity alone cannot identify the jaw."""

    landmark_id: str
    reason: str

    @property
    def supported(self) -> bool | None:
        if self.reason in ("no_volume", "indeterminate"):
            return None
        return self.reason in ("target_enamel", "intensity_only")


@dataclass(frozen=True)
class RegistrationResult:
    """Kết quả trả về từ :func:`register_ios_to_cbct`.

    Attributes:
        transform_ios_to_cbct: Ma trận biến đổi cứng 4x4 từ IOS sang ``CBCT_LPS``
            (mm), luôn được kiểm chứng qua ``ivn.frames.assert_rigid``.
        heldout_tre_mm: Sai số RMS (mm) trên ``eval_landmarks_*`` giữ lại; là
            ``None`` nếu không truyền ``eval_landmarks_*`` (không bao giờ trả ``0.0``).
        surface_rms_mm: Sai số khoảng cách bề mặt RMS (mm) sau ICP, hoặc ``None``
            nếu không tính được.
        icp_fitness: Tỷ lệ điểm khớp hợp lệ (``[0, 1]``), hoặc ``None`` nếu không tính được.
        landmark_drift_mm: Độ thay đổi/trôi RMS landmark sau ICP (mm), hoặc ``None``.
        estimated_scale: Tỷ lệ kích thước ước lượng theo chiều **CBCT / IOS**
            (``s = d_cbct / d_ios``, hệ số Umeyama ``p_cbct ≈ s * R @ p_ios + t``;
            kỳ vọng ``≈ 1.0``; nếu IOS theo mét còn CBCT theo mm thì ``s ≈ 1000.0``,
            nếu IOS nhân ``1.15`` thì ``s ≈ 1/1.15 ≈ 0.8696``), hoặc ``None`` nếu
            không tính được.
        det_rotation: Định thức phép xoay trực giao không ràng buộc từ cặp landmark
            (kỳ vọng ``+1.0``; giá trị âm ``≈ -1.0`` phát hiện phản chiếu gương).
        gate: Báo cáo chi tiết các cổng kiểm định an toàn (:class:`GateReport`).
        frame: Hệ tọa độ đầu ra — bắt buộc là ``"CBCT_LPS"``.
        enamel_support: Kết quả theo ID mốc khớp đầu vào, thiếu volume trả no_volume.
    """

    transform_ios_to_cbct: np.ndarray
    heldout_tre_mm: float | None
    surface_rms_mm: float | None
    icp_fitness: float | None
    landmark_drift_mm: float | None
    estimated_scale: float | None
    det_rotation: float
    gate: GateReport
    frame: str = "CBCT_LPS"
    enamel_support: tuple[LandmarkSupport, ...] = ()


# ---------------------------------------------------------------------------
# Hằng số số học nội bộ (không phải ngưỡng lâm sàng, không phải ngưỡng HU)
# ---------------------------------------------------------------------------
_DET_TOL = 1e-4
_COINCIDENT_LANDMARK_MM = 1e-6
_VOLUME_SPACING_TOL_MM = 1e-4
_VALID_VOLUME_FRAMES = frozenset({"CBCT_LPS", "DICOM LPS (mm)"})
_MIN_NORMAL_AGREEMENT = 0.5  # cos(60 deg): chống khóa nhầm hàm đối diện
_ICP_STAGES_MM: tuple[tuple[float, int], ...] = (
    (4.0, 40),
    (2.0, 50),
    (1.0, 120),
)
_ICP_MULTISTART_PROBE_STAGES_MM: tuple[tuple[float, int], ...] = (
    (4.0, 15),
    (2.0, 15),
    (1.0, 15),
)
_ICP_MULTISTART_PROBE_PTS = 400
_ICP_FINAL_MAX_DIST_MM = 1.0
_ICP_SETTLED_SHIFT_MM = 1e-3
_ICP_SETTLED_ITERS = 3
_ICP_MAX_ROT_STEP_RAD = 0.35
_ICP_MAX_WORKING_PTS = 15000
_VOLUME_ROI_MARGIN_MM = 12.0
_VOLUME_ARCH_PROBE_MARGIN_MM = 65.0
_VOLUME_ARCH_PROBE_TARGET_STEP_MM = 1.0
_VOLUME_ARCH_PROBE_DIST_SCALE = 1.5
_SURFACE_CROP_MARGIN_MM = 25.0
_ENAMEL_PROBE_RADIUS_MM = 1.5
_BG_PROBE_RADIUS_MM = 3.0
_METAL_HALO_MM = 0.9
_VOLUME_SMOOTH_SIGMA_MM = 0.15
_LOO_OUTLIER_FLOOR_MM = 4.0
_LOO_OUTLIER_IMPROVEMENT = 0.50
_LOO_OUTLIER_SIGMA_RATIO = 7.0
_LOO_MIN_KEPT = 4
_PRE_ICP_GROSS_SCALE_DEV = 0.35
_MULTISTART_TRIGGER_FITNESS = 0.85
_MULTISTART_TRIGGER_RMS_MM = 0.25
_MULTISTART_ANGLES_DEG: tuple[tuple[int, float], ...] = (
    (2, 10.0),
    (2, -10.0),
    (0, 8.0),
    (0, -8.0),
    (1, 8.0),
    (1, -8.0),
)
_SURFACE_SCALE_MAX_DIST_MM = 3.0
_SURFACE_SCALE_ITERS = 5
_SURFACE_SCALE_MIN_INLIERS = 30
_SURFACE_SCALE_MAX_COND = 50.0
_SURFACE_SCALE_MAX_STEP = 0.25
_SURFACE_SCALE_CONV_TOL = 1e-5
_SURFACE_SCALE_LM_CONSISTENCY_DEV = 0.20
_SURFACE_SCALE_TRUST_MAX_RMS_MM = 0.35
_SURFACE_SCALE_MAX_TRUST_RMS_MM = 0.50
_ANISO_TAN_LIMIT_MIN_MM = 0.45
_VOLUME_CROWN_MIN_GRAD_FRAC = 0.45
_VOLUME_CROWN_MIN_KEEP_FRAC = 0.40
_ANISO_SCALE_ITERS = 6
_ANISO_SCALE_MAX_COND = 80.0
_ANISO_SCHUR_MAX_COND = 80.0
_ANISO_SCHUR_S6_MIN_OBS = 0.012
_ANISO_SCHUR_S3_MIN_OBS = 0.020
_ANISO_RECIPROCAL_TIE_TOL = 1e-11
_ANISO_MIN_OBSERVABLE_STD_MM = 0.15
_ANISO_SCALE_MAX_STEP_NORM = 0.60
_ANISO_SCALE_MIN_DET = 0.20
_ANISO_MIN_AXIS_STD_MM = 4.0
_SUPPLIED_SE3_FRO_TOL = 1e-9
_CHIRALITY_LM_DEGENERATE_RATIO = 1e-6
_CHIRALITY_TRIGGER_RMS_MM = 0.20
_CHIRALITY_TRIGGER_P95_MM = 0.40
_CHIRALITY_TRIGGER_MIN_FITNESS = 0.85
_CHIRALITY_PROBE_SKIP_RATIO = 0.96
_CHIRALITY_EFF_RMS_RATIO = 0.93
_CHIRALITY_MIN_QUAD_DROP_MM = 0.12
_CHIRALITY_MIN_REFL_FITNESS = 0.30
_CHIRALITY_MIN_REFL_FITNESS_FRAC = 0.85


# ---------------------------------------------------------------------------
# Kiểm tra đầu vào & cấu hình (fail closed)
# ---------------------------------------------------------------------------
def _is_bool(value: object) -> bool:
    return isinstance(value, (bool, np.bool_))


def _require_finite_float(value: object, name: str) -> float:
    if _is_bool(value) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise RegistrationError(f"{name} phải là số thực hữu hạn (không nhận bool), nhận {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise RegistrationError(f"{name} phải hữu hạn, nhận {value!r}")
    return out


def _require_strict_int(value: object, name: str) -> int:
    if _is_bool(value) or not isinstance(value, (int, np.integer)):
        raise RegistrationError(f"{name} phải là số nguyên (không nhận bool), nhận {value!r}")
    return int(value)


def _try_finite_float(value: object) -> float | None:
    if value is None or _is_bool(value):
        return None
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    out = float(value)
    return out if math.isfinite(out) else None


def _try_strict_int(value: object) -> int | None:
    if value is None or _is_bool(value):
        return None
    if not isinstance(value, (int, np.integer)):
        return None
    return int(value)


def _validate_config(config: RegistrationConfig) -> None:
    if not isinstance(config, RegistrationConfig):
        raise RegistrationError(f"config phải là RegistrationConfig, nhận {type(config).__name__}")

    max_tre = _require_finite_float(config.max_heldout_tre_mm, "config.max_heldout_tre_mm")
    max_rms = _require_finite_float(config.max_surface_rms_mm, "config.max_surface_rms_mm")
    min_fit = _require_finite_float(config.min_icp_fitness, "config.min_icp_fitness")
    max_drift = _require_finite_float(config.max_landmark_drift_mm, "config.max_landmark_drift_mm")
    min_pairs = _require_strict_int(config.min_landmark_pairs, "config.min_landmark_pairs")
    min_spread = _require_finite_float(config.min_landmark_spread_ratio, "config.min_landmark_spread_ratio")
    max_scale = _require_finite_float(config.max_scale_deviation, "config.max_scale_deviation")
    min_teeth = _require_strict_int(config.min_reference_teeth, "config.min_reference_teeth")

    if max_tre < 0.0:
        raise RegistrationError(f"config.max_heldout_tre_mm phải >= 0, nhận {max_tre}")
    if max_rms < 0.0:
        raise RegistrationError(f"config.max_surface_rms_mm phải >= 0, nhận {max_rms}")
    if not (0.0 < min_fit <= 1.0):
        raise RegistrationError(f"config.min_icp_fitness phải thuộc (0, 1], nhận {min_fit}")
    if max_drift < 0.0:
        raise RegistrationError(f"config.max_landmark_drift_mm phải >= 0, nhận {max_drift}")
    if min_pairs < 3:
        raise RegistrationError(f"config.min_landmark_pairs phải >= 3, nhận {min_pairs}")
    if not (0.0 < min_spread <= 1.0):
        raise RegistrationError(f"config.min_landmark_spread_ratio phải thuộc (0, 1], nhận {min_spread}")
    if max_scale < 0.0:
        raise RegistrationError(f"config.max_scale_deviation phải >= 0, nhận {max_scale}")
    if min_teeth < 1:
        raise RegistrationError(f"config.min_reference_teeth phải >= 1, nhận {min_teeth}")


def _reject_bool_or_masked_pose_tree(value: object, name: str, _depth: int = 0) -> None:
    """Recursively reject booleans and MaskedArrays (including nested rows/elements) in supplied poses."""
    if _is_bool(value) or np.ma.isMaskedArray(value):
        raise RegistrationError(f"{name} không được có kiểu bool hoặc masked")
    if isinstance(value, np.ndarray):
        if value.dtype == bool:
            raise RegistrationError(f"{name} không được có kiểu bool hoặc masked")
        if value.dtype == object:
            if _depth > 3 or value.size > 16:
                raise RegistrationError(f"{name} không phải ma trận 4x4 hợp lệ")
            for item in value.flat:
                _reject_bool_or_masked_pose_tree(item, name, _depth + 1)
        return
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if _depth >= 3 or len(value) > 16:
            raise RegistrationError(f"{name} không phải ma trận 4x4 hợp lệ")
        for item in value:
            _reject_bool_or_masked_pose_tree(item, name, _depth + 1)


def _validate_supplied_pose(value: object, name: str) -> np.ndarray:
    """Validate an externally supplied 4x4 SE(3) pose fail-closed (consistent with reg_p2v._rigid)."""
    _reject_bool_or_masked_pose_tree(value, name)
    if not isinstance(value, np.ndarray):
        try:
            raw_obj = np.asarray(value, dtype=object)
        except (TypeError, ValueError) as exc:
            raise RegistrationError(f"{name} không phải ma trận 4x4 hợp lệ: {exc}") from exc
        for item in raw_obj.flat:
            if _is_bool(item) or np.ma.isMaskedArray(item):
                raise RegistrationError(f"{name} không được chứa phần tử bool hoặc masked")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RegistrationError(f"{name} không phải ma trận 4x4 hợp lệ: {exc}") from exc
    if np.ma.isMaskedArray(raw) or raw.dtype == bool or raw.dtype.kind not in "iuf":
        raise RegistrationError(f"{name} phải là ma trận số thực 4x4, nhận dtype={raw.dtype}")
    try:
        mat = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise RegistrationError(f"{name} không chuyển được sang float64: {exc}") from exc
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        raise RegistrationError(f"{name} phải là ma trận 4x4 hữu hạn")
    if not np.array_equal(mat[3], [0.0, 0.0, 0.0, 1.0]):
        raise RegistrationError(f"{name} phải có hàng cuối chính xác [0, 0, 0, 1]")
    rot = mat[:3, :3]
    with np.errstate(over="ignore", invalid="ignore"):
        fro_err = float(np.linalg.norm(rot.T @ rot - np.eye(3, dtype=np.float64), ord="fro"))
        det_r = float(np.linalg.det(rot))
    if (
        not math.isfinite(fro_err)
        or fro_err > _SUPPLIED_SE3_FRO_TOL
        or not math.isfinite(det_r)
        or det_r <= 0.0
        or abs(det_r - 1.0) > _SUPPLIED_SE3_FRO_TOL
    ):
        raise RegistrationError(f"{name} không phải phép biến đổi cứng SE(3) (có scale/shear hoặc phản chiếu)")
    try:
        assert_rigid(mat, tol=_SUPPLIED_SE3_FRO_TOL, name=name)
    except FrameError as exc:
        raise RegistrationError(str(exc)) from exc
    return mat.copy()


def _validate_points(arr: object, name: str, *, min_count: int = 1) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == bool:
        raise RegistrationError(f"{name} không được có kiểu bool")
    try:
        pts = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RegistrationError(f"{name} không thể chuyển sang float64: {exc}") from exc
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise RegistrationError(f"{name} phải có shape (N, 3), nhận {pts.shape}")
    if len(pts) < min_count:
        raise RegistrationError(f"{name} cần ít nhất {min_count} điểm, nhận {len(pts)}")
    if not np.all(np.isfinite(pts)):
        raise RegistrationError(f"{name} chứa NaN hoặc Inf")
    return pts


def _validate_mesh(vertices: object, faces: object, name: str) -> tuple[np.ndarray, np.ndarray]:
    verts = _validate_points(vertices, f"{name}_vertices", min_count=3)
    raw_f = np.asarray(faces)
    if raw_f.ndim != 2 or raw_f.shape[1] != 3:
        raise RegistrationError(f"{name}_faces phải có shape (M, 3), nhận {raw_f.shape}")
    if len(raw_f) < 1:
        raise RegistrationError(f"{name}_faces rỗng")
    if raw_f.dtype == bool or not np.issubdtype(raw_f.dtype, np.integer):
        raise RegistrationError(f"{name}_faces phải có kiểu số nguyên, nhận dtype={raw_f.dtype}")
    f_arr = raw_f.astype(np.int64, copy=False)
    if int(f_arr.min()) < 0 or int(f_arr.max()) >= len(verts):
        raise RegistrationError(f"Chỉ số đỉnh trong {name}_faces vượt ngoài [0, {len(verts) - 1}]")
    return verts, f_arr


def _validate_volume(vol: Volume) -> tuple[np.ndarray, tuple[float, float, float]]:
    if not isinstance(vol, Volume):
        raise RegistrationError("cbct_volume không phải Volume hợp lệ")
    data = vol.data
    if not isinstance(data, np.ndarray) or np.ma.isMaskedArray(data) or data.ndim != 3:
        raise RegistrationError("Volume.data phải là mảng numpy 3D [k, j, i]")
    if data.dtype == bool or not np.issubdtype(data.dtype, np.number):
        raise RegistrationError(f"Volume.data phải có kiểu số, nhận dtype={data.dtype}")
    if min(data.shape) < 2:
        raise RegistrationError(f"Volume.data quá nhỏ: shape={data.shape}")

    if not isinstance(vol.affine, np.ndarray):
        raw_obj = np.asarray(vol.affine, dtype=object)
        if any(_is_bool(x) for x in raw_obj.flat):
            raise RegistrationError("Volume.affine không được có kiểu bool")
    raw_aff = np.asarray(vol.affine)
    if raw_aff.dtype == bool or np.ma.isMaskedArray(vol.affine):
        raise RegistrationError("Volume.affine không được có kiểu bool hoặc masked")
    try:
        aff = validate_voxel_affine(vol.affine, name="Volume.affine")
    except GeometryError as exc:
        raise RegistrationError(str(exc)) from exc

    if not isinstance(vol.spacing, (tuple, list, np.ndarray)) or len(vol.spacing) != 3:
        raise RegistrationError("Volume.spacing phải gồm 3 thành phần (sx, sy, sz)")
    sx = _require_finite_float(vol.spacing[0], "Volume.spacing[0]")
    sy = _require_finite_float(vol.spacing[1], "Volume.spacing[1]")
    sz = _require_finite_float(vol.spacing[2], "Volume.spacing[2]")
    if sx <= 0.0 or sy <= 0.0 or sz <= 0.0:
        raise RegistrationError(f"Volume.spacing phải > 0, nhận {(sx, sy, sz)}")

    sp = (sx, sy, sz)
    sp_col = tuple(float(x) for x in np.linalg.norm(aff[:3, :3], axis=0))
    if any(abs(sp[i] - sp_col[i]) > _VOLUME_SPACING_TOL_MM for i in range(3)):
        raise RegistrationError(
            f"Volume.spacing {sp} không khớp độ dài cột của Volume.affine {sp_col}"
        )

    if vol.provenance is not None and not isinstance(vol.provenance, Mapping):
        raise RegistrationError("Volume.provenance phải là mapping hoặc None")
    if isinstance(vol.provenance, Mapping) and "frame" in vol.provenance:
        vframe = vol.provenance["frame"]
        if not isinstance(vframe, str) or vframe not in _VALID_VOLUME_FRAMES:
            raise RegistrationError(
                f"Volume.provenance['frame']: hệ tọa độ không phải CBCT_LPS/DICOM LPS, nhận {vframe!r}"
            )
    return aff, sp


def _distinct_point_mask(points: np.ndarray, *, tol_mm: float = _COINCIDENT_LANDMARK_MM) -> np.ndarray:
    """Keep the first of coincident 3D samples within ``tol_mm`` (deterministic)."""
    n = len(points)
    if n <= 1:
        return np.ones(n, dtype=bool)
    tree = cKDTree(points)
    keep = np.ones(n, dtype=bool)
    counts = tree.query_ball_point(points, tol_mm, return_length=True)
    for i in np.flatnonzero(counts > 1):
        if keep[i]:
            keep[tree.query_ball_point(points[i], tol_mm)] = False
            keep[i] = True
    return keep


def _has_point_overlap(
    a: np.ndarray,
    b: np.ndarray,
    *,
    tol_mm: float = _COINCIDENT_LANDMARK_MM,
) -> bool:
    """Return True if any point in ``a`` lies within ``tol_mm`` of any point in ``b``."""
    if len(a) == 0 or len(b) == 0:
        return False
    dists, _ = cKDTree(b).query(a, k=1)
    return bool(np.any(dists <= tol_mm))


# ---------------------------------------------------------------------------
# Hình học SE(3), pháp tuyến & phân tích landmark
# ---------------------------------------------------------------------------
def _compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Tính pháp tuyến đỉnh có trọng số diện tích tam giác (thuần numpy)."""
    normals = np.zeros_like(vertices, dtype=np.float64)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    face_n = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, faces[:, 0], face_n)
    np.add.at(normals, faces[:, 1], face_n)
    np.add.at(normals, faces[:, 2], face_n)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    valid = norms[:, 0] > 1e-12
    normals[valid] /= norms[valid]
    return normals


def _orthonormalize_se3(mat: np.ndarray, *, name: str = "transform") -> np.ndarray:
    """Chiếu phần xoay về SO(3) (det=+1) bằng SVD phân cực và kiểm chứng qua assert_rigid."""
    if not np.all(np.isfinite(mat)):
        raise RegistrationError(f"{name} chứa giá trị không hữu hạn")
    out = np.eye(4, dtype=np.float64)
    u, _, vt = np.linalg.svd(mat[:3, :3])
    d = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    out[:3, :3] = r
    out[:3, 3] = mat[:3, 3]
    assert_rigid(out, name=name)
    return out


def _landmark_spread_ratio(pts: np.ndarray) -> float:
    """Tỉ số giá trị kỳ dị σ₂ / σ₁ của tập điểm đã quy tâm."""
    if len(pts) < 3:
        return 0.0
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(centered, full_matrices=False)
    if len(sv) < 2 or sv[0] <= 1e-12:
        return 0.0
    return float(sv[1] / sv[0])


def _rms_radius(pts: np.ndarray) -> float:
    """Bán kính RMS của tập điểm quanh trọng tâm."""
    if len(pts) < 2:
        return 0.0
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    return float(np.sqrt(np.mean(np.sum(centered ** 2, axis=1))))


def _relative_landmark_extent_ratio(
    fit_ios: np.ndarray,
    ios_pts: np.ndarray,
    fit_cbct: np.ndarray,
    target_pts: np.ndarray,
) -> float | None:
    """Tỉ số bán kính trải của landmark so với bề mặt IOS và bề mặt mục tiêu CBCT."""
    if len(fit_ios) < 2 or len(ios_pts) < 3 or len(fit_cbct) < 2 or len(target_pts) < 3:
        return None
    r_ios = _rms_radius(ios_pts)
    r_dst = _rms_radius(target_pts)
    if r_ios <= 1e-9 or r_dst <= 1e-9:
        return None
    ratio_ios = _rms_radius(fit_ios) / r_ios
    ratio_cbct = _rms_radius(fit_cbct) / r_dst
    ratio = min(ratio_ios, ratio_cbct)
    if not math.isfinite(ratio):
        return None
    return float(min(1.0, max(0.0, ratio)))


def _compute_target_coverage_ratio(
    ios_pts_final: np.ndarray,
    ios_normals_final: np.ndarray,
    target_pts: np.ndarray,
    target_normals: np.ndarray,
    normal_sign: float,
    *,
    max_dist_mm: float = _ICP_FINAL_MAX_DIST_MM,
) -> tuple[float | None, float | None, float | None]:
    """Đo độ phủ ngược bề mặt CBCT -> IOS gia trọng đòn bẩy không gian: ``(effective, raw, extent)``."""
    if len(ios_pts_final) < 3 or len(target_pts) < 3:
        return None, None, None
    if len(target_pts) > _ICP_MAX_WORKING_PTS:
        step = max(1, len(target_pts) // _ICP_MAX_WORKING_PTS)
        eval_pts = target_pts[::step]
        eval_nrm = target_normals[::step]
    else:
        eval_pts = target_pts
        eval_nrm = target_normals
    ios_tree = cKDTree(ios_pts_final)
    dists, idx = ios_tree.query(eval_pts, k=1)
    cos_ang = np.einsum("ij,ij->i", ios_normals_final[idx], normal_sign * eval_nrm)
    inliers = (dists < float(max_dist_mm)) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
    n_in = int(np.sum(inliers))
    raw_cov = float(n_in) / float(len(eval_pts))
    r_all = _rms_radius(eval_pts)
    if n_in < 3 or r_all <= 1e-9:
        matched_ext = 0.0
    else:
        matched_ext = float(min(1.0, max(0.0, _rms_radius(eval_pts[inliers]) / r_all)))
    eff_cov = float(raw_cov * matched_ext)
    return eff_cov, raw_cov, matched_ext


def _kabsch_se3(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Khớp cứng SE(3) (Kabsch có trọng số tùy chọn) với det(R)=+1."""
    if weights is None:
        src_mean = np.mean(src, axis=0)
        dst_mean = np.mean(dst, axis=0)
        src_c = src - src_mean
        dst_c = dst - dst_mean
        cov = src_c.T @ dst_c
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-15:
            return np.eye(4, dtype=np.float64)
        wn = w / w_sum
        src_mean = np.sum(src * wn[:, None], axis=0)
        dst_mean = np.sum(dst * wn[:, None], axis=0)
        src_c = src - src_mean
        dst_c = dst - dst_mean
        cov = (src_c * wn[:, None]).T @ dst_c

    u, _, vt = np.linalg.svd(cov)
    d = 1.0 if float(np.linalg.det(vt.T @ u.T)) >= 0.0 else -1.0
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    t = dst_mean - r @ src_mean
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r
    mat[:3, 3] = t
    return _orthonormalize_se3(mat, name="kabsch_se3")


def _rms_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


@dataclass(frozen=True)
class ToothCenters:
    """One row per permanent tooth. Keep IDs separate to detect duplicate labels."""

    fdi: tuple[int, ...]
    points: np.ndarray


def tooth_initial_pose(
    ios: ToothCenters, cbct: ToothCenters, *, jaw: str, config: RegistrationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Match complete FDI sets before crop. Return SE(3) and pairs in IOS order."""
    _validate_config(config)
    if jaw not in ("upper", "lower"):
        raise RegistrationError("Expected upper or lower jaw")

    def checked(data: ToothCenters, name: str):
        if not isinstance(data, ToothCenters) or not isinstance(data.fdi, (list, tuple)):
            raise RegistrationError(f"{name}: missing FDI labels")
        points = _validate_points(data.points, name, min_count=max(3, config.min_landmark_pairs))
        ids = tuple(_require_strict_int(i, "FDI") for i in data.fdi)
        if len(ids) != len(points) or len(set(ids)) != len(ids):
            raise RegistrationError(f"{name}: missing or duplicate FDI labels")
        quadrants = (1, 2) if jaw == "upper" else (3, 4)
        if any(i // 10 not in quadrants or not 1 <= i % 10 <= 8 for i in ids):
            raise RegistrationError(f"{name}: invalid FDI or wrong jaw")
        if not _distinct_point_mask(points).all():
            raise RegistrationError(f"{name}: duplicate centers")
        return ids, points

    ids, src = checked(ios, "ios")
    other, dst = checked(cbct, "cbct")
    if set(ids) != set(other):
        raise RegistrationError("IOS/CBCT FDI mismatch")
    dst = dst[[other.index(i) for i in ids]]
    det, scale, spread = _analyze_landmarks(src, dst)
    if (det <= 0 or not math.isfinite(det) or scale is None
            or max(scale, 1 / scale) - 1 > config.max_scale_deviation
            or spread < config.min_landmark_spread_ratio
            or np.linalg.matrix_rank((src - src.mean(0)).T @ (dst - dst.mean(0))) < 2):
        raise RegistrationError("Degenerate, mirrored or inconsistent tooth centers")
    pose = _kabsch_se3(src, dst)
    if _landmarks_chirality_degenerate(src, dst):
        # For planar FDI seeds assume the two arches face the same way.
        # In-plane yaw preserves the normal, even at 180 degrees. A mirror
        # can fit with zero residual and det +1 only by flipping it over.
        normal = np.linalg.svd(src - src.mean(0), full_matrices=False)[2][-1]
        if normal @ pose[:3, :3] @ normal <= 0:
            raise _AmbiguousToothPose("Ambiguous planar tooth orientation")
    # A bad label must not disappear through leave-one-out or a mean residual.
    if np.max(np.linalg.norm(apply_transform(pose, src) - dst, axis=1)) > config.max_landmark_drift_mm:
        raise RegistrationError("Inconsistent tooth correspondence")
    return pose, src, dst


def rotation_penalty(initial: np.ndarray, pose: np.ndarray, *, threshold_deg: float) -> float:
    """BSR 140b6a810/140b6a910 multiplicative cost weight, independent of QC.

    140b6bb90 selects either 3 or 15 degrees. The call at 140b6b70c passes
    (pi, threshold, abs(angle)) to smoothstep. The multiplier rises from 1
    to 2. Report both modes because a bad seed can bias the score.
    """
    if _require_finite_float(threshold_deg, "threshold_deg") not in (3., 15.):
        raise RegistrationError("Expected an observed 3 or 15 degree threshold")
    assert_rigid(initial, name="initial")
    assert_rigid(pose, name="pose")
    angle = Rotation.from_matrix(pose[:3, :3] @ initial[:3, :3].T).magnitude()
    limit = math.radians(threshold_deg)
    if angle <= limit:
        return 1.0
    u = (angle - math.pi) / (limit - math.pi)
    return 2.0 - u * u * (3.0 - 2.0 * u)


def _scanbody_scores(h: np.ndarray, boundary: np.ndarray) -> np.ndarray:
    """Worker 140046d60. The longest loop participates as zero in BOTH ranks."""
    h = np.array(h, dtype=float, copy=True)
    if h.ndim != 1 or not h.size or not np.isfinite(h).all():
        raise RegistrationError("Invalid signed curvature")
    h[boundary] = 0.0
    ranks = [int(0.05 * len(h)), int(0.95 * len(h))]
    if ranks[0] == 0:
        # Otherwise a single negative extreme can promote flat vertices.
        raise RegistrationError("Insufficient samples for scanbody curvature ranks")
    a, b = np.partition(h, ranks)[ranks]
    if not b > a:
        raise RegistrationError("Indeterminate scanbody curvature ranks")
    s = 2 * (np.clip(h, a, b) - a) / (b - a) - 1
    s[boundary] = 0.0
    return s


def _scanbody_score_mask(scores: np.ndarray) -> np.ndarray:
    return (scores >= 0.60) & (scores <= 0.95)


def _scanbody_geometry(v: np.ndarray, f: np.ndarray):
    from .mesh_ops import _build_edge_table, _pinch_vertices

    et = _build_edge_table(f, len(v))
    start = et.group_start[et.group_count == 2]
    left, right = et.order[start], et.order[start + 1]
    if np.any(et.group_count > 2) or np.any(et.a[left] == et.a[right]):
        raise RegistrationError("Non-manifold or inconsistent scanbody winding")
    face = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    length = np.linalg.norm(face, axis=1)
    if np.any(length <= 0) or len(np.unique(f)) != len(v):
        raise RegistrationError("Degenerate or unreferenced scanbody geometry")
    if _pinch_vertices(f, et, len(v)).any():
        raise RegistrationError("Non-manifold scanbody vertex")
    return et, left, right, face / length[:, None]


def _scanbody_target_scores(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Signed projection on A, using mixed Voronoi mass for Worker 14003bbe0."""
    from .margin_line import _corner_geometry, _vertex_areas
    from .mesh_ops import _cotangent_weights, _trace_boundary_loops

    et, _, _, _ = _scanbody_geometry(v, f)
    loops = _trace_boundary_loops(v, et)
    if any(not lp.simple or not lp.closed for lp in loops):
        raise RegistrationError("Invalid scanbody boundary")
    boundary = max(loops, key=lambda lp: lp.n_edges).vertices if loops else np.empty(0, int)
    cot, cross, _ = _corner_geometry(v, f)
    area = _vertex_areas(v, f, cot, cross, "meyer_mixed")
    normals = _compute_vertex_normals(v, f)
    if np.any(area <= 0) or np.any(np.linalg.norm(normals, axis=1) < 0.5):
        raise RegistrationError("Undefined scanbody area or normal")
    weights = _cotangent_weights(v, f, clamp_negative=False)
    x = v - v.mean(0)
    lv = weights @ x - np.asarray(weights.sum(axis=1)) * x
    h = -0.5 * np.einsum("ij,ij->i", normals, lv) / (area + 1e-8)
    return _scanbody_scores(h, boundary)


def _scanbody_source_edges(v: np.ndarray, f: np.ndarray) -> tuple[np.ndarray, float]:
    """Worker 140048c30. Interior edges strictly above 40°, voxel step from B."""
    et, left, right, normals = _scanbody_geometry(v, f)
    dot = np.einsum("ij,ij->i", normals[left // 3], normals[right // 3])
    sharp = left[np.arccos(np.clip(dot, -1, 1)) > math.radians(40)]
    ids = np.unique(np.concatenate([et.a[sharp], et.b[sharp]]))
    edges = et.unique_edges()
    mean_length = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1).mean()
    return ids, float(np.float32(0.6)) * float(mean_length)


def _analyze_landmarks(
    src: np.ndarray,
    dst: np.ndarray,
) -> tuple[float, float | None, float]:
    """Đo định thức trực giao không ràng buộc, tỷ lệ Umeyama (d_cbct/d_ios) và độ trải SVD."""
    spread = min(_landmark_spread_ratio(src), _landmark_spread_ratio(dst))
    if len(src) < 3:
        return float("nan"), None, spread

    src_c = src - np.mean(src, axis=0, keepdims=True)
    dst_c = dst - np.mean(dst, axis=0, keepdims=True)
    src_var = float(np.sum(src_c ** 2))
    if src_var <= 1e-24:
        return float("nan"), None, spread

    cov = src_c.T @ dst_c
    u, sv, vt = np.linalg.svd(cov)
    r_unc = vt.T @ u.T
    det_unc = float(np.linalg.det(r_unc))

    # Nếu tập điểm suy biến phẳng hoàn toàn (rank <= 2), dấu định thức của thành phần nullspace
    # không phản ánh phản chiếu 3D; chuẩn hóa về +1.0 để tránh báo nhầm phản chiếu, và giao
    # phần thẩm định chirality 3D cho bước kiểm bề mặt hậu ICP.
    if sv[0] <= 1e-12 or sv[2] <= 1e-10 * sv[0]:
        det_unc = 1.0

    d_sign = 1.0 if det_unc >= 0.0 else -1.0
    s_diag = np.array([1.0, 1.0, d_sign], dtype=np.float64)
    estimated_scale = float(np.sum(sv * s_diag) / src_var)
    if not math.isfinite(estimated_scale) or estimated_scale <= 0.0:
        return det_unc, None, spread
    return det_unc, estimated_scale, spread


def _landmarks_chirality_degenerate(src: np.ndarray, dst: np.ndarray) -> bool:
    """Trả True nếu tập cặp landmark suy biến đồng phẳng / thiếu hạng 3D để kết luận chirality."""
    if len(src) < 4:
        return True
    src_c = src - np.mean(src, axis=0, keepdims=True)
    dst_c = dst - np.mean(dst, axis=0, keepdims=True)
    sv = np.linalg.svd(src_c.T @ dst_c, compute_uv=False)
    return bool(len(sv) < 3 or sv[0] <= 1e-12 or sv[2] <= _CHIRALITY_LM_DEGENERATE_RATIO * sv[0])


def _fit_initial_kabsch_with_loo(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    min_keep: int,
    min_spread_ratio: float,
) -> np.ndarray:
    """Khởi tạo cứng SE(3) theo Kabsch có lọc outlier leave-one-out kiểu AREG."""
    return _fit_with_indices(src, dst, min_keep=min_keep, min_spread_ratio=min_spread_ratio)[0]


def _fit_with_indices(
    src: np.ndarray, dst: np.ndarray, *, min_keep: int, min_spread_ratio: float,
) -> tuple[np.ndarray, list[int]]:
    keep = list(range(len(src)))
    floor_keep = max(_LOO_MIN_KEPT, min_keep)
    t_mat = _kabsch_se3(src[keep], dst[keep])

    while len(keep) > floor_keep:
        pred = apply_transform(t_mat, src[keep])
        res = np.linalg.norm(pred - dst[keep], axis=1)
        rms = float(np.sqrt(np.mean(res ** 2)))
        if rms <= 1e-9:
            break

        best_pos = -1
        best_rms = rms
        best_loo_err = 0.0
        best_mat = t_mat
        for pos in range(len(keep)):
            cand = keep[:pos] + keep[pos + 1 :]
            if min(_landmark_spread_ratio(src[cand]), _landmark_spread_ratio(dst[cand])) < min_spread_ratio:
                continue
            cand_mat = _kabsch_se3(src[cand], dst[cand])
            cand_pred = apply_transform(cand_mat, src[cand])
            cand_rms = _rms_distance(cand_pred, dst[cand])
            if cand_rms < best_rms:
                best_rms = cand_rms
                best_pos = pos
                best_mat = cand_mat
                # Dùng sai số dự đoán ngoài mẫu (LOO residual) để tránh hiệu ứng che khuất do đòn bẩy cao
                dropped_idx = keep[pos]
                loo_pred = apply_transform(cand_mat, src[dropped_idx : dropped_idx + 1])[0]
                best_loo_err = float(np.linalg.norm(loo_pred - dst[dropped_idx]))

        if (
            best_pos >= 0
            and best_loo_err > _LOO_OUTLIER_FLOOR_MM
            and best_rms <= _LOO_OUTLIER_IMPROVEMENT * rms
            and best_loo_err >= _LOO_OUTLIER_SIGMA_RATIO * max(best_rms, 0.1)
        ):
            keep.pop(best_pos)
            t_mat = best_mat
        else:
            break

    return _orthonormalize_se3(t_mat, name="T_init"), keep


def _best_loo_kabsch_candidate(
    src: np.ndarray,
    dst: np.ndarray,
    *,
    min_keep: int,
    min_spread_ratio: float,
) -> np.ndarray | None:
    """Trả về ứng viên Kabsch bỏ 1 mốc có RMS nhỏ nhất (chỉ dùng cho multi-start dự phòng)."""
    floor_keep = max(_LOO_MIN_KEPT, min_keep)
    if len(src) <= floor_keep:
        return None
    best_rms = float("inf")
    best_mat: np.ndarray | None = None
    for pos in range(len(src)):
        cand = [i for i in range(len(src)) if i != pos]
        if min(_landmark_spread_ratio(src[cand]), _landmark_spread_ratio(dst[cand])) < min_spread_ratio:
            continue
        cand_mat = _kabsch_se3(src[cand], dst[cand])
        cand_rms = _rms_distance(apply_transform(cand_mat, src[cand]), dst[cand])
        if cand_rms < best_rms:
            best_rms = cand_rms
            best_mat = cand_mat
    return best_mat


# ---------------------------------------------------------------------------
# Cắt ROI CBCT & trích bề mặt răng bất biến dịch chuyển/tỷ lệ cường độ
# ---------------------------------------------------------------------------
def _crop_volume_roi(
    vol: Volume,
    vol_affine: np.ndarray,
    points_lps: np.ndarray,
    *,
    margin_mm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Cắt mảng ROI float32 quanh hộp bao ``points_lps ± margin_mm`` (không cấp phát toàn volume)."""
    nk, nj, ni = vol.data.shape
    p_min = np.min(points_lps, axis=0) - float(margin_mm)
    p_max = np.max(points_lps, axis=0) + float(margin_mm)

    corners = np.array(
        [
            [x, y, z]
            for x in (p_min[0], p_max[0])
            for y in (p_min[1], p_max[1])
            for z in (p_min[2], p_max[2])
        ],
        dtype=np.float64,
    )
    inv_aff = np.linalg.inv(vol_affine)
    corners_h = np.c_[corners, np.ones(len(corners), dtype=np.float64)]
    corners_ijk = (inv_aff @ corners_h.T).T[:, :3]

    i_min = max(0, int(math.floor(float(np.min(corners_ijk[:, 0])))))
    i_max = min(ni, int(math.ceil(float(np.max(corners_ijk[:, 0])))) + 1)
    j_min = max(0, int(math.floor(float(np.min(corners_ijk[:, 1])))))
    j_max = min(nj, int(math.ceil(float(np.max(corners_ijk[:, 1])))) + 1)
    k_min = max(0, int(math.floor(float(np.min(corners_ijk[:, 2])))))
    k_max = min(nk, int(math.ceil(float(np.max(corners_ijk[:, 2])))) + 1)

    if (i_max - i_min) < 3 or (j_max - j_min) < 3 or (k_max - k_min) < 3:
        raise RegistrationError("Vùng ROI quanh landmark/IOS nằm ngoài FOV của volume CBCT")

    roi = np.asarray(vol.data[k_min:k_max, j_min:j_max, i_min:i_max], dtype=np.float32)
    if not np.all(np.isfinite(roi)):
        raise RegistrationError("Volume CBCT chứa giá trị NaN hoặc Inf trong vùng ROI")

    roi_affine = vol_affine.copy()
    offset_ijk = np.array([float(i_min), float(j_min), float(k_min), 1.0], dtype=np.float64)
    roi_affine[:3, 3] = (vol_affine @ offset_ijk)[:3]
    return roi, roi_affine


def _build_ellipsoid_struct(spacing: tuple[float, float, float], radius_mm: float) -> np.ndarray:
    """Tạo phần tử cấu trúc 3D hình cầu bán kính vật lý ``radius_mm`` theo thứ tự trục (k, j, i)."""
    sx, sy, sz = spacing
    rk = max(1, int(math.ceil(radius_mm / sz)))
    rj = max(1, int(math.ceil(radius_mm / sy)))
    ri = max(1, int(math.ceil(radius_mm / sx)))
    zk, yj, xi = np.ogrid[-rk : rk + 1, -rj : rj + 1, -ri : ri + 1]
    dist2 = (zk * sz) ** 2 + (yj * sy) ** 2 + (xi * sx) ** 2
    struct = dist2 <= (radius_mm ** 2 + 1e-9)
    struct[rk, rj, ri] = True
    return struct


def _estimate_levels(
    roi: np.ndarray,
    roi_affine: np.ndarray,
    spacing: tuple[float, float, float],
    fit_landmarks_cbct: np.ndarray,
    metal_gray_threshold: float | None,
) -> tuple[float, float, float] | None:
    """Ước lượng mức isosurface men răng và ngưỡng kim loại bất biến dịch chuyển/tỷ lệ cường độ.

    Không hardcode bất kỳ hằng số HU hay giá trị xám cố định nào (vd 3000, 400, -300..300).
    Trả về ``(iso_level, enamel_est, metal_cutoff)`` hoặc
    ``None`` nếu không thể phân tách bề mặt men răng khỏi nền.
    """
    rk, rj, ri = roi.shape
    sx, sy, sz = spacing
    inv_aff = np.linalg.inv(roi_affine)
    lm_h = np.c_[fit_landmarks_cbct, np.ones(len(fit_landmarks_cbct), dtype=np.float64)]
    lm_ijk = (inv_aff @ lm_h.T).T[:, :3]

    r_hi_i = max(1, int(math.ceil(_ENAMEL_PROBE_RADIUS_MM / sx)))
    r_hi_j = max(1, int(math.ceil(_ENAMEL_PROBE_RADIUS_MM / sy)))
    r_hi_k = max(1, int(math.ceil(_ENAMEL_PROBE_RADIUS_MM / sz)))

    r_lo_i = max(2, int(math.ceil(_BG_PROBE_RADIUS_MM / sx)))
    r_lo_j = max(2, int(math.ceil(_BG_PROBE_RADIUS_MM / sy)))
    r_lo_k = max(2, int(math.ceil(_BG_PROBE_RADIUS_MM / sz)))

    hi_samples: list[float] = []
    lo_samples: list[float] = []
    for i_f, j_f, k_f in lm_ijk:
        ci = int(round(float(i_f)))
        cj = int(round(float(j_f)))
        ck = int(round(float(k_f)))
        if ci < 0 or ci >= ri or cj < 0 or cj >= rj or ck < 0 or ck >= rk:
            continue

        k0_hi, k1_hi = max(0, ck - r_hi_k), min(rk, ck + r_hi_k + 1)
        j0_hi, j1_hi = max(0, cj - r_hi_j), min(rj, cj + r_hi_j + 1)
        i0_hi, i1_hi = max(0, ci - r_hi_i), min(ri, ci + r_hi_i + 1)
        sub_hi = roi[k0_hi:k1_hi, j0_hi:j1_hi, i0_hi:i1_hi]
        if metal_gray_threshold is not None:
            sub_hi_metal = sub_hi >= metal_gray_threshold
            # Bỏ qua landmark nằm trực tiếp trên hoặc sát lõi kim loại khi ước lượng cường độ men
            if float(np.mean(sub_hi_metal)) > 0.10:
                continue
            sub_hi_vals = sub_hi[~sub_hi_metal]
        else:
            sub_hi_vals = sub_hi.ravel()
        if sub_hi_vals.size < 8:
            continue

        k0_lo, k1_lo = max(0, ck - r_lo_k), min(rk, ck + r_lo_k + 1)
        j0_lo, j1_lo = max(0, cj - r_lo_j), min(rj, cj + r_lo_j + 1)
        i0_lo, i1_lo = max(0, ci - r_lo_i), min(ri, ci + r_lo_i + 1)
        sub_lo = roi[k0_lo:k1_lo, j0_lo:j1_lo, i0_lo:i1_lo]
        if metal_gray_threshold is not None:
            sub_lo_vals = sub_lo[sub_lo < metal_gray_threshold]
        else:
            sub_lo_vals = sub_lo.ravel()
        if sub_lo_vals.size < 8:
            continue

        hi_samples.append(float(np.percentile(sub_hi_vals, 95)))
        lo_samples.append(float(np.percentile(sub_lo_vals, 25)))

    if not hi_samples:
        return None

    hi_arr = np.asarray(hi_samples, dtype=np.float64)
    lo_arr = np.asarray(lo_samples, dtype=np.float64)

    med_hi = float(np.median(hi_arr))
    med_lo = float(np.median(lo_arr))
    raw_contrast = med_hi - med_lo
    if raw_contrast <= 1e-6:
        return None

    # Loại bỏ các landmark probe rơi vào lõi kim loại cao bất thường so với trung vị men răng
    mad_hi = float(np.median(np.abs(hi_arr - med_hi)))
    clean_probe_cap = med_hi + max(0.30 * raw_contrast, 6.0 * 1.4826 * mad_hi)
    clean_lm = hi_arr <= clean_probe_cap
    if np.any(clean_lm):
        enamel_est = float(np.median(hi_arr[clean_lm]))
        bg_est = float(np.median(lo_arr[clean_lm]))
        enamel_mad = float(np.median(np.abs(hi_arr[clean_lm] - enamel_est)))
    else:
        enamel_est = med_hi
        bg_est = med_lo
        enamel_mad = mad_hi

    contrast = enamel_est - bg_est
    if contrast <= 1e-6:
        return None

    iso_level = 0.5 * (enamel_est + bg_est)

    if metal_gray_threshold is not None:
        metal_cutoff = metal_gray_threshold
    else:
        # Ngưỡng ngoại lai kim loại hoàn toàn bất biến theo phép biến đổi cường độ a*I + b (a > 0)
        metal_cutoff = float(enamel_est + max(0.30 * contrast, 6.0 * 1.4826 * enamel_mad))
    return iso_level, enamel_est, metal_cutoff


def _estimate_iso_and_metal_mask(
    roi: np.ndarray, roi_affine: np.ndarray, spacing: tuple[float, float, float],
    fit_landmarks_cbct: np.ndarray, metal_gray_threshold: float | None,
) -> tuple[float, float, float, np.ndarray, np.ndarray] | None:
    levels = _estimate_levels(roi, roi_affine, spacing, fit_landmarks_cbct, metal_gray_threshold)
    if levels is None:
        return None
    iso_level, enamel_est, metal_cutoff = levels
    metal_raw = roi >= metal_cutoff

    if np.any(metal_raw):
        halo_struct = _build_ellipsoid_struct(spacing, _METAL_HALO_MM)
        metal_dilated = binary_dilation(metal_raw, structure=halo_struct)
        valid_mask = ~metal_dilated
    else:
        valid_mask = np.ones(roi.shape, dtype=bool)

    return iso_level, enamel_est, metal_cutoff, metal_raw, valid_mask


def landmark_enamel_support(
    volume: Volume | None, fit_landmarks_cbct: np.ndarray, *,
    landmark_ids: tuple[str, ...] | None = None,
    target_teeth: LabelMap | None = None, opposing_teeth: LabelMap | None = None,
    metal_gray_threshold: float | None = None,
) -> tuple[LandmarkSupport, ...]:
    """Probe only fit landmarks on the acquisition grid (AREG_IOSCBCT, R-10 §4).

    Reuse the surface estimator's physical neighbourhoods and metal cutoff.
    When labels are available, require bright voxels of the intended jaw
    closer than the opposing jaw. Ties in a closed bite are ambiguous.
    """
    points = _validate_points(fit_landmarks_cbct, "fit_landmarks_cbct")
    ids = landmark_ids if landmark_ids is not None else tuple(str(i + 1) for i in range(len(points)))
    if (not isinstance(ids, (tuple, list)) or len(ids) != len(points)
            or any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids)):
        raise RegistrationError("ID landmark phải đủ, không rỗng và không trùng")
    if metal_gray_threshold is not None:
        metal_gray_threshold = _require_finite_float(metal_gray_threshold, "metal_gray_threshold")
    if volume is None:
        if target_teeth is not None or opposing_teeth is not None:
            raise RegistrationError("Thiếu volume CBCT để kiểm mặt nạ răng")
        return tuple(LandmarkSupport(i, "no_volume") for i in ids)

    affine, spacing = _validate_volume(volume)
    for mask in (target_teeth, opposing_teeth):
        if mask is not None:
            if not isinstance(mask, LabelMap) or mask.shape != volume.data.shape:
                raise RegistrationError("Mặt nạ răng phải là LabelMap chung lưới CBCT")
            try:
                assert_affine_matches(mask.affine, affine, "teeth")
            except GeometryError as exc:
                raise RegistrationError(str(exc)) from exc

    kji = volume.lps_to_index(points)[:, ::-1]
    shape = np.array(volume.data.shape)
    inside = np.all((kji >= 0) & (kji <= shape - 1), axis=1)
    levels = _estimate_levels(volume.data, affine, spacing, points[inside], metal_gray_threshold)
    radius = np.ceil(_ENAMEL_PROBE_RADIUS_MM / np.asarray(spacing[::-1])).astype(int)

    def probe(pos: np.ndarray) -> str:
        center = np.rint(pos).astype(int)
        lo = np.maximum(0, center - radius)
        hi = np.minimum(shape, center + radius + 1)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        patch = volume.data[box]
        if not np.isfinite(patch).all():
            raise RegistrationError("Volume CBCT chứa NaN hoặc Inf quanh landmark")
        cutoff = levels[2] if levels is not None else metal_gray_threshold
        if cutoff is not None and (volume.data[tuple(center)] >= cutoff or np.mean(patch >= cutoff) > 0.10):
            return "metal"
        if levels is None or not all(map(math.isfinite, levels)):
            return "indeterminate"
        bright = (patch >= levels[0]) & (patch < levels[2])
        if not bright.any():
            return "metal" if (patch >= levels[2]).any() else "soft_tissue"
        if target_teeth is None and opposing_teeth is None:
            return "intensity_only"

        def nearest(mask: LabelMap | None) -> float:
            if mask is None:
                return math.inf
            offsets = np.argwhere(bright & mask.data[box]) + lo - pos
            return float(np.min(np.linalg.norm(offsets * spacing[::-1], axis=1), initial=np.inf))

        target, opposing = nearest(target_teeth), nearest(opposing_teeth)
        if opposing < target:
            return "opposing_enamel"
        if target == opposing:
            return "jaw_unconfirmed" if math.isinf(target) else "ambiguous_jaw"
        return "target_enamel"

    return tuple(LandmarkSupport(i, probe(pos) if ok else "outside_fov")
                 for i, pos, ok in zip(ids, kji, inside))


def _extract_volume_arch_coverage_probe(
    vol: Volume,
    vol_affine: np.ndarray,
    spacing: tuple[float, float, float],
    anchor_points_lps: np.ndarray,
    *,
    iso_level: float,
    enamel_est: float,
    metal_cutoff: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Trích bề mặt thô phạm vi toàn cung (±65 mm, bước ~1 mm) để đo độ phủ ngược trên Volume.

    Chỉ cắt vùng thưa với mặt nạ ``np.isfinite`` (an toàn với biên NaN ngoài ROI tinh 12 mm)
    và tính sai phân pháp tuyến trực tiếp tại các điểm cắt biên (không cấp phát mảng gradient 3D).
    """
    nk, nj, ni = vol.data.shape
    sx, sy, sz = spacing
    st_i = max(2, int(round(_VOLUME_ARCH_PROBE_TARGET_STEP_MM / sx)))
    st_j = max(2, int(round(_VOLUME_ARCH_PROBE_TARGET_STEP_MM / sy)))
    st_k = max(2, int(round(_VOLUME_ARCH_PROBE_TARGET_STEP_MM / sz)))
    step_mm = max(st_i * sx, st_j * sy, st_k * sz)

    p_min = np.min(anchor_points_lps, axis=0) - _VOLUME_ARCH_PROBE_MARGIN_MM
    p_max = np.max(anchor_points_lps, axis=0) + _VOLUME_ARCH_PROBE_MARGIN_MM
    corners = np.array(
        [
            [x, y, z]
            for x in (p_min[0], p_max[0])
            for y in (p_min[1], p_max[1])
            for z in (p_min[2], p_max[2])
        ],
        dtype=np.float64,
    )
    inv_aff = np.linalg.inv(vol_affine)
    corners_h = np.c_[corners, np.ones(len(corners), dtype=np.float64)]
    corners_ijk = (inv_aff @ corners_h.T).T[:, :3]

    i0 = max(0, int(math.floor(float(np.min(corners_ijk[:, 0])))))
    i1 = min(ni, int(math.ceil(float(np.max(corners_ijk[:, 0])))) + 1)
    j0 = max(0, int(math.floor(float(np.min(corners_ijk[:, 1])))))
    j1 = min(nj, int(math.ceil(float(np.max(corners_ijk[:, 1])))) + 1)
    k0 = max(0, int(math.floor(float(np.min(corners_ijk[:, 2])))))
    k1 = min(nk, int(math.ceil(float(np.max(corners_ijk[:, 2])))) + 1)

    sub = np.asarray(vol.data[k0:k1:st_k, j0:j1:st_j, i0:i1:st_i], dtype=np.float32)
    sk, sj, si = sub.shape
    if min(sk, sj, si) < 2:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), step_mm

    finite = np.isfinite(sub)
    if not np.any(finite):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), step_mm

    metal = finite & (sub >= float(metal_cutoff))
    if np.any(metal):
        metal_dil = binary_dilation(metal, structure=np.ones((3, 3, 3), dtype=bool))
        valid = finite & (~metal_dil)
    else:
        valid = finite
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), step_mm

    sub_clean = np.where(finite, sub, np.float32(iso_level - 1.0))
    if np.any(metal):
        sub_clean = np.where(metal, np.float32(enamel_est), sub_clean)

    field = sub_clean - np.float32(iso_level)
    above = field >= 0.0

    def _local_grad(ks: np.ndarray, js: np.ndarray, is_: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        im = np.maximum(is_ - 1, 0)
        ip = np.minimum(is_ + 1, si - 1)
        di = np.maximum((ip - im).astype(np.float64), 1.0)
        gi = (sub_clean[ks, js, ip].astype(np.float64) - sub_clean[ks, js, im].astype(np.float64)) / di

        jm = np.maximum(js - 1, 0)
        jp = np.minimum(js + 1, sj - 1)
        dj = np.maximum((jp - jm).astype(np.float64), 1.0)
        gj = (sub_clean[ks, jp, is_].astype(np.float64) - sub_clean[ks, jm, is_].astype(np.float64)) / dj

        km = np.maximum(ks - 1, 0)
        kp = np.minimum(ks + 1, sk - 1)
        dk = np.maximum((kp - km).astype(np.float64), 1.0)
        gk = (sub_clean[kp, js, is_].astype(np.float64) - sub_clean[km, js, is_].astype(np.float64)) / dk
        return gi, gj, gk

    ijk_parts: list[np.ndarray] = []
    grad_parts: list[np.ndarray] = []

    for axis in (2, 1, 0):
        if axis == 2:
            cross = (above[:, :, :-1] != above[:, :, 1:]) & valid[:, :, :-1] & valid[:, :, 1:]
            ks, js, is_ = np.nonzero(cross)
            if ks.size == 0:
                continue
            f0 = field[ks, js, is_].astype(np.float64)
            f1 = field[ks, js, is_ + 1].astype(np.float64)
            denom = f0 - f1
            safe = np.abs(denom) > 1e-12
            ks, js, is_, f0, denom = ks[safe], js[safe], is_[safe], f0[safe], denom[safe]
            if ks.size == 0:
                continue
            t = np.clip(f0 / denom, 0.0, 1.0)
            i_c = is_.astype(np.float64) + t
            j_c = js.astype(np.float64)
            k_c = ks.astype(np.float64)
            g0_i, g0_j, g0_k = _local_grad(ks, js, is_)
            g1_i, g1_j, g1_k = _local_grad(ks, js, is_ + 1)
        elif axis == 1:
            cross = (above[:, :-1, :] != above[:, 1:, :]) & valid[:, :-1, :] & valid[:, 1:, :]
            ks, js, is_ = np.nonzero(cross)
            if ks.size == 0:
                continue
            f0 = field[ks, js, is_].astype(np.float64)
            f1 = field[ks, js + 1, is_].astype(np.float64)
            denom = f0 - f1
            safe = np.abs(denom) > 1e-12
            ks, js, is_, f0, denom = ks[safe], js[safe], is_[safe], f0[safe], denom[safe]
            if ks.size == 0:
                continue
            t = np.clip(f0 / denom, 0.0, 1.0)
            i_c = is_.astype(np.float64)
            j_c = js.astype(np.float64) + t
            k_c = ks.astype(np.float64)
            g0_i, g0_j, g0_k = _local_grad(ks, js, is_)
            g1_i, g1_j, g1_k = _local_grad(ks, js + 1, is_)
        else:
            cross = (above[:-1, :, :] != above[1:, :, :]) & valid[:-1, :, :] & valid[1:, :, :]
            ks, js, is_ = np.nonzero(cross)
            if ks.size == 0:
                continue
            f0 = field[ks, js, is_].astype(np.float64)
            f1 = field[ks + 1, js, is_].astype(np.float64)
            denom = f0 - f1
            safe = np.abs(denom) > 1e-12
            ks, js, is_, f0, denom = ks[safe], js[safe], is_[safe], f0[safe], denom[safe]
            if ks.size == 0:
                continue
            t = np.clip(f0 / denom, 0.0, 1.0)
            i_c = is_.astype(np.float64)
            j_c = js.astype(np.float64)
            k_c = ks.astype(np.float64) + t
            g0_i, g0_j, g0_k = _local_grad(ks, js, is_)
            g1_i, g1_j, g1_k = _local_grad(ks + 1, js, is_)

        g_i = ((1.0 - t) * g0_i + t * g1_i) / float(st_i)
        g_j = ((1.0 - t) * g0_j + t * g1_j) / float(st_j)
        g_k = ((1.0 - t) * g0_k + t * g1_k) / float(st_k)
        ijk_parts.append(np.column_stack((i0 + i_c * st_i, j0 + j_c * st_j, k0 + k_c * st_k)))
        grad_parts.append(np.column_stack((g_i, g_j, g_k)))

    if not ijk_parts:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), step_mm

    ijk_all = np.vstack(ijk_parts)
    grad_ijk = np.vstack(grad_parts)
    a_mat = vol_affine[:3, :3]
    pts_lps = ijk_all @ a_mat.T + vol_affine[:3, 3][None, :]
    grad_lps = grad_ijk @ np.linalg.inv(a_mat)
    grad_mag = np.linalg.norm(grad_lps, axis=1)
    positive_mag = grad_mag[grad_mag > 1e-12]
    if positive_mag.size < 6:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64), step_mm
    min_grad = 0.15 * float(np.percentile(positive_mag, 75))
    keep = grad_mag >= max(min_grad, 1e-12)
    if int(np.sum(keep)) < 6:
        keep = grad_mag > 1e-12
    return pts_lps[keep], -grad_lps[keep] / grad_mag[keep, None], step_mm


def _extract_cbct_surface_and_arch_probe(
    vol: Volume,
    vol_affine: np.ndarray,
    spacing: tuple[float, float, float],
    roi_anchor_points_lps: np.ndarray,
    fit_landmarks_cbct: np.ndarray,
    metal_gray_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Trích đồng thời bề mặt tinh ROI (±12 mm) cho ICP và probe thô toàn cung (±65 mm) cho độ phủ."""
    roi, roi_affine = _crop_volume_roi(
        vol,
        vol_affine,
        roi_anchor_points_lps,
        margin_mm=_VOLUME_ROI_MARGIN_MM,
    )

    est = _estimate_iso_and_metal_mask(
        roi,
        roi_affine,
        spacing,
        fit_landmarks_cbct,
        metal_gray_threshold,
    )
    empty = np.empty((0, 3), dtype=np.float64)
    if est is None:
        return empty, empty, empty, empty, _ICP_FINAL_MAX_DIST_MM

    iso_level, enamel_est, metal_cutoff, metal_raw, valid_mask = est
    if not np.any(valid_mask):
        return empty, empty, empty, empty, _ICP_FINAL_MAX_DIST_MM

    # Kẹp cường độ lõi kim loại về mức men răng TRƯỚC khi làm mượt để tránh loang giá trị cao
    roi_clean = np.where(metal_raw, np.float32(enamel_est), roi) if np.any(metal_raw) else roi

    sx, sy, sz = spacing
    sigma_kji = (
        _VOLUME_SMOOTH_SIGMA_MM / sz,
        _VOLUME_SMOOTH_SIGMA_MM / sy,
        _VOLUME_SMOOTH_SIGMA_MM / sx,
    )
    roi_smooth = gaussian_filter(roi_clean, sigma=sigma_kji, mode="nearest")
    field = roi_smooth - np.float32(iso_level)

    # Gradient theo chỉ số voxel (k, j, i)
    gk, gj, gi = np.gradient(roi_smooth)
    above = field >= 0.0

    ijk_parts: list[np.ndarray] = []
    grad_parts: list[np.ndarray] = []

    def _collect_axis_crossings(axis: int) -> None:
        if axis == 2:
            # Cạnh dọc trục i (col)
            cross = (above[:, :, :-1] != above[:, :, 1:]) & valid_mask[:, :, :-1] & valid_mask[:, :, 1:]
            ks, js, is_ = np.nonzero(cross)
            if ks.size == 0:
                return
            f0 = field[ks, js, is_].astype(np.float64)
            f1 = field[ks, js, is_ + 1].astype(np.float64)
            denom = f0 - f1
            safe = np.abs(denom) > 1e-12
            ks, js, is_, f0, denom = ks[safe], js[safe], is_[safe], f0[safe], denom[safe]
            if ks.size == 0:
                return
            t = np.clip(f0 / denom, 0.0, 1.0)
            i_c = is_.astype(np.float64) + t
            j_c = js.astype(np.float64)
            k_c = ks.astype(np.float64)
            g_i = (1.0 - t) * gi[ks, js, is_] + t * gi[ks, js, is_ + 1]
            g_j = (1.0 - t) * gj[ks, js, is_] + t * gj[ks, js, is_ + 1]
            g_k = (1.0 - t) * gk[ks, js, is_] + t * gk[ks, js, is_ + 1]
        elif axis == 1:
            # Cạnh dọc trục j (row)
            cross = (above[:, :-1, :] != above[:, 1:, :]) & valid_mask[:, :-1, :] & valid_mask[:, 1:, :]
            ks, js, is_ = np.nonzero(cross)
            if ks.size == 0:
                return
            f0 = field[ks, js, is_].astype(np.float64)
            f1 = field[ks, js + 1, is_].astype(np.float64)
            denom = f0 - f1
            safe = np.abs(denom) > 1e-12
            ks, js, is_, f0, denom = ks[safe], js[safe], is_[safe], f0[safe], denom[safe]
            if ks.size == 0:
                return
            t = np.clip(f0 / denom, 0.0, 1.0)
            i_c = is_.astype(np.float64)
            j_c = js.astype(np.float64) + t
            k_c = ks.astype(np.float64)
            g_i = (1.0 - t) * gi[ks, js, is_] + t * gi[ks, js + 1, is_]
            g_j = (1.0 - t) * gj[ks, js, is_] + t * gj[ks, js + 1, is_]
            g_k = (1.0 - t) * gk[ks, js, is_] + t * gk[ks, js + 1, is_]
        else:
            # Cạnh dọc trục k (slice)
            cross = (above[:-1, :, :] != above[1:, :, :]) & valid_mask[:-1, :, :] & valid_mask[1:, :, :]
            ks, js, is_ = np.nonzero(cross)
            if ks.size == 0:
                return
            f0 = field[ks, js, is_].astype(np.float64)
            f1 = field[ks + 1, js, is_].astype(np.float64)
            denom = f0 - f1
            safe = np.abs(denom) > 1e-12
            ks, js, is_, f0, denom = ks[safe], js[safe], is_[safe], f0[safe], denom[safe]
            if ks.size == 0:
                return
            t = np.clip(f0 / denom, 0.0, 1.0)
            i_c = is_.astype(np.float64)
            j_c = js.astype(np.float64)
            k_c = ks.astype(np.float64) + t
            g_i = (1.0 - t) * gi[ks, js, is_] + t * gi[ks + 1, js, is_]
            g_j = (1.0 - t) * gj[ks, js, is_] + t * gj[ks + 1, js, is_]
            g_k = (1.0 - t) * gk[ks, js, is_] + t * gk[ks + 1, js, is_]

        ijk_parts.append(np.column_stack((i_c, j_c, k_c)))
        grad_parts.append(np.column_stack((g_i, g_j, g_k)))

    _collect_axis_crossings(2)
    _collect_axis_crossings(1)
    _collect_axis_crossings(0)

    if not ijk_parts:
        return empty, empty, empty, empty, _ICP_FINAL_MAX_DIST_MM

    ijk_all = np.vstack(ijk_parts)
    grad_ijk = np.vstack(grad_parts)

    # Đưa tọa độ sub-voxel sang CBCT_LPS (mm): p_lps = ijk @ A^T + b
    a_mat = roi_affine[:3, :3]
    pts_lps = ijk_all @ a_mat.T + roi_affine[:3, 3][None, :]

    # Đưa gradient hiệp biến sang CBCT_LPS: (grad_x)^T = (grad_u)^T @ A^{-1}; pháp tuyến ngoài = -grad_x / ||grad_x||
    inv_a = np.linalg.inv(a_mat)
    grad_lps = grad_ijk @ inv_a
    grad_mag = np.linalg.norm(grad_lps, axis=1)

    # Lọc bỏ các điểm cắt giả do nhiễu phẳng và ranh giới men-xương ổ răng tương phản thấp
    # (gradient yếu hơn nhiều so với ranh giới men-mô mềm/không khí và bị lệch đẳng trị ra ngoài).
    positive_mag = grad_mag[grad_mag > 1e-12]
    if positive_mag.size < 6:
        return empty, empty, empty, empty, _ICP_FINAL_MAX_DIST_MM
    p75_grad = float(np.percentile(positive_mag, 75))
    crown_grad = _VOLUME_CROWN_MIN_GRAD_FRAC * p75_grad
    keep = grad_mag >= max(crown_grad, 1e-12)
    if int(np.sum(keep)) < max(6, int(_VOLUME_CROWN_MIN_KEEP_FRAC * positive_mag.size)):
        min_grad = 0.15 * p75_grad
        keep = grad_mag >= max(min_grad, 1e-12)
        if int(np.sum(keep)) < 6:
            keep = grad_mag > 1e-12

    pts_lps = pts_lps[keep]
    normals_lps = -grad_lps[keep] / grad_mag[keep, None]

    # Trích thêm probe thô phạm vi toàn cung (±65 mm, bước ~1 mm) để phát hiện lát cắt 1 răng
    arch_pts, arch_normals, step_mm = _extract_volume_arch_coverage_probe(
        vol,
        vol_affine,
        spacing,
        roi_anchor_points_lps,
        iso_level=iso_level,
        enamel_est=enamel_est,
        metal_cutoff=metal_cutoff,
    )
    if len(arch_pts) >= 6:
        cov_dist_mm = max(_ICP_FINAL_MAX_DIST_MM, _VOLUME_ARCH_PROBE_DIST_SCALE * step_mm)
        return pts_lps, normals_lps, arch_pts, arch_normals, cov_dist_mm
    return pts_lps, normals_lps, pts_lps, normals_lps, _ICP_FINAL_MAX_DIST_MM


def _extract_cbct_surface_from_volume(
    vol: Volume,
    vol_affine: np.ndarray,
    spacing: tuple[float, float, float],
    roi_anchor_points_lps: np.ndarray,
    fit_landmarks_cbct: np.ndarray,
    metal_gray_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Trích điểm bề mặt sub-voxel và pháp tuyến ngoài CBCT_LPS từ ROI volume thuần numpy/scipy."""
    pts_lps, normals_lps, _, _, _ = _extract_cbct_surface_and_arch_probe(
        vol,
        vol_affine,
        spacing,
        roi_anchor_points_lps,
        fit_landmarks_cbct,
        metal_gray_threshold,
    )
    return pts_lps, normals_lps


# ---------------------------------------------------------------------------
# ICP Point-to-Plane hai chiều pháp tuyến kháng ngoại lai (thuần numpy + scipy)
# ---------------------------------------------------------------------------
_LOGGER = logging.getLogger(__name__)
_worker_state = threading.local()


def _reg_workers() -> int:
    """Share one bounded budget between independent poses and large KD queries."""
    if getattr(_worker_state, "in_pool", False):
        return 1
    cap = min(os.cpu_count() or 1, 8)
    raw = os.environ.get("IVN_REG_WORKERS")
    if raw is None or not raw.strip():
        return cap
    try:
        return max(1, min(int(raw), cap))
    except ValueError:
        _LOGGER.warning("IVN_REG_WORKERS=%r is not an integer; falling back to serial (1).", raw)
        return 1


def _ordered_map(func, items):
    """Evaluate independent jobs, consuming results (including ties) in input order."""
    workers = min(len(items), _reg_workers())
    if workers <= 1:
        return list(map(func, items))

    def initialize():
        _worker_state.in_pool = True

    with ThreadPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        return list(pool.map(func, items))


def _kd_query(tree, pts, k=1, *, workers=1, **kwargs):
    if workers <= 1:
        return tree.query(pts, k=k, **kwargs)
    try:
        return tree.query(pts, k=k, workers=workers, **kwargs)
    except TypeError as exc:
        if "workers" not in str(exc):
            raise
        return tree.query(pts, k=k, n_jobs=workers, **kwargs)  # SciPy < 1.6


def _nearest_within(tree, pts, radius, *, workers=1):
    """Prune distant subtrees only where callers already require d < radius.

    Leave slack for squaring/rounding at the boundary. Misses retain d=inf
    and get a safe gather index, always discarded by the original strict test.
    """
    if _is_bool(radius) or not isinstance(radius, (int, float, np.integer, np.floating)):
        raise ValueError("radius phải là số hữu hạn không âm")
    r = float(radius)
    if math.isnan(r) or r < 0.0:
        raise ValueError("radius phải là số hữu hạn không âm")
    bound = math.inf if math.isinf(r) else max(r * (1.0 + 1e-9), 1e-150)
    distances, indices = _kd_query(tree, pts, k=2, workers=workers, distance_upper_bound=bound)
    d, idx = distances[..., 0].copy(), indices[..., 0].copy()
    # A bound changes the traversal order for some equidistant neighbors.
    # Recover the original k=1 choice (including its normal) for every
    # finite tie, even if more than two points are tied.
    tied = np.isfinite(d) & (d == distances[..., 1])
    if tied.any():
        d[tied], idx[tied] = tree.query(pts[tied], k=1)
    idx[idx == tree.n] = 0
    return d, idx


class _UnobservableStep(RegistrationError):
    """Point-to-plane constraints do not determine all six rigid degrees of freedom."""


def _point_to_plane_step(
    src_in: np.ndarray,
    dst_in: np.ndarray,
    dst_n_in: np.ndarray,
    weights: np.ndarray,
    max_trans_mm: float,
) -> np.ndarray:
    """Solve a full-rank weighted plane step. Never invent tangential constraints."""
    w_sum = float(np.sum(weights))
    if not np.isfinite(w_sum) or w_sum <= 1e-15 or len(src_in) < 6 or np.any(weights < 0):
        raise _UnobservableStep("Insufficient weighted correspondences")

    centroid = np.sum(src_in * weights[:, None], axis=0) / w_sum
    dp = src_in - centroid[None, :]
    cross = np.cross(dp, dst_n_in)
    a_mat = np.hstack((cross, dst_n_in))
    rhs = np.einsum("ij,ij->i", dst_in - src_in, dst_n_in)

    sqrt_w = np.sqrt(np.maximum(weights, 0.0))
    aw = a_mat * sqrt_w[:, None]
    bw = rhs * sqrt_w

    sol, _, rank, _ = np.linalg.lstsq(aw, bw, rcond=1e-6)
    if rank < 6 or not np.all(np.isfinite(sol)):
        raise _UnobservableStep("Rank-deficient plane system")

    omega = sol[:3]
    t_centered = sol[3:]
    rot_norm = float(np.linalg.norm(omega))
    # Limit a large but observable update without switching cost functions.
    # Centered displacement is independent of the coordinate origin.
    divisor = max(1.0, rot_norm / _ICP_MAX_ROT_STEP_RAD, np.linalg.norm(t_centered) / max_trans_mm)
    omega = omega / divisor
    t_centered = t_centered / divisor

    r_delta = Rotation.from_rotvec(omega).as_matrix()
    t_delta = (centroid - r_delta @ centroid) + t_centered

    delta = np.eye(4, dtype=np.float64)
    delta[:3, :3] = r_delta
    delta[:3, 3] = t_delta
    return _orthonormalize_se3(delta, name="icp_delta")


def _compute_irls_weights(residuals: np.ndarray, *, use_tukey: bool) -> np.ndarray:
    """Trọng số kháng ngoại lai IRLS (Huber ở pha thô, Tukey biweight ở pha tinh)."""
    abs_r = np.abs(residuals)
    sigma = max(1.4826 * float(np.median(abs_r)), 0.05)
    if use_tukey:
        u = abs_r / (4.685 * sigma)
        w = np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
        if int(np.sum(w > 1e-6)) >= 6:
            return w
    # Fallback sang Huber để luôn giữ đủ điểm
    k = 1.5 * sigma
    return np.where(abs_r <= k, 1.0, k / np.maximum(abs_r, 1e-12))


def _icp_single_sign(
    src_pts: np.ndarray,
    src_normals: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    tree: cKDTree,
    normal_sign: float,
    *,
    stages: tuple[tuple[float, int], ...] = _ICP_STAGES_MM,
) -> tuple[np.ndarray, bool, float, float | None, int]:
    """Chạy ICP đa mức bán kính cho một chiều pháp tuyến (``+1.0`` hoặc ``-1.0``)."""
    t_icp = np.eye(4, dtype=np.float64)
    converged = False

    n_stages = len(stages)
    workers = _reg_workers() if len(src_pts) >= 2048 else 1
    p_cur = src_pts @ t_icp[:3, :3].T + t_icp[:3, 3][None, :]
    for stage_idx, (max_dist, max_iters) in enumerate(stages):
        is_final_stage = stage_idx == (n_stages - 1)
        use_tukey = stage_idx >= 1
        settled = 0
        shift_tol = _ICP_SETTLED_SHIFT_MM if is_final_stage else (5.0 * _ICP_SETTLED_SHIFT_MM)
        settled_needed = _ICP_SETTLED_ITERS if is_final_stage else 2

        for _ in range(max_iters):
            r_cur = t_icp[:3, :3]
            n_cur = src_normals @ r_cur.T

            dists, idx = _nearest_within(tree, p_cur, max_dist, workers=workers)
            q_match = dst_pts[idx]
            n_match = normal_sign * dst_normals[idx]
            cos_ang = np.einsum("ij,ij->i", n_cur, n_match)
            valid = (dists < max_dist) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
            if int(np.sum(valid)) < 6:
                break

            p_in = p_cur[valid]
            q_in = q_match[valid]
            n_in = n_match[valid]
            r_plane = np.einsum("ij,ij->i", q_in - p_in, n_in)
            weights = _compute_irls_weights(r_plane, use_tukey=use_tukey)

            try:
                delta = _point_to_plane_step(p_in, q_in, n_in, weights, max_trans_mm=2.0 * max_dist)
            except _UnobservableStep:
                return t_icp, False, 0.0, None, 0
            t_next = _orthonormalize_se3(delta @ t_icp, name="icp_accum")

            p_next = src_pts @ t_next[:3, :3].T + t_next[:3, 3][None, :]
            max_shift = float(np.max(np.linalg.norm(p_next - p_cur, axis=1)))
            t_icp = t_next
            p_cur = p_next

            if max_shift < shift_tol:
                settled += 1
                if settled >= settled_needed:
                    if is_final_stage:
                        converged = True
                    break
            else:
                settled = 0

    # Đánh giá chất lượng cuối cùng tại ngưỡng tinh (_ICP_FINAL_MAX_DIST_MM)
    n_end = src_normals @ t_icp[:3, :3].T
    fitness, rms, n_inliers = _score_icp_pose(p_cur, n_end, dst_normals, tree, normal_sign)
    return t_icp, converged and n_inliers >= 6, fitness, rms, n_inliers


def _score_icp_pose(
    points: np.ndarray, normals: np.ndarray, dst_normals: np.ndarray,
    tree: cKDTree, normal_sign: float,
) -> tuple[float, float | None, int]:
    dists, idx = tree.query(points, k=1)
    n_match = normal_sign * dst_normals[idx]
    cos_ang = np.einsum("ij,ij->i", normals, n_match)
    inliers = (dists < _ICP_FINAL_MAX_DIST_MM) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
    n_inliers = int(np.sum(inliers))
    fitness = float(n_inliers) / float(len(points))
    rms = float(np.sqrt(np.mean(dists[inliers] ** 2))) if n_inliers >= 3 else None
    return fitness, rms, n_inliers


def _icp_candidate_rank_key(
    fitness: float,
    rms: float | None,
    converged: bool,
    n_inliers: int,
) -> tuple[int, float, int]:
    """Khóa xếp hạng ứng viên ICP theo năng lượng M-estimator cắt ngưỡng (không chạm eval)."""
    if n_inliers < 6 or rms is None or not math.isfinite(rms):
        return (0, -float("inf"), 0)
    tau2 = _ICP_FINAL_MAX_DIST_MM ** 2
    energy = (1.0 - fitness) * tau2 + fitness * (rms ** 2)
    return (1, -round(energy, 6), 1 if converged else 0)


def _generate_multistart_deltas(
    ios_pts_init: np.ndarray,
    t_init: np.ndarray,
    fit_ios: np.ndarray,
    fit_cbct: np.ndarray,
    *,
    min_keep: int,
    min_spread_ratio: float,
) -> list[np.ndarray]:
    """Sinh danh sách biến đổi khởi tạo dự phòng (tập con LOO + xoay nhẹ quanh trục chính cung)."""
    deltas: list[np.ndarray] = []

    t_loo = _best_loo_kabsch_candidate(
        fit_ios,
        fit_cbct,
        min_keep=min_keep,
        min_spread_ratio=min_spread_ratio,
    )
    if t_loo is not None:
        inv_init = np.eye(4, dtype=np.float64)
        inv_init[:3, :3] = t_init[:3, :3].T
        inv_init[:3, 3] = -t_init[:3, :3].T @ t_init[:3, 3]
        delta_loo = _orthonormalize_se3(t_loo @ inv_init, name="icp_ms_loo")
        if float(np.max(np.abs(delta_loo - np.eye(4, dtype=np.float64)))) > 1e-3:
            deltas.append(delta_loo)

    centroid = np.mean(ios_pts_init, axis=0)
    centered = ios_pts_init - centroid[None, :]
    _, sv, vt = np.linalg.svd(centered, full_matrices=False)
    if len(sv) == 3 and sv[0] > 1e-9:
        for axis_idx, angle_deg in _MULTISTART_ANGLES_DEG:
            axis = vt[axis_idx]
            r_pert = Rotation.from_rotvec(math.radians(angle_deg) * axis).as_matrix()
            t_pert = centroid - r_pert @ centroid
            delta = np.eye(4, dtype=np.float64)
            delta[:3, :3] = r_pert
            delta[:3, 3] = t_pert
            deltas.append(_orthonormalize_se3(delta, name="icp_ms_rot"))

    return deltas


def _run_dual_winding_icp(
    ios_pts_init: np.ndarray,
    ios_normals_init: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    *,
    t_init: np.ndarray | None = None,
    fit_ios: np.ndarray | None = None,
    fit_cbct: np.ndarray | None = None,
    min_keep: int = _LOO_MIN_KEPT,
    min_spread_ratio: float = 0.0,
) -> tuple[np.ndarray, bool, float, float | None, float, cKDTree | None]:
    """Chạy ICP hai chiều pháp tuyến kèm multi-start dự phòng khi lần đầu chưa hội tụ chặt."""
    if len(ios_pts_init) < 6 or len(dst_pts) < 6:
        return np.eye(4, dtype=np.float64), False, 0.0, None, 1.0, None

    # Giảm mẫu đều đặn xác định nếu lưới IOS quá dày để giữ tốc độ trên CPU
    if len(ios_pts_init) > _ICP_MAX_WORKING_PTS:
        step = max(1, len(ios_pts_init) // _ICP_MAX_WORKING_PTS)
        work_pts = ios_pts_init[::step]
        work_normals = ios_normals_init[::step]
    else:
        work_pts = ios_pts_init
        work_normals = ios_normals_init

    tree = cKDTree(dst_pts)
    best_result: tuple[np.ndarray, bool, float, float | None, float] | None = None
    best_key: tuple[int, float, int] | None = None

    for sign in (1.0, -1.0):
        t_icp, conv, fitness, rms, n_inliers = _icp_single_sign(
            work_pts,
            work_normals,
            dst_pts,
            dst_normals,
            tree,
            sign,
        )
        key = _icp_candidate_rank_key(fitness, rms, conv, n_inliers)
        if best_key is None or key > best_key:
            best_key = key
            best_result = (t_icp, conv, fitness, rms, sign)
        if (
            conv
            and rms is not None
            and fitness >= _MULTISTART_TRIGGER_FITNESS
            and rms <= _MULTISTART_TRIGGER_RMS_MM
        ):
            break

    assert best_result is not None
    _, conv_primary, fit_primary, rms_primary, sign_primary = best_result

    # Chỉ sinh và chạy multi-start khi khởi tạo chính chưa đạt hội tụ chặt nội tại
    primary_tight = (
        conv_primary
        and rms_primary is not None
        and fit_primary >= _MULTISTART_TRIGGER_FITNESS
        and rms_primary <= _MULTISTART_TRIGGER_RMS_MM
    )
    if not primary_tight and t_init is not None and fit_ios is not None and fit_cbct is not None:
        multistart_deltas = _generate_multistart_deltas(
            ios_pts_init,
            t_init,
            fit_ios,
            fit_cbct,
            min_keep=min_keep,
            min_spread_ratio=min_spread_ratio,
        )
        if len(work_pts) > _ICP_MULTISTART_PROBE_PTS:
            p_step = max(1, len(work_pts) // _ICP_MULTISTART_PROBE_PTS)
            probe_pts = work_pts[::p_step]
            probe_normals = work_normals[::p_step]
        else:
            probe_pts = work_pts
            probe_normals = work_normals

        signs_to_try: tuple[float, ...] = (sign_primary,) if fit_primary >= 0.15 else (1.0, -1.0)
        best_probe_key: tuple[int, float, int] | None = best_key
        best_probe: tuple[np.ndarray, float] | None = None

        for delta in multistart_deltas:
            r_d = delta[:3, :3]
            t_d = delta[:3, 3]
            cand_pts = probe_pts @ r_d.T + t_d[None, :]
            cand_normals = probe_normals @ r_d.T
            for sign in signs_to_try:
                t_icp_c, conv_c, fit_c, rms_c, n_in_c = _icp_single_sign(
                    cand_pts,
                    cand_normals,
                    dst_pts,
                    dst_normals,
                    tree,
                    sign,
                    stages=_ICP_MULTISTART_PROBE_STAGES_MM,
                )
                key_c = _icp_candidate_rank_key(fit_c, rms_c, conv_c, n_in_c)
                if best_probe_key is None or key_c > best_probe_key:
                    t_composed = _orthonormalize_se3(t_icp_c @ delta, name="icp_ms_probe")
                    best_probe_key = key_c
                    best_probe = (t_composed, sign)

        if best_probe is not None:
            t_seed, sign_seed = best_probe
            r_s = t_seed[:3, :3]
            t_s = t_seed[:3, 3]
            t_pol, conv_p, fit_p, rms_p, n_in_p = _icp_single_sign(
                work_pts @ r_s.T + t_s[None, :],
                work_normals @ r_s.T,
                dst_pts,
                dst_normals,
                tree,
                sign_seed,
            )
            key_p = _icp_candidate_rank_key(fit_p, rms_p, conv_p, n_in_p)
            if best_key is None or key_p > best_key:
                t_polished = _orthonormalize_se3(t_pol @ t_seed, name="icp_ms_best")
                best_key = key_p
                best_result = (t_polished, conv_p, fit_p, rms_p, sign_seed)

    assert best_result is not None
    t_best, conv_best, _, _, sign_best = best_result

    # Tính fitness và surface_rms_mm cuối trên toàn bộ đỉnh IOS hợp lệ (không giảm mẫu)
    p_all = ios_pts_init @ t_best[:3, :3].T + t_best[:3, 3][None, :]
    n_all = ios_normals_init @ t_best[:3, :3].T
    dists, idx = tree.query(p_all, k=1)
    cos_ang = np.einsum("ij,ij->i", n_all, sign_best * dst_normals[idx])
    inliers = (dists < _ICP_FINAL_MAX_DIST_MM) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
    n_in = int(np.sum(inliers))
    full_fitness = float(n_in) / float(len(ios_pts_init))
    full_rms = float(np.sqrt(np.mean(dists[inliers] ** 2))) if n_in >= 3 else None
    if n_in < 6:
        conv_best = False
    return t_best, conv_best, full_fitness, full_rms, sign_best, tree


def _estimate_surface_scale(
    pts_final: np.ndarray,
    normals_final: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    tree: cKDTree,
    normal_sign: float,
    *,
    min_spread_ratio: float,
) -> float | None:
    """Ước lượng tỷ lệ đẳng hướng ``s = d_cbct / d_ios`` trực tiếp trên bề mặt dày đặc sau ICP.

    Giải hệ point-to-plane 8 bậc tự do ``(omega, dt, delta_s, normal_offset)`` có trọng số
    IRLS lặp lại:
    - Thành phần chiếu pháp tuyến triệt tiêu sai lệch bắt điểm tiếp tuyến (tangential snapping).
    - Tham số nhiễu ``normal_offset`` tách dịch chuyển biên đẳng hướng (vd ngưỡng isosurface
      CBCT dày/mỏng đều) khỏi co giãn tỷ lệ toàn cung răng.
    - Trả về ``None`` (fail-closed về ước lượng landmark) nếu thiếu điểm khớp, phân bố hẹp
      hoặc ma trận thiết kế suy biến / điều kiện xấu (vd bề mặt đơn cầu/phẳng).
    """
    if len(pts_final) < _SURFACE_SCALE_MIN_INLIERS or len(dst_pts) < _SURFACE_SCALE_MIN_INLIERS:
        return None

    if len(pts_final) > _ICP_MAX_WORKING_PTS:
        step = max(1, len(pts_final) // _ICP_MAX_WORKING_PTS)
        p_cur = pts_final[::step].copy()
        n_cur = normals_final[::step].copy()
    else:
        p_cur = pts_final.copy()
        n_cur = normals_final.copy()

    s_acc = 1.0
    for it in range(_SURFACE_SCALE_ITERS):
        dists, idx = tree.query(p_cur, k=1)
        q_match = dst_pts[idx]
        n_match = normal_sign * dst_normals[idx]
        cos_ang = np.einsum("ij,ij->i", n_cur, n_match)
        valid = (dists < _SURFACE_SCALE_MAX_DIST_MM) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
        n_valid = int(np.sum(valid))
        if n_valid < _SURFACE_SCALE_MIN_INLIERS:
            return None

        p_in = p_cur[valid]
        q_in = q_match[valid]
        n_in = n_match[valid]
        if it == 0 and _landmark_spread_ratio(p_in) < min_spread_ratio:
            return None

        rhs = np.einsum("ij,ij->i", q_in - p_in, n_in)
        rhs_centered = rhs - float(np.median(rhs))
        weights = _compute_irls_weights(rhs_centered, use_tukey=(it >= 1))
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-12 or int(np.sum(weights > 1e-6)) < _SURFACE_SCALE_MIN_INLIERS:
            return None

        centroid = np.sum(p_in * weights[:, None], axis=0) / w_sum
        dp = p_in - centroid[None, :]
        a_mat = np.hstack(
            (
                np.cross(dp, n_in),
                n_in,
                np.einsum("ij,ij->i", dp, n_in)[:, None],
                np.ones((n_valid, 1), dtype=np.float64),
            )
        )
        sqrt_w = np.sqrt(np.maximum(weights, 0.0))
        aw = a_mat * sqrt_w[:, None]
        bw = rhs * sqrt_w

        col_norms = np.linalg.norm(aw, axis=0)
        if np.any(col_norms <= 1e-12):
            return None
        sv = np.linalg.svd(aw / col_norms[None, :], compute_uv=False)
        if len(sv) < 8 or sv[-1] <= 1e-12 or float(sv[0] / sv[-1]) > _SURFACE_SCALE_MAX_COND:
            return None

        sol, _, rank, _ = np.linalg.lstsq(aw, bw, rcond=1e-6)
        if rank < 8 or not np.all(np.isfinite(sol)):
            return None

        omega = sol[:3]
        dt = sol[3:6]
        if float(np.linalg.norm(omega)) > _ICP_MAX_ROT_STEP_RAD:
            return None
        if float(np.linalg.norm(dt)) > 2.0 * _SURFACE_SCALE_MAX_DIST_MM:
            return None

        ds = float(np.clip(sol[6], -_SURFACE_SCALE_MAX_STEP, _SURFACE_SCALE_MAX_STEP))
        s_step = 1.0 + ds
        if s_step <= 0.1:
            return None

        r_delta = Rotation.from_rotvec(omega).as_matrix()
        p_cur = (s_step * ((p_cur - centroid[None, :]) @ r_delta.T)) + centroid[None, :] + dt[None, :]
        n_cur = n_cur @ r_delta.T
        s_acc *= s_step
        if abs(ds) < _SURFACE_SCALE_CONV_TOL:
            break

    if not math.isfinite(s_acc) or s_acc <= 0.0:
        return None

    # Kiểm chứng phần dư mặt phẳng sau 8-DoF: loại bỏ ước lượng nhiễu nếu bề mặt vẫn khớp kém
    dists_end, idx_end = tree.query(p_cur, k=1)
    n_end_match = normal_sign * dst_normals[idx_end]
    cos_end = np.einsum("ij,ij->i", n_cur, n_end_match)
    valid_end = (dists_end < _SURFACE_SCALE_MAX_DIST_MM) & (cos_end >= _MIN_NORMAL_AGREEMENT)
    if int(np.sum(valid_end)) < _SURFACE_SCALE_MIN_INLIERS:
        return None
    plane_res = np.einsum("ij,ij->i", dst_pts[idx_end[valid_end]] - p_cur[valid_end], n_end_match[valid_end])
    plane_res_c = plane_res - float(np.median(plane_res))
    w_end = _compute_irls_weights(plane_res_c, use_tukey=True)
    w_end_sum = float(np.sum(w_end))
    if w_end_sum <= 1e-12:
        return None
    post_plane_rms = float(math.sqrt(float(np.sum(w_end * (plane_res_c ** 2)) / w_end_sum)))
    if not math.isfinite(post_plane_rms) or post_plane_rms > _SURFACE_SCALE_TRUST_MAX_RMS_MM:
        return None

    return float(s_acc)


def _canonical_pca_basis(dp: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Build an intrinsic SE(3)-covariant right-handed PCA basis (stds, v_basis) without sign flips."""
    if len(dp) < 3:
        return None
    _, sv_p, vt_p = np.linalg.svd(dp, full_matrices=False)
    if len(sv_p) < 3 or not np.all(np.isfinite(sv_p)):
        return None
    stds = sv_p / math.sqrt(float(len(dp)))
    if float(stds[2]) < _ANISO_MIN_OBSERVABLE_STD_MM:
        return None
    v0 = vt_p[0].copy()
    v1 = vt_p[1].copy()
    for vec, sd in ((v0, float(stds[0])), (v1, float(stds[1]))):
        proj = dp @ vec
        m3 = float(np.sum(proj ** 3))
        scale3 = max((sd ** 3) * float(len(dp)), 1e-30)
        if abs(m3) > 1e-9 * scale3:
            if m3 < 0.0:
                vec *= -1.0
        else:
            k_max = int(np.argmax(np.abs(proj)))
            if float(proj[k_max]) < 0.0:
                vec *= -1.0
    v2 = np.cross(v0, v1)
    n2 = float(np.linalg.norm(v2))
    if not math.isfinite(n2) or n2 <= 1e-12:
        return None
    v2 /= n2
    v_basis = np.column_stack((v0, v1, v2))
    return stds, v_basis


def _target_median_nn_spacing(dst_pts: np.ndarray, tree: cKDTree) -> float:
    """Estimate median nearest-neighbor sampling spacing on target surface point cloud."""
    if len(dst_pts) < 4:
        return 0.5
    step_s = max(1, len(dst_pts) // 2000)
    d2, _ = tree.query(dst_pts[::step_s], k=2)
    h = float(np.median(d2[:, 1]))
    return h if (math.isfinite(h) and h > 0.0) else 0.5


def _worst_anisotropic_scale(aniso_scales: tuple[float, ...]) -> tuple[float, float]:
    """Return ``(worst_scale, max_deviation)`` with SE(3)-stable tie-breaking on reciprocal ``s`` vs ``1/s``."""
    devs = [max(float(s), 1.0 / float(s)) - 1.0 for s in aniso_scales]
    max_dev = max(devs)
    tied = [
        float(s)
        for s, d in zip(aniso_scales, devs)
        if d >= max_dev - _ANISO_RECIPROCAL_TIE_TOL
    ]
    worst_s = max(tied)
    return worst_s, max(worst_s, 1.0 / worst_s) - 1.0


def _solve_anisotropic_scales_core(
    p_init: np.ndarray,
    n_init: np.ndarray,
    dst_pts: np.ndarray,
    tree: cKDTree,
    inlier_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray] | None],
    *,
    min_spread_ratio: float,
    max_dist_mm: float,
    max_trust_rms_mm: float,
) -> tuple[float, ...] | None:
    """Estimate all 3 principal stretch factors via full 6-DoF symmetric stretch+shear Schur solver.

    - Solves all 6 symmetric stretch/shear DoFs ``(s00, s11, s22, s01, s02, s12)`` projected
      orthogonal to rigid + constant normal-offset nuisance; never drops out-of-plane ``(s02, s12)``
      shear into a diagonal-only ``s3`` fallback and never fabricates ``1.0`` on thin axes.
    - Truly planar/collinear, sphere/cylinder/cone, or ultra-thin clouds whose 6-DoF symmetric
      stretch/shear is unobservable fail closed by returning ``None``.
    - Filters KKT open-boundary tangential rim snapping (``dtan <= max(1.10 * h_dst, 0.45)``) and
      uses early Tukey biweight IRLS so cervical bone-margin steps cannot bias thin-axis Z scale.
    - Verifies both overall post-fit plane RMS and thin-axis occlusal/cusp normal residuals.
    """
    c0 = np.mean(p_init, axis=0)
    dp0 = p_init - c0[None, :]
    pca_out = _canonical_pca_basis(dp0)
    if pca_out is None:
        return None
    _, v_basis = pca_out

    h_dst = _target_median_nn_spacing(dst_pts, tree)
    tan_limit = max(1.10 * h_dst, _ANISO_TAN_LIMIT_MIN_MM)

    def _filtered_inliers(pw: np.ndarray, nw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        raw_in = inlier_fn(pw, nw)
        if raw_in is None:
            return None
        p_i, q_i, n_i = raw_in
        if len(p_i) < _SURFACE_SCALE_MIN_INLIERS:
            return None
        diff = q_i - p_i
        dn = np.einsum("ij,ij->i", diff, n_i)
        dtan = np.linalg.norm(diff - dn[:, None] * n_i, axis=1)
        interior = dtan <= tan_limit
        if int(np.sum(interior)) >= _SURFACE_SCALE_MIN_INLIERS:
            p_i = p_i[interior]
            q_i = q_i[interior]
            n_i = n_i[interior]
        return p_i, q_i, n_i

    inl0 = _filtered_inliers(p_init, n_init)
    if inl0 is None:
        return None
    p0, q0, n0 = inl0
    if _landmark_spread_ratio(p0 - c0[None, :]) < min_spread_ratio:
        return None

    # Mandatory full 6-DoF symmetric stretch+shear observability check orthogonal to
    # [rot_3, trans_3, normal_offset_1] so pure spheres, planes, open cylinders, cones,
    # and shear-unobservable thin sheets fail closed (None) across all stages.
    q0_rel = q0 - c0[None, :]
    dq0 = (q0_rel - np.mean(q0_rel, axis=0, keepdims=True)) @ v_basis
    nl0 = n0 @ v_basis
    rot0 = np.cross(dq0, nl0)
    an7_0 = np.column_stack((rot0, nl0, np.ones(len(p0), dtype=np.float64)))
    as6_0 = np.column_stack(
        (
            nl0[:, 0] * dq0[:, 0],
            nl0[:, 1] * dq0[:, 1],
            nl0[:, 2] * dq0[:, 2],
            nl0[:, 0] * dq0[:, 1] + nl0[:, 1] * dq0[:, 0],
            nl0[:, 0] * dq0[:, 2] + nl0[:, 2] * dq0[:, 0],
            nl0[:, 1] * dq0[:, 2] + nl0[:, 2] * dq0[:, 1],
        )
    )
    cns0 = np.linalg.norm(as6_0, axis=0)
    if np.any(cns0 <= 1e-12):
        return None
    us6_0 = as6_0 / cns0[None, :]
    cnn0 = np.linalg.norm(an7_0, axis=0)
    kn0 = cnn0 > 1e-12
    if not np.any(kn0):
        return None
    uq0, svn0, _ = np.linalg.svd(an7_0[:, kn0] / cnn0[None, kn0], full_matrices=False)
    if len(svn0) == 0 or svn0[0] <= 1e-12:
        return None
    qn7_0 = uq0[:, svn0 > 1e-3 * svn0[0]]
    sv_obs6_7 = np.linalg.svd(us6_0 - qn7_0 @ (qn7_0.T @ us6_0), compute_uv=False)
    if (
        len(sv_obs6_7) < 6
        or float(sv_obs6_7[-1]) < _ANISO_SCHUR_S6_MIN_OBS
        or float(sv_obs6_7[0] / sv_obs6_7[-1]) > _ANISO_SCHUR_MAX_COND
    ):
        return None

    def _run_stage(basis_mat: np.ndarray, use_offset_col: bool) -> tuple[float, ...] | None:
        p_w = p_init.copy()
        n_w = n_init.copy()
        a_acc = np.eye(3, dtype=np.float64)
        for it in range(_ANISO_SCALE_ITERS):
            inl = _filtered_inliers(p_w, n_w)
            if inl is None:
                return None
            p_in, q_in, n_in = inl
            if it == 0 and _landmark_spread_ratio(p_in - c0[None, :]) < min_spread_ratio:
                return None

            rhs = np.einsum("ij,ij->i", q_in - p_in, n_in)
            med_rhs = float(np.median(rhs))
            rhs_c = rhs - med_rhs
            abs_r = np.abs(rhs_c)
            sigma = max(1.4826 * float(np.median(abs_r)), 0.03)
            u_t = abs_r / (3.5 * sigma if it >= 1 else 4.685 * sigma)
            w_t = np.where(u_t < 1.0, (1.0 - u_t ** 2) ** 2, 0.0)
            if int(np.sum(w_t > 1e-6)) >= max(_SURFACE_SCALE_MIN_INLIERS, int(0.35 * len(rhs_c))):
                weights = w_t
            else:
                weights = _compute_irls_weights(rhs_c, use_tukey=(it >= 1))
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-12 or int(np.sum(weights > 1e-6)) < _SURFACE_SCALE_MIN_INLIERS:
                return None

            q_rel = q_in - c0[None, :]
            c_rel = np.sum(q_rel * weights[:, None], axis=0) / w_sum
            centroid = c0 + c_rel
            dq_loc = (q_rel - c_rel[None, :]) @ basis_mat
            n_loc = n_in @ basis_mat
            sqrt_w = np.sqrt(np.maximum(weights, 0.0))

            rot_c = np.cross(dq_loc, n_loc)
            if use_offset_col:
                a_n = np.column_stack((rot_c, n_loc, np.ones(len(p_in), dtype=np.float64)))
                rhs_fit = rhs
            else:
                a_n = np.column_stack((rot_c, n_loc))
                rhs_fit = rhs_c

            a_s = np.column_stack(
                (
                    n_loc[:, 0] * dq_loc[:, 0],
                    n_loc[:, 1] * dq_loc[:, 1],
                    n_loc[:, 2] * dq_loc[:, 2],
                    n_loc[:, 0] * dq_loc[:, 1] + n_loc[:, 1] * dq_loc[:, 0],
                    n_loc[:, 0] * dq_loc[:, 2] + n_loc[:, 2] * dq_loc[:, 0],
                    n_loc[:, 1] * dq_loc[:, 2] + n_loc[:, 2] * dq_loc[:, 1],
                )
            )

            aws = a_s * sqrt_w[:, None]
            awn = a_n * sqrt_w[:, None]
            bw = rhs_fit * sqrt_w

            cns = np.linalg.norm(aws, axis=0)
            if np.any(cns <= 1e-12):
                return None
            us = aws / cns[None, :]

            cnn = np.linalg.norm(awn, axis=0)
            keep_n = cnn > 1e-12
            if not np.any(keep_n):
                return None
            un = awn[:, keep_n] / cnn[None, keep_n]
            u_q, sv_n, vt_n = np.linalg.svd(un, full_matrices=False)
            if len(sv_n) == 0 or sv_n[0] <= 1e-12:
                return None
            r_keep = sv_n > 1e-3 * sv_n[0]
            q_n = u_q[:, r_keep]

            us_proj = us - q_n @ (q_n.T @ us)
            sv_s = np.linalg.svd(us_proj, compute_uv=False)
            if (
                len(sv_s) < 6
                or sv_s[-1] < _ANISO_SCHUR_S6_MIN_OBS
                or float(sv_s[0] / sv_s[-1]) > _ANISO_SCHUR_MAX_COND
            ):
                return None

            b_proj = bw - q_n @ (q_n.T @ bw)
            sol_s_norm, _, rank_s, _ = np.linalg.lstsq(us_proj, b_proj, rcond=1e-6)
            if rank_s < 6 or not np.all(np.isfinite(sol_s_norm)):
                return None
            sol_s = sol_s_norm / cns

            res_n = bw - aws @ sol_s
            sol_n_keep = (vt_n[r_keep].T @ ((u_q[:, r_keep].T @ res_n) / sv_n[r_keep])) / cnn[keep_n]
            sol_n = np.zeros(a_n.shape[1], dtype=np.float64)
            sol_n[keep_n] = sol_n_keep
            if not np.all(np.isfinite(sol_n)):
                return None

            wx, wy, wz = float(sol_n[0]), float(sol_n[1]), float(sol_n[2])
            t_loc = sol_n[3:6]
            e_skew = np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)
            s00, s11, s22, s01, s02, s12 = (float(x) for x in sol_s)
            e_sym = np.array([[s00, s01, s02], [s01, s11, s12], [s02, s12, s22]], dtype=np.float64)
            e_loc = e_sym + e_skew
            e_norm = float(np.linalg.norm(e_loc))
            if e_norm > _ANISO_SCALE_MAX_STEP_NORM or float(np.linalg.norm(t_loc)) > 2.0 * max_dist_mm:
                return None

            inv_m_loc = np.eye(3, dtype=np.float64) - e_loc
            if float(np.linalg.det(inv_m_loc)) <= _ANISO_SCALE_MIN_DET:
                return None
            m_step_loc = np.linalg.inv(inv_m_loc)
            t_step_loc = m_step_loc @ t_loc

            m_step_world = basis_mat @ m_step_loc @ basis_mat.T
            t_step_world = basis_mat @ t_step_loc
            p_w = (p_w - centroid[None, :]) @ m_step_world.T + centroid[None, :] + t_step_world[None, :]
            inv_mw_t = np.linalg.inv(m_step_world).T
            n_w = n_w @ inv_mw_t.T
            n_w /= np.maximum(np.linalg.norm(n_w, axis=1, keepdims=True), 1e-12)
            a_acc = m_step_loc @ a_acc
            if e_norm < _SURFACE_SCALE_CONV_TOL:
                break

        inl_end = _filtered_inliers(p_w, n_w)
        if inl_end is None:
            return None
        p_e, q_e, n_e = inl_end
        if _landmark_spread_ratio(p_e - c0[None, :]) < min_spread_ratio:
            return None
        plane_res = np.einsum("ij,ij->i", q_e - p_e, n_e)
        plane_res_c = plane_res - float(np.median(plane_res))
        w_end = _compute_irls_weights(plane_res_c, use_tukey=True)
        w_end_sum = float(np.sum(w_end))
        if w_end_sum <= 1e-12:
            return None
        post_plane_rms = float(math.sqrt(float(np.sum(w_end * (plane_res_c ** 2)) / w_end_sum)))
        if not math.isfinite(post_plane_rms) or post_plane_rms > max_trust_rms_mm:
            return None

        # Direct 3D thin-axis cusp/occlusal surface residual verification:
        n_e_loc = n_e @ basis_mat
        cusp_mask = np.abs(n_e_loc[:, 2]) >= 0.5
        if int(np.sum(cusp_mask)) >= 12:
            w_cusp = w_end[cusp_mask]
            w_cusp_sum = float(np.sum(w_cusp))
            if w_cusp_sum <= 1e-12:
                return None
            cusp_rms = float(math.sqrt(float(np.sum(w_cusp * (plane_res_c[cusp_mask] ** 2)) / w_cusp_sum)))
            if not math.isfinite(cusp_rms) or cusp_rms > 1.25 * max_trust_rms_mm:
                return None

        sv_a = np.linalg.svd(a_acc, compute_uv=False)
        if sv_a.size != 3 or not np.all(np.isfinite(sv_a)) or np.any(sv_a <= 0.0):
            return None
        return tuple(sorted(float(v) for v in sv_a))

    # Stage 1: 13-DoF Schur-projected full 6-DoF symmetric stretch+shear + 7-DoF rigid/offset nuisance.
    res_s6 = _run_stage(v_basis, True)
    if res_s6 is not None:
        return res_s6

    # Stage 2: 12-DoF full 6-DoF symmetric stretch+shear + 6-DoF rigid nuisance
    # (only reachable after passing sv_obs6_7 7-DoF observability guard; never drops XZ/YZ shear).
    return _run_stage(v_basis, False)


def _estimate_surface_anisotropic_scales(
    pts_final: np.ndarray,
    normals_final: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    tree: cKDTree,
    normal_sign: float,
    *,
    min_spread_ratio: float,
    max_trust_rms_mm: float = _SURFACE_SCALE_TRUST_MAX_RMS_MM,
) -> tuple[float, ...] | None:
    """Ước lượng đủ 3 hệ số co giãn chính (``d_cbct / d_ios``) không bịa ``1.0`` cho trục mỏng."""
    if len(pts_final) < _SURFACE_SCALE_MIN_INLIERS or len(dst_pts) < _SURFACE_SCALE_MIN_INLIERS:
        return None

    if len(pts_final) > _ICP_MAX_WORKING_PTS:
        step = max(1, len(pts_final) // _ICP_MAX_WORKING_PTS)
        p_init = pts_final[::step].copy()
        n_init = normals_final[::step].copy()
    else:
        p_init = pts_final.copy()
        n_init = normals_final.copy()

    def _one_way_inliers(pw: np.ndarray, nw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        dists, idx = tree.query(pw, k=1)
        q_m = dst_pts[idx]
        n_m = normal_sign * dst_normals[idx]
        cos_ang = np.einsum("ij,ij->i", nw, n_m)
        valid = (dists < _SURFACE_SCALE_MAX_DIST_MM) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
        if int(np.sum(valid)) < _SURFACE_SCALE_MIN_INLIERS:
            return None
        return pw[valid], q_m[valid], n_m[valid]

    return _solve_anisotropic_scales_core(
        p_init,
        n_init,
        dst_pts,
        tree,
        _one_way_inliers,
        min_spread_ratio=min_spread_ratio,
        max_dist_mm=_SURFACE_SCALE_MAX_DIST_MM,
        max_trust_rms_mm=max_trust_rms_mm,
    )


def _effective_icp_rms(fitness: float, rms_mm: float | None) -> float:
    """Năng lượng M-estimator cắt ngưỡng quy về đơn vị mm (kết hợp đồng thời fitness và RMS)."""
    tau = _ICP_FINAL_MAX_DIST_MM
    if rms_mm is None or not math.isfinite(rms_mm):
        return tau
    f_clamped = min(1.0, max(0.0, float(fitness)))
    energy = (1.0 - f_clamped) * (tau ** 2) + f_clamped * (float(rms_mm) ** 2)
    return float(math.sqrt(max(energy, 0.0)))


def _check_surface_chirality(
    ios_pts_init: np.ndarray,
    ios_normals_init: np.ndarray,
    ios_pts_final: np.ndarray,
    ios_normals_final: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    tree: cKDTree,
    normal_sign: float,
    fit_cbct: np.ndarray,
    *,
    proper_fitness: float,
    proper_rms_mm: float | None,
) -> tuple[bool, float | None, float]:
    """Kiểm chirality bề mặt 3D hậu ICP bằng phép phản chiếu Householder ``H = I - 2 n n^T`` (det=-1).

    So sánh chất lượng khớp của phép phản chiếu gương (tinh chỉnh bằng SE(3) point-to-plane ICP
    trên khung đã phản chiếu, giữ nguyên ``det(R_se3 @ H) == -1``) với nghiệm thuận tay phải ``SE(3)``.
    Không dùng phép lật dấu tọa độ trực tiếp; bảo toàn pháp tuyến ngoài hình học qua ``n' = H @ n``.
    """
    proper_eff_rms = _effective_icp_rms(proper_fitness, proper_rms_mm)
    if len(ios_pts_final) < 6 or len(dst_pts) < 6:
        return False, None, proper_eff_rms

    # Xây dựng các mặt phẳng phản chiếu Householder ứng viên:
    # 1) Mặt phẳng khớp tốt nhất của landmark (trên cả pose tiền ICP lẫn pose hậu ICP)
    # 2) Ba mặt phẳng chính PCA của bề mặt IOS đã căn chỉnh
    c_final = np.mean(ios_pts_final, axis=0)
    # Only the three right singular vectors are used. Full U is N×N
    # (80 GB at 100k IOS vertices) and can terminate the Slicer process.
    _, _, vt_final = np.linalg.svd(ios_pts_final - c_final[None, :], full_matrices=False)

    c_lm = np.mean(fit_cbct, axis=0)
    _, _, vt_lm = np.linalg.svd(fit_cbct - c_lm[None, :], full_matrices=False)
    n_lm = vt_lm[-1]

    # (source_tag, center, normal_unit) với source_tag=0 -> ios_pts_final, source_tag=1 -> ios_pts_init
    raw_planes: list[tuple[int, np.ndarray, np.ndarray]] = [(0, c_lm, n_lm)]
    if float(np.max(np.linalg.norm(ios_pts_final - ios_pts_init, axis=1))) > 0.05:
        raw_planes.append((1, c_lm, n_lm))
    for axis_idx in range(3):
        raw_planes.append((0, c_final, vt_final[axis_idx]))

    # Lọc trùng mặt phẳng cùng nguồn điểm
    planes: list[tuple[int, np.ndarray, np.ndarray]] = []
    for src_tag, center, n_vec in raw_planes:
        n_norm = float(np.linalg.norm(n_vec))
        if n_norm <= 1e-12:
            continue
        n_u = n_vec / n_norm
        is_dup = False
        for prev_tag, prev_c, prev_n in planes:
            if prev_tag == src_tag and abs(float(np.dot(n_u, prev_n))) > 0.995:
                plane_gap = abs(float(np.dot(center - prev_c, prev_n)))
                if plane_gap < 1.0:
                    is_dup = True
                    break
        if not is_dup:
            planes.append((src_tag, center, n_u))

    if len(ios_pts_final) > _ICP_MAX_WORKING_PTS:
        w_step = max(1, len(ios_pts_final) // _ICP_MAX_WORKING_PTS)
        work_pts_pair = (ios_pts_final[::w_step], ios_pts_init[::w_step])
        work_nrm_pair = (ios_normals_final[::w_step], ios_normals_init[::w_step])
    else:
        work_pts_pair = (ios_pts_final, ios_pts_init)
        work_nrm_pair = (ios_normals_final, ios_normals_init)

    if len(work_pts_pair[0]) > _ICP_MULTISTART_PROBE_PTS:
        p_step = max(1, len(work_pts_pair[0]) // _ICP_MULTISTART_PROBE_PTS)
        probe_pts_pair = (work_pts_pair[0][::p_step], work_pts_pair[1][::p_step])
        probe_nrm_pair = (work_nrm_pair[0][::p_step], work_nrm_pair[1][::p_step])
    else:
        probe_pts_pair = work_pts_pair
        probe_nrm_pair = work_nrm_pair

    signs: tuple[float, float] = (normal_sign, -normal_sign)
    best_probe_key: tuple[int, float, int] | None = None
    best_probe_eff_rms = float("inf")
    best_probe_meta: tuple[int, np.ndarray, np.ndarray, np.ndarray, float] | None = None

    for src_tag, center, n_u in planes:
        h_mat = np.eye(3, dtype=np.float64) - 2.0 * np.outer(n_u, n_u)
        if abs(float(np.linalg.det(h_mat)) + 1.0) > 1e-6:
            continue
        p_probe = (probe_pts_pair[src_tag] - center[None, :]) @ h_mat.T + center[None, :]
        n_probe = probe_nrm_pair[src_tag] @ h_mat.T
        for sign in signs:
            t_m, conv_m, fit_m, rms_m, n_in_m = _icp_single_sign(
                p_probe,
                n_probe,
                dst_pts,
                dst_normals,
                tree,
                sign,
                stages=_ICP_MULTISTART_PROBE_STAGES_MM,
            )
            key_m = _icp_candidate_rank_key(fit_m, rms_m, conv_m, n_in_m)
            if best_probe_key is None or key_m > best_probe_key:
                best_probe_key = key_m
                best_probe_eff_rms = _effective_icp_rms(fit_m, rms_m)
                best_probe_meta = (src_tag, center, h_mat, t_m, sign)

    if best_probe_meta is None or best_probe_eff_rms >= _CHIRALITY_PROBE_SKIP_RATIO * proper_eff_rms:
        return False, None, proper_eff_rms

    src_tag, center, h_mat, t_seed, sign_best = best_probe_meta
    p_work_mir = (work_pts_pair[src_tag] - center[None, :]) @ h_mat.T + center[None, :]
    n_work_mir = work_nrm_pair[src_tag] @ h_mat.T
    p_work_seed = p_work_mir @ t_seed[:3, :3].T + t_seed[:3, 3][None, :]
    n_work_seed = n_work_mir @ t_seed[:3, :3].T
    t_pol, _, _, _, _ = _icp_single_sign(
        p_work_seed,
        n_work_seed,
        dst_pts,
        dst_normals,
        tree,
        sign_best,
    )
    t_refl_se3 = _orthonormalize_se3(t_pol @ t_seed, name="chirality_refl_se3")

    full_pts_src = ios_pts_final if src_tag == 0 else ios_pts_init
    full_nrm_src = ios_normals_final if src_tag == 0 else ios_normals_init
    p_full_mir = (full_pts_src - center[None, :]) @ h_mat.T + center[None, :]
    n_full_mir = full_nrm_src @ h_mat.T
    p_full_end = p_full_mir @ t_refl_se3[:3, :3].T + t_refl_se3[:3, 3][None, :]
    n_full_end = n_full_mir @ t_refl_se3[:3, :3].T

    dists, idx = tree.query(p_full_end, k=1)
    cos_ang = np.einsum("ij,ij->i", n_full_end, sign_best * dst_normals[idx])
    inliers = (dists < _ICP_FINAL_MAX_DIST_MM) & (cos_ang >= _MIN_NORMAL_AGREEMENT)
    n_in = int(np.sum(inliers))
    if n_in < 6:
        return False, None, proper_eff_rms

    refl_fitness = float(n_in) / float(len(full_pts_src))
    refl_rms = float(np.sqrt(np.mean(dists[inliers] ** 2)))
    refl_eff_rms = _effective_icp_rms(refl_fitness, refl_rms)

    min_req_fit = max(_CHIRALITY_MIN_REFL_FITNESS, _CHIRALITY_MIN_REFL_FITNESS_FRAC * proper_fitness)
    quad_drop_mm = math.sqrt(max(proper_eff_rms ** 2 - refl_eff_rms ** 2, 0.0))
    is_improper = bool(
        refl_fitness >= min_req_fit
        and refl_eff_rms < _CHIRALITY_EFF_RMS_RATIO * proper_eff_rms
        and quad_drop_mm >= _CHIRALITY_MIN_QUAD_DROP_MM
    )
    return is_improper, refl_rms, proper_eff_rms


# ---------------------------------------------------------------------------
# API công khai
# ---------------------------------------------------------------------------
def evaluate_registration_gates(
    *,
    config: RegistrationConfig,
    det_rotation: float,
    estimated_scale: float | None,
    landmark_pairs: int,
    landmark_spread_ratio: float | None,
    icp_fitness: float | None,
    surface_rms_mm: float | None,
    landmark_drift_mm: float | None,
    heldout_tre_mm: float | None = None,
    reference_tooth_count: int | None = None,
    require_heldout_tre: bool = False,
    icp_converged: bool | None = None,
    target_coverage_ratio: float | None = None,
    extra_metrics: dict[str, float | int | bool | None] | None = None,
) -> GateReport:
    """Đánh giá toàn bộ cổng chất lượng registration theo chính sách fail-closed."""
    _validate_config(config)
    if not _is_bool(require_heldout_tre):
        raise RegistrationError(f"require_heldout_tre phải là bool, nhận {require_heldout_tre!r}")

    failed: list[str] = []

    det_val = _try_finite_float(det_rotation)
    if det_val is None or det_val <= 0.0 or abs(det_val - 1.0) > _DET_TOL:
        failed.append("det_rotation")

    scale_val = _try_finite_float(estimated_scale)
    scale_dev: float | None = None
    if scale_val is None or scale_val <= 0.0:
        failed.append("scale_deviation")
    else:
        scale_dev = max(scale_val, 1.0 / scale_val) - 1.0
        if scale_dev > float(config.max_scale_deviation):
            failed.append("scale_deviation")

    pairs_val = _try_strict_int(landmark_pairs)
    if pairs_val is None or pairs_val < int(config.min_landmark_pairs):
        failed.append("landmark_pairs")

    spread_val = _try_finite_float(landmark_spread_ratio)
    if (
        spread_val is None
        or spread_val < 0.0
        or spread_val > 1.0 + 1e-9
        or spread_val < float(config.min_landmark_spread_ratio)
    ):
        failed.append("landmark_spread_ratio")

    teeth_val: int | None = None
    if reference_tooth_count is not None:
        teeth_val = _try_strict_int(reference_tooth_count)
        if teeth_val is None or teeth_val < int(config.min_reference_teeth):
            failed.append("reference_tooth_count")

    conv_val: bool | None = None
    if icp_converged is not None:
        if not _is_bool(icp_converged):
            failed.append("icp_converged")
        else:
            conv_val = bool(icp_converged)
            if not conv_val:
                failed.append("icp_converged")

    fitness_val = _try_finite_float(icp_fitness)
    if (
        fitness_val is None
        or fitness_val < 0.0
        or fitness_val > 1.0
        or fitness_val < float(config.min_icp_fitness)
    ):
        failed.append("icp_fitness")

    rms_val = _try_finite_float(surface_rms_mm)
    if rms_val is None or rms_val < 0.0 or rms_val > float(config.max_surface_rms_mm):
        failed.append("surface_rms_mm")

    drift_val = _try_finite_float(landmark_drift_mm)
    if drift_val is None or drift_val < 0.0 or drift_val > float(config.max_landmark_drift_mm):
        failed.append("landmark_drift_mm")

    tre_val: float | None = None
    if heldout_tre_mm is None:
        if bool(require_heldout_tre):
            failed.append("heldout_tre_mm")
    else:
        tre_val = _try_finite_float(heldout_tre_mm)
        if tre_val is None or tre_val < 0.0 or tre_val > float(config.max_heldout_tre_mm):
            failed.append("heldout_tre_mm")

    cov_val: float | None = None
    if target_coverage_ratio is not None:
        cov_val = _try_finite_float(target_coverage_ratio)
        if (
            cov_val is None
            or cov_val < 0.0
            or cov_val > 1.0 + 1e-9
            or cov_val < float(config.min_landmark_spread_ratio)
        ):
            failed.append("target_coverage_ratio")

    metrics: dict[str, float | int | bool | None] = {
        "det_rotation": det_val,
        "estimated_scale": scale_val,
        "scale_deviation": scale_dev,
        "landmark_pairs": pairs_val,
        "landmark_spread_ratio": spread_val,
        "reference_tooth_count": teeth_val,
        "icp_converged": conv_val,
        "icp_fitness": fitness_val,
        "surface_rms_mm": rms_val,
        "landmark_drift_mm": drift_val,
        "heldout_tre_mm": tre_val,
        "target_coverage_ratio": cov_val,
    }
    if extra_metrics is not None:
        for k, v in extra_metrics.items():
            if k not in metrics:
                metrics[k] = v
    return GateReport(passed=(len(failed) == 0), failed_gates=tuple(failed), metrics=metrics)


def register_ios_to_cbct(
    ios_vertices: np.ndarray,
    ios_faces: np.ndarray,
    cbct_volume_or_surface: Volume | tuple[np.ndarray, np.ndarray],
    *,
    fit_landmarks_ios: np.ndarray,
    fit_landmarks_cbct: np.ndarray,
    config: RegistrationConfig,
    eval_landmarks_ios: np.ndarray | None = None,
    eval_landmarks_cbct: np.ndarray | None = None,
    reference_tooth_count: int | None = None,
    metal_gray_threshold: float | None = None,
    initial_transform_ios_to_cbct: np.ndarray | None = None,
    fixed_transform_ios_to_cbct: np.ndarray | None = None,
    landmark_volume: Volume | None = None,
    landmark_ids: tuple[str, ...] | None = None,
    target_teeth: LabelMap | None = None,
    opposing_teeth: LabelMap | None = None,
    tooth_ids_ios: tuple[int, ...] | None = None,
    tooth_ids_cbct: tuple[int, ...] | None = None,
    tooth_jaw: str | None = None,
) -> RegistrationResult:
    """Đăng ký cứng (rigid SE(3)) lưới IOS vào CBCT trong hệ tọa độ ``CBCT_LPS`` (mm).

    Parameters:
        ios_vertices: Mảng ``(N, 3)`` tọa độ đỉnh IOS (hữu hạn, không rỗng).
        ios_faces: Mảng ``(M, 3)`` chỉ số tam giác IOS hợp lệ.
        cbct_volume_or_surface: :class:`ivn.geom.dicom_io.Volume` trong ``CBCT_LPS``
            (mm) hoặc tuple ``(cbct_vertices, cbct_faces)`` trong ``CBCT_LPS`` (mm).
        fit_landmarks_ios: Mảng ``(K, 3)`` landmark khởi tạo trong hệ IOS.
        fit_landmarks_cbct: Mảng ``(K, 3)`` landmark tương ứng trong ``CBCT_LPS`` (mm).
        config: Cấu hình :class:`RegistrationConfig` đầy đủ 8 ngưỡng bắt buộc.
        eval_landmarks_ios: Landmark kiểm định giữ lại phía IOS (tùy chọn, không dùng để fit).
        eval_landmarks_cbct: Landmark kiểm định giữ lại phía CBCT (phải đi cặp với phía IOS).
        reference_tooth_count: Số răng tham chiếu có mặt trên cung hàm (tùy chọn).
        metal_gray_threshold: Ngưỡng giá trị xám (trong thang cường độ của ``Volume``) để
            loại vùng kim loại trước khi trích bề mặt. Nếu ``None``, dùng ước lượng thống kê
            bất biến dịch chuyển/tỷ lệ cường độ quanh ``fit_landmarks_cbct`` (không hardcode HU).
        initial_transform_ios_to_cbct: Tư thế khởi tạo ICP được cung cấp từ bên ngoài.
        fixed_transform_ios_to_cbct: Chỉ đo các cổng tại tư thế chỉnh tay đã khóa.
            Chế độ này không chạy ICP và không báo hội tụ ICP. Độ trôi luôn đo so với Kabsch.
        landmark_volume: Volume nguồn khi đích ICP là lưới. Nếu thiếu thì chỉ kiểm hình học.
        landmark_ids: ID mốc khớp theo thứ tự cặp, mặc định đánh số từ 1.
        target_teeth: Nhãn răng đúng hàm trong lưới CBCT.
        opposing_teeth: Nhãn răng hàm đối diện trong cùng lưới.
        tooth_ids_ios, tooth_ids_cbct, tooth_jaw: FDI for fit centers and expected
            jaw ("upper"/"lower"). Both sets are mandatory in this mode.
    """
    _validate_config(config)
    if initial_transform_ios_to_cbct is not None and fixed_transform_ios_to_cbct is not None:
        raise RegistrationError("Chỉ được truyền một tư thế khởi tạo hoặc tư thế cố định")
    supplied_pose_raw = (
        fixed_transform_ios_to_cbct
        if fixed_transform_ios_to_cbct is not None
        else initial_transform_ios_to_cbct
    )
    supplied_pose: np.ndarray | None = None
    if supplied_pose_raw is not None:
        pose_name = (
            "fixed_transform_ios_to_cbct"
            if fixed_transform_ios_to_cbct is not None
            else "initial_transform_ios_to_cbct"
        )
        supplied_pose = _validate_supplied_pose(supplied_pose_raw, pose_name)

    metal_thresh: float | None = None
    if metal_gray_threshold is not None:
        metal_thresh = _require_finite_float(metal_gray_threshold, "metal_gray_threshold")

    ref_teeth: int | None = None
    if reference_tooth_count is not None:
        ref_teeth = _require_strict_int(reference_tooth_count, "reference_tooth_count")
        if ref_teeth < 0:
            raise RegistrationError(f"reference_tooth_count không được âm, nhận {ref_teeth}")

    ios_v, ios_f = _validate_mesh(ios_vertices, ios_faces, "ios")
    fit_ios = _validate_points(fit_landmarks_ios, "fit_landmarks_ios", min_count=1)
    fit_cbct = _validate_points(fit_landmarks_cbct, "fit_landmarks_cbct", min_count=1)
    if tooth_ids_ios is not None or tooth_ids_cbct is not None or tooth_jaw is not None:
        if tooth_ids_ios is None or tooth_ids_cbct is None or tooth_jaw is None:
            raise RegistrationError("Missing FDI labels or expected jaw")
        _, fit_ios, fit_cbct = tooth_initial_pose(
            ToothCenters(tooth_ids_ios, fit_ios), ToothCenters(tooth_ids_cbct, fit_cbct),
            jaw=tooth_jaw, config=config,
        )
        if landmark_ids is None:
            landmark_ids = tuple(map(str, tooth_ids_ios))
    if fit_ios.shape != fit_cbct.shape:
        raise RegistrationError(
            f"fit_landmarks_ios {fit_ios.shape} và fit_landmarks_cbct {fit_cbct.shape} phải cùng shape"
        )

    # Kiểm tra hợp lệ cặp eval_landmarks_* nhưng KHÔNG sử dụng trước khi khóa transform cuối
    if (eval_landmarks_ios is None) != (eval_landmarks_cbct is None):
        raise RegistrationError("eval_landmarks_ios và eval_landmarks_cbct phải cùng None hoặc cùng được truyền")
    eval_ios: np.ndarray | None = None
    eval_cbct: np.ndarray | None = None
    if eval_landmarks_ios is not None and eval_landmarks_cbct is not None:
        eval_ios = _validate_points(eval_landmarks_ios, "eval_landmarks_ios", min_count=1)
        eval_cbct = _validate_points(eval_landmarks_cbct, "eval_landmarks_cbct", min_count=1)
        if eval_ios.shape != eval_cbct.shape:
            raise RegistrationError(
                f"eval_landmarks_ios {eval_ios.shape} và eval_landmarks_cbct {eval_cbct.shape} phải cùng shape"
            )
        if not _distinct_point_mask(eval_ios).all() or not _distinct_point_mask(eval_cbct).all():
            raise RegistrationError("eval_landmarks chứa điểm trùng lặp trên phía IOS hoặc CBCT")

    # Kiểm tra đầu vào CBCT (Volume hoặc surface tuple)
    is_volume = isinstance(cbct_volume_or_surface, Volume)
    vol_affine: np.ndarray | None = None
    vol_spacing: tuple[float, float, float] | None = None
    cbct_verts: np.ndarray | None = None
    cbct_faces: np.ndarray | None = None
    if is_volume:
        vol_affine, vol_spacing = _validate_volume(cbct_volume_or_surface)
    elif isinstance(cbct_volume_or_surface, tuple) and len(cbct_volume_or_surface) == 2:
        cbct_verts, cbct_faces = _validate_mesh(cbct_volume_or_surface[0], cbct_volume_or_surface[1], "cbct_surface")
    else:
        raise RegistrationError("cbct_volume_or_surface phải là Volume hoặc tuple (vertices, faces)")

    if is_volume:
        if landmark_volume is not None and landmark_volume is not cbct_volume_or_surface:
            raise RegistrationError("Hai volume CBCT khác nhau")
        landmark_volume = cbct_volume_or_surface
    support = landmark_enamel_support(
        landmark_volume, fit_cbct, landmark_ids=landmark_ids, target_teeth=target_teeth,
        opposing_teeth=opposing_teeth, metal_gray_threshold=metal_thresh,
    )
    if all(s.reason == "outside_fov" for s in support):
        raise RegistrationError("Tất cả landmark ngoài FOV CBCT: " + ", ".join(s.landmark_id for s in support))
    raw_fit_has_duplicates = not (
        bool(_distinct_point_mask(fit_ios).all()) and bool(_distinct_point_mask(fit_cbct).all())
    )
    # Mesh-only callers still receive geometric QC, explicitly without an enamel verdict.
    if landmark_volume is not None:
        keep = np.array([s.supported is True for s in support])
        fit_ios, fit_cbct = fit_ios[keep], fit_cbct[keep]
    if eval_ios is not None and eval_cbct is not None:
        if _has_point_overlap(fit_ios, eval_ios) or _has_point_overlap(fit_cbct, eval_cbct):
            raise RegistrationError("eval_landmarks trùng với fit_landmarks (rò rỉ mốc kiểm định)")
    fit_ios_distinct = _distinct_point_mask(fit_ios)
    fit_cbct_distinct = _distinct_point_mask(fit_cbct)
    fit_has_duplicates = raw_fit_has_duplicates or not (
        bool(fit_ios_distinct.all()) and bool(fit_cbct_distinct.all())
    )
    fit_indep_mask = fit_ios_distinct & fit_cbct_distinct
    fit_ios_indep = fit_ios[fit_indep_mask]
    fit_cbct_indep = fit_cbct[fit_indep_mask]
    support_metrics = {
        "landmark_enamel_evaluated": landmark_volume is not None and all(s.supported is not None for s in support),
        "landmark_enamel_rejected": len(support) - len(fit_cbct) if landmark_volume is not None else None,
        "duplicate_fit_landmarks": fit_has_duplicates,
        "independent_fit_pairs": int(len(fit_ios_indep)),
    }
    ios_normals = _compute_vertex_normals(ios_v, ios_f)
    valid_ios_mask = np.linalg.norm(ios_normals, axis=1) > 1e-9
    if int(np.sum(valid_ios_mask)) < 3:
        raise RegistrationError("Lưới IOS suy biến: không có đủ đỉnh có pháp tuyến hợp lệ")

    # Bước 1: Chẩn đoán chirality, scale landmark, độ trải và tiền căn chỉnh cứng Kabsch
    # Chỉ đếm và phân tích các cặp tương ứng độc lập (không trùng tọa độ ở bất kỳ phía nào).
    n_pairs = int(len(fit_ios_indep))
    det_rotation, lm_scale, intrinsic_spread_ratio = _analyze_landmarks(fit_ios_indep, fit_cbct_indep)
    lm_chirality_degenerate = _landmarks_chirality_degenerate(fit_ios_indep, fit_cbct_indep)
    spread_ratio = intrinsic_spread_ratio

    if n_pairs >= 3:
        t_init = _kabsch_se3(fit_ios_indep, fit_cbct_indep)
    else:
        t_init = np.eye(4, dtype=np.float64)
        assert_rigid(t_init, name="T_init_fallback")

    # Bước 2: Chặn sớm CHỈ với các lỗi tiền ICP bất khả hồi (phản chiếu, sai đơn vị nghiêm trọng,
    # thẳng hàng, thiếu mốc/răng, hoặc trùng mốc fit). Các sai số lấy mẫu scale nhỏ do nhiễu landmark
    # (~2–6%) và lệch tỷ lệ vừa (vd 1.15x/0.87x) sẽ đi qua ICP rồi được thẩm định lại trên bề mặt dày đặc.
    gross_scale_limit = max(_PRE_ICP_GROSS_SCALE_DEV, float(config.max_scale_deviation))
    pre_scale_bad = (
        lm_scale is None
        or lm_scale <= 0.0
        or (max(lm_scale, 1.0 / lm_scale) - 1.0) > gross_scale_limit
    )
    pre_det_bad = (not math.isfinite(det_rotation)) or det_rotation <= 0.0 or abs(det_rotation - 1.0) > _DET_TOL
    pre_pairs_bad = n_pairs < int(config.min_landmark_pairs)
    pre_spread_bad = spread_ratio < float(config.min_landmark_spread_ratio)
    pre_teeth_bad = (ref_teeth is not None) and (ref_teeth < int(config.min_reference_teeth))
    pre_dup_bad = fit_has_duplicates

    if pre_det_bad or pre_scale_bad or pre_pairs_bad or pre_spread_bad or pre_teeth_bad or pre_dup_bad:
        t_final = (supplied_pose.copy() if fixed_transform_ios_to_cbct is not None
                   else _orthonormalize_se3(t_init, name="transform_ios_to_cbct"))
        heldout_tre: float | None = None
        if eval_ios is not None and eval_cbct is not None:
            heldout_tre = _rms_distance(apply_transform(t_final, eval_ios), eval_cbct)
        # Report the returned pose on the supported independent pairs only. No ICP delta
        # exists on this path, and a fallback identity is not a landmark fit.
        if not pre_pairs_bad and not pre_dup_bad:
            support_metrics["landmark_rms_at_pose_mm"] = _rms_distance(
                apply_transform(t_final, fit_ios_indep), fit_cbct_indep
            )
            support_metrics["landmark_rms_pairs"] = n_pairs
        gate = evaluate_registration_gates(
            config=config,
            det_rotation=det_rotation,
            estimated_scale=lm_scale,
            landmark_pairs=n_pairs,
            landmark_spread_ratio=spread_ratio,
            icp_fitness=None,
            surface_rms_mm=None,
            landmark_drift_mm=None,
            heldout_tre_mm=heldout_tre,
            reference_tooth_count=ref_teeth,
            require_heldout_tre=(eval_ios is not None),
            icp_converged=None,
            extra_metrics=support_metrics,
        )
        if pre_dup_bad:
            gate = GateReport(False, (*gate.failed_gates, "duplicate_fit_landmarks"), gate.metrics)
        return RegistrationResult(
            transform_ios_to_cbct=t_final,
            heldout_tre_mm=heldout_tre,
            surface_rms_mm=None,
            icp_fitness=None,
            landmark_drift_mm=None,
            estimated_scale=lm_scale,
            det_rotation=det_rotation,
            gate=gate,
            enamel_support=support,
            frame="CBCT_LPS",
        )

    # Tinh chỉnh khởi tạo bằng lọc ngoại lai leave-one-out nếu có dư cặp landmark
    t_landmark, retained = _fit_with_indices(
        fit_ios,
        fit_cbct,
        min_keep=int(config.min_landmark_pairs),
        min_spread_ratio=float(config.min_landmark_spread_ratio),
    )
    t_init = t_landmark if supplied_pose is None else supplied_pose

    # Bước 3: Chuẩn bị bề mặt mục tiêu CBCT (cắt ROI trước nếu là Volume)
    ios_pts_valid = ios_v[valid_ios_mask]
    ios_normals_valid = ios_normals[valid_ios_mask]
    ios_pts_init = apply_transform(t_init, ios_pts_valid)
    ios_normals_init = ios_normals_valid @ t_init[:3, :3].T

    cov_dist_mm = _ICP_FINAL_MAX_DIST_MM
    if is_volume:
        assert isinstance(cbct_volume_or_surface, Volume)
        assert vol_affine is not None and vol_spacing is not None
        anchor_pts = np.vstack((ios_pts_init, fit_cbct))
        dst_pts, dst_normals, full_dst_pts, full_dst_normals, cov_dist_mm = (
            _extract_cbct_surface_and_arch_probe(
                cbct_volume_or_surface,
                vol_affine,
                vol_spacing,
                anchor_pts,
                fit_cbct,
                metal_thresh,
            )
        )
    else:
        assert cbct_verts is not None and cbct_faces is not None
        cbct_normals = _compute_vertex_normals(cbct_verts, cbct_faces)
        valid_cbct = np.linalg.norm(cbct_normals, axis=1) > 1e-9
        if int(np.sum(valid_cbct)) < 3:
            raise RegistrationError("Bề mặt CBCT suy biến: không có đủ đỉnh có pháp tuyến hợp lệ")
        all_dst_pts = cbct_verts[valid_cbct]
        all_dst_normals = cbct_normals[valid_cbct]
        full_dst_pts = all_dst_pts
        full_dst_normals = all_dst_normals
        # Cắt ROI mục tiêu quanh hộp bao IOS đã tiền căn chỉnh (giữ nguyên pháp tuyến đã tính trên toàn bề mặt)
        box_min = np.min(ios_pts_init, axis=0) - _SURFACE_CROP_MARGIN_MM
        box_max = np.max(ios_pts_init, axis=0) + _SURFACE_CROP_MARGIN_MM
        in_roi = np.all((all_dst_pts >= box_min[None, :]) & (all_dst_pts <= box_max[None, :]), axis=1)
        if int(np.sum(in_roi)) >= 6:
            dst_pts = all_dst_pts[in_roi]
            dst_normals = all_dst_normals[in_roi]
        else:
            dst_pts = all_dst_pts
            dst_normals = all_dst_normals

    # Bước 3b: Chuẩn hóa độ trải landmark theo cả kích thước lưới IOS lẫn bề mặt mục tiêu CBCT
    lm_target_extent_ratio = _relative_landmark_extent_ratio(
        fit_ios, ios_pts_valid, fit_cbct, full_dst_pts
    )
    if lm_target_extent_ratio is not None:
        spread_ratio = min(intrinsic_spread_ratio, lm_target_extent_ratio)

    # Bước 4: ICP point-to-plane hai chiều pháp tuyến kháng ngoại lai (+ multi-start khi cần)
    if fixed_transform_ios_to_cbct is not None:
        if len(ios_pts_init) < 6 or len(dst_pts) < 6:
            raise RegistrationError("Không đủ điểm bề mặt để kiểm định tư thế chỉnh tay")
        icp_tree = cKDTree(dst_pts)
        scores = []
        for sign in (1.0, -1.0):
            fitness, rms, n = _score_icp_pose(ios_pts_init, ios_normals_init, dst_normals, icp_tree, sign)
            rank = _icp_candidate_rank_key(fitness, rms, False, n)
            scores.append((rank, (fitness, rms, n, sign)))
        _, (icp_fitness, surface_rms_mm, n_inliers, normal_sign) = max(scores, key=lambda item: item[0])
        if n_inliers < 6:
            surface_rms_mm = None
        icp_converged = None
        t_total = t_init.copy()
    else:
        t_icp, icp_converged, icp_fitness, surface_rms_mm, normal_sign, icp_tree = _run_dual_winding_icp(
            ios_pts_init,
            ios_normals_init,
            dst_pts,
            dst_normals,
            t_init=t_init,
            fit_ios=fit_ios,
            fit_cbct=fit_cbct,
            min_keep=int(config.min_landmark_pairs),
            min_spread_ratio=float(config.min_landmark_spread_ratio),
        )
        t_total = _orthonormalize_se3(t_icp @ t_init, name="transform_ios_to_cbct")
    ios_pts_final = apply_transform(t_total, ios_pts_valid)
    ios_normals_final = ios_normals_valid @ t_total[:3, :3].T

    # Bước 4a: Đo độ phủ ngược gia trọng đòn bẩy không gian từ bề mặt mục tiêu CBCT về lưới IOS đã căn chỉnh
    target_coverage_ratio, raw_target_coverage_ratio, matched_target_extent_ratio = (
        _compute_target_coverage_ratio(
            ios_pts_final,
            ios_normals_final,
            full_dst_pts,
            full_dst_normals,
            normal_sign,
            max_dist_mm=cov_dist_mm,
        )
    )

    # Bước 4b: Kiểm chirality bề mặt 3D hậu ICP khi landmark đồng phẳng / suy biến hoặc phần dư cao
    chirality_refl_rms_mm: float | None = None
    chirality_proper_eff_rms_mm: float | None = None
    if det_rotation > 0.0 and icp_tree is not None:
        dists_fin, _ = icp_tree.query(ios_pts_final, k=1)
        surface_p95_mm = float(np.percentile(dists_fin, 95)) if len(dists_fin) > 0 else None
        need_chirality_check = (
            lm_chirality_degenerate
            or surface_rms_mm is None
            or surface_rms_mm > _CHIRALITY_TRIGGER_RMS_MM
            or surface_p95_mm is None
            or surface_p95_mm > _CHIRALITY_TRIGGER_P95_MM
            or icp_fitness < _CHIRALITY_TRIGGER_MIN_FITNESS
        )
        if need_chirality_check:
            is_improper, chirality_refl_rms_mm, chirality_proper_eff_rms_mm = _check_surface_chirality(
                ios_pts_init,
                ios_normals_init,
                ios_pts_final,
                ios_normals_final,
                dst_pts,
                dst_normals,
                icp_tree,
                normal_sign,
                fit_cbct,
                proper_fitness=icp_fitness,
                proper_rms_mm=surface_rms_mm,
            )
            if is_improper:
                det_rotation = -1.0

    # Bước 4c: Ước lượng tỷ lệ đẳng hướng & co giãn dị hướng 3D trên bề mặt dày đặc sau ICP:
    # - Khi ICP hội tụ sạch (converged, RMS & fitness đạt ngưỡng): ưu tiên surface_scale
    #   (với kiểm tra nhất quán so với lm_scale) để khử nhiễu lấy mẫu từ vài điểm mốc.
    # - Khi ICP chưa hội tụ sạch nhưng vẫn có đủ độ phủ bề mặt: CHỈ chọn giá trị bảo thủ
    #   (lệch 1.0 nhiều hơn) để phát hiện thêm méo tỷ lệ nhỏ bị che bởi nhiễu landmark,
    #   tuyệt đối không bao giờ làm giảm sai lệch tỷ lệ khi ICP không sạch.
    # - Đồng thời kiểm tra các hệ số co giãn chính dị hướng dọc trục PCA đủ đòn bẩy; nếu trục
    #   nào lệch 1.0 nhiều hơn ước lượng đẳng hướng thì lấy giá trị bảo thủ đó để không bỏ lọt
    #   biến dạng dị hướng triệt tiêu vết (vd (1.03, 0.97, 1.0)).
    estimated_scale = lm_scale
    isotropic_scale = lm_scale
    aniso_scale_min: float | None = None
    aniso_scale_max: float | None = None
    aniso_scale_dev: float | None = None
    aniso_scale_observable = False
    icp_fit_clean = (
        icp_converged
        and icp_tree is not None
        and surface_rms_mm is not None
        and surface_rms_mm <= min(float(config.max_surface_rms_mm), _SURFACE_SCALE_TRUST_MAX_RMS_MM)
        and icp_fitness >= float(config.min_icp_fitness)
    )
    if icp_tree is not None and icp_fitness >= float(config.min_icp_fitness):
        surface_scale = _estimate_surface_scale(
            ios_pts_final,
            ios_normals_final,
            dst_pts,
            dst_normals,
            icp_tree,
            normal_sign,
            min_spread_ratio=float(config.min_landmark_spread_ratio),
        )
        if surface_scale is not None:
            if lm_scale is None or lm_scale <= 0.0:
                estimated_scale = surface_scale
            elif icp_fit_clean:
                rel_disagree = max(lm_scale / surface_scale, surface_scale / lm_scale) - 1.0
                if rel_disagree <= _SURFACE_SCALE_LM_CONSISTENCY_DEV:
                    estimated_scale = surface_scale
                else:
                    dev_lm = max(lm_scale, 1.0 / lm_scale) - 1.0
                    dev_sf = max(surface_scale, 1.0 / surface_scale) - 1.0
                    estimated_scale = surface_scale if dev_sf >= dev_lm else lm_scale
            else:
                dev_lm = max(lm_scale, 1.0 / lm_scale) - 1.0
                dev_sf = max(surface_scale, 1.0 / surface_scale) - 1.0
                estimated_scale = surface_scale if dev_sf >= dev_lm else lm_scale
        isotropic_scale = estimated_scale

    if icp_tree is not None:
        aniso_max_trust_rms = max(
            _SURFACE_SCALE_TRUST_MAX_RMS_MM,
            min(float(config.max_surface_rms_mm), _SURFACE_SCALE_MAX_TRUST_RMS_MM),
        )
        aniso_scales = _estimate_surface_anisotropic_scales(
            ios_pts_final,
            ios_normals_final,
            dst_pts,
            dst_normals,
            icp_tree,
            normal_sign,
            min_spread_ratio=float(config.min_landmark_spread_ratio),
            max_trust_rms_mm=aniso_max_trust_rms,
        )
        if aniso_scales is not None:
            aniso_scale_observable = True
            aniso_scale_min = float(min(aniso_scales))
            aniso_scale_max = float(max(aniso_scales))
            worst_aniso, aniso_scale_dev = _worst_anisotropic_scale(aniso_scales)
            iso_dev = (
                (max(estimated_scale, 1.0 / estimated_scale) - 1.0)
                if (estimated_scale is not None and estimated_scale > 0.0)
                else -1.0
            )
            if aniso_scale_dev > iso_dev + _ANISO_RECIPROCAL_TIE_TOL:
                estimated_scale = worst_aniso

    # Bước 5: Đo drift landmark và TRE trên eval_landmarks_* (chỉ sau khi T_total đã khóa cứng)
    lm_init_lps = apply_transform(t_landmark, fit_ios)
    lm_final_lps = apply_transform(t_total, fit_ios)
    landmark_drift_mm = _rms_distance(lm_final_lps, lm_init_lps)
    # Compare the actual ICP seed to the result. A manual pose has no ICP
    # stage, so its reference stays the landmark solution, as for drift.
    before = lm_init_lps if initial_transform_ios_to_cbct is None else apply_transform(t_init, fit_ios)
    rms_before = _rms_distance(before[retained], fit_cbct[retained])
    rms_after = _rms_distance(lm_final_lps[retained], fit_cbct[retained])

    heldout_tre_mm: float | None = None
    if eval_ios is not None and eval_cbct is not None:
        pred_eval = apply_transform(t_total, eval_ios)
        heldout_tre_mm = _rms_distance(pred_eval, eval_cbct)

    extra_gate_metrics: dict[str, float | int | bool | None] = {
        **support_metrics,
        "landmark_rms_before_mm": rms_before,
        "landmark_rms_after_mm": rms_after,
        "landmark_delta_rms_mm": rms_after - rms_before,
        "rotation_weight_3deg": rotation_penalty(t_init, t_total, threshold_deg=3),
        "rotation_weight_15deg": rotation_penalty(t_init, t_total, threshold_deg=15),
        "landmark_rms_pairs": len(retained),
        "landmark_intrinsic_spread_ratio": intrinsic_spread_ratio,
        "landmark_target_extent_ratio": lm_target_extent_ratio,
        "raw_target_coverage_ratio": raw_target_coverage_ratio,
        "matched_target_extent_ratio": matched_target_extent_ratio,
        "chirality_surface_refl_rms_mm": chirality_refl_rms_mm,
        "chirality_surface_proper_eff_rms_mm": chirality_proper_eff_rms_mm,
        "isotropic_scale": isotropic_scale,
        "anisotropic_scale_observable": aniso_scale_observable,
        "anisotropic_scale_min": aniso_scale_min,
        "anisotropic_scale_max": aniso_scale_max,
        "anisotropic_scale_deviation": aniso_scale_dev,
    }
    gate = evaluate_registration_gates(
        config=config,
        det_rotation=det_rotation,
        estimated_scale=estimated_scale,
        landmark_pairs=n_pairs,
        landmark_spread_ratio=spread_ratio,
        icp_fitness=icp_fitness,
        surface_rms_mm=surface_rms_mm,
        landmark_drift_mm=landmark_drift_mm,
        heldout_tre_mm=heldout_tre_mm,
        reference_tooth_count=ref_teeth,
        require_heldout_tre=(eval_ios is not None),
        icp_converged=icp_converged,
        target_coverage_ratio=target_coverage_ratio,
        extra_metrics=extra_gate_metrics,
    )
    if not aniso_scale_observable and "scale_deviation" not in gate.failed_gates:
        gate = GateReport(False, (*gate.failed_gates, "scale_deviation"), gate.metrics)
    if fixed_transform_ios_to_cbct is not None:
        gate = GateReport(False, (*gate.failed_gates, FIXED_POSE_REQUIRES_STABILITY), gate.metrics)

    return RegistrationResult(
        transform_ios_to_cbct=t_total,
        heldout_tre_mm=heldout_tre_mm,
        surface_rms_mm=surface_rms_mm,
        icp_fitness=icp_fitness,
        landmark_drift_mm=landmark_drift_mm,
        estimated_scale=estimated_scale,
        det_rotation=det_rotation,
        gate=gate,
        enamel_support=support,
        frame="CBCT_LPS",
    )
