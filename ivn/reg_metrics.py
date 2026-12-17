"""Thống kê khoảng cách bề mặt có hướng (opt-in, WP K16): mean / RMS / max / min / tỉ lệ khớp.

Học từ BlueSkyPlan.exe!0x140939380 (L3: tích lũy mean, RMS = sqrt(sum d^2 / n), MAX có hướng, MIN,
tỉ lệ điểm khớp). ``max`` (Hausdorff có hướng) bắt lỗi cục bộ mà RMS che đi. Chỉ là số đo báo cáo;
KHÔNG tạo ``passed`` và không nới cổng nào. Không đủ điểm hợp lệ -> trả ``None`` (không trả 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import cKDTree

from ivn.frames import FrameError
from ivn.reg import RegistrationError
from ivn.reg_p2v import _array as _p2v_array
from ivn.reg_p2v import _rigid as _p2v_rigid


class SurfaceMetricsError(Exception):
    pass


@dataclass(frozen=True)
class SurfaceDistanceStats:
    n_points: int
    n_matched: int
    matched_fraction: float
    mean_mm: Optional[float]
    rms_mm: Optional[float]
    max_mm: Optional[float]   # Hausdorff có hướng nguồn -> đích (trên điểm khớp)
    min_mm: Optional[float]


def surface_distance_stats(
    src_pts: np.ndarray,
    transform: np.ndarray,
    dst_pts: np.ndarray,
    *,
    match_radius_mm: float,
) -> SurfaceDistanceStats:
    """Biến đổi ``src_pts`` bằng ``transform`` rồi đo khoảng cách tới điểm đích gần nhất.

    Điểm có khoảng cách > ``match_radius_mm`` (BẮT BUỘC) không tính vào mean/RMS/max/min nhưng giảm
    ``matched_fraction``; vì vậy một điểm lạc xa không thể làm RMS đẹp hơn mà không lộ ra ở tỉ lệ khớp.
    """
    try:
        s = _p2v_array(src_pts, "src_pts")
    except (RegistrationError, TypeError, ValueError) as exc:
        raise SurfaceMetricsError(f"src_pts: cần (N>=1, 3) hữu hạn: {exc}") from exc
    if s.ndim != 2 or s.shape[1] != 3 or len(s) == 0:
        raise SurfaceMetricsError("src_pts: cần (N>=1, 3) hữu hạn")
    try:
        d = _p2v_array(dst_pts, "dst_pts")
    except (RegistrationError, TypeError, ValueError) as exc:
        raise SurfaceMetricsError(f"dst_pts: cần (N>=1, 3) hữu hạn: {exc}") from exc
    if d.ndim != 2 or d.shape[1] != 3 or len(d) == 0:
        raise SurfaceMetricsError("dst_pts: cần (N>=1, 3) hữu hạn")
    try:
        t = _p2v_rigid(_p2v_array(transform, "transform"))
    except (RegistrationError, FrameError, TypeError, ValueError) as exc:
        raise SurfaceMetricsError(f"transform: cần ma trận biến đổi cứng SE(3) 4x4 hợp lệ: {exc}") from exc
    if (
        isinstance(match_radius_mm, (bool, np.bool_))
        or not isinstance(match_radius_mm, (int, float, np.integer, np.floating))
        or not math.isfinite(float(match_radius_mm))
        or float(match_radius_mm) <= 0.0
    ):
        raise SurfaceMetricsError("match_radius_mm: cần số hữu hạn > 0")
    p = s @ t[:3, :3].T + t[:3, 3]
    dist, _ = cKDTree(d).query(p, k=1)
    ok = dist <= float(match_radius_mm)
    n_ok = int(ok.sum())
    frac = float(n_ok) / float(len(s))
    if n_ok == 0:
        return SurfaceDistanceStats(len(s), 0, frac, None, None, None, None)
    dm = dist[ok]
    return SurfaceDistanceStats(
        len(s), n_ok, frac, float(dm.mean()), float(math.sqrt(float(np.mean(dm * dm)))),
        float(dm.max()), float(dm.min()),
    )
