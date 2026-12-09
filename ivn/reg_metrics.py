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
    s = np.asarray(src_pts, dtype=np.float64)
    d = np.asarray(dst_pts, dtype=np.float64)
    t = np.asarray(transform, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != 3 or len(s) == 0 or not np.all(np.isfinite(s)):
        raise SurfaceMetricsError("src_pts: cần (N>=1, 3) hữu hạn")
    if d.ndim != 2 or d.shape[1] != 3 or len(d) == 0 or not np.all(np.isfinite(d)):
        raise SurfaceMetricsError("dst_pts: cần (N>=1, 3) hữu hạn")
    if t.shape != (4, 4) or not np.all(np.isfinite(t)):
        raise SurfaceMetricsError("transform: cần 4x4 hữu hạn")
    if isinstance(match_radius_mm, bool) or not isinstance(match_radius_mm, (int, float)) \
            or not math.isfinite(float(match_radius_mm)) or float(match_radius_mm) <= 0.0:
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
