"""Hệ tọa độ — nơi DUY NHẤT được đổi LPS <-> RAS và kiểm tra transform.

Frame chuẩn của ImplantVN: CBCT_LPS (mm). 3D Slicer dùng RAS bên trong.
Agent nào đổi dấu tọa độ ở chỗ khác -> revert.
"""
from __future__ import annotations

import numpy as np

_LPS_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


class FrameError(Exception):
    pass


def lps_to_ras_points(p) -> np.ndarray:
    p = np.atleast_2d(np.asarray(p, float))
    return p * np.array([-1.0, -1.0, 1.0])


ras_to_lps_points = lps_to_ras_points  # phép đổi là tự nghịch đảo


def lps_to_ras_matrix(m_lps: np.ndarray) -> np.ndarray:
    """Đổi một transform 4x4 biểu diễn trong LPS sang RAS (và ngược lại: cùng công thức)."""
    m = np.asarray(m_lps, float)
    if m.shape != (4, 4):
        raise FrameError("transform phải 4x4")
    return _LPS_RAS @ m @ _LPS_RAS


ras_to_lps_matrix = lps_to_ras_matrix


def assert_rigid(m: np.ndarray, *, tol: float = 1e-6, name: str = "transform") -> None:
    """Rigid = xoay thuần + tịnh tiến. Phản chiếu (det=-1) = đảo trái/phải -> lỗi."""
    m = np.asarray(m, float)
    if m.shape != (4, 4) or not np.isfinite(m).all() or not np.allclose(m[3], [0, 0, 0, 1]):
        raise FrameError(f"{name}: không phải ma trận đồng nhất 4x4")
    R = m[:3, :3]
    if not np.allclose(R @ R.T, np.eye(3), atol=tol * 100):
        raise FrameError(f"{name}: có scale/shear")
    d = np.linalg.det(R)
    if d < 0:
        raise FrameError(f"{name}: phản chiếu (det={d:.3f}) — nghi đảo trái/phải")
    if abs(d - 1) > tol * 100:
        raise FrameError(f"{name}: det={d:.6f} ≠ 1")


def inverse_rigid(m: np.ndarray, *, name: str = "transform") -> np.ndarray:
    """Đảo chiều transform affine. Kiểm cả hai chiều trước khi dùng với apply."""
    m = np.asarray(m, float)
    assert_rigid(m, name=name)
    if not np.array_equal(m[3], [0, 0, 0, 1]):
        raise FrameError(f"{name}: hàng cuối phải là (0,0,0,1)")
    try:
        inverse = np.linalg.inv(m)
    except np.linalg.LinAlgError as exc:
        raise FrameError(f"{name}: không có nghịch đảo") from exc
    assert_rigid(inverse, name=f"inverse({name})")
    return inverse


def apply(m: np.ndarray, pts) -> np.ndarray:
    pts = np.atleast_2d(np.asarray(pts, float))
    return (np.c_[pts, np.ones(len(pts))] @ np.asarray(m, float).T)[:, :3]
