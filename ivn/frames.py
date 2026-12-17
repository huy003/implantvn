"""Hệ tọa độ — nơi DUY NHẤT được đổi LPS <-> RAS và kiểm tra transform.

Frame chuẩn của ImplantVN: CBCT_LPS (mm). 3D Slicer dùng RAS bên trong.
Agent nào đổi dấu tọa độ ở chỗ khác -> revert.
"""
from __future__ import annotations

import numpy as np

_LPS_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


class FrameError(Exception):
    pass


def _reject_bool_values(obj, name: str, *, _depth: int = 0) -> None:
    if _depth > 16:
        raise FrameError(f"{name}: cấu trúc lồng quá sâu")
    if isinstance(obj, (bool, np.bool_)):
        raise FrameError(f"{name}: không chấp nhận kiểu bool")
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            raise FrameError(f"{name}: không chấp nhận mảng kiểu bool")
        if obj.dtype == object:
            for item in obj.ravel():
                _reject_bool_values(item, name, _depth=_depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_bool_values(item, name, _depth=_depth + 1)
    elif hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, bytearray)):
        for item in obj:
            _reject_bool_values(item, name, _depth=_depth + 1)


def _as_points_nx3(p, name: str = "points") -> np.ndarray:
    _reject_bool_values(p, name)
    raw = np.asarray(p)
    if raw.dtype == bool or raw.dtype.kind not in "fiu":
        raise FrameError(f"{name}: phải là mảng số thực hữu hạn, nhận dtype={raw.dtype}")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FrameError(f"{name}: không chuyển được sang float64: {exc}") from exc
    if arr.ndim == 1:
        if arr.shape != (3,):
            raise FrameError(f"{name}: điểm 1D phải có shape (3,), nhận {arr.shape}")
        arr = arr.reshape(1, 3)
    elif arr.ndim == 2:
        if arr.shape[1] != 3:
            raise FrameError(f"{name}: mảng điểm phải có shape (N, 3), nhận {arr.shape}")
    else:
        raise FrameError(f"{name}: phải có shape (3,) hoặc (N, 3), nhận {arr.shape}")
    if arr.size > 0 and not np.isfinite(arr).all():
        raise FrameError(f"{name}: chứa giá trị NaN hoặc vô cực")
    return arr


def _as_matrix_4x4(m, name: str = "transform") -> np.ndarray:
    _reject_bool_values(m, name)
    raw = np.asarray(m)
    if raw.dtype == bool or raw.dtype.kind not in "fiu":
        raise FrameError(f"{name}: phải là ma trận số thực 4x4, nhận dtype={raw.dtype}")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise FrameError(f"{name}: không chuyển được sang float64: {exc}") from exc
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        raise FrameError(f"{name}: không phải ma trận hữu hạn 4x4")
    return arr


def lps_to_ras_points(p) -> np.ndarray:
    pts = _as_points_nx3(p, "points")
    return pts * np.array([-1.0, -1.0, 1.0])


ras_to_lps_points = lps_to_ras_points  # phép đổi là tự nghịch đảo


def lps_to_ras_matrix(m_lps: np.ndarray) -> np.ndarray:
    """Đổi một transform 4x4 biểu diễn trong LPS sang RAS (và ngược lại: cùng công thức)."""
    m = _as_matrix_4x4(m_lps, "transform")
    return _LPS_RAS @ m @ _LPS_RAS


ras_to_lps_matrix = lps_to_ras_matrix


def assert_rigid(m: np.ndarray, *, tol: float = 1e-6, name: str = "transform") -> None:
    """Rigid = xoay thuần + tịnh tiến. Phản chiếu (det=-1) = đảo trái/phải -> lỗi."""
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise FrameError(f"{name}: tol phải là số thực hữu hạn dương, nhận {tol!r}")
    tol_f = float(tol)
    if not np.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 1e-3:
        raise FrameError(f"{name}: tol phải hữu hạn trong (0, 1e-3], nhận {tol!r}")
    m = _as_matrix_4x4(m, name)
    if not np.array_equal(m[3], [0.0, 0.0, 0.0, 1.0]):
        raise FrameError(f"{name}: không phải ma trận đồng nhất 4x4 (hàng cuối phải là [0, 0, 0, 1])")
    R = m[:3, :3]
    with np.errstate(over="ignore", invalid="ignore"):
        ortho_err = float(np.max(np.abs(R @ R.T - np.eye(3))))
        d = float(np.linalg.det(R))
    if not np.isfinite(ortho_err) or ortho_err > tol_f:
        raise FrameError(f"{name}: có scale/shear")
    if not np.isfinite(d):
        raise FrameError(f"{name}: det không hữu hạn")
    if d < 0.0:
        raise FrameError(f"{name}: phản chiếu (det={d:.3f}) — nghi đảo trái/phải")
    if abs(d - 1.0) > tol_f:
        raise FrameError(f"{name}: det={d:.6f} ≠ 1")


def inverse_rigid(m: np.ndarray, *, name: str = "transform") -> np.ndarray:
    """Đảo chiều transform affine. Kiểm cả hai chiều trước khi dùng với apply."""
    m = _as_matrix_4x4(m, name)
    assert_rigid(m, name=name)
    if not np.array_equal(m[3], [0.0, 0.0, 0.0, 1.0]):
        raise FrameError(f"{name}: hàng cuối phải là (0,0,0,1)")
    try:
        inverse = np.linalg.inv(m)
    except np.linalg.LinAlgError as exc:
        raise FrameError(f"{name}: không có nghịch đảo") from exc
    if np.allclose(inverse[3], [0.0, 0.0, 0.0, 1.0], rtol=0.0, atol=1e-12):
        inverse[3] = [0.0, 0.0, 0.0, 1.0]
    assert_rigid(inverse, name=f"inverse({name})")
    return inverse


def apply(m: np.ndarray, pts) -> np.ndarray:
    mat = _as_matrix_4x4(m, "transform")
    arr = _as_points_nx3(pts, "points")
    if len(arr) == 0:
        return np.empty((0, 3), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        out = (np.c_[arr, np.ones(len(arr))] @ mat.T)[:, :3]
    if not np.isfinite(out).all():
        raise FrameError("apply: tọa độ sau biến đổi tràn giới hạn float64 (NaN/Inf)")
    return out
