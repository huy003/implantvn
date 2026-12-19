"""Oblique orthonormal implant-axis reslice matrices (CBCT_LPS -> Slicer RAS).

Enforces AGENTS.md rule 2 and WP03_slicer_shell_SPEC.md section 5.2:
- Constructs orthonormal right-handed frames in ``CBCT_LPS`` (mm).
- Converts ``CBCT_LPS`` -> Slicer ``RAS`` strictly through ``ivn.frames``
  (``lps_to_ras_points`` / ``lps_to_ras_matrix`` + ``assert_rigid``).
- Builds the 3 linked ``SliceToRAS`` matrices: ``Slice_BL``, ``Slice_MD``, and
  ``Slice_AxialImplant``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from ivn.frames import FrameError, assert_rigid, lps_to_ras_matrix, lps_to_ras_points


@dataclass(frozen=True)
class ImplantFrame:
    """Orthonormal implant basis in CBCT_LPS and converted Slicer RAS."""

    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    u_bl_lps: Tuple[float, float, float]
    v_md_lps: Tuple[float, float, float]
    center_lps: Tuple[float, float, float]
    depth_mm: float
    T_lps: np.ndarray
    T_ras: np.ndarray
    fallback_used: bool
    warning: Optional[str] = None


@dataclass(frozen=True)
class ReslicePlanes:
    """Three 4x4 SliceToRAS matrices for Slicer vtkMRMLSliceNode."""

    frame: ImplantFrame
    Slice_BL: np.ndarray
    Slice_MD: np.ndarray
    Slice_AxialImplant: np.ndarray

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "Slice_BL": self.Slice_BL,
            "Slice_MD": self.Slice_MD,
            "Slice_AxialImplant": self.Slice_AxialImplant,
        }


def _to_vec3(raw: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=float)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise FrameError(f"{name}: phải là vector 3 phần tử hữu hạn, nhận {raw!r}")
    return arr


def _orthonormal_fallback(axis_hat: np.ndarray) -> np.ndarray:
    """Fallback matching ivn/geom/geometry.py:_orthonormal when bl_dir is collinear."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis_hat, helper)
    n = float(np.linalg.norm(u))
    if n < 1e-12:
        raise FrameError("Không dựng được trục trực giao từ axis_lps")
    return u / n


def _build_slice_matrix(
    col_x: np.ndarray,
    col_y: np.ndarray,
    col_n: np.ndarray,
    origin: np.ndarray,
    name: str,
) -> np.ndarray:
    mat = np.eye(4, dtype=float)
    mat[:3, 0] = col_x
    mat[:3, 1] = col_y
    mat[:3, 2] = col_n
    mat[:3, 3] = origin
    assert_rigid(mat, name=name)
    return mat


def build_implant_frame(
    platform_lps: Sequence[float],
    axis_lps: Sequence[float],
    bl_dir_lps: Optional[Sequence[float]] = None,
    *,
    depth_mm: float = 0.0,
) -> ImplantFrame:
    """Construct the right-handed implant frame in ``CBCT_LPS`` and ``RAS``."""
    p0 = _to_vec3(platform_lps, "platform_lps")
    a_raw = _to_vec3(axis_lps, "axis_lps")
    a_norm = float(np.linalg.norm(a_raw))
    if not math.isfinite(a_norm) or a_norm < 1e-9:
        raise FrameError("axis_lps suy biến (độ dài ≈ 0)")
    a_hat = a_raw / a_norm

    if isinstance(depth_mm, bool) or not isinstance(depth_mm, (int, float)) or not math.isfinite(depth_mm):
        raise FrameError(f"depth_mm phải là số thực hữu hạn, nhận {depth_mm!r}")

    fallback_used = False
    warning: Optional[str] = None
    if bl_dir_lps is None:
        u_bl = _orthonormal_fallback(a_hat)
        fallback_used = True
        warning = "Chưa cung cấp hướng ngoài–trong (bl_dir_lps); dùng trục trực giao dự phòng."
    else:
        b_ref = _to_vec3(bl_dir_lps, "bl_dir_lps")
        b_perp = b_ref - float(np.dot(b_ref, a_hat)) * a_hat
        b_norm = float(np.linalg.norm(b_perp))
        if b_norm < 1e-6:
            u_bl = _orthonormal_fallback(a_hat)
            fallback_used = True
            warning = (
                "bl_dir_lps song song với trục implant; dùng trục trực giao dự phòng — "
                "bác sĩ cần xác nhận lại hướng ngoài–trong."
            )
        else:
            u_bl = b_perp / b_norm

    # Right-handed basis: det([u_bl, v_md, a_hat]) == +1 since v_md = a_hat x u_bl
    v_md = np.cross(a_hat, u_bl)
    v_norm = float(np.linalg.norm(v_md))
    if v_norm < 1e-9:
        raise FrameError("Không tạo được trục gần–xa trực giao")
    v_md = v_md / v_norm

    center_lps = p0 + float(depth_mm) * a_hat

    t_lps = _build_slice_matrix(u_bl, v_md, a_hat, center_lps, name="implant_reslice_lps")
    # Convert the 3 anatomical basis direction vectors and origin from LPS to RAS
    # (left-multiply by D via ivn.frames.lps_to_ras_points, preserving det=+1).
    u_ras = lps_to_ras_points(u_bl)[0]
    v_ras = lps_to_ras_points(v_md)[0]
    a_ras = lps_to_ras_points(a_hat)[0]
    c_ras = lps_to_ras_points(center_lps)[0]
    t_ras = _build_slice_matrix(u_ras, v_ras, a_ras, c_ras, name="implant_reslice_ras")
    # Also validate rigid world transform conversion via lps_to_ras_matrix
    assert_rigid(lps_to_ras_matrix(t_lps), name="implant_world_ras")

    return ImplantFrame(
        platform_lps=(float(p0[0]), float(p0[1]), float(p0[2])),
        axis_lps=(float(a_hat[0]), float(a_hat[1]), float(a_hat[2])),
        u_bl_lps=(float(u_bl[0]), float(u_bl[1]), float(u_bl[2])),
        v_md_lps=(float(v_md[0]), float(v_md[1]), float(v_md[2])),
        center_lps=(float(center_lps[0]), float(center_lps[1]), float(center_lps[2])),
        depth_mm=float(depth_mm),
        T_lps=t_lps,
        T_ras=t_ras,
        fallback_used=fallback_used,
        warning=warning,
    )


def compute_reslice_matrices(
    platform_lps: Sequence[float],
    axis_lps: Sequence[float],
    bl_dir_lps: Optional[Sequence[float]] = None,
    *,
    depth_mm: float = 0.0,
) -> ReslicePlanes:
    """Compute ``Slice_BL``, ``Slice_MD``, and ``Slice_AxialImplant`` in Slicer RAS.

    All LPS -> RAS coordinate conversion occurs solely through
    ``ivn.frames.lps_to_ras_matrix`` inside :func:`build_implant_frame`.
    """
    frame = build_implant_frame(
        platform_lps=platform_lps,
        axis_lps=axis_lps,
        bl_dir_lps=bl_dir_lps,
        depth_mm=depth_mm,
    )
    u_ras = frame.T_ras[:3, 0]
    v_ras = frame.T_ras[:3, 1]
    a_ras = frame.T_ras[:3, 2]
    c_ras = frame.T_ras[:3, 3]

    # Enforce world-Superior (+Z in RAS / +S in LPS) vertical view-up on longitudinal
    # slices (Slice_BL / Green, Slice_MD / Yellow) regardless of jaw arch.
    # On mandible implants (a_ras[2] <= 0), -a_ras points up; on maxilla implants
    # (a_ras[2] > 0), +a_ras points up. Negating N when flipping Y preserves right-handed
    # det(R) = +1 and keeps horizontal slice axis X (no left/right mirror).
    if float(a_ras[2]) > 0.0:
        # Slice_BL: X=u_ras, Y=+a_ras (Superior up), N=u_ras x a_ras = -v_ras
        slice_bl = _build_slice_matrix(u_ras, a_ras, -v_ras, c_ras, name="Slice_BL")
        # Slice_MD: X=v_ras, Y=+a_ras (Superior up), N=v_ras x a_ras = u_ras
        slice_md = _build_slice_matrix(v_ras, a_ras, u_ras, c_ras, name="Slice_MD")
    else:
        # Slice_BL: X=u_ras, Y=-a_ras (crest up, apex down), N=u_ras x (-a_ras) = v_ras
        slice_bl = _build_slice_matrix(u_ras, -a_ras, v_ras, c_ras, name="Slice_BL")
        # Slice_MD: X=v_ras, Y=-a_ras (crest up, apex down), N=v_ras x (-a_ras) = -u_ras
        slice_md = _build_slice_matrix(v_ras, -a_ras, -u_ras, c_ras, name="Slice_MD")
    # Slice_AxialImplant: X=u_ras, Y=v_ras, N=a_ras
    slice_axial = _build_slice_matrix(u_ras, v_ras, a_ras, c_ras, name="Slice_AxialImplant")

    return ReslicePlanes(
        frame=frame,
        Slice_BL=slice_bl,
        Slice_MD=slice_md,
        Slice_AxialImplant=slice_axial,
    )


def apply_reslice_to_slicer_nodes(
    planes: ReslicePlanes,
    slice_nodes: Dict[str, object],
) -> None:
    """Apply ``ReslicePlanes`` to Slicer ``vtkMRMLSliceNode`` objects at call time."""
    import vtk  # type: ignore

    mapping = planes.as_dict()
    for view_key, mat in mapping.items():
        node = slice_nodes.get(view_key)
        if node is None:
            continue
        assert_rigid(mat, name=view_key)
        vtk_mat = vtk.vtkMatrix4x4()
        for row in range(4):
            for col in range(4):
                vtk_mat.SetElement(row, col, float(mat[row, col]))
        node.SetSliceToRAS(vtk_mat)
        if hasattr(node, "UpdateMatrices"):
            node.UpdateMatrices()
