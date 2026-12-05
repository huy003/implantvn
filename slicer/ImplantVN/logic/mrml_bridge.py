"""Clean MRML adapter bridging Slicer RAS nodes and ImplantVN CBCT_LPS data.

Design constraints (WP03_slicer_shell_SPEC.md, I009 section 4.2, AGENTS.md):
- Zero top-level ``import slicer`` or ``import vtk``: pure-Python math helpers
  can be imported and unit-tested outside Slicer.
- Slicer APIs are lazy-imported only at call time.
- Respects ``[k, j, i]`` NumPy axis order matching ``ivn.geom.dicom_io.Volume``.
- ALL LPS <-> RAS conversions go strictly through ``ivn.frames`` (never inline sign-flipping).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from ivn.frames import (
    FrameError,
    assert_rigid,
    lps_to_ras_matrix,
    lps_to_ras_points,
    ras_to_lps_matrix,
    ras_to_lps_points,
)


def _validate_homogeneous_4x4(mat: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(mat, dtype=float)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise FrameError(f"{name}: phải là ma trận 4x4 hữu hạn")
    if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise FrameError(f"{name}: hàng cuối phải là [0, 0, 0, 1]")
    return arr


def ijk_ras_to_ijk_lps(m_ijk_to_ras: np.ndarray) -> np.ndarray:
    """Convert voxel-to-RAS affine ``M_IJK->RAS`` to ``M_IJK->LPS = D @ M``.

    Unlike rigid world transforms (``D @ M @ D``), voxel indices ``[i, j, k]``
    are NOT in RAS/LPS space, so only the output world coordinates are
    converted via ``ivn.frames.ras_to_lps_points``.
    """
    m_ras = _validate_homogeneous_4x4(m_ijk_to_ras, "ijk_to_ras")
    m_lps = np.eye(4, dtype=float)
    m_lps[:3, :3] = ras_to_lps_points(m_ras[:3, :3].T).T
    m_lps[:3, 3] = ras_to_lps_points(m_ras[:3, 3])[0]
    return m_lps


def ijk_lps_to_ijk_ras(m_ijk_to_lps: np.ndarray) -> np.ndarray:
    """Convert voxel-to-LPS affine ``M_IJK->LPS`` to ``M_IJK->RAS = D @ M``."""
    m_lps = _validate_homogeneous_4x4(m_ijk_to_lps, "ijk_to_lps")
    m_ras = np.eye(4, dtype=float)
    m_ras[:3, :3] = lps_to_ras_points(m_lps[:3, :3].T).T
    m_ras[:3, 3] = lps_to_ras_points(m_lps[:3, 3])[0]
    return m_ras


def transform_ras_to_lps(m_ras: np.ndarray, *, name: str = "mrml_transform") -> np.ndarray:
    """Convert a rigid 4x4 RAS world transform to CBCT_LPS via ``ivn.frames``."""
    assert_rigid(m_ras, name=f"{name}_ras")
    m_lps = ras_to_lps_matrix(m_ras)
    assert_rigid(m_lps, name=f"{name}_lps")
    return m_lps


def transform_lps_to_ras(m_lps: np.ndarray, *, name: str = "lps_transform") -> np.ndarray:
    """Convert a rigid 4x4 CBCT_LPS world transform to Slicer RAS via ``ivn.frames``."""
    assert_rigid(m_lps, name=f"{name}_lps")
    m_ras = lps_to_ras_matrix(m_lps)
    assert_rigid(m_ras, name=f"{name}_ras")
    return m_ras


def points_ras_to_lps(pts_ras: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert ``(N, 3)`` RAS points to ``CBCT_LPS`` via ``ivn.frames``."""
    return ras_to_lps_points(pts_ras)


def points_lps_to_ras(pts_lps: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert ``(N, 3)`` ``CBCT_LPS`` points to Slicer RAS via ``ivn.frames``."""
    return lps_to_ras_points(pts_lps)


def _parent_world_matrix_ras(node: Any) -> Optional[np.ndarray]:
    import slicer  # type: ignore
    import vtk  # type: ignore

    parent_tf = node.GetParentTransformNode()
    if parent_tf is None:
        return None
    parent_vtk = vtk.vtkMatrix4x4()
    if not parent_tf.GetMatrixTransformToWorld(parent_vtk):
        raise FrameError(
            "Parent transform không phải biến đổi tuyến tính — từ chối để tránh sai lệch hình học"
        )
    m_parent = np.array(slicer.util.arrayFromVTKMatrix(parent_vtk), dtype=float, copy=True)
    assert_rigid(m_parent, name="parent_transform_ras")
    return m_parent


def volume_node_to_array_and_affine_lps(volume_node: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Extract deep-copied ``[k, j, i]`` array and ``IJK->LPS`` 4x4 affine from a Slicer volume."""
    import slicer  # type: ignore
    import vtk  # type: ignore

    if volume_node is None:
        raise FrameError("volume_node is None")

    vtk_mat = vtk.vtkMatrix4x4()
    volume_node.GetIJKToRASMatrix(vtk_mat)
    m_ras = np.array(slicer.util.arrayFromVTKMatrix(vtk_mat), dtype=float, copy=True)

    parent_ras = _parent_world_matrix_ras(volume_node)
    if parent_ras is not None:
        m_ras = parent_ras @ m_ras

    m_lps = ijk_ras_to_ijk_lps(m_ras)
    arr_kji = np.array(slicer.util.arrayFromVolume(volume_node), copy=True)
    return arr_kji, m_lps


def array_and_affine_lps_to_volume_node(
    arr_kji: np.ndarray,
    affine_ijk_to_lps: np.ndarray,
    *,
    name: str = "ImplantVN_Volume",
    node_class_name: str = "vtkMRMLScalarVolumeNode",
) -> Any:
    """Create a Slicer volume node from ``[k, j, i]`` array and ``IJK->LPS`` affine."""
    import slicer  # type: ignore

    arr = np.asarray(arr_kji)
    if arr.ndim != 3:
        raise FrameError(f"Volume phải là mảng 3D [k, j, i], nhận shape={arr.shape}")
    m_ras = ijk_lps_to_ijk_ras(affine_ijk_to_lps)
    return slicer.util.addVolumeFromArray(
        arr,
        ijkToRAS=m_ras,
        name=name,
        nodeClassName=node_class_name,
    )


def segmentation_node_to_binary_mask_lps(
    segmentation_node: Any,
    segment_id: str,
    reference_volume_node: Any,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract boolean ``[k, j, i]`` mask aligned to *reference_volume_node* and its ``IJK->LPS`` affine."""
    import slicer  # type: ignore

    if segmentation_node is None or reference_volume_node is None:
        raise FrameError("Thiếu segmentation_node hoặc reference_volume_node")

    _parent_world_matrix_ras(segmentation_node)
    _, affine_lps = volume_node_to_array_and_affine_lps(reference_volume_node)
    mask_u8 = slicer.util.arrayFromSegmentBinaryLabelmap(
        segmentation_node,
        segment_id,
        reference_volume_node,
    )
    mask_kji = np.asarray(mask_u8, dtype=bool).copy()
    return mask_kji, affine_lps


def set_linear_transform_from_lps(transform_node: Any, m_lps: np.ndarray) -> None:
    """Write a rigid ``CBCT_LPS`` 4x4 matrix onto a ``vtkMRMLLinearTransformNode``."""
    import vtk  # type: ignore

    if transform_node is None:
        raise FrameError("transform_node is None")
    m_ras = transform_lps_to_ras(m_lps, name="linear_transform")
    vtk_mat = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            vtk_mat.SetElement(r, c, float(m_ras[r, c]))
    transform_node.SetMatrixTransformToParent(vtk_mat)


def sync_layer_display_nodes(
    layer_states: Dict[str, Any],
    node_map: Dict[str, Any],
) -> None:
    """Apply ``LayerManager.get_effective_layers()`` visibility & opacity onto MRML nodes."""
    for layer_id, state in layer_states.items():
        node = node_map.get(layer_id)
        if node is None:
            continue
        display_node = node.GetDisplayNode() if hasattr(node, "GetDisplayNode") else None
        if display_node is None and hasattr(node, "CreateDefaultDisplayNodes"):
            node.CreateDefaultDisplayNodes()
            display_node = node.GetDisplayNode()
        if display_node is None:
            continue
        if hasattr(display_node, "SetVisibility"):
            display_node.SetVisibility(1 if state.visible else 0)
        if hasattr(display_node, "SetOpacity"):
            display_node.SetOpacity(float(state.opacity))
