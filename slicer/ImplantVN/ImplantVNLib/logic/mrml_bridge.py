"""Clean MRML adapter bridging Slicer RAS nodes and ImplantVN CBCT_LPS data.

Design constraints (WP03_slicer_shell_SPEC.md, I009 section 4.2, AGENTS.md):
- Zero top-level ``import slicer`` or ``import vtk``: pure-Python math helpers
  can be imported and unit-tested outside Slicer.
- Slicer APIs are lazy-imported only at call time.
- Respects ``[k, j, i]`` NumPy axis order matching ``ivn.geom.dicom_io.Volume``.
- ALL LPS <-> RAS conversions go strictly through ``ivn.frames`` (never inline sign-flipping).
"""
from __future__ import annotations

import math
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
from ivn.geom.grid import GeometryError, validate_voxel_affine


class MRMLBridgeError(FrameError, GeometryError):
    """Fail-closed MRML coordinate / voxel-affine bridge validation error."""


def _has_bool_elements(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.dtype(bool):
            return True
        if obj.dtype == object:
            return any(_has_bool_elements(item) for item in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool_elements(item) for item in obj)
    return False


def _validate_homogeneous_4x4(mat: np.ndarray, name: str) -> np.ndarray:
    if mat is None or isinstance(mat, (str, bytes, bytearray)) or _has_bool_elements(mat) or np.iscomplexobj(mat):
        raise MRMLBridgeError(f"{name}: không chấp nhận ma trận boolean, chuỗi hoặc số phức")
    try:
        arr = np.array(mat, dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise MRMLBridgeError(f"{name}: phải là ma trận 4x4 hữu hạn") from exc
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        raise MRMLBridgeError(f"{name}: phải là ma trận 4x4 hữu hạn")
    if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise MRMLBridgeError(f"{name}: hàng cuối phải là [0, 0, 0, 1]")
    return arr


def _validate_voxel_affine_4x4(mat: np.ndarray, name: str) -> np.ndarray:
    arr = _validate_homogeneous_4x4(mat, name)
    try:
        return validate_voxel_affine(arr, name=name)
    except GeometryError as exc:
        raise MRMLBridgeError(str(exc)) from exc


def ijk_ras_to_ijk_lps(m_ijk_to_ras: np.ndarray) -> np.ndarray:
    """Convert voxel-to-RAS affine ``M_IJK->RAS`` to ``M_IJK->LPS = D @ M``.

    Unlike rigid world transforms (``D @ M @ D``), voxel indices ``[i, j, k]``
    are NOT in RAS/LPS space, so only the output world coordinates are
    converted via ``ivn.frames.ras_to_lps_points``.
    """
    m_ras = _validate_voxel_affine_4x4(m_ijk_to_ras, "ijk_to_ras")
    m_lps = np.eye(4, dtype=float)
    m_lps[:3, :3] = ras_to_lps_points(m_ras[:3, :3].T).T
    m_lps[:3, 3] = ras_to_lps_points(m_ras[:3, 3])[0]
    return _validate_voxel_affine_4x4(m_lps, "ijk_to_lps")


def ijk_lps_to_ijk_ras(m_ijk_to_lps: np.ndarray) -> np.ndarray:
    """Convert voxel-to-LPS affine ``M_IJK->LPS`` to ``M_IJK->RAS = D @ M``."""
    m_lps = _validate_voxel_affine_4x4(m_ijk_to_lps, "ijk_to_lps")
    m_ras = np.eye(4, dtype=float)
    m_ras[:3, :3] = lps_to_ras_points(m_lps[:3, :3].T).T
    m_ras[:3, 3] = lps_to_ras_points(m_lps[:3, 3])[0]
    return _validate_voxel_affine_4x4(m_ras, "ijk_to_ras")


def _validate_points_array(pts: Any, name: str) -> np.ndarray:
    if (
        pts is None
        or isinstance(pts, (str, bytes, bytearray))
        or _has_bool_elements(pts)
        or np.iscomplexobj(pts)
    ):
        raise FrameError(f"{name}: không chấp nhận tọa độ điểm boolean, chuỗi hoặc số phức")
    try:
        arr = np.asarray(pts, dtype=float)
    except (TypeError, ValueError) as exc:
        raise FrameError(f"{name}: phải là tọa độ điểm 3D hữu hạn") from exc
    if not (arr.shape == (3,) or (arr.ndim == 2 and arr.shape[1] == 3)) or not np.all(np.isfinite(arr)):
        raise FrameError(f"{name}: phải có shape (3,) hoặc (N, 3) hữu hạn")
    return arr


class _FallbackVTKMatrix4x4:
    """Pure-Python vtkMatrix4x4-compatible buffer for headless parent-transform validation."""

    def __init__(self) -> None:
        self._m = np.eye(4, dtype=float)

    def Identity(self) -> None:
        self._m[:] = np.eye(4, dtype=float)

    def Zero(self) -> None:
        self._m[:] = 0.0

    def SetElement(self, r: int, c: int, val: float) -> None:
        if isinstance(val, (bool, np.bool_)):
            raise TypeError("vtkMatrix4x4 element cannot be bool")
        self._m[int(r), int(c)] = float(val)

    def GetElement(self, r: int, c: int) -> float:
        return float(self._m[int(r), int(c)])

    def DeepCopy(self, seq: Any) -> None:
        if hasattr(seq, "GetElement"):
            for r in range(4):
                for c in range(4):
                    self._m[r, c] = float(seq.GetElement(r, c))
        else:
            if _has_bool_elements(seq):
                raise TypeError("vtkMatrix4x4 DeepCopy cannot accept bool")
            arr = np.asarray(seq, dtype=float).reshape(4, 4)
            self._m[:] = arr


def transform_ras_to_lps(m_ras: np.ndarray, *, name: str = "mrml_transform") -> np.ndarray:
    """Convert a rigid 4x4 RAS world transform to CBCT_LPS via ``ivn.frames``."""
    clean_ras = _validate_homogeneous_4x4(m_ras, f"{name}_ras")
    assert_rigid(clean_ras, name=f"{name}_ras")
    m_lps = ras_to_lps_matrix(clean_ras)
    assert_rigid(m_lps, name=f"{name}_lps")
    return m_lps


def transform_lps_to_ras(m_lps: np.ndarray, *, name: str = "lps_transform") -> np.ndarray:
    """Convert a rigid 4x4 CBCT_LPS world transform to Slicer RAS via ``ivn.frames``."""
    clean_lps = _validate_homogeneous_4x4(m_lps, f"{name}_lps")
    assert_rigid(clean_lps, name=f"{name}_lps")
    m_ras = lps_to_ras_matrix(clean_lps)
    assert_rigid(m_ras, name=f"{name}_ras")
    return m_ras


def points_ras_to_lps(pts_ras: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert ``(N, 3)`` RAS points to ``CBCT_LPS`` via ``ivn.frames``."""
    return ras_to_lps_points(_validate_points_array(pts_ras, "points_ras"))


def points_lps_to_ras(pts_lps: Sequence[Sequence[float]]) -> np.ndarray:
    """Convert ``(N, 3)`` ``CBCT_LPS`` points to Slicer RAS via ``ivn.frames``."""
    return lps_to_ras_points(_validate_points_array(pts_lps, "points_lps"))


def _parent_world_matrix_ras(node: Any) -> Optional[np.ndarray]:
    get_parent = getattr(node, "GetParentTransformNode", None)
    if not callable(get_parent):
        return None
    parent_tf = get_parent()
    if parent_tf is None:
        return None
    get_to_world = getattr(parent_tf, "GetMatrixTransformToWorld", None)
    if not callable(get_to_world):
        raise FrameError(
            "Parent transform thiếu GetMatrixTransformToWorld khả gọi — từ chối để tránh sai lệch hình học"
        )
    try:
        import vtk  # type: ignore

        parent_vtk: Any = vtk.vtkMatrix4x4()
    except ImportError:
        parent_vtk = _FallbackVTKMatrix4x4()

    try:
        ok = get_to_world(parent_vtk)
    except Exception as exc:
        raise FrameError(f"Không đọc được ma trận tuyến tính từ parent transform: {exc}") from exc
    if (
        ok is False
        or (isinstance(ok, (int, np.integer)) and int(ok) == 0)
        or not ok
    ):
        raise FrameError(
            "Parent transform không phải biến đổi tuyến tính — từ chối để tránh sai lệch hình học"
        )
    try:
        m_parent = np.array(
            [[float(parent_vtk.GetElement(r, c)) for c in range(4)] for r in range(4)],
            dtype=float,
        )
    except Exception as exc:
        raise FrameError(f"Ma trận parent transform không hợp lệ: {exc}") from exc
    _validate_homogeneous_4x4(m_parent, "parent_transform_ras")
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


def model_node_from_mesh_lps(
    vertices_lps: Sequence[Sequence[float]],
    faces: Sequence[Sequence[int]],
    *,
    name: str,
    color_rgb: Sequence[float] = (0.8, 0.8, 0.8),
    opacity: float = 1.0,
) -> Any:
    """Create a ``vtkMRMLModelNode`` from a ``CBCT_LPS`` triangle mesh (converted to RAS via ``ivn.frames``)."""
    if _has_bool_elements(vertices_lps) or np.iscomplexobj(vertices_lps):
        raise FrameError(f"{name}: vertices không chấp nhận kiểu boolean hoặc số phức")
    if _has_bool_elements(faces) or np.iscomplexobj(faces):
        raise FrameError(f"{name}: faces không chấp nhận kiểu boolean hoặc số phức")
    try:
        verts = np.asarray(vertices_lps, dtype=float)
        raw_tris = np.asarray(faces)
    except (TypeError, ValueError) as exc:
        raise FrameError(f"{name}: vertices/faces không chuyển đổi được thành mảng số hợp lệ") from exc
    if raw_tris.dtype.kind not in "iu":
        raise FrameError(f"{name}: faces phải là chỉ số số nguyên (không chấp nhận float)")
    tris = raw_tris.astype(np.int64, copy=False)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] == 0 or not np.all(np.isfinite(verts)):
        raise FrameError(f"{name}: vertices phải là (N, 3) hữu hạn")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.size == 0 or tris.min() < 0 or tris.max() >= len(verts):
        raise FrameError(f"{name}: faces phải là (M, 3) với chỉ số hợp lệ")
    if (
        _has_bool_elements(color_rgb)
        or _has_bool_elements(opacity)
        or np.iscomplexobj(color_rgb)
        or np.iscomplexobj(opacity)
    ):
        raise FrameError(f"{name}: color_rgb/opacity không chấp nhận kiểu boolean hoặc số phức")
    try:
        rgb = np.asarray(color_rgb, dtype=float)
        op_val = float(opacity)
    except (TypeError, ValueError) as exc:
        raise FrameError(f"{name}: color_rgb và opacity phải là số thực hữu hạn") from exc
    if rgb.shape != (3,) or not np.all(np.isfinite(rgb)) or not math.isfinite(op_val):
        raise FrameError(f"{name}: color_rgb và opacity phải hữu hạn")
    verts_ras = points_lps_to_ras(verts)

    import slicer  # type: ignore
    import vtk  # type: ignore

    points = vtk.vtkPoints()
    for x, y, z in verts_ras:
        points.InsertNextPoint(float(x), float(y), float(z))
    cells = vtk.vtkCellArray()
    for a, b, c in tris:
        cells.InsertNextCell(3)
        cells.InsertCellPoint(int(a))
        cells.InsertCellPoint(int(b))
        cells.InsertCellPoint(int(c))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)

    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
    node.SetAndObservePolyData(poly)
    node.CreateDefaultDisplayNodes()
    disp = node.GetDisplayNode()
    if disp is not None:
        disp.SetColor(float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2]))
        disp.SetOpacity(float(opacity))
    return node


def line_markup_from_points_lps(
    p0_lps: Sequence[float],
    p1_lps: Sequence[float],
    *,
    name: str,
    color_rgb: Sequence[float] = (1.0, 0.4, 0.0),
) -> Any:
    """Create a ``vtkMRMLMarkupsLineNode`` between two ``CBCT_LPS`` points (stored as RAS)."""
    import slicer  # type: ignore

    pts_ras = points_lps_to_ras([list(p0_lps), list(p1_lps)])
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsLineNode", name)
    for x, y, z in pts_ras:
        node.AddControlPoint(float(x), float(y), float(z))
    node.CreateDefaultDisplayNodes()
    disp = node.GetDisplayNode()
    if disp is not None:
        disp.SetSelectedColor(float(color_rgb[0]), float(color_rgb[1]), float(color_rgb[2]))
    return node


def segmentation_node_from_masks_lps(
    masks: Dict[str, Any],
    specs: Dict[str, Any],
    reference_volume_node: Any,
    *,
    name: str = "ImplantVN_Segmentation",
) -> Any:
    """Create a segmentation node, one fixed-colour segment per mask (masks share the reference grid).

    ``masks[key]`` is a bool ``[k, j, i]`` array; ``specs[key]`` has ``segment_id``, ``name_vi``, ``color_rgb``.
    """
    import slicer  # type: ignore

    seg_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
    seg_node.CreateDefaultDisplayNodes()
    seg_node.SetReferenceImageGeometryParameterFromVolumeNode(reference_volume_node)
    segmentation = seg_node.GetSegmentation()
    for key, mask in masks.items():
        spec = specs[key]
        segmentation.AddEmptySegment(spec.segment_id, spec.name_vi)
        segment = segmentation.GetSegment(spec.segment_id)
        segment.SetColor(*[float(c) for c in spec.color_rgb])
        slicer.util.updateSegmentBinaryLabelmapFromArray(
            np.asarray(mask, dtype=np.uint8),
            seg_node,
            spec.segment_id,
            reference_volume_node,
        )
    seg_node.CreateClosedSurfaceRepresentation()
    return seg_node
