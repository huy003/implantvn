"""Đẩy ca mẫu thật vào MRML: CBCT + lưới IOS (lazy ``slicer``/``vtk``; test bằng fake module).

Lưới hiển thị đúng tọa độ file (CHƯA đăng ký với CBCT), tên node ghi rõ để không gây hiểu nhầm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List

import numpy as np

from .demo_case import SegmentSpec
from .mrml_bridge import array_and_affine_lps_to_volume_node, points_lps_to_ras, segmentation_node_from_masks_lps
from .real_sample import REAL_BANNER_VI, RealSampleBundle

REAL_SEGMENT_SPECS = {
    "mandible": SegmentSpec("mandible", "ivn_mandible", "Xương hàm dưới (AI nháp)", (0.93, 0.86, 0.66), "bone"),
    "maxilla_skull": SegmentSpec("maxilla_skull", "ivn_maxilla", "Xương hàm trên/sọ (AI nháp)", (0.85, 0.80, 0.60), "bone"),
    "lower_teeth": SegmentSpec("lower_teeth", "ivn_lower_teeth", "Răng dưới (AI nháp)", (1.0, 1.0, 0.95), "teeth"),
    "upper_teeth": SegmentSpec("upper_teeth", "ivn_upper_teeth", "Răng trên (AI nháp)", (0.95, 0.95, 0.85), "teeth"),
    "mandibular_canal": SegmentSpec("mandibular_canal", "ivn_canal", "Ống thần kinh hàm dưới (AI nháp)", (1.0, 0.85, 0.10), "canal"),
}
_COLORS = ((0.85, 0.80, 0.75), (0.70, 0.78, 0.90), (0.90, 0.75, 0.75), (0.75, 0.90, 0.75))


def _fast_model_node(vertices_lps: np.ndarray, faces: np.ndarray, *, name: str, color: Any, opacity: float) -> Any:
    import slicer  # type: ignore
    import vtk  # type: ignore
    from vtk.util import numpy_support  # type: ignore

    verts = np.asarray(vertices_lps, dtype=float)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or not np.all(np.isfinite(verts)):
        raise ValueError(f"{name}: vertices phải là (N, 3) hữu hạn")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.size == 0 or tris.min() < 0 or tris.max() >= len(verts):
        raise ValueError(f"{name}: faces phải là (M, 3) với chỉ số hợp lệ")
    points = vtk.vtkPoints()
    points.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(points_lps_to_ras(verts)), deep=True))
    conn = np.hstack([np.full((len(tris), 1), 3, dtype=np.int64), tris]).ravel()
    cells = vtk.vtkCellArray()
    cells.SetCells(len(tris), numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True))
    poly = vtk.vtkPolyData()
    poly.SetPoints(points)
    poly.SetPolys(cells)
    node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
    node.SetAndObservePolyData(poly)
    node.CreateDefaultDisplayNodes()
    disp = node.GetDisplayNode()
    if disp is not None:
        disp.SetColor(*[float(c) for c in color])
        disp.SetOpacity(float(opacity))
    return node


@dataclass
class RealSampleSceneRefs:
    volume_node: Any = None
    mesh_nodes: List[Any] = field(default_factory=list)
    disclaimer: str = REAL_BANNER_VI
    segmentation_node: Any = None
    groups: Dict[str, List[Any]] = field(default_factory=dict)

    def all_nodes(self) -> List[Any]:
        seg = [self.segmentation_node] if self.segmentation_node is not None else []
        return ([self.volume_node] if self.volume_node is not None else []) + list(self.mesh_nodes) + seg

    def remove_all(self) -> None:
        import slicer  # type: ignore

        for node in self.all_nodes():
            slicer.mrmlScene.RemoveNode(node)
        self.mesh_nodes.clear()
        self.volume_node = None
        self.groups.clear()

    def layer_node_map(self) -> Dict[str, Any]:
        return {"cbct_volume": self.volume_node} if self.volume_node is not None else {}

    def apply_gate_visibility(self, can_open_step: Callable[[int], bool]) -> Dict[str, bool]:
        """Ca thật: CBCT và lưới luôn hiện (dữ liệu thô); khóa bước chỉ chặn quy trình, không ẩn dữ liệu."""
        return {"volume": True, "meshes": True}


def load_real_sample_scene(bundle: RealSampleBundle) -> RealSampleSceneRefs:
    prefix = f"ImplantVN_{bundle.case_key.upper()}"
    refs = RealSampleSceneRefs(disclaimer=bundle.disclaimer_vi)
    refs.volume_node = array_and_affine_lps_to_volume_node(
        bundle.volume_data, bundle.volume_affine_lps, name=f"{prefix}_CBCT"
    )
    for i, m in enumerate(bundle.meshes):
        refs.mesh_nodes.append(
            _fast_model_node(
                m.vertices_lps, m.faces, name=f"{prefix}_{m.name}_CHUA_DANG_KY",
                color=_COLORS[i % len(_COLORS)], opacity=0.7,
            )
        )
    refs.groups = {"volume": [refs.volume_node], "meshes": list(refs.mesh_nodes)}
    if bundle.masks:
        refs.segmentation_node = segmentation_node_from_masks_lps(
            {k: v for k, v in bundle.masks.items() if k in REAL_SEGMENT_SPECS}, REAL_SEGMENT_SPECS,
            refs.volume_node, name=f"{prefix}_Segmentation_DentalSegmentator_AI_NHAP",
        )
        refs.groups["segmentation"] = [refs.segmentation_node]
    return refs


__all__ = ["RealSampleSceneRefs", "load_real_sample_scene"]
