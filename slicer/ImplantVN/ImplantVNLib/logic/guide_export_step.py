"""Step 7 adapter for research guide export, importable outside Slicer."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ivn import frames
from ivn.guide_pipeline import GuidePipelineError, GuidePipelineResult, run_guide_pipeline

from .mrml_bridge import _parent_world_matrix_ras

STEP_INDEX = 7
STATUS_TEXT = "RESEARCH ONLY · ESTIMATED · Bản nháp cần bác sĩ xác nhận"


def _model_or_markup_transform(node: Any) -> Optional[np.ndarray]:
    if node.GetParentTransformNode() is None:
        return None
    try:
        transform = _parent_world_matrix_ras(node)
    except frames.FrameError as exc:
        raise GuidePipelineError(str(exc)) from exc
    if not np.all(np.isfinite(transform)):
        raise GuidePipelineError("Transform MRML chứa tọa độ không hữu hạn")
    return transform


def mesh_from_model_node(node: Any) -> tuple[np.ndarray, np.ndarray]:
    """Read a registered model's triangles and apply its rigid world pose."""
    if node is None or node.GetPolyData() is None or node.GetPolyData().GetNumberOfPoints() == 0:
        raise GuidePipelineError("Chọn model IOS đã đăng ký với CBCT")
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkFiltersCore import vtkTriangleFilter

    triangles = vtkTriangleFilter()
    triangles.SetInputData(node.GetPolyData())
    triangles.PassLinesOff()
    triangles.PassVertsOff()
    triangles.Update()
    mesh = triangles.GetOutput()
    if mesh.GetNumberOfPolys() == 0:
        raise GuidePipelineError("Model IOS không có mặt tam giác")
    vertices = vtk_to_numpy(mesh.GetPoints().GetData())
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).astype(np.int64).reshape(-1, 3)
    transform = _model_or_markup_transform(node)
    if transform is not None:
        vertices = frames.apply(transform, vertices)
    return frames.ras_to_lps_points(vertices), faces


def points_from_markups_node(node: Any, *, minimum: int = 3) -> np.ndarray:
    """Read placed world points through the single RAS-to-LPS conversion."""
    if node is None:
        raise GuidePipelineError("Chọn đường viền máng")
    _model_or_markup_transform(node)
    points = []
    for index in range(node.GetNumberOfControlPoints()):
        if node.GetNthControlPointPositionStatus(index) != node.PositionDefined:
            continue
        point = [0.0, 0.0, 0.0]
        if not node.GetNthControlPointPositionWorld(index, point):
            raise GuidePipelineError("Không đọc được tọa độ điểm markups")
        points.append(point)
    if len(points) < minimum:
        raise GuidePipelineError(f"Cần ít nhất {minimum} điểm markups đã đặt")
    return frames.ras_to_lps_points(points)


def registered_ios_key(model: Any) -> Any:
    """Identify both the registered mesh and its world pose without copying triangles."""
    transform = model.GetParentTransformNode() if model is not None else None
    if transform is None:
        return None
    import vtk

    matrix = vtk.vtkMatrix4x4()
    if not transform.GetMatrixTransformToWorld(matrix):
        return None
    values = tuple(matrix.GetElement(i, j) for i in range(4) for j in range(4))
    mesh = model.GetPolyData() if hasattr(model, "GetPolyData") else None
    return model.GetID(), mesh.GetMTime() if mesh is not None else None, values


class GuideExportStep:
    def __init__(self) -> None:
        self.last_result: Optional[GuidePipelineResult] = None

    def reset(self) -> None:
        self.last_result = None

    def export(
        self,
        vertices: Any,
        faces: Any,
        *,
        footprint_node: Any = None,
        footprint_points_lps: Any = None,
        **pipeline_inputs: Any,
    ) -> GuidePipelineResult:
        self.reset()
        if (footprint_node is None) == (footprint_points_lps is None):
            raise GuidePipelineError("Chọn một đường viền Closed Curve hoặc danh sách điểm LPS")
        if footprint_node is not None:
            footprint_points_lps = points_from_markups_node(footprint_node)
        self.last_result = run_guide_pipeline(
            vertices, faces, footprint_points_lps=footprint_points_lps, **pipeline_inputs,
        )
        return self.last_result


def register_guide_export_step(session: Any) -> GuideExportStep:
    """Register the Step 7 logic on the shell session for the UI attachment."""
    step = getattr(session, "guide_export_step", None)
    if step is None:
        step = session.guide_export_step = GuideExportStep()
    return step
