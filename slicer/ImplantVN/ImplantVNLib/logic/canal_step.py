"""Manual canal drafts in CBCT_LPS mm, with a lazy Slicer MRML adapter."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ivn import canal, frames, safety_link
from ivn.canal import CanalClearance, CanalPath, implant_canal_clearance_mm
from ivn.decision.model import DecisionError, ImplantPlan
from ivn.geom.grid import GeometryError, assert_affine_matches, validate_voxel_affine

from .mrml_bridge import _has_bool_elements, _parent_world_matrix_ras, ijk_ras_to_ijk_lps

STEP_INDEX = 3
ARTIFACT_ID = "anatomy_canal"
PRESET_SOURCE = "bsr_observed"


class CanalStepError(ValueError):
    """The canal editor cannot produce a usable result from its current inputs."""


GEOMETRY_ERRORS = (CanalStepError, frames.FrameError, GeometryError)


def _check_fov(points_lps: np.ndarray, affine_lps: np.ndarray, extent: Any) -> None:
    """Check continuous IJK against the actual inclusive VTK extent, without rounding."""
    if (
        _has_bool_elements(points_lps)
        or _has_bool_elements(affine_lps)
        or _has_bool_elements(extent)
        or np.iscomplexobj(points_lps)
        or np.iscomplexobj(affine_lps)
        or np.iscomplexobj(extent)
    ):
        raise CanalStepError("Dữ liệu điểm, affine hoặc FOV CBCT không chấp nhận boolean hoặc số phức.")
    try:
        aff = validate_voxel_affine(affine_lps, name="affine_lps")
    except GeometryError as exc:
        raise CanalStepError("Hệ tọa độ affine CBCT không hợp lệ hoặc bị phản xạ.") from exc
    try:
        pts = np.asarray(points_lps, dtype=np.float64)
        bounds = np.asarray(extent, dtype=np.float64).reshape(3, 2)
    except (TypeError, ValueError) as exc:
        raise CanalStepError("Dữ liệu điểm hoặc FOV CBCT không hợp lệ.") from exc
    if not np.all(np.isfinite(bounds)) or np.any(bounds[:, 0] > bounds[:, 1]):
        raise CanalStepError("Giới hạn FOV CBCT không hữu hạn hoặc bị đảo cận.")
    if pts.ndim != 2 or pts.shape[1] != 3 or not np.all(np.isfinite(pts)):
        raise CanalStepError("Điểm điều khiển ống thần kinh không hữu hạn.")
    try:
        ijk = np.linalg.solve(aff[:3, :3], (pts - aff[:3, 3]).T).T
    except np.linalg.LinAlgError as exc:
        raise CanalStepError("Hệ tọa độ affine CBCT suy biến, không thể quy đổi IJK kiểm FOV.") from exc
    inside = np.isfinite(ijk) & (ijk >= bounds[:, 0]) & (ijk <= bounds[:, 1])
    outside = np.flatnonzero(~inside.all(axis=1))
    if outside.size:
        raise CanalStepError(f"Điểm thứ {outside[0] + 1} nằm ngoài FOV CBCT.")


def load_canal_preset(preset_path: Optional[Path] = None) -> dict:
    if preset_path is None:
        preset_path = Path(canal.__file__).resolve().parents[1] / "config" / "presets" / "canal_bsr_observed.json"
    with preset_path.open(encoding="utf-8") as stream:
        try:
            preset = json.load(stream)
        except json.JSONDecodeError as exc:
            raise CanalStepError("Preset ống thần kinh không phải JSON hợp lệ.") from exc
    if not isinstance(preset, dict):
        raise CanalStepError("Preset ống thần kinh phải là JSON object hợp lệ.")
    if preset.get("preset_source") != PRESET_SOURCE or preset.get("requires_doctor_confirmation") is not True:
        raise CanalStepError("Preset ống thần kinh thiếu nguồn hoặc cờ xác nhận của bác sĩ.")
    def positive(value):
        return type(value) in (int, float) and math.isfinite(value) and value > 0

    for key in ("radius_mm", "diameter_step_mm", "auto_detect_max_radius_mm", "anterior_loop_safety_margin_mm"):
        if not positive(preset.get(key)):
            raise CanalStepError(f"Preset ống thần kinh thiếu giá trị dương hữu hạn cho {key}.")
    for key in ("diameter_range_mm", "unmeasured_loop_warning_mm"):
        pair = preset.get(key)
        if (not isinstance(pair, list) or len(pair) != 2
                or not all(map(positive, pair)) or pair[0] >= pair[1]):
            raise CanalStepError(f"Khoảng {key} trong preset không hợp lệ.")
    for key in ("radius_mm", "auto_detect_max_radius_mm"):
        radius_from_diameter_mm(2 * preset[key], preset)
    return preset


def load_canal_radius_mm(preset_path: Optional[Path] = None) -> float:
    return float(load_canal_preset(preset_path)["radius_mm"])


def radius_from_diameter_mm(diameter_mm: float, preset: dict) -> float:
    """BP!140338590, manual input D=2R. Never clamp manual radii at the AI cap."""
    low, high = preset["diameter_range_mm"]
    if (isinstance(diameter_mm, (bool, np.bool_))
            or not isinstance(diameter_mm, (int, float, np.integer, np.floating))
            or not low <= diameter_mm <= high):
        raise CanalStepError("Đường kính ngoài miền chỉnh tay.")
    return float(diameter_mm) / 2


def automatic_radius_mm(radii_mm, preset: dict) -> float:
    """BP!140a906f0. Use the mask EDT median as the detected scalar radius.

    BP uses its own detector. Keep the full AI mask in Step 7 as an
    independent safety input even when the editable radius is capped.
    """
    if _has_bool_elements(radii_mm):
        raise CanalStepError("Bán kính AI không hợp lệ.")
    r = np.asarray(radii_mm)
    if (r.dtype.kind not in "fiu" or r.ndim != 1 or not len(r)
            or not np.isfinite(r).all() or np.any(r <= 0)):
        raise CanalStepError("Bán kính AI không hợp lệ.")
    radius = min(preset["auto_detect_max_radius_mm"], float(np.median(r)))
    return radius_from_diameter_mm(2 * radius, preset)


@dataclass(frozen=True)
class CanalDraft:
    path: CanalPath
    centerline_lps: np.ndarray
    user_edited: bool = True
    requires_doctor_confirmation: bool = True
    status: str = "ESTIMATED"

    def implant_gap_mm(self, implant: Any) -> Optional[float]:
        """K10 geometric lower bound only. No case error budget or decision is inferred."""
        if implant is None:
            return None
        try:
            plan = ImplantPlan(
                implant_kind="custom", diameter_mm=implant.diameter_mm, length_mm=implant.length_mm,
                platform_lps=implant.platform_lps, axis_lps=implant.axis_lps,
                graft_type=getattr(implant, "graft_type", "none"), catalog_ref=getattr(implant, "catalog_ref", None),
            )
            config = safety_link.SafetyLinkConfig(canal=safety_link.CanalSafetyConfig(self.path))
            # Only the unadjusted metric is requested for the draft overlay.
            result = safety_link.measure_safety(plan, config, error_budget_mm=0.0)
        except (DecisionError, safety_link.SafetyLinkError) as exc:
            raise CanalStepError(str(exc)) from exc
        key = "clearance_canal_path_mm"
        gap = result.metrics.get(key)
        if gap is None or not math.isfinite(gap):
            raise CanalStepError(result.reasons.get(key, "Thiếu khoảng cách implant – ống thần kinh."))
        return gap

    def clearance_for_implant(self, implant: Any) -> Optional[CanalClearance]:
        """Measure a CBCT_LPS implant pose in the same case as the draft."""
        if implant is None:
            return None
        diameter = np.asarray(implant.diameter_mm)
        if diameter.ndim != 0 or diameter.dtype.kind not in "iuf":
            raise CanalStepError("Cần đường kính implant hợp lệ theo mm.")
        return implant_canal_clearance_mm(
            self.path,
            platform_lps=implant.platform_lps,
            axis=implant.axis_lps,
            length_mm=implant.length_mm,
            radius_mm=float(diameter) / 2,
        )


def build_canal_draft(points: Any, radius_mm: float, *, input_frame: str) -> CanalDraft:
    """Build an editable canal using K17's benchmarked centripetal spline."""
    if not isinstance(input_frame, str) or input_frame not in ("CBCT_LPS", "SLICER_RAS"):
        raise CanalStepError("Cần hệ tọa độ CBCT_LPS hoặc SLICER_RAS (mm).")
    if not np.isscalar(radius_mm):
        raise CanalStepError("Cần một bán kính chung cho ống thần kinh.")
    # Let CanalPath validate the original numeric inputs before any conversion.
    provenance = {"frame": "CBCT_LPS", "user_edited": True, "requires_doctor_confirmation": True,
                  "status": "ESTIMATED"}
    path = CanalPath(points, radius_mm, source="manual", provenance=provenance)
    if len(np.unique(path.points, axis=0)) != path.n_points:
        raise CanalStepError("Chuỗi ống thần kinh có điểm điều khiển trùng nhau.")
    if input_frame == "SLICER_RAS":
        path = CanalPath(frames.ras_to_lps_points(path.points), radius_mm, source="manual", provenance=provenance)
    centerline, _, _, arc_mm = path.bounded_polyline(conservative=False)
    if not np.isfinite(arc_mm).all() or np.any(np.diff(arc_mm) <= 0):
        raise CanalStepError("Đường tâm ống thần kinh suy biến.")
    centerline.setflags(write=False)
    return CanalDraft(path, centerline)


def tube_polydata_ras(draft: CanalDraft) -> Any:
    """Build the display tube in world RAS using Slicer's VTK pipeline."""
    if _has_bool_elements(draft.path.radii_mm) or np.iscomplexobj(draft.path.radii_mm):
        raise CanalStepError("Bán kính ống thần kinh không chấp nhận boolean hoặc số phức.")
    radii = np.asarray(draft.path.radii_mm, dtype=np.float64)
    if radii.size < 1 or not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
        raise CanalStepError("Bán kính ống thần kinh phải hữu hạn dương.")
    if float(np.ptp(radii)) > 1e-6:
        raise CanalStepError("tube_polydata_ras yêu cầu bán kính ống thần kinh đồng nhất.")
    ras = frames.lps_to_ras_points(draft.centerline_lps)

    import vtk  # type: ignore

    points = vtk.vtkPoints()
    points.SetDataTypeToDouble()
    line = vtk.vtkPolyLine()
    line.GetPointIds().SetNumberOfIds(len(ras))
    for index, point in enumerate(ras):
        points.InsertNextPoint(*point)
        line.GetPointIds().SetId(index, index)
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(line)
    centerline = vtk.vtkPolyData()
    centerline.SetPoints(points)
    centerline.SetLines(cells)
    tube = vtk.vtkTubeFilter()
    tube.SetInputData(centerline)
    tube.SetRadius(float(radii[0]))
    tube.SetNumberOfSides(32)  # Display tessellation.
    tube.CappingOn()
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(tube.GetOutputPort())
    mesh = vtk.vtkCleanPolyData()
    mesh.SetInputConnection(triangles.GetOutputPort())
    mesh.Update()
    result = mesh.GetOutput()
    if not result.GetNumberOfPolys() or not np.isfinite(result.GetBounds()).all():
        raise CanalStepError("VTK không dựng được lưới ống thần kinh.")
    return result


class SlicerCanalScene:
    """Own the ordered fiducial and the derived tube model for one CBCT volume."""

    locked = False
    visible = True
    side = "unknown"
    slot_id = 0x709

    def __init__(
        self,
        volume_node: Any,
        affine_lps: np.ndarray,
        radius_mm: float,
        on_change: Callable[..., None],
    ) -> None:
        self.volume_node = volume_node
        self.affine_lps = affine_lps
        self.scene = volume_node.GetScene()
        self._check_reference()
        self.draft: Optional[CanalDraft] = None
        self.error: Optional[str] = None
        self.user_edited = False
        self.radius_mm = radius_mm
        self._inputs: Any = ((), radius_mm)
        self.markups = self.scene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "IVN · Điểm ống thần kinh")
        self.markups.CreateDefaultDisplayNodes()
        self.model = self.scene.AddNewNodeByClass("vtkMRMLModelNode", "IVN · Ống thần kinh (ESTIMATED)")
        self.model.CreateDefaultDisplayNodes()
        display = self.model.GetDisplayNode()
        display.SetColor(1.0, 0.83, 0.15)
        display.SetOpacity(0.55)
        display.SetVisibility2D(True)
        display.SetVisibility(False)
        self._display_nodes = (self.markups.GetDisplayNode(), display)
        self._observers = [
            (node, node.AddObserver(event, on_change))
            for node, events in (
                (self.markups, (self.markups.PointModifiedEvent, self.markups.PointAddedEvent,
                                self.markups.PointRemovedEvent, self.markups.PointPositionDefinedEvent,
                                self.markups.PointPositionUndefinedEvent,
                                self.markups.TransformModifiedEvent)),
                (volume_node, (volume_node.TransformModifiedEvent, "ModifiedEvent")),
                (self.scene, (self.scene.NodeRemovedEvent,)),
            )
            for event in events
        ]

    def _check_reference(self) -> None:
        import slicer.util  # type: ignore
        import vtk  # type: ignore

        if self.scene is None or self.volume_node.GetScene() != self.scene or self.volume_node.GetImageData() is None:
            raise CanalStepError("Cần volume CBCT đang nạp trong scene.")
        if self.volume_node.GetParentTransformNode() is not None:
            raise CanalStepError("Volume CBCT phải ở hệ tọa độ gốc của ca.")
        matrix = vtk.vtkMatrix4x4()
        self.volume_node.GetIJKToRASMatrix(matrix)
        ras = slicer.util.arrayFromVTKMatrix(matrix)
        lps = ijk_ras_to_ijk_lps(ras)
        assert_affine_matches(lps, self.affine_lps, "Hệ tọa độ MRML của CBCT")

    def _check_nodes(self) -> None:
        self._check_reference()
        if self.markups.GetScene() != self.scene or self.model.GetScene() != self.scene:
            raise CanalStepError("Thiếu node ống thần kinh trong scene.")
        _parent_world_matrix_ras(self.markups)

    def _point_ras(self, index: int) -> np.ndarray:
        point = [math.nan, math.nan, math.nan]
        if (
            not 0 <= index < self.markups.GetNumberOfControlPoints()
            or self.markups.GetNthControlPointPositionStatus(index) != self.markups.PositionDefined
            or not self.markups.GetNthControlPointPositionWorld(index, point)
            or not np.isfinite(point).all()
        ):
            raise CanalStepError(f"Điểm thứ {index + 1} chưa có tọa độ RAS hợp lệ.")
        return np.asarray(point)

    def point_lps(self, index: int) -> np.ndarray:
        self._check_nodes()
        return frames.ras_to_lps_points(self._point_ras(index))[0]

    def edit_coordinate(self, index: int, axis: int, value: float) -> None:
        self.require_editable()
        # Read the other axes at full precision, never from rounded spin boxes.
        point = self.point_lps(index)
        point[axis] = value
        self.markups.SetNthControlPointPositionWorld(index, *frames.lps_to_ras_points(point)[0])

    def insert_midpoint(self, index: int) -> None:
        self.require_editable()
        self._check_nodes()
        midpoint = (self._point_ras(index) + self._point_ras(index + 1)) / 2
        if not self.markups.InsertControlPointWorld(index + 1, midpoint.tolist(), f"IAN {index + 2}"):
            raise CanalStepError("Không chèn được điểm điều khiển.")

    def point_indices(self) -> list:
        """Rows of the editor exclude a transient place-mode cursor."""
        return [i for i in range(self.markups.GetNumberOfControlPoints())
                if self.markups.GetNthControlPointPositionStatus(i) != self.markups.PositionPreview]

    def read_points_ras(self) -> np.ndarray:
        self._check_nodes()
        points = [self._point_ras(i) for i in self.point_indices()]
        ras = np.asarray(points, dtype=float).reshape((-1, 3))
        if len(ras):
            _check_fov(frames.ras_to_lps_points(ras), self.affine_lps, self.volume_node.GetImageData().GetExtent())
        return ras

    def _raw_points_key(self) -> tuple:
        """Exact coordinates of every editable point; ``None`` for a point with no valid position."""
        key = []
        for index in self.point_indices():
            try:
                key.append(tuple(float(v) for v in self._point_ras(index)))
            except GEOMETRY_ERRORS:
                key.append(None)
        return tuple(key)

    def require_editable(self) -> None:
        if self.locked:
            raise CanalStepError("Ống thần kinh đang khóa.")

    def assert_unchanged(self) -> None:
        """Reject external MRML edits to a non-editable slot before export or safety."""
        points = self.read_points_ras()
        if (tuple(map(tuple, points)), self.radius_mm) != self._inputs:
            raise CanalStepError("Ống thần kinh bị thay đổi ngoài trình chỉnh sửa.")

    def update(self, radius_mm: float) -> bool:
        """Read the latest edit and replace the draft and tube together."""
        try:
            points = self.read_points_ras()
            inputs = (tuple(map(tuple, points)), radius_mm)
            error = None
        except GEOMETRY_ERRORS as exc:
            points = None
            error = str(exc)
            # Deletion still changes the editable list if another point stays outside the FOV.
            # P2 (AUDIT-V250): include raw coordinates too, so dragging an out-of-FOV point from
            # 20.000001 to 21 mm is a change, while re-reading the same coordinates is not.
            inputs = (error, radius_mm, self._raw_points_key())
        if inputs == self._inputs:
            return False

        self.require_editable()
        self.radius_mm = radius_mm
        self._inputs = inputs
        self.user_edited = True
        self.draft = None
        self.model.SetAndObservePolyData(None)
        display = self.model.GetDisplayNode()
        if display is not None:
            display.SetVisibility(False)
        for node in (self.markups, self.model):
            node.SetAttribute("ImplantVN.user_edited", "true")
            node.SetAttribute("ImplantVN.requires_doctor_confirmation", "true")
            node.SetAttribute("ImplantVN.status", "ESTIMATED")

        self.error = error
        if points is not None:
            try:
                if len(points) < 2:
                    raise CanalStepError("Cần ít nhất hai điểm điều khiển theo thứ tự dọc ống.")
                draft = build_canal_draft(points, radius_mm, input_frame="SLICER_RAS")
                self.model.SetAndObservePolyData(tube_polydata_ras(draft))
                self.draft = draft
            except GEOMETRY_ERRORS as exc:
                self.error = str(exc)
        return True

    def set_visible(self, visible: bool, *, editable: bool) -> None:
        visible = visible and self.visible
        editable = editable and visible and not self.locked
        self.markups.SetLocked(not editable)
        markup_display = self.markups.GetDisplayNode()
        if markup_display is not None:
            markup_display.SetVisibility(editable)
        display = self.model.GetDisplayNode()
        if display is not None:
            display.SetVisibility(visible and self.model.GetPolyData() is not None)

    def dispose(self) -> None:
        for node, tag in self._observers:
            node.RemoveObserver(tag)
        self._observers.clear()
        for node in (self.markups, self.model, *self._display_nodes):
            if node is not None and node.GetScene() == self.scene:
                self.scene.RemoveNode(node)
