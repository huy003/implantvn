"""Implant-axis MPR and manual measurements in CBCT_LPS (mm)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ivn import frames
from ivn.bone_quality import BoneQualityAssessment, reject_quantitative_density, utc_now_iso

from .mrml_bridge import ijk_ras_to_ijk_lps, transform_ras_to_lps
from .reslice import (
    ReslicePlanes,
    apply_reslice_to_slicer_nodes,
    build_implant_frame,
    compute_reslice_matrices,
)
from .workflow_gate import assert_human_clinician

RAW_INTENSITY_LABEL = "RAW_INTENSITY / UNCALIBRATED (ESTIMATED)"
SLICE_KEYS = {
    "long_mesiodistal": "Slice_MD",
    "long_buccolingual": "Slice_BL",
    "cross_axial": "Slice_AxialImplant",
}


class ResliceMeasureError(ValueError):
    """Missing or invalid geometry for a measurement or reslice."""


def implant_mpr(
    platform_lps: Sequence[float],
    axis_lps: Sequence[float],
    bl_dir_lps: Sequence[float] | None = None,
    *,
    angle_deg: float = 0.0,
    depth_mm: float = 0.0,
) -> ReslicePlanes:
    """Positive angles turn BL toward MD about platform→apex (right-hand rule)."""
    if not math.isfinite(angle_deg):
        raise ResliceMeasureError("Góc xoay MPR phải hữu hạn")
    base = build_implant_frame(platform_lps, axis_lps, bl_dir_lps)
    theta = math.radians(angle_deg % 360.0)
    rotated_bl = (
        math.cos(theta) * np.asarray(base.u_bl_lps)
        + math.sin(theta) * np.asarray(base.v_md_lps)
    )
    planes = compute_reslice_matrices(platform_lps, axis_lps, rotated_bl, depth_mm=depth_mm)
    if not np.all(np.isfinite(planes.frame.center_lps)):
        raise ResliceMeasureError("Tâm lát ngang phải hữu hạn")

    # The depth control scrolls the axial view. Keep the longitudinal centers fixed.
    longitudinal = []
    for matrix in (planes.Slice_BL, planes.Slice_MD):
        matrix = matrix.copy()
        matrix[:3, 3] = base.T_ras[:3, 3]
        frames.assert_rigid(matrix, name="implant_longitudinal")
        longitudinal.append(matrix)
    frame = replace(planes.frame, fallback_used=base.fallback_used, warning=base.warning)
    return ReslicePlanes(frame, *longitudinal, planes.Slice_AxialImplant)


def _direction_and_length(start: Sequence[float], end: Sequence[float]) -> tuple[np.ndarray, float]:
    points = np.asarray([start, end], dtype=float)
    if points.shape != (2, 3) or not np.all(np.isfinite(points)):
        raise ResliceMeasureError("Cần hai điểm CBCT_LPS hữu hạn")
    delta = points[1] - points[0]
    length = math.hypot(*delta)
    if not math.isfinite(length) or length <= 0.0:
        raise ResliceMeasureError("Hai đầu đoạn đo phải khác nhau")
    return delta / length, length


def measure_distance_mm(start_lps: Sequence[float], end_lps: Sequence[float]) -> float:
    """Euclidean length from two CBCT_LPS points."""
    return _direction_and_length(start_lps, end_lps)[1]


def measure_angle_deg(
    start_a_lps: Sequence[float], end_a_lps: Sequence[float],
    start_b_lps: Sequence[float], end_b_lps: Sequence[float],
) -> float:
    """Angle in [0, 180] between two directed segments in CBCT_LPS."""
    a, _ = _direction_and_length(start_a_lps, end_a_lps)
    b, _ = _direction_and_length(start_b_lps, end_b_lps)
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), float(a @ b)))


def _volume_affine(affine_ijk_to_lps: Any) -> np.ndarray:
    affine = np.asarray(affine_ijk_to_lps, dtype=float)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise ResliceMeasureError("Thiếu hình học hoặc spacing hợp lệ của CBCT")
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ResliceMeasureError("Spacing CBCT phải hữu hạn và dương")
    orientation = affine.copy()
    orientation[:3, :3] /= spacing
    frames.assert_rigid(orientation, name="cbct_ijk_orientation")
    return affine


def volume_affine_lps(volume_node: Any) -> np.ndarray:
    """Read MRML world geometry without copying the voxel buffer."""
    image = volume_node.GetImageData() if volume_node is not None else None
    if image is None or image.GetNumberOfPoints() == 0 or image.GetPointData().GetScalars() is None:
        raise ResliceMeasureError("Chưa có volume CBCT hợp lệ")
    if image.GetNumberOfScalarComponents() != 1:
        raise ResliceMeasureError("Cần volume CBCT một kênh")
    spacing = np.asarray(volume_node.GetSpacing())
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 0):
        raise ResliceMeasureError("Thiếu spacing hợp lệ của volume CBCT")
    import vtk  # type: ignore

    matrix = vtk.vtkMatrix4x4()
    volume_node.GetIJKToRASMatrix(matrix)
    ras = _matrix_array(matrix)
    parent = volume_node.GetParentTransformNode()
    if parent is not None:
        if not parent.GetMatrixTransformToWorld(matrix):
            raise ResliceMeasureError("Transform volume CBCT phải tuyến tính và cứng")
        parent_ras = _matrix_array(matrix)
        frames.assert_rigid(parent_ras, name="cbct_parent_ras")
        ras = parent_ras @ ras
    return _volume_affine(ijk_ras_to_ijk_lps(ras))


def _matrix_array(matrix: Any) -> np.ndarray:
    return np.array([[matrix.GetElement(i, j) for j in range(4)] for i in range(4)])


@dataclass(frozen=True)
class RawIntensityProfile:
    depths_mm: tuple[float, ...]
    raw_intensity: tuple[float, ...]
    label: str = RAW_INTENSITY_LABEL


def sample_raw_intensity(
    volume_kji: np.ndarray,
    affine_ijk_to_lps: np.ndarray,
    platform_lps: Sequence[float],
    axis_lps: Sequence[float],
    depths_mm: Sequence[float],
) -> RawIntensityProfile:
    """Nearest voxel (BSR R-C §B) at each depth. Refuse missing samples."""
    data = np.asarray(volume_kji)
    if data.ndim != 3 or not data.size or data.dtype.kind not in "fiu":
        raise ResliceMeasureError("Cần volume CBCT số dạng [k, j, i]")
    affine = _volume_affine(affine_ijk_to_lps)
    frame = build_implant_frame(platform_lps, axis_lps)
    depths = np.asarray(depths_mm, dtype=float)
    if depths.ndim != 1 or depths.size == 0 or not np.all(np.isfinite(depths)):
        raise ResliceMeasureError("Cần các độ sâu lấy mẫu hữu hạn")
    points = np.asarray(frame.platform_lps) + depths[:, None] * np.asarray(frame.axis_lps)
    ijk = np.linalg.solve(affine[:3, :3], (points - affine[:3, 3]).T).T
    nearest = np.floor(ijk + 0.5)
    if (not np.all(np.isfinite(nearest)) or np.any(nearest < 0)
            or np.any(nearest >= np.asarray(data.shape[::-1]))):
        raise ResliceMeasureError("Có điểm lấy mẫu nằm ngoài volume CBCT")
    i, j, k = nearest.astype(np.intp).T
    values = data[k, j, i]
    if not np.all(np.isfinite(values)):
        raise ResliceMeasureError("Volume CBCT thiếu giá trị tại điểm lấy mẫu")
    return RawIntensityProfile(tuple(map(float, depths)), tuple(map(float, values)))


def defined_markup_points_lps(node: Any, count: int) -> np.ndarray:
    """Read placed MRML control points in world RAS and convert once to CBCT_LPS."""
    if node.GetNumberOfControlPoints() != count:
        raise ResliceMeasureError(f"Cần đặt đủ {count} điểm đo")
    points = []
    for index in range(count):
        if node.GetNthControlPointPositionStatus(index) != node.PositionDefined:
            raise ResliceMeasureError(f"Cần đặt đủ {count} điểm đo")
        point = [0.0, 0.0, 0.0]
        if not node.GetNthControlPointPositionWorld(index, point):
            raise ResliceMeasureError(f"Không đọc được tọa độ điểm đo {index + 1}")
        points.append(point)
    return frames.ras_to_lps_points(points)


@dataclass(frozen=True)
class ClinicianBoneQuality:
    assessment: BoneQualityAssessment
    user_edited: bool = field(default=True, init=False)
    requires_doctor_confirmation: bool = field(default=True, init=False)

    def to_dict(self) -> dict[str, object]:
        return {
            "assessment": self.assessment.to_dict(),
            "user_edited": self.user_edited,
            "requires_doctor_confirmation": self.requires_doctor_confirmation,
        }


class _SliceNodeAdapter:
    """Slicer 5.8 exposes SliceToRAS as an owned vtkMatrix4x4."""

    def __init__(self, node: Any) -> None:
        self.node = node

    def SetSliceToRAS(self, matrix: Any) -> None:
        self.node.GetSliceToRAS().DeepCopy(matrix)

    def UpdateMatrices(self) -> None:
        self.node.UpdateMatrices()


class ResliceMeasureStep:
    """Per-shell bridge for the active case, with an optional real-case pose provider."""

    def __init__(self, session: Any, pose_provider: Callable[[], Any] | None) -> None:
        self.session = session
        self._pose_provider = pose_provider
        self._bundle = None
        self._volume_node = None
        self.assessment: ClinicianBoneQuality | None = None
        self._transform_node = None
        self._observer_tag = None

    @property
    def volume_node(self) -> Any:
        return getattr(self.session.demo_scene, "volume_node", None)

    def sync_case(self) -> bool:
        bundle, volume = self.session.demo_bundle, self.volume_node
        if bundle is self._bundle and volume is self._volume_node:
            return False
        self.unbind_editor()
        self._bundle, self._volume_node = bundle, volume
        self.assessment = None
        return True

    def pose(self) -> Any:
        editor = self.session.plan_edit
        pose = editor.current_pose if editor is not None else None
        if pose is None and self._pose_provider is not None:
            pose = self._pose_provider()
        if pose is None:
            pose = getattr(self.session.demo_bundle, "selected_implant", None)
        if pose is None:
            raise ResliceMeasureError("Chưa có vị trí và trục implant")
        if not math.isfinite(pose.length_mm) or pose.length_mm <= 0:
            raise ResliceMeasureError("Chiều dài implant phải hữu hạn và dương")
        return pose

    def bl_direction(self) -> tuple[Sequence[float] | None, str | None]:
        params = getattr(self.session.demo_bundle, "measurement_params", {})
        bl = params.get("bl_dir_lps")
        editor_scene = getattr(self.session.plan_edit, "scene", None)
        transform = getattr(editor_scene, "transform_node", None)
        if transform is None:
            return bl, None

        import vtk  # type: ignore

        # Carry the transverse axis with the gizmo, including pure axial roll
        # (the editor's axis-only pose stays the same during a pure roll).
        matrix = vtk.vtkMatrix4x4()
        if not transform.GetMatrixTransformToParent(matrix):
            raise ResliceMeasureError("Transform implant phải tuyến tính và cứng")
        m_lps = transform_ras_to_lps(_matrix_array(matrix), name="implant_mpr")
        base = editor_scene.base_pose
        basis = build_implant_frame(base.platform_lps, base.axis_lps, bl)
        return tuple(m_lps[:3, :3] @ basis.u_bl_lps), basis.warning

    def apply_mpr(self, planes: ReslicePlanes, slice_nodes: Mapping[str, Any]) -> None:
        volume_affine_lps(self.volume_node)
        nodes = {key: slice_nodes.get(name) for name, key in SLICE_KEYS.items()}
        if any(node is None for node in nodes.values()) or len({id(node) for node in nodes.values()}) != 3:
            raise ResliceMeasureError("Cần bố cục Slicer có đủ ba mặt cắt MPR riêng")
        for name, matrix in planes.as_dict().items():
            if not np.all(np.isfinite(matrix)):
                raise ResliceMeasureError("Ma trận mặt cắt MPR phải hữu hạn")
            frames.assert_rigid(matrix, name=name)
        adapters = {key: _SliceNodeAdapter(node) for key, node in nodes.items()}
        apply_reslice_to_slicer_nodes(planes, adapters)
        self.session.last_reslice = planes

    def bind_editor(self, on_change: Callable[[], None]) -> None:
        """Follow MRML edits after PlacementEditor has accepted or reverted the transform."""
        scene = getattr(self.session.plan_edit, "scene", None)
        transform = getattr(scene, "transform_node", None)
        if transform is self._transform_node:
            return
        self.unbind_editor()
        if transform is not None:
            event = transform.TransformModifiedEvent
            self._observer_tag = transform.AddObserver(event, lambda *_: on_change(), -1.0)
            self._transform_node = transform

    def unbind_editor(self) -> None:
        if self._transform_node is not None:
            self._transform_node.RemoveObserver(self._observer_tag)
            self._transform_node = self._observer_tag = None

    def save_assessment(self, payload: Mapping[str, object], *, actor: str) -> ClinicianBoneQuality:
        self.sync_case()
        if self._bundle is None or not self.session.step_available(5):
            raise ResliceMeasureError("Cần mở Bước 5 trước khi ghi đánh giá")
        clinician = assert_human_clinician(actor, action="ký đánh giá chất lượng xương")
        reject_quantitative_density(payload)
        if {"assessor", "assessed_at", "indicators"}.intersection(payload):
            raise ResliceMeasureError("Chữ ký, thời điểm và chỉ báo lấy từ phiên đánh giá")
        data = dict(payload)
        data.update(assessor=clinician, assessed_at=utc_now_iso())
        record = ClinicianBoneQuality(BoneQualityAssessment.from_dict(data))
        gate = self.session.gate
        artifact_id = "bone_quality_form"
        affected = gate.mark_clinician_edited(
            artifact_id, clinician, note="Bác sĩ ký đánh giá định tính, chờ xác nhận"
        )
        if affected:
            gate._redraft_superseded_downstream(artifact_id)
        self.assessment = record
        return record


def register_reslice_measure_step(
    session: Any, *, pose_provider: Callable[[], Any] | None = None,
) -> ResliceMeasureStep:
    """Create the coordinator. The shell calls panel.refresh after refreshing implant_edit."""
    return ResliceMeasureStep(session, pose_provider)
