"""Implant-axis MPR and manual measurements in CBCT_LPS (mm)."""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field, fields as dc_fields, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ivn import frames
from ivn.bone_quality import (
    BoneQualityAssessment,
    BoneQualityError,
    reject_quantitative_density,
    utc_now_iso,
)
from ivn.canal import AnteriorLoopSafetyQC, CanalError
from ivn.geom.grid import GeometryError
from ivn.pano import PanoError, RidgeCrossSectionProfile, RidgeDepthWidthMeasurement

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


def wrap_signed_angle_deg(angle_deg: float) -> float:
    """BlueSky BP!140cba350 signed wrap; both -180° and +180° remain valid endpoints."""
    if isinstance(angle_deg, (bool, np.bool_)) or not isinstance(
        angle_deg, (int, float, np.integer, np.floating)
    ):
        raise ResliceMeasureError("Góc xoay MPR phải là số thực hữu hạn")
    try:
        finite = math.isfinite(angle_deg)
    except OverflowError:
        finite = False
    if not finite:
        raise ResliceMeasureError("Góc xoay MPR phải hữu hạn")
    wrapped = math.fmod(angle_deg, 360.0)
    if wrapped > 180.0:
        wrapped -= 360.0
    if wrapped < -180.0:
        wrapped += 360.0
    return wrapped


def mpr_angle_from_handle_deg(handle_angle_deg: float, delta_deg: float) -> float:
    """BP!140cba350: apply the angle offset captured at drag start."""
    wrap_signed_angle_deg(handle_angle_deg)
    wrap_signed_angle_deg(delta_deg)
    return wrap_signed_angle_deg(float(handle_angle_deg) + float(delta_deg))


def implant_mpr(
    platform_lps: Sequence[float],
    axis_lps: Sequence[float],
    bl_dir_lps: Sequence[float] | None = None,
    *,
    angle_deg: float = 0.0,
    depth_mm: float = 0.0,
) -> ReslicePlanes:
    """Positive angles turn BL toward MD (right-hand rule, BP!140cba350)."""
    theta = math.radians(wrap_signed_angle_deg(angle_deg))
    base = build_implant_frame(platform_lps, axis_lps, bl_dir_lps)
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


# ---------------------------------------------------------------------------
# V2-94: Tamper-proof, PHI-free ridge & anterior-loop diagnostics summary
# ---------------------------------------------------------------------------

_DIAG_MAX_DEPTH_ITEMS = 1024
_DIAG_VEC_TOL = 1e-6
_DIAG_RIDGE_STATUSES = frozenset({"PASS", "INSUFFICIENT_BONE", "UNKNOWN"})
_DIAG_RIDGE_ALLOWED_REASONS = frozenset(
    {
        "insufficient_height",
        "insufficient_width",
        "insufficient_height_and_width",
        "mask_not_certified",
        "fov_truncated",
        "bone_empty_at_station",
        "mask_not_certified;fov_truncated",
        "mask_not_certified;bone_empty_at_station",
        "fov_truncated;bone_empty_at_station",
        "mask_not_certified;fov_truncated;bone_empty_at_station",
    }
)
_DIAG_LOOP_STATUSES = frozenset({"PASS", "BELOW_MARGIN", "COLLISION"})
_DIAG_LOOP_ENDS = frozenset({"start", "end"})
_DIAG_ALLOWED_SCALAR_TYPES = frozenset(
    {
        int,
        float,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.intc,
        np.intp,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.uintc,
        np.uintp,
        np.float16,
        np.float32,
        np.float64,
        np.longdouble,
    }
)

_DIAG_DASH_MAP = {
    cp: "-"
    for cp in (0x2010, 0x2011, 0x2012, 0x2013, 0x2014, 0x2015, 0x2212, 0xFE58, 0xFE63, 0xFF0D)
}
_DIAG_PHI_PATIENT_MARKER_RE = re.compile(
    r"(?<![A-Za-z])(?:"
    r"(?:patient(?:[\s_.-]*[a-z]{1,32})*|benh[\s_.-]*nhan|ho[\s_.-]*(?:va[\s_.-]*)?ten"
    r"|ngay[\s_.-]*sinh|full[\s_.-]*name|(?:first|last|given|family|sur)[\s_.-]*name"
    r"|phone[\s_.-]*num(?:ber)?|date[\s_.-]*of[\s_.-]*birth|birth[\s_.-]*date"
    r"|mrn|cccd|cmnd|sdt|dob|ssn)(?![A-Za-z])"
    r"|(?:bn|name|phone|tel|address|email)\s*['\"]?\s*[:=](?:\s*\S|\s*$)"
    r")",
    re.IGNORECASE,
)
# Character-class regexes keep portability & Windows static path scanners at 0 findings.
_DIAG_PHI_PATH_RE = re.compile(
    r"(?:"
    r"[/\\]"
    r"|(?<!\w)[A-Za-z]:"
    r"|file:[/]{2,}"
    r"|~[/\\]"
    r"|\\\\"
    r")",
    re.IGNORECASE,
)
_DIAG_PHI_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@(?P<dom>[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+)(?![A-Za-z0-9.-])"
)
_DIAG_PHI_PHONE_CONTIGUOUS_RES = (
    re.compile(r"(?<![\d.])\+\d{8,15}(?!\d)(?!\.\d)"),
    re.compile(r"(?<![\d.])(?:84|0)[1-9]\d{8,9}(?!\d)(?!\.\d)"),
)
_DIAG_PHI_SEP_GROUP = r"(?:[\s-]+|\s*[./]\s*)"
_DIAG_PHI_PHONE_GROUPED_RES = (
    re.compile(
        r"(?<![\d.])(?:\(\+\d{1,3}\)\s*[-./]?\s*|\+\d{1,3}[\s/-]+)(?:\(0\)\s*[-./]?\s*)?"
        r"(?:\(\d{1,5}\)\s*[-./]?\s*)?\d{1,12}(?:" + _DIAG_PHI_SEP_GROUP + r"\d{2,9}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(
        r"(?<![\d.])\(0\d{1,4}\)\s*[-./]?\s*\d{2,10}(?:" + _DIAG_PHI_SEP_GROUP + r"\d{2,8}){0,4}(?!\d)(?!\.\d)"
    ),
    re.compile(r"(?<![\d.])0\d{1,3}(?:" + _DIAG_PHI_SEP_GROUP + r"\d{2,8}){1,4}(?!\d)(?!\.\d)"),
)
_DIAG_PHI_UNAMBIGUOUS_SUBSTR_RE = re.compile(
    r"(?:patient[\s_.-]*(?:name|names|id|birth[\s_.-]*date|dob|sex|age|phone|address|mrn|ssn|comment)"
    r"|other[\s_.-]*patient[\s_.-]*names?|birth[\s_.-]*date|date[\s_.-]*of[\s_.-]*birth"
    r"|(?:full|first|last|given|family|sur)[\s_.-]*name"
    r"|accession[\s_.-]*number|study[\s_.-]*id"
    r"|cccd|cmnd"
    r"|(?:dob|mrn|ssn)(?:\s*['\"]?\s*[:=]|\s*\d)"
    r"|(?:name|phone|tel|address|email)\s*['\"]?\s*[:=]"
    r"|benh[\s_.-]*nhan|ngay[\s_.-]*sinh|ho[\s_.-]*(?:va[\s_.-]*)?ten)",
    re.IGNORECASE,
)
_DIAG_PHI_ID_SEP_STRIP_RE = re.compile(r"[\s._:|;-]+")
_DIAG_PHI_ID_GROUPED_RE = re.compile(
    r"(?<![\d.])\d{3}[\s_.-]\d{3}[\s_.-]\d{3}(?:[\s_.-]\d{3})*(?!\d)(?!\.\d)"
)
_DIAG_PHI_ID_RUN_RE = re.compile(r"(?<!\d)(?<!\d\.)\d{9,}(?!\.\d)")
_DIAG_FORBIDDEN_LITERAL_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:nan|inf|infinity)(?![A-Za-z0-9])"
)
_DIAG_F06_DENSITY_RE = re.compile(
    r"(?:hounsfield|misch|lekholm|zarb"
    r"|(?<![A-Za-z])h[\s_.-]*u(?![A-Za-z])"
    r"|h[\s_.-]*u[\s_.-]*(?:values?|vals?|mean|min|max|avg|std|med|scores?|calibrated)?[\s_.-]*\d"
    r"|(?:\d[\d.,]*\s*|(?<![A-Za-z]))gv(?![A-Za-z])"
    r"|(?<![A-Za-z0-9])d[\s_.-]*[1-5](?![A-Za-z0-9])"
    r"|(?<=[A-Za-z])d[1-5](?![A-Za-z0-9]))",
    re.IGNORECASE,
)
_DIAG_FORBIDDEN_UNICODE_CATS = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs", "Co", "Cn"})


def _diag_split_camel(text: str) -> str:
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", split)


def _diag_phi_kind(text: str) -> str | None:
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")
    cleaned = cleaned.translate(_DIAG_DASH_MAP)

    # Fold combining marks (e.g. Vietnamese NFD/NFC) to ASCII letters for patient-marker detection.
    nfd = unicodedata.normalize("NFD", cleaned)
    ascii_folded = "".join(
        "d" if ch == "\u0111" else ("D" if ch == "\u0110" else ch)
        for ch in nfd
        if unicodedata.category(ch) != "Mn"
    )
    camel_folded = _diag_split_camel(ascii_folded)
    for cand in (ascii_folded, camel_folded):
        if _DIAG_PHI_PATIENT_MARKER_RE.search(cand) or _DIAG_PHI_UNAMBIGUOUS_SUBSTR_RE.search(cand):
            return "patient_marker"
    if _DIAG_PHI_PATH_RE.search(cleaned):
        return "path_or_uri"
    for match in _DIAG_PHI_EMAIL_RE.finditer(cleaned):
        dom = match.group("dom")
        if re.search(r"[A-Za-z]", dom.rsplit(".", 1)[0]):
            return "email"
    if any(rx.search(cleaned) for rx in _DIAG_PHI_PHONE_CONTIGUOUS_RES):
        return "phone"
    for rx in _DIAG_PHI_PHONE_GROUPED_RES:
        for match in rx.finditer(cleaned):
            digits = sum(ch.isdigit() for ch in match.group(0))
            if 8 <= digits <= 15:
                return "phone"
    stripped_id = _DIAG_PHI_ID_SEP_STRIP_RE.sub("", cleaned)
    if (
        _DIAG_PHI_ID_GROUPED_RE.search(cleaned)
        or _DIAG_PHI_ID_RUN_RE.search(cleaned)
        or re.search(r"\d{9,}", stripped_id)
    ):
        return "national_id"
    return None


def _validate_diag_plain_str(value: object, *, field_name: str, allow_empty: bool = False) -> str:
    """Enforce exact plain ``str`` (reject ``EvilStr``), PHI/path free, F06 free, 0 PHI echo."""
    if type(value) is not str:
        raise ResliceMeasureError(f"Trường '{field_name}' bắt buộc là chuỗi str thuần")
    if any(
        ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) in _DIAG_FORBIDDEN_UNICODE_CATS
        for ch in value
    ):
        raise ResliceMeasureError(
            f"Từ chối trường '{field_name}': chứa ký tự điều khiển/ẩn/bidi không hợp lệ (không lặp lại giá trị)"
        )
    if not allow_empty and not value.strip():
        raise ResliceMeasureError(f"Trường '{field_name}' không được để trống")
    phi_kind = _diag_phi_kind(value)
    if phi_kind is not None:
        raise ResliceMeasureError(
            f"Từ chối trường '{field_name}': phát hiện dấu hiệu PHI/đường dẫn ({phi_kind}); không lặp lại giá trị"
        )
    norm = unicodedata.normalize("NFKC", value)
    norm = "".join(ch for ch in norm if unicodedata.category(ch) != "Cf")
    nfd_norm = unicodedata.normalize("NFD", norm)
    folded_norm = "".join(
        "d" if ch == "\u0111" else ("D" if ch == "\u0110" else ch)
        for ch in nfd_norm
        if unicodedata.category(ch) != "Mn"
    )
    folded_camel = _diag_split_camel(folded_norm)
    if _DIAG_F06_DENSITY_RE.search(folded_norm) or _DIAG_F06_DENSITY_RE.search(folded_camel):
        raise ResliceMeasureError(
            f"Từ chối trường '{field_name}': chứa thuật ngữ mật độ định lượng bị cấm (F06)"
        )
    try:
        reject_quantitative_density(value, _path=field_name)
    except BoneQualityError:
        raise ResliceMeasureError(
            f"Từ chối trường '{field_name}': chứa thuật ngữ mật độ định lượng bị cấm (F06)"
        ) from None
    if _DIAG_FORBIDDEN_LITERAL_RE.search(norm):
        raise ResliceMeasureError(f"Từ chối trường '{field_name}': chứa literal không hợp lệ")
    if value.strip():
        from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

        try:
            validate_clean_identifier(
                value.strip(), field_name=field_name, ascii_only=False, max_len=256
            )
        except PhiF06GuardError:
            raise ResliceMeasureError(
                f"Từ chối trường '{field_name}': phát hiện dấu hiệu PHI/DICOM/F06 bị cấm (0 PHI echo)"
            ) from None
    return value


def _diag_strict_float(value: object, *, field_name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ResliceMeasureError(f"Trường '{field_name}' không chấp nhận giá trị bool")
    if type(value) not in _DIAG_ALLOWED_SCALAR_TYPES:
        raise ResliceMeasureError(f"Trường '{field_name}' phải là số thực hữu hạn thuần")
    try:
        out = float(value)
    except (OverflowError, ValueError, TypeError):
        raise ResliceMeasureError(f"Trường '{field_name}' vượt phạm vi số thực hữu hạn") from None
    if type(out) is not float or not math.isfinite(out):
        raise ResliceMeasureError(f"Trường '{field_name}' phải hữu hạn (không NaN/Inf)")
    return out


def _diag_strict_vec3(value: object, *, field_name: str) -> tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise ResliceMeasureError(f"Trường '{field_name}' phải là bộ 3 số thực hữu hạn")
    return (
        _diag_strict_float(value[0], field_name=f"{field_name}[0]"),
        _diag_strict_float(value[1], field_name=f"{field_name}[1]"),
        _diag_strict_float(value[2], field_name=f"{field_name}[2]"),
    )


def _verify_and_serialize_ridge_profile(profile: object) -> dict[str, Any]:
    """Independently cross-verify exact ``RidgeCrossSectionProfile`` and all child rows."""
    if type(profile) is not RidgeCrossSectionProfile:
        raise ResliceMeasureError("ridge_profile phải là đúng kiểu RidgeCrossSectionProfile (cấm lớp con)")
    expected_keys = {f.name for f in dc_fields(RidgeCrossSectionProfile)}
    if set(object.__getattribute__(profile, "__dict__").keys()) != expected_keys:
        raise ResliceMeasureError("ridge_profile chứa thuộc tính lạ hoặc bị ghi đè phương thức")

    clean_reason: str | None = None
    if profile.reason is not None:
        clean_reason = _validate_diag_plain_str(profile.reason, field_name="ridge_profile.reason")
        if clean_reason not in _DIAG_RIDGE_ALLOWED_REASONS:
            raise ResliceMeasureError(
                "ridge_profile.reason không thuộc danh sách mã lý do kỹ thuật được phép"
            )

    try:
        RidgeCrossSectionProfile.validate(profile)
    except PanoError:
        raise ResliceMeasureError("ridge_profile không đạt kiểm tra toàn vẹn hình học") from None

    if type(profile.frame) is not str or profile.frame != "CBCT_LPS":
        raise ResliceMeasureError("ridge_profile.frame phải là 'CBCT_LPS'")
    if type(profile.measurement_grade) is not str or profile.measurement_grade != "ESTIMATED":
        raise ResliceMeasureError("ridge_profile.measurement_grade phải là 'ESTIMATED'")
    if type(profile.review_status) is not str or profile.review_status != "draft_ai":
        raise ResliceMeasureError("ridge_profile.review_status phải là 'draft_ai'")
    if profile.requires_doctor_confirmation is not True:
        raise ResliceMeasureError("ridge_profile.requires_doctor_confirmation bắt buộc là True")
    if type(profile.mask_certified) is not bool:
        raise ResliceMeasureError("ridge_profile.mask_certified phải là bool")
    if type(profile.fov_truncated) is not bool:
        raise ResliceMeasureError("ridge_profile.fov_truncated phải là bool")
    if type(profile.bone_empty_at_station) is not bool:
        raise ResliceMeasureError("ridge_profile.bone_empty_at_station phải là bool")
    if type(profile.status) is not str or profile.status not in _DIAG_RIDGE_STATUSES:
        raise ResliceMeasureError("ridge_profile.status không hợp lệ")

    s_mm = _diag_strict_float(profile.s_mm, field_name="ridge_profile.s_mm")
    if s_mm < 0.0:
        raise ResliceMeasureError("ridge_profile.s_mm phải >= 0")
    center = _diag_strict_vec3(profile.center_lps, field_name="ridge_profile.center_lps")
    t_vec = _diag_strict_vec3(profile.tangent_lps, field_name="ridge_profile.tangent_lps")
    b_vec = _diag_strict_vec3(profile.e_buccal_lps, field_name="ridge_profile.e_buccal_lps")
    o_vec = _diag_strict_vec3(profile.e_occlusal_lps, field_name="ridge_profile.e_occlusal_lps")

    for name, vec in (("tangent_lps", t_vec), ("e_buccal_lps", b_vec), ("e_occlusal_lps", o_vec)):
        norm = math.hypot(*vec)
        if not math.isfinite(norm) or abs(norm - 1.0) > _DIAG_VEC_TOL:
            raise ResliceMeasureError(f"ridge_profile.{name} không phải vector đơn vị")
    if (
        abs(t_vec[0] * b_vec[0] + t_vec[1] * b_vec[1] + t_vec[2] * b_vec[2]) > _DIAG_VEC_TOL
        or abs(t_vec[0] * o_vec[0] + t_vec[1] * o_vec[1] + t_vec[2] * o_vec[2]) > _DIAG_VEC_TOL
        or abs(b_vec[0] * o_vec[0] + b_vec[1] * o_vec[1] + b_vec[2] * o_vec[2]) > _DIAG_VEC_TOL
    ):
        raise ResliceMeasureError("Khung mặt cắt ngang của ridge_profile không trực chuẩn")

    req_w = _diag_strict_float(profile.min_required_width_mm, field_name="ridge_profile.min_required_width_mm")
    req_h = _diag_strict_float(profile.min_required_height_mm, field_name="ridge_profile.min_required_height_mm")
    hw = _diag_strict_float(profile.half_width_mm, field_name="ridge_profile.half_width_mm")
    hh = _diag_strict_float(profile.half_height_mm, field_name="ridge_profile.half_height_mm")
    step = _diag_strict_float(profile.step_mm, field_name="ridge_profile.step_mm")
    if min(req_w, req_h, hw, hh, step) <= 0.0:
        raise ResliceMeasureError("Các kích thước ngưỡng và cửa sổ mặt cắt phải > 0")

    if type(profile.depth_widths) is not tuple or not (1 <= len(profile.depth_widths) <= _DIAG_MAX_DEPTH_ITEMS):
        raise ResliceMeasureError("ridge_profile.depth_widths không hợp lệ")

    child_expected_keys = {f.name for f in dc_fields(RidgeDepthWidthMeasurement)}
    uncertain = (not profile.mask_certified) or profile.fov_truncated or profile.bone_empty_at_station
    depth_rows: list[dict[str, Any]] = []
    recomputed_widths: list[float] = []
    seen_depths: set[float] = set()
    all_widths_ok = True

    for idx, child in enumerate(profile.depth_widths):
        if type(child) is not RidgeDepthWidthMeasurement:
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] sai kiểu runtime")
        if set(object.__getattribute__(child, "__dict__").keys()) != child_expected_keys:
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] chứa thuộc tính lạ")
        try:
            RidgeDepthWidthMeasurement.validate(child)
        except PanoError:
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] không hợp lệ") from None
        d_val = _diag_strict_float(child.depth_below_crest_mm, field_name=f"depth_widths[{idx}].depth_below_crest_mm")
        w_val = _diag_strict_float(child.width_mm, field_name=f"depth_widths[{idx}].width_mm")
        b_ext = _diag_strict_float(child.buccal_extent_mm, field_name=f"depth_widths[{idx}].buccal_extent_mm")
        l_ext = _diag_strict_float(child.lingual_extent_mm, field_name=f"depth_widths[{idx}].lingual_extent_mm")
        if min(d_val, w_val, b_ext, l_ext) < 0.0:
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] có giá trị âm")
        if d_val == 0.0 and math.copysign(1.0, d_val) < 0.0:
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] chứa -0.0 chưa chuẩn hóa")
        d_key = 0.0 if d_val == 0.0 else d_val
        if d_key in seen_depths:
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] bị trùng độ sâu")
        seen_depths.add(d_key)
        if b_ext > hw + _DIAG_VEC_TOL or l_ext > hw + _DIAG_VEC_TOL:
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] vượt quá half_width_mm")
        if (
            (not profile.fov_truncated)
            and child.has_bone
            and (b_ext >= hw - _DIAG_VEC_TOL or l_ext >= hw - _DIAG_VEC_TOL)
        ):
            raise ResliceMeasureError(
                f"ridge_profile.depth_widths[{idx}] chạm biên cửa sổ ngang nhưng fov_truncated=False"
            )
        if not math.isclose(w_val, b_ext + l_ext, rel_tol=1e-12, abs_tol=1e-12):
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] không khớp tổng bề rộng")
        if type(child.has_bone) is not bool:
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}].has_bone phải là bool")
        if not child.has_bone and (w_val != 0.0 or b_ext != 0.0 or l_ext != 0.0):
            raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] có bề rộng khác 0 khi không có xương")

        eff_w_val = min(w_val, b_ext + l_ext)
        if uncertain:
            if child.meets_min_width is not None:
                raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}].meets_min_width phải là None khi UNKNOWN")
            if profile.bone_empty_at_station and (child.has_bone or w_val != 0.0):
                raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}] mâu thuẫn với trạng thái trống xương")
        else:
            exp_meets = bool(eff_w_val >= req_w)
            if child.meets_min_width is not exp_meets:
                raise ResliceMeasureError(f"ridge_profile.depth_widths[{idx}].meets_min_width không khớp ngưỡng")
            if not exp_meets:
                all_widths_ok = False

        recomputed_widths.append(w_val)
        depth_rows.append({
            "depth_below_crest_mm": d_val,
            "width_mm": w_val,
            "buccal_extent_mm": b_ext,
            "lingual_extent_mm": l_ext,
            "has_bone": child.has_bone,
            "meets_min_width": child.meets_min_width,
        })

    if profile.bone_empty_at_station:
        if (
            profile.crest_lps is not None
            or profile.apical_lps is not None
            or profile.ridge_height_mm is not None
            or profile.min_width_mm is not None
        ):
            raise ResliceMeasureError("ridge_profile mâu thuẫn các trường None khi trống xương tại trạm")
        if profile.status != "UNKNOWN":
            raise ResliceMeasureError("ridge_profile.status bắt buộc là 'UNKNOWN' khi trống xương tại trạm")
        exp_empty_tokens: list[str] = []
        if not profile.mask_certified:
            exp_empty_tokens.append("mask_not_certified")
        if profile.fov_truncated:
            exp_empty_tokens.append("fov_truncated")
        exp_empty_tokens.append("bone_empty_at_station")
        if clean_reason != ";".join(exp_empty_tokens):
            raise ResliceMeasureError("ridge_profile.reason không khớp cờ UNKNOWN trống xương")
        crest_out: list[float] | None = None
        apical_out: list[float] | None = None
        height_out: float | None = None
        min_w_out: float | None = None
    else:
        if profile.crest_lps is None or profile.apical_lps is None:
            raise ResliceMeasureError("ridge_profile thiếu tọa độ đỉnh mào hoặc chóp xương")
        crest_v = _diag_strict_vec3(profile.crest_lps, field_name="ridge_profile.crest_lps")
        apical_v = _diag_strict_vec3(profile.apical_lps, field_name="ridge_profile.apical_lps")
        height_val = _diag_strict_float(profile.ridge_height_mm, field_name="ridge_profile.ridge_height_mm")
        min_w_val = _diag_strict_float(profile.min_width_mm, field_name="ridge_profile.min_width_mm")
        if height_val < 0.0 or min_w_val < 0.0:
            raise ResliceMeasureError("ridge_profile chiều cao/bề rộng không được âm")
        for idx, row in enumerate(depth_rows):
            if row["depth_below_crest_mm"] > height_val + _DIAG_VEC_TOL and (
                row["has_bone"]
                or row["width_mm"] != 0.0
                or row["buccal_extent_mm"] != 0.0
                or row["lingual_extent_mm"] != 0.0
            ):
                raise ResliceMeasureError(
                    f"ridge_profile.depth_widths[{idx}] vượt quá ridge_height_mm nhưng vẫn báo có xương"
                )
        err_vec = (
            (crest_v[0] - apical_v[0]) - height_val * o_vec[0],
            (crest_v[1] - apical_v[1]) - height_val * o_vec[1],
            (crest_v[2] - apical_v[2]) - height_val * o_vec[2],
        )
        dc_c = (crest_v[0] - center[0], crest_v[1] - center[1], crest_v[2] - center[2])
        da_c = (apical_v[0] - center[0], apical_v[1] - center[1], apical_v[2] - center[2])
        vc = dc_c[0] * o_vec[0] + dc_c[1] * o_vec[1] + dc_c[2] * o_vec[2]
        va = da_c[0] * o_vec[0] + da_c[1] * o_vec[1] + da_c[2] * o_vec[2]
        c_off = math.hypot(dc_c[0] - vc * o_vec[0], dc_c[1] - vc * o_vec[1], dc_c[2] - vc * o_vec[2])
        a_off = math.hypot(da_c[0] - va * o_vec[0], da_c[1] - va * o_vec[1], da_c[2] - va * o_vec[2])
        if (
            not (math.isfinite(vc) and math.isfinite(va) and math.isfinite(c_off) and math.isfinite(a_off))
            or math.hypot(*err_vec) > _DIAG_VEC_TOL * max(1.0, height_val)
            or c_off > _DIAG_VEC_TOL * max(1.0, abs(vc))
            or a_off > _DIAG_VEC_TOL * max(1.0, abs(va))
            or abs(vc) > hh + _DIAG_VEC_TOL
            or abs(va) > hh + _DIAG_VEC_TOL
        ):
            raise ResliceMeasureError("ridge_profile crest_lps/apical_lps không khớp trục đứng hoặc chiều cao")
        if (not profile.fov_truncated) and (
            abs(vc) >= hh - _DIAG_VEC_TOL or abs(va) >= hh - _DIAG_VEC_TOL
        ):
            raise ResliceMeasureError("ridge_profile chạm biên cửa sổ đứng nhưng fov_truncated=False")
        exp_min_w = min(recomputed_widths)
        if min_w_val != exp_min_w:
            raise ResliceMeasureError("ridge_profile.min_width_mm không khớp giá trị nhỏ nhất của depth_widths")
        if uncertain:
            exp_status = "UNKNOWN"
            exp_unk_tokens: list[str] = []
            if not profile.mask_certified:
                exp_unk_tokens.append("mask_not_certified")
            if profile.fov_truncated:
                exp_unk_tokens.append("fov_truncated")
            exp_reason: str | None = ";".join(exp_unk_tokens)
        else:
            height_ok = bool(height_val >= req_h)
            if height_ok and all_widths_ok:
                exp_status = "PASS"
                exp_reason = None
            else:
                exp_status = "INSUFFICIENT_BONE"
                if (not height_ok) and (not all_widths_ok):
                    exp_reason = "insufficient_height_and_width"
                elif not height_ok:
                    exp_reason = "insufficient_height"
                else:
                    exp_reason = "insufficient_width"
        if profile.status != exp_status:
            raise ResliceMeasureError("ridge_profile.status mâu thuẫn với kết quả kiểm tra độc lập")
        if clean_reason != exp_reason:
            raise ResliceMeasureError("ridge_profile.reason không khớp với kết quả kiểm tra độc lập")
        crest_out = list(crest_v)
        apical_out = list(apical_v)
        height_out = height_val
        min_w_out = min_w_val

    return {
        "s_mm": s_mm,
        "center_lps": list(center),
        "tangent_lps": list(t_vec),
        "e_buccal_lps": list(b_vec),
        "e_occlusal_lps": list(o_vec),
        "crest_lps": crest_out,
        "apical_lps": apical_out,
        "ridge_height_mm": height_out,
        "min_width_mm": min_w_out,
        "min_required_width_mm": req_w,
        "min_required_height_mm": req_h,
        "half_width_mm": hw,
        "half_height_mm": hh,
        "step_mm": step,
        "mask_certified": profile.mask_certified,
        "fov_truncated": profile.fov_truncated,
        "bone_empty_at_station": profile.bone_empty_at_station,
        "depth_widths": depth_rows,
        "status": profile.status,
        "reason": clean_reason,
        "frame": "CBCT_LPS",
        "measurement_grade": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }


def _verify_and_serialize_anterior_loop_qc(qc: object) -> dict[str, Any]:
    """Independently cross-verify exact ``AnteriorLoopSafetyQC`` geometry, clearances, and status."""
    if type(qc) is not AnteriorLoopSafetyQC:
        raise ResliceMeasureError("anterior_loop_qc phải là đúng kiểu AnteriorLoopSafetyQC (cấm lớp con)")
    expected_keys = {f.name for f in dc_fields(AnteriorLoopSafetyQC)}
    if set(object.__getattribute__(qc, "__dict__").keys()) != expected_keys:
        raise ResliceMeasureError("anterior_loop_qc chứa thuộc tính lạ hoặc bị ghi đè phương thức")
    try:
        AnteriorLoopSafetyQC.validate(qc)
    except (CanalError, GeometryError):
        raise ResliceMeasureError("anterior_loop_qc không đạt kiểm tra toàn vẹn hình học") from None

    if type(qc.foramen_end) is not str or qc.foramen_end not in _DIAG_LOOP_ENDS:
        raise ResliceMeasureError("anterior_loop_qc.foramen_end không hợp lệ")
    if type(qc.status) is not str or qc.status not in _DIAG_LOOP_STATUSES:
        raise ResliceMeasureError("anterior_loop_qc.status không hợp lệ")
    if type(qc.collides) is not bool:
        raise ResliceMeasureError("anterior_loop_qc.collides phải là bool")
    if type(qc.frame) is not str or qc.frame != "CBCT_LPS":
        raise ResliceMeasureError("anterior_loop_qc.frame phải là 'CBCT_LPS'")
    if type(qc.measurement_grade) is not str or qc.measurement_grade != "ESTIMATED":
        raise ResliceMeasureError("anterior_loop_qc.measurement_grade phải là 'ESTIMATED'")
    if type(qc.review_status) is not str or qc.review_status != "draft_ai":
        raise ResliceMeasureError("anterior_loop_qc.review_status phải là 'draft_ai'")
    if qc.requires_doctor_confirmation is not True:
        raise ResliceMeasureError("anterior_loop_qc.requires_doctor_confirmation bắt buộc là True")

    f_pt = _diag_strict_vec3(qc.foramen_point_lps, field_name="anterior_loop_qc.foramen_point_lps")
    e_tan = _diag_strict_vec3(qc.exit_tangent_lps, field_name="anterior_loop_qc.exit_tangent_lps")
    l_end = _diag_strict_vec3(qc.anterior_loop_end_lps, field_name="anterior_loop_qc.anterior_loop_end_lps")

    ext = _diag_strict_float(qc.anterior_loop_extension_mm, field_name="anterior_loop_qc.anterior_loop_extension_mm")
    end_r = _diag_strict_float(qc.end_conservative_radius_mm, field_name="anterior_loop_qc.end_conservative_radius_mm")
    for_r = _diag_strict_float(qc.foramen_radius_mm, field_name="anterior_loop_qc.foramen_radius_mm")
    cap_r = _diag_strict_float(qc.loop_capsule_radius_mm, field_name="anterior_loop_qc.loop_capsule_radius_mm")
    imp_r = _diag_strict_float(qc.implant_radius_mm, field_name="anterior_loop_qc.implant_radius_mm")
    margin = _diag_strict_float(qc.min_safety_margin_mm, field_name="anterior_loop_qc.min_safety_margin_mm")
    canal_c = _diag_strict_float(qc.canal_clearance_mm, field_name="anterior_loop_qc.canal_clearance_mm")
    loop_c = _diag_strict_float(qc.anterior_loop_clearance_mm, field_name="anterior_loop_qc.anterior_loop_clearance_mm")
    comb_c = _diag_strict_float(qc.min_combined_clearance_mm, field_name="anterior_loop_qc.min_combined_clearance_mm")
    bound = _diag_strict_float(qc.polyline_error_bound_mm, field_name="anterior_loop_qc.polyline_error_bound_mm")

    if ext < 0.0 or end_r <= 0.0 or for_r < 0.0 or cap_r <= 0.0 or imp_r <= 0.0 or margin < 0.0 or bound < 0.0:
        raise ResliceMeasureError("anterior_loop_qc chứa kích thước âm hoặc không dương")
    tan_norm = math.hypot(*e_tan)
    if not math.isfinite(tan_norm) or abs(tan_norm - 1.0) > _DIAG_VEC_TOL:
        raise ResliceMeasureError("anterior_loop_qc.exit_tangent_lps không phải vector đơn vị")
    end_err = (
        l_end[0] - (f_pt[0] + ext * e_tan[0]),
        l_end[1] - (f_pt[1] + ext * e_tan[1]),
        l_end[2] - (f_pt[2] + ext * e_tan[2]),
    )
    if math.hypot(*end_err) > _DIAG_VEC_TOL * max(1.0, ext):
        raise ResliceMeasureError("anterior_loop_qc.anterior_loop_end_lps không khớp hình học capsule")
    if cap_r != max(end_r, for_r):
        raise ResliceMeasureError("anterior_loop_qc.loop_capsule_radius_mm không khớp max(end_r, foramen_r)")
    exp_comb = min(canal_c, loop_c)
    if comb_c != exp_comb:
        raise ResliceMeasureError("anterior_loop_qc.min_combined_clearance_mm không khớp min(canal, loop)")
    if qc.collides is not bool(exp_comb < 0.0):
        raise ResliceMeasureError("anterior_loop_qc.collides mâu thuẫn với min_combined_clearance_mm")

    exp_status = "COLLISION" if exp_comb < 0.0 else ("BELOW_MARGIN" if exp_comb < margin else "PASS")
    if qc.status != exp_status:
        raise ResliceMeasureError("anterior_loop_qc.status mâu thuẫn với khoảng cách an toàn")

    return {
        "foramen_end": qc.foramen_end,
        "foramen_point_lps": list(f_pt),
        "exit_tangent_lps": list(e_tan),
        "anterior_loop_end_lps": list(l_end),
        "anterior_loop_extension_mm": ext,
        "end_conservative_radius_mm": end_r,
        "foramen_radius_mm": for_r,
        "loop_capsule_radius_mm": cap_r,
        "implant_radius_mm": imp_r,
        "min_safety_margin_mm": margin,
        "canal_clearance_mm": canal_c,
        "anterior_loop_clearance_mm": loop_c,
        "min_combined_clearance_mm": comb_c,
        "polyline_error_bound_mm": bound,
        "collides": qc.collides,
        "status": qc.status,
        "frame": "CBCT_LPS",
        "measurement_grade": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
    }


def ridge_and_anterior_loop_diagnostics(
    ridge_profile: RidgeCrossSectionProfile | None = None,
    anterior_loop_qc: AnteriorLoopSafetyQC | None = None,
    *,
    site_id: str | None = None,
) -> dict[str, Any]:
    """Build a tamper-proof, PHI-free, strictly JSON-serializable (``allow_nan=False``)
    read-only diagnostic summary combining alveolar ridge cross-section profiling and
    mental-foramen anterior-loop IAN safety QC.

    Never mutates ``ReviewGraph``; always marks ``ESTIMATED`` / ``draft_ai`` with
    ``requires_doctor_confirmation=True``; rejects forged/tampered dataclasses,
    subclasses, ``EvilStr``, PHI/path strings (0 PHI echo), ``bool``, and ``NaN``/``Inf``.
    """
    clean_site_id: str | None = None
    if site_id is not None:
        clean_site_id = _validate_diag_plain_str(site_id, field_name="site_id")

    ridge_dict = (
        _verify_and_serialize_ridge_profile(ridge_profile) if ridge_profile is not None else None
    )
    loop_dict = (
        _verify_and_serialize_anterior_loop_qc(anterior_loop_qc)
        if anterior_loop_qc is not None
        else None
    )

    warnings: list[str] = []
    has_fail = False
    has_unknown = False

    if ridge_dict is not None:
        r_status = ridge_dict["status"]
        if r_status == "INSUFFICIENT_BONE":
            has_fail = True
            warnings.append("Kích thước sống hàm chưa đạt ngưỡng yêu cầu do người gọi cung cấp.")
        elif r_status == "UNKNOWN":
            has_unknown = True
            if not ridge_dict["mask_certified"]:
                warnings.append("Mặt nạ xương chưa được bác sĩ xác nhận (UNKNOWN · ESTIMATED).")
            if ridge_dict["fov_truncated"]:
                warnings.append("Mặt cắt xương chạm biên FOV CBCT (FOV truncation -> UNKNOWN).")
            if ridge_dict["bone_empty_at_station"]:
                warnings.append("Không tìm thấy xương dọc đường tâm cung tại trạm mặt cắt (UNKNOWN).")

    if loop_dict is not None:
        l_status = loop_dict["status"]
        if l_status == "COLLISION":
            has_fail = True
            warnings.append("Phát hiện va chạm implant với ống thần kinh hoặc vùng vòng cung trước lỗ cằm.")
        elif l_status == "BELOW_MARGIN":
            has_fail = True
            warnings.append("Khoảng cách an toàn tới ống thần kinh / vòng cung trước lỗ cằm nhỏ hơn ngưỡng yêu cầu.")

    if ridge_dict is None and loop_dict is None:
        overall_status = "UNKNOWN"
        warnings.append("Chưa có dữ liệu mặt cắt sống hàm hoặc vùng vòng cung trước lỗ cằm.")
    elif has_fail:
        overall_status = "FAIL"
    elif has_unknown:
        overall_status = "UNKNOWN"
    else:
        overall_status = "PASS"

    payload: dict[str, Any] = {
        "diagnostics_kind": "ridge_cross_section_and_anterior_loop",
        "site_id": clean_site_id,
        "overall_status": overall_status,
        "ridge_status": ridge_dict["status"] if ridge_dict is not None else None,
        "anterior_loop_status": loop_dict["status"] if loop_dict is not None else None,
        "ridge": ridge_dict,
        "anterior_loop": loop_dict,
        "warnings": warnings,
        "frame": "CBCT_LPS",
        "units": "mm",
        "measurement_grade": "ESTIMATED",
        "status": "ESTIMATED",
        "review_status": "draft_ai",
        "requires_doctor_confirmation": True,
        "phi_free": True,
    }
    json.dumps(payload, allow_nan=False, ensure_ascii=False)
    return payload
