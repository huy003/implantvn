"""Ordered, catalog-bound drill previews in CBCT_LPS (mm). Research only.

The nominal stop depth ends at the implant apex. The tip extends beyond it
and is included when checking each working length and placing its shoulder.
No guide recess, clinical clearance or approval is inferred here.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Optional, Tuple

import numpy as np

from ivn import frames
from ivn.catalog import CatalogError, CatalogReview
from ivn.decision.model import ImplantPlan
from ivn.guide import (
    DrillKitSpec, GuideError, SleeveSpec, _num, check_catalog_drill, drill_depth_mm,
    place_sleeve,
)
from ivn.mesh_ops import MeshOpsError, mesh_topology_report
from ivn.mesh_selfint import self_intersections


@dataclass(frozen=True)
class DrillSpec:
    ref: str
    role: str
    diameter_mm: float
    working_length_mm: float


@dataclass(frozen=True)
class DrillStopSpec:
    """Explicit collar dimensions. The opening is the missing angular sector."""

    inner_diameter_mm: float
    outer_diameter_mm: float
    min_wall_mm: float
    opening_angle_deg: float


@dataclass(frozen=True)
class ProtocolKitSpec(DrillKitSpec):
    """One sourced subset of a kit for one implant/metal cylinder pair.

    The caller supplies the complete list for that pair. Never derive roles,
    diameters or working lengths from the implant or handpiece settings.
    """

    implant_ref: Optional[str] = None
    sleeve_ref: Optional[str] = None
    catalog_version: Optional[str] = None
    source: Optional[str] = None
    drills: Tuple[DrillSpec, ...] = ()
    drill_stop: Optional[DrillStopSpec] = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.drills, list):
            object.__setattr__(self, "drills", tuple(self.drills))


@dataclass(frozen=True)
class DrillingStep:
    step_index: int
    drill_ref: str
    role: str
    drill_diameter_mm: float
    working_length_mm: float
    drill_stop_depth_mm: float
    tip_depth_mm: float
    collar_height_mm: float
    status: str = "ESTIMATED"
    requires_doctor_confirmation: bool = True


@dataclass(frozen=True)
class DrillingSequence:
    plan: ImplantPlan
    sleeve: SleeveSpec
    kit: ProtocolKitSpec
    catalog_review: CatalogReview
    steps: Tuple[DrillingStep, ...]
    status: str = "ESTIMATED"
    requires_doctor_confirmation: bool = True

    def validate(self) -> None:
        """Recheck detached results at the report and mesh boundaries."""
        if (self.requires_doctor_confirmation is not True or not isinstance(self.steps, tuple)
                or any(not isinstance(s, DrillingStep) or type(s.step_index) is not int
                       or s.requires_doctor_confirmation is not True
                       for s in self.steps)
                or self != build_drilling_sequence(self.plan, self.sleeve, self.kit, self.catalog_review)):
            raise GuideError("Bảng khoan đã thay đổi hoặc thiếu yêu cầu bác sĩ xác nhận")
        for step in self.steps:
            for field in ("drill_diameter_mm", "working_length_mm", "drill_stop_depth_mm",
                          "tip_depth_mm", "collar_height_mm"):
                _num(getattr(step, field), field)  # bool compares equal to 1.0 in Python


_CHORD_WALL_REL_TOL = 0.005
_CHORD_WALL_ABS_TOL_MM = 0.01


def _dec_frac(value: float) -> Fraction:
    """Chuyển số thực hữu hạn sang phân số thập phân chính xác (tránh lệch IEEE 754 ở biên)."""
    return Fraction(str(float(value)))


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value.strip() == value


def _check_stop(stop: DrillStopSpec, sleeve: SleeveSpec) -> None:
    if not isinstance(stop, DrillStopSpec):
        raise GuideError("Thiếu thông số drill_stop")
    bore = _num(stop.inner_diameter_mm, "drill_stop.inner_diameter_mm")
    outer = _num(stop.outer_diameter_mm, "drill_stop.outer_diameter_mm")
    wall = _num(stop.min_wall_mm, "drill_stop.min_wall_mm")
    angle = _num(stop.opening_angle_deg, "drill_stop.opening_angle_deg")
    contact = sleeve.lip.diameter_mm if sleeve.lip else sleeve.outer_diameter_mm
    # BP 140970a70 sets D = max(B, A + 2m). Reject an undersized supplied
    # part instead of changing its catalog dimensions. Compare in exact decimal
    # rationals so IEEE 754 rounding neither rejects exact D == A + 2m nor
    # accepts a -1 ULP deficit.
    if (angle >= 360 or outer <= bore or _dec_frac(outer) < _dec_frac(bore) + 2 * _dec_frac(wall)
            or bore >= contact or outer <= sleeve.inner_diameter_mm):
        raise GuideError("drill_stop không đủ thành, sai góc mở hoặc không tựa trên ống")


def build_drilling_sequence(plan: ImplantPlan, sleeve: SleeveSpec, kit: ProtocolKitSpec,
                            catalog_review: CatalogReview) -> DrillingSequence:
    """Order a complete, explicitly selected protocol. Never drop an invalid drill."""
    if not isinstance(plan, ImplantPlan) or not isinstance(sleeve, SleeveSpec):
        raise GuideError("Thiếu ImplantPlan hoặc SleeveSpec")
    if not isinstance(kit, ProtocolKitSpec) or not isinstance(catalog_review, CatalogReview):
        raise GuideError("Thiếu kit có trình tự hoặc đối chiếu catalog")
    if not all(_identifier(v) for v in (kit.source, kit.catalog_version, kit.implant_ref, kit.sleeve_ref)):
        raise GuideError("Thiếu nguồn hoặc mã trình tự khoan")
    try:
        implant = check_catalog_drill(catalog_review, plan, sleeve, kit)
    except CatalogError as exc:
        raise GuideError(str(exc)) from exc
    sleeve_refs = {s.ref for i, s in zip(catalog_review.implants, catalog_review.sleeves) if i == implant}
    if (kit.catalog_version != catalog_review.catalog_version or kit.implant_ref != implant.ref
            or sleeve_refs != {kit.sleeve_ref}):
        raise GuideError("Trình tự không khớp phiên bản, implant hoặc ống đã lưu")
    _num(implant.apex_diameter_mm, "apex_diameter_mm")
    _check_stop(kit.drill_stop, sleeve)
    depth = drill_depth_mm(plan, sleeve, kit)
    if depth.status != "selected":
        raise GuideError(depth.reason or "Thiếu chiều dài làm việc")
    exact_nominal = (
        _dec_frac(plan.length_mm)
        + _dec_frac(sleeve.offset_mm)
        + _dec_frac(sleeve.height_mm)
        + _dec_frac(sleeve.lip_height_mm)
    )
    exact_total = exact_nominal + _dec_frac(kit.drill_tip_length_mm)
    nominal = float(exact_nominal)
    total = float(exact_total)
    if not (math.isfinite(nominal) and math.isfinite(total)):
        raise GuideError("Độ sâu khoan không hữu hạn")
    if not isinstance(kit.drills, tuple) or len(kit.drills) < 3:
        raise GuideError("Thiếu trình tự pilot, twist và shaping/final")
    refs = set()
    for drill in kit.drills:
        if (not isinstance(drill, DrillSpec) or not _identifier(drill.ref)
                or not _identifier(drill.role) or drill.ref in refs):
            raise GuideError("Thiếu loại hoặc sai mã mũi khoan")
        refs.add(drill.ref)
        diameter = _num(drill.diameter_mm, "drill.diameter_mm")
        length = _num(drill.working_length_mm, "drill.working_length_mm")
        if diameter > plan.diameter_mm or diameter >= min(sleeve.inner_diameter_mm, kit.drill_stop.inner_diameter_mm):
            raise GuideError("Mũi quá cỡ implant hoặc chạm thành ống/cữ")
        # No tolerance on reach. A flush shoulder leaves no space for a collar.
        # Compare in exact decimal rationals to eliminate spurious ~1e-15 mm collars
        # from IEEE 754 round-down on exact flush shoulders.
        if length not in kit.available_drill_lengths_mm or _dec_frac(length) <= exact_total:
            raise GuideError("Chiều dài mũi ngoài kit hoặc không đủ cho chóp và cữ")

    ordered = sorted(kit.drills, key=lambda d: float(d.diameter_mm))
    roles = [d.role for d in ordered]
    # A catalog can specify shaping, final, or both in that order.
    end = -2 if roles[-2:] == ["shaping", "final"] else -1
    if (roles[:2] != ["pilot", "twist"] or roles[-1] not in ("shaping", "final")
            or any(role != "twist" for role in roles[1:end])
            or any(float(a.diameter_mm) >= float(b.diameter_mm) for a, b in zip(ordered, ordered[1:]))):
        raise GuideError("Sai thứ tự hoặc đường kính mũi không tăng nghiêm ngặt")
    steps = tuple(
        DrillingStep(
            index,
            drill.ref,
            drill.role,
            float(drill.diameter_mm),
            float(drill.working_length_mm),
            nominal,
            total,
            float(_dec_frac(drill.working_length_mm) - exact_total),
        )
        for index, drill in enumerate(ordered, start=1)
    )
    return DrillingSequence(plan, sleeve, kit, catalog_review, steps)


@dataclass(frozen=True)
class DrillStopMesh:
    vertices_lps: np.ndarray
    faces: np.ndarray
    n_components: int
    euler_characteristic: int
    self_intersections: int
    status: str = "ESTIMATED"
    requires_doctor_confirmation: bool = True
    chord_wall_mm: Optional[float] = None


def _collar_frame(sequence: DrillingSequence, opening_direction_lps) -> np.ndarray:
    placement = place_sleeve(sequence.plan, sequence.sleeve)
    z = -np.asarray(placement.axis_lps)
    direction = np.asarray(opening_direction_lps)
    if direction.shape != (3,) or direction.dtype.kind not in "fiu" or not np.isfinite(direction).all():
        raise GuideError("Thiếu hướng mở cữ CBCT_LPS")
    x = direction - (direction @ z) * z
    norm = np.linalg.norm(x)
    if not math.isfinite(norm) or norm <= 64 * np.finfo(float).eps * np.linalg.norm(direction):
        raise GuideError("Hướng mở cữ trùng trục implant")
    x /= norm
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    pose[:3, 3] = placement.reference_point_lps
    frames.assert_rigid(pose, name="drill_stop")
    return pose


def build_drill_stop_mesh(sequence: DrillingSequence, *, step_index: int,
                          opening_direction_lps, segments: int = 64) -> DrillStopMesh:
    """Closed C-shaped collar between the sleeve/lip and the drill shoulder.

    Closing both radial cuts gives Euler 2. A complete annulus would have
    Euler 0. The explicit opening direction fixes roll under a change of pose.
    """
    if not isinstance(sequence, DrillingSequence):
        raise GuideError("Thiếu bảng khoan")
    sequence.validate()
    if type(step_index) is not int or not 1 <= step_index <= len(sequence.steps):
        raise GuideError("Sai bước khoan")
    if type(segments) is not int or segments < 3:
        raise GuideError("segments phải là số nguyên >= 3")
    step = sequence.steps[step_index - 1]
    stop = sequence.kit.drill_stop
    half_gap = math.radians(stop.opening_angle_deg) / 2
    angles = np.linspace(half_gap, math.tau - half_gap, segments + 1)
    dtheta = float(np.max(np.diff(angles)))
    chord = math.cos(dtheta / 2)
    chord_wall_mm = ((stop.outer_diameter_mm - stop.inner_diameter_mm) / 2.0) * chord
    if (stop.inner_diameter_mm * chord <= step.drill_diameter_mm
            or stop.outer_diameter_mm * chord <= sequence.sleeve.inner_diameter_mm
            or (stop.outer_diameter_mm / 2.0) * chord <= (stop.inner_diameter_mm / 2.0)
            or not math.isfinite(chord_wall_mm)
            or chord_wall_mm < stop.min_wall_mm * (1.0 - _CHORD_WALL_REL_TOL)
            or (stop.min_wall_mm - chord_wall_mm) > _CHORD_WALL_ABS_TOL_MM):
        raise GuideError(
            "Đa giác cữ chạm mũi, không tựa trên ống hoặc thành đa giác mỏng dưới ngưỡng, cần tăng segments"
        )
    # Each cross section is ordered inner base, outer base, outer top, inner top.
    radii = np.array([stop.inner_diameter_mm, stop.outer_diameter_mm,
                      stop.outer_diameter_mm, stop.inner_diameter_mm], dtype=float) / 2
    local = np.empty((segments + 1, 4, 3))
    local[:, :, 0] = np.cos(angles)[:, None] * radii
    local[:, :, 1] = np.sin(angles)[:, None] * radii
    local[:, :, 2] = (0., 0., step.collar_height_mm, step.collar_height_mm)
    faces = []
    for i in range(segments):
        for j in range(4):
            a, b = 4*i + j, 4*i + (j+1) % 4
            faces.extend(((a, a+4, b+4), (a, b+4, b)))
    end = 4 * segments
    faces.extend(((0, 1, 2), (0, 2, 3), (end, end+2, end+1), (end, end+3, end+2)))
    triangles = np.asarray(faces, dtype=np.int64)
    try:
        pose = _collar_frame(sequence, opening_direction_lps)
        vertices = frames.apply(pose, local.reshape(-1, 3))
        qc = mesh_topology_report(vertices, triangles)
        if (not qc.is_closed_manifold or qc.n_components != 1 or qc.euler_characteristic != 2
                or qc.n_duplicate_vertices or qc.n_zero_area_faces
                or not math.isfinite(qc.signed_volume) or qc.signed_volume <= 0):
            raise GuideError("Hình học cữ khoan không hợp lệ")
        hits, _ = self_intersections(vertices, triangles, check_patch=True)
    except (frames.FrameError, MeshOpsError, ValueError, TypeError, ArithmeticError) as exc:
        raise GuideError("Không thể kiểm hình học cữ khoan") from exc
    if hits:
        raise GuideError("Cữ khoan tự giao")
    vertices.setflags(write=False)
    triangles.setflags(write=False)
    return DrillStopMesh(
        vertices, triangles, qc.n_components, qc.euler_characteristic, hits,
        chord_wall_mm=float(chord_wall_mm),
    )
