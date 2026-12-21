"""Ordered, catalog-bound drill previews in CBCT_LPS (mm). Research only.

The nominal stop depth ends at the implant apex. The tip extends beyond it
and is included when checking each working length and placing its shoulder.
No guide recess, clinical clearance or approval is inferred here.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from fractions import Fraction
import math
from typing import Any, Optional, Tuple

import numpy as np

from ivn import frames
from ivn.catalog import (
    CatalogError,
    CatalogReview,
    VENDOR_STOP_TYPES,
    _ALLOWED_DRILL_ROLES,
    _DRILL_ROLE_STAGE,
    _PARTIAL_DEPTH_DRILL_ROLES,
    _SHA256_LOWER_RE,
    _guidance_error,
    _protocol_audit_error,
    _tip_error,
)
from ivn.decision.model import ImplantPlan
from ivn.guide import (
    DrillKitSpec, GuideError, SleeveSpec, _num, check_catalog_drill, drill_depth_mm,
    place_sleeve,
)
from ivn.mesh_ops import MeshOpsError, mesh_topology_report
from ivn.mesh_selfint import self_intersections


class DrillProtocolError(GuideError, ValueError):
    """Fail-closed error for guided drill-stack kinematics and protocol checks."""


_VALID_FDI_TEETH = frozenset(
    list(range(11, 19)) + list(range(21, 29)) + list(range(31, 39)) + list(range(41, 49))
)
_KINEMATICS_ALLOWED_SAFETY_STATUSES = frozenset({"PASS", "FAIL", "UNKNOWN"})
_KINEMATICS_VEC_TOL_MM = 1e-6


@dataclass(frozen=True)
class DrillSpec:
    ref: str
    role: str
    diameter_mm: float
    working_length_mm: float
    step_index: Optional[int] = None
    tip_length_mm: Optional[float] = None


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
    enforce_declared_order: bool = False
    document_revision: Optional[str] = None
    document_pdf_sha256: Optional[str] = None
    guidance_type: Optional[str] = None
    key_od_mm: Optional[float] = None
    key_id_mm: Optional[float] = None
    key_height_mm: Optional[float] = None
    stopper_diameter_mm: Optional[float] = None
    allow_two_step_protocol: bool = False
    two_step_rationale: Optional[str] = None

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
    tip_length_mm: Optional[float] = None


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
        # Rebuilding above already checks W - R exactly for each drill. Only
        # a flush vendor stop can produce a zero collar. Reject bool even then.
        for step in self.steps:
            for field in ("drill_diameter_mm", "working_length_mm", "drill_stop_depth_mm",
                          "tip_depth_mm", "tip_length_mm"):
                _num(getattr(step, field), field)  # bool compares equal to 1.0 in Python
            _num(step.collar_height_mm, "collar_height_mm", positive=self.kit.guidance_type not in VENDOR_STOP_TYPES)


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
    error = (
        _guidance_error(
            kit.guidance_type, kit.drill_stop, sleeve.inner_diameter_mm, key_od_mm=kit.key_od_mm,
            key_id_mm=kit.key_id_mm, key_height_mm=kit.key_height_mm,
            stopper_diameter_mm=kit.stopper_diameter_mm,
        )
        or _protocol_audit_error(kit.allow_two_step_protocol, kit.two_step_rationale)
        or _tip_error(kit.drill_tip_length_mm)
    )
    if error:
        raise GuideError(error)
    if kit.guidance_type == "c_stop":
        _check_stop(kit.drill_stop, sleeve)
    depth = drill_depth_mm(plan, sleeve, kit)
    # The envelope may be longer than every actual step. Reach is checked
    # exactly for each drill below, even when the generic selector has no fit.
    if depth.status != "selected" and (
        depth.status != "no_fit" or not isinstance(kit.drills, tuple)
        or not all(isinstance(d, DrillSpec) and d.tip_length_mm is not None for d in kit.drills)
    ):
        raise GuideError(depth.reason or "Thiếu chiều dài làm việc")
    exact_nominal = (
        _dec_frac(plan.length_mm)
        + _dec_frac(sleeve.offset_mm)
        + _dec_frac(sleeve.height_mm)
        + _dec_frac(sleeve.lip_height_mm)
        + (_dec_frac(kit.key_height_mm) if kit.guidance_type == "sleeve_in_sleeve" else 0)
    )
    nominal = float(exact_nominal)
    if not math.isfinite(nominal):
        raise GuideError("Độ sâu khoan không hữu hạn")
    if type(kit.enforce_declared_order) is not bool:
        raise GuideError("enforce_declared_order phải là bool")
    if kit.document_revision is not None or kit.document_pdf_sha256 is not None:
        if (
            not _identifier(kit.document_revision)
            or type(kit.document_pdf_sha256) is not str
            or _SHA256_LOWER_RE.fullmatch(kit.document_pdf_sha256) is None
        ):
            raise GuideError("Thiếu hoặc sai document_revision / document_pdf_sha256 của tài liệu hãng")
    if not isinstance(kit.drills, tuple) or len(kit.drills) < 2:
        raise GuideError("INVALID_DRILL_PROTOCOL: Thiếu trình tự tối thiểu 2 bước")
    if len(kit.drills) == 2 and not kit.allow_two_step_protocol:
        raise GuideError("SHORT_DRILL_PROTOCOL: Thiếu trình tự tối thiểu 3 bước (initial/lance/pilot, twist, shaping/tap/final)")
    refs = set()
    tip_lengths = {}
    tip_depths = {}
    has_step_indices = []
    for drill in kit.drills:
        if (not isinstance(drill, DrillSpec) or not _identifier(drill.ref)
                or not _identifier(drill.role) or drill.ref in refs):
            raise GuideError("Thiếu loại hoặc sai mã mũi khoan")
        if drill.step_index is not None:
            if type(drill.step_index) is not int or drill.step_index < 1:
                raise GuideError("step_index phải là số nguyên >= 1")
            has_step_indices.append(True)
        else:
            has_step_indices.append(False)
        if drill.role not in _ALLOWED_DRILL_ROLES:
            raise GuideError("Vai trò mũi khoan không thuộc danh mục cho phép")
        if drill.role in _PARTIAL_DEPTH_DRILL_ROLES:
            raise GuideError("Bước cortical/countersink chỉ tới mào xương — chưa mô hình hoá độ sâu từng phần")
        refs.add(drill.ref)
        diameter = _num(drill.diameter_mm, "drill.diameter_mm")
        length = _num(drill.working_length_mm, "drill.working_length_mm")
        if kit.guidance_type == "sleeve_in_sleeve" and _dec_frac(diameter) >= _dec_frac(kit.key_id_mm):
            raise GuideError("DRILL_EXCEEDS_KEY_ID")
        if kit.guidance_type == "integrated_collar" and _dec_frac(diameter) >= _dec_frac(sleeve.inner_diameter_mm):
            raise GuideError("DRILL_EXCEEDS_SLEEVE_BORE")
        if (diameter > plan.diameter_mm or diameter >= sleeve.inner_diameter_mm
                or (kit.guidance_type == "c_stop" and diameter >= kit.drill_stop.inner_diameter_mm)):
            raise GuideError("Mũi quá cỡ implant hoặc chạm thành ống/cữ")
        eff_tip = kit.drill_tip_length_mm if drill.tip_length_mm is None else drill.tip_length_mm
        tip_error = _tip_error(eff_tip, kit.drill_tip_length_mm)
        if tip_error:
            raise GuideError(tip_error)
        exact_total = exact_nominal + _dec_frac(eff_tip)
        # No tolerance on reach. In printed-collar mode (c_stop) a flush shoulder
        # leaves no space for a collar. Vendor mechanical stops (integrated_collar,
        # sleeve_in_sleeve) seat flush, so W == R is valid there (collar 0).
        # Compare in exact decimal rationals to eliminate spurious ~1e-15 mm collars
        # from IEEE 754 round-down on exact flush shoulders.
        length_frac = _dec_frac(length)
        too_short = (length_frac < exact_total if kit.guidance_type in VENDOR_STOP_TYPES
                     else length_frac <= exact_total)
        if length not in kit.available_drill_lengths_mm or too_short:
            raise GuideError("Chiều dài mũi ngoài kit hoặc không đủ cho chóp và cữ")
        tip_lengths[drill.ref] = float(eff_tip)
        tip_depths[drill.ref] = exact_total

    any_step_index = any(has_step_indices)
    if any_step_index:
        if not all(has_step_indices):
            raise GuideError("step_index phải được khai báo đầy đủ cho mọi mũi khoan")
        if [d.step_index for d in kit.drills] != list(range(1, len(kit.drills) + 1)):
            raise GuideError("step_index phải là dãy số nguyên liên tiếp 1..N theo đúng thứ tự khai báo")
    if kit.enforce_declared_order or any_step_index or len(kit.drills) == 2:
        if any(_dec_frac(a.diameter_mm) >= _dec_frac(b.diameter_mm) for a, b in zip(kit.drills, kit.drills[1:])):
            raise GuideError("Thứ tự mũi khoan khai báo không trùng thứ tự đường kính tăng nghiêm ngặt")
        ordered = kit.drills
    else:
        ordered = tuple(sorted(kit.drills, key=lambda d: _dec_frac(d.diameter_mm)))
    roles = [d.role for d in ordered]
    if len(roles) == 2 and (roles[0] not in ("initial", "pilot") or roles[1] != "final"):
        raise GuideError("DRILL_PROTOCOL_BAD_ROLE_ORDER")
    stages = [_DRILL_ROLE_STAGE[role] for role in roles]
    if (
        stages[0] > 1
        or stages[-1] < 3
        or roles.count("pilot") > 1
        or any(b < a for a, b in zip(stages, stages[1:]))
        or any(_dec_frac(a.diameter_mm) >= _dec_frac(b.diameter_mm) for a, b in zip(ordered, ordered[1:]))
    ):
        raise GuideError("Sai thứ tự hoặc đường kính mũi không tăng nghiêm ngặt")
    steps = tuple(
        DrillingStep(
            index,
            drill.ref,
            drill.role,
            float(drill.diameter_mm),
            float(drill.working_length_mm),
            nominal,
            float(tip_depths[drill.ref]),
            float(_dec_frac(drill.working_length_mm) - tip_depths[drill.ref]),
            tip_length_mm=tip_lengths[drill.ref],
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


def _require_c_stop(sequence: DrillingSequence) -> DrillStopSpec:
    if (not isinstance(sequence, DrillingSequence) or not isinstance(sequence.kit, ProtocolKitSpec)
            or sequence.kit.guidance_type != "c_stop" or not isinstance(sequence.kit.drill_stop, DrillStopSpec)):
        raise GuideError("Hốc cữ khoan yêu cầu c_stop và thông số drill_stop")
    return sequence.kit.drill_stop


def build_drill_stop_mesh(sequence: DrillingSequence, *, step_index: int,
                          opening_direction_lps, segments: int = 64) -> DrillStopMesh:
    """Closed C-shaped collar between the sleeve/lip and the drill shoulder.

    Closing both radial cuts gives Euler 2. A complete annulus would have
    Euler 0. The explicit opening direction fixes roll under a change of pose.
    """
    stop = _require_c_stop(sequence)
    sequence.validate()
    if type(step_index) is not int or not 1 <= step_index <= len(sequence.steps):
        raise GuideError("Sai bước khoan")
    if type(segments) is not int or segments < 3:
        raise GuideError("segments phải là số nguyên >= 3")
    step = sequence.steps[step_index - 1]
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


def _is_bool_value(value: object) -> bool:
    return isinstance(value, (bool, np.bool_)) or type(value).__name__ == "bool_"


def _strict_kinematics_real(
    value: object,
    name: str,
    *,
    allow_zero: bool = False,
    allow_negative: bool = False,
) -> float:
    """Validate a finite non-boolean real scalar; fail closed with DrillProtocolError."""
    if _is_bool_value(value) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise DrillProtocolError(f"{name}: phải là số thực hữu hạn (không chấp nhận bool/None/chuỗi)")
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DrillProtocolError(f"{name}: không thể chuyển sang số thực hữu hạn") from exc
    if not math.isfinite(v):
        raise DrillProtocolError(f"{name}: giá trị không hữu hạn (NaN/Inf)")
    if not allow_negative:
        if allow_zero and v < 0.0:
            raise DrillProtocolError(f"{name}: phải >= 0 (nhận {v})")
        if not allow_zero and v <= 0.0:
            raise DrillProtocolError(f"{name}: phải > 0 (nhận {v})")
    if v == 0.0:
        v = 0.0
    return v


def _strict_implant_id(value: Optional[object]) -> Optional[str]:
    """Validate optional implant identifier; normalize benign str subclasses to plain str."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise DrillProtocolError("implant_id phải là chuỗi không rỗng hoặc None")
    if type(value) is not str:
        base = str.__str__(value)
        cur: Any = value
        for _ in range(8):
            try:
                nxt = str(cur)
            except Exception:
                raise DrillProtocolError("implant_id chứa lớp con chuỗi không thể chuỗi hóa an toàn") from None
            if str.__str__(nxt) != base:
                raise DrillProtocolError("implant_id chứa lớp con chuỗi không nhất quán")
            if type(nxt) is str or nxt is cur:
                break
            cur = nxt
        else:
            raise DrillProtocolError("implant_id chứa lớp con chuỗi lồng quá sâu")
        plain = base
    else:
        plain = value
    if not plain.strip() or any(
        ord(ch) < 32
        or ord(ch) == 127
        or ch in ("\u200e", "\u200f", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e", "\u2066", "\u2067", "\u2068", "\u2069")
        for ch in plain
    ):
        raise DrillProtocolError("implant_id không được rỗng hoặc chứa ký tự điều khiển/điều hướng")
    return plain


def _strict_site_fdi(value: Optional[object]) -> Optional[int]:
    if value is None:
        return None
    if _is_bool_value(value) or not isinstance(value, (int, np.integer)):
        raise DrillProtocolError("site_fdi phải là số nguyên FDI hợp lệ hoặc None")
    fdi = int(value)
    if fdi not in _VALID_FDI_TEETH:
        raise DrillProtocolError(f"site_fdi không nằm trong hệ răng vĩnh viễn FDI: {fdi}")
    return fdi


def _validate_rigid_pose_lps(pose_lps: object) -> np.ndarray:
    """Validate a 4x4 finite SE(3) rigid matrix in CBCT_LPS (rejects bool/reflection/scale/shear)."""
    if isinstance(pose_lps, np.ndarray):
        if pose_lps.dtype == np.bool_ or pose_lps.dtype.kind not in "fiu":
            raise DrillProtocolError("implant_pose_lps phải là ma trận số thực 4x4")
        if pose_lps.shape != (4, 4):
            raise DrillProtocolError("implant_pose_lps phải có kích thước 4x4")
        mat = np.asarray(pose_lps, dtype=np.float64)
    else:
        if not isinstance(pose_lps, (list, tuple)) or len(pose_lps) != 4:
            raise DrillProtocolError("implant_pose_lps phải là ma trận 4x4")
        rows = []
        for r_idx, row in enumerate(pose_lps):
            if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != 4:
                raise DrillProtocolError(f"implant_pose_lps[{r_idx}] phải có đúng 4 phần tử")
            rows.append(
                [
                    _strict_kinematics_real(
                        val,
                        f"implant_pose_lps[{r_idx}][{c_idx}]",
                        allow_zero=True,
                        allow_negative=True,
                    )
                    for c_idx, val in enumerate(row)
                ]
            )
        mat = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(mat)):
        raise DrillProtocolError("implant_pose_lps chứa giá trị không hữu hạn")
    try:
        frames.assert_rigid(mat, name="implant_pose_lps")
    except frames.FrameError as exc:
        raise DrillProtocolError(f"implant_pose_lps không phải biến đổi rigid SE(3): {exc}") from exc
    if not np.allclose(mat[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9, rtol=0.0):
        raise DrillProtocolError("implant_pose_lps: hàng cuối phải là [0, 0, 0, 1]")
    return mat


def _validate_vec3_tuple(vec: object, name: str) -> Tuple[float, float, float]:
    if not isinstance(vec, tuple) or len(vec) != 3:
        raise DrillProtocolError(f"{name}: phải là bộ 3 số thực hữu hạn")
    return (
        _strict_kinematics_real(vec[0], f"{name}[0]", allow_zero=True, allow_negative=True),
        _strict_kinematics_real(vec[1], f"{name}[1]", allow_zero=True, allow_negative=True),
        _strict_kinematics_real(vec[2], f"{name}[2]", allow_zero=True, allow_negative=True),
    )


@dataclass(frozen=True)
class GuidedStackKinematics:
    """Analytical guided drill-stack kinematics & worst-case sleeve-play deviation (CBCT_LPS, mm).

    Convention: ``sleeve_offset_mm`` is the axial distance from the implant platform
    to the sleeve **TOP** (coronal) face — contrasting :attr:`SleeveSpec.offset_mm`
    in ``ivn.guide`` which measures platform-to-sleeve-**BOTTOM**
    (``sleeve_offset_mm == SleeveSpec.offset_mm + SleeveSpec.height_mm``).

    Research-only kinematics verification: never auto-approves clinical plans and
    never embeds default clinical clearance thresholds or fabricated vendor specs.
    """

    implant_length_mm: float
    sleeve_offset_mm: float
    sleeve_guide_length_mm: float
    stop_collar_mm: float
    drill_active_length_mm: float
    radial_clearance_mm: float
    required_critical_clearance_mm: float
    stack_tolerance_mm: float
    measured_critical_clearance_mm: Optional[float]
    crest_to_sleeve_bottom_mm: Optional[float]
    required_guided_depth_mm: float
    stack_delta_mm: float
    free_drilling_distance_mm: float
    max_angular_play_rad: float
    max_angular_play_deg: float
    apical_lateral_deviation_mm: float
    effective_worst_case_clearance_mm: Optional[float]
    safety_status: str
    implant_id: Optional[str] = None
    site_fdi: Optional[int] = None
    pose_verified: bool = False
    apex_lps: Optional[Tuple[float, float, float]] = None
    sleeve_top_lps: Optional[Tuple[float, float, float]] = None
    sleeve_bottom_lps: Optional[Tuple[float, float, float]] = None
    apex_deviation_vector_lps: Optional[Tuple[float, float, float]] = None
    status: str = "ESTIMATED"
    review_status: str = "draft_ai"
    requires_doctor_confirmation: bool = True

    def __post_init__(self) -> None:
        GuidedStackKinematics.validate(self)

    def validate(self) -> None:
        """Recheck all analytical kinematics invariants and draft-review flags (fail closed)."""
        if type(self) is not GuidedStackKinematics:
            raise DrillProtocolError("Không chấp nhận lớp con của GuidedStackKinematics")
        inst_dict = object.__getattribute__(self, "__dict__")
        if set(inst_dict.keys()) != _KINEMATICS_DC_FIELD_NAMES:
            raise DrillProtocolError("Phát hiện thuộc tính lạ hoặc ghi đè phương thức trên GuidedStackKinematics")
        if self.requires_doctor_confirmation is not True:
            raise DrillProtocolError("requires_doctor_confirmation bắt buộc là True")
        if type(self.review_status) is not str or self.review_status != "draft_ai":
            raise DrillProtocolError("review_status của kết quả động học phải là 'draft_ai'")
        if type(self.status) is not str or self.status != "ESTIMATED":
            raise DrillProtocolError("status của kết quả động học phải là 'ESTIMATED'")
        if type(self.safety_status) is not str or self.safety_status not in _KINEMATICS_ALLOWED_SAFETY_STATUSES:
            raise DrillProtocolError("safety_status phải thuộc {'PASS', 'FAIL', 'UNKNOWN'}")
        if type(self.pose_verified) is not bool:
            raise DrillProtocolError("pose_verified phải là bool")

        _strict_implant_id(self.implant_id)
        _strict_site_fdi(self.site_fdi)

        expected = _compute_guided_stack_kinematics_scalars(
            implant_length_mm=self.implant_length_mm,
            sleeve_offset_mm=self.sleeve_offset_mm,
            sleeve_guide_length_mm=self.sleeve_guide_length_mm,
            stop_collar_mm=self.stop_collar_mm,
            drill_active_length_mm=self.drill_active_length_mm,
            radial_clearance_mm=self.radial_clearance_mm,
            required_critical_clearance_mm=self.required_critical_clearance_mm,
            measured_critical_clearance_mm=self.measured_critical_clearance_mm,
            crest_to_sleeve_bottom_mm=self.crest_to_sleeve_bottom_mm,
            stack_tolerance_mm=self.stack_tolerance_mm,
        )
        for field_name in (
            "required_guided_depth_mm",
            "stack_delta_mm",
            "free_drilling_distance_mm",
            "max_angular_play_rad",
            "max_angular_play_deg",
            "apical_lateral_deviation_mm",
        ):
            actual = _strict_kinematics_real(
                getattr(self, field_name),
                field_name,
                allow_zero=True,
                allow_negative=(field_name == "stack_delta_mm"),
            )
            if not math.isclose(actual, expected[field_name], rel_tol=1e-12, abs_tol=1e-12):
                raise DrillProtocolError(f"Trường {field_name} không khớp giá trị động học giải tích")

        exp_eff = expected["effective_worst_case_clearance_mm"]
        if exp_eff is None:
            if self.effective_worst_case_clearance_mm is not None:
                raise DrillProtocolError("effective_worst_case_clearance_mm phải là None khi chưa đo khoảng cách")
        else:
            actual_eff = _strict_kinematics_real(
                self.effective_worst_case_clearance_mm,
                "effective_worst_case_clearance_mm",
                allow_zero=True,
                allow_negative=True,
            )
            if not math.isclose(actual_eff, exp_eff, rel_tol=1e-12, abs_tol=1e-12):
                raise DrillProtocolError("effective_worst_case_clearance_mm không khớp giá trị tính lại")

        if self.safety_status != expected["safety_status"]:
            raise DrillProtocolError("safety_status không khớp kết quả đối chiếu biên độ an toàn")

        pose_fields = (
            self.apex_lps,
            self.sleeve_top_lps,
            self.sleeve_bottom_lps,
            self.apex_deviation_vector_lps,
        )
        if self.pose_verified:
            apex = np.asarray(_validate_vec3_tuple(self.apex_lps, "apex_lps"), dtype=np.float64)
            s_top = np.asarray(_validate_vec3_tuple(self.sleeve_top_lps, "sleeve_top_lps"), dtype=np.float64)
            s_bot = np.asarray(_validate_vec3_tuple(self.sleeve_bottom_lps, "sleeve_bottom_lps"), dtype=np.float64)
            dev_v = np.asarray(
                _validate_vec3_tuple(self.apex_deviation_vector_lps, "apex_deviation_vector_lps"),
                dtype=np.float64,
            )
            dev_norm = float(np.linalg.norm(dev_v))
            if not math.isclose(dev_norm, self.apical_lateral_deviation_mm, rel_tol=1e-9, abs_tol=_KINEMATICS_VEC_TOL_MM):
                raise DrillProtocolError("Độ dài apex_deviation_vector_lps không khớp apical_lateral_deviation_mm")
            free_dist = float(np.linalg.norm(apex - s_bot))
            if not math.isclose(free_dist, self.free_drilling_distance_mm, rel_tol=1e-9, abs_tol=_KINEMATICS_VEC_TOL_MM):
                raise DrillProtocolError("Khoảng cách apex_lps - sleeve_bottom_lps không khớp free_drilling_distance_mm")
            guide_len = float(np.linalg.norm(s_top - s_bot))
            if not math.isfinite(guide_len) or guide_len <= 0.0:
                raise DrillProtocolError("Khoảng cách sleeve_top_lps - sleeve_bottom_lps không hợp lệ")
            if not math.isclose(guide_len, self.sleeve_guide_length_mm, rel_tol=1e-9, abs_tol=_KINEMATICS_VEC_TOL_MM):
                raise DrillProtocolError("Khoảng cách sleeve_top_lps - sleeve_bottom_lps không khớp sleeve_guide_length_mm")
            axis_unit = (s_bot - s_top) / guide_len
            axis_unit_norm = float(np.linalg.norm(axis_unit))
            if not math.isfinite(axis_unit_norm) or abs(axis_unit_norm - 1.0) > _KINEMATICS_VEC_TOL_MM:
                raise DrillProtocolError("Vector trục đơn vị ống dẫn không chuẩn hóa hợp lệ")
            if abs(float(np.dot(dev_v, axis_unit))) > _KINEMATICS_VEC_TOL_MM * max(1.0, self.apical_lateral_deviation_mm):
                raise DrillProtocolError("apex_deviation_vector_lps phải vuông góc trục implant")
            collinear_err = float(np.linalg.norm((apex - s_bot) - self.free_drilling_distance_mm * axis_unit))
            collinear_tol = max(_KINEMATICS_VEC_TOL_MM, 1e-9 * max(1.0, self.free_drilling_distance_mm))
            if not math.isfinite(collinear_err) or collinear_err > collinear_tol:
                raise DrillProtocolError("Vector apex_lps - sleeve_bottom_lps không thẳng hàng cùng chiều trục implant")
        elif any(v is not None for v in pose_fields):
            raise DrillProtocolError("Vector pose LPS chỉ hợp lệ khi pose_verified=True")


_KINEMATICS_DC_FIELD_NAMES = frozenset(f.name for f in fields(GuidedStackKinematics))


def _compute_guided_stack_kinematics_scalars(
    *,
    implant_length_mm: float,
    sleeve_offset_mm: float,
    sleeve_guide_length_mm: float,
    stop_collar_mm: float,
    drill_active_length_mm: float,
    radial_clearance_mm: float,
    required_critical_clearance_mm: float,
    measured_critical_clearance_mm: Optional[float],
    crest_to_sleeve_bottom_mm: Optional[float],
    stack_tolerance_mm: float,
) -> dict:
    imp_len = _strict_kinematics_real(implant_length_mm, "implant_length_mm")
    s_off = _strict_kinematics_real(sleeve_offset_mm, "sleeve_offset_mm")
    s_guide = _strict_kinematics_real(sleeve_guide_length_mm, "sleeve_guide_length_mm")
    collar = _strict_kinematics_real(stop_collar_mm, "stop_collar_mm", allow_zero=True)
    drill_len = _strict_kinematics_real(drill_active_length_mm, "drill_active_length_mm")
    rad_clear = _strict_kinematics_real(radial_clearance_mm, "radial_clearance_mm", allow_zero=True)
    req_clear = _strict_kinematics_real(
        required_critical_clearance_mm, "required_critical_clearance_mm", allow_zero=True
    )
    stack_tol = _strict_kinematics_real(stack_tolerance_mm, "stack_tolerance_mm")

    meas_clear: Optional[float] = None
    if measured_critical_clearance_mm is not None:
        meas_clear = _strict_kinematics_real(
            measured_critical_clearance_mm,
            "measured_critical_clearance_mm",
            allow_zero=True,
            allow_negative=True,
        )

    crest_gap: Optional[float] = None
    if crest_to_sleeve_bottom_mm is not None:
        crest_gap = _strict_kinematics_real(
            crest_to_sleeve_bottom_mm,
            "crest_to_sleeve_bottom_mm",
            allow_zero=True,
            allow_negative=True,
        )
        if crest_gap < 0.0:
            raise DrillProtocolError(
                "Va chạm giữa đáy ống dẫn (sleeve) và mào xương sống hàm (crest_to_sleeve_bottom_mm < 0)"
            )

    s_off_f = _dec_frac(s_off)
    s_guide_f = _dec_frac(s_guide)
    if s_guide_f > s_off_f:
        raise DrillProtocolError(
            "Chiều dài dẫn hướng ống (sleeve_guide_length_mm) vượt quá sleeve_offset_mm (va chạm qua bệ implant)"
        )

    imp_len_f = _dec_frac(imp_len)
    collar_f = _dec_frac(collar)
    drill_len_f = _dec_frac(drill_len)
    stack_tol_f = _dec_frac(stack_tol)

    req_depth_f = imp_len_f + s_off_f + collar_f
    stack_delta_f = drill_len_f - req_depth_f
    free_dist_f = s_off_f - s_guide_f + imp_len_f

    try:
        req_depth = float(req_depth_f)
        stack_delta = float(stack_delta_f)
        free_dist = float(free_dist_f)
    except OverflowError as exc:
        raise DrillProtocolError("Độ sâu khoan có hướng dẫn vượt phạm vi số thực hữu hạn") from exc

    if not (math.isfinite(req_depth) and math.isfinite(stack_delta) and math.isfinite(free_dist)):
        raise DrillProtocolError("Kết quả độ sâu ngăn khoan không hữu hạn")

    if drill_len_f < req_depth_f - stack_tol_f:
        raise DrillProtocolError(
            "Mũi khoan ngắn hơn độ sâu yêu cầu vượt quá dung sai (under-drilling / unreachable depth)"
        )
    if abs(stack_delta_f) > stack_tol_f:
        raise DrillProtocolError(
            "Sai lệch chiều dài ngăn khoan vượt quá stack_tolerance_mm"
        )

    ratio = (2.0 * rad_clear) / s_guide
    if not math.isfinite(ratio):
        raise DrillProtocolError("Tỉ số rơ đường kính trên chiều dài dẫn hướng không hữu hạn")
    max_play_rad = math.atan(ratio)
    max_play_deg = math.degrees(max_play_rad)
    # Exact algebraic identity tan(atan(ratio)) == ratio avoids atan saturation at large ratios and trig drift.
    apical_dev = rad_clear + free_dist * ratio
    if not (math.isfinite(max_play_rad) and math.isfinite(max_play_deg) and math.isfinite(apical_dev)):
        raise DrillProtocolError("Góc rơ hoặc độ lệch ngang đỉnh mũi khoan không hữu hạn")

    axial_overrun_f = stack_delta_f if stack_delta_f > 0 else Fraction(0)
    axial_overrun = float(axial_overrun_f)
    if meas_clear is None:
        eff_clear: Optional[float] = None
        safety_status = "UNKNOWN"
    else:
        if (
            abs(meas_clear) <= 1e15
            and abs(apical_dev) <= 1e15
            and abs(axial_overrun) <= 1e15
            and abs(rad_clear) <= 1e15
            and abs(free_dist) <= 1e15
            and s_guide >= 1e-12
        ):
            rad_clear_f = _dec_frac(rad_clear)
            apical_dev_f = rad_clear_f + free_dist_f * (2 * rad_clear_f / s_guide_f)
            eff_clear_f = _dec_frac(meas_clear) - apical_dev_f - axial_overrun_f
            eff_clear = float(eff_clear_f)
            if not math.isfinite(eff_clear):
                raise DrillProtocolError("Khoảng cách an toàn hiệu dụng xấu nhất không hữu hạn")
            safety_status = "PASS" if eff_clear_f >= _dec_frac(req_clear) else "FAIL"
        else:
            eff_clear = meas_clear - apical_dev - axial_overrun
            if not math.isfinite(eff_clear):
                raise DrillProtocolError("Khoảng cách an toàn hiệu dụng xấu nhất không hữu hạn")
            safety_status = "PASS" if eff_clear >= req_clear else "FAIL"

    return {
        "implant_length_mm": imp_len,
        "sleeve_offset_mm": s_off,
        "sleeve_guide_length_mm": s_guide,
        "stop_collar_mm": collar,
        "drill_active_length_mm": drill_len,
        "radial_clearance_mm": rad_clear,
        "required_critical_clearance_mm": req_clear,
        "stack_tolerance_mm": stack_tol,
        "measured_critical_clearance_mm": meas_clear,
        "crest_to_sleeve_bottom_mm": crest_gap,
        "required_guided_depth_mm": req_depth,
        "stack_delta_mm": 0.0 if stack_delta == 0.0 else stack_delta,
        "free_drilling_distance_mm": free_dist,
        "max_angular_play_rad": 0.0 if max_play_rad == 0.0 else max_play_rad,
        "max_angular_play_deg": 0.0 if max_play_deg == 0.0 else max_play_deg,
        "apical_lateral_deviation_mm": 0.0 if apical_dev == 0.0 else apical_dev,
        "effective_worst_case_clearance_mm": eff_clear,
        "safety_status": safety_status,
    }


def verify_guided_stack_kinematics(
    *,
    implant_length_mm: float,
    sleeve_offset_mm: float,
    sleeve_guide_length_mm: float,
    stop_collar_mm: float,
    drill_active_length_mm: float,
    radial_clearance_mm: float,
    required_critical_clearance_mm: float,
    stack_tolerance_mm: float,
    measured_critical_clearance_mm: Optional[float] = None,
    crest_to_sleeve_bottom_mm: Optional[float] = None,
    implant_pose_lps: Optional[Any] = None,
    implant_id: Optional[str] = None,
    site_fdi: Optional[int] = None,
) -> GuidedStackKinematics:
    """Verify guided drill-stack depth kinematics, sleeve-play angular tilt, and worst-case apical deviation.

    Geometry convention (CBCT_LPS, mm):
    - ``sleeve_offset_mm`` is the axial distance from the implant platform to the
      sleeve **TOP** (coronal) face — the opposite convention from
      :attr:`ivn.guide.SleeveSpec.offset_mm`, which is platform-to-sleeve-**BOTTOM**
      (so ``sleeve_offset_mm == sleeve.offset_mm + sleeve.height_mm``).
    - ``sleeve_guide_length_mm`` is the sleeve cylinder guiding height (must satisfy
      ``0 < sleeve_guide_length_mm <= sleeve_offset_mm`` so the sleeve bottom does not
      penetrate past the implant platform).
    - ``required_guided_depth_mm = implant_length_mm + sleeve_offset_mm + stop_collar_mm``.
    - ``free_drilling_distance_mm = (sleeve_offset_mm - sleeve_guide_length_mm) + implant_length_mm``.
    - ``apical_lateral_deviation_mm = radial_clearance_mm + free_drilling_distance_mm * ((2 * radial_clearance_mm) / sleeve_guide_length_mm)``.

    All mechanical and clinical margin dimensions are mandatory (zero hardcoded
    clinical thresholds or fabricated vendor catalog numbers). Fails closed with
    :class:`DrillProtocolError` on invalid dimensions, under-/over-drilling beyond
    ``stack_tolerance_mm``, sleeve-platform or sleeve-crest collisions, or
    non-rigid/reflection ``implant_pose_lps``.
    """
    clean_id = _strict_implant_id(implant_id)
    clean_fdi = _strict_site_fdi(site_fdi)
    scalars = _compute_guided_stack_kinematics_scalars(
        implant_length_mm=implant_length_mm,
        sleeve_offset_mm=sleeve_offset_mm,
        sleeve_guide_length_mm=sleeve_guide_length_mm,
        stop_collar_mm=stop_collar_mm,
        drill_active_length_mm=drill_active_length_mm,
        radial_clearance_mm=radial_clearance_mm,
        required_critical_clearance_mm=required_critical_clearance_mm,
        measured_critical_clearance_mm=measured_critical_clearance_mm,
        crest_to_sleeve_bottom_mm=crest_to_sleeve_bottom_mm,
        stack_tolerance_mm=stack_tolerance_mm,
    )

    pose_verified = False
    apex_lps: Optional[Tuple[float, float, float]] = None
    sleeve_top_lps: Optional[Tuple[float, float, float]] = None
    sleeve_bottom_lps: Optional[Tuple[float, float, float]] = None
    apex_dev_vec_lps: Optional[Tuple[float, float, float]] = None

    if implant_pose_lps is not None:
        mat = _validate_rigid_pose_lps(implant_pose_lps)
        origin = mat[:3, 3]
        rot = mat[:3, :3]
        e_z = rot[:, 2]
        z_norm = float(np.linalg.norm(e_z))
        if not math.isfinite(z_norm) or z_norm <= 0.0:
            raise DrillProtocolError("Trục Z của implant_pose_lps suy biến")
        e_z = e_z / z_norm
        e_x = rot[:, 0] - float(np.dot(rot[:, 0], e_z)) * e_z
        x_norm = float(np.linalg.norm(e_x))
        if not math.isfinite(x_norm) or x_norm <= 0.0:
            raise DrillProtocolError("Trục X của implant_pose_lps suy biến")
        e_x = e_x / x_norm

        imp_len = scalars["implant_length_mm"]
        s_off = scalars["sleeve_offset_mm"]
        s_bot_off = s_off - scalars["sleeve_guide_length_mm"]
        apical_dev = scalars["apical_lateral_deviation_mm"]

        apex_arr = origin + imp_len * e_z
        top_arr = origin - s_off * e_z
        bot_arr = origin - s_bot_off * e_z
        dev_arr = apical_dev * e_x
        if not all(np.all(np.isfinite(arr)) for arr in (apex_arr, top_arr, bot_arr, dev_arr)):
            raise DrillProtocolError("Tọa độ động học trong CBCT_LPS không hữu hạn")

        pose_verified = True
        apex_lps = (float(apex_arr[0]), float(apex_arr[1]), float(apex_arr[2]))
        sleeve_top_lps = (float(top_arr[0]), float(top_arr[1]), float(top_arr[2]))
        sleeve_bottom_lps = (float(bot_arr[0]), float(bot_arr[1]), float(bot_arr[2]))
        apex_dev_vec_lps = (float(dev_arr[0]), float(dev_arr[1]), float(dev_arr[2]))

    return GuidedStackKinematics(
        implant_length_mm=scalars["implant_length_mm"],
        sleeve_offset_mm=scalars["sleeve_offset_mm"],
        sleeve_guide_length_mm=scalars["sleeve_guide_length_mm"],
        stop_collar_mm=scalars["stop_collar_mm"],
        drill_active_length_mm=scalars["drill_active_length_mm"],
        radial_clearance_mm=scalars["radial_clearance_mm"],
        required_critical_clearance_mm=scalars["required_critical_clearance_mm"],
        stack_tolerance_mm=scalars["stack_tolerance_mm"],
        measured_critical_clearance_mm=scalars["measured_critical_clearance_mm"],
        crest_to_sleeve_bottom_mm=scalars["crest_to_sleeve_bottom_mm"],
        required_guided_depth_mm=scalars["required_guided_depth_mm"],
        stack_delta_mm=scalars["stack_delta_mm"],
        free_drilling_distance_mm=scalars["free_drilling_distance_mm"],
        max_angular_play_rad=scalars["max_angular_play_rad"],
        max_angular_play_deg=scalars["max_angular_play_deg"],
        apical_lateral_deviation_mm=scalars["apical_lateral_deviation_mm"],
        effective_worst_case_clearance_mm=scalars["effective_worst_case_clearance_mm"],
        safety_status=scalars["safety_status"],
        implant_id=clean_id,
        site_fdi=clean_fdi,
        pose_verified=pose_verified,
        apex_lps=apex_lps,
        sleeve_top_lps=sleeve_top_lps,
        sleeve_bottom_lps=sleeve_bottom_lps,
        apex_deviation_vector_lps=apex_dev_vec_lps,
        status="ESTIMATED",
        review_status="draft_ai",
        requires_doctor_confirmation=True,
    )
