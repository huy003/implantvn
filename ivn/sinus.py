"""Maxillary sinus ROI segmentation and Residual Bone Height (RBH) measurement.

Core geometric and clinical-safety invariants:
1. **Coordinate frame:** All points, axes, and bounding boxes are strictly in
   ``CBCT_LPS`` (mm). Never flip coordinate signs here (LPS <-> RAS belongs
   exclusively in ``ivn.frames``).
2. **RBH MUST be measured from the BONE mask (NOT the air cavity boundary):**
   Thickened Schneiderian mucosa has soft-tissue gray values between air and
   bone. Measuring crestal bone to the air cavity boundary would include mucosal
   thickness in the bone height and dangerously OVERESTIMATE residual bone.
   ``residual_bone_height`` traces along ``axis_lps`` from ``site_lps``
   through ``bone_mask`` from the crestal bone surface to the bony sinus floor
   cortical surface facing ``sinus_floor_or_cavity_mask``.
3. **Grid & affine integrity:** Both masks are validated via ``ivn.geom.grid``
   (``LabelMap``, ``validate_voxel_affine``, ``assert_affine_matches``) so they
   must match ``vol.data.shape``, ``dtype == bool``, and ``vol.affine``.
   Bare ``np.ndarray`` masks without an explicit affine (``bone_affine`` /
   ``sinus_affine``) are refused fail-closed with ``SinusError`` (matching
   ``A4-02`` / ``ivn/geom/geometry.py``). Any ``GeometryError`` is wrapped into
   ``SinusError``.
4. **No hardcoded clinical thresholds or error budgets:** ``bone_threshold``,
   ``air_threshold``, and ``error_budget_mm`` are mandatory caller-supplied
   parameters sourced from clinician-approved config (CBCT gray values are not
   calibrated HU).
5. **Fail closed:** Raise ``SinusError`` on ROI completely or partially outside
   FOV, empty masks, grid/affine mismatch, non-unit axis, missing/invalid
   thresholds, or unmeasurable rays (e.g. bone wall without sinus, reversed
   axis away from sinus). Never return ``0.0`` or a false-safe result.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import math
from typing import Any

import numpy as np
from scipy import ndimage

from ivn.bone_audit import SinusFovAudit, audit_sinus_fov
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import _trace_axial_bone_height
from ivn.geom.grid import (
    GeometryError,
    LabelMap,
    assert_affine_matches,
    validate_voxel_affine,
)

__all__ = [
    "ResidualBoneHeightResult",
    "SinusError",
    "SinusLiftDomeResult",
    "SinusReadinessMetrics",
    "SinusSegmentationResult",
    "directional_voxel_half_extent_mm",
    "implant_sinus_first_floor_protrusion_upper_bound_mm",
    "implant_sinus_protrusion_mm",
    "implant_sinus_protrusion_upper_bound_mm",
    "residual_bone_height",
    "segment_sinus_roi",
    "sinus_lift_dome",
    "sinus_readiness_metrics",
]

_FOV_INDEX_EPS = 1e-6
_ROI_LPS_EPS = 1e-9
_AXIS_UNIT_TOL = 1e-3
_PROTRUSION_AXIS_ALIGN_MIN_DOT = 0.999
_PROTRUSION_MAX_LATERAL_OFFSET_MM = 1e-3
_CELL_TOUCH_EPS_MM = 1e-9
_VOLUME_ROUND_EPS = 1e-9
_MIN_NOISE_FILTER_VOXELS = 8
_MIN_NOISE_FILTER_VOLUME_MM3 = 0.25
_DEFAULT_CBCT_AIR_UPPER_HU = -400.0
_MIN_CBCT_BONE_MEDIAN_HU = 50.0
_FOV_TILE_SIZE = 64
_FOV_FACE_BITS: tuple[tuple[int, str], ...] = (
    (1, "k_min"),
    (2, "k_max"),
    (4, "j_min"),
    (8, "j_max"),
    (16, "i_min"),
    (32, "i_max"),
)
_ALL_FOV_FACES: tuple[str, ...] = tuple(name for _, name in _FOV_FACE_BITS)
_TILE_FACE_SPECS: tuple[tuple[int, int, int, tuple[int, int, int], tuple[Any, Any, Any]], ...] = (
    (0, 0, 1, (-1, 0, 0), (0, slice(None), slice(None))),
    (0, 1, 2, (1, 0, 0), (-1, slice(None), slice(None))),
    (1, 0, 4, (0, -1, 0), (slice(None), 0, slice(None))),
    (1, 1, 8, (0, 1, 0), (slice(None), -1, slice(None))),
    (2, 0, 16, (0, 0, -1), (slice(None), slice(None), 0)),
    (2, 1, 32, (0, 0, 1), (slice(None), slice(None), -1)),
)
_TILE_FACE_SLICES: tuple[tuple[tuple[Any, Any, Any], tuple[Any, Any, Any]], ...] = (
    ((0, slice(None), slice(None)), (-1, slice(None), slice(None))),
    ((slice(None), 0, slice(None)), (slice(None), -1, slice(None))),
    ((slice(None), slice(None), 0), (slice(None), slice(None), -1)),
)


RBH_STATUS_CERTIFIED = "CERTIFIED"
RBH_STATUS_UNKNOWN = "UNKNOWN"
RBH_STATUS_UNMEASURED = "UNMEASURED"
_ALLOWED_DOME_RBH_STATUSES = (RBH_STATUS_CERTIFIED, RBH_STATUS_UNKNOWN)
_ALLOWED_READINESS_RBH_STATUSES = (
    RBH_STATUS_CERTIFIED,
    RBH_STATUS_UNKNOWN,
    RBH_STATUS_UNMEASURED,
)
RBH_UNKNOWN_REASON = "chưa chứng nhận (ô hỗn hợp), cần bác sĩ đo tay xác nhận"


class SinusError(Exception):
    """Raised when sinus segmentation or RBH measurement cannot proceed safely (fail closed)."""


@dataclass(frozen=True)
class SinusSegmentationResult:
    """Output of semi-automatic maxillary sinus ROI segmentation on a ``Volume`` grid.

    Attributes:
        bone_mask: Boolean ``[k, j, i]`` mask matching ``vol.data.shape`` for bone
            inside ``roi_lps`` (zero outside ``roi_lps``, disjoint from ``air_mask``).
        air_mask: Boolean ``[k, j, i]`` mask matching ``vol.data.shape`` for the
            air-filled maxillary sinus lumen inside ``roi_lps``. Thickened mucosa
            with intermediate soft-tissue intensities and background outside the
            sinus cavity MUST NOT be included in ``air_mask`` or ``bone_mask``.
        affine: ``4x4`` float64 voxel->LPS affine matrix matching ``vol.affine``.
        roi_lps: Axis-aligned LPS bounding box ``((xmin, ymin, zmin), (xmax, ymax, zmax))``
            in mm used to restrict segmentation.
        bone_threshold: Caller-supplied threshold used to separate bone.
        air_threshold: Caller-supplied threshold used to separate sinus air.
        method: Identifier of segmentation method (e.g. ``"roi_region_growing"``).
        provenance: Metadata dictionary (slice/ROI voxel bounds, review status, notes).
    """

    bone_mask: np.ndarray
    air_mask: np.ndarray
    affine: np.ndarray
    roi_lps: tuple[tuple[float, float, float], tuple[float, float, float]]
    bone_threshold: float
    air_threshold: float
    method: str
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResidualBoneHeightResult:
    """Residual Bone Height (RBH) beneath the maxillary sinus floor in ``CBCT_LPS`` mm.

    Attributes:
        rbh_mm: Measured bone height along ``axis_lps`` from the alveolar crestal
            bone surface to the bony sinus floor cortical surface of ``bone_mask``.
        rbh_after_budget_mm: Display estimate less the error budget and optional inward p95.
        error_budget_mm: Caller-supplied mandatory safety/error budget (mm).
        discretization_mm: Voxel discretization uncertainty (mm, positive).
        crest_point_lps: Measured crestal bone entry point in ``CBCT_LPS`` (mm).
        sinus_floor_point_lps: Measured bony sinus floor exit point in ``CBCT_LPS`` (mm).
        site_lps: Input implant/measurement site reference in ``CBCT_LPS`` (mm).
        axis_lps: Unit measurement axis in ``CBCT_LPS`` pointing from crest toward sinus.
        definition: Human-readable definition of the geometric measurement.
        provenance: Metadata dictionary (e.g. sampling step, mask source).
        rbh_lower_bound_mm: PROVEN lower bound on the true crest-to-floor bone length
            along ``axis_lps`` (K11). ``rbh_mm`` is a DISPLAY estimate that can exceed the true
            height by up to ~one voxel step along the ray; use this field for decisions.
            Assumption: cell-regular bone (a voxel cell whose 8 corner centres are all in
            ``bone_mask`` lies entirely in true bone). ``None`` = not certifiable.
        rbh_lower_bound_after_budget_mm: Lower bound less budget and inward p95 (may be
            negative); ``None`` iff ``rbh_lower_bound_mm`` is ``None``.
        sinus_floor_lower_bound_point_lps: Ray point such that true bone reaches AT LEAST
            this far along the MEASUREMENT RAY only. Do NOT project it onto another axis /
            offset platform (sloping floor): use ``implant_sinus_protrusion_upper_bound_mm``.
        WARNING (assumption G, K11R F3): bounds assume bone has no cavity/hole thinner than
        one voxel cell hidden between 8 bone centres; mask cannot show such features.
    """

    rbh_mm: float
    rbh_after_budget_mm: float
    error_budget_mm: float
    discretization_mm: float
    crest_point_lps: tuple[float, float, float]
    sinus_floor_point_lps: tuple[float, float, float]
    site_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]
    definition: str = (
        "residual bone height from crestal bone surface to bony sinus floor "
        "surface along axis_lps via bone_mask (CBCT_LPS mm)"
    )
    provenance: dict[str, Any] = field(default_factory=dict)
    # K11 (conservative bound, see docs/knowledge/K11.md). ``None`` = no bone interval along
    # the ray could be CERTIFIED (bone thinner than one voxel cell, or hand-built result);
    # consumers MUST then fail closed (never read None as 0 or fall back to ``rbh_mm``
    # for a safety decision).
    rbh_lower_bound_mm: float | None = None
    rbh_lower_bound_after_budget_mm: float | None = None
    sinus_floor_lower_bound_point_lps: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class SinusReadinessMetrics:
    """Pure-numeric + fixed-enum zero-PHI readiness diagnostics for L6 real-sinus evaluation."""

    voxel_volume_mm3: float
    voxel_spacing_mm: tuple[float, float, float]
    anisotropy_ratio: float
    bone_voxel_count: int
    bone_volume_mm3: float
    sinus_voxel_count: int
    sinus_volume_mm3: float
    truncated_sinus: bool
    truncated_bone: bool
    fov_truncated_face_count: int
    rbh_status: str
    rbh_lower_bound_mm: float | None = None
    rbh_display_mm: float | None = None
    rbh_discretization_mm: float | None = None
    sinus_gap_mm: float | None = None
    dome_analytic_volume_mm3: float | None = None
    dome_planned_volume_mm3: float | None = None
    dome_discretization_uncertainty_mm3: float | None = None
    dome_volume_rel_diff: float | None = None
    ridge_graft_volume_mm3: float | None = None
    l6_quant_ready: bool = False
    blocker_code: str = "SINUS_UNMEASURED"
    schema_version: int = 1
    frame: str = "CBCT_LPS"
    status: str = "ESTIMATED"
    requires_doctor_confirmation: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "frame": str(self.frame),
            "status": str(self.status),
            "requires_doctor_confirmation": bool(self.requires_doctor_confirmation),
            "voxel_volume_mm3": float(self.voxel_volume_mm3),
            "voxel_spacing_mm": tuple(float(v) for v in self.voxel_spacing_mm),
            "anisotropy_ratio": float(self.anisotropy_ratio),
            "bone_voxel_count": int(self.bone_voxel_count),
            "bone_volume_mm3": float(self.bone_volume_mm3),
            "sinus_voxel_count": int(self.sinus_voxel_count),
            "sinus_volume_mm3": float(self.sinus_volume_mm3),
            "truncated_sinus": bool(self.truncated_sinus),
            "truncated_bone": bool(self.truncated_bone),
            "fov_truncated_face_count": int(self.fov_truncated_face_count),
            "rbh_status": str(self.rbh_status),
            "rbh_lower_bound_mm": (
                None if self.rbh_lower_bound_mm is None else float(self.rbh_lower_bound_mm)
            ),
            "rbh_display_mm": (
                None if self.rbh_display_mm is None else float(self.rbh_display_mm)
            ),
            "rbh_discretization_mm": (
                None if self.rbh_discretization_mm is None else float(self.rbh_discretization_mm)
            ),
            "sinus_gap_mm": None if self.sinus_gap_mm is None else float(self.sinus_gap_mm),
            "dome_analytic_volume_mm3": (
                None
                if self.dome_analytic_volume_mm3 is None
                else float(self.dome_analytic_volume_mm3)
            ),
            "dome_planned_volume_mm3": (
                None
                if self.dome_planned_volume_mm3 is None
                else float(self.dome_planned_volume_mm3)
            ),
            "dome_discretization_uncertainty_mm3": (
                None
                if self.dome_discretization_uncertainty_mm3 is None
                else float(self.dome_discretization_uncertainty_mm3)
            ),
            "dome_volume_rel_diff": (
                None if self.dome_volume_rel_diff is None else float(self.dome_volume_rel_diff)
            ),
            "ridge_graft_volume_mm3": (
                None if self.ridge_graft_volume_mm3 is None else float(self.ridge_graft_volume_mm3)
            ),
            "l6_quant_ready": bool(self.l6_quant_ready),
            "blocker_code": str(self.blocker_code),
        }


@dataclass(frozen=True)
class SinusLiftDomeResult:
    """SE(3)-invariant paraboloid maxillary sinus floor elevation dome above certified bone."""

    analytic_volume_mm3: float
    planned_volume_mm3: float
    planned_volume_cm3: float
    discretization_uncertainty_mm3: float
    elevation_height_mm: float
    lift_radius_mm: float
    error_budget_mm: float
    approach: str
    rbh_lower_bound_mm: float | None
    rbh_after_budget_mm: float | None
    rbh_display_mm: float
    rbh_status: str
    graft_mask: Any
    not_a_biological_prediction: bool = True
    status: str = "ESTIMATED"
    requires_doctor_confirmation: bool = True
    frame: str = "CBCT_LPS"
    provenance: dict[str, Any] = field(default_factory=dict)


# --- Internal validation & low-memory geometry helpers ---------------------


def _validate_finite_float(value: object, name: str) -> float:
    """Validate a finite, non-boolean real scalar and return it as ``float``."""
    if isinstance(value, (bool, np.bool_)):
        raise SinusError(f"{name}: boolean value is not allowed")
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            out = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise SinusError(f"{name}: numeric value overflowed or is invalid") from exc
    else:
        raise SinusError(f"{name}: expected finite real number, got {type(value).__name__}")
    if not math.isfinite(out):
        raise SinusError(f"{name}: value must be finite, got {value!r}")
    return out


def _validate_vec3(value: object, name: str) -> tuple[float, float, float]:
    """Validate a 3-element vector of finite non-boolean real numbers."""
    if value is None or isinstance(value, (str, bytes)):
        raise SinusError(f"{name}: expected 3-element coordinate/vector, got {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or np.iscomplexobj(value):
            raise SinusError(f"{name}: boolean or complex array is not allowed")
        if value.shape != (3,):
            raise SinusError(f"{name}: expected shape (3,), got {value.shape}")
        raw = value.tolist()
        items = (raw[0], raw[1], raw[2])
    else:
        try:
            seq = list(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise SinusError(
                f"{name}: expected 3-element sequence, got {type(value).__name__}"
            ) from exc
        if len(seq) != 3:
            raise SinusError(f"{name}: expected 3 elements, got {len(seq)}")
        items = (seq[0], seq[1], seq[2])

    return (
        _validate_finite_float(items[0], f"{name}[0]"),
        _validate_finite_float(items[1], f"{name}[1]"),
        _validate_finite_float(items[2], f"{name}[2]"),
    )


def _validate_unit_vector(
    value: object,
    name: str,
    *,
    tol: float = _AXIS_UNIT_TOL,
) -> tuple[tuple[float, float, float], np.ndarray]:
    """Validate a unit 3D vector in ``CBCT_LPS`` and return ``(tuple_vec, unit_ndarray)``."""
    vec_tuple = _validate_vec3(value, name)
    vec = np.array(vec_tuple, dtype=np.float64)
    nrm = float(np.linalg.norm(vec))
    if not math.isfinite(nrm) or abs(nrm - 1.0) > tol:
        raise SinusError(
            f"{name} must be a unit vector (|norm - 1| <= {tol}), got norm={nrm:.6g}"
        )
    return vec_tuple, vec / nrm


def directional_voxel_half_extent_mm(
    affine: np.ndarray,
    axis_lps: tuple[float, float, float] | np.ndarray,
) -> float:
    """Exact projected half-width ``0.5 * ||A^T u||_1`` of a voxel cell zonotope onto unit ``axis_lps``."""
    try:
        aff = validate_voxel_affine(affine, name="affine")
    except GeometryError as exc:
        raise SinusError(str(exc)) from exc
    _, axis_unit = _validate_unit_vector(axis_lps, "axis_lps")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return float(0.5 * np.sum(np.abs(aff[:3, :3].T @ axis_unit)))


def _check_finite_under_mask(vol_data: np.ndarray, mask: np.ndarray, name: str) -> None:
    """Low-memory slice-by-slice check rejecting NaN/Inf intensities under ``mask``."""
    if not np.issubdtype(vol_data.dtype, np.floating):
        return
    for k in range(vol_data.shape[0]):
        mk = mask[k]
        if bool(mk.any()):
            if not bool(np.all(np.isfinite(vol_data[k][mk]))):
                raise SinusError(
                    f"vol.data contains non-finite (NaN/Inf) intensities inside {name} — fail closed"
                )


def _compose_readiness_metrics(
    aff: np.ndarray,
    *,
    bone_voxel_count: int,
    sinus_voxel_count: int,
    truncated_sinus: bool,
    truncated_bone: bool,
    fov_truncated_face_count: int,
    rbh_status: str = "UNMEASURED",
    rbh_lower_bound_mm: float | None = None,
    rbh_display_mm: float | None = None,
    rbh_discretization_mm: float | None = None,
    sinus_gap_mm: float | None = None,
    dome_analytic_volume_mm3: float | None = None,
    dome_planned_volume_mm3: float | None = None,
    dome_discretization_uncertainty_mm3: float | None = None,
    ridge_graft_volume_mm3: float | None = None,
    sinus_absent: bool = False,
) -> SinusReadinessMetrics:
    if (
        type(rbh_status) is not str
        or rbh_status not in _ALLOWED_READINESS_RBH_STATUSES
    ):
        raise SinusError("rbh_status: invalid readiness enum value — fail closed")
    if rbh_lower_bound_mm is not None:
        rbh_lower_bound_mm = _validate_finite_float(rbh_lower_bound_mm, "rbh_lower_bound_mm")
        if rbh_lower_bound_mm < 0.0:
            raise SinusError("rbh_lower_bound_mm must be >= 0 — fail closed")
    if rbh_display_mm is not None:
        rbh_display_mm = _validate_finite_float(rbh_display_mm, "rbh_display_mm")
        if rbh_display_mm < 0.0:
            raise SinusError("rbh_display_mm must be >= 0 — fail closed")
    if (
        rbh_lower_bound_mm is not None
        and rbh_display_mm is not None
        and rbh_lower_bound_mm > rbh_display_mm + 1e-9
    ):
        raise SinusError("rbh_lower_bound_mm cannot exceed rbh_display_mm — fail closed")
    if rbh_discretization_mm is not None:
        rbh_discretization_mm = _validate_finite_float(
            rbh_discretization_mm, "rbh_discretization_mm"
        )
    if sinus_gap_mm is not None:
        sinus_gap_mm = _validate_finite_float(sinus_gap_mm, "sinus_gap_mm")
    if dome_analytic_volume_mm3 is not None:
        dome_analytic_volume_mm3 = _validate_finite_float(
            dome_analytic_volume_mm3, "dome_analytic_volume_mm3"
        )
    if dome_planned_volume_mm3 is not None:
        dome_planned_volume_mm3 = _validate_finite_float(
            dome_planned_volume_mm3, "dome_planned_volume_mm3"
        )
    if dome_discretization_uncertainty_mm3 is not None:
        dome_discretization_uncertainty_mm3 = _validate_finite_float(
            dome_discretization_uncertainty_mm3, "dome_discretization_uncertainty_mm3"
        )
    if ridge_graft_volume_mm3 is not None:
        ridge_graft_volume_mm3 = _validate_finite_float(
            ridge_graft_volume_mm3, "ridge_graft_volume_mm3"
        )
    col_norms = tuple(float(np.linalg.norm(aff[:3, k])) for k in range(3))
    vox_vol = abs(float(np.linalg.det(aff[:3, :3])))
    min_sp = min(col_norms)
    max_sp = max(col_norms)
    aniso = float(max_sp / min_sp) if min_sp > 0.0 else float("inf")
    dome_rel: float | None = None
    if (
        dome_analytic_volume_mm3 is not None
        and dome_planned_volume_mm3 is not None
        and dome_analytic_volume_mm3 > 0.0
    ):
        dome_rel = float(
            abs(dome_planned_volume_mm3 - dome_analytic_volume_mm3) / dome_analytic_volume_mm3
        )
    if sinus_absent or sinus_voxel_count <= 0:
        ready = False
        blocker = "SINUS_ABSENT"
    elif truncated_sinus:
        ready = False
        blocker = "SINUS_FOV_TRUNCATED"
    elif rbh_status == "UNMEASURED":
        ready = False
        blocker = "SINUS_UNMEASURED"
    elif rbh_status != RBH_STATUS_CERTIFIED or rbh_lower_bound_mm is None:
        ready = False
        blocker = "RBH_UNCERTIFIED"
    else:
        ready = bone_voxel_count > 0 and sinus_voxel_count > 0
        blocker = "NONE" if ready else "SINUS_ABSENT"
    return SinusReadinessMetrics(
        voxel_volume_mm3=vox_vol,
        voxel_spacing_mm=col_norms,
        anisotropy_ratio=aniso,
        bone_voxel_count=int(bone_voxel_count),
        bone_volume_mm3=float(bone_voxel_count) * vox_vol,
        sinus_voxel_count=int(sinus_voxel_count),
        sinus_volume_mm3=float(sinus_voxel_count) * vox_vol,
        truncated_sinus=bool(truncated_sinus),
        truncated_bone=bool(truncated_bone),
        fov_truncated_face_count=int(fov_truncated_face_count),
        rbh_status=rbh_status,
        rbh_lower_bound_mm=rbh_lower_bound_mm,
        rbh_display_mm=rbh_display_mm,
        rbh_discretization_mm=rbh_discretization_mm,
        sinus_gap_mm=sinus_gap_mm,
        dome_analytic_volume_mm3=dome_analytic_volume_mm3,
        dome_planned_volume_mm3=dome_planned_volume_mm3,
        dome_discretization_uncertainty_mm3=dome_discretization_uncertainty_mm3,
        dome_volume_rel_diff=dome_rel,
        ridge_graft_volume_mm3=ridge_graft_volume_mm3,
        l6_quant_ready=bool(ready),
        blocker_code=blocker,
    )


def _min_noise_voxels_for_affine(aff: np.ndarray) -> int:
    """Convert minimum physical noise island volume (``mm^3``) into grid-adaptive voxel count."""
    vox_vol_mm3 = abs(float(np.linalg.det(aff[:3, :3])))
    if not math.isfinite(vox_vol_mm3) or vox_vol_mm3 <= 0.0:
        return _MIN_NOISE_FILTER_VOXELS
    return max(2, int(math.ceil((_MIN_NOISE_FILTER_VOLUME_MM3 / vox_vol_mm3) - _VOLUME_ROUND_EPS)))


def _tight_mask_bounds_kji(
    mask: np.ndarray,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    """Low-memory slice-by-slice tight bounding box ``((k0, k1), (j0, j1), (i0, i1))``."""
    nk, _nj, _ni = mask.shape
    k_lo = -1
    k_hi = -1
    for k in range(nk):
        if bool(mask[k].any()):
            if k_lo < 0:
                k_lo = k
            k_hi = k + 1
    if k_lo < 0:
        return None
    sub_k = mask[k_lo:k_hi]
    j_idx = np.flatnonzero(sub_k.any(axis=(0, 2)))
    j_lo, j_hi = int(j_idx[0]), int(j_idx[-1]) + 1
    i_idx = np.flatnonzero(sub_k[:, j_lo:j_hi, :].any(axis=(0, 1)))
    i_lo, i_hi = int(i_idx[0]), int(i_idx[-1]) + 1
    return ((k_lo, k_hi), (j_lo, j_hi), (i_lo, i_hi))


def _audit_connected_air_fov(
    vol_data: np.ndarray,
    aff: np.ndarray,
    air_mask: np.ndarray,
    *,
    air_threshold: float | None = None,
    bone_mask: np.ndarray | None = None,
    initial_bounds_kji: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None,
) -> SinusFovAudit:
    """Preserve FOV-truncation detection even when ``air_mask`` was clipped to an interior ROI."""
    base_fov = audit_sinus_fov(LabelMap(air_mask, aff))
    if base_fov.truncated:
        return base_fov
    tight_bounds = _tight_mask_bounds_kji(air_mask)
    if tight_bounds is None:
        return base_fov
    if initial_bounds_kji is None:
        bounds_init = tight_bounds
    else:
        # Union caller-provided bounds with actual air_mask extent so no air seed is ever skipped.
        bounds_init = (
            (min(int(initial_bounds_kji[0][0]), tight_bounds[0][0]),
             max(int(initial_bounds_kji[0][1]), tight_bounds[0][1])),
            (min(int(initial_bounds_kji[1][0]), tight_bounds[1][0]),
             max(int(initial_bounds_kji[1][1]), tight_bounds[1][1])),
            (min(int(initial_bounds_kji[2][0]), tight_bounds[2][0]),
             max(int(initial_bounds_kji[2][1]), tight_bounds[2][1])),
        )
    bounds = np.array(bounds_init, dtype=np.int64)
    crop0 = (
        slice(int(bounds[0, 0]), int(bounds[0, 1])),
        slice(int(bounds[1, 0]), int(bounds[1, 1])),
        slice(int(bounds[2, 0]), int(bounds[2, 1])),
    )
    air_crop0 = air_mask[crop0]
    if not bool(air_crop0.any()):
        return base_fov

    if air_threshold is None:
        if bone_mask is None:
            return base_fov
        air_vals = vol_data[crop0][air_crop0]
        if not bool(np.all(np.isfinite(air_vals))):
            raise SinusError(
                "vol.data contains non-finite (NaN/Inf) intensities inside sinus mask — fail closed"
            )
        air_hi = float(air_vals.max())
        bone_b = _tight_mask_bounds_kji(bone_mask)
        if bone_b is None:
            return base_fov
        b_crop = (
            slice(bone_b[0][0], bone_b[0][1]),
            slice(bone_b[1][0], bone_b[1][1]),
            slice(bone_b[2][0], bone_b[2][1]),
        )
        bone_vals = vol_data[b_crop][bone_mask[b_crop]]
        if not bool(np.all(np.isfinite(bone_vals))):
            raise SinusError(
                "vol.data contains non-finite (NaN/Inf) intensities inside bone_mask — fail closed"
            )
        # S-2a (AUDIT-V256R): Stateless, partial-volume-robust air/bone separation.
        # Anatomical bone segmentations (e.g. real_upper maxilla_skull) can include isolated
        # partial-volume air border voxels (-998 HU); use robust median bone intensity rather
        # than min(), and lift ROI-clamped air maxima (e.g. -950) up to standard CBCT air ceiling
        # (-400 HU, strictly below >= 0 soft tissue / mucosa) whenever bone median > 50 HU.
        bone_med = float(np.median(bone_vals))
        if not (air_hi < bone_med):
            return base_fov
        if air_hi < _DEFAULT_CBCT_AIR_UPPER_HU and bone_med > _MIN_CBCT_BONE_MEDIAN_HU:
            thr = _DEFAULT_CBCT_AIR_UPPER_HU
        else:
            thr = air_hi
    else:
        thr = float(air_threshold)

    is_float_vol = np.issubdtype(vol_data.dtype, np.floating)
    shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))
    if is_float_vol:
        j_s0 = slice(int(bounds[1, 0]), int(bounds[1, 1]))
        i_s0 = slice(int(bounds[2, 0]), int(bounds[2, 1]))
        for kk in range(int(bounds[0, 0]), int(bounds[0, 1])):
            if not bool(np.all(np.isfinite(vol_data[kk, j_s0, i_s0]))):
                raise SinusError(
                    "vol.data contains non-finite (NaN/Inf) intensities in connected sinus region — fail closed"
                )

    # Low-memory tile-based 6-connected BFS (single-pass C ndimage.label per visited tile,
    # greedy best-first priority toward untouched FOV faces, bit-packed visited state).
    # Produces bit-identical touched_faces vs full-volume binary_propagation without allocating
    # full-volume masks or re-propagating grown bounding boxes on every iteration.
    tile = _FOV_TILE_SIZE
    nk, nj, ni = shape
    ntk = (nk + tile - 1) // tile
    ntj = (nj + tile - 1) // tile
    nti = (ni + tile - 1) // tile
    struct6 = ndimage.generate_binary_structure(3, 1)

    def _untouched_priority(tk_: int, tj_: int, ti_: int, tmask: int) -> int:
        best = ntk + ntj + nti
        if not (tmask & 1) and tk_ < best:
            best = tk_
        if not (tmask & 2) and (ntk - 1 - tk_) < best:
            best = ntk - 1 - tk_
        if not (tmask & 4) and tj_ < best:
            best = tj_
        if not (tmask & 8) and (ntj - 1 - tj_) < best:
            best = ntj - 1 - tj_
        if not (tmask & 16) and ti_ < best:
            best = ti_
        if not (tmask & 32) and (nti - 1 - ti_) < best:
            best = nti - 1 - ti_
        return best

    def _is_boundary_face(tk_: int, tj_: int, ti_: int, axis_: int, side_: int) -> bool:
        if axis_ == 0:
            return tk_ == (0 if side_ == 0 else ntk - 1)
        if axis_ == 1:
            return tj_ == (0 if side_ == 0 else ntj - 1)
        return ti_ == (0 if side_ == 0 else nti - 1)

    bk0, bk1 = int(bounds[0, 0]), int(bounds[0, 1])
    bj0, bj1 = int(bounds[1, 0]), int(bounds[1, 1])
    bi0, bi1 = int(bounds[2, 0]), int(bounds[2, 1])

    visited_full: set[tuple[int, int, int]] = set()
    visited_packed: dict[tuple[int, int, int], np.ndarray] = {}
    init_tiles: dict[tuple[int, int, int], tuple[int, int, int, int, int, int]] = {}
    pending_faces: dict[tuple[int, int, int], dict[tuple[int, int], np.ndarray | None]] = {}
    in_queue: set[tuple[int, int, int]] = set()
    heap: list[tuple[int, tuple[int, int, int]]] = []
    touched_mask = 0

    for tk in range(bk0 // tile, (bk1 - 1) // tile + 1):
        tk0 = tk * tile
        tk1 = min(nk, tk0 + tile)
        ok0 = max(bk0, tk0)
        ok1 = min(bk1, tk1)
        for tj in range(bj0 // tile, (bj1 - 1) // tile + 1):
            tj0 = tj * tile
            tj1 = min(nj, tj0 + tile)
            oj0 = max(bj0, tj0)
            oj1 = min(bj1, tj1)
            for ti in range(bi0 // tile, (bi1 - 1) // tile + 1):
                ti0 = ti * tile
                ti1 = min(ni, ti0 + tile)
                oi0 = max(bi0, ti0)
                oi1 = min(bi1, ti1)
                if bool(air_mask[ok0:ok1, oj0:oj1, oi0:oi1].any()):
                    tkey = (tk, tj, ti)
                    init_tiles[tkey] = (
                        ok0 - tk0, ok1 - tk0,
                        oj0 - tj0, oj1 - tj0,
                        oi0 - ti0, oi1 - ti0,
                    )
                    in_queue.add(tkey)
                    heapq.heappush(heap, (_untouched_priority(tk, tj, ti, 0), tkey))

    while heap:
        prio, tkey = heapq.heappop(heap)
        in_queue.discard(tkey)
        if tkey in visited_full:
            init_tiles.pop(tkey, None)
            pending_faces.pop(tkey, None)
            continue
        tk, tj, ti = tkey
        fresh_prio = _untouched_priority(tk, tj, ti, touched_mask)
        if prio < fresh_prio:
            in_queue.add(tkey)
            heapq.heappush(heap, (fresh_prio, tkey))
            continue
        init_box = init_tiles.pop(tkey, None)
        faces_in = pending_faces.pop(tkey, None)
        if init_box is None and not faces_in:
            continue

        tk0 = tk * tile
        tk1 = min(nk, tk0 + tile)
        tj0 = tj * tile
        tj1 = min(nj, tj0 + tile)
        ti0 = ti * tile
        ti1 = min(ni, ti0 + tile)
        tshape = (tk1 - tk0, tj1 - tj0, ti1 - ti0)
        tcount = tshape[0] * tshape[1] * tshape[2]

        packed_prev = visited_packed.get(tkey)
        old_vis = (
            np.unpackbits(packed_prev, count=tcount).view(bool).reshape(tshape)
            if packed_prev is not None
            else None
        )

        init_seed: np.ndarray | None = None
        if init_box is not None:
            lok, hik, loj, hij, loi, hii = init_box
            init_seed = np.zeros(tshape, dtype=bool)
            init_seed[lok:hik, loj:hij, loi:hii] = air_mask[
                tk0 + lok : tk0 + hik,
                tj0 + loj : tj0 + hij,
                ti0 + loi : ti0 + hii,
            ]
        face_seed: np.ndarray | None = None
        if faces_in:
            face_seed = np.zeros(tshape, dtype=bool)
            for (axis_in, side_in), fmask_in in faces_in.items():
                fsl_in = _TILE_FACE_SLICES[axis_in][side_in]
                if fmask_in is None:
                    face_seed[fsl_in] = True
                else:
                    face_seed[fsl_in] |= fmask_in

        if init_seed is None and old_vis is not None:
            if face_seed is None:
                continue
            face_seed &= ~old_vis
            if not bool(face_seed.any()):
                continue

        vol_tile = vol_data[tk0:tk1, tj0:tj1, ti0:ti1]
        if is_float_vol and old_vis is None:
            if not bool(np.all(np.isfinite(vol_tile))):
                raise SinusError(
                    "vol.data contains non-finite (NaN/Inf) intensities in connected sinus region — fail closed"
                )
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            allowed = vol_tile <= thr
        if bone_mask is not None:
            allowed &= ~bone_mask[tk0:tk1, tj0:tj1, ti0:ti1]
        # Match SciPy binary_propagation(air_mask, mask=allowed): initial air_mask seeds
        # stay True and continue 6-connected dilation even where overlapping bone_mask
        # or exceeding air_threshold; incoming face seeds must still satisfy allowed.
        if init_seed is not None:
            allowed |= init_seed
            seed = init_seed if face_seed is None else (init_seed | (face_seed & allowed))
        else:
            if face_seed is None:
                continue
            seed = face_seed & allowed
        if old_vis is not None:
            seed &= ~old_vis
        if not bool(seed.any()):
            continue

        if bool(allowed.all()):
            visited_full.add(tkey)
            visited_packed.pop(tkey, None)
            for axis, side, bit, dt, _fsl in _TILE_FACE_SPECS:
                if _is_boundary_face(tk, tj, ti, axis, side):
                    touched_mask |= bit
                else:
                    nb = (tk + dt[0], tj + dt[1], ti + dt[2])
                    if nb not in visited_full:
                        nb_faces = pending_faces.setdefault(nb, {})
                        nb_faces[(axis, 1 - side)] = None
                        if nb not in in_queue:
                            in_queue.add(nb)
                            heapq.heappush(
                                heap,
                                (_untouched_priority(nb[0], nb[1], nb[2], touched_mask), nb),
                            )
            if not is_float_vol and touched_mask == 63:
                return SinusFovAudit(_ALL_FOV_FACES)
            continue

        lbl, n_lbl = ndimage.label(allowed, structure=struct6)
        if n_lbl == 0:
            continue
        if n_lbl == 1:
            reached = allowed
        else:
            active = np.unique(lbl[seed])
            active = active[active != 0]
            if active.size == 0:
                continue
            if active.size == n_lbl:
                reached = allowed
            else:
                lut = np.zeros(n_lbl + 1, dtype=bool)
                lut[active] = True
                reached = lut[lbl]
        del lbl

        if old_vis is None:
            new_reached = reached
            if bool(reached.all()):
                visited_full.add(tkey)
            else:
                visited_packed[tkey] = np.packbits(reached.ravel())
        else:
            new_reached = reached & ~old_vis
            if not bool(new_reached.any()):
                continue
            old_vis |= reached
            if bool(old_vis.all()):
                visited_full.add(tkey)
                visited_packed.pop(tkey, None)
            else:
                visited_packed[tkey] = np.packbits(old_vis.ravel())

        for axis, side, bit, dt, fsl in _TILE_FACE_SPECS:
            fmask = new_reached[fsl]
            if not bool(fmask.any()):
                continue
            if _is_boundary_face(tk, tj, ti, axis, side):
                touched_mask |= bit
            else:
                nb = (tk + dt[0], tj + dt[1], ti + dt[2])
                if nb not in visited_full:
                    nb_faces = pending_faces.setdefault(nb, {})
                    nb_key = (axis, 1 - side)
                    if nb_key in nb_faces:
                        prev_m = nb_faces[nb_key]
                        if prev_m is not None:
                            prev_m |= fmask
                    else:
                        nb_faces[nb_key] = fmask.copy()
                    if nb not in in_queue:
                        in_queue.add(nb)
                        heapq.heappush(
                            heap,
                            (_untouched_priority(nb[0], nb[1], nb[2], touched_mask), nb),
                        )
        del new_reached, reached, allowed
        if not is_float_vol and touched_mask == 63:
            return SinusFovAudit(_ALL_FOV_FACES)

    return SinusFovAudit(tuple(name for bit, name in _FOV_FACE_BITS if touched_mask & bit))


def _validate_volume(vol: object) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Validate ``Volume`` grid, shape, affine (via ``ivn.geom.grid``), and spacing."""
    if not isinstance(vol, Volume):
        raise SinusError(f"vol: expected Volume, got {type(vol).__name__}")
    if not isinstance(vol.data, np.ndarray) or vol.data.ndim != 3:
        raise SinusError("vol.data: must be a 3D numpy.ndarray [k, j, i]")
    if vol.data.dtype == np.dtype(bool) or np.iscomplexobj(vol.data):
        raise SinusError(
            f"vol.data: boolean or complex dtype is not allowed, got {vol.data.dtype}"
        )
    if not (
        np.issubdtype(vol.data.dtype, np.floating) or np.issubdtype(vol.data.dtype, np.integer)
    ):
        raise SinusError(
            f"vol.data: must have real numeric dtype, got {vol.data.dtype}"
        )
    if any(dim <= 0 for dim in vol.data.shape):
        raise SinusError(f"vol.data: all dimensions must be > 0, got {vol.data.shape}")

    try:
        aff = validate_voxel_affine(vol.affine, name="vol.affine")
    except GeometryError as exc:
        raise SinusError(str(exc)) from exc

    spacing = _validate_vec3(vol.spacing, "vol.spacing")
    if any(s <= 0.0 for s in spacing):
        raise SinusError(f"vol.spacing: all entries must be > 0, got {spacing}")

    aff_norms = np.linalg.norm(aff[:3, :3], axis=0)
    if not np.allclose(spacing, aff_norms, rtol=1e-3, atol=1e-5):
        raise SinusError(
            f"vol.spacing {spacing} does not match vol.affine column norms {aff_norms.tolist()}"
        )
    return vol.data, aff, spacing


def _validate_roi_lps(
    roi_lps: object,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Validate ``roi_lps = ((xmin, ymin, zmin), (xmax, ymax, zmax))`` with ``min < max``."""
    if roi_lps is None or isinstance(roi_lps, (str, bytes, bool, np.bool_)):
        raise SinusError("roi_lps: expected ((xmin, ymin, zmin), (xmax, ymax, zmax))")
    if isinstance(roi_lps, np.ndarray) and (
        roi_lps.dtype == np.dtype(bool) or np.iscomplexobj(roi_lps) or roi_lps.shape != (2, 3)
    ):
        raise SinusError(f"roi_lps: invalid ndarray shape/dtype ({roi_lps.shape}, {roi_lps.dtype})")
    try:
        bounds = list(roi_lps)  # type: ignore[arg-type]
    except TypeError as exc:
        raise SinusError(f"roi_lps: expected 2-element bounding box: {exc}") from exc
    if len(bounds) != 2:
        raise SinusError(f"roi_lps: expected 2 corners (min, max), got {len(bounds)}")

    p_min = _validate_vec3(bounds[0], "roi_lps[0]")
    p_max = _validate_vec3(bounds[1], "roi_lps[1]")
    for axis_idx, axis_name in enumerate(("x", "y", "z")):
        if not (p_min[axis_idx] < p_max[axis_idx]):
            raise SinusError(
                f"roi_lps: expected {axis_name}_min < {axis_name}_max, "
                f"got {p_min[axis_idx]} >= {p_max[axis_idx]}"
            )
    return (p_min, p_max)


def _unpack_and_validate_mask(
    mask: object,
    vol_shape: tuple[int, int, int],
    vol_affine: np.ndarray,
    name: str,
    *,
    explicit_affine: object = None,
    affine_name: str | None = None,
) -> tuple[np.ndarray, str]:
    """Validate mask shape/dtype/non-emptiness and affine via ``ivn.geom.grid``.

    Accepts ``LabelMap``, any ``LabelMap``-like object with ``.data`` + ``.affine``,
    or a ``np.ndarray`` paired with a mandatory explicit 4x4 ``explicit_affine``.
    A bare ``np.ndarray`` without an explicit affine is refused fail-closed with
    ``SinusError`` (matching ``A4-02`` / ``ivn/geom/geometry.py``). Any
    ``GeometryError`` from ``ivn.geom.grid`` is wrapped into ``SinusError``.
    """
    try:
        if isinstance(mask, LabelMap):
            if explicit_affine is not None:
                assert_affine_matches(
                    explicit_affine, mask.affine, f"{name} (explicit_affine vs LabelMap)"
                )
            assert_affine_matches(mask.affine, vol_affine, name)
            arr = mask.data
            source = "LabelMap"
        elif isinstance(mask, np.ndarray):
            if explicit_affine is None:
                aff_kw = affine_name if affine_name is not None else f"{name}_affine"
                raise GeometryError(
                    f"{name}: thiếu affine cho mask ndarray trần; "
                    f"hãy bọc bằng LabelMap hoặc truyền {aff_kw} tường minh"
                )
            if mask.ndim != 3:
                raise GeometryError(
                    f"{name}: mask must be 3D [k, j, i], got ndim={mask.ndim} (shape={mask.shape})"
                )
            if mask.dtype != np.dtype(bool):
                raise GeometryError(f"{name}: mask must have dtype bool, got {mask.dtype}")
            assert_affine_matches(explicit_affine, vol_affine, name)
            source = "ndarray_with_affine"
            arr = mask
        elif hasattr(mask, "data") and hasattr(mask, "affine"):
            # Construct LabelMap to enforce full ivn.geom.grid data + affine validation.
            lm = LabelMap(mask.data, mask.affine)
            if explicit_affine is not None:
                assert_affine_matches(
                    explicit_affine, lm.affine, f"{name} (explicit_affine vs mask.affine)"
                )
            assert_affine_matches(lm.affine, vol_affine, name)
            arr = lm.data
            source = "affine_mask"
        else:
            raise GeometryError(
                f"{name}: expected LabelMap, object with .data/.affine, or bool ndarray "
                f"with explicit affine, got {type(mask).__name__}"
            )

        if arr.shape != vol_shape:
            raise GeometryError(f"{name}: shape {arr.shape} does not match volume {vol_shape}")
        if arr.dtype != np.dtype(bool):
            raise GeometryError(f"{name}: mask must have dtype bool, got {arr.dtype}")
    except GeometryError as exc:
        raise SinusError(str(exc)) from exc

    if not arr.any():
        raise SinusError(f"{name}: mask is empty — fail closed")
    return arr, source


def _select_sinus_air_component(
    raw_air: np.ndarray,
    bone_sub: np.ndarray,
    sub_data: np.ndarray,
    aff: np.ndarray,
    k0: int,
    j0: int,
    i0: int,
    roi_lps: tuple[tuple[float, float, float], tuple[float, float, float]],
    spacing: tuple[float, float, float],
    *,
    min_noise_voxels: int = _MIN_NOISE_FILTER_VOXELS,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Select the maxillary sinus air cavity component inside the cropped ROI.

    Uses 6-connected component labeling to reject isolated noise specks, external
    wrap-around background components touching all 6 ROI boundary faces, and oral
    cavity air situated inferior (``-Z`` in ``CBCT_LPS``) to the maxillary bone plate.
    """
    struct6 = ndimage.generate_binary_structure(3, 1)
    labeled, n_comp = ndimage.label(raw_air, structure=struct6)
    if n_comp == 0:
        raise SinusError("No sinus air voxels found inside roi_lps")

    counts = np.bincount(labeled.ravel())[1:]  # labels 1..n_comp
    max_count = int(counts.max())
    if max_count >= min_noise_voxels:
        cand_labels = [
            idx + 1 for idx, cnt in enumerate(counts) if int(cnt) >= min_noise_voxels
        ]
    else:
        cand_labels = [idx + 1 for idx in range(n_comp)]

    chosen_label: int
    if len(cand_labels) == 1:
        chosen_label = cand_labels[0]
    else:
        # Exclude any wrap-around exterior component that touches all 6 LPS ROI faces
        # when an interior/partially-enclosed sinus candidate exists.
        (x0, y0, z0), (x1, y1, z1) = roi_lps
        max_sp = max(spacing)
        sub_nk, sub_nj, sub_ni = raw_air.shape
        kk = np.arange(k0, k0 + sub_nk, dtype=np.float64)[:, None, None]
        jj = np.arange(j0, j0 + sub_nj, dtype=np.float64)[None, :, None]
        ii = np.arange(i0, i0 + sub_ni, dtype=np.float64)[None, None, :]

        # Evaluate ROI coordinates relative to aff[:3, 3] so ||t|| = 1000 mm cancels exactly.
        x0, x1 = float(x0) - float(aff[0, 3]), float(x1) - float(aff[0, 3])
        y0, y1 = float(y0) - float(aff[1, 3]), float(y1) - float(aff[1, 3])
        z0, z1 = float(z0) - float(aff[2, 3]), float(z1) - float(aff[2, 3])
        cand_set = set(cand_labels)
        face_counts: dict[int, int] = {lbl: 0 for lbl in cand_labels}
        coords_lps: list[np.ndarray] = []
        for axis_idx, (lo_val, hi_val) in enumerate(((x0, x1), (y0, y1), (z0, z1))):
            pad = min(1.5 * max_sp, 0.25 * (hi_val - lo_val))
            coord = (
                aff[axis_idx, 0] * ii
                + aff[axis_idx, 1] * jj
                + aff[axis_idx, 2] * kk
            )
            for lbl_val in np.unique(labeled[coord <= (lo_val + pad)]):
                lbl = int(lbl_val)
                if lbl in cand_set:
                    face_counts[lbl] += 1
            for lbl_val in np.unique(labeled[coord >= (hi_val - pad)]):
                lbl = int(lbl_val)
                if lbl in cand_set:
                    face_counts[lbl] += 1
            coords_lps.append(coord)

        x_coord, y_coord, z_coord = coords_lps
        non_wrap = [lbl for lbl in cand_labels if face_counts[lbl] < 6]
        pool = non_wrap if non_wrap else cand_labels

        # Anatomical orientation filter in physical CBCT_LPS (+Z = Superior):
        # 1. Exclude any inferior ROI-floor mandibular/crown remnant `B_low` (touching z0 and
        #    confined to the lower third of the ROI when a thicker interior maxillary alveolar
        #    plate `B_alv` sits above it with air superior to `B_alv`).
        # 2. Keep air candidates `sup_pool` sitting superior (+Z) to the FIRST alveolar bone
        #    surface `min_alv_bone_z` in physical (X, Y) columns (100% SO(3)-invariant).
        # 3. S-2b (AUDIT-V256R): When a bony sinus roof + supra-roof/ethmoid air cell ALSO exist
        #    above the maxillary sinus, prefer the first-tier antral cavity directly above the
        #    alveolar sinus floor rather than jumping over the sinus roof into ethmoid air.
        if len(pool) > 1 and bool(bone_sub.any()):
            min_sp = max(float(min(spacing)), 1e-3)
            z_eps = 0.25 * min_sp
            roi_z_span = max(float(z1 - z0), min_sp)
            ix_c = np.floor((x_coord - float(x_coord.min())) / min_sp + 1e-9).astype(np.int64)
            iy_c = np.floor((y_coord - float(y_coord.min())) / min_sp + 1e-9).astype(np.int64)
            nx_c = int(ix_c.max()) + 1
            ny_c = int(iy_c.max()) + 1
            col_id = ix_c * ny_c + iy_c
            n_cols_xy = nx_c * ny_c

            z0_pad = min(1.5 * max_sp, 0.25 * roi_z_span)
            z1_pad = min(1.5 * max_sp, 0.25 * roi_z_span)
            z0_touch_set = {
                int(lbl_val)
                for lbl_val in np.unique(labeled[z_coord <= (float(z0) + z0_pad)])
                if int(lbl_val) in cand_set
            }
            z1_touch_set = {
                int(lbl_val)
                for lbl_val in np.unique(labeled[z_coord >= (float(z1) - z1_pad)])
                if int(lbl_val) in cand_set
            }
            air_stats: dict[int, tuple[int, float, float, float, bool]] = {}
            for lbl in pool:
                az = z_coord[labeled == lbl]
                air_stats[lbl] = (
                    int(counts[lbl - 1]),
                    float(az.min()),
                    float(az.mean()),
                    float(az.max()),
                    lbl in z1_touch_set,
                )

            alveolar_bone = bone_sub
            b_labeled, n_b_comp = ndimage.label(
                bone_sub, structure=ndimage.generate_binary_structure(3, 1)
            )
            if n_b_comp > 1:
                in_pool_air = np.isin(labeled, pool)
                b_stats: list[tuple[int, int, float, float]] = []
                for b_id in range(1, int(n_b_comp) + 1):
                    b_m = b_labeled == b_id
                    b_cnt = int(np.count_nonzero(b_m))
                    if b_cnt < min_noise_voxels:
                        continue
                    bz = z_coord[b_m]
                    b_stats.append((b_id, b_cnt, float(bz.min()), float(bz.max())))
                drop_b_ids: list[int] = []
                min_bone1_thick = max(min_sp, 1.0) - 1e-6
                for b_id, _b_cnt, bz_min, bz_max in b_stats:
                    is_bottom_cap = (bz_min <= float(z0) + 0.25 * roi_z_span) and (
                        bz_max <= float(z0) + 0.40 * roi_z_span
                    )
                    if not is_bottom_cap:
                        continue
                    b_m = b_labeled == b_id
                    col_b_min_pos = np.full(n_cols_xy, np.inf, dtype=np.float64)
                    np.minimum.at(col_b_min_pos, col_id[b_m], z_coord[b_m])
                    col_b_min = np.where(np.isfinite(col_b_min_pos), col_b_min_pos, -np.inf)
                    air_below_b_cnt = int(
                        np.count_nonzero(in_pool_air & (z_coord < (col_b_min[col_id] - z_eps)))
                    )
                    no_air_below_cap = (air_below_b_cnt < min_noise_voxels) and not any(
                        amax <= bz_min + z_eps for _, _, _, amax, _ in air_stats.values()
                    )
                    if not no_air_below_cap:
                        continue
                    has_alv_above = False
                    for oid, _ocnt, oz_min, oz_max in b_stats:
                        if oid == b_id:
                            continue
                        if not (oz_min > bz_max + min_sp and oz_min <= float(z0) + 0.68 * roi_z_span):
                            continue
                        if (oz_max - oz_min + min_sp) < min_bone1_thick:
                            continue
                        max_air_below_b1 = max(
                            [acnt for acnt, _, amean, _, _ in air_stats.values() if amean < oz_min],
                            default=0,
                        )
                        if any(
                            (amax > oz_max + z_eps and amean > oz_min)
                            and (touches_z1 or acnt >= 0.50 * max_air_below_b1)
                            for acnt, _, amean, amax, touches_z1 in air_stats.values()
                        ):
                            has_alv_above = True
                            break
                    if has_alv_above:
                        drop_b_ids.append(b_id)
                if drop_b_ids:
                    alveolar_bone = bone_sub & (~np.isin(b_labeled, drop_b_ids))
                    if not bool(alveolar_bone.any()):
                        alveolar_bone = bone_sub
            del b_labeled

            # Columnar inferior-cap stripping in physical (X, Y, Z) so lower-jaw / occlusal
            # bone near z0 (including thin atrophic maxillary sinus-lift floors < 4 mm and
            # 3D occlusal bridges n_b_comp == 1) is stripped consistently without touching
            # genuine maxillary floors that have oral air beneath them.
            nz_c = max(4, int(math.floor(roi_z_span / min_sp)) + 2)
            iz_c = np.clip(
                np.floor((z_coord - float(z0)) / min_sp + 1e-9).astype(np.int64),
                0,
                nz_c - 1,
            )
            b_grid = np.zeros((n_cols_xy, nz_c), dtype=bool)
            b_grid[col_id[alveolar_bone], iz_c[alveolar_bone]] = True
            b_grid = ndimage.binary_closing(b_grid, structure=np.ones((1, 3), dtype=bool))
            in_pool_air_c = np.isin(labeled, pool)
            a_grid = np.zeros((n_cols_xy, nz_c), dtype=bool)
            a_grid[col_id[in_pool_air_c], iz_c[in_pool_air_c]] = True

            k_start_lim = min(nz_c, max(2, int(math.floor(0.25 * roi_z_span / min_sp)) + 1))
            k_cap_lim = min(nz_c, max(k_start_lim + 1, int(math.floor(0.40 * roi_z_span / min_sp)) + 1))
            k_alv_lim = min(nz_c, max(k_cap_lim + 1, int(math.floor(0.68 * roi_z_span / min_sp)) + 1))
            min_alv_bins = max(1, int(math.ceil(max(min_sp, 1.0) / min_sp - 1e-9)))

            iz_idx = np.arange(nz_c, dtype=np.int64)[None, :]
            has_any_b = b_grid.any(axis=1)
            k_b1_first = np.where(has_any_b, np.argmax(b_grid, axis=1), nz_c)
            no_air_below_col = ~((a_grid & (iz_idx < k_b1_first[:, None])).any(axis=1))

            seen_bone = np.maximum.accumulate(b_grid, axis=1)
            after_b1_gap = seen_bone & (~b_grid)
            has_low_gap = (
                (k_b1_first < k_start_lim)
                & no_air_below_col
                & after_b1_gap[:, :k_cap_lim].any(axis=1)
            )
            k_gap1 = np.argmax(after_b1_gap, axis=1)

            b_above_gap = b_grid & (iz_idx > k_gap1[:, None])
            k_alv_first = np.where(b_above_gap.any(axis=1), np.argmax(b_above_gap, axis=1), nz_c)
            has_alv_start = (k_alv_first < k_alv_lim) & (k_alv_first > k_gap1)
            after_b2_gap = (iz_idx > k_alv_first[:, None]) & (~b_grid)
            k_gap2 = np.where(after_b2_gap.any(axis=1), np.argmax(after_b2_gap, axis=1), nz_c)
            t_alv_bins = np.maximum(0, k_gap2 - k_alv_first)
            has_sup_air_col = (a_grid & (iz_idx >= k_gap2[:, None])).any(axis=1)
            col_has_cap = (
                has_low_gap
                & has_alv_start
                & (t_alv_bins >= min_alv_bins)
                & has_sup_air_col
            )
            if bool(col_has_cap.any()):
                z_alv_ref = float(z0) + float(np.median(k_alv_first[col_has_cap])) * min_sp
                z_alv_top_ref = float(z0) + float(np.median(k_gap2[col_has_cap])) * min_sp
                max_air_below_c = max(
                    [acnt for acnt, _, amean, _, _ in air_stats.values() if amean < z_alv_ref],
                    default=0,
                )
                has_valid_sup_sinus = any(
                    (amax > z_alv_top_ref - min_sp and amean > z_alv_ref)
                    and (touches_z1 or acnt >= 0.50 * max_air_below_c)
                    for acnt, _, amean, amax, touches_z1 in air_stats.values()
                )
                if has_valid_sup_sinus:
                    cap_vox = alveolar_bone & col_has_cap[col_id] & (iz_c < k_gap1[col_id])
                    if bool(cap_vox.any()):
                        cand_alv = alveolar_bone & (~cap_vox)
                        if bool(cand_alv.any()):
                            alveolar_bone = cand_alv

            min_bone_z = np.full(n_cols_xy, np.inf, dtype=np.float64)
            np.minimum.at(min_bone_z, col_id[alveolar_bone], z_coord[alveolar_bone])
            min_bone_z_dil = ndimage.minimum_filter(
                min_bone_z.reshape(nx_c, ny_c), size=3, mode="nearest"
            ).ravel()

            has_inferior_bone = z_coord > (min_bone_z_dil[col_id] + z_eps)
            sup_labeled = np.where(has_inferior_bone, labeled, 0)
            sup_counts = np.bincount(sup_labeled.ravel(), minlength=n_comp + 1)

            sup_pool = [
                lbl
                for lbl in pool
                if int(sup_counts[lbl]) > 0
                and int(sup_counts[lbl]) >= 0.05 * int(counts[lbl - 1])
            ]
            if sup_pool:
                floored_pool = [
                    lbl
                    for lbl in sup_pool
                    if (lbl not in z0_touch_set)
                    and int(sup_counts[lbl]) >= 0.75 * int(counts[lbl - 1])
                ]
                if floored_pool:
                    sup_pool = floored_pool
                if len(sup_pool) > 1:
                    # Exclude supra-roof/ethmoid air cells sitting above a second bone roof
                    # that itself lies above a valid antral anchor (`mean_z >= z0 + 0.32 * span`),
                    # while NEVER discarding an upper cavity >= 1.8x larger than the lower tier.
                    max_sup_cnt = max(int(counts[lbl - 1]) for lbl in sup_pool)
                    min_anchor_mean_z = float(z0) + 0.32 * roi_z_span
                    anchor_pool = [
                        lbl
                        for lbl in sup_pool
                        if (lbl not in z0_touch_set)
                        and int(counts[lbl - 1]) >= 0.10 * max_sup_cnt
                        and air_stats[lbl][2] >= min_anchor_mean_z
                    ]
                    if anchor_pool:
                        in_sup = np.isin(labeled, anchor_pool)
                        min_sup_air_z = np.full(n_cols_xy, np.inf, dtype=np.float64)
                        np.minimum.at(min_sup_air_z, col_id[in_sup], z_coord[in_sup])
                        min_sup_air_dil = ndimage.minimum_filter(
                            min_sup_air_z.reshape(nx_c, ny_c), size=3, mode="nearest"
                        ).ravel()
                        roof_bone = alveolar_bone & (z_coord > (min_sup_air_dil[col_id] + z_eps))
                        if bool(roof_bone.any()):
                            min_roof_z = np.full(n_cols_xy, np.inf, dtype=np.float64)
                            np.minimum.at(min_roof_z, col_id[roof_bone], z_coord[roof_bone])
                            min_roof_dil = ndimage.minimum_filter(
                                min_roof_z.reshape(nx_c, ny_c), size=3, mode="nearest"
                            ).ravel()
                            above_roof = z_coord > (min_roof_dil[col_id] + z_eps)
                            roof_labeled = np.where(above_roof, labeled, 0)
                            roof_counts = np.bincount(roof_labeled.ravel(), minlength=n_comp + 1)
                            lower_tier = [
                                lbl
                                for lbl in sup_pool
                                if int(roof_counts[lbl]) < 0.50 * int(counts[lbl - 1])
                            ]
                            if lower_tier:
                                max_lower_tier_count = max(
                                    int(counts[lbl - 1]) for lbl in lower_tier
                                )
                                first_tier_pool = [
                                    lbl
                                    for lbl in sup_pool
                                    if int(roof_counts[lbl]) < 0.50 * int(counts[lbl - 1])
                                    or int(counts[lbl - 1]) >= 1.8 * max_lower_tier_count
                                ]
                                if first_tier_pool:
                                    sup_pool = first_tier_pool
                pool = sup_pool
            else:
                bone_mean_z = float(z_coord[alveolar_bone].mean())
                z_sup_pool = [
                    lbl for lbl in pool if float(z_coord[labeled == lbl].mean()) > bone_mean_z
                ]
                if z_sup_pool:
                    pool = z_sup_pool
        del coords_lps, x_coord, y_coord, z_coord

        chosen_label = max(
            pool,
            key=lambda lbl: (int(counts[lbl - 1]), -float(sub_data[labeled == lbl].mean())),
        )

    air_sub = labeled == chosen_label

    # Compute an interior seed coordinate (voxel with largest Euclidean distance from boundary).
    sz_mm, sy_mm, sx_mm = spacing[2], spacing[1], spacing[0]
    edt = ndimage.distance_transform_edt(air_sub, sampling=(sz_mm, sy_mm, sx_mm))
    seed_local = np.unravel_index(int(np.argmax(edt)), air_sub.shape)
    seed_ijk3 = np.array(
        [float(seed_local[2] + i0), float(seed_local[1] + j0), float(seed_local[0] + k0)],
        dtype=np.float64,
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        seed_xyz = (aff[:3, :3] @ seed_ijk3) + aff[:3, 3]
    seed_lps = (float(seed_xyz[0]), float(seed_xyz[1]), float(seed_xyz[2]))
    return air_sub, seed_lps


# --- Public API ------------------------------------------------------------


def segment_sinus_roi(
    vol: Volume,
    roi_lps: tuple[tuple[float, float, float], tuple[float, float, float]],
    *,
    bone_threshold: float,
    air_threshold: float,
) -> SinusSegmentationResult:
    """Segment bone and maxillary sinus air cavity inside an LPS ROI (region growing).

    Parameters:
        vol: Input CBCT ``Volume`` in ``CBCT_LPS`` (mm).
        roi_lps: Bounding box ``((xmin, ymin, zmin), (xmax, ymax, zmax))`` in
            ``CBCT_LPS`` (mm). Must lie strictly within ``vol`` FOV (both
            completely and partially outside FOV must raise ``SinusError``) with
            ``min < max`` on every axis.
        bone_threshold: Mandatory gray-value lower threshold for bone (no default).
        air_threshold: Mandatory gray-value upper threshold for sinus air (no default).

    Returns:
        ``SinusSegmentationResult`` containing pairwise-disjoint boolean
        ``bone_mask`` and ``air_mask`` restricted strictly to voxels inside
        ``roi_lps`` (zero outside ``roi_lps``), plus ``affine`` matching ``vol.affine``.

    Raises:
        SinusError: Fail closed if ``roi_lps`` is completely/partially outside FOV
            or malformed, if ``bone_threshold`` / ``air_threshold`` are missing,
            ``None``, ``bool``, non-finite, or ``bone_threshold <= air_threshold``,
            or if either segmented bone or sinus air mask within the ROI is empty.
    """
    vol_data, aff, spacing = _validate_volume(vol)
    b_thr = _validate_finite_float(bone_threshold, "bone_threshold")
    a_thr = _validate_finite_float(air_threshold, "air_threshold")
    if b_thr <= a_thr:
        raise SinusError(
            f"bone_threshold ({b_thr}) must be strictly greater than air_threshold ({a_thr})"
        )

    roi_clean = _validate_roi_lps(roi_lps)
    (x0, y0, z0), (x1, y1, z1) = roi_clean

    # Check all 8 LPS corners against volume FOV in continuous voxel index space.
    # Subtract aff[:3, 3] before inv_aff[:3, :3] to cancel ||t|| = 1000 mm translation drift.
    corners_lps = np.array(
        [[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)],
        dtype=np.float64,
    )
    inv_aff = np.linalg.inv(aff)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        corners_ijk = (inv_aff[:3, :3] @ (corners_lps - aff[:3, 3]).T).T

    nk, nj, ni = vol_data.shape
    max_idx = np.array([ni - 1, nj - 1, nk - 1], dtype=np.float64)
    if np.any(corners_ijk < -_FOV_INDEX_EPS) or np.any(corners_ijk > max_idx + _FOV_INDEX_EPS):
        raise SinusError("roi_lps lies completely or partially outside volume FOV")

    # Crop strictly to ROI index bounding box (+1 voxel margin for exact boundary inclusion).
    i0 = max(0, int(math.floor(float(corners_ijk[:, 0].min()))) - 1)
    j0 = max(0, int(math.floor(float(corners_ijk[:, 1].min()))) - 1)
    k0 = max(0, int(math.floor(float(corners_ijk[:, 2].min()))) - 1)
    i1 = min(ni, int(math.ceil(float(corners_ijk[:, 0].max()))) + 2)
    j1 = min(nj, int(math.ceil(float(corners_ijk[:, 1].max()))) + 2)
    k1 = min(nk, int(math.ceil(float(corners_ijk[:, 2].max()))) + 2)

    if k1 <= k0 or j1 <= j0 or i1 <= i0:
        raise SinusError("roi_lps maps to an empty voxel region")

    # Determine exact voxel centers inside roi_lps using sequential per-axis evaluation
    # relative to aff[:3, 3] to eliminate ||t|| = 1000 mm cancellation error.
    kk = np.arange(k0, k1, dtype=np.float64)[:, None, None]
    jj = np.arange(j0, j1, dtype=np.float64)[None, :, None]
    ii = np.arange(i0, i1, dtype=np.float64)[None, None, :]

    x0_r, x1_r = x0 - float(aff[0, 3]), x1 - float(aff[0, 3])
    y0_r, y1_r = y0 - float(aff[1, 3]), y1 - float(aff[1, 3])
    z0_r, z1_r = z0 - float(aff[2, 3]), z1 - float(aff[2, 3])
    coord = aff[0, 0] * ii + aff[0, 1] * jj + aff[0, 2] * kk
    in_roi = (coord >= x0_r - _ROI_LPS_EPS) & (coord <= x1_r + _ROI_LPS_EPS)
    coord = aff[1, 0] * ii + aff[1, 1] * jj + aff[1, 2] * kk
    in_roi &= (coord >= y0_r - _ROI_LPS_EPS) & (coord <= y1_r + _ROI_LPS_EPS)
    coord = aff[2, 0] * ii + aff[2, 1] * jj + aff[2, 2] * kk
    in_roi &= (coord >= z0_r - _ROI_LPS_EPS) & (coord <= z1_r + _ROI_LPS_EPS)
    del coord

    if not in_roi.any():
        raise SinusError("roi_lps contains no voxel centers")

    sub_data = vol_data[k0:k1, j0:j1, i0:i1]
    if not np.all(np.isfinite(sub_data[in_roi])):
        raise SinusError("Volume contains non-finite intensities inside roi_lps")

    raw_bone = in_roi & (sub_data >= b_thr)
    raw_air = in_roi & (sub_data <= a_thr)

    if not raw_bone.any():
        raise SinusError("Segmented bone mask inside roi_lps is empty — fail closed")
    if not raw_air.any():
        raise SinusError("Segmented sinus air mask inside roi_lps is empty — fail closed")

    # Remove isolated single/few-voxel salt noise from bone using physical volume (mm^3).
    min_noise_vox = _min_noise_voxels_for_affine(aff)
    struct6 = ndimage.generate_binary_structure(3, 1)
    labeled_bone, n_bone = ndimage.label(raw_bone, structure=struct6)
    if n_bone > 1:
        bone_counts = np.bincount(labeled_bone.ravel())[1:]
        if int(bone_counts.max()) >= min_noise_vox:
            keep = np.zeros(n_bone + 1, dtype=bool)
            keep[1:] = bone_counts >= min_noise_vox
            bone_sub = keep[labeled_bone]
        else:
            bone_sub = raw_bone
    else:
        bone_sub = raw_bone

    air_sub, seed_lps = _select_sinus_air_component(
        raw_air,
        bone_sub,
        sub_data,
        aff,
        k0,
        j0,
        i0,
        roi_clean,
        spacing,
        min_noise_voxels=min_noise_vox,
    )

    if not bone_sub.any():
        raise SinusError("Segmented bone mask inside roi_lps is empty — fail closed")
    if not air_sub.any():
        raise SinusError("Segmented sinus air mask inside roi_lps is empty — fail closed")

    bone_mask = np.zeros(vol_data.shape, dtype=bool)
    air_mask = np.zeros(vol_data.shape, dtype=bool)
    bone_mask[k0:k1, j0:j1, i0:i1] = bone_sub
    air_mask[k0:k1, j0:j1, i0:i1] = air_sub

    connected_fov = _audit_connected_air_fov(
        vol_data,
        aff,
        air_mask,
        air_threshold=a_thr,
        bone_mask=bone_mask,
        initial_bounds_kji=((k0, k1), (j0, j1), (i0, i1)),
    )

    bone_fov_seg = audit_sinus_fov(LabelMap(bone_mask, aff))
    bone_vox_cnt = int(bone_sub.sum())
    air_vox_cnt = int(air_sub.sum())
    seg_readiness = _compose_readiness_metrics(
        aff,
        bone_voxel_count=bone_vox_cnt,
        sinus_voxel_count=air_vox_cnt,
        truncated_sinus=connected_fov.truncated,
        truncated_bone=bone_fov_seg.truncated,
        fov_truncated_face_count=len(connected_fov.touched_faces),
    )

    return SinusSegmentationResult(
        bone_mask=bone_mask,
        air_mask=air_mask,
        affine=aff.copy(),
        roi_lps=roi_clean,
        bone_threshold=b_thr,
        air_threshold=a_thr,
        method="roi_region_growing",
        provenance={
            "frame": "CBCT_LPS",
            "units": "mm",
            "roi_voxel_bounds_kji": ((k0, k1), (j0, j1), (i0, i1)),
            "bone_voxel_count": bone_vox_cnt,
            "air_voxel_count": air_vox_cnt,
            "air_seed_lps": tuple(round(v, 4) for v in seed_lps),
            "truncated_sinus": connected_fov.truncated,
            "sinus_fov_faces": connected_fov.touched_faces,
            "min_noise_filter_volume_mm3": _MIN_NOISE_FILTER_VOLUME_MM3,
            "min_noise_filter_voxels": int(min_noise_vox),
            "review_status": "unreviewed",
            "sinus_readiness_metrics": seg_readiness.as_dict(),
        },
    )


def _certified_bone_run(
    bone_arr: np.ndarray,
    aff: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
    t_lo: float,
    t_hi: float,
) -> tuple[float, float] | None:
    """Exact certified bone interval ``[t0, t1]`` on the ray inside ``[t_lo, t_hi]`` (K11).

    Model: a closed voxel cell (the box spanned by 8 neighbouring voxel centres) whose 8
    corner centres are all True in ``bone_arr`` lies entirely in true bone. The ray is cut
    exactly at every index-plane crossing (no sampling step); the FIRST maximal run of
    consecutive certified intervals starting at or after ``t_lo`` is returned (the
    crest-touching bone segment). ``None`` when no cell on the window is certified.
    """
    nk, nj, ni = bone_arr.shape
    if ni < 2 or nj < 2 or nk < 2 or not (t_hi > t_lo):
        return None
    inv = np.linalg.inv(aff)
    orig_rel = origin - aff[:3, 3]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        o_ijk = inv[:3, :3] @ orig_rel
        d_ijk = inv[:3, :3] @ axis
    cuts = [float(t_lo), float(t_hi)]
    for dim in range(3):
        if abs(float(d_ijk[dim])) < 1e-12:
            continue
        a = (o_ijk[dim] + t_lo * d_ijk[dim], o_ijk[dim] + t_hi * d_ijk[dim])
        lo_i, hi_i = math.ceil(min(a) - 1e-9), math.floor(max(a) + 1e-9)
        if hi_i < lo_i:
            continue
        idx = np.arange(lo_i, hi_i + 1, dtype=np.float64)
        tt = (idx - o_ijk[dim]) / d_ijk[dim]
        cuts.extend(float(x) for x in tt if t_lo < x < t_hi)
    ts = np.unique(np.array(cuts, dtype=np.float64))
    if ts.size < 2:
        return None
    mid = 0.5 * (ts[:-1] + ts[1:])
    c = o_ijk[None, :] + mid[:, None] * d_ijk[None, :]
    maxc = (ni - 2, nj - 2, nk - 2)
    # K11h: a segment within 1e-9 of an index plane is ambiguous between the two cells; it is
    # certified only if EVERY candidate cell is (AND). K11..K11g used OR, which let a ray 5e-10
    # to the wrong side of a bone wall borrow the all-bone cell on the other side.
    good = np.ones(mid.shape[0], dtype=bool)
    lo = np.floor(c - 1e-9)
    hi = np.floor(c + 1e-9)
    for combo in range(8):
        sel = []
        for dim in range(3):
            v = hi[:, dim] if (combo >> dim) & 1 else lo[:, dim]
            sel.append(np.clip(v, 0, maxc[dim]).astype(np.int64))
        # Gather the 8 corner centres of each candidate cell only (no full-volume copy:
        # keeps peak memory O(ray), required by the 600^3 memory contract).
        cell_ok = np.ones(mid.shape[0], dtype=bool)
        for off in range(8):
            cell_ok &= bone_arr[
                sel[2] + ((off >> 2) & 1), sel[1] + ((off >> 1) & 1), sel[0] + (off & 1)
            ]
        good &= cell_ok
    first = np.flatnonzero(good)
    if first.size == 0:
        return None
    a0 = int(first[0])
    if a0 > 0:
        # K11c: the leading uncertified span may only be the crestal boundary (non-bone
        # corners strictly BEFORE bone corners along the ray). Any non-bone corner centre that
        # lies after a bone corner centre in those cells may hide a cavity/hole crossed by the
        # ray (the value-interpolating display trace jumps over it): not certifiable -> None.
        # K11h (closing rule): a mixed cell (some corner centre bone) between the first bone
        # entry and the certified run may hide a lateral wall (assumption G certifies only
        # all-bone cells), so the ray must reach the certified run through all-air cells only.
        # Any bone-possible cell in the leading gap -> not certifiable -> None (fail closed).
        any_bone = np.zeros(a0, dtype=bool)
        for combo in range(8):
            sel = []
            for dim in range(3):
                vv = hi[:a0, dim] if (combo >> dim) & 1 else lo[:a0, dim]
                sel.append(np.clip(vv, 0, maxc[dim]).astype(np.int64))
            for off in range(8):
                any_bone |= bone_arr[
                    sel[2] + ((off >> 2) & 1), sel[1] + ((off >> 1) & 1), sel[0] + (off & 1)
                ]
        if bool(any_bone.any()):
            return None
        ok_corner_b = []
        ok_corner_n = []
        for combo in range(8):
            base = []
            for dim in range(3):
                v = hi[:a0, dim] if (combo >> dim) & 1 else lo[:a0, dim]
                base.append(np.clip(v, 0, maxc[dim]).astype(np.int64))
            for off in range(8):
                ci = base[0] + (off & 1)
                cj = base[1] + ((off >> 1) & 1)
                ck = base[2] + ((off >> 2) & 1)
                val = bone_arr[ck, cj, ci]
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    pts_rel = (aff[:3, :3] @ np.stack([ci, cj, ck], 0).astype(np.float64)).T
                    sc = (pts_rel - orig_rel[None, :]) @ axis
                if bool(val.any()):
                    ok_corner_b.append(float(sc[val].min()))
                if bool((~val).any()):
                    ok_corner_n.append(float(sc[~val].max()))
        if ok_corner_b and ok_corner_n and max(ok_corner_n) > min(ok_corner_b) + 1e-9:
            return None
    a1 = a0
    while a1 + 1 < good.size and bool(good[a1 + 1]):
        a1 += 1
    return float(ts[a0]), float(ts[a1 + 1])


def _ray_certified_interior_run(
    bone_arr: np.ndarray,
    aff: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
    t_lo: float,
    t_hi: float,
) -> tuple[float, float] | None:
    """First maximal run ``[t0, t1]`` of 8-corner certified bone cells along ``[t_lo, t_hi]``.

    Unlike :func:`_certified_bone_run` (which requires all leading cells before ``a0`` to have
    zero bone corners so the crest position itself is certified), this helper checks whether the
    interior bone slab between ``t_lo`` and ``t_hi`` contains any certified 8-corner bone cell
    at all and locates the last contiguous certified bone plane ``t1`` before the sinus floor.
    """
    nk, nj, ni = bone_arr.shape
    if ni < 2 or nj < 2 or nk < 2 or not (t_hi > t_lo):
        return None
    inv = np.linalg.inv(aff)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        o_ijk = inv[:3, :3] @ (origin - aff[:3, 3])
        d_ijk = inv[:3, :3] @ axis
    cuts = [float(t_lo), float(t_hi)]
    for dim in range(3):
        if abs(float(d_ijk[dim])) < 1e-12:
            continue
        a = (o_ijk[dim] + t_lo * d_ijk[dim], o_ijk[dim] + t_hi * d_ijk[dim])
        lo_i, hi_i = math.ceil(min(a) - 1e-9), math.floor(max(a) + 1e-9)
        if hi_i < lo_i:
            continue
        idx = np.arange(lo_i, hi_i + 1, dtype=np.float64)
        tt = (idx - o_ijk[dim]) / d_ijk[dim]
        cuts.extend(float(x) for x in tt if t_lo < x < t_hi)
    ts = np.unique(np.array(cuts, dtype=np.float64))
    if ts.size < 2:
        return None
    mid = 0.5 * (ts[:-1] + ts[1:])
    c = o_ijk[None, :] + mid[:, None] * d_ijk[None, :]
    maxc = (ni - 2, nj - 2, nk - 2)
    good = np.ones(mid.shape[0], dtype=bool)
    lo = np.floor(c - 1e-9)
    hi = np.floor(c + 1e-9)
    for combo in range(8):
        sel = []
        for dim in range(3):
            v = hi[:, dim] if (combo >> dim) & 1 else lo[:, dim]
            sel.append(np.clip(v, 0, maxc[dim]).astype(np.int64))
        cell_ok = np.ones(mid.shape[0], dtype=bool)
        for off in range(8):
            cell_ok &= bone_arr[
                sel[2] + ((off >> 2) & 1), sel[1] + ((off >> 1) & 1), sel[0] + (off & 1)
            ]
        good &= cell_ok
    first = np.flatnonzero(good)
    if first.size == 0:
        return None
    a0 = int(first[0])
    a1 = a0
    while a1 + 1 < good.size and bool(good[a1 + 1]):
        a1 += 1
    return float(ts[a0]), float(ts[a1 + 1])


def _nearest_bone_window_start(
    bone_arr: np.ndarray,
    aff: np.ndarray,
    origin: np.ndarray,
    axis: np.ndarray,
    t_crest: float,
) -> float:
    """Start ``t <= t_crest`` of the certification window of :func:`residual_bone_height` (K11g).

    The display trace (trilinear iso-0.5) can place its crest AFTER a first bone layer that the
    mask already shows (Codex2 case 3: first slab interpolates to 0.26, the trace crest jumps to
    the second slab and the certified run of the second slab was returned as the RBH; fuzz: a
    layer whose lateral edge passes next to the ray, nearest voxel non-bone but a corner bone).
    The window starts at the first lattice CELL the ray crosses on ``[min(0, t_crest), t_crest]``
    that has at least one bone corner centre (bone is possible there; K11 certification unit),
    extended backwards while the previous cells also have a bone corner; never later than
    ``t_crest``. The leading-gap test of :func:`_certified_bone_run` then decides (None when the
    first layer cannot be certified).
    """
    nk, nj, ni = bone_arr.shape
    if ni < 2 or nj < 2 or nk < 2:
        return float(t_crest)
    inv = np.linalg.inv(aff)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        o_ijk = inv[:3, :3] @ (origin - aff[:3, 3])
        d_ijk = inv[:3, :3] @ axis
    hi_idx = (ni - 1.0, nj - 1.0, nk - 1.0)
    t_a, t_b = -math.inf, math.inf
    for dim in range(3):
        dd = float(d_ijk[dim])
        if abs(dd) < 1e-12:
            if not (0.0 <= o_ijk[dim] <= hi_idx[dim]):
                return float(t_crest)
            continue
        t1, t2 = (0.0 - o_ijk[dim]) / dd, (hi_idx[dim] - o_ijk[dim]) / dd
        t_a, t_b = max(t_a, min(t1, t2)), min(t_b, max(t1, t2))
    t_hi = float(t_crest)
    if not (math.isfinite(t_a) and t_a < t_hi):
        return float(t_crest)
    cuts = [t_a, t_hi]
    for dim in range(3):
        dd = float(d_ijk[dim])
        if abs(dd) < 1e-12:
            continue
        a = (o_ijk[dim] + t_a * dd, o_ijk[dim] + t_hi * dd)
        lo_h, hi_h = math.ceil(min(a) - 1e-9), math.floor(max(a) + 1e-9)
        if hi_h < lo_h:
            continue
        idx = np.arange(lo_h, hi_h + 1, dtype=np.float64)
        tt = (idx - o_ijk[dim]) / dd
        cuts.extend(float(x) for x in tt if t_a < x < t_hi)
    ts = np.unique(np.array(cuts, dtype=np.float64))
    mid = 0.5 * (ts[:-1] + ts[1:])
    c = o_ijk[None, :] + mid[:, None] * d_ijk[None, :]
    maxc = (ni - 2, nj - 2, nk - 2)
    lo = np.floor(c - 1e-9)
    hi = np.floor(c + 1e-9)
    anyb = np.zeros(mid.shape[0], dtype=bool)
    for combo in range(8):
        sel = []
        for dim in range(3):
            vv = hi[:, dim] if (combo >> dim) & 1 else lo[:, dim]
            sel.append(np.clip(vv, 0, maxc[dim]).astype(np.int64))
        for off in range(8):
            anyb |= bone_arr[
                sel[2] + ((off >> 2) & 1), sel[1] + ((off >> 1) & 1), sel[0] + (off & 1)
            ]
    t_ref = min(0.0, t_hi)
    cand = np.flatnonzero(anyb & (ts[1:] > t_ref + 1e-12))
    if cand.size == 0:
        return float(t_crest)
    f = int(cand[0])
    while f > 0 and bool(anyb[f - 1]):
        f -= 1
    return float(min(ts[f], t_hi))


def residual_bone_height(
    bone_mask: np.ndarray | Any,
    sinus_floor_or_cavity_mask: np.ndarray | Any,
    vol: Volume,
    *,
    site_lps: tuple[float, float, float],
    axis_lps: tuple[float, float, float],
    error_budget_mm: float,
    bone_affine: np.ndarray | None = None,
    sinus_affine: np.ndarray | None = None,
    step_mm: float = 0.05,
    inward_p95_mm: float = 0.0,
) -> ResidualBoneHeightResult:
    """Measure full anatomical Residual Bone Height (RBH) beneath the maxillary sinus.

    A clipped label invalidates both K11 decision bounds. Only the
    explicitly uncertified display estimate remains. Caller-calibrated
    inward_p95_mm reduces both after-budget values, never the raw geometry.

    Delegates ray-casting strictly to the single shared geometry core
    :func:`ivn.geom.geometry._trace_axial_bone_height` with
    ``walk_back_to_crest=True`` and ``stop_at_struct_entry=False`` (zero duplicated
    ray sampling in ``ivn.sinus``).

    CRITICAL SAFETY INVARIANT:
    RBH is measured strictly through ``bone_mask`` (from the alveolar crestal bone
    surface to the bony sinus floor cortical exit facing ``sinus_floor_or_cavity_mask``),
    NEVER to the air cavity boundary directly. When ``sinus_floor_or_cavity_mask`` is
    an air mask shifted superiorly by thickened Schneiderian mucosa, measurement still
    terminates at the bony sinus floor exit of ``bone_mask``.

    Measurement conventions (and intentional differences from
    :func:`ivn.geom.geometry.axial_height_to_structure`):
    - **Start point (``crest_point_lps``):** ALWAYS starts at the alveolar crestal bone
      surface (``walk_back_to_crest=True``). If ``site_lps`` lies inside ``bone_mask``
      (e.g. a subcrestal implant platform), the ray walks backward along ``-axis_lps``
      to the crestal bone entry so full anatomical crest-to-floor RBH is reported.
      If ``site_lps`` lies coronal to the crest (outside ``bone_mask``), the ray walks
      forward along ``+axis_lps`` to the first crestal bone entry.
    - **Stop point (``sinus_floor_point_lps``):** verifies ``sinus_floor_or_cavity_mask``
      faces the bony exit along ``+axis_lps`` (beyond ``end_bone_idx`` before any
      subsequent bone block, or explicitly labeling the cortical exit voxel
      ``end_bone_idx`` for a 1-voxel floor surface mask) and terminates strictly at the
      bony cortical exit ``t_bone_exit`` (``stop_at_struct_entry=False``).
    - **Why results can differ from ``axial_height_to_structure`` on the same ray:**
      On crestal-side rays (``in_bone[0] == False``) with disjoint bone and sinus
      cavity/air masks (with or without thickened mucosa), both functions return
      identical unrounded floats (within floating-point epsilon ``<= 1e-12 mm``).
      They intentionally differ in two clinical cases:
      1. *Subcrestal starting point (inside bone):* ``residual_bone_height`` walks
         backward to the alveolar crest and returns full anatomical RBH (crest to bony
         sinus floor), whereas ``axial_height_to_structure`` starts at ``imp.entry_lps``
         and returns only the remaining bone apical to the implant platform. To compute
         required sinus lift / apex protrusion from a subcrestal platform, use
         :func:`implant_sinus_protrusion_mm`.
      2. *1-voxel cortical-exit floor surface mask overlapping bone (``floor_bone_side``):*
         ``residual_bone_height`` measures through the cortical exit voxel to its outer
         bony exit ``t_bone_exit``, whereas ``axial_height_to_structure`` stops upon
         entering the labeled floor mask (up to 1 voxel shorter).

    Rounding policy (R1): returns unrounded IEEE-754 floats for ``rbh_mm``,
    ``rbh_after_budget_mm``, ``discretization_mm``, and all LPS coordinates; display
    rounding belongs strictly to UI/PDF formatting layers.

    Parameters:
        bone_mask: An object carrying ``.data`` (boolean ``[k, j, i]`` ndarray)
            and ``.affine`` (4x4 voxel->LPS matrix, e.g. ``ivn.geom.grid.LabelMap``),
            or a boolean ``[k, j, i]`` ``np.ndarray`` matching ``vol.data.shape``
            paired with an explicit ``bone_affine``. Passing a bare ``np.ndarray``
            without ``bone_affine`` is refused fail-closed with ``SinusError``
            (matching ``A4-02`` / ``ivn/geom/geometry.py``).
        sinus_floor_or_cavity_mask: An object carrying ``.data`` and ``.affine``
            (e.g. ``LabelMap``), or a boolean ``[k, j, i]`` ``np.ndarray`` of the
            sinus floor or sinus cavity/air lumen matching ``vol.data.shape`` paired
            with an explicit ``sinus_affine``. Passing a bare ``np.ndarray`` without
            ``sinus_affine`` is refused fail-closed with ``SinusError``. Used to
            verify that the measured bone exit along ``axis_lps`` faces the sinus.
        vol: Reference CBCT ``Volume`` providing voxel->LPS affine and spacing.
        site_lps: Site coordinate ``(x, y, z)`` in ``CBCT_LPS`` (mm) near/on the
            alveolar crest (or subcrestally inside subantral bone).
        axis_lps: Unit direction vector ``(dx, dy, dz)`` in ``CBCT_LPS`` pointing
            from crestal bone toward the maxillary sinus.
        error_budget_mm: Mandatory non-negative error budget in mm (no default).
        bone_affine: Explicit 4x4 affine for ``bone_mask``. REQUIRED when
            ``bone_mask`` is a bare ``np.ndarray`` (omitting it raises
            ``SinusError`` fail-closed). If provided alongside a ``LabelMap`` /
            ``.affine`` object, MUST match both ``bone_mask.affine`` and
            ``vol.affine``.
        sinus_affine: Explicit 4x4 affine for ``sinus_floor_or_cavity_mask``.
            REQUIRED when ``sinus_floor_or_cavity_mask`` is a bare ``np.ndarray``
            (omitting it raises ``SinusError`` fail-closed). If provided alongside
            a ``LabelMap`` / ``.affine`` object, MUST match both
            ``sinus_floor_or_cavity_mask.affine`` and ``vol.affine``.
        step_mm: Ray sampling step size in mm (default ``0.05`` mm).

    Returns:
        ``ResidualBoneHeightResult`` in ``CBCT_LPS`` (mm).

    Raises:
        SinusError: Fail closed if either mask is a bare ``np.ndarray`` without
            an explicit affine (``bone_affine`` / ``sinus_affine``), is empty, has
            wrong shape/dtype, or has a mismatched affine (including same-shape
            masks with flipped or shifted affines), if ``site_lps`` is outside FOV
            or the ray traverses bone without reaching ``sinus_floor_or_cavity_mask``,
            if ``axis_lps`` is ``None``, non-unit, or non-finite, or if
            ``error_budget_mm`` is missing, ``None``, ``bool``, non-finite, or
            negative. Wraps ``GeometryError`` with ``__cause__`` preserved.
    """
    vol_data, aff, _spacing = _validate_volume(vol)
    vol_shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))

    bone_arr, bone_source = _unpack_and_validate_mask(
        bone_mask,
        vol_shape,
        aff,
        "bone_mask",
        explicit_affine=bone_affine,
        affine_name="bone_affine",
    )
    seg_air_thr: float | None = None
    seg_bounds_kji: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None
    seg_pre_faces: tuple[str, ...] = ()
    if isinstance(sinus_floor_or_cavity_mask, SinusSegmentationResult):
        seg_air_thr = float(sinus_floor_or_cavity_mask.air_threshold)
        raw_b = sinus_floor_or_cavity_mask.provenance.get("roi_voxel_bounds_kji")
        if isinstance(raw_b, tuple) and len(raw_b) == 3:
            seg_bounds_kji = raw_b
        raw_faces = sinus_floor_or_cavity_mask.provenance.get("sinus_fov_faces")
        if isinstance(raw_faces, (tuple, list)):
            seg_pre_faces = tuple(str(f) for f in raw_faces)
        sinus_mask_in: object = LabelMap(
            sinus_floor_or_cavity_mask.air_mask, sinus_floor_or_cavity_mask.affine
        )
    else:
        sinus_mask_in = sinus_floor_or_cavity_mask

    sinus_arr, sinus_source = _unpack_and_validate_mask(
        sinus_mask_in,
        vol_shape,
        aff,
        "sinus_floor_or_cavity_mask",
        explicit_affine=sinus_affine,
        affine_name="sinus_affine",
    )
    _check_finite_under_mask(vol_data, bone_arr, "bone_mask")
    _check_finite_under_mask(vol_data, sinus_arr, "sinus_floor_or_cavity_mask")

    sinus_fov = _audit_connected_air_fov(
        vol_data,
        aff,
        sinus_arr,
        air_threshold=seg_air_thr,
        bone_mask=bone_arr,
        initial_bounds_kji=seg_bounds_kji,
    )
    if seg_pre_faces and not sinus_fov.truncated:
        sinus_fov = SinusFovAudit(seg_pre_faces)
    bone_fov = audit_sinus_fov(LabelMap(bone_arr, aff))
    inward = _validate_finite_float(inward_p95_mm, "inward_p95_mm")
    if inward < 0.0:
        raise SinusError("inward_p95_mm must be >= 0")
    site_tuple = _validate_vec3(site_lps, "site_lps")
    _, axis_unit = _validate_unit_vector(axis_lps, "axis_lps")
    budget = _validate_finite_float(error_budget_mm, "error_budget_mm")
    if budget < 0.0:
        raise SinusError(f"error_budget_mm must be >= 0, got {budget}")

    step = _validate_finite_float(step_mm, "step_mm")
    if step <= 0.0:
        raise SinusError(f"step_mm must be > 0, got {step}")

    site_vec = np.array(site_tuple, dtype=np.float64)
    rho_dir = directional_voxel_half_extent_mm(aff, axis_unit)

    # Cancel ||t|| = 1000 mm translation before axial trace and restore LPS offsets after.
    t_aff = aff[:3, 3].copy()
    aff_zero = aff.copy()
    aff_zero[:3, 3] = 0.0
    vol_zero = Volume(
        data=vol_data, affine=aff_zero, spacing=vol.spacing, series_uid=vol.series_uid
    )
    site_rel = site_vec - t_aff

    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            trace = _trace_axial_bone_height(
                bone_arr,
                sinus_arr,
                vol_zero,
                site_rel,
                axis_unit,
                error_budget_mm=budget,
                structure_name="maxillary_sinus",
                step_mm=step,
                walk_back_to_crest=True,
                stop_at_struct_entry=False,
            )
    except GeometryError as exc:
        raise SinusError(str(exc)) from exc

    crest_pt_lps = (
        float(trace.crest_point_lps[0] + t_aff[0]) + 0.0,
        float(trace.crest_point_lps[1] + t_aff[1]) + 0.0,
        float(trace.crest_point_lps[2] + t_aff[2]) + 0.0,
    )
    floor_pt_lps = (
        float(trace.end_point_lps[0] + t_aff[0]) + 0.0,
        float(trace.end_point_lps[1] + t_aff[1]) + 0.0,
        float(trace.end_point_lps[2] + t_aff[2]) + 0.0,
    )

    run = None
    interior_run = None
    # The skull can extend beyond the scan far from this site. The axial
    # trace checks the local bone boundaries. Keep skull contact as provenance.
    if not sinus_fov.truncated:
        t_win = _nearest_bone_window_start(bone_arr, aff, site_vec, axis_unit, float(trace.t_crest_mm))
        run = _certified_bone_run(bone_arr, aff, site_vec, axis_unit, t_win, trace.t_bone_exit_mm)
        interior_run = _ray_certified_interior_run(
            bone_arr, aff, site_vec, axis_unit, float(trace.t_crest_mm), float(trace.t_bone_exit_mm)
        )
    cert_floor_pt: tuple[float, float, float] | None = None
    cert_span_mm = 0.0
    if interior_run is not None and (interior_run[1] - interior_run[0]) > 1e-9:
        cert_span_mm = float(max(0.0, (interior_run[1] - interior_run[0]) - 1e-9))
        end_int = site_vec + interior_run[1] * axis_unit
        cert_floor_pt = (float(end_int[0]) + 0.0, float(end_int[1]) + 0.0, float(end_int[2]) + 0.0)
    if run is None:
        lb_mm = None
        lb_after = None
        lb_pt = None
        rbh_stat = RBH_STATUS_UNKNOWN
        lb_prov: dict[str, Any] = {
            "rbh_lower_bound_certified": False,
            # K11h (Owner A, 10/12): UNKNOWN is an explicit state, never 0 and never ``rbh_mm``.
            "rbh_status": RBH_STATUS_UNKNOWN,
            "rbh_unknown_reason": ("Mask xoang chạm biên FOV, cần bác sĩ đo tay xác nhận"
                                   if sinus_fov.truncated else RBH_UNKNOWN_REASON),
            "rbh_display_uncertified": True,
        }
    else:
        # 1e-9 mm margin absorbs float noise in the exact cell-plane crossings.
        lb_mm = float(max(0.0, (run[1] - run[0]) - 1e-9))
        lb_after = float(lb_mm - budget - inward)
        end_lb = site_vec + run[1] * axis_unit
        lb_pt = (float(end_lb[0]) + 0.0, float(end_lb[1]) + 0.0, float(end_lb[2]) + 0.0)
        cert_floor_pt = lb_pt
        cert_span_mm = lb_mm
        rbh_stat = RBH_STATUS_CERTIFIED
        lb_prov = {
            "rbh_lower_bound_certified": True,
            "rbh_status": RBH_STATUS_CERTIFIED,
            "t_lower_bound_start_mm": float(run[0]),
            "t_lower_bound_end_mm": float(run[1]),
            "lower_bound_model": "union of voxel cells with all 8 corner centres in bone_mask",
        }

    disc_mm = float(min(float(trace.discretization_mm), float(rho_dir)))
    gap_mm = float(max(0.0, trace.struct_contact_t_mm - trace.t_end_mm))
    rbh_readiness = _compose_readiness_metrics(
        aff,
        bone_voxel_count=int(np.count_nonzero(bone_arr)),
        sinus_voxel_count=int(np.count_nonzero(sinus_arr)),
        truncated_sinus=sinus_fov.truncated,
        truncated_bone=bone_fov.truncated,
        fov_truncated_face_count=len(sinus_fov.touched_faces),
        rbh_status=rbh_stat,
        rbh_lower_bound_mm=lb_mm,
        rbh_display_mm=float(trace.height_mm),
        rbh_discretization_mm=disc_mm,
        sinus_gap_mm=gap_mm,
    )
    return ResidualBoneHeightResult(
        rbh_lower_bound_mm=lb_mm,
        rbh_lower_bound_after_budget_mm=lb_after,
        sinus_floor_lower_bound_point_lps=lb_pt,
        rbh_mm=trace.height_mm,
        rbh_after_budget_mm=trace.height_after_budget_mm - inward,
        error_budget_mm=trace.error_budget_mm,
        discretization_mm=disc_mm,
        crest_point_lps=crest_pt_lps,
        sinus_floor_point_lps=floor_pt_lps,
        site_lps=site_tuple,
        axis_lps=(float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])),
        provenance={
            "frame": "CBCT_LPS",
            "units": "mm",
            "step_mm": step,
            "directional_discretization_mm": rho_dir,
            "isotropic_max_half_voxel_mm": float(trace.discretization_mm),
            "discretization_model": "min(0.5*max_axis_spacing, 0.5*||A^T u||_1) 1D ray bound; K11 8-corner cell certification remains strict",
            "t_crest_mm": trace.t_crest_mm,
            "t_sinus_floor_mm": trace.t_end_mm,
            "sinus_contact_t_mm": trace.struct_contact_t_mm,
            "sinus_gap_mm": gap_mm,
            "bone_mask_source": bone_source,
            "sinus_mask_source": sinus_source,
            "truncated_sinus": sinus_fov.truncated,
            "truncated_bone": bone_fov.truncated,
            "sinus_fov_faces": sinus_fov.touched_faces,
            "bone_fov_faces": bone_fov.touched_faces,
            "inward_p95_mm": inward,
            "ray_has_certified_bone_cell": cert_floor_pt is not None,
            "ray_certified_bone_span_mm": cert_span_mm,
            "ray_certified_floor_point_lps": cert_floor_pt,
            "sinus_readiness_metrics": rbh_readiness.as_dict(),
            **lb_prov,
        },
    )


def implant_sinus_protrusion_mm(
    rbh_result: ResidualBoneHeightResult | None,
    platform_lps: tuple[float, float, float] | np.ndarray,
    axis_lps: tuple[float, float, float] | np.ndarray,
    length_mm: float,
    *,
    radius_mm: float | None = None,
    bone_mask: np.ndarray | Any | None = None,
    vol: Volume | None = None,
    bone_affine: np.ndarray | None = None,
) -> float | None:
    """Compute implant apex protrusion past the bony maxillary sinus floor (mm).

    Safety invariants (V2-56 / S-1):
    1. **Lateral-offset & cylinder geometry guard:** A 1D RBH ray at ``rbh_result.site_lps``
       is valid ONLY along that exact ray (``||(I - a a^T)(platform_lps - site_lps)|| <= 1e-3`` mm)
       and zero radius. If ``platform_lps`` is laterally offset from ``site_lps`` or finite
       ``radius_mm > 0`` is requested, 3D ``bone_mask`` + ``vol`` MUST be provided (delegating
       to :func:`implant_sinus_first_floor_protrusion_upper_bound_mm`); otherwise ``SinusError``
       is raised fail-closed (never returning a false-safe ``0.0`` on a sloping sinus floor).
    2. **No false-safe ``0.0`` on uncertified RBH:** When ``rbh_result.rbh_lower_bound_mm`` is
       ``None`` (``rbh_status == 'UNKNOWN'``), returns ``None`` whenever the ray has no certified
       8-corner bone interval (e.g. 1-slice thick anisotropic CBCT bone) or whenever ``length_mm``
       reaches beyond the certified bony floor interval into the uncertified floor boundary cell.
    3. **Certified RBH uses the K11 lower-bound floor (Wave19-Geom):** when
       ``rbh_lower_bound_mm`` is set, the apex is measured against
       ``min(t_floor_display, t_floor_lower_bound)`` along ``axis_lps`` (conservative, never
       smaller than the display-floor value); a missing ``sinus_floor_lower_bound_point_lps``
       returns ``None``.
    """
    platform_tuple = _validate_vec3(platform_lps, "platform_lps")
    axis_tuple, axis_unit = _validate_unit_vector(axis_lps, "axis_lps")

    length = _validate_finite_float(length_mm, "length_mm")
    if length <= 0.0:
        raise SinusError(f"length_mm must be > 0, got {length}")

    rad_val: float | None = None
    if radius_mm is not None:
        rad_val = _validate_finite_float(radius_mm, "radius_mm")
        if rad_val < 0.0:
            raise SinusError(f"radius_mm must be >= 0, got {rad_val}")

    if rbh_result is None:
        return None
    if not isinstance(rbh_result, ResidualBoneHeightResult):
        raise SinusError(
            f"rbh_result: expected ResidualBoneHeightResult or None, got {type(rbh_result).__name__}"
        )

    if rbh_result.provenance.get("truncated_sinus"):
        return None
    rbh_val = _validate_finite_float(rbh_result.rbh_mm, "rbh_result.rbh_mm")
    if rbh_val <= 0.0:
        raise SinusError(f"rbh_result.rbh_mm must be > 0, got {rbh_val}")
    _validate_vec3(rbh_result.crest_point_lps, "rbh_result.crest_point_lps")
    site_tuple = _validate_vec3(rbh_result.site_lps, "rbh_result.site_lps")
    floor_tuple = _validate_vec3(
        rbh_result.sinus_floor_point_lps, "rbh_result.sinus_floor_point_lps"
    )
    _, rbh_axis_unit = _validate_unit_vector(rbh_result.axis_lps, "rbh_result.axis_lps")

    axis_dot = float(np.dot(axis_unit, rbh_axis_unit))
    if not math.isfinite(axis_dot) or axis_dot < _PROTRUSION_AXIS_ALIGN_MIN_DOT:
        raise SinusError(
            f"axis_lps is not aligned with rbh_result.axis_lps "
            f"(dot={axis_dot:.6f} < {_PROTRUSION_AXIS_ALIGN_MIN_DOT})"
        )

    if (bone_mask is None) != (vol is None):
        raise SinusError("bone_mask and vol must both be provided together for 3D cylinder check")
    if bone_mask is not None and vol is not None:
        return implant_sinus_first_floor_protrusion_upper_bound_mm(
            bone_mask,
            vol,
            platform_lps=platform_tuple,
            axis_lps=axis_tuple,
            length_mm=length,
            radius_mm=0.0 if rad_val is None else rad_val,
            bone_affine=bone_affine,
        )
    if rad_val is not None and rad_val > 0.0:
        raise SinusError(
            "radius_mm > 0 requires bone_mask and vol to certify 3D implant cylinder geometry"
        )

    platform_vec = np.array(platform_tuple, dtype=np.float64)
    site_vec = np.array(site_tuple, dtype=np.float64)
    d_site = platform_vec - site_vec
    d_perp = float(np.linalg.norm(d_site - float(np.dot(d_site, rbh_axis_unit)) * rbh_axis_unit))
    if not math.isfinite(d_perp) or d_perp > _PROTRUSION_MAX_LATERAL_OFFSET_MM:
        raise SinusError(
            f"platform_lps is laterally offset by {d_perp:.4f} mm "
            f"(> {_PROTRUSION_MAX_LATERAL_OFFSET_MM} mm) from rbh_result.site_lps — "
            "1D RBH ray cannot certify a sloping sinus floor at an offset site; "
            "pass bone_mask, vol, and radius_mm or call "
            "implant_sinus_first_floor_protrusion_upper_bound_mm"
        )

    # S-1 (AUDIT-V256): Even when platform == site and dot(axis, rbh_axis) >= 0.999
    # (e.g. 2.5 deg tilt), the apex at `platform + length * axis` diverges laterally
    # by `length * sin(alpha)` (0.51 mm at 2.5 deg, L=11.7 mm!) from the measured 1D RBH ray.
    # Never report a false-safe 0.0 mm or uncertified 1D projection when the apex leaves the ray.
    apex_vec = platform_vec + length * axis_unit
    d_apex = apex_vec - site_vec
    d_apex_perp = float(
        np.linalg.norm(d_apex - float(np.dot(d_apex, rbh_axis_unit)) * rbh_axis_unit)
    )
    if not math.isfinite(d_apex_perp) or d_apex_perp > _PROTRUSION_MAX_LATERAL_OFFSET_MM:
        return None

    floor_vec = np.array(floor_tuple, dtype=np.float64)
    t_floor = float(np.dot(floor_vec - platform_vec, axis_unit))

    # Fail-closed guard when K11 lower bound is uncertified (UNKNOWN):
    is_uncertified = rbh_result.rbh_lower_bound_mm is None and (
        rbh_result.provenance.get("rbh_status") == RBH_STATUS_UNKNOWN
        or rbh_result.provenance.get("rbh_lower_bound_certified") is False
    )
    if is_uncertified:
        cert_floor_raw = rbh_result.sinus_floor_lower_bound_point_lps
        if cert_floor_raw is None:
            cert_floor_raw = rbh_result.provenance.get("ray_certified_floor_point_lps")
        if cert_floor_raw is None:
            return None
        cert_floor_vec = np.array(
            _validate_vec3(cert_floor_raw, "ray_certified_floor_point_lps"), dtype=np.float64
        )
        t_floor_cert = float(np.dot(cert_floor_vec - platform_vec, axis_unit))
        if length <= t_floor and length > (t_floor_cert - d_apex_perp - 1e-9):
            return None
    elif (
        rbh_result.rbh_lower_bound_mm is not None
        or rbh_result.provenance.get("rbh_status") == RBH_STATUS_CERTIFIED
    ):
        # Wave19-Geom R2 (P3-1): a hand-built result claiming CERTIFIED with no lower bound is
        # contradictory, and a NaN/inf/bool lower bound is not a bound: fail closed (None) instead
        # of falling back to the display floor.
        if rbh_result.rbh_lower_bound_mm is None:
            return None
        try:
            _validate_finite_float(rbh_result.rbh_lower_bound_mm, "rbh_result.rbh_lower_bound_mm")
        except SinusError:
            return None
        # Wave19-Geom (Audit part 2, P2-1): the certified path must not measure against the
        # DISPLAY floor (``rbh_mm`` may exceed the true height by ~one voxel step). Use the K11
        # proven floor on the measurement ray: protrusion = L - min(t_floor, t_floor_cert).
        # Missing / invalid lower-bound point -> fail closed (None), never a false-safe 0.0.
        lb_floor_raw = rbh_result.sinus_floor_lower_bound_point_lps
        if lb_floor_raw is None:
            return None
        lb_floor_vec = np.array(
            _validate_vec3(lb_floor_raw, "rbh_result.sinus_floor_lower_bound_point_lps"),
            dtype=np.float64,
        )
        t_floor_lb = float(np.dot(lb_floor_vec - platform_vec, axis_unit))
        if not math.isfinite(t_floor_lb):
            return None
        t_floor = min(t_floor, t_floor_lb)

    protrusion = float(max(0.0, length - t_floor))
    if not math.isfinite(protrusion):
        raise SinusError("Computed non-finite sinus protrusion — fail closed")
    return protrusion + 0.0


def _cylinder_certified_runs(
    bone_mask: np.ndarray | Any,
    vol: Volume,
    *,
    platform_lps: tuple[float, float, float] | np.ndarray,
    axis_lps: tuple[float, float, float] | np.ndarray,
    length_mm: float,
    radius_mm: float,
    bone_affine: np.ndarray | None = None,
) -> tuple[list[tuple[float, float]], float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Maximal axial intervals ``[a, b]`` (mm from the platform) on which the WHOLE implant
    cylinder cross-section lies in certified bone (K11 proof, see ``docs/knowledge/K11.md`` s4b).

    Returns ``(runs, rho, bone_arr, aff, p0, axis_unit, length, radius)`` with ``runs`` sorted.
    Raises ``SinusError`` for invalid inputs / cylinder (padded by ``rho``) outside the FOV.
    """
    vol_data, aff, _sp = _validate_volume(vol)
    shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))
    bone_arr, _src = _unpack_and_validate_mask(
        bone_mask, shape, aff, "bone_mask", explicit_affine=bone_affine, affine_name="bone_affine"
    )
    _check_finite_under_mask(vol_data, bone_arr, "bone_mask")
    p0 = np.array(_validate_vec3(platform_lps, "platform_lps"), dtype=np.float64)
    ax = np.array(_validate_vec3(axis_lps, "axis_lps"), dtype=np.float64)
    nrm = float(np.linalg.norm(ax))
    if abs(nrm - 1.0) > _AXIS_UNIT_TOL:
        raise SinusError(f"axis_lps must be a unit vector, got norm={nrm:.6g}")
    ax = ax / nrm
    length = _validate_finite_float(length_mm, "length_mm")
    radius = _validate_finite_float(radius_mm, "radius_mm")
    if length <= 0.0 or radius < 0.0:
        raise SinusError("length_mm must be > 0 and radius_mm >= 0")
    lin = aff[:3, :3]
    rho = 0.5 * max(
        float(np.linalg.norm(lin @ np.array([1.0, sy, sz])))
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    )
    pad = radius + 2.0 * rho  # K11g: window of _first_floor_alternation reaches cell CORNERS (2 rho)
    inv = np.linalg.inv(aff)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        c0_ijk = inv[:3, :3] @ (p0 - aff[:3, 3])
        c1_ijk = c0_ijk + length * (inv[:3, :3] @ ax)
    # Exact SO(3)/SE(3)-invariant index radius of an Euclidean ball of radius `pad`:
    delta_ijk = pad * np.linalg.norm(inv[:3, :3], axis=1)
    lo_f = np.minimum(c0_ijk, c1_ijk) - delta_ijk
    hi_f = np.maximum(c0_ijk, c1_ijk) + delta_ijk
    lo_i = np.floor(lo_f + 1e-12).astype(np.int64) - 1
    hi_i = np.ceil(hi_f - 1e-12).astype(np.int64) + 1
    maxc = np.array([shape[2] - 2, shape[1] - 2, shape[0] - 2])  # i, j, k
    if np.any(lo_i < 0) or np.any(hi_i > maxc):
        raise SinusError("implant cylinder leaves the FOV — cannot certify bone, fail closed")
    ni_, nj_, nk_ = (int(hi_i[0] - lo_i[0] + 1), int(hi_i[1] - lo_i[1] + 1), int(hi_i[2] - lo_i[2] + 1))
    if ni_ * nj_ * nk_ > 60_000_000:
        raise SinusError("implant cylinder bounding region too large — fail closed")
    good = np.ones((nk_, nj_, ni_), dtype=bool)
    for off in range(8):
        good &= bone_arr[
            lo_i[2] + ((off >> 2) & 1) : lo_i[2] + ((off >> 2) & 1) + nk_,
            lo_i[1] + ((off >> 1) & 1) : lo_i[1] + ((off >> 1) & 1) + nj_,
            lo_i[0] + (off & 1) : lo_i[0] + (off & 1) + ni_,
        ]
    bk, bj, bi = np.nonzero(~good)
    c_ijk = np.stack([bi + lo_i[0] + 0.5, bj + lo_i[1] + 0.5, bk + lo_i[2] + 0.5], axis=1)
    d = (aff[:3, :3] @ (c_ijk - c0_ijk[None, :]).T).T
    w = d @ ax
    rd = np.linalg.norm(d - w[:, None] * ax[None, :], axis=1)
    # S-3 (AUDIT-V256): Conservative one-sided inclusion margin `_CELL_TOUCH_EPS_MM` prevents
    # 1-ULP boundary flips at grazing contact `rd == radius + rho` under SE(3) rigid transforms.
    rel = (
        (rd <= radius + rho + _CELL_TOUCH_EPS_MM)
        & (w + rho + _CELL_TOUCH_EPS_MM > 0.0)
        & (w - rho - _CELL_TOUCH_EPS_MM < length)
    )
    ivl_lo = np.maximum(0.0, w[rel] - rho)
    ivl_hi = np.minimum(length, w[rel] + rho)
    order = np.argsort(ivl_lo)
    ivl_lo, ivl_hi = ivl_lo[order], ivl_hi[order]
    cur = 0.0
    runs: list[tuple[float, float]] = []
    for lo_v, hi_v in zip(ivl_lo, ivl_hi):
        if lo_v > cur:
            runs.append((cur, float(lo_v)))  # gap [cur, lo_v]: whole cylinder certified bone
        cur = max(cur, float(hi_v))
    if cur < length:
        runs.append((cur, length))
    return runs, float(rho), bone_arr, aff, p0, ax, length, radius


def implant_sinus_protrusion_upper_bound_mm(
    bone_mask: np.ndarray | Any,
    vol: Volume,
    *,
    platform_lps: tuple[float, float, float] | np.ndarray,
    axis_lps: tuple[float, float, float] | np.ndarray,
    length_mm: float,
    radius_mm: float,
    bone_affine: np.ndarray | None = None,
) -> float:
    """PROVEN upper bound of the implant length NOT enclosed by certified bone, mm.

    Semantics: ``result = length - (total axial length on which the whole cylinder
    cross-section lies in certified bone)``. It is >= the part of the implant outside true
    bone, hence >= the apex protrusion into the sinus when the space coronal to the floor is
    air (any uncertified axial span, wherever it is, counts as "possibly outside bone").
    It is NOT a bound on the protrusion past the FIRST sinus floor when a thin bone layer,
    a cavity and more bone follow each other along the axis: for lift-height decisions use
    :func:`implant_sinus_first_floor_protrusion_upper_bound_mm` (K11b).

    Measured on the IMPLANT's own solid cylinder (``platform_lps``, unit ``axis_lps``,
    ``length_mm``, ``radius_mm``), independent of any RBH ray: no lateral-offset or
    axis-alignment tolerance is needed (K11R F1/F2). Certification (K11 assumption G): a
    closed voxel cell with all 8 corner centres in ``bone_mask`` lies in true bone; a cell
    not certified ("bad") is assumed able to touch the cylinder if its centre is within
    ``radius + rho`` of the axis (``rho`` = half the longest cell diagonal) and blocks axial
    span ``w +/- rho`` (see ``docs/knowledge/K11.md``).

    Raises ``SinusError`` (fail closed) for invalid inputs, a cylinder (padded by ``rho``)
    leaving the FOV, or no certified bone interval on the cylinder.
    """
    runs, _rho, _arr, _aff, _p0, _ax, length, _r = _cylinder_certified_runs(
        bone_mask,
        vol,
        platform_lps=platform_lps,
        axis_lps=axis_lps,
        length_mm=length_mm,
        radius_mm=radius_mm,
        bone_affine=bone_affine,
    )
    certified = float(sum(b - a for a, b in runs))
    if certified <= 1e-9:
        raise SinusError("no certified bone interval on the implant cylinder — fail closed")
    out = float(max(0.0, length - (certified - 1e-9)))
    if not math.isfinite(out):
        raise SinusError("Computed non-finite sinus protrusion bound — fail closed")
    return out + 0.0


def _first_floor_alternation(
    bone_arr: np.ndarray,
    aff: np.ndarray,
    p0: np.ndarray,
    ax: np.ndarray,
    radius: float,
    t_max: float,
    rho: float,
    spacing_min: float,
) -> bool:
    """True when the padded cylinder may hide a FIRST floor before ``t_max`` (K11c, fixed K11g).

    Voxel-centre criterion (no probe lines, so no step-edge can fall between lines). The centres
    that can influence an axis line are the 8 CORNER centres of every lattice cell the line
    passes through (the K11 certification unit). A line point ``x`` with axial ``w in [0, t_max]``
    lies in a cell whose corners are up to one cell diagonal (``2*rho``) away, so the window is:
    lateral distance <= ``radius + 2*rho`` and ``w in [-2*rho, t_max + 2*rho]`` (K11c used
    ``radius + rho`` and ``[-rho, t_max)``, which dropped the centre row directly behind the
    platform: Codex2 cases 1/2). Return True iff there is a bone centre ``b`` and a non-bone
    centre ``n`` with ``w_n >= w_b`` (ties count: a bone and an air centre at the same ``w`` on
    a vertical wall hide a transition, Codex2 case 2) whose perpendicular (lateral) separation
    is <= ``2*rho``, i.e. some axis-parallel line can meet the cell corners of ``b`` and, at
    least as deep, those of ``n``.
    Centres of the window outside the array cannot be assessed -> True (fail towards L).
    ``spacing_min`` is unused (kept for the call signature).
    """
    from scipy.spatial import cKDTree

    inv = np.linalg.inv(aff)
    pad = radius + 2.0 * rho
    w_lo, w_hi = -2.0 * rho, t_max + 2.0 * rho
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p0_ijk = inv[:3, :3] @ (p0 - aff[:3, 3])
        d_ax_ijk = inv[:3, :3] @ ax
        e0_ijk = p0_ijk + w_lo * d_ax_ijk
        e1_ijk = p0_ijk + w_hi * d_ax_ijk
    delta_ijk = pad * np.linalg.norm(inv[:3, :3], axis=1)
    lo_f = np.minimum(e0_ijk, e1_ijk) - delta_ijk
    hi_f = np.maximum(e0_ijk, e1_ijk) + delta_ijk
    nk, nj, ni = bone_arr.shape
    lo = np.maximum(np.floor(lo_f + 1e-12).astype(np.int64) - 1, 0)
    hi = np.minimum(np.ceil(hi_f - 1e-12).astype(np.int64) + 1, [ni - 1, nj - 1, nk - 1])
    if np.any(hi < lo):
        return True  # cannot evaluate -> fail towards L
    ii, jj, kk = np.meshgrid(
        np.arange(lo[0], hi[0] + 1), np.arange(lo[1], hi[1] + 1), np.arange(lo[2], hi[2] + 1),
        indexing="ij",
    )
    ii, jj, kk = ii.ravel(), jj.ravel(), kk.ravel()
    ijk_pts = np.stack([ii, jj, kk], 0).astype(np.float64)
    d = (aff[:3, :3] @ (ijk_pts - p0_ijk[:, None])).T
    w = d @ ax
    helper = np.array([1.0, 0.0, 0.0]) if abs(float(ax[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ax, helper)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    lat = np.stack([d @ u, d @ v], axis=1)
    rd = np.linalg.norm(lat, axis=1)
    sel = (
        (rd <= pad + _CELL_TOUCH_EPS_MM)
        & (w >= w_lo - _CELL_TOUCH_EPS_MM)
        & (w <= w_hi + _CELL_TOUCH_EPS_MM)
    )
    if not bool(sel.any()):
        return False
    b = bone_arr[kk[sel], jj[sel], ii[sel]]
    if not bool(b.any()) or bool(b.all()):
        return False
    ws, ls = w[sel], lat[sel]
    wb, lb = ws[b], ls[b]
    wn, ln = ws[~b], ls[~b]
    cand = wn >= wb.min() - 1e-9
    if not bool(cand.any()):
        return False
    wn, ln = wn[cand], ln[cand]
    tree = cKDTree(lb)
    for q in range(0, wn.size, 256):
        neigh = tree.query_ball_point(ln[q : q + 256], 2.0 * rho + 1e-9)
        for t_i, idxs in enumerate(neigh):
            if idxs and float(wb[idxs].min()) <= float(wn[q + t_i]) + 1e-9:
                return True
    return False


def _mixed_cell_chain(
    bone_arr: np.ndarray,
    aff: np.ndarray,
    p0: np.ndarray,
    ax: np.ndarray,
    radius: float,
    t_max: float,
    rho: float,
) -> bool:
    """True when an axis-parallel line of the padded cylinder may cross TWO or more mixed cells
    (K11h, closing rule: ANY mixed cell in the window -> True) on ``w in [-2*rho, t_max + 2*rho]``.

    A mixed cell (some corner centre bone, some not) may contain a lateral wall. K11b..K11g
    inferred bone continuity from the axial ORDER of the corner centres, which does not see a
    line leaving the bone sideways through such a wall (Codex2 K11g cases 1-3). The data cannot
    exclude it (assumption G only certifies all-bone cells), so a line that traverses a chain of
    mixed cells is not certifiable: the caller fails closed (``L``). Necessary condition for one
    axis-parallel line to meet two cells: cell centres within ``2*rho`` laterally; ordered by
    centre ``w`` (strictly increasing, so side-by-side cells of one layer under an axis-aligned
    axis do not count). Cells outside the array cannot be assessed -> True.
    """
    from scipy.spatial import cKDTree  # noqa: F401

    inv = np.linalg.inv(aff)
    pad = radius + 2.0 * rho
    w_lo, w_hi = -2.0 * rho, t_max + 2.0 * rho
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        p0_ijk = inv[:3, :3] @ (p0 - aff[:3, 3])
        d_ax_ijk = inv[:3, :3] @ ax
        e0_ijk = p0_ijk + w_lo * d_ax_ijk
        e1_ijk = p0_ijk + w_hi * d_ax_ijk
    delta_ijk = pad * np.linalg.norm(inv[:3, :3], axis=1)
    lo_f = np.minimum(e0_ijk, e1_ijk) - delta_ijk
    hi_f = np.maximum(e0_ijk, e1_ijk) + delta_ijk
    nk, nj, ni = bone_arr.shape
    lo = np.maximum(np.floor(lo_f + 1e-12).astype(np.int64) - 1, 0)
    hi = np.minimum(np.ceil(hi_f - 1e-12).astype(np.int64) + 1, [ni - 1, nj - 1, nk - 1])
    if np.any(hi < lo + 1):
        return True
    sub = bone_arr[lo[2] : hi[2] + 1, lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
    cnt = np.zeros(tuple(np.array(sub.shape) - 1), dtype=np.int64)
    for off in range(8):
        cnt += sub[
            (off >> 2) & 1 : sub.shape[0] - 1 + ((off >> 2) & 1),
            (off >> 1) & 1 : sub.shape[1] - 1 + ((off >> 1) & 1),
            off & 1 : sub.shape[2] - 1 + (off & 1),
        ]
    kk, jj, ii = np.nonzero((cnt > 0) & (cnt < 8))
    if kk.size == 0:
        return False
    cen = np.stack([ii + lo[0] + 0.5, jj + lo[1] + 0.5, kk + lo[2] + 0.5], 0)
    d = (aff[:3, :3] @ (cen - p0_ijk[:, None])).T
    w = d @ ax
    helper = np.array([1.0, 0.0, 0.0]) if abs(float(ax[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ax, helper)
    u /= np.linalg.norm(u)
    v = np.cross(ax, u)
    lat = np.stack([d @ u, d @ v], axis=1)
    sel = (
        (np.linalg.norm(lat, axis=1) <= radius + 2.0 * rho + _CELL_TOUCH_EPS_MM)
        & (w >= w_lo - _CELL_TOUCH_EPS_MM)
        & (w <= w_hi + _CELL_TOUCH_EPS_MM)
    )
    return bool(sel.any())


def implant_sinus_first_floor_protrusion_upper_bound_mm(
    bone_mask: np.ndarray | Any,
    vol: Volume,
    *,
    platform_lps: tuple[float, float, float] | np.ndarray,
    axis_lps: tuple[float, float, float] | np.ndarray,
    length_mm: float,
    radius_mm: float,
    bone_affine: np.ndarray | None = None,
) -> float:
    """PROVEN upper bound (mm) of the implant apex protrusion past the FIRST sinus floor (K11b).

    Same semantics as :func:`implant_sinus_protrusion_mm` (``L - t_floor``, ``t_floor`` =
    axial position where the first bone run from the crest ends) but a bound valid for the
    whole implant cylinder: ``result = L - t_c`` with ``t_c`` = end of the FIRST axial run on
    which the whole cross-section is certified bone, provided that run is "crest-continuous".
    Then every point of the cylinder lies in bone up to ``t_c``, so the first floor is at
    ``>= t_c`` and ``protrusion <= L - t_c``.

    Crest-continuity: the span before the first certified run (air above the crest, crestal
    boundary cells that are not 8-bone, sloped crest) is accepted ONLY if no line parallel to
    the axis (centre + 8 points on the cylinder surface) shows bone -> non-bone -> bone
    (nearest-voxel occupancy sampled every ``0.2 * min(spacing)``, no length threshold). Otherwise a thin
    bone layer + cavity + bone may hide a first floor in the uncertified span, and the
    function returns ``t_c = 0``, i.e. ``length_mm`` (fail towards MORE lift, never less).
    Hand-built proofs: thin layer-cavity-bone => ``result = L`` (>= ``L - t_first_floor``);
    ordinary slab => ``L - t_c`` with ``t_c`` ~ floor minus <~ 2*rho.
    Assumption (documented limit): layers/cavities thinner than ~one cell are invisible to
    the mask (K11 assumption G). No certified run at all, a cylinder outside the FOV or
    invalid inputs => ``SinusError`` (fail closed).
    """
    runs, rho, bone_arr, aff, p0, ax, length, radius = _cylinder_certified_runs(
        bone_mask,
        vol,
        platform_lps=platform_lps,
        axis_lps=axis_lps,
        length_mm=length_mm,
        radius_mm=radius_mm,
        bone_affine=bone_affine,
    )
    runs = [(a, b) for a, b in runs if b - a > 1e-9]
    if not runs:
        raise SinusError("no certified bone interval on the implant cylinder — fail closed")
    a0, b0 = runs[0]
    spacing_min = float(min(np.linalg.norm(aff[:3, k]) for k in range(3)))
    if a0 > 1e-9 and (
        _first_floor_alternation(bone_arr, aff, p0, ax, radius, min(length, a0), rho, spacing_min)
        or _mixed_cell_chain(bone_arr, aff, p0, ax, radius, min(length, a0), rho)
    ):
        out = float(length)
    elif b0 >= length - 1e-12:
        out = 0.0  # certified bone over the whole implant length: nothing protrudes
    else:
        out = float(max(0.0, length - (b0 - 1e-9)))
    if not math.isfinite(out):
        raise SinusError("Computed non-finite sinus protrusion bound — fail closed")
    return out + 0.0


def sinus_lift_dome(
    bone_mask: np.ndarray | Any,
    sinus_floor_or_cavity_mask: np.ndarray | Any,
    vol: Volume,
    *,
    site_lps: tuple[float, float, float] | np.ndarray,
    axis_lps: tuple[float, float, float] | np.ndarray,
    elevation_height_mm: float,
    lift_radius_mm: float,
    error_budget_mm: float,
    approach: str = "lateral",
    supersample: int = 5,
    bone_affine: np.ndarray | None = None,
    sinus_affine: np.ndarray | None = None,
    require_certified_rbh: bool = True,
) -> SinusLiftDomeResult:
    """Simulate an SE(3)-invariant paraboloid sinus floor elevation dome above certified bone.

    All clinical parameters (``elevation_height_mm``, ``lift_radius_mm``, ``error_budget_mm``)
    are mandatory with zero hardcoded clinical thresholds. Fails closed with ``SinusError`` on
    any malformed/NaN/Inf/bool input, mismatched affine, out-of-FOV dome, FOV-truncated sinus,
    or uncertified ``RBH = UNKNOWN`` (K11h, ``require_certified_rbh=True`` by default).
    """
    from ivn.geom.geometry import CroppedMask
    from ivn.sinus_lift import SinusLiftError, SinusLiftPlanSpec, simulate_sinus_lift

    if not isinstance(require_certified_rbh, bool):
        raise SinusError("require_certified_rbh: expected bool")
    if isinstance(approach, bool) or not isinstance(approach, str) or approach not in (
        "crestal",
        "lateral",
    ):
        raise SinusError(f"approach: expected 'crestal' or 'lateral', got {approach!r}")
    if isinstance(supersample, (bool, np.bool_)) or not isinstance(
        supersample, (int, np.integer)
    ) or int(supersample) < 1:
        raise SinusError(f"supersample: expected positive integer, got {supersample!r}")
    ss = int(supersample)

    vol_data, aff, _sp = _validate_volume(vol)
    vol_shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))
    bone_arr, _bone_src = _unpack_and_validate_mask(
        bone_mask,
        vol_shape,
        aff,
        "bone_mask",
        explicit_affine=bone_affine,
        affine_name="bone_affine",
    )
    _check_finite_under_mask(vol_data, bone_arr, "bone_mask")

    seg_in: SinusSegmentationResult | None = None
    seg_air_thr: float | None = None
    seg_bounds_kji: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None
    if isinstance(sinus_floor_or_cavity_mask, SinusSegmentationResult):
        seg_in = sinus_floor_or_cavity_mask
        seg_air_thr = float(seg_in.air_threshold)
        raw_b = seg_in.provenance.get("roi_voxel_bounds_kji")
        if isinstance(raw_b, tuple) and len(raw_b) == 3:
            seg_bounds_kji = raw_b
        sinus_mask_obj: object = LabelMap(seg_in.air_mask, seg_in.affine)
    else:
        sinus_mask_obj = sinus_floor_or_cavity_mask

    sinus_arr, _sinus_src = _unpack_and_validate_mask(
        sinus_mask_obj,
        vol_shape,
        aff,
        "sinus_floor_or_cavity_mask",
        explicit_affine=sinus_affine,
        affine_name="sinus_affine",
    )
    _check_finite_under_mask(vol_data, sinus_arr, "sinus_floor_or_cavity_mask")

    fov_audit = _audit_connected_air_fov(
        vol_data,
        aff,
        sinus_arr,
        air_threshold=seg_air_thr,
        bone_mask=bone_arr,
        initial_bounds_kji=seg_bounds_kji,
    )
    if fov_audit.truncated or (seg_in is not None and bool(seg_in.provenance.get("truncated_sinus"))):
        raise SinusError(
            "Maxillary sinus touches or connects to CBCT FOV boundary — cannot simulate sinus_lift_dome (fail closed)"
        )

    site_tuple = _validate_vec3(site_lps, "site_lps")
    _, axis_unit = _validate_unit_vector(axis_lps, "axis_lps")
    axis_unit_tuple = (float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2]))
    elev_h = _validate_finite_float(elevation_height_mm, "elevation_height_mm")
    if elev_h <= 0.0:
        raise SinusError(f"elevation_height_mm must be > 0, got {elev_h}")
    lift_r = _validate_finite_float(lift_radius_mm, "lift_radius_mm")
    if lift_r <= 0.0:
        raise SinusError(f"lift_radius_mm must be > 0, got {lift_r}")
    budget = _validate_finite_float(error_budget_mm, "error_budget_mm")
    if budget < 0.0:
        raise SinusError(f"error_budget_mm must be >= 0, got {budget}")

    # Cancel ||t|| = 1000 mm translation before delegating to simulate_sinus_lift.
    t_aff = aff[:3, 3].copy()
    aff_zero = aff.copy()
    aff_zero[:3, 3] = 0.0
    vol_zero = Volume(
        data=vol_data, affine=aff_zero, spacing=vol.spacing, series_uid=vol.series_uid
    )
    bone_zero = LabelMap(bone_arr, aff_zero)
    if seg_in is not None:
        prov_zero = dict(seg_in.provenance)
        raw_seed = prov_zero.get("air_seed_lps")
        if isinstance(raw_seed, (tuple, list)) and len(raw_seed) == 3:
            prov_zero["air_seed_lps"] = (
                float(raw_seed[0]) - float(t_aff[0]),
                float(raw_seed[1]) - float(t_aff[1]),
                float(raw_seed[2]) - float(t_aff[2]),
            )
        roi_zero = (
            (
                float(seg_in.roi_lps[0][0]) - float(t_aff[0]),
                float(seg_in.roi_lps[0][1]) - float(t_aff[1]),
                float(seg_in.roi_lps[0][2]) - float(t_aff[2]),
            ),
            (
                float(seg_in.roi_lps[1][0]) - float(t_aff[0]),
                float(seg_in.roi_lps[1][1]) - float(t_aff[1]),
                float(seg_in.roi_lps[1][2]) - float(t_aff[2]),
            ),
        )
        sinus_zero: Any = SinusSegmentationResult(
            bone_mask=seg_in.bone_mask,
            air_mask=seg_in.air_mask,
            affine=aff_zero.copy(),
            roi_lps=roi_zero,
            bone_threshold=seg_in.bone_threshold,
            air_threshold=seg_in.air_threshold,
            method=seg_in.method,
            provenance=prov_zero,
        )
    else:
        sinus_zero = LabelMap(sinus_arr, aff_zero)

    site_rel = (
        float(site_tuple[0] - t_aff[0]),
        float(site_tuple[1] - t_aff[1]),
        float(site_tuple[2] - t_aff[2]),
    )
    spec = SinusLiftPlanSpec(
        site_lps=site_rel,
        axis_lps=axis_unit_tuple,
        elevation_height_mm=elev_h,
        lift_radius_mm=lift_r,
        approach=approach,
        shape="dome",
    )
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            lift_res = simulate_sinus_lift(
                bone_zero,
                sinus_zero,
                vol_zero,
                spec,
                error_budget_mm=budget,
                supersample=ss,
            )
    except (SinusLiftError, GeometryError) as exc:
        raise SinusError(str(exc)) from exc

    if type(lift_res.rbh_status) is not str or lift_res.rbh_status not in _ALLOWED_DOME_RBH_STATUSES:
        raise SinusError("sinus_lift_dome: invalid lift_res.rbh_status — fail closed")
    if require_certified_rbh and (
        lift_res.residual_bone_height_mm is None or lift_res.rbh_status != RBH_STATUS_CERTIFIED
    ):
        raise SinusError(
            "sinus_lift_dome: RBH lower bound is uncertified (UNKNOWN) under require_certified_rbh=True — fail closed"
        )

    gm = lift_res.graft_mask
    if isinstance(gm, CroppedMask):
        graft_out: Any = CroppedMask(gm.data, gm.offset_kji, gm.full_shape, aff.copy())
    else:
        graft_out = LabelMap(np.asarray(gm.data, dtype=bool), aff.copy())

    analytic_vol = float(0.5 * math.pi * (lift_r ** 2) * elev_h)
    bone_fov = audit_sinus_fov(LabelMap(bone_arr, aff))
    disp_rbh = (
        float(lift_res.residual_bone_height_display_mm)
        if lift_res.residual_bone_height_display_mm is not None
        else 0.0
    )
    dome_readiness = _compose_readiness_metrics(
        aff,
        bone_voxel_count=int(np.count_nonzero(bone_arr)),
        sinus_voxel_count=int(np.count_nonzero(sinus_arr)),
        truncated_sinus=False,
        truncated_bone=bone_fov.truncated,
        fov_truncated_face_count=0,
        rbh_status=lift_res.rbh_status,
        rbh_lower_bound_mm=lift_res.residual_bone_height_mm,
        rbh_display_mm=disp_rbh,
        dome_analytic_volume_mm3=analytic_vol,
        dome_planned_volume_mm3=float(lift_res.planned_volume_mm3),
        dome_discretization_uncertainty_mm3=float(lift_res.discretization_uncertainty_mm3),
    )
    return SinusLiftDomeResult(
        analytic_volume_mm3=analytic_vol,
        planned_volume_mm3=float(lift_res.planned_volume_mm3),
        planned_volume_cm3=float(lift_res.planned_volume_cm3),
        discretization_uncertainty_mm3=float(lift_res.discretization_uncertainty_mm3),
        elevation_height_mm=elev_h,
        lift_radius_mm=lift_r,
        error_budget_mm=budget,
        approach=approach,
        rbh_lower_bound_mm=lift_res.residual_bone_height_mm,
        rbh_after_budget_mm=lift_res.rbh_after_budget_mm,
        rbh_display_mm=disp_rbh,
        rbh_status=lift_res.rbh_status,
        graft_mask=graft_out,
        provenance={
            "frame": "CBCT_LPS",
            "units": "mm",
            "shape": "dome",
            "supersample": ss,
            "not_a_biological_prediction": True,
            "sinus_readiness_metrics": dome_readiness.as_dict(),
        },
    )


def sinus_readiness_metrics(
    vol: Volume,
    *,
    segmentation: SinusSegmentationResult | None = None,
    bone_mask: np.ndarray | Any | None = None,
    sinus_floor_or_cavity_mask: np.ndarray | Any | None = None,
    bone_affine: np.ndarray | None = None,
    sinus_affine: np.ndarray | None = None,
    rbh_result: ResidualBoneHeightResult | None = None,
    dome_result: SinusLiftDomeResult | None = None,
    ridge_graft_mesh_vf: tuple[np.ndarray, np.ndarray] | None = None,
    min_graft_size_mm: float | None = None,
    max_graft_size_mm: float | None = None,
    graft_supersample: int = 5,
    allow_missing_sinus: bool = False,
) -> SinusReadinessMetrics:
    """Compute pure-numeric + fixed-enum zero-PHI L6 readiness diagnostics (BSP-M3-05 / BSP-M5-05)."""
    if not isinstance(allow_missing_sinus, bool):
        raise SinusError("allow_missing_sinus: expected bool")
    vol_data, aff, _sp = _validate_volume(vol)
    vol_shape = (int(vol_data.shape[0]), int(vol_data.shape[1]), int(vol_data.shape[2]))

    seg_air_thr: float | None = None
    seg_bounds_kji: tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None = None
    seg_pre_faces: tuple[str, ...] = ()

    if segmentation is not None:
        if not isinstance(segmentation, SinusSegmentationResult):
            raise SinusError(
                f"segmentation: expected SinusSegmentationResult, got {type(segmentation).__name__}"
            )
        bone_in: object = LabelMap(segmentation.bone_mask, segmentation.affine)
        sinus_in: object | None = LabelMap(segmentation.air_mask, segmentation.affine)
        seg_air_thr = float(segmentation.air_threshold)
        raw_b = segmentation.provenance.get("roi_voxel_bounds_kji")
        if isinstance(raw_b, tuple) and len(raw_b) == 3:
            seg_bounds_kji = raw_b
        raw_f = segmentation.provenance.get("sinus_fov_faces")
        if isinstance(raw_f, (tuple, list)):
            seg_pre_faces = tuple(str(f) for f in raw_f)
    else:
        if bone_mask is None:
            raise SinusError("sinus_readiness_metrics requires segmentation or bone_mask — fail closed")
        bone_in = bone_mask
        sinus_in = sinus_floor_or_cavity_mask

    bone_arr, _bsrc = _unpack_and_validate_mask(
        bone_in,
        vol_shape,
        aff,
        "bone_mask",
        explicit_affine=bone_affine,
        affine_name="bone_affine",
    )
    _check_finite_under_mask(vol_data, bone_arr, "bone_mask")
    bone_fov = audit_sinus_fov(LabelMap(bone_arr, aff))

    sinus_absent = False
    if sinus_in is None:
        if not allow_missing_sinus:
            raise SinusError(
                "sinus_floor_or_cavity_mask is required unless allow_missing_sinus=True — fail closed"
            )
        sinus_absent = True
        sinus_vox = 0
        trunc_sinus = False
        trunc_face_cnt = 0
    else:
        if isinstance(sinus_in, SinusSegmentationResult):
            seg_air_thr = float(sinus_in.air_threshold)
            raw_b = sinus_in.provenance.get("roi_voxel_bounds_kji")
            if isinstance(raw_b, tuple) and len(raw_b) == 3:
                seg_bounds_kji = raw_b
            raw_f = sinus_in.provenance.get("sinus_fov_faces")
            if isinstance(raw_f, (tuple, list)):
                seg_pre_faces = tuple(str(f) for f in raw_f)
            sinus_in = LabelMap(sinus_in.air_mask, sinus_in.affine)
        sinus_arr, _ssrc = _unpack_and_validate_mask(
            sinus_in,
            vol_shape,
            aff,
            "sinus_floor_or_cavity_mask",
            explicit_affine=sinus_affine,
            affine_name="sinus_affine",
        )
        _check_finite_under_mask(vol_data, sinus_arr, "sinus_floor_or_cavity_mask")
        sinus_fov = _audit_connected_air_fov(
            vol_data,
            aff,
            sinus_arr,
            air_threshold=seg_air_thr,
            bone_mask=bone_arr,
            initial_bounds_kji=seg_bounds_kji,
        )
        if seg_pre_faces and not sinus_fov.truncated:
            sinus_fov = SinusFovAudit(seg_pre_faces)
        sinus_vox = int(np.count_nonzero(sinus_arr))
        trunc_sinus = bool(sinus_fov.truncated)
        trunc_face_cnt = len(sinus_fov.touched_faces)

    rbh_stat = "UNMEASURED"
    rbh_lb: float | None = None
    rbh_disp: float | None = None
    rbh_disc: float | None = None
    s_gap: float | None = None
    if rbh_result is not None:
        if not isinstance(rbh_result, ResidualBoneHeightResult):
            raise SinusError(
                f"rbh_result: expected ResidualBoneHeightResult, got {type(rbh_result).__name__}"
            )
        rbh_disp = _validate_finite_float(rbh_result.rbh_mm, "rbh_result.rbh_mm")
        if rbh_disp <= 0.0:
            raise SinusError("rbh_result.rbh_mm must be > 0")
        rbh_disc = _validate_finite_float(
            rbh_result.discretization_mm, "rbh_result.discretization_mm"
        )
        if rbh_result.rbh_lower_bound_mm is not None:
            rbh_lb = _validate_finite_float(
                rbh_result.rbh_lower_bound_mm, "rbh_result.rbh_lower_bound_mm"
            )
            if rbh_lb < 0.0:
                raise SinusError("rbh_result.rbh_lower_bound_mm must be >= 0 — fail closed")
            if rbh_lb > rbh_disp + 1e-9:
                raise SinusError(
                    "rbh_result.rbh_lower_bound_mm exceeds rbh_result.rbh_mm — fail closed"
                )
        if not isinstance(rbh_result.provenance, dict):
            raise SinusError("rbh_result.provenance: expected dict — fail closed")
        if "rbh_status" in rbh_result.provenance:
            raw_stat = rbh_result.provenance["rbh_status"]
            if type(raw_stat) is not str or raw_stat not in _ALLOWED_DOME_RBH_STATUSES:
                raise SinusError(
                    "rbh_result.provenance['rbh_status']: invalid enum value — fail closed"
                )
            rbh_stat = raw_stat
        else:
            if rbh_lb is not None:
                raise SinusError(
                    "rbh_result: missing certified provenance['rbh_status'] for rbh_lower_bound_mm — fail closed"
                )
            rbh_stat = RBH_STATUS_UNKNOWN
        if "rbh_lower_bound_certified" in rbh_result.provenance:
            raw_cert = rbh_result.provenance["rbh_lower_bound_certified"]
            if type(raw_cert) is not bool:
                raise SinusError(
                    "rbh_result.provenance['rbh_lower_bound_certified']: expected exact bool — fail closed"
                )
            if raw_cert is False:
                if rbh_stat == RBH_STATUS_CERTIFIED or rbh_lb is not None:
                    raise SinusError(
                        "rbh_result: provenance['rbh_lower_bound_certified']=False contradicts certified RBH — fail closed"
                    )
            else:
                if rbh_stat != RBH_STATUS_CERTIFIED or rbh_lb is None:
                    raise SinusError(
                        "rbh_result: provenance['rbh_lower_bound_certified']=True requires CERTIFIED status and finite lower bound — fail closed"
                    )
        if rbh_stat == RBH_STATUS_CERTIFIED and rbh_lb is None:
            raise SinusError(
                "rbh_result: CERTIFIED rbh_status requires finite rbh_lower_bound_mm — fail closed"
            )
        if rbh_stat == RBH_STATUS_UNKNOWN and rbh_lb is not None:
            raise SinusError(
                "rbh_result: UNKNOWN rbh_status cannot carry a certified rbh_lower_bound_mm — fail closed"
            )
        if bool(rbh_result.provenance.get("truncated_sinus")):
            trunc_sinus = True
        raw_gap = rbh_result.provenance.get("sinus_gap_mm")
        if raw_gap is not None:
            s_gap = _validate_finite_float(raw_gap, "sinus_gap_mm")

    dome_ana: float | None = None
    dome_plan: float | None = None
    dome_unc: float | None = None
    if dome_result is not None:
        if not isinstance(dome_result, SinusLiftDomeResult):
            raise SinusError(
                f"dome_result: expected SinusLiftDomeResult, got {type(dome_result).__name__}"
            )
        dome_ana = _validate_finite_float(
            dome_result.analytic_volume_mm3, "dome_result.analytic_volume_mm3"
        )
        if dome_ana <= 0.0:
            raise SinusError("dome_result.analytic_volume_mm3 must be > 0")
        dome_plan = _validate_finite_float(
            dome_result.planned_volume_mm3, "dome_result.planned_volume_mm3"
        )
        if dome_plan < 0.0:
            raise SinusError("dome_result.planned_volume_mm3 must be >= 0")
        dome_unc = _validate_finite_float(
            dome_result.discretization_uncertainty_mm3,
            "dome_result.discretization_uncertainty_mm3",
        )
        if dome_unc < 0.0:
            raise SinusError("dome_result.discretization_uncertainty_mm3 must be >= 0")
        raw_dome_stat = dome_result.rbh_status
        if (
            type(raw_dome_stat) is not str
            or raw_dome_stat not in _ALLOWED_DOME_RBH_STATUSES
        ):
            raise SinusError(
                "dome_result.rbh_status: invalid enum value (expected 'CERTIFIED' or 'UNKNOWN') — fail closed"
            )
        dome_disp = _validate_finite_float(
            dome_result.rbh_display_mm, "dome_result.rbh_display_mm"
        )
        if dome_disp < 0.0:
            raise SinusError("dome_result.rbh_display_mm must be >= 0")
        dome_lb: float | None = None
        if dome_result.rbh_lower_bound_mm is not None:
            dome_lb = _validate_finite_float(
                dome_result.rbh_lower_bound_mm, "dome_result.rbh_lower_bound_mm"
            )
            if dome_lb < 0.0:
                raise SinusError("dome_result.rbh_lower_bound_mm must be >= 0")
            if dome_lb > dome_disp + 1e-9:
                raise SinusError(
                    "dome_result.rbh_lower_bound_mm exceeds dome_result.rbh_display_mm — fail closed"
                )
        if not isinstance(dome_result.provenance, dict):
            raise SinusError("dome_result.provenance: expected dict — fail closed")
        if "rbh_lower_bound_certified" in dome_result.provenance:
            raw_dome_cert = dome_result.provenance["rbh_lower_bound_certified"]
            if type(raw_dome_cert) is not bool:
                raise SinusError(
                    "dome_result.provenance['rbh_lower_bound_certified']: expected exact bool — fail closed"
                )
            if raw_dome_cert is False and (raw_dome_stat == RBH_STATUS_CERTIFIED or dome_lb is not None):
                raise SinusError(
                    "dome_result: provenance['rbh_lower_bound_certified']=False contradicts certified RBH — fail closed"
                )
            if raw_dome_cert is True and (raw_dome_stat != RBH_STATUS_CERTIFIED or dome_lb is None):
                raise SinusError(
                    "dome_result: provenance['rbh_lower_bound_certified']=True requires CERTIFIED status and finite lower bound — fail closed"
                )
        if raw_dome_stat == RBH_STATUS_CERTIFIED and dome_lb is None:
            raise SinusError(
                "dome_result: CERTIFIED rbh_status requires finite rbh_lower_bound_mm — fail closed"
            )
        if raw_dome_stat == RBH_STATUS_UNKNOWN and dome_lb is not None:
            raise SinusError(
                "dome_result: UNKNOWN rbh_status cannot carry a certified rbh_lower_bound_mm — fail closed"
            )
        if bool(dome_result.provenance.get("truncated_sinus")):
            trunc_sinus = True
        if rbh_result is None:
            rbh_stat = raw_dome_stat
            rbh_lb = dome_lb
            rbh_disp = dome_disp
        else:
            # Both rbh_result and dome_result supplied: reject contradictory simultaneous measurements symmetrically.
            if abs(rbh_disp - dome_disp) > 1e-6:
                raise SinusError(
                    "rbh_result and dome_result report contradictory RBH display measurements — fail closed"
                )
            if rbh_stat != raw_dome_stat:
                raise SinusError(
                    f"rbh_result ({rbh_stat}) contradicts dome_result ({raw_dome_stat}) — fail closed"
                )
            if (
                rbh_stat == RBH_STATUS_CERTIFIED
                and raw_dome_stat == RBH_STATUS_CERTIFIED
                and rbh_lb is not None
                and dome_lb is not None
                and abs(rbh_lb - dome_lb) > 1e-6
            ):
                raise SinusError(
                    "rbh_result and dome_result report contradictory certified RBH measurements — fail closed"
                )

    if trunc_sinus and rbh_stat == RBH_STATUS_CERTIFIED:
        rbh_stat = RBH_STATUS_UNKNOWN
        rbh_lb = None

    ridge_vol: float | None = None
    if ridge_graft_mesh_vf is not None:
        from ivn.graft_region import GraftRegionError, plan_graft_from_mesh
        from ivn.mesh_qc import MeshError

        if min_graft_size_mm is None or max_graft_size_mm is None:
            raise SinusError(
                "min_graft_size_mm and max_graft_size_mm are mandatory when ridge_graft_mesh_vf is provided"
            )
        min_gs = _validate_finite_float(min_graft_size_mm, "min_graft_size_mm")
        max_gs = _validate_finite_float(max_graft_size_mm, "max_graft_size_mm")
        if isinstance(graft_supersample, (bool, np.bool_)) or not isinstance(
            graft_supersample, (int, np.integer)
        ) or int(graft_supersample) < 1:
            raise SinusError("graft_supersample must be a positive integer")
        if (
            not isinstance(ridge_graft_mesh_vf, (tuple, list))
            or len(ridge_graft_mesh_vf) != 2
        ):
            raise SinusError("ridge_graft_mesh_vf must be a (vertices_lps, faces) 2-tuple")
        gv_raw, gf_raw = ridge_graft_mesh_vf[0], ridge_graft_mesh_vf[1]
        gv = np.asarray(gv_raw)
        gf = np.asarray(gf_raw)
        if (
            gv.dtype == np.dtype(bool)
            or np.iscomplexobj(gv)
            or gf.dtype == np.dtype(bool)
            or np.iscomplexobj(gf)
            or gv.ndim != 2
            or gv.shape[1] != 3
            or not np.all(np.isfinite(gv))
        ):
            raise SinusError("ridge_graft_mesh_vf contains invalid/NaN/Inf/bool vertices or faces")
        t_aff = aff[:3, 3].copy()
        aff_zero = aff.copy()
        aff_zero[:3, 3] = 0.0
        vol_zero = Volume(
            data=vol_data, affine=aff_zero, spacing=vol.spacing, series_uid=vol.series_uid
        )
        bone_zero = LabelMap(bone_arr, aff_zero)
        gv_rel = np.ascontiguousarray(gv.astype(np.float64) - t_aff[None, :])
        try:
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                _gmask, ginfo = plan_graft_from_mesh(
                    (gv_rel, gf),
                    bone_zero,
                    vol_zero,
                    supersample=int(graft_supersample),
                    min_size_mm=min_gs,
                    max_size_mm=max_gs,
                )
        except (GraftRegionError, MeshError, GeometryError, ValueError, TypeError) as exc:
            raise SinusError(f"ridge_graft_mesh_vf validation failed: {exc}") from exc
        ridge_vol = _validate_finite_float(ginfo["planned_volume_mm3"], "ridge_graft_volume_mm3")

    return _compose_readiness_metrics(
        aff,
        bone_voxel_count=int(np.count_nonzero(bone_arr)),
        sinus_voxel_count=sinus_vox,
        truncated_sinus=trunc_sinus,
        truncated_bone=bone_fov.truncated,
        fov_truncated_face_count=trunc_face_cnt,
        rbh_status=rbh_stat,
        rbh_lower_bound_mm=rbh_lb,
        rbh_display_mm=rbh_disp,
        rbh_discretization_mm=rbh_disc,
        sinus_gap_mm=s_gap,
        dome_analytic_volume_mm3=dome_ana,
        dome_planned_volume_mm3=dome_plan,
        dome_discretization_uncertainty_mm3=dome_unc,
        ridge_graft_volume_mm3=ridge_vol,
        sinus_absent=sinus_absent,
    )
