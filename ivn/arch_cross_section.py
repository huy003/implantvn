"""S3-UX-1 — Synchronized Panoramic Arch Curve & 1 mm Cross-Sectional Slice Geometry Engine.

Pure Python 3.9+ ``numpy``/``scipy`` geometry engine (ZERO ``qt``/``slicer``/``vtk`` imports)
in the canonical ImplantVN ``CBCT_LPS`` frame (mm):

1. **Arch Curve Fitting (``fit_dental_arch_curve``):**
   - Accepts ordered clinician arch control points ``(K >= 3, 3)`` in ``CBCT_LPS`` OR
     automatic arch-ridge point extraction from segmented teeth points ``(N >= 500, 3)``
     plus ``occlusal_up_lps``.
   - Fits a smooth arc-length-parameterized natural cubic spline
     (``scipy.interpolate.CubicSpline(..., bc_type="natural")``) with exact cumulative
     arc-length ``s in [0, L_mm]`` integrated via 16-point Gauss-Legendre quadrature.
   - Constructs a strict right-handed orthonormal frame ``(T(s), N(s), B(s))`` with
     ``det([T, N, B]) == +1`` and orthogonality error ``<= 1e-12`` at every ``s``:
     - ``T(s)``: analytic unit tangent along ``+s``.
     - ``N(s)``: outward/buccal-lingual unit normal consistently oriented away from
       the arch centroid (zero flips along the arch).
     - ``B(s) = T(s) x N(s)``: occlusal-apical binormal.
   - Fails closed (``ArchCrossSectionError``) on ``< 3`` points, duplicate/collinear/
     degenerate points, non-finite inputs, foldback, self-intersection, or sharp-kink
     curvature radius ``< min_radius_mm`` (cross-checked with
     ``ivn.cpr_distortion_qc.evaluate_cpr_distortion_qc``).

2. **Synchronized Cross-Sectional Slice Planes (``generate_cross_section_planes``):**
   - Generates evenly spaced planes along ``s`` at exact ``step_mm`` (default ``1.0 mm``,
     configurable ``0.5..5.0 mm``), each with ``width_mm`` (buccal-lingual) x
     ``height_mm`` (occlusal-apical) basis, exact rigid 4x4 ``plane_to_lps`` and
     ``lps_to_plane`` matrices (validated via ``ivn.frames``), millimeter ruler tick
     marks, and curved-vs-chord arc-length metadata.
   - Optional 3D CBCT volume slicing on ``volume_kji[k, j, i]`` + ``ijk_to_lps_4x4``
     via ``scipy.ndimage.map_coordinates`` (trilinear), with out-of-bounds pixels
     cleanly masked and intensity labeled strictly ``"GV chưa hiệu chuẩn (F06)"``
     (zero HU claims).

3. **Exact Structure Projections:**
   - ``project_polyline_to_cross_section``: exact continuous line-segment-to-plane
     intersections of mandibular canal polyline(s) onto a cross-section plane returning
     ``(u_buccal_mm, v_vertical_mm)`` dot coordinates and piercing angles.
   - ``project_implant_to_cross_section``: projects an ``ivn.decision.model.ImplantPlan``
     cylinder (platform, apex, diameter/taper) onto the nearest or selected cross-section
     plane, with optional 2D canal safety ring overlay geometry.

Governance & Safety:
- Every result carries ``status="ESTIMATED"``, ``requires_doctor_confirmation=True``,
  and ``f06_intensity_note="GV chưa hiệu chuẩn — không quy đổi HU"``.
- Research prototype only — not for direct clinical treatment or automated approval.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from ivn.cpr_distortion_qc import (
    CprArchCurveSpec,
    CprDistortionQCError,
    CprDistortionThresholds,
    evaluate_cpr_distortion_qc,
)
from ivn.decision.model import ImplantPlan
from ivn.frames import FrameError, assert_rigid, inverse_rigid
from ivn.geom.grid import GeometryError, validate_voxel_affine

__all__ = [
    "CANONICAL_FRAME",
    "DEFAULT_MIN_RADIUS_MM",
    "DEFAULT_REQUIRES_DOCTOR_CONFIRMATION",
    "DEFAULT_STATUS",
    "DEFAULT_STEP_MM",
    "F06_INTENSITY_LABEL",
    "F06_INTENSITY_NOTE",
    "MAX_STEP_MM",
    "MIN_STEP_MM",
    "MIN_TEETH_POINTS",
    "ArchCrossSectionError",
    "load_canal_bsr_preset_radius_mm",
    "CanalCrossSectionHit",
    "CrossSectionPlane",
    "CrossSectionSet",
    "CrossSectionSliceImage",
    "DentalArchCurve",
    "ImplantCrossSectionProjection",
    "PolylineCrossSectionProjection",
    "extract_arch_control_points_from_teeth",
    "fit_dental_arch_curve",
    "generate_cross_section_planes",
    "project_implant_to_cross_section",
    "project_polyline_to_cross_section",
    "project_polylines_to_cross_sections",
    "sample_cross_section_volume",
]

CANONICAL_FRAME = "CBCT_LPS"
DEFAULT_STATUS = "ESTIMATED"
DEFAULT_REQUIRES_DOCTOR_CONFIRMATION = True
F06_INTENSITY_LABEL = "GV chưa hiệu chuẩn (F06)"
F06_INTENSITY_NOTE = "GV chưa hiệu chuẩn — không quy đổi HU"

DEFAULT_STEP_MM = 1.0
MIN_STEP_MM = 0.5
MAX_STEP_MM = 5.0
DEFAULT_MIN_RADIUS_MM = 5.0
MIN_TEETH_POINTS = 500

# Numerical tolerances (algorithmic precision, NOT clinical thresholds)
# BSR dossier parity notes:
# - Right-handed (T, N, B) matches BSR CCurvedPlaneImplantVisualizer flat normal (Ty, -Tx, 0)
#   when u_up=+Z (R-09 §1, 0x140e79810), while 16-pt Gauss-Legendre arc length surpasses BSR's
#   64-chord approximation and natural cubic spline avoids CDentalCurve [0.0001, 0.9999] clamp (R-26 §2.4).
# - Out-of-volume pixels use explicit boolean masks / NaN instead of BSR CCurvedSlice -1 sentinel (R-16 §3).
# - R31-02 (EXE!140d4e2d0 int16 >527/>749 raw-intensity filter) is intentionally excluded under F06
#   because extract_arch_control_points_from_teeth operates on segmented teeth point clouds.
_PRESET_DIR = Path(__file__).resolve().parents[1] / "config" / "presets"


def load_canal_bsr_preset_radius_mm(preset_path: Optional[Path] = None) -> float:
    """Load the observed example mandibular canal radius (1.25 mm) from ``canal_bsr_observed.json``."""
    target = _PRESET_DIR / "canal_bsr_observed.json" if preset_path is None else Path(preset_path)
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArchCrossSectionError(f"Failed to load canal_bsr_observed.json: {exc}") from exc
    if (
        not isinstance(data, dict)
        or data.get("preset_source") != "bsr_observed"
        or data.get("requires_doctor_confirmation") is not True
    ):
        raise ArchCrossSectionError("canal_bsr_observed.json: invalid preset provenance")
    return _as_positive_float(data.get("radius_mm"), "canal_bsr_observed.radius_mm")


_DUP_POINT_EPS_MM = 1e-9
_DEGENERATE_EPS = 1e-9
_COLLINEAR_RATIO_MIN = 1e-4
_MAX_TANGENT_UP_COS = math.cos(math.radians(5.0))
_FOLDBACK_COS_MIN = -0.9999
_ARC_PARAM_MAX_ITERS = 12
_ARC_PARAM_CONV_TOL_MM = 1e-12
_ARC_INV_TOL_MM = 1e-13
_ARC_INV_MAX_ITERS = 30
_FRAME_ORTHO_TOL = 1e-12
_PLANE_EPS_MM = 1e-10
_FOV_INDEX_EPS = 1e-8
_DEDUP_HIT_EPS_MM = 1e-9
_CPR_MAX_POINTS = 1024
_CPR_SPLINE_MAX_POINTS = 257
_ULP_GRID_SNAP_TOL = 1e-9
_TEETH_MIN_POSTERIOR_GAP_RAD = math.radians(20.0)
_TEETH_MAX_SECOND_GAP_RATIO = 0.85

_GL_NODES_16, _GL_WEIGHTS_16 = np.polynomial.legendre.leggauss(16)
_EYE3 = np.eye(3, dtype=np.float64)


class ArchCrossSectionError(ValueError):
    """Fail-closed exception for invalid arch geometry, slice parameters, or projections."""


# ---------------------------------------------------------------------------
# Strict Input Validation Helpers
# ---------------------------------------------------------------------------


def _reject_bool(value: Any, name: str) -> None:
    if isinstance(value, (bool, np.bool_)):
        raise ArchCrossSectionError(f"{name}: boolean values are not allowed")


def _as_exact_int(value: Any, name: str) -> int:
    _reject_bool(value, name)
    if not isinstance(value, (int, np.integer)):
        raise ArchCrossSectionError(f"{name}: expected integer, got {type(value).__name__}")
    return int(value)


def _as_finite_float(value: Any, name: str) -> float:
    _reject_bool(value, name)
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ArchCrossSectionError(f"{name}: expected finite real number, got {type(value).__name__}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ArchCrossSectionError(f"{name}: cannot convert to float64: {exc}") from exc
    if not math.isfinite(out):
        raise ArchCrossSectionError(f"{name}: must be finite (got {out!r})")
    return 0.0 if out == 0.0 else out


def _as_positive_float(value: Any, name: str) -> float:
    out = _as_finite_float(value, name)
    if out <= 0.0:
        raise ArchCrossSectionError(f"{name}: must be strictly positive (got {out!r})")
    return out


def _check_nested_no_bool(obj: Any, name: str, *, _depth: int = 0) -> None:
    if _depth > 12:
        raise ArchCrossSectionError(f"{name}: nesting too deep")
    if isinstance(obj, (bool, np.bool_)):
        raise ArchCrossSectionError(f"{name}: boolean values are not allowed")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_ or obj.dtype.kind == "b":
            raise ArchCrossSectionError(f"{name}: boolean arrays are not allowed")
        if obj.dtype == object:
            for item in obj.ravel():
                _check_nested_no_bool(item, name, _depth=_depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _check_nested_no_bool(item, name, _depth=_depth + 1)


def _as_numeric_array(raw_input: Any, name: str) -> np.ndarray:
    if raw_input is None or isinstance(raw_input, (str, bytes, bytearray, dict)):
        raise ArchCrossSectionError(f"{name}: expected numeric array")
    _check_nested_no_bool(raw_input, name)
    try:
        raw = np.asarray(raw_input)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ArchCrossSectionError(f"{name}: cannot convert to numpy array: {exc}") from exc
    if raw.dtype == np.bool_ or raw.dtype.kind not in "fiu":
        raise ArchCrossSectionError(f"{name}: expected real numeric dtype, got {raw.dtype}")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ArchCrossSectionError(f"{name}: cannot convert to float64: {exc}") from exc
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ArchCrossSectionError(f"{name}: contains NaN or Inf")
    return arr


def _as_vec3(value: Any, name: str) -> np.ndarray:
    arr = _as_numeric_array(value, name)
    if arr.shape != (3,):
        raise ArchCrossSectionError(f"{name}: expected shape (3,), got {arr.shape}")
    return arr


def _as_unit_vec3(value: Any, name: str) -> np.ndarray:
    vec = _as_vec3(value, name)
    scale = float(np.max(np.abs(vec)))
    if not math.isfinite(scale) or scale <= _DEGENERATE_EPS:
        raise ArchCrossSectionError(f"{name}: degenerate zero-length vector")
    scaled = vec / scale
    norm_s = float(math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2])))
    if not math.isfinite(norm_s) or norm_s <= 0.0:
        raise ArchCrossSectionError(f"{name}: cannot normalize vector")
    unit = scaled / norm_s
    if not np.all(np.isfinite(unit)):
        raise ArchCrossSectionError(f"{name}: normalized vector is non-finite")
    return unit


def _as_points_nx3(value: Any, name: str, *, min_rows: int) -> np.ndarray:
    arr = _as_numeric_array(value, name)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ArchCrossSectionError(f"{name}: expected shape (N, 3), got {arr.shape}")
    if arr.shape[0] < min_rows:
        raise ArchCrossSectionError(
            f"{name}: requires at least {min_rows} points, got {arr.shape[0]}"
        )
    return arr


def _readonly(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=arr.dtype, copy=True)
    out.flags.writeable = False
    return out


def _assert_orthonormal_right_handed(
    t_vec: np.ndarray,
    n_vec: np.ndarray,
    b_vec: np.ndarray,
    label: str,
) -> None:
    mat = np.column_stack([t_vec, n_vec, b_vec])
    ortho_err = float(np.max(np.abs(mat.T @ mat - _EYE3)))
    det_val = float(np.linalg.det(mat))
    if not math.isfinite(ortho_err) or ortho_err > _FRAME_ORTHO_TOL:
        raise ArchCrossSectionError(
            f"{label}: frame orthogonality error {ortho_err:.3e} exceeds {_FRAME_ORTHO_TOL:.1e}"
        )
    if not math.isfinite(det_val) or abs(det_val - 1.0) > _FRAME_ORTHO_TOL:
        raise ArchCrossSectionError(
            f"{label}: frame determinant {det_val:.12f} is not +1 (tol={_FRAME_ORTHO_TOL:.1e})"
        )


def _apply_matrix_4x4(mat: np.ndarray, pts_nx3: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        out = pts_nx3 @ mat[:3, :3].T + mat[:3, 3][None, :]
    if not np.all(np.isfinite(out)):
        raise ArchCrossSectionError("Rigid transform overflow produced non-finite coordinates")
    return out


def _clean_zero(val: float) -> float:
    return 0.0 if val == 0.0 else float(val)


def _tuple3(vec: np.ndarray) -> Tuple[float, float, float]:
    return (_clean_zero(float(vec[0])), _clean_zero(float(vec[1])), _clean_zero(float(vec[2])))


# ---------------------------------------------------------------------------
# Immutable Result Dataclasses (Python 3.9 compatible)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DentalArchCurve:
    """Arc-length-parameterized natural cubic dental arch spline in ``CBCT_LPS`` (mm).

    At every arc-length coordinate ``s in [0, total_arc_length_mm]``, the triad
    ``(T(s), N(s), B(s))`` is strictly right-handed orthonormal (``det == +1``,
    orthogonality error ``<= 1e-12``) with ``N(s)`` oriented consistently outward/buccal
    relative to the arch centroid.
    """

    control_points_lps: np.ndarray
    knots_s_mm: np.ndarray
    sample_s_mm: np.ndarray
    sample_points_lps: np.ndarray
    sample_tangents_lps: np.ndarray
    sample_normals_lps: np.ndarray
    sample_binormals_lps: np.ndarray
    sample_curvature_inv_mm: np.ndarray
    total_arc_length_mm: float
    total_chord_length_mm: float
    min_curvature_radius_mm: float
    max_curvature_inv_mm: float
    centroid_lps: Tuple[float, float, float]
    arch_plane_normal_lps: Tuple[float, float, float]
    occlusal_up_lps: Optional[Tuple[float, float, float]]
    normal_sign: float
    source: str
    min_radius_threshold_mm: float
    cpr_distortion_warnings: Tuple[str, ...]
    _spline: CubicSpline
    frame: str = CANONICAL_FRAME
    status: str = DEFAULT_STATUS
    requires_doctor_confirmation: bool = DEFAULT_REQUIRES_DOCTOR_CONFIRMATION
    f06_intensity_note: str = F06_INTENSITY_NOTE
    _spline_knots_t: Optional[np.ndarray] = None
    _spline_origin_lps: Optional[np.ndarray] = None

    def _effective_knots_t(self) -> np.ndarray:
        if self._spline_knots_t is not None:
            return self._spline_knots_t
        return np.asarray(self._spline.x, dtype=np.float64)

    def _effective_origin(self) -> np.ndarray:
        if self._spline_origin_lps is not None:
            return self._spline_origin_lps
        return np.zeros(3, dtype=np.float64)

    def evaluate_point_at(self, s_mm: float) -> np.ndarray:
        """Return 3D point ``C(s)`` in ``CBCT_LPS`` (mm) at arc-length ``s_mm``."""
        t = _invert_arc_length(
            self._spline, self._effective_knots_t(), self.knots_s_mm, self._validated_s(s_mm)
        )
        pt = np.asarray(self._spline(t), dtype=np.float64) + self._effective_origin()
        if pt.shape != (3,) or not np.all(np.isfinite(pt)):
            raise ArchCrossSectionError("evaluate_point_at: non-finite spline point")
        return pt

    def evaluate_curvature_at(self, s_mm: float) -> float:
        """Return exact analytic 3D curvature ``kappa(s)`` (1/mm) at arc-length ``s_mm``."""
        t = _invert_arc_length(
            self._spline, self._effective_knots_t(), self.knots_s_mm, self._validated_s(s_mm)
        )
        return _eval_spline_curvature(self._spline, t)

    def evaluate_frame_at(self, s_mm: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(point_lps, T, N, B)`` strictly right-handed orthonormal frame at ``s_mm``."""
        s_val = self._validated_s(s_mm)
        t = _invert_arc_length(self._spline, self._effective_knots_t(), self.knots_s_mm, s_val)
        pt = np.asarray(self._spline(t), dtype=np.float64) + self._effective_origin()
        deriv = np.asarray(self._spline(t, 1), dtype=np.float64)
        up_ref = np.asarray(self.arch_plane_normal_lps, dtype=np.float64)
        t_vec, n_vec, b_vec = _compute_frame_from_tangent(deriv, up_ref, self.normal_sign)
        _assert_orthonormal_right_handed(t_vec, n_vec, b_vec, f"arch frame at s={s_val:.4f} mm")
        return pt, t_vec, n_vec, b_vec

    def _validated_s(self, s_mm: float) -> float:
        s_val = _as_finite_float(s_mm, "s_mm")
        tol = max(1e-12, 1e-12 * self.total_arc_length_mm)
        if s_val < -tol or s_val > self.total_arc_length_mm + tol:
            raise ArchCrossSectionError(
                f"s_mm={s_val} out of valid range [0, {self.total_arc_length_mm}]"
            )
        return float(np.clip(s_val, 0.0, self.total_arc_length_mm))


@dataclass(frozen=True)
class CrossSectionPlane:
    """Single synchronized cross-sectional slice plane orthogonal to ``DentalArchCurve``."""

    index: int
    s_mm: float
    width_mm: float
    height_mm: float
    origin_lps: Tuple[float, float, float]
    tangent_lps: Tuple[float, float, float]
    normal_lps: Tuple[float, float, float]
    binormal_lps: Tuple[float, float, float]
    u_axis_lps: Tuple[float, float, float]
    v_axis_lps: Tuple[float, float, float]
    w_axis_lps: Tuple[float, float, float]
    v_sign_vs_binormal: int
    plane_to_lps: np.ndarray
    lps_to_plane: np.ndarray
    ruler_u_ticks_mm: Tuple[float, ...]
    ruler_v_ticks_mm: Tuple[float, ...]
    ruler_u_major_ticks_mm: Tuple[float, ...]
    ruler_v_major_ticks_mm: Tuple[float, ...]
    curved_arc_length_mm: float
    chord_from_start_mm: float
    segment_curved_mm: float
    segment_chord_mm: float
    arc_minus_chord_mm: float
    chord_to_arc_ratio: float
    curvature_inv_mm: float
    frame: str = CANONICAL_FRAME
    status: str = DEFAULT_STATUS
    requires_doctor_confirmation: bool = DEFAULT_REQUIRES_DOCTOR_CONFIRMATION
    f06_intensity_note: str = F06_INTENSITY_NOTE


@dataclass(frozen=True)
class CrossSectionSliceImage:
    """Trilinearly resampled CBCT cross-section image with uncalibrated GV (F06) label."""

    plane_index: int
    s_mm: float
    image: np.ndarray
    valid_mask: np.ndarray
    u_coords_mm: np.ndarray
    v_coords_mm: np.ndarray
    pixel_spacing_mm: float
    n_out_of_bounds: int
    intensity_label: str = F06_INTENSITY_LABEL
    frame: str = CANONICAL_FRAME
    status: str = DEFAULT_STATUS
    requires_doctor_confirmation: bool = DEFAULT_REQUIRES_DOCTOR_CONFIRMATION
    f06_intensity_note: str = F06_INTENSITY_NOTE


@dataclass(frozen=True)
class CrossSectionSet:
    """Synchronized stack of evenly spaced cross-sectional planes along a ``DentalArchCurve``."""

    arch: DentalArchCurve
    step_mm: float
    width_mm: float
    height_mm: float
    tick_step_mm: float
    planes: Tuple[CrossSectionPlane, ...]
    total_curved_arc_length_mm: float
    total_chord_length_mm: float
    overall_chord_to_arc_ratio: float
    caustic_foldover_risk: bool
    cpr_distortion_warnings: Tuple[str, ...]
    slices: Optional[Tuple[CrossSectionSliceImage, ...]] = None
    intensity_label: Optional[str] = None
    frame: str = CANONICAL_FRAME
    status: str = DEFAULT_STATUS
    requires_doctor_confirmation: bool = DEFAULT_REQUIRES_DOCTOR_CONFIRMATION
    f06_intensity_note: str = F06_INTENSITY_NOTE


@dataclass(frozen=True)
class CanalCrossSectionHit:
    """Exact intersection (or coplanar segment) of a polyline with a cross-section plane."""

    segment_index: int
    segment_t: float
    u_buccal_mm: float
    v_vertical_mm: float
    point_lps: Tuple[float, float, float]
    piercing_angle_deg: float
    angle_from_normal_deg: float
    in_plane_bounds: bool
    is_coplanar_segment: bool = False
    coplanar_start_uv_mm: Optional[Tuple[float, float]] = None
    coplanar_end_uv_mm: Optional[Tuple[float, float]] = None
    canal_radius_mm: Optional[float] = None
    safety_radius_mm: Optional[float] = None


@dataclass(frozen=True)
class PolylineCrossSectionProjection:
    """Projection of a 3D mandibular canal polyline onto one cross-section plane."""

    polyline_id: str
    plane_index: int
    s_mm: float
    hits: Tuple[CanalCrossSectionHit, ...]
    canal_radius_mm: Optional[float]
    safety_margin_mm: Optional[float]
    frame: str = CANONICAL_FRAME
    status: str = DEFAULT_STATUS
    requires_doctor_confirmation: bool = DEFAULT_REQUIRES_DOCTOR_CONFIRMATION
    f06_intensity_note: str = F06_INTENSITY_NOTE


@dataclass(frozen=True)
class ImplantCrossSectionProjection:
    """Projection of an ``ImplantPlan`` cylinder onto a cross-section plane."""

    plane_index: int
    s_mm: float
    selection_mode: str
    distance_to_arch_center_mm: float
    signed_plane_offset_mm: float
    platform_uv_mm: Tuple[float, float]
    apex_uv_mm: Tuple[float, float]
    platform_w_mm: float
    apex_w_mm: float
    diameter_mm: float
    platform_diameter_mm: float
    apex_diameter_mm: float
    length_mm: float
    out_of_plane_angle_deg: float
    outline_uv_mm: Tuple[Tuple[float, float], ...]
    intersects_plane: bool
    axis_plane_crossing_uv_mm: Optional[Tuple[float, float]]
    crossing_ellipse_semi_axes_mm: Optional[Tuple[float, float]]
    min_canal_center_distance_2d_mm: Optional[float]
    min_canal_surface_clearance_2d_mm: Optional[float]
    canal_safety_ring_radius_mm: Optional[float]
    canal_hit_count: int
    frame: str = CANONICAL_FRAME
    status: str = DEFAULT_STATUS
    requires_doctor_confirmation: bool = DEFAULT_REQUIRES_DOCTOR_CONFIRMATION
    f06_intensity_note: str = F06_INTENSITY_NOTE


# ---------------------------------------------------------------------------
# Internal Spline, Quadrature, Frame & CPR Helpers
# ---------------------------------------------------------------------------


def _gl_segment_arc_length(cs: CubicSpline, a: float, b: float) -> float:
    """Integrate 3D spline speed ``||C'(t)||`` over ``[a, b]`` via 16-pt Gauss-Legendre."""
    if b <= a:
        return 0.0
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    tau = half * _GL_NODES_16 + mid
    deriv = np.asarray(cs(tau, 1), dtype=np.float64)
    speeds = np.linalg.norm(deriv, axis=1)
    if not np.all(np.isfinite(speeds)):
        raise ArchCrossSectionError("Spline speed integration encountered non-finite values")
    return float(half * np.sum(_GL_WEIGHTS_16 * speeds))


def _invert_arc_length(
    cs: CubicSpline,
    knots_t: np.ndarray,
    knots_s: np.ndarray,
    target_s: float,
) -> float:
    """Invert ``s(t) = target_s`` via safeguarded Newton using 16-pt Gauss-Legendre.

    ``knots_t`` must match ``cs.x`` (spline breakpoints) while ``knots_s`` holds the
    corresponding cumulative arc-length at each breakpoint.
    """
    total_len = float(knots_s[-1])
    if target_s <= 0.0:
        return float(knots_t[0])
    if target_s >= total_len:
        return float(knots_t[-1])

    seg_idx = int(np.searchsorted(knots_s, target_s, side="right")) - 1
    seg_idx = max(0, min(seg_idx, len(knots_s) - 2))
    a = float(knots_t[seg_idx])
    b = float(knots_t[seg_idx + 1])
    s_a = float(knots_s[seg_idx])
    s_b = float(knots_s[seg_idx + 1])
    seg_len = s_b - s_a
    if seg_len <= 0.0:
        return a

    local_target = target_s - s_a
    lo, hi = a, b
    t = a + (b - a) * (local_target / seg_len)
    tol = max(_ARC_INV_TOL_MM, 1e-13 * max(total_len, 1.0))
    for _ in range(_ARC_INV_MAX_ITERS):
        err = _gl_segment_arc_length(cs, a, t) - local_target
        if abs(err) <= tol:
            return t
        if err < 0.0:
            lo = t
        else:
            hi = t
        sp = float(np.linalg.norm(np.asarray(cs(t, 1), dtype=np.float64)))
        if math.isfinite(sp) and sp > _DEGENERATE_EPS:
            cand = t - err / sp
            t = cand if (lo < cand < hi) else 0.5 * (lo + hi)
        else:
            t = 0.5 * (lo + hi)
        if hi - lo <= 1e-14 * max(abs(t), 1.0):
            return 0.5 * (lo + hi)
    return t


def _eval_spline_curvature(cs: CubicSpline, t: Union[float, np.ndarray]) -> Any:
    """Evaluate exact analytic 3D curvature ``||C'(t) x C''(t)|| / ||C'(t)||^3``."""
    d1 = np.asarray(cs(t, 1), dtype=np.float64)
    d2 = np.asarray(cs(t, 2), dtype=np.float64)
    if d1.ndim == 1:
        speed = float(np.linalg.norm(d1))
        if not math.isfinite(speed) or speed <= _DEGENERATE_EPS:
            raise ArchCrossSectionError("Degenerate zero tangent speed during curvature evaluation")
        cross_norm = float(np.linalg.norm(np.cross(d1, d2)))
        kappa = cross_norm / (speed * speed * speed)
        if not math.isfinite(kappa):
            raise ArchCrossSectionError("Non-finite curvature encountered")
        return _clean_zero(kappa)

    speeds = np.linalg.norm(d1, axis=1)
    if np.any(~np.isfinite(speeds)) or np.any(speeds <= _DEGENERATE_EPS):
        raise ArchCrossSectionError("Degenerate zero tangent speed during curvature evaluation")
    cross_norms = np.linalg.norm(np.cross(d1, d2), axis=1)
    kappa_arr = cross_norms / (speeds * speeds * speeds)
    if not np.all(np.isfinite(kappa_arr)):
        raise ArchCrossSectionError("Non-finite curvature encountered")
    return kappa_arr


def _check_no_duplicate_points(pts: np.ndarray, name: str) -> None:
    with np.errstate(over="ignore", invalid="ignore"):
        diffs_adj = np.diff(pts, axis=0)
        seg_lens = np.linalg.norm(diffs_adj, axis=1)
    if np.any(~np.isfinite(seg_lens)):
        raise ArchCrossSectionError(f"{name}: coordinate overflow during segment-length check")
    if np.any(seg_lens <= _DUP_POINT_EPS_MM):
        raise ArchCrossSectionError(f"{name}: contains duplicate or near-zero consecutive points")
    if len(pts) <= 200:
        with np.errstate(over="ignore", invalid="ignore"):
            diffs = pts[:, None, :] - pts[None, :, :]
            dist_mat = np.linalg.norm(diffs, axis=2)
        if not np.all(np.isfinite(dist_mat)):
            raise ArchCrossSectionError(f"{name}: coordinate overflow during duplicate-point check")
        np.fill_diagonal(dist_mat, np.inf)
        if float(np.min(dist_mat)) <= _DUP_POINT_EPS_MM:
            raise ArchCrossSectionError(f"{name}: contains duplicate points")
    else:
        tree = cKDTree(pts)
        pairs = tree.query_pairs(r=_DUP_POINT_EPS_MM)
        if pairs:
            raise ArchCrossSectionError(f"{name}: contains duplicate points")


def _check_not_collinear(pts: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore"):
        centroid = np.mean(pts, axis=0)
        centered = pts - centroid[None, :]
    if not np.all(np.isfinite(centered)):
        raise ArchCrossSectionError(f"{name}: coordinate overflow during collinearity check")
    try:
        _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ArchCrossSectionError(f"{name}: SVD failed during collinearity check: {exc}") from exc
    s0 = float(s_vals[0])
    s1 = float(s_vals[1]) if len(s_vals) > 1 else 0.0
    if not math.isfinite(s0) or s0 <= _DEGENERATE_EPS:
        raise ArchCrossSectionError(f"{name}: degenerate point cloud (zero span)")
    if not math.isfinite(s1) or s1 / s0 <= _COLLINEAR_RATIO_MIN:
        raise ArchCrossSectionError(
            f"{name}: collinear or near-collinear control points (s1/s0={s1 / s0:.3e})"
        )
    return s_vals, vt


def _compute_arch_chirality_up(pts: np.ndarray) -> np.ndarray:
    """Compute SE(3)-equivariant ``chord(P0 -> P_end) x (-bow)`` chirality vector."""
    chord = pts[-1] - pts[0]
    chord_len = float(np.linalg.norm(chord))
    if not math.isfinite(chord_len) or chord_len <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("control_points_lps: endpoint chord is degenerate (closed loop)")
    chord_unit = chord / chord_len
    offsets = pts - 0.5 * (pts[0] + pts[-1])[None, :]
    perp = offsets - (offsets @ chord_unit)[:, None] * chord_unit[None, :]
    perp_norms = np.linalg.norm(perp, axis=1)
    max_idx = int(np.argmax(perp_norms))
    if not math.isfinite(float(perp_norms[max_idx])) or float(perp_norms[max_idx]) <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("control_points_lps: collinear relative to endpoint chord")
    bow = perp[max_idx]
    chirality_up = np.cross(chord_unit, -bow)
    if not np.all(np.isfinite(chirality_up)):
        raise ArchCrossSectionError("control_points_lps: non-finite arch chirality vector")
    return chirality_up


def _resolve_arch_plane_normal(
    pts: np.ndarray,
    vt: np.ndarray,
    occlusal_up_lps: Optional[np.ndarray],
) -> np.ndarray:
    """Return deterministic SE(3)-equivariant unit arch plane normal."""
    if occlusal_up_lps is not None:
        return occlusal_up_lps

    n_plane = vt[2].copy()
    norm_n = float(np.linalg.norm(n_plane))
    if not math.isfinite(norm_n) or norm_n <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("control_points_lps: degenerate arch plane normal")
    n_plane /= norm_n

    # SE(3)-equivariant chirality orientation: chord(P0 -> P_end) x (-bow)
    chirality_up = _compute_arch_chirality_up(pts)
    ch_norm = float(np.linalg.norm(chirality_up))
    if ch_norm > _DEGENERATE_EPS and float(np.dot(n_plane, chirality_up)) < 0.0:
        n_plane = -n_plane
    return n_plane / max(float(np.linalg.norm(n_plane)), _DEGENERATE_EPS)


def _compute_frame_from_tangent(
    deriv: np.ndarray,
    up_ref: np.ndarray,
    normal_sign: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build strict right-handed orthonormal ``(T, N, B)`` free of Frenet twist."""
    d_scale = float(np.max(np.abs(deriv)))
    if not math.isfinite(d_scale) or d_scale <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("Degenerate zero tangent vector on spline")
    d_scaled = deriv / d_scale
    d_norm = float(math.hypot(float(d_scaled[0]), float(d_scaled[1]), float(d_scaled[2])))
    t_vec = d_scaled / d_norm

    dot_up = float(np.dot(t_vec, up_ref))
    if not math.isfinite(dot_up) or abs(dot_up) >= _MAX_TANGENT_UP_COS:
        raise ArchCrossSectionError(
            "Arch tangent becomes nearly parallel to occlusal/arch-plane normal; cannot form stable frame"
        )

    n_raw = np.cross(t_vec, up_ref)
    n_norm = float(np.linalg.norm(n_raw))
    if not math.isfinite(n_norm) or n_norm <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("Degenerate buccal-lingual normal vector")
    n_vec = (normal_sign / n_norm) * n_raw

    b_raw = np.cross(t_vec, n_vec)
    b_norm = float(np.linalg.norm(b_raw))
    if not math.isfinite(b_norm) or b_norm <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("Degenerate occlusal-apical binormal vector")
    b_vec = b_raw / b_norm
    return t_vec, n_vec, b_vec


def _orthonormal_plane_basis(u_up: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return right-handed orthonormal basis ``(b1, b2)`` orthogonal to unit ``u_up``."""
    ax, ay, az = abs(float(u_up[0])), abs(float(u_up[1])), abs(float(u_up[2]))
    if ax <= ay and ax <= az:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif ay <= az:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    else:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    b1 = np.cross(ref, u_up)
    b1 /= max(float(np.linalg.norm(b1)), _DEGENERATE_EPS)
    b2 = np.cross(u_up, b1)
    b2 /= max(float(np.linalg.norm(b2)), _DEGENERATE_EPS)
    return b1, b2


def _has_self_intersection_2d(points_lps: np.ndarray, up_ref: np.ndarray) -> bool:
    """Full-resolution O(2)-invariant 2D non-adjacent segment self-intersection test."""
    n_pts = len(points_lps)
    if n_pts < 4:
        return False
    centered = points_lps - np.mean(points_lps, axis=0, keepdims=True)
    b1, b2 = _orthonormal_plane_basis(up_ref)
    qx = centered @ b1
    qy = centered @ b2
    x0, y0 = qx[:-1], qy[:-1]
    x1, y1 = qx[1:], qy[1:]
    min_x = np.minimum(x0, x1)
    max_x = np.maximum(x0, x1)
    min_y = np.minimum(y0, y1)
    max_y = np.maximum(y0, y1)
    dx = x1 - x0
    dy = y1 - y0
    lens = np.hypot(dx, dy)
    if np.any(~np.isfinite(lens)) or np.any(lens <= _DEGENERATE_EPS):
        return True
    n_segs = n_pts - 1
    for i in range(n_segs - 2):
        ax, ay = float(x0[i]), float(y0[i])
        bx, by = float(x1[i]), float(y1[i])
        li = float(lens[i])
        mix, mxx = float(min_x[i]), float(max_x[i])
        miy, mxy = float(min_y[i]), float(max_y[i])
        for j in range(i + 2, n_segs):
            if (
                float(max_x[j]) < mix
                or float(min_x[j]) > mxx
                or float(max_y[j]) < miy
                or float(min_y[j]) > mxy
            ):
                continue
            cx, cy = float(x0[j]), float(y0[j])
            dxj, dyj = float(x1[j]), float(y1[j])
            lj = float(lens[j])
            o1 = _orient2d(ax, ay, bx, by, cx, cy)
            o2 = _orient2d(ax, ay, bx, by, dxj, dyj)
            o3 = _orient2d(cx, cy, dxj, dyj, ax, ay)
            o4 = _orient2d(cx, cy, dxj, dyj, bx, by)
            tol = 1e-12 * li * lj
            if (o1 > tol and o2 < -tol or o1 < -tol and o2 > tol) and (
                o3 > tol and o4 < -tol or o3 < -tol and o4 > tol
            ):
                return True
            if (
                (abs(o1) <= tol and _point_to_segment_distance_2d(cx, cy, ax, ay, bx, by) <= 1e-12 * li)
                or (abs(o2) <= tol and _point_to_segment_distance_2d(dxj, dyj, ax, ay, bx, by) <= 1e-12 * li)
                or (abs(o3) <= tol and _point_to_segment_distance_2d(ax, ay, cx, cy, dxj, dyj) <= 1e-12 * lj)
                or (abs(o4) <= tol and _point_to_segment_distance_2d(bx, by, cx, cy, dxj, dyj) <= 1e-12 * lj)
            ):
                return True
    return False


def _downsample_indices(n_total: int, max_count: int) -> np.ndarray:
    if n_total <= max_count:
        return np.arange(n_total, dtype=np.intp)
    return np.unique(np.linspace(0, n_total - 1, max_count, dtype=np.intp))


def _check_cpr_via_canonical_qc(
    points_lps: np.ndarray,
    superior_axis_lps: np.ndarray,
    half_slab_width_mm: float,
    slice_thickness_mm: float,
    *,
    curve_id: str,
    max_qc_points: int = _CPR_MAX_POINTS,
) -> Tuple[Tuple[str, ...], Optional[float]]:
    """Delegate non-local self-intersection & caustic fold-over checks to ``ivn.cpr_distortion_qc``."""
    full_self_intersect = (
        len(points_lps) > max_qc_points and _has_self_intersection_2d(points_lps, superior_axis_lps)
    )
    idxs = _downsample_indices(len(points_lps), max_qc_points)
    sub = points_lps[idxs]
    seg_lens = np.linalg.norm(np.diff(sub, axis=0), axis=1)
    total_len = float(np.sum(seg_lens))
    if not math.isfinite(total_len) or total_len <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("CPR distortion check failed: degenerate arch length")

    # Generous non-clinical sentinels so only geometric self-intersection & caustic fold-over trigger.
    sentinel_oop = max(1e6, total_len * 100.0)
    thresholds = CprDistortionThresholds(
        min_caustic_safety_ratio=1.0,
        max_arch_kink_angle_deg=179.9,
        max_out_of_plane_deviation_mm=sentinel_oop,
        max_slice_obliquity_deg=89.9,
        max_width_exaggeration_pct=1e9,
        max_segment_length_ratio=1e9,
        min_total_arch_length_mm=1e-6,
    )
    spec = CprArchCurveSpec(
        curve_id=curve_id,
        control_points_lps=tuple(_tuple3(p) for p in sub),
        superior_axis_lps=_tuple3(superior_axis_lps),
        half_slab_width_mm=float(half_slab_width_mm),
        slice_thickness_mm=float(slice_thickness_mm),
    )
    try:
        qc = evaluate_cpr_distortion_qc(spec, site_checks=(), thresholds=thresholds, case_id=curve_id)
    except CprDistortionQCError as exc:
        raise ArchCrossSectionError(f"CPR distortion check failed: {exc}") from exc

    relevant_list = [
        reason
        for reason in qc.failure_reasons
        if reason in ("ARCH_CURVE_SELF_INTERSECTS", "CAUSTIC_SLICE_FOLDOVER_RISK")
    ]
    if full_self_intersect and "ARCH_CURVE_SELF_INTERSECTS" not in relevant_list:
        relevant_list.insert(0, "ARCH_CURVE_SELF_INTERSECTS")
    return tuple(relevant_list), qc.min_radius_of_curvature_mm


def _check_input_foldback(pts: np.ndarray, up_ref: np.ndarray) -> None:
    centered = pts - np.mean(pts, axis=0, keepdims=True)
    proj = centered - (centered @ up_ref)[:, None] * up_ref[None, :]
    seg_vecs = np.diff(proj, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    if np.any(~np.isfinite(seg_lens)) or np.any(seg_lens <= _DUP_POINT_EPS_MM):
        raise ArchCrossSectionError(
            "control_points_lps: degenerate segment after projection onto arch plane"
        )
    if len(pts) >= 3:
        seg_dirs = seg_vecs / seg_lens[:, None]
        adj_dots = np.sum(seg_dirs[:-1] * seg_dirs[1:], axis=1)
        if np.any(adj_dots <= _FOLDBACK_COS_MIN):
            raise ArchCrossSectionError(
                "CPR_DISTORTION_WARNING: arch control points fold back (~180 deg kink)"
            )


def _build_ruler_ticks(half_span_mm: float, tick_step_mm: float) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Build symmetric millimeter ruler ticks centered at 0.0."""
    n_half = int(math.floor(half_span_mm / tick_step_mm + _ULP_GRID_SNAP_TOL))
    ticks = tuple(_clean_zero(i * tick_step_mm) for i in range(-n_half, n_half + 1))
    major_step = 5.0
    if abs(round(major_step / tick_step_mm) * tick_step_mm - major_step) <= 1e-9:
        major_ticks = tuple(t for t in ticks if abs(t / major_step - round(t / major_step)) <= 1e-9)
    else:
        major_ticks = tuple(ticks[::5]) if ticks else ()
    return ticks, major_ticks


def _fit_natural_arc_spline(pts: np.ndarray) -> Tuple[CubicSpline, np.ndarray, np.ndarray, np.ndarray]:
    """Fit SE(3)-equivariant centroid-centered natural ``CubicSpline`` parameterized by arc-length.

    Returns ``(spline, spline_knots_t, knots_s, spline_origin_lps)`` where
    ``spline.x`` strictly equals ``spline_knots_t`` and ``knots_s`` holds the exact
    16-point Gauss-Legendre cumulative arc-length at each breakpoint.
    """
    origin = np.mean(pts, axis=0)
    pts_c = pts - origin[None, :]
    chord_steps = np.linalg.norm(np.diff(pts_c, axis=0), axis=1)
    if np.any(~np.isfinite(chord_steps)) or np.any(chord_steps <= _DUP_POINT_EPS_MM):
        raise ArchCrossSectionError("control_points_lps: zero-length 3D segment")
    knots_t = np.concatenate([[0.0], np.cumsum(chord_steps)])
    cs: Optional[CubicSpline] = None
    for _ in range(_ARC_PARAM_MAX_ITERS):
        try:
            cs = CubicSpline(knots_t, pts_c, axis=0, bc_type="natural")
        except (ValueError, np.linalg.LinAlgError) as exc:
            raise ArchCrossSectionError(f"Natural CubicSpline fit failed: {exc}") from exc
        seg_lens = [
            _gl_segment_arc_length(cs, float(knots_t[i]), float(knots_t[i + 1]))
            for i in range(len(knots_t) - 1)
        ]
        if any((not math.isfinite(sl)) or sl <= _DUP_POINT_EPS_MM for sl in seg_lens):
            raise ArchCrossSectionError("Natural CubicSpline produced degenerate segment arc length")
        new_knots = np.concatenate([[0.0], np.cumsum(seg_lens)])
        max_delta = float(np.max(np.abs(new_knots - knots_t)))
        knots_t = new_knots
        if max_delta <= _ARC_PARAM_CONV_TOL_MM:
            break
    # Final spline fit on converged knot parameters; keep spline_knots_t & knots_s distinct!
    try:
        cs = CubicSpline(knots_t, pts_c, axis=0, bc_type="natural")
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ArchCrossSectionError(f"Natural CubicSpline fit failed: {exc}") from exc
    final_seg_lens = [
        _gl_segment_arc_length(cs, float(knots_t[i]), float(knots_t[i + 1]))
        for i in range(len(knots_t) - 1)
    ]
    if any((not math.isfinite(sl)) or sl <= _DUP_POINT_EPS_MM for sl in final_seg_lens):
        raise ArchCrossSectionError("Natural CubicSpline produced degenerate final arc length")
    knots_s = np.concatenate([[0.0], np.cumsum(final_seg_lens)])
    return cs, knots_t, knots_s, origin


# ---------------------------------------------------------------------------
# Public API 1: Teeth Point Cloud Arch Extraction & Arch Curve Fitting
# ---------------------------------------------------------------------------


def extract_arch_control_points_from_teeth(
    teeth_points_lps: Any,
    occlusal_up_lps: Any,
    *,
    n_control_points: int = 13,
    occlusal_band_fraction: float = 0.6,
) -> np.ndarray:
    """Extract ordered SE(3)-equivariant dental arch ridge control points from teeth points.

    Requires ``teeth_points_lps`` shape ``(N >= 500, 3)`` and non-zero ``occlusal_up_lps``.
    Orders output control points Right -> Left in ``CBCT_LPS`` using a PCA-free
    SE(3)-equivariant posterior inter-molar angular opening detector (immune to
    narrow/deep horseshoe arches and ``s1/s0 == 1.0`` eigenvector ambiguity).
    """
    pts = _as_points_nx3(teeth_points_lps, "teeth_points_lps", min_rows=MIN_TEETH_POINTS)
    u_up = _as_unit_vec3(occlusal_up_lps, "occlusal_up_lps")
    n_ctrl = _as_exact_int(n_control_points, "n_control_points")
    if n_ctrl < 3 or n_ctrl > 201:
        raise ArchCrossSectionError(f"n_control_points must be in [3, 201], got {n_ctrl}")
    band_frac = _as_finite_float(occlusal_band_fraction, "occlusal_band_fraction")
    if not (0.1 <= band_frac <= 1.0):
        raise ArchCrossSectionError(
            f"occlusal_band_fraction must be in [0.1, 1.0], got {band_frac}"
        )

    origin = np.mean(pts, axis=0)
    q_all = pts - origin[None, :]
    h_all = q_all @ u_up
    half_trim = 0.5 * (1.0 - band_frac) * 100.0
    h_lo = float(np.percentile(h_all, half_trim))
    h_hi = float(np.percentile(h_all, 100.0 - half_trim))
    if band_frac >= 1.0 or abs(h_hi - h_lo) <= _DEGENERATE_EPS:
        band_mask = np.ones(len(pts), dtype=bool)
    else:
        band_mask = (h_all >= h_lo) & (h_all <= h_hi)
    q_band = q_all[band_mask]
    h_band = h_all[band_mask]
    if len(q_band) < 30:
        raise ArchCrossSectionError("teeth_points_lps: insufficient points inside occlusal band")

    q_plane = q_band - h_band[:, None] * u_up[None, :]
    q_plane_center = np.mean(q_plane, axis=0)
    q_plane_c = q_plane - q_plane_center[None, :]
    _, s_vals, _ = np.linalg.svd(q_plane_c, full_matrices=False)
    if float(s_vals[0]) <= _DEGENERATE_EPS or float(s_vals[1]) / float(s_vals[0]) <= _COLLINEAR_RATIO_MIN:
        raise ArchCrossSectionError("teeth_points_lps: degenerate or collinear projection in occlusal plane")

    # SE(3)-equivariant PCA-free posterior opening detector:
    # Find the unique largest empty angular gap around the occlusal centroid (posterior inter-molar opening).
    # Immune to narrow/deep horseshoe arches (AP >= ML) and s1/s0 == 1.0 PCA eigenvector ties.
    b1, b2 = _orthonormal_plane_basis(u_up)
    c1 = q_plane_c @ b1
    c2 = q_plane_c @ b2
    radii = np.hypot(c1, c2)
    max_r = float(np.max(radii))
    if not math.isfinite(max_r) or max_r <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("teeth_points_lps: zero radial span in occlusal plane")
    keep = radii > 1e-6 * max_r
    if int(np.count_nonzero(keep)) < 30:
        raise ArchCrossSectionError("teeth_points_lps: insufficient non-degenerate points in occlusal plane")

    angles = np.sort(np.arctan2(c2[keep], c1[keep]))
    gaps = np.empty_like(angles)
    gaps[:-1] = angles[1:] - angles[:-1]
    gaps[-1] = (angles[0] + 2.0 * math.pi) - angles[-1]
    gap_order = np.argsort(gaps)
    max_idx = int(gap_order[-1])
    max_gap = float(gaps[max_idx])
    second_gap = float(gaps[gap_order[-2]]) if len(gaps) > 1 else 0.0
    if not math.isfinite(max_gap) or max_gap < _TEETH_MIN_POSTERIOR_GAP_RAD:
        raise ArchCrossSectionError(
            "teeth_points_lps: closed/solid cloud has no detectable posterior arch opening"
        )
    if second_gap >= _TEETH_MAX_SECOND_GAP_RATIO * max_gap:
        raise ArchCrossSectionError(
            "teeth_points_lps: ambiguous symmetric openings; cannot resolve anterior direction"
        )

    th_post = float(angles[max_idx]) + 0.5 * max_gap
    u_post = math.cos(th_post) * b1 + math.sin(th_post) * b2
    u_post /= max(float(np.linalg.norm(u_post)), _DEGENERATE_EPS)
    e2 = -u_post  # anterior bow direction
    # Right -> Left axis in CBCT_LPS (matches ivn.pano when u_up=+Z, e2=-Y anterior -> e1=+X Left)
    e1 = np.cross(u_up, e2)
    e1 /= max(float(np.linalg.norm(e1)), _DEGENERATE_EPS)

    x1 = q_plane_c @ e1
    y2 = q_plane_c @ e2
    span_y2 = float(np.max(y2) - np.min(y2))
    if not math.isfinite(span_y2) or span_y2 <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("teeth_points_lps: zero anterior-posterior span in occlusal plane")
    pole_x1 = 0.5 * (float(np.min(x1)) + float(np.max(x1)))
    pole_y2 = float(np.min(y2)) - 0.1 * span_y2
    theta = np.arctan2(y2 - pole_y2, x1 - pole_x1)

    th_lo = float(np.percentile(theta, 2.0))
    th_hi = float(np.percentile(theta, 98.0))
    if not math.isfinite(th_lo) or not math.isfinite(th_hi) or (th_hi - th_lo) <= 1e-3:
        raise ArchCrossSectionError("teeth_points_lps: angular span too narrow to extract arch curve")

    edges = np.linspace(th_lo, th_hi, n_ctrl + 1)
    # Order descending in theta: Right (theta near pi) -> Anterior (pi/2) -> Left (0)
    # Use global occlusal-band median height to avoid vertical sawtooth spikes from crown/root sampling.
    h_arch = float(np.median(h_band))
    bins_xy: list[Tuple[float, float]] = []
    for idx in range(n_ctrl - 1, -1, -1):
        lo_e = float(edges[idx])
        hi_e = float(edges[idx + 1])
        if idx == 0:
            in_bin = (theta >= lo_e - 1e-12) & (theta <= hi_e)
        elif idx == n_ctrl - 1:
            in_bin = (theta >= lo_e) & (theta <= hi_e + 1e-12)
        else:
            in_bin = (theta >= lo_e) & (theta < hi_e)
        if int(np.count_nonzero(in_bin)) == 0:
            continue
        bins_xy.append((float(np.median(x1[in_bin])), float(np.median(y2[in_bin]))))

    if len(bins_xy) < 3:
        raise ArchCrossSectionError(
            f"teeth_points_lps: only {len(bins_xy)} populated angular bins (need >= 3)"
        )

    xy_arr = np.asarray(bins_xy, dtype=np.float64)
    # Single SE(3)-equivariant 3-tap smoothing pass removes bin-median buccolingual jitter.
    if len(xy_arr) >= 5:
        xy_smooth = xy_arr.copy()
        xy_smooth[1:-1] = 0.25 * xy_arr[:-2] + 0.5 * xy_arr[1:-1] + 0.25 * xy_arr[2:]
        xy_arr = xy_smooth

    plane_origin = origin + q_plane_center
    extracted = plane_origin[None, :] + xy_arr[:, 0:1] * e1[None, :] + xy_arr[:, 1:2] * e2[None, :] + h_arch * u_up[None, :]
    return extracted


def fit_dental_arch_curve(
    control_points_lps: Any = None,
    *,
    teeth_points_lps: Any = None,
    occlusal_up_lps: Any = None,
    min_radius_mm: float = DEFAULT_MIN_RADIUS_MM,
    n_samples: int = 201,
    n_teeth_control_points: int = 13,
    occlusal_band_fraction: float = 0.6,
) -> DentalArchCurve:
    """Fit an arc-length-parameterized natural cubic dental arch spline in ``CBCT_LPS`` (mm).

    Pass EITHER ordered ``control_points_lps`` ``(K >= 3, 3)`` OR ``teeth_points_lps``
    ``(N >= 500, 3)`` together with ``occlusal_up_lps``. When ``occlusal_up_lps`` is
    provided, reversed Left -> Right control points are canonicalized to Right -> Left
    (matching ``ivn.pano.fit_arch_curve``) in a strictly SE(3)-equivariant manner.
    """
    has_ctrl = control_points_lps is not None
    has_teeth = teeth_points_lps is not None
    if has_ctrl == has_teeth:
        raise ArchCrossSectionError(
            "Provide exactly one of control_points_lps or teeth_points_lps"
        )

    min_r = _as_positive_float(min_radius_mm, "min_radius_mm")
    n_samp = _as_exact_int(n_samples, "n_samples")
    if n_samp < 11:
        raise ArchCrossSectionError(f"n_samples must be >= 11, got {n_samp}")

    up_input: Optional[np.ndarray] = None
    if occlusal_up_lps is not None:
        up_input = _as_unit_vec3(occlusal_up_lps, "occlusal_up_lps")

    if has_teeth:
        if up_input is None:
            raise ArchCrossSectionError(
                "occlusal_up_lps is required when fitting from teeth_points_lps"
            )
        pts = extract_arch_control_points_from_teeth(
            teeth_points_lps,
            up_input,
            n_control_points=n_teeth_control_points,
            occlusal_band_fraction=occlusal_band_fraction,
        )
        source = "teeth_points"
    else:
        pts = _as_points_nx3(control_points_lps, "control_points_lps", min_rows=3)
        source = "control_points"

    _check_no_duplicate_points(pts, "control_points_lps")
    _, vt = _check_not_collinear(pts, "control_points_lps")
    # Canonicalize reversed Left->Right control points to Right->Left when occlusal_up_lps is supplied
    # (100% SE(3)-equivariant: dot((R*chord) x (R*-bow), R*up) == dot(chord x -bow, up) for all R in SO(3)).
    if source == "control_points" and up_input is not None:
        chirality_up = _compute_arch_chirality_up(pts)
        ch_norm = float(np.linalg.norm(chirality_up))
        if ch_norm > _DEGENERATE_EPS and float(np.dot(chirality_up, up_input)) / ch_norm < -1e-6:
            pts = pts[::-1].copy()
    up_ref = _resolve_arch_plane_normal(pts, vt, up_input)
    _check_input_foldback(pts, up_ref)

    # Check control polyline self-intersection & fold-over via canonical CPR distortion QC
    ctrl_cpr_reasons, _ = _check_cpr_via_canonical_qc(
        pts,
        up_ref,
        half_slab_width_mm=min_r,
        slice_thickness_mm=DEFAULT_STEP_MM,
        curve_id="arch_ctrl_qc",
    )
    if "ARCH_CURVE_SELF_INTERSECTS" in ctrl_cpr_reasons:
        raise ArchCrossSectionError(
            "CPR_DISTORTION_WARNING: arch control points self-intersect in the arch plane"
        )

    # Fit SE(3)-equivariant centroid-centered arc-length-parameterized natural cubic spline
    cs, knots_t, knots_s, spline_origin = _fit_natural_arc_spline(pts)
    total_len = float(knots_s[-1])
    if not math.isfinite(total_len) or total_len <= _DEGENERATE_EPS:
        raise ArchCrossSectionError(f"Invalid fitted arch arc length: {total_len}")
    total_chord = float(np.linalg.norm(pts[-1] - pts[0]))

    # Dense uniform arc-length sampling for unbiased centroid & normal-sign orientation
    dense_count = max(n_samp, 513, 32 * (len(pts) - 1) + 1)
    dense_count = min(dense_count, 4097)
    s_dense = np.linspace(0.0, total_len, dense_count, dtype=np.float64)
    t_dense = np.array(
        [_invert_arc_length(cs, knots_t, knots_s, float(sv)) for sv in s_dense], dtype=np.float64
    )
    p_dense = np.asarray(cs(t_dense), dtype=np.float64) + spline_origin[None, :]
    d1_dense = np.asarray(cs(t_dense, 1), dtype=np.float64)

    # Knot-aware QC parameter grid guarantees every tiny segment is checked for kinks & loops
    per_seg_sub = 16 if len(knots_t) <= 128 else (4 if len(knots_t) <= 512 else 2)
    seg_t_parts = [
        np.linspace(float(knots_t[i]), float(knots_t[i + 1]), per_seg_sub + 1, dtype=np.float64)
        for i in range(len(knots_t) - 1)
    ]
    t_qc = np.unique(np.concatenate([t_dense, *seg_t_parts]))
    p_qc_all = np.asarray(cs(t_qc), dtype=np.float64) + spline_origin[None, :]
    kappa_qc = _eval_spline_curvature(cs, t_qc)

    # Collapse near-coincident consecutive samples (e.g. t_dense landing within ULP of a knot subdivision)
    # strictly for CprArchCurveSpec validation while evaluating curvature at every t_qc point.
    keep_cpr = [0]
    p_qc_rel = p_qc_all - p_qc_all[0:1]
    p_qc_proj = p_qc_rel - (p_qc_rel @ up_ref)[:, None] * up_ref[None, :]
    for idx_q in range(1, len(p_qc_all) - 1):
        prev_i = keep_cpr[-1]
        if (
            float(np.linalg.norm(p_qc_all[idx_q] - p_qc_all[prev_i])) > 1e-11
            and float(np.linalg.norm(p_qc_proj[idx_q] - p_qc_proj[prev_i])) > 1e-11
            and float(np.linalg.norm(p_qc_all[-1] - p_qc_all[idx_q])) > 1e-11
            and float(np.linalg.norm(p_qc_proj[-1] - p_qc_proj[idx_q])) > 1e-11
        ):
            keep_cpr.append(idx_q)
    if len(p_qc_all) > 1:
        keep_cpr.append(len(p_qc_all) - 1)
    p_qc = p_qc_all[keep_cpr]

    # Check spline self-intersection at full resolution (+ canonical CPR QC on <= 257 pts for speed)
    spline_cpr_reasons, _ = _check_cpr_via_canonical_qc(
        p_qc,
        up_ref,
        half_slab_width_mm=min_r,
        slice_thickness_mm=DEFAULT_STEP_MM,
        curve_id="arch_spline_qc",
        max_qc_points=_CPR_SPLINE_MAX_POINTS,
    )
    if "ARCH_CURVE_SELF_INTERSECTS" in spline_cpr_reasons:
        raise ArchCrossSectionError(
            "CPR_DISTORTION_WARNING: fitted natural cubic arch spline self-intersects"
        )

    max_kappa = float(np.max(kappa_qc))
    min_curv_radius = float(1.0 / max_kappa) if max_kappa > 1e-12 else float("inf")
    if min_curv_radius < min_r:
        raise ArchCrossSectionError(
            f"CPR_DISTORTION_WARNING: sharp kink detected — minimum curvature radius "
            f"{min_curv_radius:.4f} mm < min_radius_mm={min_r:.4f} mm"
        )

    # Determine single global outward/buccal normal sign relative to arch centroid (never flips!)
    centroid = np.mean(p_dense, axis=0)
    t_unit_dense = d1_dense / np.linalg.norm(d1_dense, axis=1, keepdims=True)
    if np.any(np.abs(t_unit_dense @ up_ref) >= _MAX_TANGENT_UP_COS):
        raise ArchCrossSectionError(
            "Arch spline tangent becomes nearly parallel to occlusal/arch-plane normal"
        )
    n_cand_raw = np.cross(t_unit_dense, up_ref[None, :])
    n_cand_norms = np.linalg.norm(n_cand_raw, axis=1, keepdims=True)
    if np.any(~np.isfinite(n_cand_norms)) or np.any(n_cand_norms <= _DEGENERATE_EPS):
        raise ArchCrossSectionError("Degenerate buccal-lingual normal candidate on fitted spline")
    n_cand = n_cand_raw / n_cand_norms
    radial_dots = np.sum((p_dense - centroid[None, :]) * n_cand, axis=1)
    vote = float(np.sum(radial_dots))
    abs_vote_scale = max(1.0, float(np.sum(np.abs(radial_dots))))
    if abs(vote) > 1e-9 * abs_vote_scale:
        normal_sign = 1.0 if vote >= 0.0 else -1.0
    else:
        mid_idx = len(p_dense) // 2
        bow_mid = p_dense[mid_idx] - 0.5 * (p_dense[0] + p_dense[-1])
        mid_dot = float(np.dot(bow_mid, n_cand[mid_idx]))
        if abs(mid_dot) <= _DEGENERATE_EPS:
            raise ArchCrossSectionError("Cannot determine outward buccal normal sign unambiguously")
        normal_sign = 1.0 if mid_dot >= 0.0 else -1.0

    # Verify smooth continuity (zero sign flips) along dense samples
    n_dense = normal_sign * n_cand
    adj_n_dots = np.sum(n_dense[:-1] * n_dense[1:], axis=1)
    if np.any(adj_n_dots <= 0.0):
        raise ArchCrossSectionError("CPR_DISTORTION_WARNING: buccal normal reversed direction along arch")

    # Build requested uniform arc-length samples and strict right-handed orthonormal frames
    sample_s = np.linspace(0.0, total_len, n_samp, dtype=np.float64)
    sample_t = np.array(
        [_invert_arc_length(cs, knots_t, knots_s, float(sv)) for sv in sample_s], dtype=np.float64
    )
    sample_pts = np.asarray(cs(sample_t), dtype=np.float64) + spline_origin[None, :]
    sample_d1 = np.asarray(cs(sample_t, 1), dtype=np.float64)
    sample_kappa = _eval_spline_curvature(cs, sample_t)

    sample_tans = np.empty((n_samp, 3), dtype=np.float64)
    sample_norms = np.empty((n_samp, 3), dtype=np.float64)
    sample_binorms = np.empty((n_samp, 3), dtype=np.float64)
    for i in range(n_samp):
        t_v, n_v, b_v = _compute_frame_from_tangent(sample_d1[i], up_ref, normal_sign)
        _assert_orthonormal_right_handed(t_v, n_v, b_v, f"sample[{i}]")
        sample_tans[i] = t_v
        sample_norms[i] = n_v
        sample_binorms[i] = b_v

    warnings: list[str] = []
    if "CAUSTIC_SLICE_FOLDOVER_RISK" in spline_cpr_reasons:
        warnings.append(
            f"CAUSTIC_SLICE_FOLDOVER_RISK: non-local slab clearance warning at half_width={min_r:.2f} mm"
        )

    return DentalArchCurve(
        control_points_lps=_readonly(pts),
        knots_s_mm=_readonly(knots_s),
        sample_s_mm=_readonly(sample_s),
        sample_points_lps=_readonly(sample_pts),
        sample_tangents_lps=_readonly(sample_tans),
        sample_normals_lps=_readonly(sample_norms),
        sample_binormals_lps=_readonly(sample_binorms),
        sample_curvature_inv_mm=_readonly(sample_kappa),
        total_arc_length_mm=_clean_zero(total_len),
        total_chord_length_mm=_clean_zero(total_chord),
        min_curvature_radius_mm=min_curv_radius,
        max_curvature_inv_mm=_clean_zero(max_kappa),
        centroid_lps=_tuple3(centroid),
        arch_plane_normal_lps=_tuple3(up_ref),
        occlusal_up_lps=_tuple3(up_input) if up_input is not None else None,
        normal_sign=normal_sign,
        source=source,
        min_radius_threshold_mm=min_r,
        cpr_distortion_warnings=tuple(warnings),
        _spline=cs,
        _spline_knots_t=_readonly(knots_t),
        _spline_origin_lps=_readonly(spline_origin),
    )


# ---------------------------------------------------------------------------
# Public API 2: Cross-Section Planes & CBCT Volume Slicing (F06)
# ---------------------------------------------------------------------------


def sample_cross_section_volume(
    plane: CrossSectionPlane,
    volume_kji: Any,
    ijk_to_lps_4x4: Any,
    *,
    pixel_spacing_mm: Optional[float] = None,
) -> CrossSectionSliceImage:
    """Sample a 3D CBCT volume ``volume_kji[k, j, i]`` onto ``plane`` via trilinear interpolation.

    Out-of-bounds pixels are masked cleanly (``valid_mask=False``, ``image=NaN``).
    Intensities are strictly labeled ``"GV chưa hiệu chuẩn (F06)"`` with zero HU claims.
    """
    if not isinstance(plane, CrossSectionPlane):
        raise ArchCrossSectionError("plane: expected CrossSectionPlane")
    vol_arr = _as_numeric_array(volume_kji, "volume_kji") if not isinstance(volume_kji, np.ndarray) else volume_kji
    if not isinstance(vol_arr, np.ndarray) or vol_arr.ndim != 3 or vol_arr.size == 0:
        raise ArchCrossSectionError("volume_kji: expected non-empty 3D numeric array [k, j, i]")
    if vol_arr.dtype == np.bool_ or vol_arr.dtype.kind not in "fiu":
        raise ArchCrossSectionError(f"volume_kji: expected real numeric dtype, got {vol_arr.dtype}")

    try:
        ijk_to_lps = validate_voxel_affine(ijk_to_lps_4x4, name="ijk_to_lps_4x4")
    except GeometryError as exc:
        raise ArchCrossSectionError(f"ijk_to_lps_4x4: {exc}") from exc

    try:
        lps_to_ijk = np.linalg.inv(ijk_to_lps)
    except np.linalg.LinAlgError as exc:
        raise ArchCrossSectionError("ijk_to_lps_4x4: matrix is singular") from exc
    if not np.all(np.isfinite(lps_to_ijk)):
        raise ArchCrossSectionError("ijk_to_lps_4x4: inverse contains non-finite values")

    if pixel_spacing_mm is None:
        vox_spacings = np.linalg.norm(ijk_to_lps[:3, :3], axis=0)
        sp_mm = float(np.min(vox_spacings))
        if not math.isfinite(sp_mm) or sp_mm <= 0.0:
            raise ArchCrossSectionError("Cannot derive positive pixel_spacing_mm from ijk_to_lps_4x4")
    else:
        sp_mm = _as_positive_float(pixel_spacing_mm, "pixel_spacing_mm")

    q_u = plane.width_mm / sp_mm
    q_v = plane.height_mm / sp_mm
    n_u = max(2, (int(round(q_u)) if abs(q_u - round(q_u)) <= _ULP_GRID_SNAP_TOL else int(math.floor(q_u))) + 1)
    n_v = max(2, (int(round(q_v)) if abs(q_v - round(q_v)) <= _ULP_GRID_SNAP_TOL else int(math.floor(q_v))) + 1)
    half_u = 0.5 * float(n_u - 1) * sp_mm
    half_v = 0.5 * float(n_v - 1) * sp_mm
    # col 0 = lingual (-u) -> col W-1 = buccal (+u); row 0 = top (+v) -> row H-1 = bottom (-v)
    u_coords = -half_u + np.arange(n_u, dtype=np.float64) * sp_mm
    v_coords = half_v - np.arange(n_v, dtype=np.float64) * sp_mm

    plane_to_ijk = lps_to_ijk @ plane.plane_to_lps
    du_ijk = plane_to_ijk[:3, 0]
    dv_ijk = plane_to_ijk[:3, 1]
    c_ijk = plane_to_ijk[:3, 3]

    pts_ijk = (
        c_ijk[None, None, :]
        + u_coords[None, :, None] * du_ijk[None, None, :]
        + v_coords[:, None, None] * dv_ijk[None, None, :]
    )
    i_grid = pts_ijk[:, :, 0]
    j_grid = pts_ijk[:, :, 1]
    k_grid = pts_ijk[:, :, 2]

    nk, nj, ni = int(vol_arr.shape[0]), int(vol_arr.shape[1]), int(vol_arr.shape[2])
    in_bounds = (
        (i_grid >= -_FOV_INDEX_EPS)
        & (i_grid <= float(ni - 1) + _FOV_INDEX_EPS)
        & (j_grid >= -_FOV_INDEX_EPS)
        & (j_grid <= float(nj - 1) + _FOV_INDEX_EPS)
        & (k_grid >= -_FOV_INDEX_EPS)
        & (k_grid <= float(nk - 1) + _FOV_INDEX_EPS)
    )
    n_oob = int(np.count_nonzero(~in_bounds))

    vol_f64 = np.asarray(vol_arr, dtype=np.float64)
    sampled = np.full((n_v, n_u), np.nan, dtype=np.float64)
    if np.any(in_bounds):
        k_in = np.clip(k_grid[in_bounds], 0.0, float(nk - 1))
        j_in = np.clip(j_grid[in_bounds], 0.0, float(nj - 1))
        i_in = np.clip(i_grid[in_bounds], 0.0, float(ni - 1))
        coords = np.vstack([k_in, j_in, i_in])
        vals = map_coordinates(vol_f64, coords, order=1, mode="nearest")
        if not np.all(np.isfinite(vals)):
            raise ArchCrossSectionError(
                "volume_kji: contains non-finite voxel intensities inside slice FOV"
            )
        sampled[in_bounds] = vals

    return CrossSectionSliceImage(
        plane_index=plane.index,
        s_mm=plane.s_mm,
        image=_readonly(sampled),
        valid_mask=_readonly(in_bounds),
        u_coords_mm=_readonly(u_coords),
        v_coords_mm=_readonly(v_coords),
        pixel_spacing_mm=sp_mm,
        n_out_of_bounds=n_oob,
    )


def generate_cross_section_planes(
    arch: DentalArchCurve,
    *,
    step_mm: float = DEFAULT_STEP_MM,
    width_mm: float = 20.0,
    height_mm: float = 25.0,
    tick_step_mm: float = 1.0,
    volume_kji: Any = None,
    ijk_to_lps_4x4: Any = None,
    pixel_spacing_mm: Optional[float] = None,
) -> CrossSectionSet:
    """Generate evenly spaced synchronized cross-sectional slice planes along ``arch``."""
    if not isinstance(arch, DentalArchCurve):
        raise ArchCrossSectionError("arch: expected DentalArchCurve")
    st_mm = _as_positive_float(step_mm, "step_mm")
    if st_mm < MIN_STEP_MM or st_mm > MAX_STEP_MM:
        raise ArchCrossSectionError(
            f"step_mm must lie in [{MIN_STEP_MM}, {MAX_STEP_MM}] mm, got {st_mm}"
        )
    w_mm = _as_positive_float(width_mm, "width_mm")
    h_mm = _as_positive_float(height_mm, "height_mm")
    tk_mm = _as_positive_float(tick_step_mm, "tick_step_mm")
    if (volume_kji is None) != (ijk_to_lps_4x4 is None):
        raise ArchCrossSectionError(
            "Provide both volume_kji and ijk_to_lps_4x4 together, or neither"
        )

    total_len = arch.total_arc_length_mm
    n_steps = int(math.floor(total_len / st_mm + _ULP_GRID_SNAP_TOL))
    s_values = np.arange(n_steps + 1, dtype=np.float64) * st_mm
    if len(s_values) > 0 and s_values[-1] > total_len:
        s_values[-1] = total_len

    u_ticks, u_major = _build_ruler_ticks(0.5 * w_mm, tk_mm)
    v_ticks, v_major = _build_ruler_ticks(0.5 * h_mm, tk_mm)

    occlusal_ref = (
        np.asarray(arch.occlusal_up_lps, dtype=np.float64)
        if arch.occlusal_up_lps is not None
        else np.asarray(arch.arch_plane_normal_lps, dtype=np.float64)
    )
    planes: list[CrossSectionPlane] = []
    start_pt: Optional[np.ndarray] = None
    prev_pt: Optional[np.ndarray] = None
    prev_s = 0.0

    for idx, s_raw in enumerate(s_values):
        s_val = float(s_raw)
        pt, t_vec, n_vec, b_vec = arch.evaluate_frame_at(s_val)
        kappa = arch.evaluate_curvature_at(s_val)

        if start_pt is None:
            start_pt = pt
        chord_from_start = float(np.linalg.norm(pt - start_pt))
        if idx == 0 or prev_pt is None:
            seg_curved = 0.0
            seg_chord = 0.0
            arc_minus_chord = 0.0
            chord_to_arc = 1.0
        else:
            seg_curved = s_val - prev_s
            seg_chord = float(np.linalg.norm(pt - prev_pt))
            arc_minus_chord = max(0.0, seg_curved - seg_chord)
            chord_to_arc = (seg_chord / seg_curved) if seg_curved > 0.0 else 1.0

        u_axis = n_vec
        if float(np.dot(b_vec, occlusal_ref)) < 0.0:
            v_axis = -b_vec
            v_sign = -1
        else:
            v_axis = b_vec
            v_sign = 1
        w_axis = np.cross(u_axis, v_axis)
        w_axis /= max(float(np.linalg.norm(w_axis)), _DEGENERATE_EPS)
        _assert_orthonormal_right_handed(u_axis, v_axis, w_axis, f"plane[{idx}]")

        plane_to_lps = np.eye(4, dtype=np.float64)
        plane_to_lps[:3, 0] = u_axis
        plane_to_lps[:3, 1] = v_axis
        plane_to_lps[:3, 2] = w_axis
        plane_to_lps[:3, 3] = pt
        try:
            assert_rigid(plane_to_lps, tol=1e-9, name=f"plane_to_lps[{idx}]")
            lps_to_plane = inverse_rigid(plane_to_lps, name=f"plane_to_lps[{idx}]")
        except FrameError as exc:
            raise ArchCrossSectionError(f"Non-rigid cross-section matrix: {exc}") from exc

        planes.append(
            CrossSectionPlane(
                index=idx,
                s_mm=_clean_zero(s_val),
                width_mm=w_mm,
                height_mm=h_mm,
                origin_lps=_tuple3(pt),
                tangent_lps=_tuple3(t_vec),
                normal_lps=_tuple3(n_vec),
                binormal_lps=_tuple3(b_vec),
                u_axis_lps=_tuple3(u_axis),
                v_axis_lps=_tuple3(v_axis),
                w_axis_lps=_tuple3(w_axis),
                v_sign_vs_binormal=v_sign,
                plane_to_lps=_readonly(plane_to_lps),
                lps_to_plane=_readonly(lps_to_plane),
                ruler_u_ticks_mm=u_ticks,
                ruler_v_ticks_mm=v_ticks,
                ruler_u_major_ticks_mm=u_major,
                ruler_v_major_ticks_mm=v_major,
                curved_arc_length_mm=_clean_zero(s_val),
                chord_from_start_mm=_clean_zero(chord_from_start),
                segment_curved_mm=_clean_zero(seg_curved),
                segment_chord_mm=_clean_zero(seg_chord),
                arc_minus_chord_mm=_clean_zero(arc_minus_chord),
                chord_to_arc_ratio=_clean_zero(chord_to_arc),
                curvature_inv_mm=kappa,
            )
        )
        prev_pt = pt
        prev_s = s_val

    # Check caustic fold-over risk at actual requested half-width using canonical CPR distortion QC
    warnings = list(arch.cpr_distortion_warnings)
    caustic_risk = False
    half_w = 0.5 * w_mm
    if arch.min_curvature_radius_mm <= half_w:
        caustic_risk = True
        msg = (
            f"CAUSTIC_SLICE_FOLDOVER_RISK: min_curvature_radius_mm={arch.min_curvature_radius_mm:.4f} "
            f"<= width_mm/2={half_w:.4f}"
        )
        if msg not in warnings:
            warnings.append(msg)

    cpr_reasons, _ = _check_cpr_via_canonical_qc(
        arch.sample_points_lps,
        np.asarray(arch.arch_plane_normal_lps, dtype=np.float64),
        half_slab_width_mm=half_w,
        slice_thickness_mm=st_mm,
        curve_id="xsec_slab_qc",
    )
    for r in cpr_reasons:
        caustic_risk = True
        msg = f"{r}: detected by ivn.cpr_distortion_qc at half_slab_width_mm={half_w:.4f}"
        if msg not in warnings:
            warnings.append(msg)

    slices_tuple: Optional[Tuple[CrossSectionSliceImage, ...]] = None
    int_label: Optional[str] = None
    if volume_kji is not None and ijk_to_lps_4x4 is not None:
        slices_tuple = tuple(
            sample_cross_section_volume(
                pl,
                volume_kji,
                ijk_to_lps_4x4,
                pixel_spacing_mm=pixel_spacing_mm,
            )
            for pl in planes
        )
        int_label = F06_INTENSITY_LABEL

    overall_ratio = (
        arch.total_chord_length_mm / arch.total_arc_length_mm
        if arch.total_arc_length_mm > 0.0
        else 1.0
    )

    return CrossSectionSet(
        arch=arch,
        step_mm=st_mm,
        width_mm=w_mm,
        height_mm=h_mm,
        tick_step_mm=tk_mm,
        planes=tuple(planes),
        total_curved_arc_length_mm=arch.total_arc_length_mm,
        total_chord_length_mm=arch.total_chord_length_mm,
        overall_chord_to_arc_ratio=_clean_zero(overall_ratio),
        caustic_foldover_risk=caustic_risk,
        cpr_distortion_warnings=tuple(warnings),
        slices=slices_tuple,
        intensity_label=int_label,
    )


# ---------------------------------------------------------------------------
# Public API 3: Canal Polyline & ImplantPlan Projections
# ---------------------------------------------------------------------------


def _segment_intersects_rect_2d(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    half_w: float,
    half_h: float,
) -> bool:
    """Exact Liang-Barsky test between closed segment AB and ``[-half_w, half_w] x [-half_h, half_h]``."""
    dx = bx - ax
    dy = by - ay
    t0 = 0.0
    t1 = 1.0
    for p, q in (
        (-dx, ax + half_w),
        (dx, half_w - ax),
        (-dy, ay + half_h),
        (dy, half_h - ay),
    ):
        if p == 0.0:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def project_polyline_to_cross_section(
    polyline_lps: Any,
    plane: CrossSectionPlane,
    *,
    canal_radius_mm: Optional[float] = None,
    safety_margin_mm: Optional[float] = None,
    polyline_id: str = "canal",
) -> PolylineCrossSectionProjection:
    """Compute exact continuous segment-to-plane intersections of a 3D polyline onto ``plane``.

    ``piercing_angle_deg`` is ``arcsin(|dot(seg_dir, plane_normal)|)`` in ``[0, 90]`` degrees:
    ``90 deg`` means perpendicular to the cross-section plane, ``0 deg`` means parallel/coplanar.
    """
    if not isinstance(plane, CrossSectionPlane):
        raise ArchCrossSectionError("plane: expected CrossSectionPlane")
    if not isinstance(polyline_id, str) or not polyline_id.strip():
        raise ArchCrossSectionError("polyline_id: must be a non-empty string")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in polyline_id):
        raise ArchCrossSectionError("polyline_id: control characters are not allowed")
    pts = _as_points_nx3(polyline_lps, "polyline_lps", min_rows=2)

    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    if float(np.sum(seg_lens)) <= _DEGENERATE_EPS:
        raise ArchCrossSectionError("polyline_lps: degenerate zero-length polyline")

    c_rad: Optional[float] = None
    if canal_radius_mm is not None:
        c_rad = _as_positive_float(canal_radius_mm, "canal_radius_mm")
    s_mar: Optional[float] = None
    if safety_margin_mm is not None:
        s_mar = _as_finite_float(safety_margin_mm, "safety_margin_mm")
        if s_mar < 0.0:
            raise ArchCrossSectionError("safety_margin_mm: must be >= 0")

    safety_ring_r: Optional[float] = None
    if c_rad is not None and s_mar is not None:
        safety_ring_r = c_rad + s_mar
    elif c_rad is not None:
        safety_ring_r = c_rad

    local_pts = _apply_matrix_4x4(plane.lps_to_plane, pts)
    half_w = 0.5 * plane.width_mm
    half_h = 0.5 * plane.height_mm
    bound_tol = 1e-9

    hits: list[CanalCrossSectionHit] = []
    last_hit_uv: Optional[Tuple[float, float]] = None
    last_hit_pt_lps: Optional[np.ndarray] = None
    last_hit_seg_i = -2
    last_hit_t = -1.0
    last_hit_seg_end_idx = -1

    def _in_bounds(u_val: float, v_val: float) -> bool:
        return abs(u_val) <= half_w + bound_tol and abs(v_val) <= half_h + bound_tol

    def _append_point_hit(
        seg_i: int,
        t_param: float,
        u_val: float,
        v_val: float,
        pt_lps: np.ndarray,
        sin_ang: float,
        vertex_idx: int,
    ) -> None:
        nonlocal last_hit_uv, last_hit_pt_lps, last_hit_seg_i, last_hit_t, last_hit_seg_end_idx
        if vertex_idx >= 0 and vertex_idx == last_hit_seg_end_idx:
            return
        if (
            last_hit_uv is not None
            and math.hypot(u_val - last_hit_uv[0], v_val - last_hit_uv[1]) <= _DEDUP_HIT_EPS_MM
        ):
            if vertex_idx >= 0:
                return
            if (
                seg_i == last_hit_seg_i + 1
                and last_hit_pt_lps is not None
                and float(np.linalg.norm(pt_lps - last_hit_pt_lps)) <= _DEDUP_HIT_EPS_MM
                and (t_param <= 1e-6 or last_hit_t >= 1.0 - 1e-6)
            ):
                return
        s_clamped = float(np.clip(sin_ang, 0.0, 1.0))
        piercing_deg = math.degrees(math.asin(s_clamped))
        from_normal_deg = math.degrees(math.acos(s_clamped))
        hits.append(
            CanalCrossSectionHit(
                segment_index=seg_i,
                segment_t=_clean_zero(t_param),
                u_buccal_mm=_clean_zero(u_val),
                v_vertical_mm=_clean_zero(v_val),
                point_lps=_tuple3(pt_lps),
                piercing_angle_deg=_clean_zero(piercing_deg),
                angle_from_normal_deg=_clean_zero(from_normal_deg),
                in_plane_bounds=_in_bounds(u_val, v_val),
                is_coplanar_segment=False,
                canal_radius_mm=c_rad,
                safety_radius_mm=safety_ring_r,
            )
        )
        last_hit_uv = (u_val, v_val)
        last_hit_pt_lps = pt_lps
        last_hit_seg_i = seg_i
        last_hit_t = t_param
        last_hit_seg_end_idx = vertex_idx

    for i in range(len(pts) - 1):
        a_loc = local_pts[i]
        b_loc = local_pts[i + 1]
        d_loc = b_loc - a_loc
        seg_len = float(np.linalg.norm(d_loc))
        if seg_len <= _DEGENERATE_EPS:
            if last_hit_seg_i == i - 1:
                last_hit_seg_i = i
            continue
        sin_ang = abs(float(d_loc[2])) / seg_len
        w0 = float(a_loc[2])
        w1 = float(b_loc[2])
        on0 = abs(w0) <= _PLANE_EPS_MM
        on1 = abs(w1) <= _PLANE_EPS_MM

        if on0 and on1:
            mid_uv = (0.5 * float(a_loc[0] + b_loc[0]), 0.5 * float(a_loc[1] + b_loc[1]))
            mid_lps = 0.5 * (pts[i] + pts[i + 1])
            hits.append(
                CanalCrossSectionHit(
                    segment_index=i,
                    segment_t=0.5,
                    u_buccal_mm=_clean_zero(mid_uv[0]),
                    v_vertical_mm=_clean_zero(mid_uv[1]),
                    point_lps=_tuple3(mid_lps),
                    piercing_angle_deg=0.0,
                    angle_from_normal_deg=90.0,
                    in_plane_bounds=_segment_intersects_rect_2d(
                        float(a_loc[0]),
                        float(a_loc[1]),
                        float(b_loc[0]),
                        float(b_loc[1]),
                        half_w + bound_tol,
                        half_h + bound_tol,
                    ),
                    is_coplanar_segment=True,
                    coplanar_start_uv_mm=(_clean_zero(float(a_loc[0])), _clean_zero(float(a_loc[1]))),
                    coplanar_end_uv_mm=(_clean_zero(float(b_loc[0])), _clean_zero(float(b_loc[1]))),
                    canal_radius_mm=c_rad,
                    safety_radius_mm=safety_ring_r,
                )
            )
            last_hit_uv = (float(b_loc[0]), float(b_loc[1]))
            last_hit_pt_lps = pts[i + 1]
            last_hit_seg_i = i
            last_hit_t = 1.0
            last_hit_seg_end_idx = i + 1
        elif (w0 < -_PLANE_EPS_MM and w1 > _PLANE_EPS_MM) or (w0 > _PLANE_EPS_MM and w1 < -_PLANE_EPS_MM):
            t_hit = -w0 / (w1 - w0)
            p_loc = a_loc + t_hit * d_loc
            p_lps = pts[i] + t_hit * (pts[i + 1] - pts[i])
            _append_point_hit(i, t_hit, float(p_loc[0]), float(p_loc[1]), p_lps, sin_ang, -1)
        elif on0:
            _append_point_hit(i, 0.0, float(a_loc[0]), float(a_loc[1]), pts[i], sin_ang, i)
        elif on1:
            _append_point_hit(i, 1.0, float(b_loc[0]), float(b_loc[1]), pts[i + 1], sin_ang, i + 1)

    return PolylineCrossSectionProjection(
        polyline_id=polyline_id.strip(),
        plane_index=plane.index,
        s_mm=plane.s_mm,
        hits=tuple(hits),
        canal_radius_mm=c_rad,
        safety_margin_mm=s_mar,
    )


def project_polylines_to_cross_sections(
    polylines_lps: Sequence[Any],
    cross_sections: CrossSectionSet,
    *,
    canal_radius_mm: Optional[float] = None,
    safety_margin_mm: Optional[float] = None,
    polyline_ids: Optional[Sequence[str]] = None,
) -> Tuple[Tuple[PolylineCrossSectionProjection, ...], ...]:
    """Project one or more 3D canal polylines onto every plane in ``cross_sections``."""
    if not isinstance(cross_sections, CrossSectionSet):
        raise ArchCrossSectionError("cross_sections: expected CrossSectionSet")
    if not isinstance(polylines_lps, (list, tuple)) or len(polylines_lps) == 0:
        raise ArchCrossSectionError("polylines_lps: expected non-empty sequence of polylines")
    if polyline_ids is not None:
        if not isinstance(polyline_ids, (list, tuple)):
            raise ArchCrossSectionError("polyline_ids: expected list or tuple of strings")
        if len(polyline_ids) != len(polylines_lps):
            raise ArchCrossSectionError("polyline_ids length must match polylines_lps length")
        ids = list(polyline_ids)
    else:
        ids = [f"canal_{idx}" for idx in range(len(polylines_lps))]

    per_plane: list[Tuple[PolylineCrossSectionProjection, ...]] = []
    for pl in cross_sections.planes:
        projs = tuple(
            project_polyline_to_cross_section(
                poly,
                pl,
                canal_radius_mm=canal_radius_mm,
                safety_margin_mm=safety_margin_mm,
                polyline_id=ids[j],
            )
            for j, poly in enumerate(polylines_lps)
        )
        per_plane.append(projs)
    return tuple(per_plane)


def _point_to_segment_distance_2d(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> float:
    dx = bx - ax
    dy = by - ay
    seg_len = math.hypot(dx, dy)
    if not math.isfinite(seg_len) or seg_len <= _DEGENERATE_EPS:
        return math.hypot(px - ax, py - ay)
    ux = dx / seg_len
    uy = dy / seg_len
    t = max(0.0, min(1.0, ((px - ax) * ux + (py - ay) * uy) / seg_len))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(px - cx, py - cy)


def _orient2d(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segment_to_segment_distance_2d(
    a1x: float,
    a1y: float,
    a2x: float,
    a2y: float,
    b1x: float,
    b1y: float,
    b2x: float,
    b2y: float,
) -> float:
    """Exact Euclidean distance between two 2D closed line segments."""
    o1 = _orient2d(a1x, a1y, a2x, a2y, b1x, b1y)
    o2 = _orient2d(a1x, a1y, a2x, a2y, b2x, b2y)
    o3 = _orient2d(b1x, b1y, b2x, b2y, a1x, a1y)
    o4 = _orient2d(b1x, b1y, b2x, b2y, a2x, a2y)
    if (o1 > 0.0) != (o2 > 0.0) and (o3 > 0.0) != (o4 > 0.0):
        return 0.0
    return min(
        _point_to_segment_distance_2d(a1x, a1y, b1x, b1y, b2x, b2y),
        _point_to_segment_distance_2d(a2x, a2y, b1x, b1y, b2x, b2y),
        _point_to_segment_distance_2d(b1x, b1y, a1x, a1y, a2x, a2y),
        _point_to_segment_distance_2d(b2x, b2y, a1x, a1y, a2x, a2y),
    )


def project_implant_to_cross_section(
    implant: ImplantPlan,
    target: Union[CrossSectionSet, CrossSectionPlane],
    *,
    plane_index: Optional[int] = None,
    canal_projections: Optional[Sequence[PolylineCrossSectionProjection]] = None,
    canal_radius_mm: Optional[float] = None,
    safety_margin_mm: Optional[float] = None,
) -> ImplantCrossSectionProjection:
    """Project an ``ImplantPlan`` cylinder onto the nearest or selected cross-section plane."""
    if not isinstance(implant, ImplantPlan):
        raise ArchCrossSectionError("implant: expected ivn.decision.model.ImplantPlan")

    plat_lps = _as_vec3(implant.platform_lps, "implant.platform_lps")
    axis_lps = _as_unit_vec3(implant.axis_lps, "implant.axis_lps")
    length_mm = _as_positive_float(implant.length_mm, "implant.length_mm")
    body_d = _as_positive_float(implant.diameter_mm, "implant.diameter_mm")
    plat_d = (
        _as_positive_float(implant.platform_diameter_mm, "implant.platform_diameter_mm")
        if implant.platform_diameter_mm is not None
        else body_d
    )
    apex_d = (
        _as_positive_float(implant.apex_diameter_mm, "implant.apex_diameter_mm")
        if implant.apex_diameter_mm is not None
        else body_d
    )
    apex_lps = plat_lps + length_mm * axis_lps
    mid_lps = 0.5 * (plat_lps + apex_lps)

    if isinstance(target, CrossSectionPlane):
        if plane_index is not None:
            raise ArchCrossSectionError("plane_index cannot be specified when target is a single CrossSectionPlane")
        plane = target
        selection_mode = "explicit_plane"
        dist_center = float(np.linalg.norm(mid_lps - np.asarray(plane.origin_lps, dtype=np.float64)))
    elif isinstance(target, CrossSectionSet):
        if not target.planes:
            raise ArchCrossSectionError("target.planes is empty")
        if plane_index is not None:
            idx = _as_exact_int(plane_index, "plane_index")
            if idx < 0 or idx >= len(target.planes):
                raise ArchCrossSectionError(
                    f"plane_index={idx} out of range [0, {len(target.planes) - 1}]"
                )
            plane = target.planes[idx]
            selection_mode = "explicit_index"
            dist_center = float(np.linalg.norm(mid_lps - np.asarray(plane.origin_lps, dtype=np.float64)))
        else:
            origins = np.array([pl.origin_lps for pl in target.planes], dtype=np.float64)
            dists = np.linalg.norm(origins - mid_lps[None, :], axis=1)
            best_idx = int(np.argmin(dists))
            plane = target.planes[best_idx]
            selection_mode = "nearest"
            dist_center = float(dists[best_idx])
    else:
        raise ArchCrossSectionError("target: expected CrossSectionSet or CrossSectionPlane")

    endpoints_loc = _apply_matrix_4x4(plane.lps_to_plane, np.vstack([plat_lps, apex_lps]))
    u_plat, v_plat, w_plat = float(endpoints_loc[0, 0]), float(endpoints_loc[0, 1]), float(endpoints_loc[0, 2])
    u_apex, v_apex, w_apex = float(endpoints_loc[1, 0]), float(endpoints_loc[1, 1]), float(endpoints_loc[1, 2])
    w_mid = 0.5 * (w_plat + w_apex)

    du = u_apex - u_plat
    dv = v_apex - v_plat
    dw = w_apex - w_plat
    sin_oop = float(np.clip(abs(dw) / length_mm, 0.0, 1.0))
    out_of_plane_deg = math.degrees(math.asin(sin_oop))
    len_2d = math.hypot(du, dv)

    r_plat = 0.5 * plat_d
    r_apex = 0.5 * apex_d
    r_body = 0.5 * body_d

    if len_2d > _DEGENERATE_EPS:
        ax2_u = du / len_2d
        ax2_v = dv / len_2d
        perp_u = -ax2_v
        perp_v = ax2_u
        outline: Tuple[Tuple[float, float], ...] = (
            (_clean_zero(u_plat - r_plat * perp_u), _clean_zero(v_plat - r_plat * perp_v)),
            (_clean_zero(u_plat + r_plat * perp_u), _clean_zero(v_plat + r_plat * perp_v)),
            (_clean_zero(u_apex + r_apex * perp_u), _clean_zero(v_apex + r_apex * perp_v)),
            (_clean_zero(u_apex - r_apex * perp_u), _clean_zero(v_apex - r_apex * perp_v)),
        )
    else:
        outline = ()

    # Exact closed cylinder intersection check with plane w == 0
    cos_oop = math.sqrt(max(0.0, 1.0 - sin_oop * sin_oop))
    w_min_cyl = min(w_plat - r_plat * cos_oop, w_apex - r_apex * cos_oop)
    w_max_cyl = max(w_plat + r_plat * cos_oop, w_apex + r_apex * cos_oop)
    intersects_plane = bool(w_min_cyl <= _PLANE_EPS_MM and w_max_cyl >= -_PLANE_EPS_MM)

    crossing_uv: Optional[Tuple[float, float]] = None
    ellipse_axes: Optional[Tuple[float, float]] = None
    if (w_plat < -_PLANE_EPS_MM and w_apex > _PLANE_EPS_MM) or (w_plat > _PLANE_EPS_MM and w_apex < -_PLANE_EPS_MM):
        t_cross = -w_plat / (w_apex - w_plat)
        crossing_uv = (
            _clean_zero(u_plat + t_cross * du),
            _clean_zero(v_plat + t_cross * dv),
        )
    elif abs(w_plat) <= _PLANE_EPS_MM:
        crossing_uv = (_clean_zero(u_plat), _clean_zero(v_plat))
    elif abs(w_apex) <= _PLANE_EPS_MM:
        crossing_uv = (_clean_zero(u_apex), _clean_zero(v_apex))

    if crossing_uv is not None and sin_oop > 1e-6:
        ellipse_axes = (_clean_zero(r_body), _clean_zero(r_body / sin_oop))

    # Optional 2D canal center/surface distance & safety ring metadata
    c_rad: Optional[float] = None
    if canal_radius_mm is not None:
        c_rad = _as_positive_float(canal_radius_mm, "canal_radius_mm")
    s_mar: Optional[float] = None
    if safety_margin_mm is not None:
        s_mar = _as_finite_float(safety_margin_mm, "safety_margin_mm")
        if s_mar < 0.0:
            raise ArchCrossSectionError("safety_margin_mm: must be >= 0")

    min_center_d: Optional[float] = None
    min_surf_d: Optional[float] = None
    safety_ring_r: Optional[float] = None
    canal_hit_count = 0

    if canal_projections is not None:
        if not isinstance(canal_projections, (list, tuple)):
            raise ArchCrossSectionError("canal_projections: expected sequence of PolylineCrossSectionProjection")
        for proj in canal_projections:
            if not isinstance(proj, PolylineCrossSectionProjection):
                raise ArchCrossSectionError("canal_projections: item is not PolylineCrossSectionProjection")
            if proj.plane_index != plane.index:
                raise ArchCrossSectionError(
                    f"canal_projections plane_index={proj.plane_index} does not match implant plane_index={plane.index}"
                )
            s_tol = max(1e-9, 1e-9 * max(abs(plane.s_mm), 1.0))
            if abs(proj.s_mm - plane.s_mm) > s_tol:
                raise ArchCrossSectionError(
                    f"canal_projections s_mm={proj.s_mm} does not match implant plane s_mm={plane.s_mm}"
                )
            eff_c_rad = c_rad if c_rad is not None else proj.canal_radius_mm
            eff_s_mar = s_mar if s_mar is not None else proj.safety_margin_mm
            if eff_c_rad is not None:
                ring_cand = eff_c_rad + (eff_s_mar if eff_s_mar is not None else 0.0)
                safety_ring_r = ring_cand if safety_ring_r is None else max(safety_ring_r, ring_cand)
            for hit in proj.hits:
                canal_hit_count += 1
                if hit.is_coplanar_segment and hit.coplanar_start_uv_mm is not None and hit.coplanar_end_uv_mm is not None:
                    d_hit = _segment_to_segment_distance_2d(
                        hit.coplanar_start_uv_mm[0],
                        hit.coplanar_start_uv_mm[1],
                        hit.coplanar_end_uv_mm[0],
                        hit.coplanar_end_uv_mm[1],
                        u_plat,
                        v_plat,
                        u_apex,
                        v_apex,
                    )
                else:
                    d_hit = _point_to_segment_distance_2d(
                        hit.u_buccal_mm, hit.v_vertical_mm, u_plat, v_plat, u_apex, v_apex
                    )
                if min_center_d is None or d_hit < min_center_d:
                    min_center_d = d_hit
                if eff_c_rad is not None:
                    surf_cand = d_hit - max(r_plat, r_apex, r_body) - eff_c_rad
                    if min_surf_d is None or surf_cand < min_surf_d:
                        min_surf_d = surf_cand
    elif c_rad is not None:
        safety_ring_r = c_rad + (s_mar if s_mar is not None else 0.0)

    return ImplantCrossSectionProjection(
        plane_index=plane.index,
        s_mm=plane.s_mm,
        selection_mode=selection_mode,
        distance_to_arch_center_mm=_clean_zero(dist_center),
        signed_plane_offset_mm=_clean_zero(w_mid),
        platform_uv_mm=(_clean_zero(u_plat), _clean_zero(v_plat)),
        apex_uv_mm=(_clean_zero(u_apex), _clean_zero(v_apex)),
        platform_w_mm=_clean_zero(w_plat),
        apex_w_mm=_clean_zero(w_apex),
        diameter_mm=body_d,
        platform_diameter_mm=plat_d,
        apex_diameter_mm=apex_d,
        length_mm=length_mm,
        out_of_plane_angle_deg=_clean_zero(out_of_plane_deg),
        outline_uv_mm=outline,
        intersects_plane=intersects_plane,
        axis_plane_crossing_uv_mm=crossing_uv,
        crossing_ellipse_semi_axes_mm=ellipse_axes,
        min_canal_center_distance_2d_mm=_clean_zero(min_center_d) if min_center_d is not None else None,
        min_canal_surface_clearance_2d_mm=_clean_zero(min_surf_d) if min_surf_d is not None else None,
        canal_safety_ring_radius_mm=_clean_zero(safety_ring_r) if safety_ring_r is not None else None,
        canal_hit_count=canal_hit_count,
    )
