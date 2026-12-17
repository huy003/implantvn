"""F11 — Maxillary sinus floor elevation (crestal/internal vs lateral window) simulation.

Implemented for WP A6-01b against the approved WP A6-01 contract
(``tests/contracts/test_wp11b_sinus_lift.py``).

Core geometric and clinical-safety invariants:
1. **Coordinate frame:** All coordinates, vectors, masks, and results are strictly
   in ``CBCT_LPS`` (mm). Never flip coordinate signs here (LPS <-> RAS belongs
   exclusively in ``ivn.frames``).
2. **Bony sinus floor anchor (NOT air lumen boundary):**
   - ``residual_bone_height_mm`` (K11b: proven lower bound, None = fail closed) is measured strictly via
     ``ivn.sinus.residual_bone_height`` through the ``bone`` mask
     (crestal bone surface to bony sinus floor cortical surface), NEVER to the
     air boundary when thickened Schneiderian mucosa is present.
   - The planned graft envelope is constructed strictly ABOVE the local bony
     sinus floor along ``axis_lps`` (excluding existing ``bone`` via
     ``ivn.geom.geometry.rasterize_occupancy`` and
     ``ivn.geom.geometry.planned_augmentation``) — NEVER starting at the air
     boundary and NEVER intersecting ``graft_mask`` with an air-only
     ``sinus_cavity`` mask when thickened Schneiderian mucosa is present.
     Clinically, sinus floor elevation lifts the Schneiderian mucosa together
     with the sinus floor, placing graft directly above the bony floor.
3. **Analytic graft envelope profiles and exact closed-form volumes:**
   Let ``a_hat = axis_lps / ||axis_lps||`` be the unit vector pointing
   superiorly into the sinus from ``p0 = site_lps``. For any point ``p`` in
   ``CBCT_LPS`` (mm), let ``w(p) = (p - p0) . a_hat`` be the signed axial
   coordinate and ``r(p) = ||(p - p0) - w(p) * a_hat||`` be the radial distance
   orthogonal to ``a_hat``. Let ``w_floor(u, v)`` denote the local bony sinus
   floor surface coordinate along ``a_hat`` at lateral offset ``(u, v)``.
   For ``r <= R`` (``R = spec.lift_radius_mm``) and ``H = spec.elevation_height_mm``:
   - ``shape == "cylinder"``: axial lift height ``h(r) = H``, occupying
     ``w_floor(u, v) < w <= w_floor(u, v) + H``.
     Exact analytic closed-form volume:
     ``V_cylinder = integral_{r <= R} H dA = pi * R^2 * H``.
   - ``shape == "dome"`` (axisymmetric paraboloid dome): axial lift height
     ``h(r) = H * (1 - r^2 / R^2)``, occupying
     ``w_floor(u, v) < w <= w_floor(u, v) + H * (1 - r^2 / R^2)``.
     Exact analytic closed-form volume:
     ``V_dome = integral_{r <= R} H * (1 - r^2 / R^2) dA = 0.5 * pi * R^2 * H``.
4. **Zero hardcoded clinical thresholds (``THAM_SO_MO``):**
   ``elevation_height_mm``, ``lift_radius_mm``, ``approach``, and
   ``error_budget_mm`` are mandatory caller-supplied inputs with NO clinical
   defaults. Never auto-select ``"crestal"`` vs ``"lateral"`` from hardcoded
   RBH cutoffs; honor ``spec.approach`` as explicitly chosen by the clinician.
5. **Non-biological disclaimer:** ``not_a_biological_prediction`` is always
   ``True``; ``note`` clearly states that the volume is a planned geometric
   elevation envelope rather than graft material quantity or biological bone
   regeneration prediction.
6. **Memory & grid safety:** All masks are validated ``LabelMap`` instances
   matching ``vol.data.shape`` and ``vol.affine`` (bare ``np.ndarray``,
   mismatched/shifted/flipped affines, wrong dtype/shape, or empty masks fail
   closed with ``SinusLiftError``). Volume rasterization and Boolean subtraction
   run strictly on ROI-cropped blocks via ``rasterize_occupancy`` and
   ``planned_augmentation`` with NO full-volume float allocation, returning a
   ROI-cropped ``CroppedMask`` carrying the validated affine.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Optional, Tuple, Union

import numpy as np
from scipy import ndimage

from ivn.bone_audit import audit_sinus_fov
from ivn.graft_region import (
    GraftRegionError, PlatformSupport, RidgeProbe, platform_support, ridge_review_note,
)
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import CroppedMask, planned_augmentation, rasterize_occupancy
from ivn.geom.grid import (
    GeometryError,
    LabelMap,
    assert_affine_matches,
    validate_voxel_affine,
)
from ivn.sinus import SinusError, SinusSegmentationResult, residual_bone_height

_AXIS_UNIT_TOL = 1e-3
_FOV_INDEX_EPS = 1e-6
_RAY_STEP_DEFAULT_MM = 0.05
_GRID_RAY_STEP_MM = 0.10
_MAX_GRID_HALF = 80
_MAX_BATCH_SAMPLES = 150_000
_BOUND_EPS_MM = 1e-6
_VALID_APPROACHES = ("crestal", "lateral")
_VALID_SHAPES = ("dome", "cylinder")
_TRUNCATED_SINUS = "Mặt nạ xoang chạm biên ảnh CBCT. Xoang có thể bị cắt nên không thể mô phỏng nâng xoang."
_OPEN_AIR = "Vùng khí liên thông chạm biên ảnh CBCT. Chưa loại trừ xoang bị cắt nên không thể mô phỏng nâng xoang."
_AIR_WARNING = ("ESTIMATED · Khí liên thông tới biên ảnh CBCT qua chỗ hẹp. "
                "Cần kiểm tra lỗ thông xoang và phạm vi ảnh, đo tay xác nhận RBH.")
_DISCLAIMER_NOTE = (
    "Thể tích mô phỏng chỉ mô tả hình học vùng nâng trên sàn xương xoang (CBCT_LPS). "
    "Không dùng để tính lượng vật liệu ghép hay dự đoán tái tạo hoặc tiêu xương."
)


class SinusLiftError(Exception):
    """Raised fail-closed when sinus lift inputs, grid/affine, or bounds fail validation."""

    def __init__(self, message: str, *, ridge_note: Optional[str] = None):
        super().__init__(message)
        self.ridge_note = ridge_note


class SinusFovError(SinusLiftError):
    """The selected cavity may be cut by the acquisition boundary."""


@dataclass(frozen=True)
class SinusLiftPlanSpec:
    """Clinician-supplied specification for planned maxillary sinus floor elevation (``CBCT_LPS`` mm).

    Attributes:
        site_lps: Implant/crest reference point ``(x, y, z)`` in ``CBCT_LPS`` (mm).
        axis_lps: Unit direction vector ``(dx, dy, dz)`` in ``CBCT_LPS`` pointing
            superiorly from the alveolar crest into the maxillary sinus.
        elevation_height_mm: Mandatory planned vertical lift height above the
            bony sinus floor along ``axis_lps`` (mm, strictly ``> 0``; NO clinical default).
        lift_radius_mm: Mandatory lateral radius of the dome/cylinder graft
            envelope orthogonal to ``axis_lps`` (mm, strictly ``> 0``; NO clinical default).
        approach: Mandatory clinician-selected surgical approach, strictly
            ``"crestal"`` or ``"lateral"`` (NEVER auto-selected from RBH thresholds).
        shape: Geometric graft envelope profile above the local bony sinus floor:
            ``"dome"`` (paraboloid ``h(r) = H * (1 - r^2/R^2)``, default) or
            ``"cylinder"`` (flat-top ``h(r) = H``).
        frame: Coordinate frame identifier — must be ``"CBCT_LPS"``.
    """

    site_lps: tuple[float, float, float]
    axis_lps: tuple[float, float, float]
    elevation_height_mm: float
    lift_radius_mm: float
    approach: str
    shape: str = "dome"
    frame: str = "CBCT_LPS"


@dataclass(frozen=True)
class RidgeLiftPlanSpec(SinusLiftPlanSpec):
    """Probe from a coronal point along the lift axis. Legacy callers start at site_lps."""

    ridge: Optional[RidgeProbe] = None
    ridge_site_lps: Optional[tuple[float, float, float]] = None
    bone_threshold: Optional[float] = None  # Only for masks segmented by a GV threshold.


@dataclass(frozen=True)
class SinusLiftResult:
    """Result of planned maxillary sinus floor elevation geometry simulation in ``CBCT_LPS``.

    Attributes:
        planned_volume_mm3: Planned geometric elevation volume above existing
            ``bone`` (mm^3), computed via ROI-cropped occupancy & Boolean difference.
        planned_volume_cm3: Planned geometric elevation volume in cm^3
            (``planned_volume_mm3 / 1000.0``).
        discretization_uncertainty_mm3: Voxel surface discretization uncertainty (mm^3).
        elevation_height_mm: Planned vertical lift height ``spec.elevation_height_mm`` (mm).
        residual_bone_height_mm: DECISION value (K11b): PROVEN lower bound of the Residual
            Bone Height (mm) along ``spec.axis_lps`` via ``ivn.sinus.residual_bone_height``
            strictly through ``bone`` (NOT air boundary): ``<=`` true height under assumption
            G (``docs/knowledge/K11.md``). ``None`` when the bound cannot be certified or
            a requested ridge audit flags the crest for review. The legacy estimate
            (can exceed the truth by up to ~one voxel) is ``residual_bone_height_display_mm``.
        rbh_after_budget_mm: ``residual_bone_height_mm - error_budget_mm`` (mm; may be negative
            when the bound is below the budget); ``None`` iff ``residual_bone_height_mm`` is.
        error_budget_mm: Caller-supplied mandatory RBH safety/error budget (mm).
        approach: Echoed surgical approach from ``spec.approach`` (``"crestal" | "lateral"``).
        graft_mask: ROI-cropped ``CroppedMask`` (or ``LabelMap``) carrying
            validated 4x4 voxel-to-LPS ``affine`` and ``shape == vol.data.shape``,
            disjoint from existing ``bone``.
        not_a_biological_prediction: Mandatory safety flag — MUST be ``True``.
        note: Human-readable disclaimer explaining this is planned elevation geometry.
        frame: Coordinate frame identifier — must be ``"CBCT_LPS"``.
    """

    planned_volume_mm3: float
    planned_volume_cm3: float
    discretization_uncertainty_mm3: float
    elevation_height_mm: float
    residual_bone_height_mm: Optional[float]
    rbh_after_budget_mm: Optional[float]
    error_budget_mm: float
    approach: str
    graft_mask: Union[CroppedMask, LabelMap]
    not_a_biological_prediction: bool
    note: str
    frame: str = "CBCT_LPS"
    # K11b: explicit lower bound (same values as the two decision fields above), the DISPLAY
    # estimate (never for decisions) and the ray point reached by certified bone. No upper
    # bound of a lift height exists here: this simulation has no implant length/radius; the
    # lift-height bound is ``ivn.sinus.implant_sinus_first_floor_protrusion_upper_bound_mm``
    # (used by planner/adapter).
    residual_bone_height_display_mm: Optional[float] = None
    rbh_lower_bound_mm: Optional[float] = None
    rbh_lower_bound_after_budget_mm: Optional[float] = None
    sinus_floor_lower_bound_point_lps: Optional[Tuple[float, float, float]] = None
    # K11h: explicit state when the bound is None (display estimate is NOT certified).
    rbh_status: str = "CERTIFIED"
    rbh_unknown_reason: Optional[str] = None


# --- Internal validation helpers (fail-closed) -----------------------------


def _validate_finite_float(value: object, name: str) -> float:
    """Validate a finite, non-boolean real scalar and return ``float``."""
    if isinstance(value, (bool, np.bool_)):
        raise SinusLiftError(f"{name}: boolean value is not allowed")
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
    else:
        raise SinusLiftError(
            f"{name}: expected finite real number, got {type(value).__name__}"
        )
    if not math.isfinite(out):
        raise SinusLiftError(f"{name}: value must be finite, got {value!r}")
    return out


def _validate_positive_float(value: object, name: str) -> float:
    out = _validate_finite_float(value, name)
    if out <= 0.0:
        raise SinusLiftError(f"{name}: value must be > 0, got {out}")
    return out


def _validate_non_negative_float(value: object, name: str) -> float:
    out = _validate_finite_float(value, name)
    if out < 0.0:
        raise SinusLiftError(f"{name}: value must be >= 0, got {out}")
    return out


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise SinusLiftError(f"{name}: boolean value is not allowed")
    if not isinstance(value, (int, np.integer)):
        raise SinusLiftError(
            f"{name}: expected integer >= 1, got {type(value).__name__}"
        )
    out = int(value)
    if out < 1:
        raise SinusLiftError(f"{name}: value must be >= 1, got {out}")
    return out


def _validate_vec3(value: object, name: str) -> tuple[float, float, float]:
    """Validate a 3-element vector of finite non-boolean real numbers."""
    if value is None or isinstance(value, (str, bytes)):
        raise SinusLiftError(
            f"{name}: expected 3-element coordinate/vector, got {type(value).__name__}"
        )
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or np.iscomplexobj(value):
            raise SinusLiftError(f"{name}: boolean or complex array is not allowed")
        if value.shape != (3,):
            raise SinusLiftError(f"{name}: expected shape (3,), got {value.shape}")
        items = (value[0].item(), value[1].item(), value[2].item())
    else:
        try:
            seq = list(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise SinusLiftError(
                f"{name}: expected 3-element sequence, got {type(value).__name__}"
            ) from exc
        if len(seq) != 3:
            raise SinusLiftError(f"{name}: expected 3 elements, got {len(seq)}")
        items = (seq[0], seq[1], seq[2])

    return (
        _validate_finite_float(items[0], f"{name}[0]"),
        _validate_finite_float(items[1], f"{name}[1]"),
        _validate_finite_float(items[2], f"{name}[2]"),
    )


def _validate_volume(
    vol: object,
) -> tuple[tuple[int, int, int], np.ndarray, tuple[float, float, float]]:
    """Validate ``Volume`` shape, numeric dtype, affine (via ``ivn.geom.grid``), and spacing."""
    if not isinstance(vol, Volume):
        raise SinusLiftError(f"vol: expected Volume, got {type(vol).__name__}")
    if not isinstance(vol.data, np.ndarray) or vol.data.ndim != 3:
        raise SinusLiftError("vol.data: must be a 3D numpy.ndarray [k, j, i]")
    if not (
        np.issubdtype(vol.data.dtype, np.floating)
        or np.issubdtype(vol.data.dtype, np.integer)
    ):
        raise SinusLiftError(
            f"vol.data: must have real numeric dtype, got {vol.data.dtype}"
        )
    if any(int(dim) <= 0 for dim in vol.data.shape):
        raise SinusLiftError(
            f"vol.data: all dimensions must be > 0, got {vol.data.shape}"
        )

    try:
        aff = validate_voxel_affine(vol.affine, name="vol.affine")
    except GeometryError as exc:
        raise SinusLiftError(str(exc)) from exc

    spacing = _validate_vec3(vol.spacing, "vol.spacing")
    if any(s <= 0.0 for s in spacing):
        raise SinusLiftError(f"vol.spacing: all entries must be > 0, got {spacing}")

    aff_norms = np.linalg.norm(aff[:3, :3], axis=0)
    if not np.allclose(spacing, aff_norms, rtol=1e-3, atol=1e-5):
        raise SinusLiftError(
            f"vol.spacing {spacing} does not match vol.affine column norms "
            f"{aff_norms.tolist()}"
        )

    vol_shape = (
        int(vol.data.shape[0]),
        int(vol.data.shape[1]),
        int(vol.data.shape[2]),
    )
    return vol_shape, aff, spacing


def _validate_label_map(
    mask: object,
    vol_shape: tuple[int, int, int],
    vol_affine: np.ndarray,
    name: str,
) -> np.ndarray:
    """Require a non-empty boolean ``LabelMap`` matching ``vol_shape`` and ``vol_affine``."""
    if not isinstance(mask, LabelMap):
        raise SinusLiftError(
            f"{name}: expected LabelMap with validated affine, got {type(mask).__name__}"
        )
    if not isinstance(mask.data, np.ndarray) or mask.data.ndim != 3:
        raise SinusLiftError(f"{name}: LabelMap.data must be a 3D bool ndarray")
    if mask.data.dtype != np.dtype(bool):
        raise SinusLiftError(
            f"{name}: LabelMap.data must have dtype bool, got {mask.data.dtype}"
        )
    if mask.data.shape != vol_shape:
        raise SinusLiftError(
            f"{name}: shape {mask.data.shape} does not match volume {vol_shape}"
        )
    try:
        assert_affine_matches(mask.affine, vol_affine, name)
    except GeometryError as exc:
        raise SinusLiftError(str(exc)) from exc
    if not bool(mask.data.any()):
        raise SinusLiftError(f"{name}: mask is empty — fail closed")
    return mask.data


def _validate_spec(
    spec: object,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    np.ndarray,
    float,
    float,
    str,
    str,
]:
    """Validate ``SinusLiftPlanSpec`` fail-closed without any clinical defaults."""
    if not isinstance(spec, SinusLiftPlanSpec):
        raise SinusLiftError(
            f"spec: expected SinusLiftPlanSpec, got {type(spec).__name__}"
        )
    if not isinstance(spec.frame, str) or spec.frame != "CBCT_LPS":
        raise SinusLiftError(
            f"spec.frame: must be 'CBCT_LPS', got {spec.frame!r}"
        )
    if not isinstance(spec.approach, str) or spec.approach not in _VALID_APPROACHES:
        raise SinusLiftError(
            f"spec.approach: must be one of {_VALID_APPROACHES}, got {spec.approach!r}"
        )
    if not isinstance(spec.shape, str) or spec.shape not in _VALID_SHAPES:
        raise SinusLiftError(
            f"spec.shape: must be one of {_VALID_SHAPES}, got {spec.shape!r}"
        )

    site_tuple = _validate_vec3(spec.site_lps, "spec.site_lps")
    axis_tuple = _validate_vec3(spec.axis_lps, "spec.axis_lps")
    axis_vec = np.array(axis_tuple, dtype=np.float64)
    axis_norm = float(np.linalg.norm(axis_vec))
    if abs(axis_norm - 1.0) > _AXIS_UNIT_TOL:
        raise SinusLiftError(
            f"spec.axis_lps: must be a unit vector (|norm - 1| <= {_AXIS_UNIT_TOL}), "
            f"got norm={axis_norm:.6g}"
        )
    a_hat = axis_vec / axis_norm
    axis_unit_tuple = (float(a_hat[0]), float(a_hat[1]), float(a_hat[2]))

    elevation_height = _validate_positive_float(
        spec.elevation_height_mm, "spec.elevation_height_mm"
    )
    lift_radius = _validate_positive_float(
        spec.lift_radius_mm, "spec.lift_radius_mm"
    )
    return (
        site_tuple,
        axis_unit_tuple,
        a_hat,
        elevation_height,
        lift_radius,
        spec.approach,
        spec.shape,
    )


# --- Low-memory 3D ray sampling & local bony floor surface tracking --------


def _orthonormal_basis(a_hat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic right-handed orthonormal vectors ``(u_hat, v_hat)`` orthogonal to ``a_hat``."""
    helper = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(a_hat[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    u_hat = np.cross(a_hat, helper)
    u_hat = u_hat / float(np.linalg.norm(u_hat))
    v_hat = np.cross(a_hat, u_hat)
    v_hat = v_hat / float(np.linalg.norm(v_hat))
    return u_hat, v_hat


def _sample_mask_trilinear(mask: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """Trilinear interpolation of bool mask ``[k, j, i]`` at ``N`` points ``(i, j, k)`` (O(N) mem)."""
    nk, nj, ni = mask.shape
    ii = np.clip(ijk[:, 0], 0.0, float(ni - 1))
    jj = np.clip(ijk[:, 1], 0.0, float(nj - 1))
    kk = np.clip(ijk[:, 2], 0.0, float(nk - 1))

    i0 = np.floor(ii).astype(np.intp)
    j0 = np.floor(jj).astype(np.intp)
    k0 = np.floor(kk).astype(np.intp)
    i1 = np.minimum(i0 + 1, ni - 1)
    j1 = np.minimum(j0 + 1, nj - 1)
    k1 = np.minimum(k0 + 1, nk - 1)

    wi = ii - i0
    wj = jj - j0
    wk = kk - k0
    w0i = 1.0 - wi
    w0j = 1.0 - wj
    w0k = 1.0 - wk

    return (
        w0k * w0j * w0i * mask[k0, j0, i0]
        + w0k * w0j * wi * mask[k0, j0, i1]
        + w0k * wj * w0i * mask[k0, j1, i0]
        + w0k * wj * wi * mask[k0, j1, i1]
        + wk * w0j * w0i * mask[k1, j0, i0]
        + wk * w0j * wi * mask[k1, j0, i1]
        + wk * wj * w0i * mask[k1, j1, i0]
        + wk * wj * wi * mask[k1, j1, i1]
    )


def _sample_mask_nearest(mask: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    """Nearest-neighbor lookup of bool mask ``[k, j, i]`` at ``N`` points ``(i, j, k)``."""
    nk, nj, ni = mask.shape
    ii = np.clip(np.rint(ijk[:, 0]).astype(np.intp), 0, ni - 1)
    jj = np.clip(np.rint(ijk[:, 1]).astype(np.intp), 0, nj - 1)
    kk = np.clip(np.rint(ijk[:, 2]).astype(np.intp), 0, nk - 1)
    return mask[kk, jj, ii]


def _ray_fov_slab_batch(
    origins_ijk: np.ndarray,
    d_ijk: np.ndarray,
    vol_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ray-box slab intersection ``[w_min, w_max]`` in voxel index space.

    Parameters:
        origins_ijk: Array of shape ``(M, 3)`` with ray origins in continuous ``(i, j, k)``.
        d_ijk: Direction vector ``(3,)`` in continuous ``(i, j, k)`` per mm along ``a_hat``.
        vol_shape: ``(nk, nj, ni)`` volume dimensions.

    Returns:
        ``(w_min, w_max, valid)`` each of shape ``(M,)``.
    """
    nk, nj, ni = vol_shape
    max_idx = (float(ni - 1), float(nj - 1), float(nk - 1))
    n_rays = origins_ijk.shape[0]
    w_min = np.full(n_rays, -np.inf, dtype=np.float64)
    w_max = np.full(n_rays, np.inf, dtype=np.float64)
    valid = np.ones(n_rays, dtype=bool)

    for dim in range(3):
        orig = origins_ijk[:, dim]
        dir_d = float(d_ijk[dim])
        hi_d = max_idx[dim]
        if abs(dir_d) < 1e-12:
            valid &= (orig >= -_FOV_INDEX_EPS) & (orig <= hi_d + _FOV_INDEX_EPS)
        else:
            t1 = (0.0 - orig) / dir_d
            t2 = (hi_d - orig) / dir_d
            lo_t = np.minimum(t1, t2)
            hi_t = np.maximum(t1, t2)
            w_min = np.maximum(w_min, lo_t)
            w_max = np.minimum(w_max, hi_t)

    valid &= np.isfinite(w_min) & np.isfinite(w_max) & (w_max >= w_min - _FOV_INDEX_EPS)
    return w_min, w_max, valid


def _interp_crossing_down(ws: np.ndarray, vals: np.ndarray, idx_hi: int) -> float:
    """Sub-step linear interpolation where ``vals`` crosses 0.5 downward between ``idx_hi`` and ``idx_hi + 1``."""
    v0 = float(vals[idx_hi])
    v1 = float(vals[idx_hi + 1])
    frac = (v0 - 0.5) / (v0 - v1) if v0 > v1 else 0.5
    frac = min(1.0, max(0.0, frac))
    return float(ws[idx_hi] + frac * (ws[idx_hi + 1] - ws[idx_hi]))


def _interp_crossing_up(ws: np.ndarray, vals: np.ndarray, idx_hi: int) -> float:
    """Sub-step linear interpolation where ``vals`` crosses 0.5 upward between ``idx_hi - 1`` and ``idx_hi``."""
    v0 = float(vals[idx_hi - 1])
    v1 = float(vals[idx_hi])
    frac = (0.5 - v0) / (v1 - v0) if v1 > v0 else 0.5
    frac = min(1.0, max(0.0, frac))
    return float(ws[idx_hi - 1] + frac * (ws[idx_hi] - ws[idx_hi - 1]))


def _find_cavity_top(
    ws: np.ndarray,
    sinus_tri: np.ndarray,
    in_sinus: np.ndarray,
    start_idx: int,
    stop_idx: int,
    k_fov_hi: int,
    w_fov_max: float,
    dw: float,
) -> tuple[bool, float | None]:
    """Return ``(has_sinus, w_cavity_top)`` in ``[start_idx, stop_idx)``.

    ``w_cavity_top`` is ``None`` when ``sinus_cavity`` continues past the scan window
    before reaching ``w_fov_max``.
    """
    if start_idx >= stop_idx:
        return False, None
    window = in_sinus[start_idx:stop_idx]
    if not bool(window.any()):
        return False, None

    last_rel = int(np.flatnonzero(window)[-1])
    last_idx = start_idx + last_rel

    # If the sinus cavity extends to the end of a truncated scan window (not FOV end),
    # its true ceiling lies above ws[k_fov_hi].
    if last_idx == k_fov_hi and stop_idx == k_fov_hi + 1 and float(ws[k_fov_hi]) < w_fov_max - dw:
        return True, None

    tri_window = sinus_tri[start_idx:stop_idx] >= 0.5
    if bool(tri_window.any()):
        tri_last = start_idx + int(np.flatnonzero(tri_window)[-1])
        if tri_last + 1 <= k_fov_hi and float(sinus_tri[tri_last + 1]) < 0.5:
            return True, _interp_crossing_down(ws, sinus_tri, tri_last)
        return True, float(ws[tri_last])

    return True, float(ws[last_idx])


def _analyze_ray_profile(
    ws: np.ndarray,
    bone_tri: np.ndarray,
    sinus_tri: np.ndarray,
    sinus_near: np.ndarray,
    w_pred: float,
    h_req: float,
    w_fov_min: float,
    w_fov_max: float,
    dw: float,
    max_up_gap: float,
) -> tuple[str, float, float | None, float | None]:
    """Locate local bony sinus floor and superior bounds on one sampled ray.

    Returns ``(status, w_floor, w_roof_bone, w_cavity_top)`` where ``status`` is:
    - ``"ok"``: valid bony sinus floor facing ``sinus_cavity``.
    - ``"extend"``: scan window was truncated before resolving floor, sinus, or roof;
      caller should re-scan this ray across the full FOV.
    - ``"invalid"``: no valid bony sinus floor facing ``sinus_cavity`` on this ray.
    """
    in_fov = (ws >= w_fov_min - _FOV_INDEX_EPS) & (ws <= w_fov_max + _FOV_INDEX_EPS)
    fov_indices = np.flatnonzero(in_fov)
    if fov_indices.size < 2:
        if (
            ws.size > 0
            and (
                float(ws[0]) > w_fov_min + dw + _FOV_INDEX_EPS
                or float(ws[-1]) < w_fov_max - dw - _FOV_INDEX_EPS
            )
        ):
            return "extend", math.nan, None, None
        return "invalid", math.nan, None, None

    k_lo = int(fov_indices[0])
    k_hi = int(fov_indices[-1])
    at_fov_lo = float(ws[k_lo]) <= w_fov_min + dw + _FOV_INDEX_EPS
    at_fov_hi = float(ws[k_hi]) >= w_fov_max - dw - _FOV_INDEX_EPS

    in_bone = bone_tri >= 0.5
    in_sinus = (sinus_tri >= 0.5) | sinus_near

    # Closest sample inside [k_lo, k_hi] to w_pred.
    m = int(np.searchsorted(ws[k_lo : k_hi + 1], w_pred))
    if m <= 0:
        m_idx = k_lo
    elif m >= (k_hi - k_lo + 1):
        m_idx = k_hi
    else:
        cand_lo = k_lo + m - 1
        cand_hi = k_lo + m
        m_idx = cand_lo if abs(float(ws[cand_lo]) - w_pred) <= abs(float(ws[cand_hi]) - w_pred) else cand_hi

    b_start: int
    idx_exit: int

    if bool(in_bone[m_idx]):
        idx = m_idx
        while idx < k_hi and bool(in_bone[idx + 1]):
            idx += 1
        if idx >= k_hi:
            return ("invalid" if at_fov_hi else "extend"), math.nan, None, None
        idx_exit = idx

        b_start = m_idx
        while b_start > k_lo and bool(in_bone[b_start - 1]):
            b_start -= 1
        if b_start == k_lo and not at_fov_lo:
            return "extend", math.nan, None, None
    else:
        # Walk downward from w_pred to reach the superior surface of subantral bone.
        idx = m_idx
        while idx > k_lo and not bool(in_bone[idx]):
            idx -= 1
        if bool(in_bone[idx]):
            if idx >= k_hi:
                return ("invalid" if at_fov_hi else "extend"), math.nan, None, None
            idx_exit = idx

            b_start = idx
            while b_start > k_lo and bool(in_bone[b_start - 1]):
                b_start -= 1
            if b_start == k_lo and not at_fov_lo:
                return "extend", math.nan, None, None
        elif not at_fov_lo:
            return "extend", math.nan, None, None
        else:
            # Fallback for ultra-thin subantral bone where w_pred dipped slightly below crest:
            # search upward from m_idx, refusing to cross sinus_cavity or jump across a
            # perforated floor / mucosal gap larger than max_up_gap.
            ahead = np.flatnonzero(in_bone[m_idx + 1 : k_hi + 1])
            if ahead.size == 0:
                return ("invalid" if at_fov_hi else "extend"), math.nan, None, None
            b_start = m_idx + 1 + int(ahead[0])
            if bool(np.any(in_sinus[k_lo:b_start])):
                return "invalid", math.nan, None, None
            if (float(ws[b_start]) - w_pred) > max_up_gap:
                return "invalid", math.nan, None, None
            b_end = b_start
            while b_end < k_hi and bool(in_bone[b_end + 1]):
                b_end += 1
            if b_end >= k_hi:
                return ("invalid" if at_fov_hi else "extend"), math.nan, None, None
            idx_exit = b_end

    # Fail closed if sinus_cavity lies below the resolved bone segment (overlying shelf/septum/roof).
    if b_start > k_lo and bool(np.any(in_sinus[k_lo:b_start])):
        return "invalid", math.nan, None, None

    w_floor = _interp_crossing_down(ws, bone_tri, idx_exit)

    # Identify first superior bone above w_floor (sinus roof or lateral/medial wall).
    tail_bone = np.flatnonzero(in_bone[idx_exit + 1 : k_hi + 1])
    if tail_bone.size > 0:
        next_bone_idx = idx_exit + 1 + int(tail_bone[0])
        w_roof_bone: float | None = _interp_crossing_up(ws, bone_tri, next_bone_idx)
    else:
        next_bone_idx = k_hi + 1
        w_roof_bone = None

    has_sinus, w_cavity_top = _find_cavity_top(
        ws, sinus_tri, in_sinus, idx_exit + 1, next_bone_idx, k_hi, w_fov_max, dw
    )

    if not has_sinus:
        # If no roof bone was seen and our scan stopped short of w_fov_max, thick mucosa
        # may place the air lumen above ws[k_hi] -> extend to full FOV before rejecting.
        if w_roof_bone is None and not at_fov_hi:
            return "extend", math.nan, None, None
        return "invalid", math.nan, None, None

    # If the planned lift top exceeds the truncated scan window and no roof/ceiling was
    # encountered yet, extend the scan to verify superior roof/ceiling bounds.
    if not at_fov_hi and (w_floor + h_req) > float(ws[k_hi]) - dw:
        if w_roof_bone is None and w_cavity_top is None:
            return "extend", math.nan, None, None

    return "ok", w_floor, w_roof_bone, w_cavity_top


def _sample_single_ray_full_fov(
    origin_ijk: np.ndarray,
    d_ijk: np.ndarray,
    bone_arr: np.ndarray,
    sinus_arr: np.ndarray,
    w_fov_min: float,
    w_fov_max: float,
    dw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample a single ray across its entire in-FOV span ``[w_fov_min, w_fov_max]``."""
    span = max(0.0, w_fov_max - w_fov_min)
    n_steps = max(2, int(math.ceil(span / dw)) + 1)
    ws = np.linspace(w_fov_min, w_fov_max, n_steps, dtype=np.float64)
    ijk = origin_ijk[None, :] + ws[:, None] * d_ijk[None, :]
    bone_tri = _sample_mask_trilinear(bone_arr, ijk)
    sinus_tri = _sample_mask_trilinear(sinus_arr, ijk)
    sinus_near = _sample_mask_nearest(sinus_arr, ijk)
    return ws, bone_tri, sinus_tri, sinus_near


def _check_column_bounds(
    w_floor: float,
    h_val: float,
    w_fov_min: float,
    w_fov_max: float,
    w_roof_bone: float | None,
    w_cavity_top: float | None,
) -> None:
    """Enforce FOV, superior bony sinus roof, and sinus cavity ceiling bounds fail-closed."""
    w_top = w_floor + h_val
    if w_floor < w_fov_min - _FOV_INDEX_EPS or w_top > w_fov_max + _FOV_INDEX_EPS:
        raise SinusLiftError(
            "Planned sinus lift envelope exceeds volume FOV — fail closed"
        )
    if h_val > 0.0:
        if w_roof_bone is not None and w_top > w_roof_bone + _BOUND_EPS_MM:
            raise SinusLiftError(
                "Planned sinus lift envelope exceeds or intersects superior sinus roof bone — fail closed"
            )
        if w_cavity_top is not None and w_top > w_cavity_top + _BOUND_EPS_MM:
            raise SinusLiftError(
                "Planned sinus lift envelope exceeds superior sinus cavity ceiling — fail closed"
            )


def _trace_central_bounds(
    site_ijk: np.ndarray,
    d_ijk: np.ndarray,
    bone_arr: np.ndarray,
    sinus_arr: np.ndarray,
    vol_shape: tuple[int, int, int],
    w_floor_0: float,
    elevation_height: float,
    dw: float,
) -> tuple[float | None, float | None]:
    """Trace central ray across full FOV to verify superior roof/ceiling and seed scan span."""
    w_fmin_arr, w_fmax_arr, valid_arr = _ray_fov_slab_batch(
        site_ijk[None, :], d_ijk, vol_shape
    )
    if not bool(valid_arr[0]):
        raise SinusLiftError("Central sinus lift ray does not intersect volume FOV")

    w_fmin = float(w_fmin_arr[0])
    w_fmax = float(w_fmax_arr[0])
    ws, bone_tri, sinus_tri, sinus_near = _sample_single_ray_full_fov(
        site_ijk, d_ijk, bone_arr, sinus_arr, w_fmin, w_fmax, dw
    )
    status, _w_f_check, w_roof_0, w_cav_top_0 = _analyze_ray_profile(
        ws,
        bone_tri,
        sinus_tri,
        sinus_near,
        w_floor_0,
        elevation_height,
        w_fmin,
        w_fmax,
        dw,
        max_up_gap=2.0 * dw,
    )
    if status != "ok":
        raise SinusLiftError(
            "Central ray does not present a valid bony sinus floor facing sinus_cavity"
        )

    _check_column_bounds(
        w_floor_0, elevation_height, w_fmin, w_fmax, w_roof_0, w_cav_top_0
    )
    return w_roof_0, w_cav_top_0


def _height_profile(shape: str, elevation_height: float, lift_radius: float, r: float) -> float:
    if r >= lift_radius:
        return elevation_height if shape == "cylinder" else 0.0
    if shape == "cylinder":
        return elevation_height
    frac = max(0.0, 1.0 - (r * r) / (lift_radius * lift_radius))
    return elevation_height * frac


def _build_floor_surface_and_check_bounds(
    p0: np.ndarray,
    a_hat: np.ndarray,
    u_hat: np.ndarray,
    v_hat: np.ndarray,
    inv_aff: np.ndarray,
    bone_arr: np.ndarray,
    sinus_arr: np.ndarray,
    vol_shape: tuple[int, int, int],
    spacing: tuple[float, float, float],
    w_crest_0: float,
    w_floor_0: float,
    w_cavity_top_0: float | None,
    elevation_height: float,
    lift_radius: float,
    shape: str,
) -> tuple[np.ndarray, float, float, float, float]:
    """Track local bony sinus floor ``w_floor(u, v)`` via ring BFS and verify all bounds.

    Returns ``(w_floor_grid, u0, du, w_floor_min_interior, w_top_max_interior)``.
    """
    min_sp = float(min(spacing))
    max_sp = float(max(spacing))
    dw = min(_GRID_RAY_STEP_MM, 0.35 * min_sp)

    d_ijk = inv_aff[:3, :3] @ a_hat
    p0_ijk = inv_aff[:3, :3] @ p0 + inv_aff[:3, 3]
    u_ijk = inv_aff[:3, :3] @ u_hat
    v_ijk = inv_aff[:3, :3] @ v_hat

    # Fast-fail O(1) FOV check on the lift perimeter circle r == R before BFS tracing.
    n_perim = max(64, int(math.ceil(2.0 * math.pi * lift_radius / (0.5 * min_sp))))
    angles = np.linspace(0.0, 2.0 * math.pi, n_perim, endpoint=False)
    pu = lift_radius * np.cos(angles)
    pv = lift_radius * np.sin(angles)
    perim_base_ijk = (
        p0_ijk[None, :]
        + pu[:, None] * u_ijk[None, :]
        + pv[:, None] * v_ijk[None, :]
    )
    _pf_min, _pf_max, perim_fov_ok = _ray_fov_slab_batch(
        perim_base_ijk, d_ijk, vol_shape
    )
    if not bool(perim_fov_ok.all()):
        raise SinusLiftError(
            "Planned sinus lift disk extends outside volume FOV — fail closed"
        )

    target_du = min(0.75 * min_sp, lift_radius / 6.0)
    target_du = max(target_du, 1e-3)
    pad_uv = max(max_sp, 2.0 * target_du)
    half_span = lift_radius + pad_uv
    n_half = min(_MAX_GRID_HALF, max(6, int(math.ceil(half_span / target_du))))
    du = half_span / float(n_half)
    n_grid = 2 * n_half + 1
    u0 = -float(n_half) * du

    coords_1d = u0 + np.arange(n_grid, dtype=np.float64) * du
    uu, vv = np.meshgrid(coords_1d, coords_1d, indexing="ij")
    rr = np.hypot(uu, vv)

    # Interior nodes strictly covered by the planned lift disk r <= R.
    interior_mask = rr <= (lift_radius + 1e-9)
    # Active nodes include all 4 corners of any cell intersecting r <= R.
    active_radius = lift_radius + math.sqrt(2.0) * du + 1e-9
    active_mask = rr <= active_radius

    w_floor_grid = np.full((n_grid, n_grid), np.nan, dtype=np.float64)
    valid_grid = np.zeros((n_grid, n_grid), dtype=bool)
    w_floor_grid[n_half, n_half] = w_floor_0
    valid_grid[n_half, n_half] = True

    max_up_gap = max(2.0 * max_sp, 4.0 * du)

    # Pre-allocate Chebyshev rings k = 1..n_half in ascending order so every node's
    # inner neighbors (closer to the central ray) are resolved before it is traced.
    center = n_half
    scan_margin = max(4.0, 6.0 * max_sp)
    upper_hint = (
        w_cavity_top_0 + 2.0 * max_sp
        if w_cavity_top_0 is not None
        else w_floor_0 + elevation_height + scan_margin
    )

    for ring in range(1, n_half + 1):
        ring_nodes: list[tuple[int, int]] = []
        lo_idx = center - ring
        hi_idx = center + ring
        for iu in range(lo_idx, hi_idx + 1):
            if active_mask[iu, lo_idx]:
                ring_nodes.append((iu, lo_idx))
            if active_mask[iu, hi_idx]:
                ring_nodes.append((iu, hi_idx))
        for iv in range(lo_idx + 1, hi_idx):
            if active_mask[lo_idx, iv]:
                ring_nodes.append((lo_idx, iv))
            if active_mask[hi_idx, iv]:
                ring_nodes.append((hi_idx, iv))

        if not ring_nodes:
            continue

        ius = np.array([n[0] for n in ring_nodes], dtype=np.intp)
        ivs = np.array([n[1] for n in ring_nodes], dtype=np.intp)
        u_vals = coords_1d[ius]
        v_vals = coords_1d[ivs]
        r_vals = rr[ius, ivs]
        is_int_vals = interior_mask[ius, ivs]

        # Predict w_floor for each node from its already-resolved inner neighbor(s).
        w_preds = np.empty(len(ring_nodes), dtype=np.float64)
        for idx_n, (iu, iv) in enumerate(ring_nodes):
            di = -1 if iu > center else (1 if iu < center else 0)
            dj = -1 if iv > center else (1 if iv < center else 0)
            preds: list[float] = []
            cands = [(iu + di, iv + dj)]
            if di != 0 and dj != 0:
                if max(abs(iu + di - center), abs(iv - center)) == ring - 1:
                    cands.append((iu + di, iv))
                if max(abs(iu - center), abs(iv + dj - center)) == ring - 1:
                    cands.append((iu, iv + dj))
            for ci, cj in cands:
                if valid_grid[ci, cj]:
                    preds.append(float(w_floor_grid[ci, cj]))
            if not preds:
                # Fallback to any valid 8-neighbor in an inner ring.
                for oi in (-1, 0, 1):
                    for oj in (-1, 0, 1):
                        ni_c, nj_c = iu + oi, iv + oj
                        if (
                            0 <= ni_c < n_grid
                            and 0 <= nj_c < n_grid
                            and valid_grid[ni_c, nj_c]
                        ):
                            preds.append(float(w_floor_grid[ni_c, nj_c]))
            w_preds[idx_n] = float(np.mean(preds)) if preds else w_floor_0

        origins_ijk = (
            p0_ijk[None, :]
            + u_vals[:, None] * u_ijk[None, :]
            + v_vals[:, None] * v_ijk[None, :]
        )
        w_fmin_arr, w_fmax_arr, fov_ok_arr = _ray_fov_slab_batch(
            origins_ijk, d_ijk, vol_shape
        )

        # Any interior node whose ray misses the volume FOV fails closed immediately.
        if bool(np.any(is_int_vals & (~fov_ok_arr))):
            raise SinusLiftError(
                "Planned sinus lift disk extends outside volume FOV — fail closed"
            )

        valid_ray_indices = np.flatnonzero(fov_ok_arr)
        if valid_ray_indices.size == 0:
            continue

        # Shared bounded scan window for this ring (chunked for low memory).
        ring_fov_lo = float(w_fmin_arr[valid_ray_indices].min())
        ring_fov_hi = float(w_fmax_arr[valid_ray_indices].max())
        scan_lo = max(
            ring_fov_lo,
            min(w_crest_0 - 2.0 * max_sp, float(w_preds[valid_ray_indices].min()) - scan_margin),
        )
        scan_hi = min(
            ring_fov_hi,
            max(
                float(w_preds[valid_ray_indices].max()) + elevation_height + scan_margin,
                upper_hint,
            ),
        )
        if scan_hi <= scan_lo + dw:
            scan_lo, scan_hi = ring_fov_lo, ring_fov_hi

        n_w = max(2, int(math.ceil((scan_hi - scan_lo) / dw)) + 1)
        ws_ring = np.linspace(scan_lo, scan_hi, n_w, dtype=np.float64)
        chunk_size = max(1, _MAX_BATCH_SAMPLES // n_w)

        for start in range(0, valid_ray_indices.size, chunk_size):
            batch_sel = valid_ray_indices[start : start + chunk_size]
            b_len = batch_sel.size
            batch_orig = origins_ijk[batch_sel]
            ijk_batch = (
                batch_orig[:, None, :]
                + ws_ring[None, :, None] * d_ijk[None, None, :]
            ).reshape(b_len * n_w, 3)

            bone_b = _sample_mask_trilinear(bone_arr, ijk_batch).reshape(b_len, n_w)
            sinus_b = _sample_mask_trilinear(sinus_arr, ijk_batch).reshape(b_len, n_w)
            snear_b = _sample_mask_nearest(sinus_arr, ijk_batch).reshape(b_len, n_w)
            del ijk_batch

            for local_i, r_idx in enumerate(batch_sel):
                iu = int(ius[r_idx])
                iv = int(ivs[r_idx])
                r_cur = float(r_vals[r_idx])
                is_int = bool(is_int_vals[r_idx])
                w_pred = float(w_preds[r_idx])
                w_fmin = float(w_fmin_arr[r_idx])
                w_fmax = float(w_fmax_arr[r_idx])
                h_cur = _height_profile(shape, elevation_height, lift_radius, r_cur)

                status, w_f, w_roof, w_cav_top = _analyze_ray_profile(
                    ws_ring,
                    bone_b[local_i],
                    sinus_b[local_i],
                    snear_b[local_i],
                    w_pred,
                    h_cur,
                    w_fmin,
                    w_fmax,
                    dw,
                    max_up_gap,
                )
                if status == "extend":
                    ws_full, b_full, s_full, sn_full = _sample_single_ray_full_fov(
                        origins_ijk[r_idx], d_ijk, bone_arr, sinus_arr, w_fmin, w_fmax, dw
                    )
                    status, w_f, w_roof, w_cav_top = _analyze_ray_profile(
                        ws_full,
                        b_full,
                        s_full,
                        sn_full,
                        w_pred,
                        h_cur,
                        w_fmin,
                        w_fmax,
                        dw,
                        max_up_gap,
                    )

                if status != "ok":
                    if is_int:
                        raise SinusLiftError(
                            "Planned sinus lift disk extends off bony sinus floor "
                            "or lacks sinus cavity above bone — fail closed"
                        )
                    continue

                # For padding nodes outside r > R, ignore sudden jumps onto a side wall.
                if not is_int and abs(w_f - w_pred) > max(2.0, 4.0 * max_sp):
                    continue

                if is_int:
                    _check_column_bounds(
                        w_f, h_cur, w_fmin, w_fmax, w_roof, w_cav_top
                    )

                w_floor_grid[iu, iv] = w_f
                valid_grid[iu, iv] = True

            del bone_b, sinus_b, snear_b

    # Fill any unresolved padding/corner cells via nearest valid floor node (no NaNs).
    if not bool(valid_grid.all()):
        nearest_idx = ndimage.distance_transform_edt(
            ~valid_grid, return_distances=False, return_indices=True
        )
        w_floor_grid = w_floor_grid[nearest_idx[0], nearest_idx[1]]

    # Exact perimeter circle r == R FOV & superior roof bone verification.
    w_perim = _bilinear_eval_grid(w_floor_grid, u0, du, pu, pv)
    h_perim = elevation_height if shape == "cylinder" else 0.0

    nk, nj, ni = vol_shape
    max_ijk = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    bot_ijk = perim_base_ijk + w_perim[:, None] * d_ijk[None, :]
    top_ijk = perim_base_ijk + (w_perim + h_perim)[:, None] * d_ijk[None, :]
    if (
        bool(np.any(bot_ijk < -_FOV_INDEX_EPS))
        or bool(np.any(bot_ijk > max_ijk[None, :] + _FOV_INDEX_EPS))
        or bool(np.any(top_ijk < -_FOV_INDEX_EPS))
        or bool(np.any(top_ijk > max_ijk[None, :] + _FOV_INDEX_EPS))
    ):
        raise SinusLiftError(
            "Planned sinus lift perimeter exceeds volume FOV — fail closed"
        )
    if h_perim > 0.0 and bool(np.any(_sample_mask_trilinear(bone_arr, top_ijk) >= 0.5)):
        raise SinusLiftError(
            "Planned sinus lift perimeter intersects superior sinus roof/wall bone — fail closed"
        )

    # Compute guaranteed enclosing axial bounds over ALL active_mask bilinear corners
    # (prevents sub-cell edge clipping on steep slopes or when _MAX_GRID_HALF caps n_half).
    active_floors = w_floor_grid[active_mask]
    w_floor_min_env = min(float(active_floors.min()), float(w_perim.min()))
    if shape == "cylinder":
        w_top_max_env = max(
            float(active_floors.max()) + elevation_height,
            float((w_perim + h_perim).max()),
        )
    else:
        r_active_lo = np.maximum(0.0, rr[active_mask] - math.sqrt(2.0) * du)
        h_active_upper = elevation_height * np.maximum(
            0.0, 1.0 - (r_active_lo * r_active_lo) / (lift_radius * lift_radius)
        )
        w_top_max_env = max(
            float(np.max(active_floors + h_active_upper)),
            float((w_perim + h_perim).max()),
        )
    return w_floor_grid, u0, du, w_floor_min_env, w_top_max_env


def _bilinear_eval_grid(
    grid: np.ndarray,
    u0: float,
    du: float,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Fast vectorized bilinear interpolation on uniform square 2D ``grid``."""
    n = grid.shape[0]
    inv_du = 1.0 / du
    fu = np.clip((u - u0) * inv_du, 0.0, float(n - 1) - 1e-12)
    fv = np.clip((v - u0) * inv_du, 0.0, float(n - 1) - 1e-12)
    iu0 = np.floor(fu).astype(np.intp)
    iv0 = np.floor(fv).astype(np.intp)
    iu1 = np.minimum(iu0 + 1, n - 1)
    iv1 = np.minimum(iv0 + 1, n - 1)
    tu = fu - iu0
    tv = fv - iv0
    return (
        (1.0 - tu) * (1.0 - tv) * grid[iu0, iv0]
        + tu * (1.0 - tv) * grid[iu1, iv0]
        + (1.0 - tu) * tv * grid[iu0, iv1]
        + tu * tv * grid[iu1, iv1]
    )


def _envelope_bbox_lps(
    p0: np.ndarray,
    a_hat: np.ndarray,
    lift_radius: float,
    w_min: float,
    w_max: float,
    pad_mm: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute tight axis-aligned LPS bounding box enclosing the planned lift envelope."""
    lo = np.empty(3, dtype=np.float64)
    hi = np.empty(3, dtype=np.float64)
    for d in range(3):
        ad = float(a_hat[d])
        rad_proj = lift_radius * math.sqrt(max(0.0, 1.0 - ad * ad))
        w1 = w_min * ad
        w2 = w_max * ad
        lo[d] = float(p0[d]) + min(w1, w2) - rad_proj - pad_mm
        hi[d] = float(p0[d]) + max(w1, w2) + rad_proj + pad_mm
    return (
        (float(lo[0]), float(lo[1]), float(lo[2])),
        (float(hi[0]), float(hi[1]), float(hi[2])),
    )


def _lift_geometry(
    bone: LabelMap, vol: Volume, sinus_arr: np.ndarray, vol_affine: np.ndarray,
    spacing: tuple[float, float, float], p0: np.ndarray, a_hat: np.ndarray,
    w_crest_0: float, w_floor_0: float, elevation_height: float,
    lift_radius: float, shape: str, ss: int,
) -> tuple[CroppedMask, dict]:
    """Trace and rasterize the envelope after the independent ridge review."""
    bone_arr = bone.data
    vol_shape = bone.shape
    u_hat, v_hat = _orthonormal_basis(a_hat)
    inv_aff = np.linalg.inv(vol_affine)
    site_ijk = inv_aff[:3, :3] @ p0 + inv_aff[:3, 3]
    d_ijk = inv_aff[:3, :3] @ a_hat
    dw = min(_RAY_STEP_DEFAULT_MM, 0.25 * float(min(spacing)))

    _w_roof_0, w_cavity_top_0 = _trace_central_bounds(
        site_ijk,
        d_ijk,
        bone_arr,
        sinus_arr,
        vol_shape,
        w_floor_0,
        elevation_height,
        dw,
    )

    w_floor_grid, u0, du, w_floor_min, w_top_max = _build_floor_surface_and_check_bounds(
        p0,
        a_hat,
        u_hat,
        v_hat,
        inv_aff,
        bone_arr,
        sinus_arr,
        vol_shape,
        spacing,
        w_crest_0,
        w_floor_0,
        w_cavity_top_0,
        elevation_height,
        lift_radius,
        shape,
    )

    bbox_lps = _envelope_bbox_lps(
        p0, a_hat, lift_radius, w_floor_min, w_top_max, pad_mm=0.5 * float(max(spacing))
    )

    p0_x, p0_y, p0_z = float(p0[0]), float(p0[1]), float(p0[2])
    ux, uy, uz = float(u_hat[0]), float(u_hat[1]), float(u_hat[2])
    vx, vy, vz = float(v_hat[0]), float(v_hat[1]), float(v_hat[2])
    ax, ay, az = float(a_hat[0]), float(a_hat[1]), float(a_hat[2])
    r_sq = lift_radius * lift_radius
    inv_r_sq = 1.0 / r_sq
    w_lo_clip = w_floor_min - 1e-6
    w_hi_clip = w_top_max + 1e-6
    is_cylinder = shape == "cylinder"

    def _lift_region_fn(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        dx = x - p0_x
        dy = y - p0_y
        dz = z - p0_z
        w = dx * ax + dy * ay + dz * az
        out = np.zeros(w.shape, dtype=bool)
        w_ok = (w >= w_lo_clip) & (w <= w_hi_clip)
        if not bool(w_ok.any()):
            return out
        u = dx * ux + dy * uy + dz * uz
        v = dx * vx + dy * vy + dz * vz
        r2 = u * u + v * v
        cand = w_ok & (r2 <= r_sq)
        if not bool(cand.any()):
            return out
        wf = _bilinear_eval_grid(w_floor_grid, u0, du, u[cand], v[cand])
        w_c = w[cand]
        if is_cylinder:
            out[cand] = (w_c > wf) & (w_c <= wf + elevation_height)
        else:
            h_c = elevation_height * (1.0 - r2[cand] * inv_r_sq)
            out[cand] = (w_c > wf) & (w_c <= wf + h_c)
        return out

    # Single source of truth for ROI-cropped occupancy & Boolean augmentation volume.
    try:
        occ = rasterize_occupancy(_lift_region_fn, vol, bbox_lps, supersample=ss)
        target_occ = occ.union_with(bone)
        graft_mask, aug_info = planned_augmentation(target_occ, bone, vol)
    except GeometryError as exc:
        raise SinusLiftError(str(exc)) from exc

    planned_volume_mm3 = float(aug_info["planned_volume_mm3"])
    if (
        not math.isfinite(planned_volume_mm3)
        or planned_volume_mm3 <= 0.0
        or not graft_mask.any()
    ):
        raise SinusLiftError(
            "Planned sinus lift produced an empty graft envelope — fail closed"
        )

    return graft_mask, aug_info


def _air_core(air, limits):
    """Keep centres of axial air runs strictly wider than the configured opening.

    Each axis is tested against the original air (a cross, not a box). For an
    even run the centre lies between voxels, so retain both adjacent centres
    to avoid a preferred direction. Only boolean work arrays are needed.
    """
    core = air.copy()
    for axis, limit in enumerate(limits):
        if limit == 0:
            continue
        run = ndimage.minimum_filter1d(air, limit + 1, axis=axis, mode="constant")
        if limit % 2:
            view = np.moveaxis(run, axis, 0)
            view[:-1] |= view[1:]
        core &= run
    return core


def _separate_outlets(connected, seed, faces, spacing_kji, width_mm, min_core_fraction=0.05):
    """Require a separate chamber beyond a narrow passage on every open face."""
    if any(i < 0 or i >= n for i, n in zip(seed, connected.shape)) or not connected[seed]:
        return False
    if any(n * step <= width_mm for n, step in zip(connected.shape, spacing_kji)):
        return False
    # Snap only round-off at integral voxel counts (e.g. DICOM slice spacing).
    ratios = (width_mm / step for step in spacing_kji)
    limits = tuple(math.floor(r * (1 + 1e-12)) for r in ratios)
    if any(n <= limit for n, limit in zip(connected.shape, limits)):
        return False  # no room for a core
    core = _air_core(connected, limits)

    # A wall seed may lie in the shell discarded by the width test. Reach
    # only through air within that shell, never across bone or a distant neck.
    start = np.zeros_like(core)
    start[seed] = True
    nearby = None
    if not core[seed]:
        reach = tuple((limit + 1) // 2 for limit in limits)
        local = tuple(slice(max(0, i - r), i + r + 1) for i, r in zip(seed, reach))
        nearby = ndimage.binary_propagation(start[local], mask=connected[local]) & core[local]
        if not nearby.any():
            raise SinusFovError(f"{_OPEN_AIR} Hãy dời hạt giống vào giữa khoang khí xoang.")
        # Never pool disconnected islands to pass the volume test.
        start[seed] = False
        start[local][np.unravel_index(nearby.argmax(), nearby.shape)] = True
    chamber = ndimage.binary_propagation(start, mask=core)
    if nearby is not None and np.any(nearby & ~chamber[local]):
        return False
    # Same acquisition grid, so the voxel volume cancels. Compare with ALL
    # connected air, including fragments and the shell lost on rough walls.
    if np.count_nonzero(chamber) < min_core_fraction * np.count_nonzero(connected):
        return False
    for axis, side in faces:
        layers = np.moveaxis(connected, axis, 0)
        if side == -1:
            layers = layers[::-1]
        face = layers[0]
        # First possible core layer measured inward from the acquisition face.
        inset = limits[axis] // 2
        inner = inset if side == 0 else -1 - inset
        if np.moveaxis(chamber, axis, 0)[inner].any():
            return False
        face_limits = limits[:axis] + limits[axis + 1:]
        # A diagonal tube can have long axial runs without any chamber.
        # Require a solid box wider than the neck in all three dimensions
        # flush with each face component, not just a cross on the face.
        through = layers[:limits[axis] + 1].all(axis=0)
        outlets = ndimage.minimum_filter(through, size=tuple(n + 1 for n in face_limits),
                                         mode="constant")
        outlets &= np.moveaxis(core, axis, 0)[inner]
        if not np.array_equal(ndimage.binary_propagation(outlets, mask=face), face):
            return False
    return True


# --- Public API ------------------------------------------------------------


def require_connected_air_in_fov(vol: Volume, seg: SinusSegmentationResult) -> Optional[str]:
    """Follow the selected ROI air component on the acquisition grid, preserving the preview.

    Grow the box only across faces reached by six-connected air. Once the
    component is interior, no path to any original face can leave this box.
    Return a review warning only for distinct outlets beyond a narrow passage.
    """
    bounds = np.array(seg.provenance["roi_voxel_bounds_kji"], dtype=int)
    shape = np.asarray(vol.data.shape)
    if audit_sinus_fov(LabelMap(seg.air_mask, vol.affine)).truncated:
        raise SinusFovError(_TRUNCATED_SINUS)
    while True:
        crop = tuple(slice(lo, hi) for lo, hi in bounds)
        connected = ndimage.binary_propagation(
            seg.air_mask[crop], mask=vol.data[crop] <= seg.air_threshold,
        )
        expand = False
        faces = []
        for axis in range(3):
            view = np.moveaxis(connected, axis, 0)
            lo, hi = bounds[axis]
            if view[0].any():
                if lo == 0:
                    faces.append((axis, 0))
                else:
                    bounds[axis, 0] = max(0, lo - (hi - lo))
                    expand = True
            if view[-1].any():
                if hi == shape[axis]:
                    faces.append((axis, -1))
                else:
                    bounds[axis, 1] = min(shape[axis], hi + (hi - lo))
                    expand = True
        if not expand:
            if not faces:
                return None
            seed_lps = seg.provenance.get("air_seed_lps")
            width = seg.provenance.get("max_outlet_width_mm")
            fraction = seg.provenance.get("min_chamber_core_fraction")
            if (seed_lps is not None and width is not None
                    and type(fraction) in (int, float) and 0 < fraction < 1):
                width = _validate_positive_float(width, "max_outlet_width_mm")
                _, _, spacing = _validate_volume(vol)
                ijk = np.floor(vol.lps_to_index(seed_lps)[0] + 0.5).astype(int)
                seed = tuple(ijk[::-1] - bounds[:, 0])
                if _separate_outlets(connected, seed, faces, spacing[::-1], width, fraction):
                    return f"{_AIR_WARNING} Ngưỡng cổ nối {width:g} mm, cần bác sĩ xác nhận."
            raise SinusFovError(_OPEN_AIR)


def simulate_sinus_lift(
    bone: LabelMap,
    sinus_cavity: Union[LabelMap, SinusSegmentationResult],
    vol: Volume,
    spec: SinusLiftPlanSpec,
    *,
    error_budget_mm: float,
    supersample: int = 5,
) -> SinusLiftResult:
    """Simulate a planned maxillary sinus floor elevation envelope above the bony floor.

    Measures Residual Bone Height strictly via ``ivn.sinus.residual_bone_height``
    through ``bone`` (never anchored to the air lumen boundary when thickened
    Schneiderian mucosa is present), tracks the local bony sinus floor surface
    ``w_floor(u, v)`` in ``CBCT_LPS``, enforces FOV and superior roof/ceiling
    bounds fail-closed, and evaluates volume and ``graft_mask`` exclusively via
    ROI-cropped ``ivn.geom.geometry.rasterize_occupancy`` and
    ``ivn.geom.geometry.planned_augmentation``.

    Pass the seeded segmentation to check air beyond the ROI. An independent
    LabelMap is checked on the six faces of its acquisition grid.
    """
    vol_shape, vol_affine, spacing = _validate_volume(vol)
    _validate_label_map(bone, vol_shape, vol_affine, "bone")
    seg = sinus_cavity if isinstance(sinus_cavity, SinusSegmentationResult) else None
    if seg is not None:
        sinus_cavity = LabelMap(seg.air_mask, seg.affine)
    sinus_arr = _validate_label_map(sinus_cavity, vol_shape, vol_affine, "sinus_cavity")
    (
        site_tuple,
        axis_unit_tuple,
        a_hat,
        elevation_height,
        lift_radius,
        approach,
        shape,
    ) = _validate_spec(spec)
    budget = _validate_non_negative_float(error_budget_mm, "error_budget_mm")
    ss = _validate_positive_int(supersample, "supersample")

    audit = None
    cap_assessable = True
    try:
        support = platform_support(
            bone, vol, site_tuple, roi_lps=seg.roi_lps if seg else None,
            air_threshold=seg.air_threshold if seg else None,
            bone_threshold=seg.bone_threshold if seg else None,
        )
        if isinstance(spec, RidgeLiftPlanSpec):
            if not isinstance(spec.ridge, RidgeProbe):
                raise SinusLiftError("RidgeLiftPlanSpec cần cấu hình RidgeProbe")
            origin = site_tuple
            if spec.ridge_site_lps is not None:
                origin = _validate_vec3(spec.ridge_site_lps, "spec.ridge_site_lps")
                delta = np.asarray(site_tuple) - origin
                if np.dot(delta, a_hat) < 0 or np.linalg.norm(np.cross(delta, a_hat)) > _BOUND_EPS_MM:
                    raise SinusLiftError("Điểm khảo sát phải nằm trên trục implant về phía thân răng.")
            audit = spec.ridge.audit(bone, vol, origin, axis_unit_tuple)
            cap_assessable = spec.ridge.can_assess_cap(spec.bone_threshold)
    except (GeometryError, GraftRegionError) as exc:
        raise SinusLiftError(str(exc)) from exc

    if seg is None and audit_sinus_fov(sinus_cavity).truncated:
        review = ridge_review_note(audit, cap_assessable=cap_assessable, support=support)
        raise SinusFovError(_TRUNCATED_SINUS, ridge_note=review)

    # Single source of truth for RBH: delegate strictly to ivn.sinus.residual_bone_height.
    try:
        rbh_res = residual_bone_height(
            bone,
            sinus_cavity,
            vol,
            site_lps=site_tuple,
            axis_lps=axis_unit_tuple,
            error_budget_mm=budget,
        )
    except (SinusError, GeometryError) as exc:
        raise SinusLiftError(str(exc)) from exc

    p0 = np.array(site_tuple, dtype=np.float64)
    crest_pt = np.array(rbh_res.crest_point_lps, dtype=np.float64)
    floor_pt = np.array(rbh_res.sinus_floor_point_lps, dtype=np.float64)
    w_crest_0 = float(np.dot(crest_pt - p0, a_hat))
    w_floor_0 = float(np.dot(floor_pt - p0, a_hat))

    depth = None
    if audit is not None:
        try:
            depth = spec.ridge.crest_depth_mm(audit, float(np.dot(p0 - origin, a_hat)), w_crest_0)
        except GraftRegionError as exc:
            review = ridge_review_note(audit, cap_assessable=cap_assessable, depth_mismatch=True,
                                       support=support)
            raise SinusLiftError(str(exc), ridge_note=review) from exc
    review = ridge_review_note(audit, cap_assessable=cap_assessable, crest_depth_mm=depth,
                               support=support)
    try:
        warning = require_connected_air_in_fov(vol, seg) if seg is not None else None
    except SinusFovError as exc:
        raise SinusFovError(str(exc), ridge_note=review) from exc
    if warning:
        review = f"{review}. {warning}"
    try:
        graft_mask, aug_info = _lift_geometry(
            bone, vol, sinus_arr, vol_affine, spacing, p0, a_hat,
            w_crest_0, w_floor_0, elevation_height, lift_radius, shape, ss,
        )
    except (SinusLiftError, GeometryError) as exc:
        error = SinusFovError if warning else SinusLiftError
        raise error(str(exc), ridge_note=review) from exc

    planned_volume_mm3 = float(aug_info["planned_volume_mm3"])
    planned_volume_cm3 = float(aug_info["planned_volume_cm3"])
    discretization_uncertainty_mm3 = float(aug_info["discretization_uncertainty_mm3"])
    lb_mm = (
        float(rbh_res.rbh_lower_bound_mm) if rbh_res.rbh_lower_bound_mm is not None else None
    )
    lb_after_budget_mm = (
        float(rbh_res.rbh_lower_bound_after_budget_mm)
        if rbh_res.rbh_lower_bound_after_budget_mm is not None
        else None
    )
    reason = rbh_res.provenance.get("rbh_unknown_reason")
    if warning or support is not PlatformSupport.BONE or (audit is not None and (audit.open_socket_suspected or not cap_assessable)):
        # Keep only the display estimate pending review of the cavity or crest.
        lb_mm = lb_after_budget_mm = None
        reason = f"{review}. {reason or 'Cần bác sĩ đo tay xác nhận RBH.'}"
    return SinusLiftResult(
        planned_volume_mm3=planned_volume_mm3,
        planned_volume_cm3=planned_volume_cm3,
        discretization_uncertainty_mm3=discretization_uncertainty_mm3,
        elevation_height_mm=elevation_height,
        residual_bone_height_mm=lb_mm,
        rbh_after_budget_mm=lb_after_budget_mm,
        error_budget_mm=float(rbh_res.error_budget_mm),
        approach=approach,
        graft_mask=graft_mask,
        not_a_biological_prediction=bool(aug_info["not_a_biological_prediction"]),
        note=f"{_DISCLAIMER_NOTE} {review}",
        frame="CBCT_LPS",
        residual_bone_height_display_mm=float(rbh_res.rbh_mm),
        rbh_lower_bound_mm=lb_mm,
        rbh_lower_bound_after_budget_mm=lb_after_budget_mm,
        sinus_floor_lower_bound_point_lps=rbh_res.sinus_floor_lower_bound_point_lps if lb_mm is not None else None,
        rbh_status="CERTIFIED" if lb_mm is not None else "UNKNOWN",
        rbh_unknown_reason=(
            None if lb_mm is not None else str(reason or "chưa chứng nhận (ô hỗn hợp), cần bác sĩ đo tay xác nhận")
        ),
    )


_TENTING_RBH_STATUSES = ("CERTIFIED", "ESTIMATED", "UNCERTIFIED", "UNAVAILABLE", "UNKNOWN")
_TENTING_ABS_FLOOR_MM = 1e-6
_TENTING_REL_FLOOR_FRAC = 1e-3


def _check_tenting_rbh(required: object, status: object) -> None:
    if (
        type(required) is not bool
        or type(status) is not str
        or status not in _TENTING_RBH_STATUSES
        or (required and status != "CERTIFIED")
    ):
        raise SinusLiftError("Missing or inconsistent RBH certification")


def _check_tenting_limits(du: float, dv: float, height: float, slope: float, aspect: float) -> None:
    if (
        any(type(x) is not float or not math.isfinite(x) or x <= 0.0 for x in (du, dv, height, slope, aspect))
        or slope >= 90.0
        or not math.isfinite(du * dv)
        or du * dv <= 0.0
    ):
        raise SinusLiftError("Invalid grid spacing or tenting limits")


def _discrete_lipschitz_cone_min_bounds(
    du: float,
    dv: float,
    peak: float,
    slope: float,
    n_lifted: int,
    area: float,
) -> Tuple[int, float, float]:
    """Universal discrete Lipschitz-cone lower bounds (n_min, area_min, vol_min) over ALL M x N grids (M, N >= 3).

    Places the peak H at corner (0, 0) where trapezoidal weights are pointwise minimized across every
    grid placement (corner/edge/interior), using octilinear grid step distance d_oct(a, b) bounded
    by max_slope_deg (G = tan(radians(slope))) across axis and diagonal differences.
    """
    cell_area = du * dv
    lift_thr = max(_TENTING_ABS_FLOOR_MM, _TENTING_REL_FLOOR_FRAC * peak)
    if slope >= 90.0:
        return 1, 0.25 * cell_area, peak * 0.25 * cell_area
    g = math.tan(math.radians(slope))
    if not math.isfinite(g):
        return 1, 0.25 * cell_area, peak * 0.25 * cell_area
    if g <= 0.0:
        return 9, 4.0 * cell_area, peak * area

    drop = peak - lift_thr
    if drop <= 0.0:
        return 1, 0.25 * cell_area, peak * 0.25 * cell_area

    diag = math.hypot(du, dv)
    a_cells = area / cell_area
    step_u = g * du
    step_v = g * dv
    cap_dim = 32

    def _reach(m_lim: int, step_d: float) -> int:
        if step_d <= 0.0 or drop >= float(m_lim) * step_d:
            return m_lim
        return min(m_lim, int(math.floor(drop / step_d)) + 1)

    def _eval_mn(m: int, n_cols: int) -> Tuple[int, float, float]:
        ru = _reach(m, step_u)
        rv = _reach(n_cols, step_v)
        ru_c = min(ru, cap_dim)
        rv_c = min(rv, cap_dim)
        clipped_u = ru_c < m
        clipped_v = rv_c < n_cols
        n_c = 0
        a_c = 0.0
        v_c = 0.0
        for a in range(ru_c):
            wu = 0.5 if (a == 0 or a == m - 1 or (clipped_u and a == ru_c - 1)) else 1.0
            for b in range(rv_c):
                wv = 0.5 if (b == 0 or b == n_cols - 1 or (clipped_v and b == rv_c - 1)) else 1.0
                k_d = a if a < b else b
                d_oct = k_d * diag + (a - k_d) * du + (b - k_d) * dv
                hl = peak - g * d_oct
                if hl > lift_thr:
                    w_ca = wu * wv * cell_area
                    n_c += 1
                    a_c += w_ca
                    v_c += hl * w_ca
        return n_c, a_c, v_c

    max_m = max(3, min(cap_dim, _reach(cap_dim + 1, step_u) + 1))
    max_n = max(3, min(cap_dim, _reach(cap_dim + 1, step_v) + 1))
    cand_mn: set = set()
    for m in range(3, max_m + 1):
        n_from_a = int(math.ceil(max(0.0, a_cells - 1e-9) / float(m - 1))) + 1
        n_from_n = (n_lifted + m - 1) // m
        cand_mn.add((m, max(3, n_from_a, n_from_n)))
    for nc in range(3, max_n + 1):
        m_from_a = int(math.ceil(max(0.0, a_cells - 1e-9) / float(nc - 1))) + 1
        m_from_n = (n_lifted + nc - 1) // nc
        cand_mn.add((max(3, m_from_a, m_from_n), nc))
    if a_cells > float((cap_dim - 1) * (cap_dim - 1)):
        cand_mn.add((cap_dim, cap_dim))

    best_n = 10**9
    best_a = math.inf
    best_v = math.inf
    for m, nc in cand_mn:
        n_c, a_c, v_c = _eval_mn(m, nc)
        if n_c < best_n:
            best_n = n_c
        if a_c < best_a:
            best_a = a_c
        if v_c < best_v:
            best_v = v_c
    return best_n, best_a, best_v


def _check_tenting_geometry_bounds(
    du: float,
    dv: float,
    peak: float,
    slope: float,
    n_lifted: int,
    area: float,
    volume: float,
) -> None:
    """Enforce exact discrete-geometry slope & volume lower bounds on SinusMembraneTentingQC."""
    if n_lifted <= 0:
        return
    cell_area = du * dv
    lift_thr = max(_TENTING_ABS_FLOOR_MM, _TENTING_REL_FLOOR_FRAC * peak)
    drop = peak - lift_thr
    if drop <= 0.0:
        return
    if n_lifted == 1:
        # Single lifted vertex: area must be an exact single-vertex trapezoidal dual weight
        # (0.25 corner, 0.5 edge, or 1.0 interior) and volume == peak * area exactly.
        if not any(
            math.isclose(area, w * cell_area, rel_tol=1e-12, abs_tol=1e-15)
            for w in (0.25, 0.5, 1.0)
        ):
            raise SinusLiftError("Inconsistent single-cell tenting footprint area")
        if not math.isclose(volume, peak * area, rel_tol=1e-12, abs_tol=1e-15):
            raise SinusLiftError("Inconsistent single-cell tenting volume")
        # Both u- and v-neighbors in a >=3x3 grid are unlifted (<= lift_thr), so the 2x2
        # cell-corner 2-D gradient is at least (peak - lift_thr) * hypot(1/du, 1/dv).
        min_grad = drop * math.hypot(1.0 / du, 1.0 / dv)
        min_slope = math.degrees(math.atan(min_grad))
        if not math.isfinite(min_slope) or slope < min_slope - 1e-9:
            raise SinusLiftError("Tenting slope violates single-point geometric gradient lower bound")
        return

    # General n_lifted >= 2 volume lower bound: at least one vertex attains peak, all others > lift_thr.
    w_peak_min = max(0.25, area / cell_area - float(n_lifted - 1))
    min_vol = peak * (w_peak_min * cell_area) + lift_thr * max(0.0, area - w_peak_min * cell_area)
    if not math.isfinite(min_vol) or volume < min_vol * (1.0 - 1e-9) - 1e-15:
        raise SinusLiftError("Tenting volume below geometric lower bound for peak and lifted footprint")

    # P2-1: Exact universal discrete Lipschitz-cone lower bound (n_min, area_min, vol_min)
    # for all n_lifted >= 2 across every possible M x N grid (M, N >= 3).
    cone_n, cone_area, cone_vol = _discrete_lipschitz_cone_min_bounds(du, dv, peak, slope, n_lifted, area)
    if (
        n_lifted < cone_n
        or not math.isfinite(cone_area)
        or area < cone_area * (1.0 - 1e-9) - 1e-12
        or not math.isfinite(cone_vol)
        or volume < cone_vol * (1.0 - 1e-9) - 1e-12
    ):
        raise SinusLiftError("Tenting footprint or volume violates discrete Lipschitz-cone lower bound")

    max_step = max(du, dv)
    diag_step = math.hypot(du, dv)
    if n_lifted < 9:
        if n_lifted == 2:
            denom = max_step
        elif n_lifted == 3:
            denom = diag_step
        elif n_lifted <= 5:
            denom = 2.0 * max_step
        elif n_lifted <= 7:
            denom = 3.0 * max_step
        else:
            denom = 2.0 * diag_step
        min_slope = math.degrees(math.atan(drop / denom))
        if not math.isfinite(min_slope) or slope < min_slope - 1e-9:
            raise SinusLiftError("Tenting slope violates small-footprint geometric gradient lower bound")
    else:
        grad_cap = math.tan(math.radians(slope)) if slope < 90.0 else math.inf
        max_drop_span = grad_cap * float((n_lifted // 3) + 1) * max_step
        if math.isfinite(max_drop_span) and max_drop_span < drop * (1.0 - 1e-9):
            min_full_vol = area * (peak - max_drop_span)
            if math.isfinite(min_full_vol) and volume < min_full_vol * (1.0 - 1e-6) - 1e-15:
                raise SinusLiftError("Tenting slope and volume violate geometric continuity lower bound")


def _tenting_failures(
    peak: float,
    slope: float,
    ratio: float,
    height_limit: float,
    slope_limit: float,
    ratio_limit: float,
) -> tuple[str, ...]:
    if not all(math.isfinite(x) for x in (peak, slope, ratio, height_limit, slope_limit, ratio_limit)):
        raise SinusLiftError("Non-finite tenting metric or limit")
    return tuple(
        code
        for value, limit, code in (
            (peak, height_limit, "excessive_lift_height"),
            (slope, slope_limit, "excessive_membrane_slope"),
            (ratio, ratio_limit, "excessive_tenting_aspect_ratio"),
        )
        if value > limit
    )


@dataclass(frozen=True)
class SinusMembraneTentingQC:
    """Geometry checks on a sampled lift field, without a biological risk prediction."""

    grid_spacing_u_mm: float
    grid_spacing_v_mm: float
    max_lift_height_mm: float
    max_membrane_slope_deg: float
    max_tenting_aspect_ratio: float
    require_certified_rbh: bool
    rbh_status: str
    peak_lift_mm: float
    max_slope_deg: float
    n_lifted_cells: int
    lifted_footprint_area_mm2: float
    effective_footprint_diameter_mm: float
    tenting_aspect_ratio: float
    lifted_volume_mm3: float
    lifted_volume_cc: float
    status: str
    failure_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        SinusMembraneTentingQC.validate(self)

    @property
    def overall_status(self) -> str:
        return self.status

    def validate(self) -> None:
        if type(self) is not SinusMembraneTentingQC:
            raise SinusLiftError("Invalid tenting QC fields")
        inst_dict = object.__getattribute__(self, "__dict__")
        if (
            type(inst_dict) is not dict
            or any(type(k) is not str for k in inst_dict)
            or set(inst_dict.keys()) != _SINUS_TENTING_FIELD_NAMES
        ):
            raise SinusLiftError("Invalid tenting QC fields")
        _check_tenting_rbh(self.require_certified_rbh, self.rbh_status)
        du, dv = self.grid_spacing_u_mm, self.grid_spacing_v_mm
        limits = self.max_lift_height_mm, self.max_membrane_slope_deg, self.max_tenting_aspect_ratio
        _check_tenting_limits(du, dv, *limits)
        peak, slope = self.peak_lift_mm, self.max_slope_deg
        area, diameter = self.lifted_footprint_area_mm2, self.effective_footprint_diameter_mm
        volume, cc = self.lifted_volume_mm3, self.lifted_volume_cc
        if (
            any(
                type(x) is not float or not math.isfinite(x) or x < 0.0
                for x in (peak, slope, area, diameter, self.tenting_aspect_ratio, volume, cc)
            )
            or slope > 90.0
            or type(self.n_lifted_cells) is not int
            or not 0 <= self.n_lifted_cells <= 2048 ** 2
        ):
            raise SinusLiftError("Invalid tenting measurements")
        cell_area = du * dv
        min_area = 0.25 * self.n_lifted_cells * cell_area
        max_area = self.n_lifted_cells * cell_area
        expected_diam = 2.0 * math.sqrt(area / math.pi)
        expected_ratio = (peak / expected_diam) if expected_diam > 0.0 else 0.0
        expected_cc = volume / 1000.0
        max_vol = peak * area * (1.0 + 1e-6)
        if (
            not all(math.isfinite(x) for x in (min_area, max_area, expected_diam, expected_ratio, expected_cc, max_vol))
            or (peak > _TENTING_ABS_FLOOR_MM) != (self.n_lifted_cells > 0)
            or (self.n_lifted_cells > 0) != (area > 0.0)
            or (self.n_lifted_cells > 0) != (volume > 0.0)
            or area < min_area * (1.0 - 1e-12)
            or area > max_area * (1.0 + 1e-12)
            or diameter != expected_diam
            or (area > 0.0 and diameter == 0.0)
            or self.tenting_aspect_ratio != expected_ratio
            or (peak == 0.0 and slope != 0.0)
            or (1 <= self.n_lifted_cells < 9 and slope <= 0.0)
            or volume > max_vol
            or (volume > 0.0 and cc == 0.0)
            or cc != expected_cc
        ):
            raise SinusLiftError("Inconsistent tenting geometry")
        _check_tenting_geometry_bounds(du, dv, peak, slope, self.n_lifted_cells, area, volume)
        reasons = _tenting_failures(peak, slope, self.tenting_aspect_ratio, *limits)
        if (
            type(self.failure_reasons) is not tuple
            or any(type(code) is not str for code in self.failure_reasons)
            or self.failure_reasons != reasons
            or type(self.status) is not str
            or self.status != ("FAIL" if reasons else "PASS")
        ):
            raise SinusLiftError("Inconsistent tenting outcome")


_SINUS_TENTING_FIELD_NAMES = frozenset(SinusMembraneTentingQC.__dataclass_fields__.keys())


def _tenting_grid(source: object, rbh_status: str) -> np.ndarray:
    from ivn.graft_region import _augmentation_table

    lift_result: Optional[SinusLiftResult] = None
    if isinstance(source, SinusLiftResult):
        # Legacy results carry only a 3-D graft mask. Its voxel K direction
        # need not coincide with the implant axis. Never project it implicitly.
        if type(source) is not SinusLiftResult:
            raise SinusLiftError("Subclasses of SinusLiftResult are not permitted")
        if type(source.frame) is not str or source.frame != "CBCT_LPS":
            raise SinusLiftError("SinusLiftResult must be in CBCT_LPS frame")
        if type(source.not_a_biological_prediction) is not bool or source.not_a_biological_prediction is not True:
            raise SinusLiftError("SinusLiftResult must carry not_a_biological_prediction=True")
        if type(source.rbh_status) is not str or source.rbh_status != rbh_status:
            raise SinusLiftError("Lift result and requested RBH status disagree")
        budget = source.error_budget_mm
        elev_h = source.elevation_height_mm
        p_vol_mm3 = source.planned_volume_mm3
        p_vol_cm3 = source.planned_volume_cm3
        unc_mm3 = source.discretization_uncertainty_mm3
        if (
            any(type(x) is not float or not math.isfinite(x) or x < 0.0 for x in (budget, elev_h, p_vol_mm3, p_vol_cm3, unc_mm3))
            or not math.isclose(p_vol_cm3, p_vol_mm3 / 1000.0, rel_tol=1e-9, abs_tol=1e-12)
            or (elev_h == 0.0) != (p_vol_mm3 == 0.0)
            or (p_vol_mm3 == 0.0 and unc_mm3 != 0.0)
            or (p_vol_mm3 > 0.0 and Fraction(unc_mm3) > Fraction(1, 10) * Fraction(p_vol_mm3))
        ):
            raise SinusLiftError("SinusLiftResult carries invalid budget, elevation, uncertainty, or planned volume fields")
        disp_rbh = source.residual_bone_height_display_mm
        if disp_rbh is not None and (type(disp_rbh) is not float or not math.isfinite(disp_rbh) or disp_rbh < 0.0):
            raise SinusLiftError("SinusLiftResult residual_bone_height_display_mm must be None or finite non-negative float")
        if rbh_status == "CERTIFIED":
            rbh_val = source.residual_bone_height_mm
            lb_val = source.rbh_lower_bound_mm
            rbh_after = source.rbh_after_budget_mm
            lb_after = source.rbh_lower_bound_after_budget_mm
            if (
                type(rbh_val) is not float
                or type(lb_val) is not float
                or type(rbh_after) is not float
                or type(lb_after) is not float
                or not all(math.isfinite(x) for x in (rbh_val, lb_val, rbh_after, lb_after))
                or rbh_val < 0.0
                or lb_val < 0.0
                or not math.isclose(lb_val, rbh_val, rel_tol=1e-12, abs_tol=1e-12)
            ):
                raise SinusLiftError(
                    "Certified SinusLiftResult requires finite non-negative RBH lower bound and finite post-budget RBH"
                )
            f_rbh, f_lb, f_bud = Fraction(rbh_val), Fraction(lb_val), Fraction(budget)
            f_tol = max(Fraction(1, 10**12) * max(abs(f_rbh), abs(f_bud), Fraction(1)), Fraction(1, 10**12))
            if (
                abs(Fraction(rbh_after) - (f_rbh - f_bud)) > f_tol
                or abs(Fraction(lb_after) - (f_lb - f_bud)) > f_tol
            ):
                raise SinusLiftError(
                    "Certified SinusLiftResult post-budget RBH fields violate rbh - error_budget_mm"
                )
        else:
            for opt_rbh in (source.residual_bone_height_mm, source.rbh_lower_bound_mm):
                if opt_rbh is not None and (type(opt_rbh) is not float or not math.isfinite(opt_rbh) or opt_rbh < 0.0):
                    raise SinusLiftError("SinusLiftResult RBH field must be None or finite non-negative float")
            for opt_after in (source.rbh_after_budget_mm, source.rbh_lower_bound_after_budget_mm):
                if opt_after is not None and (type(opt_after) is not float or not math.isfinite(opt_after)):
                    raise SinusLiftError("SinusLiftResult post-budget RBH field must be None or finite float")

        attached_grids = [
            (name, getattr(source, name, None))
            for name in ("lift_heights_mm", "lift_height_grid_mm", "height_grid_mm")
            if getattr(source, name, None) is not None
        ]
        if not attached_grids:
            raise SinusLiftError("An explicit 2-D lift height grid is required")
        if len(attached_grids) > 1:
            raise SinusLiftError("Multiple conflicting lift height grid attributes are attached to SinusLiftResult")
        lift_result = source
        source = attached_grids[0][1]
    h = _augmentation_table(source, grid=True)
    if np.any(h < 0.0):
        raise SinusLiftError("Lift heights must be nonnegative")
    if lift_result is not None:
        peak_grid = float(h.max())
        f_peak = Fraction(peak_grid)
        f_elev = Fraction(lift_result.elevation_height_mm)
        f_tol_h = max(Fraction(1, 1_000_000), Fraction(1, 1_000_000) * f_elev)
        if abs(f_peak - f_elev) > f_tol_h:
            raise SinusLiftError(
                "Lift height grid max elevation materially contradicts declared elevation_height_mm"
            )
    return h


def _max_tenting_slope(h: np.ndarray, du: float, dv: float) -> float:
    # Central gradient magnitude catches smooth oblique ramps; all 4 D4-symmetric
    # one-sided 2x2 cell-corner 2D gradients capture 45-deg steps, 1-cell ridges,
    # checkerboards, and spikes without sqrt(2) underestimation; 1D edges/diagonals
    # remain included as a conservative floor.
    gu = (h[2:, 1:-1] - h[:-2, 1:-1]) / (2.0 * du)
    gv = (h[1:-1, 2:] - h[1:-1, :-2]) / (2.0 * dv)
    grad = float(np.hypot(gu, gv).max())
    del gu, gv

    du_bot = (h[1:, :-1] - h[:-1, :-1]) / du
    du_top = (h[1:, 1:] - h[:-1, 1:]) / du
    dv_left = (h[:-1, 1:] - h[:-1, :-1]) / dv
    dv_right = (h[1:, 1:] - h[1:, :-1]) / dv
    for du_side, dv_side in (
        (du_bot, dv_left),
        (du_bot, dv_right),
        (du_top, dv_left),
        (du_top, dv_right),
    ):
        grad = max(grad, float(np.hypot(du_side, dv_side).max()))
    del du_bot, du_top, dv_left, dv_right

    diagonal = math.hypot(du, dv)
    for left, right, step in (
        (h[1:], h[:-1], du),
        (h[:, 1:], h[:, :-1], dv),
        (h[1:, 1:], h[:-1, :-1], diagonal),
        (h[1:, :-1], h[:-1, 1:], diagonal),
    ):
        grad = max(grad, float(np.max(np.abs(left - right))) / step)
    if not math.isfinite(grad):
        raise SinusLiftError("Membrane gradient outside numeric range")
    return math.degrees(math.atan(grad))


def evaluate_sinus_membrane_tenting_qc(
    lift_heights_mm,
    *,
    grid_spacing_u_mm: float,
    grid_spacing_v_mm: float,
    max_lift_height_mm: float,
    max_membrane_slope_deg: float,
    max_tenting_aspect_ratio: float,
    require_certified_rbh: bool = True,
    rbh_status: str | None = None,
) -> SinusMembraneTentingQC:
    """Check a (u, v) height array or a lift result carrying an explicit height grid."""
    from ivn.graft_region import _aug_strict_float

    if isinstance(lift_heights_mm, SinusLiftResult):
        if type(lift_heights_mm) is not SinusLiftResult:
            raise SinusLiftError("Subclasses of SinusLiftResult are not permitted")
        if rbh_status is None:
            if type(lift_heights_mm.rbh_status) is not str:
                raise SinusLiftError("Missing or inconsistent RBH certification")
            rbh_status = lift_heights_mm.rbh_status
    if require_certified_rbh is False and rbh_status is None:
        rbh_status = "UNAVAILABLE"
    _check_tenting_rbh(require_certified_rbh, rbh_status)
    params = (
        grid_spacing_u_mm,
        grid_spacing_v_mm,
        max_lift_height_mm,
        max_membrane_slope_deg,
        max_tenting_aspect_ratio,
    )
    try:
        du, dv, height_limit, slope_limit, aspect_limit = (_aug_strict_float(x) for x in params)
        _check_tenting_limits(du, dv, height_limit, slope_limit, aspect_limit)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            h = _tenting_grid(lift_heights_mm, rbh_status)
            peak = float(h.max())
            slope = _max_tenting_slope(h, du, dv)
            # Relative noise-floor cutoff + trapezoidal dual-cell vertex weights
            # (0.25 corners, 0.5 edges, 1.0 interior) matching exact domain area.
            lift_thr = max(_TENTING_ABS_FLOOR_MM, _TENTING_REL_FLOOR_FRAC * peak)
            lifted = h > lift_thr
            n = int(np.count_nonzero(lifted))
            w_trap = np.ones(h.shape, dtype=np.float64)
            w_trap[[0, -1], :] *= 0.5
            w_trap[:, [0, -1]] *= 0.5
            cell_area = du * dv
            area = math.fsum(w_trap[lifted].ravel()) * cell_area if n > 0 else 0.0
            diameter = 2.0 * math.sqrt(area / math.pi)
            aspect = peak / diameter if diameter > 0.0 else 0.0
            volume = math.fsum((h[lifted] * w_trap[lifted]).ravel()) * cell_area if n > 0 else 0.0
            volume_cc = volume / 1000.0
            if not all(math.isfinite(x) for x in (peak, slope, area, diameter, aspect, volume, volume_cc)):
                raise SinusLiftError("Tenting metrics overflowed float64")
            if isinstance(lift_heights_mm, SinusLiftResult):
                if (Fraction(peak) <= Fraction(height_limit)) != (
                    Fraction(lift_heights_mm.elevation_height_mm) <= Fraction(height_limit)
                ):
                    raise SinusLiftError(
                        "Lift height grid max elevation contradicts declared elevation_height_mm at max_lift_height_mm boundary"
                    )
                f_vol = Fraction(volume)
                f_pvol = Fraction(lift_heights_mm.planned_volume_mm3)
                f_unc = Fraction(lift_heights_mm.discretization_uncertainty_mm3)
                f_tol_v = f_unc + max(Fraction(1, 1_000_000), Fraction(1, 1_000_000_000) * f_pvol)
                if abs(f_vol - f_pvol) > f_tol_v:
                    raise SinusLiftError(
                        "Lift height grid integrated volume materially contradicts declared planned_volume_mm3"
                    )
    except SinusLiftError:
        raise
    except (ArithmeticError, TypeError, ValueError, AttributeError, IndexError):
        raise SinusLiftError("Invalid lift grid or numeric range") from None
    reasons = _tenting_failures(peak, slope, aspect, height_limit, slope_limit, aspect_limit)
    result = SinusMembraneTentingQC(
        grid_spacing_u_mm=du,
        grid_spacing_v_mm=dv,
        max_lift_height_mm=height_limit,
        max_membrane_slope_deg=slope_limit,
        max_tenting_aspect_ratio=aspect_limit,
        require_certified_rbh=require_certified_rbh,
        rbh_status=rbh_status,
        peak_lift_mm=peak,
        max_slope_deg=slope,
        n_lifted_cells=n,
        lifted_footprint_area_mm2=area,
        effective_footprint_diameter_mm=diameter,
        tenting_aspect_ratio=aspect,
        lifted_volume_mm3=volume,
        lifted_volume_cc=volume_cc,
        status="FAIL" if reasons else "PASS",
        failure_reasons=reasons,
    )
    SinusMembraneTentingQC.validate(result)
    return result
