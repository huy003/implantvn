"""F11 — Maxillary sinus floor elevation (crestal/internal vs lateral window) simulation.

CURRENT STATUS: STUB ONLY for WP A6-01 (contract author role).
Implementation belongs to WP A6-01b after Neon cross-check and Technical Lead review
of this contract and ``tests/contracts/test_wp11b_sinus_lift.py``.

Core geometric and clinical-safety invariants:
1. **Coordinate frame:** All coordinates, vectors, masks, and results are strictly
   in ``CBCT_LPS`` (mm). Never flip coordinate signs here (LPS <-> RAS belongs
   exclusively in ``ivn.frames``).
2. **Bony sinus floor anchor (NOT air lumen boundary):**
   - ``residual_bone_height_mm`` MUST be measured via
     ``ivn.sinus.residual_bone_height`` strictly through the ``bone`` mask
     (crestal bone surface to bony sinus floor cortical surface), NEVER to the
     air boundary when thickened Schneiderian mucosa is present.
   - The planned graft envelope is constructed strictly ABOVE the local bony
     sinus floor along ``axis_lps`` (excluding existing ``bone`` via
     ``ivn.geom.geometry.rasterize_occupancy`` and
     ``ivn.geom.geometry.planned_augmentation``) — NEVER starting at the air
     boundary and NEVER intersecting ``graft_mask`` with an air-only
     ``sinus_cavity`` mask when thickened Schneiderian mucosa is present!
     Clinically, sinus floor elevation lifts the Schneiderian mucosa together
     with the sinus floor, placing graft directly above the bony floor.
3. **Analytic graft envelope profiles and exact closed-form volumes:**
   Let ``a_hat = axis_lps / ||axis_lps||`` be the unit vector pointing
   superiorly into the sinus from ``p0 = site_lps``. For any point ``p`` in
   ``CBCT_LPS`` (mm), let ``w(p) = (p - p0) . a_hat`` be the signed axial
   coordinate and ``r(p) = ||(p - p0) - w(p) * a_hat||`` be the radial distance
   orthogonal to ``a_hat``. Let ``w_floor(u, v)`` denote the local bony sinus
   floor surface coordinate along ``a_hat`` at lateral offset ``(u, v)``
   (e.g. on ``ivn.geom.phantom_sinus`` with ``a_hat = (0, 0, 1)``,
   ``z_floor(x, y) = 10 + 0.05*x^2 + 0.02*y^2``).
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
5. **Non-biological disclaimer:** ``not_a_biological_prediction`` MUST be
   ``True``; ``note`` must clearly state that the volume is a planned geometric
   elevation envelope rather than graft material quantity or biological bone
   regeneration prediction.
6. **Memory & grid safety:** All masks MUST be validated ``LabelMap`` instances
   matching ``vol.data.shape`` and ``vol.affine`` (reject bare ``np.ndarray``,
   mismatched/shifted/flipped affines, wrong dtype/shape, or empty masks with
   ``SinusLiftError``). Volume rasterization and Boolean subtraction MUST run
   strictly on ROI-cropped blocks via ``rasterize_occupancy`` and
   ``planned_augmentation`` with NO full-volume float allocation, returning a
   ROI-cropped ``CroppedMask`` (or ``LabelMap``) carrying the validated affine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import CroppedMask
from ivn.geom.grid import LabelMap


class SinusLiftError(Exception):
    """Raised fail-closed when sinus lift inputs, grid/affine, or bounds fail validation."""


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
class SinusLiftResult:
    """Result of planned maxillary sinus floor elevation geometry simulation in ``CBCT_LPS``.

    Attributes:
        planned_volume_mm3: Planned geometric elevation volume above existing
            ``bone`` (mm^3), computed via ROI-cropped occupancy & Boolean difference.
        planned_volume_cm3: Planned geometric elevation volume in cm^3
            (``planned_volume_mm3 / 1000.0``).
        discretization_uncertainty_mm3: Voxel surface discretization uncertainty (mm^3).
        elevation_height_mm: Planned vertical lift height ``spec.elevation_height_mm`` (mm).
        residual_bone_height_mm: Measured Residual Bone Height (mm) along
            ``spec.axis_lps`` via ``ivn.sinus.residual_bone_height`` strictly
            through ``bone`` (NOT air boundary).
        rbh_after_budget_mm: Conservative residual bone height
            ``residual_bone_height_mm - error_budget_mm`` (mm; may be negative
            when ``residual_bone_height_mm < error_budget_mm``).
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
    residual_bone_height_mm: float
    rbh_after_budget_mm: float
    error_budget_mm: float
    approach: str
    graft_mask: Union[CroppedMask, LabelMap]
    not_a_biological_prediction: bool
    note: str
    frame: str = "CBCT_LPS"


def simulate_sinus_lift(
    bone: LabelMap,
    sinus_cavity: LabelMap,
    vol: Volume,
    spec: SinusLiftPlanSpec,
    *,
    error_budget_mm: float,
    supersample: int = 5,
) -> SinusLiftResult:
    """Simulate a planned maxillary sinus floor elevation envelope above the bony floor.

    Contract for WP A6-01b:
    - Validate ``vol`` (3D numeric ``Volume`` with valid right-handed ``affine``)
      and validate ``bone`` and ``sinus_cavity`` strictly as non-empty boolean
      ``LabelMap`` instances matching ``vol.data.shape`` and ``vol.affine``
      (reject bare ``np.ndarray``, mismatched/shifted/flipped affines, wrong
      dtype/shape, or empty masks with ``SinusLiftError``).
    - Note on ``sinus_cavity``: callers (e.g. ``ivn.sinus.segment_sinus_roi``)
      may pass an air-only lumen mask ``air_mask`` shifted superiorly by
      thickened Schneiderian mucosa, OR a total cavity mask. Use ``sinus_cavity``
      solely for ``residual_bone_height`` verification and superior sinus roof /
      ceiling bounds checking; WP A6-01b MUST NOT intersect ``graft_mask`` with
      ``sinus_cavity`` when thickened mucosa is present.
    - Validate ``spec`` (fail closed with ``SinusLiftError`` on ``frame != "CBCT_LPS"``,
      invalid/non-finite/bool ``elevation_height_mm <= 0`` or ``lift_radius_mm <= 0``,
      invalid ``approach`` not in ``{"crestal", "lateral"}``, invalid ``shape`` not
      in ``{"dome", "cylinder"}``, non-finite ``site_lps``, or non-unit/non-finite
      ``axis_lps``), as well as ``error_budget_mm`` (finite non-bool ``>= 0``) and
      ``supersample`` (int non-bool ``>= 1``).
    - Measure ``residual_bone_height_mm`` and ``rbh_after_budget_mm`` via
      ``ivn.sinus.residual_bone_height`` on ``bone`` and ``sinus_cavity``
      (wrapping ``SinusError`` into ``SinusLiftError``), failing closed when
      ``site_lps`` is outside FOV, off-anatomy, or ``axis_lps`` does not enter
      sinus after subantral bone.
    - Fail closed with ``SinusLiftError`` if the planned lift envelope exceeds
      the volume FOV or exceeds/intersects superior sinus roof bone above the
      cavity.
    - Construct the lift envelope strictly ABOVE the local bony sinus floor
      surface (``w_floor(u, v) < w <= w_floor(u, v) + h(r)`` for ``r <= R``,
      where ``h(r) = H`` for ``"cylinder"`` -> analytic volume ``pi * R^2 * H``,
      and ``h(r) = H * (1 - r^2 / R^2)`` for ``"dome"`` -> analytic volume
      ``0.5 * pi * R^2 * H``), NEVER anchored to the air lumen boundary when
      thickened mucosa is present.
    - Evaluate volume and ``graft_mask`` exclusively via ROI-cropped
      ``ivn.geom.geometry.rasterize_occupancy(..., supersample=supersample)`` and
      ``ivn.geom.geometry.planned_augmentation(..., current_bone=bone, vol=vol)``
      with NO full-volume float array allocation, ensuring zero overlap with
      existing ``bone`` and ``not_a_biological_prediction=True``.
    """
    raise NotImplementedError("WP A6-01b (ivn/sinus_lift.py) not implemented yet")
