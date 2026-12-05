"""Decision Engine adapter contract: measure ImplantPlan -> ivn.decision.Candidate.

CURRENT STATUS: STUB ONLY for WP A7-03 / I019 (contract architect role).
Implementation belongs to WP A7-03b after cross-review (I019R) and Lead contract approval.

Core architectural and clinical-safety invariants:
1. **Single-Source-of-Truth (`A5-04_FIX`, `WP09_planner_SPEC.md`):**
   ``build_candidate`` MUST delegate all measurements directly to the canonical
   ImplantVN functions — NEVER reimplementing EDT, surface point sampling,
   ridge width/deficit, augmentation volume, RBH, angle deviation, or cost
   rounding locally:
   - Risk structure clearance & collision (``mandibular_canal``,
     ``maxillary_sinus``, ``adjacent_roots``):
     ``ivn.geom.geometry.clearance_to_structure(..., error_budget_mm=config.error_budget_mm, structure_name=...)``
     which detects both surface intersections and structures enclosed inside
     the implant envelope (``interior_overlap``).
   - Ridge width & width deficit (``bone``):
     ``ivn.geom.geometry.width_profile(bone, volume, imp, config.bl_dir_lps, config.depths_mm)``
     and ``ivn.geom.geometry.width_deficit(profile, plan.diameter_mm, config.min_wall_mm)``.
   - Planned bone augmentation (``target_bone``, ``bone``, optional ``graft_roi``):
     ``ivn.geom.geometry.planned_augmentation(target_bone, bone, volume, roi=graft_roi)``.
   - Maxillary sinus Residual Bone Height (R16):
     ``ivn.sinus.residual_bone_height(bone, maxillary_sinus, volume, site_lps=plan.platform_lps, axis_lps=plan.axis_lps, error_budget_mm=config.error_budget_mm)``,
     measuring strictly through ``bone`` mask from crestal surface to bony
     sinus floor (NEVER to the air lumen across thickened mucosa).
   - Prosthetic deviation:
     ``ivn.knowledge.corrections.angle_deg(plan.axis_lps, ideal_axis_lps)`` and
     ``math.dist(plan.platform_lps, ideal_entry_lps)``.
   - Cost estimation:
     ``ivn.cost.load_price_catalog`` + a pure non-approved cost breakdown helper
     in ``ivn.cost`` (NEVER fake ``approved=True`` to bypass ``ivn.cost.price_option``,
     and NEVER duplicate ``Decimal`` ``0.5 cm^3`` ``ROUND_CEILING`` logic here).

2. **Coordinate frame (`CBCT_LPS` mm):**
   All points, axes, and ``bl_dir_lps`` are strictly in ``CBCT_LPS`` (mm).
   NEVER negate or flip coordinates inline (``* -1``); LPS <-> RAS conversions
   belong exclusively in ``ivn.frames``.

3. **Zero default clinical thresholds (`THAM_SO_MO`):**
   ``AdapterMeasurementConfig`` requires all measurement thresholds and
   sampling inputs explicitly (``error_budget_mm``, ``min_wall_mm``,
   ``bl_dir_lps``, ``depths_mm``) with NO hardcoded clinical defaults.

4. **Fail-closed semantics (`None` vs ``AdapterError``):**
   - Missing optional mask, empty mask, out-of-FOV implant, mismatched
     ``LabelMap`` affine (e.g., half-voxel shift or flipped axes), bare
     ``numpy.ndarray`` without affine, axis outside bone (``axis_in_bone=False``),
     width ray hitting boundary, unmeasurable RBH, missing ``ideal_axis_lps`` /
     ``ideal_entry_lps``, missing ``target_bone`` when ``graft_type != "none"``,
     or missing ``cost_inputs`` / missing catalog item key MUST yield ``None``
     for the affected metric(s) — NEVER ``0.0``, ``-1``, or ``"safe"`` — so
     ``ivn.decision.decide(...)`` rejects the candidate fail-closed.
   - Structural invalid inputs (empty/invalid ``candidate_id``, invalid
     ``plan`` / ``volume`` / ``masks`` / ``config``, empty or unknown
     ``metric_names``, negative ``error_budget_mm``, non-positive
     ``min_wall_mm``, zero/non-finite ``bl_dir_lps``, invalid ``depths_mm``,
     or invalid ``site_fdi``) MUST raise ``AdapterError``. Expired or malformed
     ``price_catalog`` in ``cost_inputs`` raises ``ivn.cost.CostError`` (or
     ``AdapterError``).
   - Collision or interior structure overlap MUST report
     ``clearance_<structure>_mm == 0.0``, ``collision_<structure> is True``,
     and ``clearance_<structure>_effective_mm = round(-config.error_budget_mm, 3)``
     (strictly ``< 0`` when ``error_budget_mm > 0``), NEVER ``"safe"``.

5. **Python 3.9+ & cross-platform compatibility:**
   Uses ``from __future__ import annotations`` and standard frozen dataclasses
   without ``slots=True`` or ``kw_only=True``.
"""
from __future__ import annotations

from dataclasses import dataclass

from ivn.decision.model import Candidate, ImplantPlan
from ivn.geom.dicom_io import Volume

CANONICAL_METRIC_NAMES: frozenset[str] = frozenset({
    "clearance_canal_mm",
    "clearance_canal_effective_mm",
    "collision_canal",
    "clearance_sinus_mm",
    "clearance_sinus_effective_mm",
    "collision_sinus",
    "clearance_root_mm",
    "clearance_root_effective_mm",
    "collision_root",
    "residual_bone_height_mm",
    "residual_bone_height_effective_mm",
    "min_ridge_width_mm",
    "max_width_deficit_mm",
    "planned_graft_volume_mm3",
    "sinus_lift_mm",
    "prosthetic_angle_deg",
    "platform_offset_mm",
    "intervention_level",
    "estimated_cost_vnd",
    "cost_has_uncertain_components",
    "in_catalog",
    "discretization_uncertainty_mm",
})


class AdapterError(Exception):
    """Raised fail-closed when structural adapter inputs or configuration are invalid."""


@dataclass(frozen=True)
class AdapterMeasurementConfig:
    """Mandatory measurement parameters for ``build_candidate`` (NO clinical defaults).

    All fields are required (``THAM_SO_MO``) and must be supplied explicitly by
    the caller / clinician-approved configuration:

    Attributes:
        error_budget_mm: Mandatory non-negative safety/error budget in mm
            (``>= 0.0``, finite, non-bool), passed to
            ``ivn.geom.geometry.clearance_to_structure`` and
            ``ivn.sinus.residual_bone_height``.
        min_wall_mm: Mandatory minimum required bone wall thickness around the
            implant in mm (``> 0.0``, finite, non-bool), passed to
            ``ivn.geom.geometry.width_deficit``.
        bl_dir_lps: Mandatory buccolingual direction vector ``(dx, dy, dz)`` in
            ``CBCT_LPS`` (mm), orthogonal projection onto plane perpendicular to
            ``plan.axis_lps`` must be non-zero, passed to
            ``ivn.geom.geometry.width_profile``.
        depths_mm: Mandatory non-empty sequence of non-negative sampling depths
            (mm) along ``plan.axis_lps`` from platform ``[0, plan.length_mm]``,
            passed to ``ivn.geom.geometry.width_profile``.
    """

    error_budget_mm: float
    min_wall_mm: float
    bl_dir_lps: tuple[float, float, float]
    depths_mm: tuple[float, ...]


def build_candidate(
    candidate_id: str,
    plan: ImplantPlan,
    volume: Volume,
    masks: dict,
    *,
    metric_names: tuple[str, ...],
    config: AdapterMeasurementConfig,
    cost_inputs: dict | None = None,
    ideal_axis_lps: tuple[float, float, float] | None = None,
    ideal_entry_lps: tuple[float, float, float] | None = None,
    site_fdi: int | None = None,
) -> Candidate:
    """Measure canonical anatomical, prosthetic, and cost metrics for one ``ImplantPlan``.

    Contract for WP A7-03b:
    - **Canonical mask dict keys (``masks``):**
      - ``"bone"``: ``ivn.geom.grid.LabelMap`` (bool ``[k, j, i]`` matching ``volume``).
      - ``"mandibular_canal"``: optional ``LabelMap`` for canal clearance/collision.
      - ``"maxillary_sinus"``: optional ``LabelMap`` for sinus clearance/collision and RBH.
      - ``"adjacent_roots"``: optional ``LabelMap`` for root clearance/collision.
      - ``"target_bone"``: optional ``LabelMap`` or ``ivn.geom.geometry.CroppedOccupancy``
        for clinician-indicated graft scenarios (``plan.graft_type != "none"``).
      - ``"graft_roi"``: optional ``LabelMap`` restricting ``planned_augmentation``.
      Bare ``numpy.ndarray`` values without an affine MUST NOT be trusted: any
      mask that is not a ``LabelMap`` (or ``CroppedOccupancy`` for ``"target_bone"``),
      or fails affine/shape matching against ``volume``, MUST yield ``None`` for
      its dependent metrics (never ``0.0``).

    - **Canonical metric computation (exact delegation, no reimplementation):**
      - ``clearance_<name>_mm``, ``clearance_<name>_effective_mm``,
        ``collision_<name>`` (for ``canal`` -> ``"mandibular_canal"``,
        ``sinus`` -> ``"maxillary_sinus"``, ``root`` -> ``"adjacent_roots"``):
        Construct ``ivn.geom.geometry.Implant(entry_lps=plan.platform_lps, apex_lps=plan.apex_lps, diameter_mm=plan.diameter_mm, catalog_ref=plan.catalog_ref)``
        and call ``ivn.geom.geometry.clearance_to_structure(imp, mask, volume, error_budget_mm=config.error_budget_mm, structure_name=...)``.
        Catch ``GeometryError`` (empty mask, out-of-FOV, affine mismatch, bare ndarray)
        -> set all three metrics for that structure to ``None``.
        When collision (or ``interior_overlap``) occurs, ``value_mm == 0.0``,
        ``collision is True``, and ``clearance_<name>_effective_mm == value_after_budget_mm < 0``
        (when ``error_budget_mm > 0``).
      - ``min_ridge_width_mm``, ``max_width_deficit_mm``:
        Call ``ivn.geom.geometry.width_profile(bone_mask, volume, imp, config.bl_dir_lps, config.depths_mm)``
        and ``ivn.geom.geometry.width_deficit(profile, plan.diameter_mm, config.min_wall_mm)``.
        If ``bone`` is missing/empty/invalid or ``GeometryError`` occurs or ANY
        sampled depth has ``axis_in_bone is False`` or ``width_mm is None`` ->
        both metrics MUST be ``None``. Otherwise take ``min(width_mm)`` and
        ``max(deficit_mm)`` across ``depths_mm``.
        Note: wall-specific metrics (``buccal_wall_mm``, ``lingual_wall_mm``,
        ``min_bone_wall_mm``) are reserved for WP A4-03 in ``ivn.geom.geometry``
        and MUST NOT be reimplemented locally in this module.
      - ``residual_bone_height_mm``, ``residual_bone_height_effective_mm``:
        Validate both ``bone`` and ``maxillary_sinus`` are ``LabelMap`` instances
        on ``volume``'s grid, then call
        ``ivn.sinus.residual_bone_height(bone_mask, sinus_mask, volume, site_lps=plan.platform_lps, axis_lps=plan.axis_lps, error_budget_mm=config.error_budget_mm)``.
        Catch ``SinusError`` / ``GeometryError`` -> set both to ``None``.
      - ``planned_graft_volume_mm3``:
        Requires valid non-empty ``"bone"`` ``LabelMap`` matching ``volume``.
        If ``plan.graft_type == "none"`` -> ``0.0`` (keeping ``Candidate.plan.graft_volume_mm3 is None``).
        If ``plan.graft_type != "none"`` -> require ``"target_bone"`` (``LabelMap`` or
        ``CroppedOccupancy``) and call ``ivn.geom.geometry.planned_augmentation(target_bone, bone_mask, volume, roi=graft_roi)``,
        setting both ``metrics["planned_graft_volume_mm3"]`` and returned
        ``Candidate.plan.graft_volume_mm3`` to ``aug_info["planned_volume_mm3"]``
        (or ``None`` if ``target_bone`` is missing or raises ``GeometryError``).
      - ``sinus_lift_mm``:
        ``0.0`` when ``plan.graft_type`` is ``"none"`` or ``"gbr"``; when
        ``plan.graft_type`` is ``"sinus_lift_crestal"`` or ``"sinus_lift_lateral"``,
        compute ``max(0.0, float(plan.length_mm) - rbh_mm)`` when
        ``residual_bone_height_mm`` is measurable, else ``None``.
      - ``prosthetic_angle_deg``:
        ``ivn.knowledge.corrections.angle_deg(plan.axis_lps, ideal_axis_lps)``
        when ``ideal_axis_lps`` is provided, else ``None``.
      - ``platform_offset_mm``:
        ``math.dist(plan.platform_lps, ideal_entry_lps)`` when ``ideal_entry_lps``
        is provided, else ``None``.
      - ``intervention_level``:
        Deterministic mapping ``{"none": 0, "gbr": 1, "sinus_lift_crestal": 1, "sinus_lift_lateral": 2}``
        (``None`` for unrecognized graft types).
      - ``estimated_cost_vnd``, ``cost_has_uncertain_components``:
        When ``cost_inputs`` is ``None`` -> both ``None``. Otherwise validate catalog
        with ``ivn.cost.load_price_catalog`` (propagating ``CostError`` on expired
        or malformed catalog), assemble component items (``base_items``, optional
        ``items_by_catalog_ref[plan.catalog_ref]``, optional
        ``graft_items_by_type[plan.graft_type]``), pass ``graft_volume_cm3 = None``
        when ``graft_type == "none"`` or ``planned_graft_volume_mm3 == 0.0`` else
        ``planned_graft_volume_mm3 / 1000.0`` (if ``planned_graft_volume_mm3 is None``
        for a graft scenario -> both cost metrics ``None``), and delegate pricing
        to ``ivn.cost`` without faking ``approved=True``. Missing catalog item key
        yields ``None`` for both metrics.
      - ``in_catalog``:
        ``bool(plan.catalog_ref is not None and plan.catalog_ref.strip() != "")``.
      - ``discretization_uncertainty_mm``:
        ``0.5 * max(volume.spacing)``.

    - **Output:**
      Returns ``Candidate(id=candidate_id, plan=out_plan, metrics=metrics)``
      containing exact entries for every key in ``metric_names``, with no
      ``NaN``/``±Inf`` values (non-measurable values stored strictly as ``None``).
    """
    raise NotImplementedError("WP A7-03b (ivn/decision/adapter.py) not implemented yet")
