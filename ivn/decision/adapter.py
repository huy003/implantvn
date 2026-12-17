"""Decision Engine adapter: measure ``ImplantPlan`` -> ``ivn.decision.Candidate``.

Core architectural and clinical-safety invariants:
1. **Single-Source-of-Truth (`A5-04_FIX`, `WP09_planner_SPEC.md`):**
   ``build_candidate`` delegates all measurements directly to the canonical
   ImplantVN functions — never reimplementing EDT, surface point sampling,
   ridge width/deficit, augmentation volume, RBH, angle deviation, or cost
   rounding formulas locally:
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
   - Maxillary sinus Residual Bone Height & sinus lift protrusion (R16):
     ``ivn.sinus.residual_bone_height(bone, maxillary_sinus, volume, site_lps=plan.platform_lps, axis_lps=plan.axis_lps, error_budget_mm=config.error_budget_mm)``
     and ``ivn.sinus.implant_sinus_first_floor_protrusion_upper_bound_mm(bone, volume, platform_lps=..., axis_lps=..., length_mm=..., radius_mm=diameter/2)``
     (K11b: RBH metrics = proven lower bound, lift = proven upper bound; None = fail closed),
     measuring strictly through ``bone`` mask from crestal surface to bony
     sinus floor (NEVER to the air lumen across thickened mucosa).
   - Discretization uncertainty:
     Sourced directly from canonical measurement outputs
     (``clearance_to_structure(...)["discretization_mm"]`` and/or
     ``residual_bone_height(...).discretization_mm``); fail-closed ``None``
     when no canonical voxel-distance measurement succeeded.
   - Prosthetic deviation:
     ``ivn.knowledge.corrections.angle_deg(plan.axis_lps, ideal_axis_lps)`` and
     ``math.dist(plan.platform_lps, ideal_entry_lps)``.
   - Cost estimation (``ivn.cost``):
     Validates the price catalog via ``ivn.cost.load_price_catalog(price_catalog, today_iso)``
     (propagating ``ivn.cost.CostError`` on expired/malformed catalogs) and
     delegates graft unit rounding directly to ``ivn.cost.graft_units(volume_cm3)``
     with ``GRAFT_ITEM_KEY`` and ``SUPPORTED_CURRENCY`` without ever marking any
     ``ivn.review.ReviewGraph`` artifact or option as approved.

2. **Coordinate frame (`CBCT_LPS` mm):**
   All points, axes, and ``bl_dir_lps`` are strictly in ``CBCT_LPS`` (mm).
   LPS <-> RAS conversions belong exclusively in ``ivn.frames``.

3. **Zero default clinical thresholds (`THAM_SO_MO`):**
   ``AdapterMeasurementConfig`` requires all measurement thresholds and
   sampling inputs explicitly (``error_budget_mm``, ``min_wall_mm``,
   ``bl_dir_lps``, ``depths_mm``) with NO hardcoded clinical defaults.

4. **Fail-closed semantics (`None` vs ``AdapterError``):**
   - Missing optional mask, empty risk or bone mask, out-of-FOV implant,
     mismatched ``LabelMap`` affine, bare ``numpy.ndarray`` without affine,
     axis outside bone (``axis_in_bone=False``), width ray hitting boundary,
     unmeasurable RBH, missing ``ideal_axis_lps`` / ``ideal_entry_lps``,
     missing/empty/mismatched ``target_bone`` when ``graft_type != "none"``,
     or missing ``cost_inputs`` / missing catalog item key yield ``None`` for
     the affected metric(s) — NEVER ``0.0``, ``-1``, or ``"safe"``.
   - Structural invalid inputs raise ``AdapterError``; expired or malformed
     ``price_catalog`` raises ``ivn.cost.CostError``.
   - Collision or interior structure overlap reports
     ``clearance_<structure>_mm == 0.0``, ``collision_<structure> is True``,
     and ``clearance_<structure>_effective_mm == round(-config.error_budget_mm, 3)``.

5. **Python 3.9+ & cross-platform compatibility:**
   Uses ``from __future__ import annotations`` and standard frozen dataclasses
   without ``slots=True`` or ``kw_only=True``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np

from ivn.cost import (
    CostError,
    GRAFT_ITEM_KEY,
    SUPPORTED_CURRENCY,
    graft_units,
    load_price_catalog,
)
from ivn.decision.model import Candidate, DecisionError, ImplantPlan
from ivn.geom.batch import BatchClearanceEvaluator
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import (
    _DEFAULT_SURFACE_STEP_MM,
    _collar_frustum_clearance_to_structure,
    _collar_frustum_surface_points_and_ijk,
    _covariant_implant_surface_in_volume,
    _voxel_rotation_and_origin,
    CroppedOccupancy,
    Implant,
    clearance_to_structure,
    planned_augmentation,
    width_deficit,
    width_profile,
)
from ivn.geom.grid import (
    GeometryError,
    LabelMap,
    assert_affine_matches,
    validate_voxel_affine,
)
from ivn.knowledge.corrections import angle_deg
from ivn.safety_link import (
    OPTIONAL_SAFETY_METRIC_NAMES,
    SafetyLinkConfig,
    _cap_effective_mm,
    _resolve_envelope_dims,
    measure_safety,
    resolve_drill_envelope_mm,
)
from ivn.sinus import (
    SinusError,
    implant_sinus_first_floor_protrusion_upper_bound_mm,
    residual_bone_height,
)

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
    "residual_bone_height_display_uncertified_mm",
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

_BOOL_TYPES = (bool, np.bool_)
_REAL_NUM_TYPES = (int, float, np.integer, np.floating)
_VALID_VOLUME_FRAMES = frozenset({"CBCT_LPS", "DICOM LPS (mm)"})

_UPPER_FDI = frozenset(list(range(11, 19)) + list(range(21, 29)))
_LOWER_FDI = frozenset(list(range(31, 39)) + list(range(41, 49)))
_VALID_FDI = _UPPER_FDI | _LOWER_FDI

_SINUS_GRAFT_TYPES = frozenset({"sinus_lift_crestal", "sinus_lift_lateral"})
_INTERVENTION_LEVEL_BY_GRAFT_TYPE: dict[str, int] = {
    "none": 0,
    "gbr": 1,
    "sinus_lift_crestal": 1,
    "sinus_lift_lateral": 2,
}

_CLEARANCE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("canal", "mandibular_canal", "mandibular_canal"),
    ("sinus", "maxillary_sinus", "maxillary_sinus"),
    ("root", "adjacent_roots", "adjacent_roots"),
)


class AdapterError(Exception):
    """Raised fail-closed when structural adapter inputs or configuration are invalid."""


@dataclass(frozen=True, init=False, eq=False)
class AdapterMeasurementConfig:
    """Mandatory measurement parameters for ``build_candidate`` (NO clinical defaults).

    All 4 core fields are required (``THAM_SO_MO``) and must be supplied explicitly by
    the caller / clinician-approved configuration; ``surface_step_mm`` is an optional
    numerical surface-sampling resolution (default ``0.1 mm``, matching ``ivn.planner``):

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

    def __new__(cls, *args: Any, **kwargs: Any) -> AdapterMeasurementConfig:
        if cls is AdapterMeasurementConfig and (len(args) >= 5 or "surface_step_mm" in kwargs):
            return object.__new__(_SteppedAdapterMeasurementConfig)
        return object.__new__(cls)

    def __init__(
        self,
        error_budget_mm: float,
        min_wall_mm: float,
        bl_dir_lps: tuple[float, float, float],
        depths_mm: tuple[float, ...],
        surface_step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    ) -> None:
        object.__setattr__(self, "error_budget_mm", error_budget_mm)
        object.__setattr__(self, "min_wall_mm", min_wall_mm)
        object.__setattr__(self, "bl_dir_lps", bl_dir_lps)
        object.__setattr__(self, "depths_mm", depths_mm)
        object.__setattr__(self, "surface_step_mm", surface_step_mm)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AdapterMeasurementConfig):
            return NotImplemented
        return (
            self.error_budget_mm,
            self.min_wall_mm,
            self.bl_dir_lps,
            self.depths_mm,
            self.surface_step_mm,
        ) == (
            other.error_budget_mm,
            other.min_wall_mm,
            other.bl_dir_lps,
            other.depths_mm,
            other.surface_step_mm,
        )

    def __hash__(self) -> int:
        return hash((
            self.error_budget_mm,
            self.min_wall_mm,
            self.bl_dir_lps,
            self.depths_mm,
            self.surface_step_mm,
        ))

    def __repr__(self) -> str:
        return (
            f"AdapterMeasurementConfig(error_budget_mm={self.error_budget_mm!r}, "
            f"min_wall_mm={self.min_wall_mm!r}, bl_dir_lps={self.bl_dir_lps!r}, "
            f"depths_mm={self.depths_mm!r}, surface_step_mm={self.surface_step_mm!r})"
        )


@dataclass(frozen=True, eq=False)
class _SteppedAdapterMeasurementConfig(AdapterMeasurementConfig):
    """Frozen dataclass carrying explicit ``surface_step_mm`` across ``replace``/``asdict``/``copy`` (AUDIT-V2164R2 P2-3)."""

    surface_step_mm: float = _DEFAULT_SURFACE_STEP_MM

    def __new__(cls, *args: Any, **kwargs: Any) -> _SteppedAdapterMeasurementConfig:
        return object.__new__(cls)


# ---------------------------------------------------------------------------
# Internal validation helpers (Python 3.9+ / NumPy 1.26+ safe)
# ---------------------------------------------------------------------------


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    strictly_greater_than: float | None = None,
) -> float:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, _REAL_NUM_TYPES):
        raise AdapterError(f"{name}: expected finite real number (non-bool), got {value!r}")
    try:
        out = float(value)
    except OverflowError as exc:
        raise AdapterError(f"{name}: value overflows float range") from exc
    if not math.isfinite(out):
        raise AdapterError(f"{name}: value must be finite (no NaN/Inf), got {value!r}")
    if min_value is not None and out < min_value:
        raise AdapterError(f"{name}: must be >= {min_value}, got {out}")
    if strictly_greater_than is not None and out <= strictly_greater_than:
        raise AdapterError(f"{name}: must be > {strictly_greater_than}, got {out}")
    return out


def _require_vec3(value: object, name: str, *, require_nonzero: bool = False) -> tuple[float, float, float]:
    if value is None or isinstance(value, (str, bytes)):
        raise AdapterError(f"{name}: expected 3-element vector, got {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or np.iscomplexobj(value):
            raise AdapterError(f"{name}: boolean or complex array is not allowed")
        if value.shape != (3,):
            raise AdapterError(f"{name}: expected shape (3,), got {value.shape}")
        raw = (value[0].item(), value[1].item(), value[2].item())
    else:
        try:
            seq = list(value)  # type: ignore[arg-type]
        except TypeError as exc:
            raise AdapterError(f"{name}: expected 3-element sequence, got {type(value).__name__}") from exc
        if len(seq) != 3:
            raise AdapterError(f"{name}: expected 3 elements, got {len(seq)}")
        raw = (seq[0], seq[1], seq[2])

    vec = (
        _require_finite_float(raw[0], f"{name}[0]"),
        _require_finite_float(raw[1], f"{name}[1]"),
        _require_finite_float(raw[2], f"{name}[2]"),
    )
    if require_nonzero:
        norm = math.hypot(vec[0], vec[1], vec[2])
        if not math.isfinite(norm) or norm < 1e-12:
            raise AdapterError(f"{name}: vector must be non-zero")
    return vec


def _require_depths(value: object) -> tuple[float, ...]:
    if value is None or isinstance(value, (str, bytes)):
        raise AdapterError(f"config.depths_mm: expected non-empty sequence of floats, got {type(value).__name__}")
    if isinstance(value, np.ndarray) and (value.ndim != 1 or value.dtype == np.dtype(bool)):
        raise AdapterError(f"config.depths_mm: invalid ndarray (ndim={value.ndim}, dtype={value.dtype})")
    try:
        raw_list = list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise AdapterError(f"config.depths_mm: expected sequence of floats, got {type(value).__name__}") from exc
    if not raw_list:
        raise AdapterError("config.depths_mm: must be non-empty")
    return tuple(
        _require_finite_float(d, f"config.depths_mm[{idx}]", min_value=0.0)
        for idx, d in enumerate(raw_list)
    )


def _require_metric_names(metric_names: object) -> tuple[str, ...]:
    if metric_names is None or isinstance(metric_names, (str, bytes)):
        raise AdapterError("metric_names: expected non-empty sequence of canonical metric names")
    try:
        raw_list = list(metric_names)  # type: ignore[arg-type]
    except TypeError as exc:
        raise AdapterError(
            f"metric_names: expected sequence of strings, got {type(metric_names).__name__}"
        ) from exc
    if not raw_list:
        raise AdapterError("metric_names: must be non-empty")
    validated: list[str] = []
    seen: set[str] = set()
    for idx, name in enumerate(raw_list):
        if not isinstance(name, str) or (
            name not in CANONICAL_METRIC_NAMES and name not in OPTIONAL_SAFETY_METRIC_NAMES
        ):
            raise AdapterError(f"metric_names[{idx}]: unknown or invalid metric name {name!r}")
        if name in seen:
            raise AdapterError(f"metric_names[{idx}]: duplicate metric name {name!r}")
        seen.add(name)
        validated.append(name)
    return tuple(validated)


def _validate_volume(volume: object) -> tuple[float, float, float]:
    if not isinstance(volume, Volume):
        raise AdapterError(f"volume: expected ivn.geom.dicom_io.Volume, got {type(volume).__name__}")
    if (
        not isinstance(volume.data, np.ndarray)
        or volume.data.ndim != 3
        or any(dim <= 0 for dim in volume.data.shape)
    ):
        raise AdapterError(
            f"volume.data: must be a 3D ndarray with positive shape, got {getattr(volume.data, 'shape', None)!r}"
        )
    try:
        aff = validate_voxel_affine(volume.affine, name="volume.affine")
    except GeometryError as exc:
        raise AdapterError(f"volume.affine: {exc}") from exc

    spacing = _require_vec3(volume.spacing, "volume.spacing")
    if any(s <= 0.0 for s in spacing):
        raise AdapterError(f"volume.spacing: all spacings must be > 0, got {spacing}")
    aff_norms = np.linalg.norm(aff[:3, :3], axis=0)
    if not np.allclose(spacing, aff_norms, rtol=1e-3, atol=1e-4):
        raise AdapterError(
            f"volume.spacing {spacing} does not match volume.affine column norms {aff_norms.tolist()}"
        )
    if isinstance(volume.provenance, Mapping) and "frame" in volume.provenance:
        frame = volume.provenance["frame"]
        if frame not in _VALID_VOLUME_FRAMES:
            raise AdapterError(
                f"volume.provenance['frame']: expected CBCT_LPS/DICOM LPS, got {frame!r}"
            )
    return spacing


def _validate_site_fdi(site_fdi: object, graft_type: str) -> int | None:
    if site_fdi is None:
        return None
    if isinstance(site_fdi, _BOOL_TYPES) or not isinstance(site_fdi, (int, np.integer)):
        raise AdapterError(f"site_fdi: expected permanent FDI int (non-bool) or None, got {site_fdi!r}")
    fdi = int(site_fdi)
    if fdi not in _VALID_FDI:
        raise AdapterError(f"site_fdi: invalid permanent FDI tooth code {fdi}")
    if fdi in _LOWER_FDI and (graft_type in _SINUS_GRAFT_TYPES or graft_type.startswith("sinus_lift_")):
        raise AdapterError(
            f"Anatomical contradiction: mandibular site_fdi={fdi} cannot be paired with graft_type={graft_type!r}"
        )
    return fdi


def _validate_str_sequence(value: object, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)):
        raise AdapterError(f"{name}: expected sequence of item key strings, not bare {type(value).__name__}")
    try:
        seq = list(value)  # type: ignore[arg-type]
    except TypeError as exc:
        raise AdapterError(f"{name}: expected sequence of strings, got {type(value).__name__}") from exc
    out: list[str] = []
    for idx, item in enumerate(seq):
        if not isinstance(item, str) or not item.strip():
            raise AdapterError(f"{name}[{idx}]: expected non-empty string item key, got {item!r}")
        out.append(item)
    return tuple(out)


def _validate_str_seq_mapping(raw_map: object, name: str) -> dict[str, tuple[str, ...]]:
    if raw_map is None:
        return {}
    if not isinstance(raw_map, Mapping):
        raise AdapterError(f"{name}: expected Mapping or None, got {type(raw_map).__name__}")
    cleaned: dict[str, tuple[str, ...]] = {}
    for k, v in raw_map.items():
        if not isinstance(k, str) or not k.strip():
            raise AdapterError(f"{name}: key must be non-empty string, got {k!r}")
        cleaned[k] = () if v is None else _validate_str_sequence(v, f"{name}[{k!r}]")
    return cleaned


def _validate_cost_inputs(
    cost_inputs: object,
) -> tuple[dict[str, Any], tuple[str, ...], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    """Validate ``cost_inputs`` structure and price catalog via ``ivn.cost.load_price_catalog``."""
    if not isinstance(cost_inputs, Mapping):
        raise AdapterError(f"cost_inputs: expected dict/Mapping or None, got {type(cost_inputs).__name__}")
    if "price_catalog" not in cost_inputs:
        raise CostError("cost_inputs missing 'price_catalog'")

    raw_catalog = cost_inputs["price_catalog"]
    today_iso = cost_inputs.get("today_iso")
    if today_iso is None:
        checked = raw_catalog.get("checked_on") if isinstance(raw_catalog, Mapping) else None
        if isinstance(checked, str) and checked.strip():
            effective_today: object = checked.strip()
        else:
            raise CostError(
                "cost_inputs: 'today_iso' is required when price_catalog has no 'checked_on'"
            )
    else:
        effective_today = today_iso

    validated_catalog = load_price_catalog(raw_catalog, effective_today)  # type: ignore[arg-type]

    raw_base = cost_inputs.get("base_items", ())
    base_items = () if raw_base is None else _validate_str_sequence(raw_base, "cost_inputs['base_items']")
    items_by_ref = _validate_str_seq_mapping(
        cost_inputs.get("items_by_catalog_ref"), "cost_inputs['items_by_catalog_ref']"
    )
    graft_items_by_type = _validate_str_seq_mapping(
        cost_inputs.get("graft_items_by_type"), "cost_inputs['graft_items_by_type']"
    )
    return validated_catalog, base_items, items_by_ref, graft_items_by_type


def _get_valid_label_map(
    masks: Mapping[str, Any],
    key: str,
    volume: Volume,
    *,
    require_non_empty: bool = True,
) -> LabelMap | None:
    """Return validated ``LabelMap`` matching ``volume`` grid, or ``None`` (fail-closed)."""
    raw = masks.get(key)
    if raw is None or not isinstance(raw, LabelMap):
        return None
    if raw.data.shape != volume.data.shape or raw.data.dtype != np.dtype(bool):
        return None
    try:
        assert_affine_matches(raw.affine, volume.affine, key)
    except GeometryError:
        return None
    if require_non_empty and not bool(raw.data.any()):
        return None
    return raw


def _is_non_empty_target_bone(target_bone: LabelMap | CroppedOccupancy) -> bool:
    if isinstance(target_bone, LabelMap):
        return bool(target_bone.data.any())
    if target_bone.base_mask is not None and bool(target_bone.base_mask.data.any()):
        return True
    return target_bone.data.size > 0 and bool(np.any(target_bone.data > 0.0))


def _cylinder_in_fov_analytic(
    entry_lps: tuple[float, float, float],
    apex_lps: tuple[float, float, float],
    radius_mm: float,
    vol_shape_kji: tuple[int, int, int],
    inv_affine: np.ndarray,
) -> bool:
    """Exact analytic SE(3)-invariant cylinder FOV containment check (parity with ivn.planner)."""
    p0 = np.asarray(entry_lps, dtype=np.float64)
    p1 = np.asarray(apex_lps, dtype=np.float64)
    d = p1 - p0
    length = float(np.linalg.norm(d))
    if not math.isfinite(length) or length <= 1e-12 or not math.isfinite(radius_mm) or radius_mm <= 0.0:
        return False
    u = d / length
    ends = np.vstack((p0, p1)) @ inv_affine[:3, :3].T + inv_affine[:3, 3]
    if not np.all(np.isfinite(ends)):
        return False
    g = inv_affine[:3, :3]
    g_norm = np.linalg.norm(g, axis=1)
    radial_idx = float(radius_mm) * np.linalg.norm(np.cross(g, u), axis=1)
    nk, nj, ni = vol_shape_kji
    upper_idx = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    lo_margin_idx = np.min(ends, axis=0) - radial_idx
    hi_margin_idx = upper_idx - (np.max(ends, axis=0) + radial_idx)
    min_margin_idx = np.minimum(lo_margin_idx, hi_margin_idx)
    inv_gnorm = 1.0 / np.maximum(1e-15, g_norm)
    gap_mm = float(np.min(min_margin_idx * inv_gnorm))
    return math.isfinite(gap_mm) and gap_mm >= -1e-12


def _implant_in_fov(
    imp: Implant,
    volume: Volume,
    *,
    inv_affine: np.ndarray | None = None,
    surface_step_mm: float = _DEFAULT_SURFACE_STEP_MM,
    exact_axis_lps: tuple[float, float, float] | None = None,
    exact_length_mm: float | None = None,
    collar_platform_diameter_mm: float | None = None,
    collar_height_mm: float | None = None,
) -> bool:
    inv_aff = np.linalg.inv(volume.affine) if inv_affine is None else inv_affine
    if not _cylinder_in_fov_analytic(
        imp.entry_lps, imp.apex_lps, 0.5 * imp.diameter_mm, volume.data.shape, inv_aff
    ):
        return False
    vol_aff = np.asarray(volume.affine, dtype=np.float64)
    _, ijk = _covariant_implant_surface_in_volume(
        imp,
        vol_aff,
        volume.spacing,
        surface_step_mm,
        exact_axis_lps=exact_axis_lps,
        exact_length_mm=exact_length_mm,
    )
    nk, nj, ni = volume.data.shape
    shape_max = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    if not bool(np.all(ijk >= -1e-12) and np.all(ijk <= shape_max + 1e-12)):
        return False
    if (
        collar_platform_diameter_mm is not None
        and collar_height_mm is not None
        and collar_height_mm > 0.0
        and collar_platform_diameter_mm > imp.diameter_mm
    ):
        ax = exact_axis_lps if exact_axis_lps is not None else tuple(float(c) for c in imp.axis)
        p = imp.entry_lps
        c_end = (
            float(p[0] + collar_height_mm * ax[0]),
            float(p[1] + collar_height_mm * ax[1]),
            float(p[2] + collar_height_mm * ax[2]),
        )
        if not _cylinder_in_fov_analytic(
            p, c_end, 0.5 * collar_platform_diameter_mm, volume.data.shape, inv_aff
        ):
            return False
        r_vox, vol_origin = _voxel_rotation_and_origin(vol_aff, volume.spacing)
        _, c_ijk = _collar_frustum_surface_points_and_ijk(
            p,
            ax,
            0.5 * collar_platform_diameter_mm,
            0.5 * imp.diameter_mm,
            collar_height_mm,
            step_mm=surface_step_mm,
            vol_origin=vol_origin,
            r_vox=r_vox,
            spacing=volume.spacing,
        )
        if not bool(np.all(c_ijk >= -1e-12) and np.all(c_ijk <= shape_max + 1e-12)):
            return False
    return True


def _eval_structure_clearance(
    imp: Implant,
    struct_lm: LabelMap,
    volume: Volume,
    *,
    error_budget_mm: float,
    structure_name: str,
    surface_step_mm: float,
    evaluator_cache: dict[str, BatchClearanceEvaluator],
    exact_axis_lps: tuple[float, float, float] | None = None,
    exact_length_mm: float | None = None,
    collar_profile: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        float,
        float,
        float,
    ] | None = None,
) -> dict[str, Any]:
    """Evaluate K7 risk-structure clearance at ``surface_step_mm`` (body + optional local collar frustum parity with ``ivn.planner``)."""
    del evaluator_cache
    try:
        res = clearance_to_structure(
            imp,
            struct_lm,
            volume,
            error_budget_mm=error_budget_mm,
            structure_name=structure_name,
            surface_step_mm=surface_step_mm,
            covariant=True,
            exact_axis_lps=exact_axis_lps,
            exact_length_mm=exact_length_mm,
        )
    except GeometryError as exc:
        # AUDIT_V2174R2 P2-2: On truncated sinus, body had no witnessed hit — still test collar
        # collision before propagating truncation (parity with ivn.planner._eval_clearance_optional).
        if collar_profile is not None and "truncated_sinus" in str(exc):
            c_entry, c_axis, c_rp, c_rb, c_hc = collar_profile
            c_res = _collar_frustum_clearance_to_structure(
                c_entry,
                c_axis,
                c_rp,
                c_rb,
                c_hc,
                struct_lm,
                volume,
                error_budget_mm=error_budget_mm,
                structure_name=structure_name,
                surface_step_mm=surface_step_mm,
            )
            if bool(c_res["collision"]):
                return c_res
        raise
    if collar_profile is None or bool(res["collision"]):
        return res
    c_entry, c_axis, c_rp, c_rb, c_hc = collar_profile
    c_res = _collar_frustum_clearance_to_structure(
        c_entry,
        c_axis,
        c_rp,
        c_rb,
        c_hc,
        struct_lm,
        volume,
        error_budget_mm=error_budget_mm,
        structure_name=structure_name,
        surface_step_mm=surface_step_mm,
    )
    body_val = float(res["value_mm"])
    body_eff = _cap_effective_mm(body_val, float(res["value_after_budget_mm"]), error_budget_mm)
    c_val = float(c_res["value_mm"])
    c_eff = _cap_effective_mm(c_val, float(c_res["value_after_budget_mm"]), error_budget_mm)
    merged_col = bool(res["collision"] or c_res["collision"])
    merged_val = 0.0 if merged_col else min(body_val, c_val)
    merged_eff = (
        _cap_effective_mm(0.0, float(round(0.0 - error_budget_mm, 3)), error_budget_mm)
        if merged_col
        else min(body_eff, c_eff)
    )
    merged_disc = max(float(res["discretization_mm"]), float(c_res["discretization_mm"]))
    merged = dict(res)
    merged["value_mm"] = merged_val
    merged["value_after_budget_mm"] = merged_eff
    merged["collision"] = merged_col
    merged["discretization_mm"] = merged_disc
    return merged


def _clean_float(value: float | None) -> float | None:
    if value is None:
        return None
    fv = float(value)
    if not math.isfinite(fv):
        return None
    return 0.0 if fv == 0.0 else fv


def _estimate_unapproved_cost(
    plan: ImplantPlan,
    planned_graft_vol_mm3: float | None,
    validated_catalog: dict[str, Any],
    base_items: tuple[str, ...],
    items_by_ref: dict[str, tuple[str, ...]],
    graft_items_by_type: dict[str, tuple[str, ...]],
) -> tuple[int | None, bool | None]:
    """Compute deterministic unapproved candidate cost using ``ivn.cost`` canonical rules.

    NEVER marks any ``ReviewGraph`` artifact or option with ``approved=True``.
    Returns ``(None, None)`` fail-closed if any required item key is missing or
    graft volume is unmeasurable for a graft scenario.
    """
    if validated_catalog.get("currency") != SUPPORTED_CURRENCY:
        raise CostError(
            f"Unsupported currency {validated_catalog.get('currency')!r}; expected {SUPPORTED_CURRENCY!r}"
        )
    cat_items: dict[str, int] = validated_catalog["items"]

    fixed_keys: list[str] = list(base_items)
    if items_by_ref:
        if plan.catalog_ref is None or plan.catalog_ref not in items_by_ref:
            return None, None
        fixed_keys.extend(items_by_ref[plan.catalog_ref])
    if plan.graft_type in graft_items_by_type:
        fixed_keys.extend(graft_items_by_type[plan.graft_type])

    if not fixed_keys:
        return None, None

    total_vnd = 0
    has_uncertain = False
    for key in fixed_keys:
        if key not in cat_items:
            return None, None
        total_vnd += int(cat_items[key])
        if key == GRAFT_ITEM_KEY:
            has_uncertain = True

    if plan.graft_type != "none":
        if planned_graft_vol_mm3 is None:
            return None, None
        units = graft_units(planned_graft_vol_mm3 / 1000.0)
        if units > 0:
            if GRAFT_ITEM_KEY in fixed_keys:
                raise CostError(
                    f"Duplicate graft billing: '{GRAFT_ITEM_KEY}' in fixed items with positive graft volume"
                )
            if GRAFT_ITEM_KEY not in cat_items:
                return None, None
            total_vnd += int(units * cat_items[GRAFT_ITEM_KEY])
            has_uncertain = True

    return int(total_vnd), bool(has_uncertain)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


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
    safety: SafetyLinkConfig | None = None,
    apex_diameter_mm: float | None = None,
    platform_diameter_mm: float | None = None,
    collar_height_mm: float | None = None,
    apical_dome_height_mm: float | None = None,
    surface_step_mm: float | None = None,
) -> Candidate:
    """Measure canonical anatomical, prosthetic, and cost metrics for one ``ImplantPlan``.

    Delegates every geometric, sinus, prosthetic, and cost computation to its
    single-source-of-truth canonical module (`ivn.geom.geometry`, `ivn.sinus`,
    `ivn.knowledge.corrections`, `ivn.cost`). Fail-closed: structural errors
    raise ``AdapterError`` (or ``ivn.cost.CostError`` on invalid/expired price
    catalog); unmeasurable metrics yield ``None`` (never ``0.0`` or ``"safe"``).

    ``safety`` (K10, opt-in): ``ivn.safety_link.SafetyLinkConfig`` enabling the optional metrics
    in ``OPTIONAL_SAFETY_METRIC_NAMES`` (canal path / drill tip / implant pairs). Requesting such a
    metric without the matching sub-config raises ``AdapterError`` (never a silent ``None``/0).
    With ``safety=None`` and no optional metric requested the behavior is unchanged.
    """
    # 1. Structural input & configuration validation (fail closed with AdapterError / CostError).
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise AdapterError(f"candidate_id: expected non-empty string, got {candidate_id!r}")
    if not isinstance(plan, ImplantPlan):
        raise AdapterError(f"plan: expected ImplantPlan, got {type(plan).__name__}")
    _validate_volume(volume)
    if not isinstance(masks, Mapping):
        raise AdapterError(f"masks: expected dict/Mapping, got {type(masks).__name__}")
    metric_tuple = _require_metric_names(metric_names)
    requested = set(metric_tuple)
    requested_optional = requested & OPTIONAL_SAFETY_METRIC_NAMES
    if safety is not None and not isinstance(safety, SafetyLinkConfig):
        raise AdapterError(f"safety: expected SafetyLinkConfig or None, got {type(safety).__name__}")
    if requested_optional:
        enabled = set(safety.enabled_metric_names()) if safety is not None else set()
        not_enabled = sorted(requested_optional - enabled)
        if not_enabled:
            raise AdapterError(
                "metric_names requests safety metrics without matching safety config: "
                + ", ".join(not_enabled)
            )

    if not isinstance(config, AdapterMeasurementConfig):
        raise AdapterError(f"config: expected AdapterMeasurementConfig, got {type(config).__name__}")
    error_budget_mm = _require_finite_float(config.error_budget_mm, "config.error_budget_mm", min_value=0.0)
    min_wall_mm = _require_finite_float(config.min_wall_mm, "config.min_wall_mm", strictly_greater_than=0.0)
    bl_dir_lps = _require_vec3(config.bl_dir_lps, "config.bl_dir_lps", require_nonzero=True)
    axis_arr = np.asarray(plan.axis_lps, dtype=np.float64)
    bl_arr = np.asarray(bl_dir_lps, dtype=np.float64)
    bl_perp = bl_arr - float(np.dot(bl_arr, axis_arr)) * axis_arr
    bl_perp_norm = float(np.linalg.norm(bl_perp))
    if not math.isfinite(bl_perp_norm) or bl_perp_norm <= 1e-9:
        raise AdapterError("config.bl_dir_lps: orthogonal projection perpendicular to plan.axis_lps is zero")
    depths_mm = _require_depths(config.depths_mm)
    cfg_surface_step_mm = _require_finite_float(
        getattr(config, "surface_step_mm", _DEFAULT_SURFACE_STEP_MM),
        "config.surface_step_mm",
        strictly_greater_than=0.0,
    )
    if surface_step_mm is not None:
        arg_surface_step_mm = _require_finite_float(
            surface_step_mm, "surface_step_mm", strictly_greater_than=0.0
        )
        if not math.isclose(
            cfg_surface_step_mm, _DEFAULT_SURFACE_STEP_MM, rel_tol=0.0, abs_tol=1e-12
        ) and not math.isclose(arg_surface_step_mm, cfg_surface_step_mm, rel_tol=1e-9, abs_tol=1e-9):
            raise AdapterError(
                f"surface_step_mm ({arg_surface_step_mm}) conflicts with config.surface_step_mm ({cfg_surface_step_mm})"
            )
        eff_surface_step_mm = arg_surface_step_mm
    else:
        eff_surface_step_mm = cfg_surface_step_mm

    valid_ideal_axis: tuple[float, float, float] | None = (
        _require_vec3(ideal_axis_lps, "ideal_axis_lps", require_nonzero=True)
        if ideal_axis_lps is not None
        else None
    )
    valid_ideal_entry: tuple[float, float, float] | None = (
        _require_vec3(ideal_entry_lps, "ideal_entry_lps")
        if ideal_entry_lps is not None
        else None
    )
    _validate_site_fdi(site_fdi, plan.graft_type)

    validated_cost_bundle: tuple[
        dict[str, Any], tuple[str, ...], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]
    ] | None = None
    if cost_inputs is not None:
        validated_cost_bundle = _validate_cost_inputs(cost_inputs)

    explicit_apex_mm: float | None = (
        _require_finite_float(apex_diameter_mm, "apex_diameter_mm", strictly_greater_than=0.0)
        if apex_diameter_mm is not None
        else None
    )
    explicit_plat_mm: float | None = (
        _require_finite_float(platform_diameter_mm, "platform_diameter_mm", strictly_greater_than=0.0)
        if platform_diameter_mm is not None
        else None
    )
    explicit_collar_mm: float | None = (
        _require_finite_float(collar_height_mm, "collar_height_mm", min_value=0.0)
        if collar_height_mm is not None
        else None
    )
    if explicit_collar_mm is not None and (
        explicit_collar_mm >= float(plan.length_mm) or not (float(plan.length_mm) - explicit_collar_mm > 0.0)
    ):
        raise AdapterError(
            f"collar_height_mm ({explicit_collar_mm}) must be < plan.length_mm ({plan.length_mm})"
        )
    explicit_dome_mm: float | None = (
        _require_finite_float(apical_dome_height_mm, "apical_dome_height_mm", min_value=0.0)
        if apical_dome_height_mm is not None
        else None
    )
    if explicit_dome_mm is not None and (
        explicit_dome_mm >= float(plan.length_mm) or not (float(plan.length_mm) - explicit_dome_mm > 0.0)
    ):
        raise AdapterError(
            f"apical_dome_height_mm ({explicit_dome_mm}) must be < plan.length_mm ({plan.length_mm})"
        )
    if (
        explicit_apex_mm is not None
        or explicit_plat_mm is not None
        or explicit_collar_mm is not None
        or explicit_dome_mm is not None
        or getattr(plan, "apex_diameter_mm", None) is not None
        or getattr(plan, "platform_diameter_mm", None) is not None
        or getattr(plan, "collar_height_mm", None) is not None
        or getattr(plan, "apical_dome_height_mm", None) is not None
        or (safety is not None and safety.catalog_review is not None)
    ):
        (
            env_diameter_mm,
            resolved_apex_mm,
            resolved_plat_mm,
            resolved_collar_mm,
            resolved_dome_mm,
        ) = _resolve_envelope_dims(
            plan,
            safety,
            apex_diameter_mm=explicit_apex_mm,
            platform_diameter_mm=explicit_plat_mm,
            collar_height_mm=explicit_collar_mm,
            apical_dome_height_mm=explicit_dome_mm,
        )
    else:
        env_diameter_mm, resolved_apex_mm, resolved_plat_mm, resolved_collar_mm, resolved_dome_mm = (
            float(plan.diameter_mm),
            None,
            None,
            None,
            None,
        )

    # AUDIT_V2174R P0-2: Persist resolved profile dimensions onto the plan BEFORE measuring/building Candidate
    # so serializing and replaying the returned Candidate.plan preserves exact profile collision & clearance gates.
    profile_updates: dict[str, float] = {}
    if getattr(plan, "platform_diameter_mm", None) is None and resolved_plat_mm is not None:
        profile_updates["platform_diameter_mm"] = float(resolved_plat_mm)
    if getattr(plan, "collar_height_mm", None) is None and resolved_collar_mm is not None:
        profile_updates["collar_height_mm"] = float(resolved_collar_mm)
    if getattr(plan, "apex_diameter_mm", None) is None and resolved_apex_mm is not None:
        profile_updates["apex_diameter_mm"] = float(resolved_apex_mm)
    if getattr(plan, "apical_dome_height_mm", None) is None and resolved_dome_mm is not None:
        profile_updates["apical_dome_height_mm"] = float(resolved_dome_mm)
    if profile_updates:
        try:
            bound_plan = replace(plan, **profile_updates)
        except DecisionError as exc:
            raise AdapterError(f"plan profile binding failed: {exc}") from exc
    else:
        bound_plan = plan

    # 2. Construct canonical body Implant + optional local collar frustum (AUDIT_V2174R P2-2 parity with ivn.planner).
    inv_affine = np.linalg.inv(volume.affine)
    body_env_diameter_mm = (
        max(float(bound_plan.diameter_mm), float(resolved_apex_mm))
        if resolved_apex_mm is not None
        else float(bound_plan.diameter_mm)
    )
    has_wider_collar = (
        resolved_plat_mm is not None
        and resolved_plat_mm > body_env_diameter_mm
        and resolved_collar_mm is not None
        and resolved_collar_mm > 0.0
    )
    collar_profile: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        float,
        float,
        float,
    ] | None = (
        (
            bound_plan.platform_lps,
            bound_plan.axis_lps,
            0.5 * float(resolved_plat_mm),
            0.5 * body_env_diameter_mm,
            float(resolved_collar_mm),
        )
        if has_wider_collar
        else None
    )
    imp = Implant(
        entry_lps=bound_plan.platform_lps,
        apex_lps=bound_plan.apex_lps,
        diameter_mm=body_env_diameter_mm,
        catalog_ref=bound_plan.catalog_ref,
    )
    body_in_fov = _implant_in_fov(
        imp,
        volume,
        inv_affine=inv_affine,
        surface_step_mm=eff_surface_step_mm,
        exact_axis_lps=bound_plan.axis_lps,
        exact_length_mm=bound_plan.length_mm,
        collar_platform_diameter_mm=resolved_plat_mm if has_wider_collar else None,
        collar_height_mm=resolved_collar_mm if has_wider_collar else None,
    )
    computed: dict[str, float | int | bool | None] = {}
    disc_candidates: list[float] = []
    evaluator_cache: dict[str, BatchClearanceEvaluator] = {}

    # 3. Risk-structure clearances & collisions via ivn.geom.geometry.clearance_to_structure.
    canal_lm_validated: LabelMap | None = None
    canal_lm_checked = False
    for short_name, mask_key, struct_name in _CLEARANCE_SPECS:
        k_val = f"clearance_{short_name}_mm"
        k_eff = f"clearance_{short_name}_effective_mm"
        k_col = f"collision_{short_name}"
        need_for_safety = (
            short_name == "canal"
            and bool(requested_optional)
            and safety is not None
            and safety.canal is not None
        )
        if not (k_val in requested or k_eff in requested or k_col in requested or need_for_safety):
            continue
        struct_lm = _get_valid_label_map(masks, mask_key, volume, require_non_empty=True)
        if short_name == "canal":
            canal_lm_validated = struct_lm
            canal_lm_checked = True
        if struct_lm is None or not body_in_fov:
            computed[k_val] = None
            computed[k_eff] = None
            computed[k_col] = None
            continue
        try:
            clr_res = _eval_structure_clearance(
                imp,
                struct_lm,
                volume,
                error_budget_mm=error_budget_mm,
                structure_name=struct_name,
                surface_step_mm=eff_surface_step_mm,
                evaluator_cache=evaluator_cache,
                exact_axis_lps=bound_plan.axis_lps,
                exact_length_mm=bound_plan.length_mm,
                collar_profile=collar_profile,
            )
        except GeometryError:
            computed[k_val] = None
            computed[k_eff] = None
            computed[k_col] = None
        else:
            raw_val = float(clr_res["value_mm"])
            raw_eff = _cap_effective_mm(
                raw_val, float(clr_res["value_after_budget_mm"]), error_budget_mm
            )
            computed[k_val] = _clean_float(raw_val)
            computed[k_eff] = _clean_float(raw_eff)
            computed[k_col] = bool(clr_res["collision"])
            clr_disc = _clean_float(float(clr_res["discretization_mm"]))
            if clr_disc is not None:
                disc_candidates.append(clr_disc)

    # Validate bone mask once for all bone-dependent metrics.
    bone_lm = _get_valid_label_map(masks, "bone", volume, require_non_empty=True)

    # 4. Ridge width & width deficit via ivn.geom.geometry.width_profile + width_deficit.
    if "min_ridge_width_mm" in requested or "max_width_deficit_mm" in requested:
        min_w: float | None = None
        max_def: float | None = None
        if bone_lm is not None and body_in_fov:
            try:
                prof = width_profile(bone_lm, volume, imp, bl_dir_lps, depths_mm)
            except GeometryError:
                prof = None
            if prof and all(row.get("axis_in_bone") is not False and row.get("width_mm") is not None for row in prof):
                defs = width_deficit(prof, env_diameter_mm, min_wall_mm)
                if all(row.get("deficit_mm") is not None for row in defs):
                    min_w = _clean_float(min(float(row["width_mm"]) for row in prof))
                    max_def = _clean_float(max(float(row["deficit_mm"]) for row in defs))
        computed["min_ridge_width_mm"] = min_w
        computed["max_width_deficit_mm"] = max_def

    # 5. Maxillary sinus RBH & sinus lift protrusion via ivn.sinus canonical functions.
    need_rbh = (
        "residual_bone_height_mm" in requested
        or "residual_bone_height_effective_mm" in requested
        or "residual_bone_height_display_uncertified_mm" in requested
        or ("sinus_lift_mm" in requested and plan.graft_type in _SINUS_GRAFT_TYPES)
    )
    rbh_res = None
    if need_rbh:
        sinus_lm = _get_valid_label_map(masks, "maxillary_sinus", volume, require_non_empty=True)
        if bone_lm is not None and sinus_lm is not None:
            try:
                rbh_res = residual_bone_height(
                    bone_lm,
                    sinus_lm,
                    volume,
                    site_lps=plan.platform_lps,
                    axis_lps=plan.axis_lps,
                    error_budget_mm=error_budget_mm,
                )
            except (SinusError, GeometryError):
                rbh_res = None

    if rbh_res is not None:
        rbh_disc = _clean_float(float(rbh_res.discretization_mm))
        if rbh_disc is not None:
            disc_candidates.append(rbh_disc)

    # K11b: decision values use PROVEN bounds. RBH = lower bound (<= true height; None when it
    # cannot be certified -> fail closed, a Constraint on a None metric is a violation); lift
    # height = upper bound of the protrusion past the first sinus floor. ``rbh_mm`` (display
    # estimate that can exceed the truth) is only exposed as ``residual_bone_height_display_uncertified_mm``.
    if "residual_bone_height_mm" in requested:
        computed["residual_bone_height_mm"] = (
            _clean_float(rbh_res.rbh_lower_bound_mm)
            if rbh_res is not None and rbh_res.rbh_lower_bound_mm is not None
            else None
        )
    if "residual_bone_height_effective_mm" in requested:
        computed["residual_bone_height_effective_mm"] = (
            _clean_float(rbh_res.rbh_lower_bound_after_budget_mm)
            if rbh_res is not None and rbh_res.rbh_lower_bound_after_budget_mm is not None
            else None
        )
    if "residual_bone_height_display_uncertified_mm" in requested:
        computed["residual_bone_height_display_uncertified_mm"] = (
            _clean_float(float(rbh_res.rbh_mm)) if rbh_res is not None else None
        )
    if "sinus_lift_mm" in requested:
        if plan.graft_type in ("none", "gbr"):
            computed["sinus_lift_mm"] = 0.0
        elif plan.graft_type in _SINUS_GRAFT_TYPES:
            protrusion = None
            if rbh_res is not None and bone_lm is not None:
                try:
                    protrusion = implant_sinus_first_floor_protrusion_upper_bound_mm(
                        bone_lm,
                        volume,
                        platform_lps=plan.platform_lps,
                        axis_lps=plan.axis_lps,
                        length_mm=plan.length_mm,
                        radius_mm=0.5 * env_diameter_mm,
                    )
                except (SinusError, GeometryError):
                    protrusion = None
            computed["sinus_lift_mm"] = _clean_float(protrusion)
        else:
            computed["sinus_lift_mm"] = None

    # 6. Planned augmentation volume via ivn.geom.geometry.planned_augmentation.
    need_cost = "estimated_cost_vnd" in requested or "cost_has_uncertain_components" in requested
    need_graft_vol = "planned_graft_volume_mm3" in requested or (
        need_cost and validated_cost_bundle is not None and plan.graft_type != "none"
    )
    planned_graft_vol_mm3: float | None = None
    out_plan = bound_plan
    if need_graft_vol:
        if bone_lm is None:
            planned_graft_vol_mm3 = None
            if bound_plan.graft_type != "none":
                out_plan = replace(out_plan, graft_volume_mm3=None)
        elif bound_plan.graft_type == "none":
            planned_graft_vol_mm3 = 0.0
        else:
            raw_target = masks.get("target_bone")
            raw_roi = masks.get("graft_roi")
            roi_valid = True
            graft_roi_lm: LabelMap | None = None
            if raw_roi is not None:
                graft_roi_lm = _get_valid_label_map(masks, "graft_roi", volume, require_non_empty=False)
                if graft_roi_lm is None:
                    roi_valid = False

            if (
                roi_valid
                and isinstance(raw_target, (LabelMap, CroppedOccupancy))
                and _is_non_empty_target_bone(raw_target)
            ):
                try:
                    _, aug_info = planned_augmentation(raw_target, bone_lm, volume, roi=graft_roi_lm)
                except GeometryError:
                    planned_graft_vol_mm3 = None
                else:
                    planned_graft_vol_mm3 = _clean_float(float(aug_info["planned_volume_mm3"]))
            else:
                planned_graft_vol_mm3 = None
            out_plan = replace(out_plan, graft_volume_mm3=planned_graft_vol_mm3)

    if "planned_graft_volume_mm3" in requested:
        computed["planned_graft_volume_mm3"] = planned_graft_vol_mm3

    # 7. Prosthetic deviation via ivn.knowledge.corrections.angle_deg and math.dist.
    if "prosthetic_angle_deg" in requested:
        computed["prosthetic_angle_deg"] = (
            _clean_float(float(angle_deg(plan.axis_lps, valid_ideal_axis)))
            if valid_ideal_axis is not None
            else None
        )
    if "platform_offset_mm" in requested:
        computed["platform_offset_mm"] = (
            _clean_float(float(math.dist(plan.platform_lps, valid_ideal_entry)))
            if valid_ideal_entry is not None
            else None
        )

    # 7b. K10 opt-in safety metrics (single source: ivn.safety_link, shared with the planner).
    if requested_optional:
        mask_canal_supplied = masks.get("mandibular_canal") is not None
        drill_enabled = bool(
            safety is not None and safety.canal is not None and safety.canal.drill is not None
        )
        drill_mask_enabled = bool(mask_canal_supplied and drill_enabled)
        drill_in_fov = True
        drill_imp: Implant | None = None
        drill_env_diam: float | None = None
        if drill_enabled:
            assert safety is not None and safety.canal is not None and safety.canal.drill is not None
            drill_cfg = safety.canal.drill
            drill_ext, drill_diam, _ = resolve_drill_envelope_mm(
                bound_plan,
                drill_cfg,
                config=safety,
                apex_diameter_mm=resolved_apex_mm,
                platform_diameter_mm=resolved_plat_mm,
                collar_height_mm=resolved_collar_mm,
                apical_dome_height_mm=resolved_dome_mm,
            )
            drill_env_diam = drill_diam
            if drill_ext is not None:
                p = bound_plan.platform_lps
                ax = bound_plan.axis_lps
                drill_apex_lps = (
                    p[0] + ax[0] * drill_ext,
                    p[1] + ax[1] * drill_ext,
                    p[2] + ax[2] * drill_ext,
                )
                drill_imp = Implant(
                    entry_lps=p,
                    apex_lps=drill_apex_lps,
                    diameter_mm=drill_diam,
                    catalog_ref=bound_plan.catalog_ref,
                )
                # AUDIT-V2164R P1-1: Check drill-tip FOV containment unconditionally whenever drill safety
                # is enabled — even on path-only cases with mandibular_canal mask absent.
                drill_in_fov = _implant_in_fov(
                    drill_imp,
                    volume,
                    inv_affine=inv_affine,
                    surface_step_mm=eff_surface_step_mm,
                    exact_axis_lps=ax,
                    exact_length_mm=drill_ext,
                )

        dm_val: float | None = None
        dm_eff: float | None = None
        dm_col: bool | None = None
        if drill_mask_enabled and drill_in_fov and drill_imp is not None:
            canal_lm = (
                canal_lm_validated
                if canal_lm_checked
                else _get_valid_label_map(masks, "mandibular_canal", volume, require_non_empty=True)
            )
            if canal_lm is not None:
                try:
                    d_clr = _eval_structure_clearance(
                        drill_imp,
                        canal_lm,
                        volume,
                        error_budget_mm=error_budget_mm,
                        structure_name="mandibular_canal",
                        surface_step_mm=eff_surface_step_mm,
                        evaluator_cache=evaluator_cache,
                        exact_axis_lps=bound_plan.axis_lps,
                        exact_length_mm=drill_ext,
                    )
                except GeometryError:
                    dm_val, dm_eff, dm_col = None, None, None
                else:
                    d_raw_val = float(d_clr["value_mm"])
                    d_raw_eff = _cap_effective_mm(
                        d_raw_val, float(d_clr["value_after_budget_mm"]), error_budget_mm
                    )
                    dm_val = _clean_float(d_raw_val)
                    dm_eff = _clean_float(d_raw_eff)
                    dm_col = bool(d_clr["collision"])
                    d_disc = _clean_float(float(d_clr["discretization_mm"]))
                    if d_disc is not None:
                        disc_candidates.append(d_disc)

        sm = measure_safety(
            bound_plan,
            safety,  # type: ignore[arg-type]
            error_budget_mm=error_budget_mm,
            mask_canal_mm=computed.get("clearance_canal_mm") if mask_canal_supplied else None,
            mask_canal_effective_mm=computed.get("clearance_canal_effective_mm") if mask_canal_supplied else None,
            mask_canal_collision=computed.get("collision_canal") if mask_canal_supplied else None,  # type: ignore[arg-type]
            mask_canal_supplied=mask_canal_supplied,
            drill_mask_canal_mm=dm_val,
            drill_mask_canal_effective_mm=dm_eff,
            drill_mask_canal_collision=dm_col,
            drill_mask_canal_supplied=drill_mask_enabled,
            drill_mask_envelope_diameter_mm=drill_env_diam if drill_mask_enabled else None,
            body_in_fov=body_in_fov,
            drill_in_fov=drill_in_fov,
            apex_diameter_mm=resolved_apex_mm,
            platform_diameter_mm=resolved_plat_mm,
            collar_height_mm=resolved_collar_mm,
            apical_dome_height_mm=resolved_dome_mm,
        )
        computed.update(sm.metrics)

    # 8. Deterministic non-geometric metrics.
    if "intervention_level" in requested:
        level = _INTERVENTION_LEVEL_BY_GRAFT_TYPE.get(plan.graft_type)
        computed["intervention_level"] = int(level) if level is not None else None
    if "in_catalog" in requested:
        computed["in_catalog"] = bool(plan.catalog_ref is not None and plan.catalog_ref.strip() != "")
    if "discretization_uncertainty_mm" in requested:
        computed["discretization_uncertainty_mm"] = (
            _clean_float(max(disc_candidates)) if disc_candidates else None
        )

    # 9. Cost estimation via validated ivn.cost catalog & primitives (unapproved candidate).
    if need_cost:
        if validated_cost_bundle is None:
            est_cost_vnd: int | None = None
            cost_uncertain: bool | None = None
        else:
            est_cost_vnd, cost_uncertain = _estimate_unapproved_cost(
                plan=plan,
                planned_graft_vol_mm3=planned_graft_vol_mm3,
                validated_catalog=validated_cost_bundle[0],
                base_items=validated_cost_bundle[1],
                items_by_ref=validated_cost_bundle[2],
                graft_items_by_type=validated_cost_bundle[3],
            )
        if "estimated_cost_vnd" in requested:
            computed["estimated_cost_vnd"] = est_cost_vnd
        if "cost_has_uncertain_components" in requested:
            computed["cost_has_uncertain_components"] = cost_uncertain

    metrics = {name: computed[name] for name in metric_tuple}
    return Candidate(id=candidate_id, plan=out_plan, metrics=metrics)
