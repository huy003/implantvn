"""V2-155 (BSP-M5-12) — Immediate-Loading Primary Stability, Cross-Arch Splinting Gate
& Loading-Protocol QC Engine.

Evaluates strictly **clinician-entered intraoperative mechanical measurements**
(insertion torque in Ncm and resonance frequency analysis ISQ on the 1–100 scale)
combined with exact 3D Euclidean cross-arch splinting geometry (bilateral left/right
stabilization support, splinted implant count, and ``SE(3)``-invariant cross-arch span)
and explicit clinical contraindication flags against caller-supplied immediate-loading
vs delayed two-stage protocol thresholds.

Clinical & F06 Safety Guarantees:
- **Strict F06 compliance:** NEVER fabricates, infers, or accepts insertion torque or
  ISQ derived from uncalibrated CBCT gray values / Hounsfield Units. Only
  ``measurement_source in {"clinician_torque_wrench", "clinician_rfa_isq",
  "clinician_both"}`` is accepted; any CBCT/HU/GV/AI source fails closed with zero echo.
- **Zero hardcoded clinical or vendor defaults:** Every acceptance limit on
  :class:`ImmediateLoadingThresholds` MUST be explicitly provided by the caller.
- **Advisory / fail-closed semantics:** Every QC object is stamped
  ``evidence_tier="ESTIMATED"``, ``review_mode="draft_ai"``,
  ``requires_doctor_confirmation=True``, ``phi_free=True``, and
  ``clinician_measured_only=True``.
- **Canonical guard reuse:** Reuses ``ivn.phi_f06_guard`` helpers bound at module load
  plus a local identifier check shared with the diagnostics wrapper.
- **Tamper-proof & numerically hardened:** Frozen dataclasses reject subclasses,
  ``@property``/descriptor shadowing, ``EvilStr``/``EvilFloat``/``EvilInt``/``bool``/
  ``UserList``/``deque``, ``NaN``/``Inf``/``10**400``, NFC/NFD/NFKC duplicate site IDs,
  and forged ``PASS`` overrides via full analytical recomputation in ``.validate()``.
  Scale-guarded 3D Euclidean norm prevents ``1e200`` coordinate overflow while keeping
  ``SE(3) 1000 mm`` invariance ``< 1e-11`` and exact permutation invariance.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from re import compile as _compile_pattern
from typing import Any, Dict, Final, FrozenSet, List, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from ivn.phi_f06_guard import (
    PhiF06GuardError as _PhiF06GuardError,
    validate_clean_identifier as _validate_clean_identifier,
    validate_clean_nested_payload as _validate_clean_nested_payload,
    validate_closed_failure_reasons as _validate_closed_failure_reasons,
    validate_strict_dataclass_dict as _validate_strict_dataclass_dict,
)

__all__ = [
    "PrimaryStabilityLoadingError",
    "ALLOWED_SIDES",
    "ALLOWED_MEASUREMENT_SOURCES",
    "ALLOWED_LOADING_MODES",
    "ALLOWED_PROTOCOL_CLASSES",
    "ALLOWED_STATUSES",
    "PRIMARY_STABILITY_FAILURE_REASONS",
    "PRIMARY_STABILITY_FAILURE_REASON_SET",
    "SitePrimaryStabilityMeasurement",
    "ImmediateLoadingThresholds",
    "PrimaryStabilityLoadingQC",
    "evaluate_primary_stability_loading_qc",
]


class PrimaryStabilityLoadingError(ValueError):
    """Fail-closed validation or integrity error for immediate-loading stability QC."""


ALLOWED_SIDES: FrozenSet[str] = frozenset({"left", "right", "midline"})
ALLOWED_MEASUREMENT_SOURCES: FrozenSet[str] = frozenset(
    {"clinician_torque_wrench", "clinician_rfa_isq", "clinician_both"}
)
ALLOWED_LOADING_MODES: FrozenSet[str] = frozenset(
    {"single_unsplinted", "splinted_partial_arch", "splinted_full_arch"}
)
ALLOWED_PROTOCOL_CLASSES: FrozenSet[str] = frozenset(
    {"IMMEDIATE_LOADING_CANDIDATE", "DELAYED_TWO_STAGE_RECOMMENDED", "UNKNOWN"}
)
ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

PRIMARY_STABILITY_FAILURE_REASONS: Tuple[str, ...] = (
    "INSUFFICIENT_PRIMARY_TORQUE",
    "EXCESSIVE_INSERTION_TORQUE_COMPRESSION",
    "INSUFFICIENT_ISQ_STABILITY",
    "SPLINTED_MEAN_TORQUE_INSUFFICIENT",
    "INSUFFICIENT_SPLINTED_IMPLANT_COUNT",
    "CROSS_ARCH_SPLINT_SPAN_INSUFFICIENT",
    "MISSING_BILATERAL_SPLINT_SUPPORT",
    "DEGENERATE_FULL_ARCH_SUPPORT",
    "PARAFUNCTION_CONTRAINDICATION",
    "MAJOR_GRAFT_CONTRAINDICATION",
    "INCOMPLETE_PRIMARY_STABILITY_DATA",
)
PRIMARY_STABILITY_FAILURE_REASON_SET: FrozenSet[str] = frozenset(PRIMARY_STABILITY_FAILURE_REASONS)

# Module-load-bound stdlib normalizer (immune to post-import attribute monkeypatching)
_unicodedata_normalize = unicodedata.normalize

# Scale-aware ULP boundary tolerance & independent re-verification tolerance
_BOUNDARY_REL_EPS: float = 1e-9
_REVERIFY_REL_TOL: float = 1e-11
_MAX_SITES: int = 64
_MAX_ISQ_SCALE: float = 100.0
# Numerical coincidence tolerance shared with the A-P spread QC convention.
_MIN_COINCIDENT_MM = 1e-6

# Match raw DICOM groups and elements even when each has its own hex prefix.
_LOADING_ID_MARKER: Final = _compile_pattern(
    r"sitehu|d[1-5]bone|\((?:0x)?[0-9a-f]{4},(?:0x)?[0-9a-f]{4}\)"
    r"|(?:0x)?(?:00(?:02|08|10|12|16|18|20|28|32|38|40|42)|3006)[\W_]*(?:0x)?[0-9a-f]{4}"
)
# Inspect lowercase compounds before folding case or joining separate Vietnamese words.
_LOADING_COMPOUND_MARKER: Final = _compile_pattern(
    r"(?-i:(?<![A-Za-z])(?!(?:[cknpt]|arc)hu(?![a-z]))[a-z]{2,}(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))"
)

_ALLOWED_NUMPY_INT_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    )
    if isinstance(t, type)
)

_ALLOWED_NUMPY_REAL_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        np.float16,
        np.float32,
        np.float64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
    )
    if isinstance(t, type)
)

_SITE_FIELDS: FrozenSet[str] = frozenset(
    {
        "site_id",
        "platform_lps",
        "side",
        "measurement_source",
        "insertion_torque_ncm",
        "isq_value",
        "has_uncontrolled_parafunction",
        "requires_major_simultaneous_graft",
    }
)

_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(
    {
        "min_single_site_torque_ncm",
        "max_safe_torque_ncm",
        "min_single_site_isq",
        "min_splinted_site_torque_ncm",
        "min_splinted_mean_torque_ncm",
        "min_splinted_site_isq",
        "min_splinted_implant_count",
        "min_splinted_cross_arch_span_mm",
        "allow_immediate_load_with_parafunction",
        "allow_immediate_load_with_major_graft",
    }
)

_QC_FIELDS: FrozenSet[str] = frozenset(
    {
        "case_id",
        "loading_mode",
        "sites",
        "thresholds",
        "n_sites",
        "n_torque_measured",
        "n_isq_measured",
        "min_torque_ncm",
        "mean_torque_ncm",
        "max_torque_ncm",
        "min_isq",
        "mean_isq",
        "cross_arch_span_mm",
        "has_left_support",
        "has_right_support",
        "recommended_protocol_class",
        "status",
        "passed",
        "failure_reasons",
        "frame",
        "evidence_tier",
        "review_mode",
        "requires_doctor_confirmation",
        "phi_free",
        "clinician_measured_only",
    }
)


# =============================================================================
# Strict Scalar / Vector / Identifier / Geometric Helpers
# =============================================================================


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _has_loading_id_marker(
    normalized: str, *, _compound=_LOADING_COMPOUND_MARKER.search, _compact=_LOADING_ID_MARKER.search
) -> bool:
    """Bind both searches at import so ingress and export retain the same rules."""
    return _compound(normalized) is not None or _compact("".join(normalized.casefold().split())) is not None


def _guard_identifier(value: object, label: str) -> str:
    """Validate identifier via module-load-bound ivn.phi_f06_guard (zero echo)."""
    try:
        clean = _validate_clean_identifier(
            value,
            field_name=label,
            ascii_only=False,
            max_len=128,
            allow_iso_utc=False,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingError(str(exc)) from None
    if _has_loading_id_marker(_canonical_dup_key(clean)):
        raise PrimaryStabilityLoadingError(f"{label}: FORBIDDEN_IDENTIFIER")
    return clean


def _canonical_dup_key(identifier: str) -> str:
    """Collapse NFC, NFD, and NFKC equivalents into one deterministic duplicate key."""
    return _unicodedata_normalize("NFKC", identifier)


def _coerce_finite_float(value: object, label: str) -> float:
    """Accept exact int/float or concrete non-bool NumPy real scalar; reject bool/subclasses/10**400/NaN/Inf."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise PrimaryStabilityLoadingError(f"{label}: BOOL_NOT_ALLOWED_AS_NUMBER")
    if vtype not in (int, float) and vtype not in _ALLOWED_NUMPY_REAL_TYPES:
        raise PrimaryStabilityLoadingError(f"{label}: INVALID_NUMERIC_TYPE")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        raise PrimaryStabilityLoadingError(f"{label}: NUMERIC_OVERFLOW_OR_INVALID") from None
    if not math.isfinite(out):
        raise PrimaryStabilityLoadingError(f"{label}: NON_FINITE_NUMBER")
    return _clean_zero(out)


def _coerce_exact_int(value: object, label: str) -> int:
    """Accept exact int or concrete non-bool NumPy integer scalar; reject bool/float/subclasses."""
    vtype = type(value)
    if vtype is bool or vtype is np.bool_:
        raise PrimaryStabilityLoadingError(f"{label}: BOOL_NOT_ALLOWED_AS_INT")
    if vtype is int:
        return value  # type: ignore[return-value]
    if vtype in _ALLOWED_NUMPY_INT_TYPES:
        return int(value)  # type: ignore[arg-type]
    raise PrimaryStabilityLoadingError(f"{label}: INVALID_INT_TYPE")


def _require_exact_float(value: object, label: str) -> float:
    if type(value) is not float or not math.isfinite(value):
        raise PrimaryStabilityLoadingError(f"{label}: INVALID_FLOAT_FIELD")
    return value


def _require_optional_exact_float(value: object, label: str) -> Optional[float]:
    if value is None:
        return None
    return _require_exact_float(value, label)


def _require_exact_int(value: object, label: str) -> int:
    if type(value) is not int:
        raise PrimaryStabilityLoadingError(f"{label}: INVALID_INT_FIELD")
    return value


def _require_exact_bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise PrimaryStabilityLoadingError(f"{label}: INVALID_BOOL_FIELD")
    return value


def _coerce_vec3(value: object, label: str) -> Tuple[float, float, float]:
    """Accept exact tuple, exact list, or 1D non-bool ndarray of length 3 -> plain float 3-tuple."""
    vtype = type(value)
    if vtype is tuple or vtype is list:
        if len(value) != 3:  # type: ignore[arg-type]
            raise PrimaryStabilityLoadingError(f"{label}: VEC3_LENGTH_INVALID")
        return (
            _coerce_finite_float(value[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(value[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(value[2], f"{label}[2]"),  # type: ignore[index]
        )
    if vtype is np.ndarray:
        arr = value
        if arr.ndim != 1 or arr.shape[0] != 3 or arr.dtype == np.bool_:  # type: ignore[union-attr]
            raise PrimaryStabilityLoadingError(f"{label}: VEC3_ARRAY_INVALID")
        return (
            _coerce_finite_float(arr[0], f"{label}[0]"),  # type: ignore[index]
            _coerce_finite_float(arr[1], f"{label}[1]"),  # type: ignore[index]
            _coerce_finite_float(arr[2], f"{label}[2]"),  # type: ignore[index]
        )
    raise PrimaryStabilityLoadingError(f"{label}: VEC3_CONTAINER_INVALID")


def _require_exact_vec3(value: object, label: str) -> Tuple[float, float, float]:
    if type(value) is not tuple or len(value) != 3:
        raise PrimaryStabilityLoadingError(f"{label}: INVALID_VEC3_TUPLE")
    return (
        _require_exact_float(value[0], f"{label}[0]"),
        _require_exact_float(value[1], f"{label}[1]"),
        _require_exact_float(value[2], f"{label}[2]"),
    )


def _safe_dist3(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    """Scale-guarded 3D Euclidean distance immune to 1e200 squaring overflow."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    dz = b[2] - a[2]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(dz)):
        raise PrimaryStabilityLoadingError("platform_lps: PAIRWISE_DIFFERENCE_OVERFLOW")
    scale = max(abs(dx), abs(dy), abs(dz))
    if scale == 0.0:
        return 0.0
    sx = dx / scale
    sy = dy / scale
    sz = dz / scale
    norm = math.sqrt(sx * sx + sy * sy + sz * sz)
    dist = scale * norm
    if not math.isfinite(dist):
        raise PrimaryStabilityLoadingError("platform_lps: PAIRWISE_DISTANCE_OVERFLOW")
    return _clean_zero(dist)


def _has_support_area(points: Sequence[Tuple[float, float, float]]) -> bool:
    """Require 3D non-collinear support, independent of the LPS frame (Wave19 P1-1).

    Take the farthest-apart platform pair ``(p_i, p_j)`` as the baseline, with
    unit direction ``u = (p_j - p_i) / L``. Support has area only if some
    platform lies off that line by more than ``max(1e-6, 8 * ulp(L))``. Only
    differences of points and their 3D cross product with ``u`` are used, so the
    verdict does not change under any rigid motion (rotation + translation) of
    the arch. The pair is chosen with a deterministic, permutation-invariant
    tie-break. Each offset is scaled by its largest component before the cross
    product so ``1e200`` coordinates cannot overflow. This is a degeneracy check
    only, not a clinical A-P or cantilever limit.
    """
    n_pts = len(points)
    if n_pts < 3:
        return False
    best_key = None
    for i in range(n_pts):
        for j in range(i + 1, n_pts):
            lo_pt, hi_pt = sorted((points[i], points[j]))
            key = (_safe_dist3(lo_pt, hi_pt), lo_pt, hi_pt)
            if best_key is None or key > best_key:
                best_key = key
    length, origin, far = best_key
    if length <= _MIN_COINCIDENT_MM:
        return False
    ux = (far[0] - origin[0]) / length
    uy = (far[1] - origin[1]) / length
    uz = (far[2] - origin[2]) / length
    # At extreme scales, allow for rounding of the unit vector and both products.
    tolerance = max(_MIN_COINCIDENT_MM, 8 * math.ulp(length))
    for x, y, z in points:
        rx, ry, rz = x - origin[0], y - origin[1], z - origin[2]
        scale = max(abs(rx), abs(ry), abs(rz))
        if scale == 0.0:
            continue
        rx, ry, rz = rx / scale, ry / scale, rz / scale
        perp = scale * math.hypot(ry * uz - rz * uy, rz * ux - rx * uz, rx * uy - ry * ux)
        if perp > tolerance:
            return True
    return False


def _safe_mean(values: Sequence[float], label: str) -> float:
    """Exact permutation-invariant, overflow-safe arithmetic mean over non-empty positive floats."""
    ordered = sorted(values)
    scale = ordered[-1]
    if scale == 0.0:
        return 0.0
    mean_val = scale * (math.fsum(v / scale for v in ordered) / float(len(ordered)))
    if not math.isfinite(mean_val):
        raise PrimaryStabilityLoadingError(f"{label}: NON_FINITE_MEAN")
    return _clean_zero(mean_val)


def _boundary_tol(threshold: float) -> float:
    return _BOUNDARY_REL_EPS * max(1.0, abs(threshold))


def _float_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= _REVERIFY_REL_TOL * max(1.0, abs(expected))


# =============================================================================
# Strict Raw __dict__ Validators
# =============================================================================


def _validate_site_raw(obj: object, label: str = "site") -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _SITE_FIELDS,
            label=label,
            expected_type=SitePrimaryStabilityMeasurement,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingError(str(exc)) from None

    _guard_identifier(raw["site_id"], f"{label}.site_id")
    _require_exact_vec3(raw["platform_lps"], f"{label}.platform_lps")

    side = raw["side"]
    if type(side) is not str or side not in ALLOWED_SIDES:
        raise PrimaryStabilityLoadingError(f"{label}.side: INVALID_ARCH_SIDE")

    source = raw["measurement_source"]
    if type(source) is not str or source not in ALLOWED_MEASUREMENT_SOURCES:
        # Strictly zero echo — blocks "cbct_hu", "cbct_gv", "estimated_from_cbct", EvilStr, etc.
        raise PrimaryStabilityLoadingError(
            f"{label}.measurement_source: F06_OR_UNSUPPORTED_MEASUREMENT_SOURCE"
        )

    torque = _require_optional_exact_float(raw["insertion_torque_ncm"], f"{label}.insertion_torque_ncm")
    isq = _require_optional_exact_float(raw["isq_value"], f"{label}.isq_value")
    _require_exact_bool(raw["has_uncontrolled_parafunction"], f"{label}.has_uncontrolled_parafunction")
    _require_exact_bool(raw["requires_major_simultaneous_graft"], f"{label}.requires_major_simultaneous_graft")

    if torque is not None and torque <= 0.0:
        raise PrimaryStabilityLoadingError(f"{label}.insertion_torque_ncm: MUST_BE_POSITIVE")
    if isq is not None and not (1.0 <= isq <= _MAX_ISQ_SCALE):
        raise PrimaryStabilityLoadingError(f"{label}.isq_value: MUST_BE_IN_1_TO_100")

    if source == "clinician_torque_wrench" and isq is not None:
        raise PrimaryStabilityLoadingError(f"{label}.isq_value: CONTRADICTS_MEASUREMENT_SOURCE")
    if source == "clinician_rfa_isq" and torque is not None:
        raise PrimaryStabilityLoadingError(f"{label}.insertion_torque_ncm: CONTRADICTS_MEASUREMENT_SOURCE")

    return raw


def _validate_thresholds_raw(obj: object) -> Dict[str, object]:
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _THRESHOLDS_FIELDS,
            label="thresholds",
            expected_type=ImmediateLoadingThresholds,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingError(str(exc)) from None

    min_single_t = _require_exact_float(raw["min_single_site_torque_ncm"], "min_single_site_torque_ncm")
    max_safe_t = _require_exact_float(raw["max_safe_torque_ncm"], "max_safe_torque_ncm")
    min_single_isq = _require_exact_float(raw["min_single_site_isq"], "min_single_site_isq")
    min_splint_t = _require_exact_float(raw["min_splinted_site_torque_ncm"], "min_splinted_site_torque_ncm")
    min_splint_mean_t = _require_exact_float(raw["min_splinted_mean_torque_ncm"], "min_splinted_mean_torque_ncm")
    min_splint_isq = _require_exact_float(raw["min_splinted_site_isq"], "min_splinted_site_isq")
    min_count = _require_exact_int(raw["min_splinted_implant_count"], "min_splinted_implant_count")
    min_span = _require_exact_float(raw["min_splinted_cross_arch_span_mm"], "min_splinted_cross_arch_span_mm")
    _require_exact_bool(raw["allow_immediate_load_with_parafunction"], "allow_immediate_load_with_parafunction")
    _require_exact_bool(raw["allow_immediate_load_with_major_graft"], "allow_immediate_load_with_major_graft")

    if min_single_t <= 0.0 or max_safe_t <= 0.0 or min_splint_t <= 0.0 or min_splint_mean_t <= 0.0:
        raise PrimaryStabilityLoadingError("thresholds.torque: MUST_BE_POSITIVE")
    if min_single_t > max_safe_t:
        raise PrimaryStabilityLoadingError("thresholds.torque: MIN_SINGLE_EXCEEDS_MAX_SAFE")
    if min_splint_t > min_splint_mean_t:
        raise PrimaryStabilityLoadingError("thresholds.torque: MIN_SPLINTED_EXCEEDS_MEAN_MIN")
    if min_splint_mean_t > max_safe_t:
        raise PrimaryStabilityLoadingError("thresholds.torque: MIN_SPLINTED_MEAN_EXCEEDS_MAX_SAFE")
    if not (1.0 <= min_single_isq <= _MAX_ISQ_SCALE) or not (1.0 <= min_splint_isq <= _MAX_ISQ_SCALE):
        raise PrimaryStabilityLoadingError("thresholds.isq: MUST_BE_IN_1_TO_100")
    if not (2 <= min_count <= _MAX_SITES):
        raise PrimaryStabilityLoadingError("thresholds.min_splinted_implant_count: OUT_OF_RANGE")
    if min_span <= 0.0:
        raise PrimaryStabilityLoadingError("thresholds.min_splinted_cross_arch_span_mm: MUST_BE_POSITIVE")
    return raw


# =============================================================================
# Public Frozen Dataclasses (ZERO hardcoded clinical/vendor defaults)
# =============================================================================


@dataclass(frozen=True)
class SitePrimaryStabilityMeasurement:
    """Clinician-entered intraoperative mechanical primary-stability record for one implant site.

    ``measurement_source`` MUST be one of ``"clinician_torque_wrench"``,
    ``"clinician_rfa_isq"``, or ``"clinician_both"`` (strict F06 ban on CBCT/HU/GV
    inference). Both modalities have mandatory thresholds, so single-modality
    records can be reported but cannot pass.
    """

    site_id: str
    platform_lps: Tuple[float, float, float]
    side: str
    measurement_source: str
    insertion_torque_ncm: Optional[float]
    isq_value: Optional[float]
    has_uncontrolled_parafunction: bool = False
    requires_major_simultaneous_graft: bool = False

    def __post_init__(self) -> None:
        if type(self) is not SitePrimaryStabilityMeasurement:
            raise PrimaryStabilityLoadingError("site: SUBCLASS_FORBIDDEN")
        clean_sid = _guard_identifier(self.site_id, "site_id")
        clean_lps = _coerce_vec3(self.platform_lps, "platform_lps")
        if type(self.side) is not str or self.side not in ALLOWED_SIDES:
            raise PrimaryStabilityLoadingError("side: INVALID_ARCH_SIDE")
        if type(self.measurement_source) is not str or self.measurement_source not in ALLOWED_MEASUREMENT_SOURCES:
            raise PrimaryStabilityLoadingError(
                "measurement_source: F06_OR_UNSUPPORTED_MEASUREMENT_SOURCE"
            )
        clean_torque = (
            None
            if self.insertion_torque_ncm is None
            else _coerce_finite_float(self.insertion_torque_ncm, "insertion_torque_ncm")
        )
        clean_isq = (
            None
            if self.isq_value is None
            else _coerce_finite_float(self.isq_value, "isq_value")
        )
        clean_para = _require_exact_bool(self.has_uncontrolled_parafunction, "has_uncontrolled_parafunction")
        clean_graft = _require_exact_bool(
            self.requires_major_simultaneous_graft, "requires_major_simultaneous_graft"
        )
        object.__setattr__(self, "site_id", clean_sid)
        object.__setattr__(self, "platform_lps", clean_lps)
        object.__setattr__(self, "side", self.side)
        object.__setattr__(self, "measurement_source", self.measurement_source)
        object.__setattr__(self, "insertion_torque_ncm", clean_torque)
        object.__setattr__(self, "isq_value", clean_isq)
        object.__setattr__(self, "has_uncontrolled_parafunction", clean_para)
        object.__setattr__(self, "requires_major_simultaneous_graft", clean_graft)
        _validate_site_raw(self, "site")

    def validate(self) -> None:
        _validate_site_raw(self, "site")


@dataclass(frozen=True)
class ImmediateLoadingThresholds:
    """Explicit immediate-loading protocol acceptance limits (ZERO hardcoded defaults)."""

    min_single_site_torque_ncm: float
    max_safe_torque_ncm: float
    min_single_site_isq: float
    min_splinted_site_torque_ncm: float
    min_splinted_mean_torque_ncm: float
    min_splinted_site_isq: float
    min_splinted_implant_count: int
    min_splinted_cross_arch_span_mm: float
    allow_immediate_load_with_parafunction: bool
    allow_immediate_load_with_major_graft: bool

    def __post_init__(self) -> None:
        if type(self) is not ImmediateLoadingThresholds:
            raise PrimaryStabilityLoadingError("thresholds: SUBCLASS_FORBIDDEN")
        object.__setattr__(
            self,
            "min_single_site_torque_ncm",
            _coerce_finite_float(self.min_single_site_torque_ncm, "min_single_site_torque_ncm"),
        )
        object.__setattr__(
            self,
            "max_safe_torque_ncm",
            _coerce_finite_float(self.max_safe_torque_ncm, "max_safe_torque_ncm"),
        )
        object.__setattr__(
            self,
            "min_single_site_isq",
            _coerce_finite_float(self.min_single_site_isq, "min_single_site_isq"),
        )
        object.__setattr__(
            self,
            "min_splinted_site_torque_ncm",
            _coerce_finite_float(self.min_splinted_site_torque_ncm, "min_splinted_site_torque_ncm"),
        )
        object.__setattr__(
            self,
            "min_splinted_mean_torque_ncm",
            _coerce_finite_float(self.min_splinted_mean_torque_ncm, "min_splinted_mean_torque_ncm"),
        )
        object.__setattr__(
            self,
            "min_splinted_site_isq",
            _coerce_finite_float(self.min_splinted_site_isq, "min_splinted_site_isq"),
        )
        object.__setattr__(
            self,
            "min_splinted_implant_count",
            _coerce_exact_int(self.min_splinted_implant_count, "min_splinted_implant_count"),
        )
        object.__setattr__(
            self,
            "min_splinted_cross_arch_span_mm",
            _coerce_finite_float(self.min_splinted_cross_arch_span_mm, "min_splinted_cross_arch_span_mm"),
        )
        object.__setattr__(
            self,
            "allow_immediate_load_with_parafunction",
            _require_exact_bool(
                self.allow_immediate_load_with_parafunction, "allow_immediate_load_with_parafunction"
            ),
        )
        object.__setattr__(
            self,
            "allow_immediate_load_with_major_graft",
            _require_exact_bool(
                self.allow_immediate_load_with_major_graft, "allow_immediate_load_with_major_graft"
            ),
        )
        _validate_thresholds_raw(self)

    def validate(self) -> None:
        _validate_thresholds_raw(self)


def _compute_loading_core(
    sites_raw: Sequence[Dict[str, object]],
    loading_mode: str,
    th_raw: Dict[str, object],
) -> Dict[str, Any]:
    """Pure analytical core computing aggregates, 3D cross-arch span, and protocol verdict."""
    n_sites = len(sites_raw)
    if loading_mode == "single_unsplinted" and n_sites > 1:
        raise PrimaryStabilityLoadingError("sites: SINGLE_UNSPLINTED_REQUIRES_AT_MOST_ONE_SITE")

    if n_sites == 0:
        return {
            "n_sites": 0,
            "n_torque_measured": 0,
            "n_isq_measured": 0,
            "min_torque_ncm": None,
            "mean_torque_ncm": None,
            "max_torque_ncm": None,
            "min_isq": None,
            "mean_isq": None,
            "cross_arch_span_mm": 0.0,
            "has_left_support": False,
            "has_right_support": False,
            "failure_reasons": ("INCOMPLETE_PRIMARY_STABILITY_DATA",),
            "recommended_protocol_class": "UNKNOWN",
            "status": "UNKNOWN",
            "passed": False,
        }

    torques: List[float] = []
    isqs: List[float] = []
    points: List[Tuple[float, float, float]] = []
    has_left = False
    has_right = False
    any_parafunction = False
    any_major_graft = False

    for sd in sites_raw:
        points.append(sd["platform_lps"])  # type: ignore[arg-type]
        side = sd["side"]
        if side == "left":
            has_left = True
        elif side == "right":
            has_right = True
        if sd["has_uncontrolled_parafunction"] is True:
            any_parafunction = True
        if sd["requires_major_simultaneous_graft"] is True:
            any_major_graft = True

        t_val = sd["insertion_torque_ncm"]
        q_val = sd["isq_value"]

        if t_val is not None:
            torques.append(t_val)  # type: ignore[arg-type]
        if q_val is not None:
            isqs.append(q_val)  # type: ignore[arg-type]

    # Both modalities have mandatory thresholds, independent of source labels.
    complete_torque = len(torques) == n_sites
    any_incomplete = not complete_torque or len(isqs) != n_sites

    min_torque: Optional[float] = _clean_zero(min(torques)) if torques else None
    max_torque: Optional[float] = _clean_zero(max(torques)) if torques else None
    mean_torque: Optional[float] = _safe_mean(torques, "mean_torque_ncm") if torques else None

    min_isq: Optional[float] = _clean_zero(min(isqs)) if isqs else None
    mean_isq: Optional[float] = _safe_mean(isqs, "mean_isq") if isqs else None

    bilateral_full = loading_mode == "splinted_full_arch" and has_left and has_right
    cross_arch_span = 0.0
    for i in range(n_sites):
        pi = points[i]
        for j in range(i + 1, n_sites):
            dist = _safe_dist3(pi, points[j])
            if dist <= _MIN_COINCIDENT_MM:
                raise PrimaryStabilityLoadingError("sites: COINCIDENT_PLATFORMS")
            if bilateral_full and {sites_raw[i]["side"], sites_raw[j]["side"]} != {"left", "right"}:
                continue
            if dist > cross_arch_span:
                cross_arch_span = dist
    cross_arch_span = _clean_zero(cross_arch_span)

    is_splinted = loading_mode in ("splinted_partial_arch", "splinted_full_arch")
    min_site_torque_thr: float = (
        th_raw["min_splinted_site_torque_ncm"] if is_splinted else th_raw["min_single_site_torque_ncm"]  # type: ignore[assignment]
    )
    max_safe_torque_thr: float = th_raw["max_safe_torque_ncm"]  # type: ignore[assignment]
    min_site_isq_thr: float = (
        th_raw["min_splinted_site_isq"] if is_splinted else th_raw["min_single_site_isq"]  # type: ignore[assignment]
    )
    min_splinted_mean_thr: float = th_raw["min_splinted_mean_torque_ncm"]  # type: ignore[assignment]
    min_splinted_count_thr: int = th_raw["min_splinted_implant_count"]  # type: ignore[assignment]
    min_splinted_span_thr: float = th_raw["min_splinted_cross_arch_span_mm"]  # type: ignore[assignment]
    allow_para: bool = th_raw["allow_immediate_load_with_parafunction"]  # type: ignore[assignment]
    allow_graft: bool = th_raw["allow_immediate_load_with_major_graft"]  # type: ignore[assignment]

    # Collect failure reasons in strict canonical order (100% site-permutation invariant)
    reasons: List[str] = []
    if min_torque is not None and min_torque < min_site_torque_thr - _boundary_tol(min_site_torque_thr):
        reasons.append("INSUFFICIENT_PRIMARY_TORQUE")
    if max_torque is not None and max_torque > max_safe_torque_thr + _boundary_tol(max_safe_torque_thr):
        reasons.append("EXCESSIVE_INSERTION_TORQUE_COMPRESSION")
    if min_isq is not None and min_isq < min_site_isq_thr - _boundary_tol(min_site_isq_thr):
        reasons.append("INSUFFICIENT_ISQ_STABILITY")
    if is_splinted:
        if (
            complete_torque and mean_torque is not None
            and mean_torque < min_splinted_mean_thr - _boundary_tol(min_splinted_mean_thr)
        ):
            reasons.append("SPLINTED_MEAN_TORQUE_INSUFFICIENT")
        if n_sites < min_splinted_count_thr:
            reasons.append("INSUFFICIENT_SPLINTED_IMPLANT_COUNT")
        if cross_arch_span < min_splinted_span_thr - _boundary_tol(min_splinted_span_thr):
            reasons.append("CROSS_ARCH_SPLINT_SPAN_INSUFFICIENT")
    if loading_mode == "splinted_full_arch" and not (has_left and has_right):
        reasons.append("MISSING_BILATERAL_SPLINT_SUPPORT")
    if loading_mode == "splinted_full_arch" and not _has_support_area(points):
        reasons.append("DEGENERATE_FULL_ARCH_SUPPORT")
    if any_parafunction and not allow_para:
        reasons.append("PARAFUNCTION_CONTRAINDICATION")
    if any_major_graft and not allow_graft:
        reasons.append("MAJOR_GRAFT_CONTRAINDICATION")
    if any_incomplete:
        reasons.append("INCOMPLETE_PRIMARY_STABILITY_DATA")

    reasons_tuple = tuple(reasons)
    hard_failures = [r for r in reasons_tuple if r != "INCOMPLETE_PRIMARY_STABILITY_DATA"]
    if not reasons_tuple:
        status = "PASS"
        protocol_class = "IMMEDIATE_LOADING_CANDIDATE"
        passed = True
    elif not hard_failures:
        status = "UNKNOWN"
        protocol_class = "UNKNOWN"
        passed = False
    else:
        status = "FAIL"
        protocol_class = "DELAYED_TWO_STAGE_RECOMMENDED"
        passed = False

    return {
        "n_sites": n_sites,
        "n_torque_measured": len(torques),
        "n_isq_measured": len(isqs),
        "min_torque_ncm": min_torque,
        "mean_torque_ncm": mean_torque,
        "max_torque_ncm": max_torque,
        "min_isq": min_isq,
        "mean_isq": mean_isq,
        "cross_arch_span_mm": cross_arch_span,
        "has_left_support": has_left,
        "has_right_support": has_right,
        "failure_reasons": reasons_tuple,
        "recommended_protocol_class": protocol_class,
        "status": status,
        "passed": passed,
    }


def _validate_qc_raw(obj: object) -> Dict[str, object]:
    """Full self-verification of PrimaryStabilityLoadingQC directly from raw __dict__."""
    try:
        raw = _validate_strict_dataclass_dict(
            obj,
            _QC_FIELDS,
            label="qc",
            expected_type=PrimaryStabilityLoadingQC,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingError(str(exc)) from None

    _guard_identifier(raw["case_id"], "case_id")

    loading_mode = raw["loading_mode"]
    if type(loading_mode) is not str or loading_mode not in ALLOWED_LOADING_MODES:
        raise PrimaryStabilityLoadingError("loading_mode: INVALID_LOADING_MODE")

    th_raw = _validate_thresholds_raw(raw["thresholds"])

    raw_sites = raw["sites"]
    if type(raw_sites) is not tuple or len(raw_sites) > _MAX_SITES:
        raise PrimaryStabilityLoadingError("sites: INVALID_TUPLE")

    sites_raw: List[Dict[str, object]] = []
    seen_norm_ids: set[str] = set()
    for idx, site_obj in enumerate(raw_sites):
        sd = _validate_site_raw(site_obj, f"sites[{idx}]")
        norm_key = _canonical_dup_key(sd["site_id"])  # type: ignore[arg-type]
        if norm_key in seen_norm_ids:
            raise PrimaryStabilityLoadingError("sites: DUPLICATE_SITE_ID")
        seen_norm_ids.add(norm_key)
        sites_raw.append(sd)

    # Validate closed failure reasons & safety stamps
    try:
        reasons = _validate_closed_failure_reasons(
            raw["failure_reasons"],
            PRIMARY_STABILITY_FAILURE_REASON_SET,
            field_name="failure_reasons",
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingError(str(exc)) from None

    status = raw["status"]
    if type(status) is not str or status not in ALLOWED_STATUSES:
        raise PrimaryStabilityLoadingError("status: INVALID_STATUS")

    protocol_class = raw["recommended_protocol_class"]
    if type(protocol_class) is not str or protocol_class not in ALLOWED_PROTOCOL_CLASSES:
        raise PrimaryStabilityLoadingError("recommended_protocol_class: INVALID_PROTOCOL_CLASS")

    passed = _require_exact_bool(raw["passed"], "passed")
    if type(raw["frame"]) is not str or raw["frame"] != "CBCT_LPS":
        raise PrimaryStabilityLoadingError("frame: MUST_BE_CBCT_LPS")
    if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
        raise PrimaryStabilityLoadingError("evidence_tier: MUST_BE_ESTIMATED")
    if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
        raise PrimaryStabilityLoadingError("review_mode: MUST_BE_DRAFT_AI")
    if raw["requires_doctor_confirmation"] is not True:
        raise PrimaryStabilityLoadingError("requires_doctor_confirmation: MUST_BE_TRUE")
    if raw["phi_free"] is not True:
        raise PrimaryStabilityLoadingError("phi_free: MUST_BE_TRUE")
    if raw["clinician_measured_only"] is not True:
        raise PrimaryStabilityLoadingError("clinician_measured_only: MUST_BE_TRUE")

    # Independent full recomputation of every aggregate & verdict
    exp = _compute_loading_core(sites_raw, loading_mode, th_raw)

    for ikey in ("n_sites", "n_torque_measured", "n_isq_measured"):
        actual_i = _require_exact_int(raw[ikey], ikey)
        if actual_i != exp[ikey]:
            raise PrimaryStabilityLoadingError(f"{ikey}: MISMATCH_RECOMPUTED")

    for bkey in ("has_left_support", "has_right_support"):
        actual_b = _require_exact_bool(raw[bkey], bkey)
        if actual_b is not exp[bkey]:
            raise PrimaryStabilityLoadingError(f"{bkey}: MISMATCH_RECOMPUTED")

    for opt_key in ("min_torque_ncm", "mean_torque_ncm", "max_torque_ncm", "min_isq", "mean_isq"):
        actual_v = raw[opt_key]
        exp_v = exp[opt_key]
        if exp_v is None:
            if actual_v is not None:
                raise PrimaryStabilityLoadingError(f"{opt_key}: MUST_BE_NONE")
        else:
            af = _require_exact_float(actual_v, opt_key)
            if not _float_matches(af, exp_v):
                raise PrimaryStabilityLoadingError(f"{opt_key}: MISMATCH_RECOMPUTED")

    actual_span = _require_exact_float(raw["cross_arch_span_mm"], "cross_arch_span_mm")
    if actual_span < 0.0 or not _float_matches(actual_span, exp["cross_arch_span_mm"]):
        raise PrimaryStabilityLoadingError("cross_arch_span_mm: MISMATCH_RECOMPUTED")

    if (
        reasons != exp["failure_reasons"]
        or protocol_class != exp["recommended_protocol_class"]
        or status != exp["status"]
        or passed is not exp["passed"]
    ):
        raise PrimaryStabilityLoadingError("verdict: STATUS_OR_PROTOCOL_MISMATCH_RECOMPUTED")

    return raw


@dataclass(frozen=True)
class PrimaryStabilityLoadingQC:
    """Self-verifying, immutable Immediate-Loading Primary Stability & Splinting QC result."""

    case_id: str
    loading_mode: str
    sites: Tuple[SitePrimaryStabilityMeasurement, ...]
    thresholds: ImmediateLoadingThresholds
    n_sites: int
    n_torque_measured: int
    n_isq_measured: int
    min_torque_ncm: Optional[float]
    mean_torque_ncm: Optional[float]
    max_torque_ncm: Optional[float]
    min_isq: Optional[float]
    mean_isq: Optional[float]
    cross_arch_span_mm: float
    has_left_support: bool
    has_right_support: bool
    recommended_protocol_class: str
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    frame: str = "CBCT_LPS"
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True
    clinician_measured_only: bool = True

    def __post_init__(self) -> None:
        if type(self) is not PrimaryStabilityLoadingQC:
            raise PrimaryStabilityLoadingError("qc: SUBCLASS_FORBIDDEN")
        _validate_qc_raw(self)

    def validate(self) -> None:
        _validate_qc_raw(self)


def evaluate_primary_stability_loading_qc(
    sites: Sequence[SitePrimaryStabilityMeasurement],
    *,
    loading_mode: str,
    thresholds: ImmediateLoadingThresholds,
    case_id: str = "LOD-46",
) -> PrimaryStabilityLoadingQC:
    """Evaluate clinician-entered primary stability and cross-arch splinting loading-protocol QC.

    Parameters
    ----------
    sites:
        Exact ``list`` or ``tuple`` of :class:`SitePrimaryStabilityMeasurement` records
        (strictly clinician-entered torque/ISQ — zero CBCT/HU inference).
    loading_mode:
        One of ``"single_unsplinted"``, ``"splinted_partial_arch"``, or ``"splinted_full_arch"``.
    thresholds:
        Explicit caller-supplied :class:`ImmediateLoadingThresholds` (no defaults).
    case_id:
        Clean PHI-free, F06-free technical case identifier (default ``"LOD-46"``).
    """
    clean_case_id = _guard_identifier(case_id, "case_id")

    if type(loading_mode) is not str or loading_mode not in ALLOWED_LOADING_MODES:
        raise PrimaryStabilityLoadingError("loading_mode: INVALID_LOADING_MODE")

    th_raw = _validate_thresholds_raw(thresholds)

    if type(sites) not in (list, tuple):
        raise PrimaryStabilityLoadingError("sites: INVALID_SEQUENCE_TYPE")
    if len(sites) > _MAX_SITES:
        raise PrimaryStabilityLoadingError("sites: EXCEEDS_MAX_COUNT")

    validated_sites: List[SitePrimaryStabilityMeasurement] = []
    sites_raw: List[Dict[str, object]] = []
    seen_norm_ids: set[str] = set()
    for idx, site_obj in enumerate(sites):
        sd = _validate_site_raw(site_obj, f"sites[{idx}]")
        norm_key = _canonical_dup_key(sd["site_id"])  # type: ignore[arg-type]
        if norm_key in seen_norm_ids:
            raise PrimaryStabilityLoadingError("sites: DUPLICATE_SITE_ID")
        seen_norm_ids.add(norm_key)
        validated_sites.append(site_obj)
        sites_raw.append(sd)

    core = _compute_loading_core(sites_raw, loading_mode, th_raw)
    qc = PrimaryStabilityLoadingQC(
        case_id=clean_case_id,
        loading_mode=loading_mode,
        sites=tuple(validated_sites),
        thresholds=thresholds,
        n_sites=core["n_sites"],
        n_torque_measured=core["n_torque_measured"],
        n_isq_measured=core["n_isq_measured"],
        min_torque_ncm=core["min_torque_ncm"],
        mean_torque_ncm=core["mean_torque_ncm"],
        max_torque_ncm=core["max_torque_ncm"],
        min_isq=core["min_isq"],
        mean_isq=core["mean_isq"],
        cross_arch_span_mm=core["cross_arch_span_mm"],
        has_left_support=core["has_left_support"],
        has_right_support=core["has_right_support"],
        recommended_protocol_class=core["recommended_protocol_class"],
        status=core["status"],
        passed=core["passed"],
        failure_reasons=core["failure_reasons"],
    )
    # Verify final nested dict structure is clean via module-load-bound payload guard
    try:
        _validate_clean_nested_payload(
            {
                "case_id": qc.case_id,
                "loading_mode": qc.loading_mode,
                "site_ids": [s.site_id for s in qc.sites],
                "failure_reasons": list(qc.failure_reasons),
            },
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except _PhiF06GuardError as exc:
        raise PrimaryStabilityLoadingError(str(exc)) from None
    return qc
