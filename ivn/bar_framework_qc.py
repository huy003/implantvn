"""V2-159: All-on-X Implant-Supported Milled Bar / Hybrid Framework Flexural Stiffness,
Sheffield Passive-Fit Gap & Coping Wall QC (BSP-M7-15).

RESEARCH ONLY — NOT FOR CLINICAL USE.

Design & governance invariants:
- Pure Euler-Bernoulli beam mechanics (rectangular & elliptical cross-sections) and
  coping/Sheffield passive-fit geometry in LPS (mm / um / GPa / MPa / N).
- ZERO hardcoded clinical or vendor defaults: all material moduli, yield strengths,
  loads, and acceptance limits are mandatory explicit caller inputs.
- Exact SE(3) 1000 mm rigid-transform invariance (< 1e-11), coping/segment permutation
  invariance, and scale-aware ULP boundary tolerance ``1e-9 * max(1.0, abs(thr))``.
- Reuses canonical ``ivn.phi_f06_guard`` directly via module-load immutable bindings
  plus a local zero-echo check for glued F06 markers.
- Scaled-norm safe on ``1e200`` and subnormal ``1e-320`` axis vectors; recursively rejects
  ``bool`` / ``np.bool_`` / ``UserList`` / ``deque`` / ``10**400`` / ``NaN`` / ``Inf`` /
  subclassed scalars & strings; rejects NFC/NFD/NFKC duplicate ``site_id`` / ``segment_id``.
- Python 3.9+ AST clean (``from __future__ import annotations``).
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields as _dc_fields
import math as _math_mod
import re
from sys import float_info
import unicodedata as _unicodedata_mod
from typing import Any, Final, FrozenSet, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from ivn.ap_spread_qc import _convex_hull_ccw
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "BarFrameworkQCError",
    "BAR_FRAMEWORK_ALLOWED_STATUSES",
    "BAR_FRAMEWORK_ALLOWED_SHAPES",
    "BAR_FRAMEWORK_FAILURE_REASON_ORDER",
    "BAR_FRAMEWORK_ALLOWED_FAILURE_REASONS",
    "BarMaterialSpec",
    "BarCopingNodeSpec",
    "BarSpanSegmentSpec",
    "BarFrameworkThresholds",
    "BarCopingCheck",
    "BarSegmentMechanics",
    "BarFrameworkQC",
    "evaluate_bar_framework_qc",
]

# Module-load immutable bindings so post-import monkeypatching cannot bypass guards or math.
_ISFINITE = _math_mod.isfinite
_HYPOT = _math_mod.hypot
_PI = _math_mod.pi
_NORMALIZE = _unicodedata_mod.normalize

_VALIDATE_CLEAN_ID = validate_clean_identifier
_VALIDATE_STRICT_DC = validate_strict_dataclass_dict
_VALIDATE_CLOSED_REASONS = validate_closed_failure_reasons


class BarFrameworkQCError(ValueError):
    """Fail-closed domain or validation error for milled bar framework QC."""


BAR_FRAMEWORK_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL"})

BAR_FRAMEWORK_ALLOWED_SHAPES: FrozenSet[str] = frozenset({"rectangular", "elliptical"})

BAR_FRAMEWORK_FAILURE_REASON_ORDER: Tuple[str, ...] = (
    "CROSS_SECTION_AREA_TOO_SMALL",
    "SECTION_MODULUS_TOO_SMALL",
    "INTER_IMPLANT_SPAN_EXCEEDED",
    "CANTILEVER_SPAN_EXCEEDED",
    "CANTILEVER_RATIO_EXCEEDED",
    "BENDING_STRESS_SAFETY_VIOLATION",
    "SHEFFIELD_PASSIVE_GAP_EXCEEDED",
    "COPING_COLLAR_WALL_TOO_THIN",
    "BEAM_DEFLECTION_EXCEEDED",
)

BAR_FRAMEWORK_ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(BAR_FRAMEWORK_FAILURE_REASON_ORDER)

_MAX_COPINGS: int = 256
_MAX_SEGMENTS: int = 256
_MAX_CONTAINER_NODES: int = 100_000
_MAX_COORD_MM: float = 1e9
_MAX_DIR_MAG: float = 1e305
_MAX_METRIC_MAG: float = 1e12
_MIN_SPAN_LEN_MM: float = 1e-6
_UNIT_NORM_TOL: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9
_METRIC_MATCH_REL_TOL: float = 1e-9

_EXACT_REAL_SCALAR_TYPES = (
    int,
    float,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.float16,
    np.float32,
    np.float64,
)


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _canonical_dup_key(text: str) -> str:
    return _NORMALIZE("NFKC", _NORMALIZE("NFC", text)).casefold()


# Preserve the separator-stripped checks, but inspect lowercase compounds before
# case folding or joining words (e.g. ARCH-U1, thu_nghiem_1).
_GLUED_F06: Final = re.compile(r"sitehu|d[1-5]bone")
_BAR_ID_MARKER: Final = re.compile(
    r"(?:0x)?(?:00(?:02|08|10|12|16|18|20|28|32|38|40|42)|3006)[\W_]*(?:0x)?[0-9a-f]{4}"
    r"|(?-i:(?<![A-Za-z])(?!(?:[cknpt]|arc)hu(?![a-z]))[a-z]{2,}(?:hu|gv)(?:[\s_.-]*\d+|(?![a-z])))",
    re.IGNORECASE,
)


def _validate_bar_identifier(
    value: Any, *, field_name: str, _validate=_VALIDATE_CLEAN_ID, _normalize=_NORMALIZE,
    _raw=_BAR_ID_MARKER.search, _glued=_GLUED_F06.search,
) -> str:
    """Bind both searches at import for construction and independent Slicer replay."""
    clean = _validate(value, field_name=field_name)
    normalized = _normalize("NFKC", clean)
    compact = "".join(ch for ch in normalized.casefold() if ch.isalnum())
    if _raw(normalized) or _glued(compact):
        raise PhiF06GuardError("FORBIDDEN_F06_MARKER")
    return clean


def _validate_clean_id_domain(value: Any, field_name: str, *, _validate=_validate_bar_identifier) -> str:
    try:
        return _validate(value, field_name=field_name)
    except PhiF06GuardError as exc:
        raise BarFrameworkQCError(str(exc)) from None


def _coerce_strict_float(
    value: Any,
    label: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_METRIC_MAG,
    exact_plain_float: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise BarFrameworkQCError(f"{label}: boolean or None is not allowed")
    if exact_plain_float:
        if type(value) is not float:
            raise BarFrameworkQCError(f"{label}: expected exact plain float")
        out = value
    else:
        if type(value) is np.ndarray:
            if value.ndim != 0 or value.dtype == bool or value.dtype.kind == "b":
                raise BarFrameworkQCError(f"{label}: expected scalar finite real number")
            value = value.item()
            if isinstance(value, (bool, np.bool_)):
                raise BarFrameworkQCError(f"{label}: boolean scalar is not allowed")
        if type(value) not in _EXACT_REAL_SCALAR_TYPES:
            raise BarFrameworkQCError(f"{label}: expected standard finite real scalar")
        try:
            out = float(value)
        except (OverflowError, ValueError, TypeError):
            raise BarFrameworkQCError(f"{label}: numeric value out of float64 range") from None
    if not _ISFINITE(out) or abs(out) > max_abs:
        raise BarFrameworkQCError(f"{label}: non-finite or out-of-range float")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise BarFrameworkQCError(f"{label}: value outside valid domain")
    return 0.0 if out == 0.0 else out


def _iter_bounded_items(seq: Any, label: str, max_items: int, counter: List[int]) -> List[Any]:
    counter[0] += 1
    if counter[0] > _MAX_CONTAINER_NODES:
        raise BarFrameworkQCError(f"{label}: container traversal limit exceeded")
    if seq is None or isinstance(
        seq, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset, np.ma.MaskedArray)
    ):
        raise BarFrameworkQCError(f"{label}: expected ordered sequence")
    if type(seq) is np.ndarray:
        if seq.ndim == 0 or seq.dtype == bool or seq.dtype.kind == "b":
            raise BarFrameworkQCError(f"{label}: boolean or 0-D array is not allowed")
        if len(seq) > max_items:
            raise BarFrameworkQCError(f"{label}: sequence length exceeds bound")
        return list(seq)
    if not isinstance(seq, Iterable):
        raise BarFrameworkQCError(f"{label}: expected iterable sequence")
    out: List[Any] = []
    for item in seq:
        counter[0] += 1
        if counter[0] > _MAX_CONTAINER_NODES or len(out) >= max_items:
            raise BarFrameworkQCError(f"{label}: sequence exceeds maximum bound")
        out.append(item)
    return out


def _coerce_vec3(
    value: Any,
    label: str,
    *,
    max_abs: float = _MAX_COORD_MM,
    exact_plain_tuple: bool = False,
) -> Tuple[float, float, float]:
    if exact_plain_tuple:
        if type(value) is not tuple or len(value) != 3:
            raise BarFrameworkQCError(f"{label}: expected 3-tuple of exact plain floats")
        return (
            _coerce_strict_float(value[0], f"{label}[0]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
            _coerce_strict_float(value[1], f"{label}[1]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
            _coerce_strict_float(value[2], f"{label}[2]", allow_negative=True, max_abs=max_abs, exact_plain_float=True),
        )
    counter = [0]
    items = _iter_bounded_items(value, label, 3, counter)
    if len(items) != 3:
        raise BarFrameworkQCError(f"{label}: expected 3-element vector")
    return (
        _coerce_strict_float(items[0], f"{label}[0]", allow_negative=True, max_abs=max_abs),
        _coerce_strict_float(items[1], f"{label}[1]", allow_negative=True, max_abs=max_abs),
        _coerce_strict_float(items[2], f"{label}[2]", allow_negative=True, max_abs=max_abs),
    )


def _scaled_norm3(x: float, y: float, z: float) -> float:
    m = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(m) or m == 0.0:
        return 0.0
    sn = _HYPOT(x / m, y / m, z / m)
    prod = m * sn
    return prod if _ISFINITE(prod) else _math_mod.inf


def _normalize_vec3_scaled(value: Any, label: str) -> Tuple[float, float, float]:
    x, y, z = _coerce_vec3(value, label, max_abs=_MAX_DIR_MAG)
    m = max(abs(x), abs(y), abs(z))
    if not _ISFINITE(m) or m == 0.0:
        raise BarFrameworkQCError(f"{label}: zero-length direction vector")
    sx, sy, sz = x / m, y / m, z / m
    sn = _HYPOT(sx, sy, sz)
    if not _ISFINITE(sn) or sn <= 0.0:
        raise BarFrameworkQCError(f"{label}: non-finite direction norm")
    ux, uy, uz = sx / sn, sy / sn, sz / sn
    return (
        0.0 if ux == 0.0 else ux,
        0.0 if uy == 0.0 else uy,
        0.0 if uz == 0.0 else uz,
    )


def _check_unit_vec3(value: Any, label: str) -> Tuple[float, float, float]:
    vec = _coerce_vec3(value, label, max_abs=2.0, exact_plain_tuple=True)
    nrm = _scaled_norm3(*vec)
    if not _ISFINITE(nrm) or abs(nrm - 1.0) > _UNIT_NORM_TOL:
        raise BarFrameworkQCError(f"{label}: expected unit-length 3-D vector")
    return vec


_Point = Tuple[float, float, float]


def _support_geometry(
    platforms: Sequence[_Point], axes: Sequence[_Point], terminals: Sequence[int],
) -> Tuple[float, float]:
    """Projected hull area and AP depth in the estimated occlusal plane.

    The two terminal copings define the posterior line. Project perpendicular
    to the mean coping axis and measure the greatest distance from this line.
    This uses neither site names nor a fixed world axis.
    """
    if len(terminals) != 2 or len(platforms) < 3:
        raise BarFrameworkQCError("cannot identify a bilateral terminal support line")
    normal = np.mean(axes, axis=0)
    norm = _HYPOT(*normal)
    if not _ISFINITE(norm) or norm <= _UNIT_NORM_TOL:
        raise BarFrameworkQCError("undefined mean coping axis")
    normal /= norm
    left, right = terminals
    offsets = np.asarray(platforms) - platforms[left]
    anterior = np.cross(normal, offsets[right])
    baseline = _HYPOT(*anterior)
    if not _ISFINITE(baseline) or baseline < _MIN_SPAN_LEN_MM:
        raise BarFrameworkQCError("degenerate projected terminal support line")
    anterior /= baseline
    lateral = np.cross(anterior, normal)
    projected = [(float(p @ lateral), float(p @ anterior)) for p in offsets]
    for i, p in enumerate(projected):
        if any(_math_mod.dist(p, prev) < _MIN_SPAN_LEN_MM for prev in projected[:i]):
            raise BarFrameworkQCError("coincident projected coping platforms")
    _, area = _convex_hull_ccw(projected)
    spread = max(abs(y) for _, y in projected)
    if not (_ISFINITE(area) and area > 0.0 and _ISFINITE(spread) and spread >= _MIN_SPAN_LEN_MM):
        raise BarFrameworkQCError("degenerate support polygon or AP spread")
    return area, spread


def _check_supports(
    copings: Sequence[BarCopingNodeSpec], segments: Sequence[BarSpanSegmentSpec],
) -> Tuple[float, float]:
    """Require shared LPS vertices and one connected set of fixed supports."""
    platforms = [c.platform_lps for c in copings]
    index = {point: i for i, point in enumerate(platforms)}
    if len(index) != len(platforms):
        raise BarFrameworkQCError("coincident coping platforms")
    neighbors = [set() for _ in platforms]
    for span in segments:
        start, end = index.get(span.start_lps), index.get(span.end_lps)
        if start is None or (end is None) != span.is_cantilever:
            raise BarFrameworkQCError("span endpoints inconsistent with coping supports")
        if end is not None:
            neighbors[start].add(end)
            neighbors[end].add(start)
    visited = set()
    pending = {0}
    while pending:
        node = pending.pop()
        visited.add(node)
        pending.update(neighbors[node] - visited)
    if len(visited) != len(platforms):
        raise BarFrameworkQCError("disconnected coping supports")
    terminals = [i for i, adjacent in enumerate(neighbors) if len(adjacent) == 1]
    return _support_geometry(platforms, [c.axis_lps for c in copings], terminals)


class _Mechanics(NamedTuple):
    span_length_mm: float
    slenderness_ratio: float
    cross_section_area_mm2: float
    second_moment_mm4: float
    section_modulus_mm3: float
    deflection_index_mm_per_gpa: float
    max_bending_moment_n_mm: float
    max_bending_stress_mpa: float
    bending_stress_ratio: float
    max_deflection_um: float


def _compute_segment_mechanics(
    spec: BarSpanSegmentSpec,
    material: BarMaterialSpec,
) -> _Mechanics:
    """Compute exact Euler-Bernoulli mechanics for one bar span segment.

    Returns ``(span_len_mm, slenderness, area_mm2, i_xx_mm4, z_xx_mm3,
    deflection_index_mm_per_gpa, max_moment_n_mm, max_stress_mpa, stress_ratio, deflection_um)``.
    """
    dx = spec.end_lps[0] - spec.start_lps[0]
    dy = spec.end_lps[1] - spec.start_lps[1]
    dz = spec.end_lps[2] - spec.start_lps[2]
    span_len = _scaled_norm3(dx, dy, dz)
    if not _ISFINITE(span_len) or span_len < _MIN_SPAN_LEN_MM:
        raise BarFrameworkQCError("bar segment endpoints must be distinct (>= 1e-6 mm)")

    b = spec.width_mm
    h = spec.height_mm
    load_n = spec.design_load_n
    if load_n < float_info.min:
        raise BarFrameworkQCError("beam load underflow")
    e_gpa = material.elastic_modulus_gpa
    e_mpa = e_gpa * 1000.0
    yield_mpa = material.yield_strength_mpa

    if material.cross_section_shape == "rectangular":
        area = b * h
        i_xx = (b * (h ** 3)) / 12.0
        z_xx = (b * (h ** 2)) / 6.0
    elif material.cross_section_shape == "elliptical":
        area = (_PI * b * h) / 4.0
        i_xx = (_PI * b * (h ** 3)) / 64.0
        z_xx = (_PI * b * (h ** 2)) / 32.0
    else:
        raise BarFrameworkQCError("unsupported cross_section_shape")

    rigidity = e_gpa * i_xx
    divisor = (3.0 if spec.is_cantilever else 192.0) * e_mpa * i_xx
    if not all(_ISFINITE(v) and v > 0.0 for v in (h, i_xx, z_xx, rigidity, divisor, yield_mpa)):
        raise BarFrameworkQCError("invalid or underflowed beam denominator")
    slenderness = span_len / h
    defl_idx = (span_len ** 3) / rigidity
    delta_mm = (load_n * (span_len ** 3)) / divisor

    if spec.is_cantilever:
        max_moment = load_n * span_len
    else:
        max_moment = (load_n * span_len) / 8.0

    max_stress_mpa = max_moment / z_xx
    stress_ratio = max_stress_mpa / yield_mpa
    delta_um = delta_mm * 1000.0

    vals = _Mechanics(span_len, slenderness, area, i_xx, z_xx, defl_idx, max_moment, max_stress_mpa, stress_ratio, delta_um)
    if not all(_ISFINITE(v) and v > 0.0 for v in vals):
        raise BarFrameworkQCError("non-finite or underflowed bar mechanics metric")
    return vals


# =============================================================================
# Public frozen dataclasses
# =============================================================================


@dataclass(frozen=True)
class BarMaterialSpec:
    """Explicit caller-supplied framework material elastic modulus, yield strength & cross-section shape."""

    material_code: str
    elastic_modulus_gpa: float
    yield_strength_mpa: float
    cross_section_shape: str = "rectangular"

    def __post_init__(self) -> None:
        code = _validate_clean_id_domain(self.material_code, "material_code")
        e_gpa = _coerce_strict_float(self.elastic_modulus_gpa, "elastic_modulus_gpa", allow_zero=False, max_abs=1e6)
        y_mpa = _coerce_strict_float(self.yield_strength_mpa, "yield_strength_mpa", allow_zero=False, max_abs=1e6)
        if type(self.cross_section_shape) is not str or self.cross_section_shape not in BAR_FRAMEWORK_ALLOWED_SHAPES:
            raise BarFrameworkQCError("cross_section_shape: must be 'rectangular' or 'elliptical'")
        object.__setattr__(self, "material_code", code)
        object.__setattr__(self, "elastic_modulus_gpa", e_gpa)
        object.__setattr__(self, "yield_strength_mpa", y_mpa)
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _MAT_FIELDS, label="material", expected_type=BarMaterialSpec)
        except PhiF06GuardError as exc:
            raise BarFrameworkQCError(str(exc)) from None
        _validate_clean_id_domain(raw["material_code"], "material_code")
        _coerce_strict_float(
            raw["elastic_modulus_gpa"], "elastic_modulus_gpa", allow_zero=False, max_abs=1e6, exact_plain_float=True
        )
        _coerce_strict_float(
            raw["yield_strength_mpa"], "yield_strength_mpa", allow_zero=False, max_abs=1e6, exact_plain_float=True
        )
        shape = raw["cross_section_shape"]
        if type(shape) is not str or shape not in BAR_FRAMEWORK_ALLOWED_SHAPES:
            raise BarFrameworkQCError("cross_section_shape: must be 'rectangular' or 'elliptical'")


@dataclass(frozen=True)
class BarCopingNodeSpec:
    """Implant coping interface specification (radial collar wall & Sheffield passive-fit lift gap)."""

    site_id: str
    platform_lps: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    coping_outer_radius_mm: float
    screw_channel_radius_mm: float
    sheffield_passive_gap_um: float

    def __post_init__(self) -> None:
        clean_id = _validate_clean_id_domain(self.site_id, "site_id")
        plat = _coerce_vec3(self.platform_lps, "platform_lps", max_abs=_MAX_COORD_MM)
        axis = _normalize_vec3_scaled(self.axis_lps, "axis_lps")
        r_out = _coerce_strict_float(self.coping_outer_radius_mm, "coping_outer_radius_mm", allow_zero=False, max_abs=50.0)
        r_sc = _coerce_strict_float(self.screw_channel_radius_mm, "screw_channel_radius_mm", allow_zero=True, max_abs=50.0)
        if r_sc >= r_out:
            raise BarFrameworkQCError("screw_channel_radius_mm must be strictly less than coping_outer_radius_mm")
        gap = _coerce_strict_float(self.sheffield_passive_gap_um, "sheffield_passive_gap_um", allow_zero=True, max_abs=1e6)
        object.__setattr__(self, "site_id", clean_id)
        object.__setattr__(self, "platform_lps", plat)
        object.__setattr__(self, "axis_lps", axis)
        object.__setattr__(self, "coping_outer_radius_mm", r_out)
        object.__setattr__(self, "screw_channel_radius_mm", r_sc)
        object.__setattr__(self, "sheffield_passive_gap_um", gap)
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _COPING_SPEC_FIELDS, label="coping_spec", expected_type=BarCopingNodeSpec)
        except PhiF06GuardError as exc:
            raise BarFrameworkQCError(str(exc)) from None
        _validate_clean_id_domain(raw["site_id"], "site_id")
        _coerce_vec3(raw["platform_lps"], "platform_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        _check_unit_vec3(raw["axis_lps"], "axis_lps")
        r_out = _coerce_strict_float(
            raw["coping_outer_radius_mm"], "coping_outer_radius_mm", allow_zero=False, max_abs=50.0, exact_plain_float=True
        )
        r_sc = _coerce_strict_float(
            raw["screw_channel_radius_mm"], "screw_channel_radius_mm", allow_zero=True, max_abs=50.0, exact_plain_float=True
        )
        if r_sc >= r_out:
            raise BarFrameworkQCError("screw_channel_radius_mm must be strictly less than coping_outer_radius_mm")
        _coerce_strict_float(
            raw["sheffield_passive_gap_um"], "sheffield_passive_gap_um", allow_zero=True, max_abs=1e6, exact_plain_float=True
        )


@dataclass(frozen=True)
class BarSpanSegmentSpec:
    """Fixed span or cantilever in LPS. Start is a platform, end is free only for a cantilever."""

    segment_id: str
    start_lps: Tuple[float, float, float]
    end_lps: Tuple[float, float, float]
    is_cantilever: bool
    width_mm: float
    height_mm: float
    design_load_n: float

    def __post_init__(self) -> None:
        clean_id = _validate_clean_id_domain(self.segment_id, "segment_id")
        p0 = _coerce_vec3(self.start_lps, "start_lps", max_abs=_MAX_COORD_MM)
        p1 = _coerce_vec3(self.end_lps, "end_lps", max_abs=_MAX_COORD_MM)
        span = _scaled_norm3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        if not _ISFINITE(span) or span < _MIN_SPAN_LEN_MM:
            raise BarFrameworkQCError("start_lps and end_lps must be distinct (>= 1e-6 mm)")
        if type(self.is_cantilever) is not bool:
            raise BarFrameworkQCError("is_cantilever: expected exact plain bool")
        w = _coerce_strict_float(self.width_mm, "width_mm", allow_zero=False, max_abs=100.0)
        h = _coerce_strict_float(self.height_mm, "height_mm", allow_zero=False, max_abs=100.0)
        load_n = _coerce_strict_float(self.design_load_n, "design_load_n", allow_zero=False, max_abs=1e6)
        object.__setattr__(self, "segment_id", clean_id)
        object.__setattr__(self, "start_lps", p0)
        object.__setattr__(self, "end_lps", p1)
        object.__setattr__(self, "width_mm", w)
        object.__setattr__(self, "height_mm", h)
        object.__setattr__(self, "design_load_n", load_n)
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _SEG_SPEC_FIELDS, label="segment_spec", expected_type=BarSpanSegmentSpec)
        except PhiF06GuardError as exc:
            raise BarFrameworkQCError(str(exc)) from None
        _validate_clean_id_domain(raw["segment_id"], "segment_id")
        p0 = _coerce_vec3(raw["start_lps"], "start_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        p1 = _coerce_vec3(raw["end_lps"], "end_lps", max_abs=_MAX_COORD_MM, exact_plain_tuple=True)
        span = _scaled_norm3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        if not _ISFINITE(span) or span < _MIN_SPAN_LEN_MM:
            raise BarFrameworkQCError("start_lps and end_lps must be distinct (>= 1e-6 mm)")
        if type(raw["is_cantilever"]) is not bool:
            raise BarFrameworkQCError("is_cantilever: expected exact plain bool")
        _coerce_strict_float(raw["width_mm"], "width_mm", allow_zero=False, max_abs=100.0, exact_plain_float=True)
        _coerce_strict_float(raw["height_mm"], "height_mm", allow_zero=False, max_abs=100.0, exact_plain_float=True)
        _coerce_strict_float(raw["design_load_n"], "design_load_n", allow_zero=False, max_abs=1e6, exact_plain_float=True)


@dataclass(frozen=True)
class BarFrameworkThresholds:
    """Mandatory explicit caller-supplied milled bar framework QC thresholds (zero defaults)."""

    min_cross_section_area_mm2: float
    min_section_modulus_mm3: float
    max_inter_implant_span_mm: float
    max_cantilever_span_mm: float
    max_cantilever_bending_stress_ratio: float
    max_sheffield_passive_gap_um: float
    min_coping_collar_wall_mm: float
    max_tip_deflection_um: float
    max_cantilever_to_ap_ratio: float

    def __post_init__(self) -> None:
        a = _coerce_strict_float(self.min_cross_section_area_mm2, "min_cross_section_area_mm2", allow_zero=False)
        z = _coerce_strict_float(self.min_section_modulus_mm3, "min_section_modulus_mm3", allow_zero=False)
        si = _coerce_strict_float(self.max_inter_implant_span_mm, "max_inter_implant_span_mm", allow_zero=False)
        sc = _coerce_strict_float(self.max_cantilever_span_mm, "max_cantilever_span_mm", allow_zero=True)
        ap_ratio = _coerce_strict_float(self.max_cantilever_to_ap_ratio, "max_cantilever_to_ap_ratio")
        sr = _coerce_strict_float(
            self.max_cantilever_bending_stress_ratio, "max_cantilever_bending_stress_ratio", allow_zero=False, max_abs=1e6
        )
        sg = _coerce_strict_float(self.max_sheffield_passive_gap_um, "max_sheffield_passive_gap_um", allow_zero=True)
        cw = _coerce_strict_float(self.min_coping_collar_wall_mm, "min_coping_collar_wall_mm", allow_zero=True)
        td = _coerce_strict_float(self.max_tip_deflection_um, "max_tip_deflection_um", allow_zero=False)
        object.__setattr__(self, "min_cross_section_area_mm2", a)
        object.__setattr__(self, "min_section_modulus_mm3", z)
        object.__setattr__(self, "max_inter_implant_span_mm", si)
        object.__setattr__(self, "max_cantilever_span_mm", sc)
        object.__setattr__(self, "max_cantilever_to_ap_ratio", ap_ratio)
        object.__setattr__(self, "max_cantilever_bending_stress_ratio", sr)
        object.__setattr__(self, "max_sheffield_passive_gap_um", sg)
        object.__setattr__(self, "min_coping_collar_wall_mm", cw)
        object.__setattr__(self, "max_tip_deflection_um", td)
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _THR_FIELDS, label="thresholds", expected_type=BarFrameworkThresholds)
        except PhiF06GuardError as exc:
            raise BarFrameworkQCError(str(exc)) from None
        _coerce_strict_float(raw["min_cross_section_area_mm2"], "min_cross_section_area_mm2", allow_zero=False, exact_plain_float=True)
        _coerce_strict_float(raw["min_section_modulus_mm3"], "min_section_modulus_mm3", allow_zero=False, exact_plain_float=True)
        _coerce_strict_float(raw["max_inter_implant_span_mm"], "max_inter_implant_span_mm", allow_zero=False, exact_plain_float=True)
        _coerce_strict_float(raw["max_cantilever_span_mm"], "max_cantilever_span_mm", allow_zero=True, exact_plain_float=True)
        _coerce_strict_float(raw["max_cantilever_to_ap_ratio"], "max_cantilever_to_ap_ratio", exact_plain_float=True)
        _coerce_strict_float(
            raw["max_cantilever_bending_stress_ratio"],
            "max_cantilever_bending_stress_ratio",
            allow_zero=False,
            max_abs=1e6,
            exact_plain_float=True,
        )
        _coerce_strict_float(
            raw["max_sheffield_passive_gap_um"], "max_sheffield_passive_gap_um", allow_zero=True, exact_plain_float=True
        )
        _coerce_strict_float(raw["min_coping_collar_wall_mm"], "min_coping_collar_wall_mm", allow_zero=True, exact_plain_float=True)
        _coerce_strict_float(raw["max_tip_deflection_um"], "max_tip_deflection_um", allow_zero=False, exact_plain_float=True)


@dataclass(frozen=True)
class BarCopingCheck:
    """Self-verifying per-coping passive-fit & radial collar wall thickness check."""

    spec: BarCopingNodeSpec
    site_id: str
    collar_wall_thickness_mm: float
    sheffield_passive_gap_um: float

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _COPING_CHK_FIELDS, label="coping_check", expected_type=BarCopingCheck)
        except PhiF06GuardError as exc:
            raise BarFrameworkQCError(str(exc)) from None
        spec_obj = raw["spec"]
        if type(spec_obj) is not BarCopingNodeSpec:
            raise BarFrameworkQCError("spec: expected exact BarCopingNodeSpec")
        BarCopingNodeSpec.validate(spec_obj)
        sid = _validate_clean_id_domain(raw["site_id"], "site_id")
        if sid != spec_obj.site_id:
            raise BarFrameworkQCError("site_id does not match spec.site_id")
        wall = _coerce_strict_float(raw["collar_wall_thickness_mm"], "collar_wall_thickness_mm", allow_zero=False, exact_plain_float=True)
        exp_wall = spec_obj.coping_outer_radius_mm - spec_obj.screw_channel_radius_mm
        if abs(wall - exp_wall) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_wall)):
            raise BarFrameworkQCError("collar_wall_thickness_mm inconsistent with persisted coping spec")
        gap = _coerce_strict_float(raw["sheffield_passive_gap_um"], "sheffield_passive_gap_um", allow_zero=True, exact_plain_float=True)
        if abs(gap - spec_obj.sheffield_passive_gap_um) > _METRIC_MATCH_REL_TOL * max(1.0, abs(spec_obj.sheffield_passive_gap_um)):
            raise BarFrameworkQCError("sheffield_passive_gap_um inconsistent with persisted coping spec")


@dataclass(frozen=True)
class BarSegmentMechanics:
    """Self-verifying Euler-Bernoulli mechanics record for one bar span segment."""

    spec: BarSpanSegmentSpec
    segment_id: str
    is_cantilever: bool
    span_length_mm: float
    slenderness_ratio: float
    cross_section_area_mm2: float
    second_moment_mm4: float
    section_modulus_mm3: float
    deflection_index_mm_per_gpa: float
    max_bending_moment_n_mm: float
    max_bending_stress_mpa: float
    bending_stress_ratio: float
    max_deflection_um: float

    def __post_init__(self) -> None:
        self.validate_structural()

    def validate_structural(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _SEG_MECH_FIELDS, label="segment_mechanics", expected_type=BarSegmentMechanics)
        except PhiF06GuardError as exc:
            raise BarFrameworkQCError(str(exc)) from None
        spec_obj = raw["spec"]
        if type(spec_obj) is not BarSpanSegmentSpec:
            raise BarFrameworkQCError("spec: expected exact BarSpanSegmentSpec")
        BarSpanSegmentSpec.validate(spec_obj)
        seg_id = _validate_clean_id_domain(raw["segment_id"], "segment_id")
        if seg_id != spec_obj.segment_id:
            raise BarFrameworkQCError("segment_id does not match spec.segment_id")
        if type(raw["is_cantilever"]) is not bool or raw["is_cantilever"] != spec_obj.is_cantilever:
            raise BarFrameworkQCError("is_cantilever inconsistent with spec")
        for fname in _Mechanics._fields:
            _coerce_strict_float(raw[fname], fname, allow_zero=False, exact_plain_float=True)

    def validate_with_material(self, material: BarMaterialSpec) -> None:
        self._verified_mechanics(material)

    def _verified_mechanics(self, material: BarMaterialSpec) -> _Mechanics:
        self.validate_structural()
        exp_vals = _compute_segment_mechanics(self.spec, material)
        for fname, exp_v in zip(_Mechanics._fields, exp_vals):
            got_v = getattr(self, fname)
            if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
                raise BarFrameworkQCError(f"{fname}: tampered or inconsistent with persisted segment & material specs")
        return exp_vals


def _recompute_expected_classification(
    *,
    min_area_mm2: float,
    min_section_modulus_mm3: float,
    max_inter_implant_span_mm: Optional[float],
    max_cantilever_span_mm: Optional[float],
    cantilever_to_ap_ratio: Optional[float],
    max_bending_stress_ratio: float,
    max_sheffield_gap_um: float,
    min_coping_wall_mm: float,
    max_tip_deflection_um: float,
    thresholds: BarFrameworkThresholds,
) -> Tuple[Tuple[str, ...], str, bool]:
    reasons: List[str] = []
    if min_area_mm2 < thresholds.min_cross_section_area_mm2 - _boundary_tol(thresholds.min_cross_section_area_mm2):
        reasons.append("CROSS_SECTION_AREA_TOO_SMALL")
    if min_section_modulus_mm3 < thresholds.min_section_modulus_mm3 - _boundary_tol(thresholds.min_section_modulus_mm3):
        reasons.append("SECTION_MODULUS_TOO_SMALL")
    if (
        max_inter_implant_span_mm is not None
        and max_inter_implant_span_mm > thresholds.max_inter_implant_span_mm + _boundary_tol(thresholds.max_inter_implant_span_mm)
    ):
        reasons.append("INTER_IMPLANT_SPAN_EXCEEDED")
    if (
        max_cantilever_span_mm is not None
        and max_cantilever_span_mm > thresholds.max_cantilever_span_mm + _boundary_tol(thresholds.max_cantilever_span_mm)
    ):
        reasons.append("CANTILEVER_SPAN_EXCEEDED")
    ratio_limit = thresholds.max_cantilever_to_ap_ratio
    if cantilever_to_ap_ratio is not None and cantilever_to_ap_ratio > ratio_limit + _boundary_tol(ratio_limit):
        reasons.append("CANTILEVER_RATIO_EXCEEDED")
    if (
        max_bending_stress_ratio
        > thresholds.max_cantilever_bending_stress_ratio + _boundary_tol(thresholds.max_cantilever_bending_stress_ratio)
    ):
        reasons.append("BENDING_STRESS_SAFETY_VIOLATION")
    if max_sheffield_gap_um > thresholds.max_sheffield_passive_gap_um + _boundary_tol(thresholds.max_sheffield_passive_gap_um):
        reasons.append("SHEFFIELD_PASSIVE_GAP_EXCEEDED")
    if min_coping_wall_mm < thresholds.min_coping_collar_wall_mm - _boundary_tol(thresholds.min_coping_collar_wall_mm):
        reasons.append("COPING_COLLAR_WALL_TOO_THIN")
    if max_tip_deflection_um > thresholds.max_tip_deflection_um + _boundary_tol(thresholds.max_tip_deflection_um):
        reasons.append("BEAM_DEFLECTION_EXCEEDED")
    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


@dataclass(frozen=True)
class BarFrameworkQC:
    """Self-verifying All-on-X milled bar / hybrid framework biomechanics & passivity QC result."""

    case_id: str
    material: BarMaterialSpec
    thresholds: BarFrameworkThresholds
    n_copings: int
    n_segments: int
    n_inter_implant_segments: int
    n_cantilever_segments: int
    coping_results: Tuple[BarCopingCheck, ...]
    segment_results: Tuple[BarSegmentMechanics, ...]
    min_area_mm2: float
    min_section_modulus_mm3: float
    max_inter_implant_span_mm: Optional[float]
    max_cantilever_span_mm: Optional[float]
    support_polygon_area_mm2: float
    ap_spread_mm: float
    cantilever_to_ap_ratio: Optional[float]
    max_slenderness_ratio: float
    max_deflection_index_mm_per_gpa: float
    max_bending_stress_mpa: float
    max_bending_stress_ratio: float
    max_tip_deflection_um: float
    max_sheffield_gap_um: float
    min_coping_wall_mm: float
    passed: bool
    status: str
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        try:
            raw = _VALIDATE_STRICT_DC(self, _QC_FIELDS, label="bar_framework_qc", expected_type=BarFrameworkQC)
        except PhiF06GuardError as exc:
            raise BarFrameworkQCError(str(exc)) from None

        _validate_clean_id_domain(raw["case_id"], "case_id")

        mat = raw["material"]
        if type(mat) is not BarMaterialSpec:
            raise BarFrameworkQCError("material: expected exact BarMaterialSpec")
        BarMaterialSpec.validate(mat)

        thr = raw["thresholds"]
        if type(thr) is not BarFrameworkThresholds:
            raise BarFrameworkQCError("thresholds: expected exact BarFrameworkThresholds")
        BarFrameworkThresholds.validate(thr)

        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise BarFrameworkQCError("evidence_tier: must be 'ESTIMATED'")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise BarFrameworkQCError("review_mode: must be 'draft_ai'")
        if type(raw["requires_doctor_confirmation"]) is not bool or raw["requires_doctor_confirmation"] is not True:
            raise BarFrameworkQCError("requires_doctor_confirmation: must be True")
        if type(raw["phi_free"]) is not bool or raw["phi_free"] is not True:
            raise BarFrameworkQCError("phi_free: must be True")

        n_cop = raw["n_copings"]
        n_seg = raw["n_segments"]
        n_int = raw["n_inter_implant_segments"]
        n_can = raw["n_cantilever_segments"]
        if any(type(v) is not int for v in (n_cop, n_seg, n_int, n_can)):
            raise BarFrameworkQCError("counts must be exact plain int")
        if not (1 <= n_cop <= _MAX_COPINGS) or not (1 <= n_seg <= _MAX_SEGMENTS):
            raise BarFrameworkQCError("n_copings or n_segments out of valid range")
        if n_int < 0 or n_can < 0 or n_int + n_can != n_seg:
            raise BarFrameworkQCError("segment category counts inconsistent with n_segments")

        cop_items = raw["coping_results"]
        seg_items = raw["segment_results"]
        if type(cop_items) is not tuple or len(cop_items) != n_cop:
            raise BarFrameworkQCError("coping_results must be a tuple of length n_copings")
        if type(seg_items) is not tuple or len(seg_items) != n_seg:
            raise BarFrameworkQCError("segment_results must be a tuple of length n_segments")

        seen_sites: set[str] = set()
        site_ids_order: List[str] = []
        for item in cop_items:
            if type(item) is not BarCopingCheck:
                raise BarFrameworkQCError("coping_results: expected exact BarCopingCheck")
            BarCopingCheck.validate(item)
            dk = _canonical_dup_key(item.site_id)
            if dk in seen_sites:
                raise BarFrameworkQCError("coping_results: duplicate site_id detected (NFC/NFD/NFKC)")
            seen_sites.add(dk)
            site_ids_order.append(item.site_id)
        if site_ids_order != sorted(site_ids_order):
            raise BarFrameworkQCError("coping_results must be canonically sorted by site_id")

        seen_segs: set[str] = set()
        seg_ids_order: List[str] = []
        inter_spans: List[float] = []
        cant_spans: List[float] = []
        recomputed: List[_Mechanics] = []
        for item in seg_items:
            if type(item) is not BarSegmentMechanics:
                raise BarFrameworkQCError("segment_results: expected exact BarSegmentMechanics")
            metrics = BarSegmentMechanics._verified_mechanics(item, mat)
            recomputed.append(metrics)
            dk = _canonical_dup_key(item.segment_id)
            if dk in seen_segs:
                raise BarFrameworkQCError("segment_results: duplicate segment_id detected (NFC/NFD/NFKC)")
            seen_segs.add(dk)
            seg_ids_order.append(item.segment_id)
            if item.spec.is_cantilever:
                cant_spans.append(metrics.span_length_mm)
            else:
                inter_spans.append(metrics.span_length_mm)
        if seg_ids_order != sorted(seg_ids_order):
            raise BarFrameworkQCError("segment_results must be canonically sorted by segment_id")
        if len(inter_spans) != n_int or len(cant_spans) != n_can:
            raise BarFrameworkQCError("inter-implant / cantilever counts inconsistent with segment_results")

        # A tolerated difference in a stored value must never shift a boundary verdict.
        area, spread = _check_supports([c.spec for c in cop_items], [s.spec for s in seg_items])
        exp_min_area = min(s.cross_section_area_mm2 for s in recomputed)
        exp_min_z = min(s.section_modulus_mm3 for s in recomputed)
        exp_max_int: Optional[float] = max(inter_spans) if inter_spans else None
        exp_max_can: Optional[float] = max(cant_spans) if cant_spans else None
        exp_max_slend = max(s.slenderness_ratio for s in recomputed)
        exp_max_didx = max(s.deflection_index_mm_per_gpa for s in recomputed)
        exp_max_stress = max(s.max_bending_stress_mpa for s in recomputed)
        exp_max_ratio = max(s.bending_stress_ratio for s in recomputed)
        exp_max_defl = max(s.max_deflection_um for s in recomputed)
        exp_max_gap = max(c.spec.sheffield_passive_gap_um for c in cop_items)
        exp_min_wall = min(c.spec.coping_outer_radius_mm - c.spec.screw_channel_radius_mm for c in cop_items)
        exp_ap_ratio = exp_max_can / spread if exp_max_can is not None else None

        for fname, exp_v in (
            ("support_polygon_area_mm2", area),
            ("ap_spread_mm", spread),
            ("min_area_mm2", exp_min_area),
            ("min_section_modulus_mm3", exp_min_z),
            ("max_slenderness_ratio", exp_max_slend),
            ("max_deflection_index_mm_per_gpa", exp_max_didx),
            ("max_bending_stress_mpa", exp_max_stress),
            ("max_bending_stress_ratio", exp_max_ratio),
            ("max_tip_deflection_um", exp_max_defl),
            ("max_sheffield_gap_um", exp_max_gap),
            ("min_coping_wall_mm", exp_min_wall),
        ):
            got_v = _coerce_strict_float(
                raw[fname], fname, allow_zero=fname == "max_sheffield_gap_um", exact_plain_float=True
            )
            if abs(got_v - exp_v) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_v)):
                raise BarFrameworkQCError(f"{fname}: inconsistent with persisted results")

        for fname, exp_opt in (
            ("max_inter_implant_span_mm", exp_max_int),
            ("max_cantilever_span_mm", exp_max_can),
            ("cantilever_to_ap_ratio", exp_ap_ratio),
        ):
            got_opt = raw[fname]
            if exp_opt is None:
                if got_opt is not None:
                    raise BarFrameworkQCError(f"{fname}: must be None when segment count is 0")
            else:
                got_f = _coerce_strict_float(got_opt, fname, allow_zero=False, exact_plain_float=True)
                if abs(got_f - exp_opt) > _METRIC_MATCH_REL_TOL * max(1.0, abs(exp_opt)):
                    raise BarFrameworkQCError(f"{fname}: inconsistent with segment_results")

        passed_v = raw["passed"]
        status_v = raw["status"]
        if type(passed_v) is not bool or type(status_v) is not str or status_v not in BAR_FRAMEWORK_ALLOWED_STATUSES:
            raise BarFrameworkQCError("invalid passed or status value")
        try:
            reasons_v = _VALIDATE_CLOSED_REASONS(
                raw["failure_reasons"], BAR_FRAMEWORK_ALLOWED_FAILURE_REASONS, field_name="failure_reasons"
            )
        except PhiF06GuardError as exc:
            raise BarFrameworkQCError(str(exc)) from None

        exp_reasons, exp_status, exp_passed = _recompute_expected_classification(
            min_area_mm2=exp_min_area,
            min_section_modulus_mm3=exp_min_z,
            max_inter_implant_span_mm=exp_max_int,
            max_cantilever_span_mm=exp_max_can,
            cantilever_to_ap_ratio=exp_ap_ratio,
            max_bending_stress_ratio=exp_max_ratio,
            max_sheffield_gap_um=exp_max_gap,
            min_coping_wall_mm=exp_min_wall,
            max_tip_deflection_um=exp_max_defl,
            thresholds=thr,
        )
        if reasons_v != exp_reasons or status_v != exp_status or passed_v != exp_passed:
            raise BarFrameworkQCError("status, passed, or failure_reasons inconsistent with computed mechanics")


_MAT_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BarMaterialSpec))
_COPING_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BarCopingNodeSpec))
_SEG_SPEC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BarSpanSegmentSpec))
_THR_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BarFrameworkThresholds))
_COPING_CHK_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BarCopingCheck))
_SEG_MECH_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BarSegmentMechanics))
_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(BarFrameworkQC))


# =============================================================================
# Public evaluator
# =============================================================================


def evaluate_bar_framework_qc(
    material: BarMaterialSpec,
    copings: Sequence[BarCopingNodeSpec],
    segments: Sequence[BarSpanSegmentSpec],
    *,
    thresholds: BarFrameworkThresholds,
    case_id: str = "BAR-ALLON4",
) -> BarFrameworkQC:
    """Evaluate All-on-X milled bar / hybrid framework stiffness, bending stress,
    deflection, Sheffield passive-fit misfit gap, and coping collar wall thickness.

    Fixed endpoints must equal the platform coordinates. The two terminals of
    the connected fixed spans define the posterior line. The AP limit applies
    to the longest 3-D cantilever span divided by the projected arch depth.
    """
    clean_case_id = _validate_clean_id_domain(case_id, "case_id")

    if type(material) is not BarMaterialSpec:
        raise BarFrameworkQCError("material: expected exact BarMaterialSpec")
    BarMaterialSpec.validate(material)

    if type(thresholds) is not BarFrameworkThresholds:
        raise BarFrameworkQCError("thresholds: expected exact BarFrameworkThresholds")
    BarFrameworkThresholds.validate(thresholds)

    counter = [0]
    raw_copings = _iter_bounded_items(copings, "copings", _MAX_COPINGS, counter)
    if len(raw_copings) < 1:
        raise BarFrameworkQCError("copings: at least one BarCopingNodeSpec is required")
    seen_sites: set[str] = set()
    validated_copings: List[BarCopingNodeSpec] = []
    for idx, c_obj in enumerate(raw_copings):
        if type(c_obj) is not BarCopingNodeSpec:
            raise BarFrameworkQCError(f"copings[{idx}]: expected exact BarCopingNodeSpec")
        BarCopingNodeSpec.validate(c_obj)
        dk = _canonical_dup_key(c_obj.site_id)
        if dk in seen_sites:
            raise BarFrameworkQCError("copings: duplicate site_id detected (NFC/NFD/NFKC)")
        seen_sites.add(dk)
        validated_copings.append(c_obj)

    raw_segments = _iter_bounded_items(segments, "segments", _MAX_SEGMENTS, counter)
    if len(raw_segments) < 1:
        raise BarFrameworkQCError("segments: at least one BarSpanSegmentSpec is required")
    seen_segs: set[str] = set()
    validated_segments: List[BarSpanSegmentSpec] = []
    for idx, s_obj in enumerate(raw_segments):
        if type(s_obj) is not BarSpanSegmentSpec:
            raise BarFrameworkQCError(f"segments[{idx}]: expected exact BarSpanSegmentSpec")
        BarSpanSegmentSpec.validate(s_obj)
        dk = _canonical_dup_key(s_obj.segment_id)
        if dk in seen_segs:
            raise BarFrameworkQCError("segments: duplicate segment_id detected (NFC/NFD/NFKC)")
        seen_segs.add(dk)
        validated_segments.append(s_obj)

    copings_sorted = sorted(validated_copings, key=lambda c: c.site_id)
    segments_sorted = sorted(validated_segments, key=lambda s: s.segment_id)

    support_area, spread = _check_supports(copings_sorted, segments_sorted)
    coping_results = tuple(
        BarCopingCheck(
            spec=c,
            site_id=c.site_id,
            collar_wall_thickness_mm=c.coping_outer_radius_mm - c.screw_channel_radius_mm,
            sheffield_passive_gap_um=c.sheffield_passive_gap_um,
        )
        for c in copings_sorted
    )

    seg_results_list: List[BarSegmentMechanics] = []
    inter_spans: List[float] = []
    cant_spans: List[float] = []
    for s in segments_sorted:
        mechanics = _compute_segment_mechanics(s, material)
        if s.is_cantilever:
            cant_spans.append(mechanics.span_length_mm)
        else:
            inter_spans.append(mechanics.span_length_mm)
        seg_results_list.append(
            BarSegmentMechanics(
                spec=s, segment_id=s.segment_id, is_cantilever=s.is_cantilever, **mechanics._asdict()
            )
        )
    segment_results = tuple(seg_results_list)

    min_area = min(s.cross_section_area_mm2 for s in segment_results)
    min_z = min(s.section_modulus_mm3 for s in segment_results)
    max_int: Optional[float] = max(inter_spans) if inter_spans else None
    max_can: Optional[float] = max(cant_spans) if cant_spans else None
    ap_ratio = max_can / spread if max_can is not None else None
    max_slend = max(s.slenderness_ratio for s in segment_results)
    max_didx = max(s.deflection_index_mm_per_gpa for s in segment_results)
    max_stress = max(s.max_bending_stress_mpa for s in segment_results)
    max_ratio = max(s.bending_stress_ratio for s in segment_results)
    max_defl = max(s.max_deflection_um for s in segment_results)
    max_gap = max(c.sheffield_passive_gap_um for c in coping_results)
    min_wall = min(c.collar_wall_thickness_mm for c in coping_results)

    reasons, status, passed = _recompute_expected_classification(
        min_area_mm2=min_area,
        min_section_modulus_mm3=min_z,
        max_inter_implant_span_mm=max_int,
        max_cantilever_span_mm=max_can,
        cantilever_to_ap_ratio=ap_ratio,
        max_bending_stress_ratio=max_ratio,
        max_sheffield_gap_um=max_gap,
        min_coping_wall_mm=min_wall,
        max_tip_deflection_um=max_defl,
        thresholds=thresholds,
    )

    return BarFrameworkQC(
        case_id=clean_case_id,
        material=material,
        thresholds=thresholds,
        n_copings=len(coping_results),
        n_segments=len(segment_results),
        n_inter_implant_segments=len(inter_spans),
        n_cantilever_segments=len(cant_spans),
        coping_results=coping_results,
        segment_results=segment_results,
        min_area_mm2=min_area,
        min_section_modulus_mm3=min_z,
        max_inter_implant_span_mm=max_int,
        max_cantilever_span_mm=max_can,
        cantilever_to_ap_ratio=ap_ratio,
        support_polygon_area_mm2=support_area,
        ap_spread_mm=spread,
        max_slenderness_ratio=max_slend,
        max_deflection_index_mm_per_gpa=max_didx,
        max_bending_stress_mpa=max_stress,
        max_bending_stress_ratio=max_ratio,
        max_tip_deflection_um=max_defl,
        max_sheffield_gap_um=max_gap,
        min_coping_wall_mm=min_wall,
        passed=passed,
        status=status,
        failure_reasons=reasons,
    )
