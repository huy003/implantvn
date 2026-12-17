"""V2-115 (BSP-M6-02 / BSP-M6-03): Edentulous Bone-/Mucosa-Supported Guide Seating
Relief, Soft-Tissue Buffer & Lateral Flange Undercut QC.

RESEARCH ONLY — NOT FOR CLINICAL USE.

Design invariants:
- Single coordinate frame: ``CBCT_LPS`` (mm).
- Exact ``SE(3) 1000 mm`` invariance via two-pass centroid recentering around the support
  surface centroid, deterministic orthonormal projection perpendicular to
  ``insertion_axis_lps``, exact ``math.fsum`` summation, and ``SO(3)``-covariant undercut
  evaluation (zero world-frame axis/azimuthal bias).
- Continuous exact signed clearance via 2D convex triangle-pair polygon clipping with
  exact multi-layer upper-support / lower-intaglio envelope resolution and bounded
  barycentric height interpolation (zero coarse ray-grid blind spots; catches arbitrary
  between-vertex ridge compression peaks and between-vertex undercut overhangs).
- Zero hardcoded clinical thresholds: all tolerances are mandatory fields on
  :class:`MucosaGuideSeatingThresholds`.
- Canonical zero-echo PHI / DICOM / Vietnamese / F06 / dataclass-dict / failure-reason
  validation imported directly from ``ivn.phi_f06_guard`` (zero duplicated regexes).
- Pure Python 3.9+ AST clean (``from __future__ import annotations``) + NumPy / SciPy.
"""
from __future__ import annotations

from collections.abc import Iterable as _AbcIterable, Mapping as _AbcMapping
from dataclasses import dataclass, fields as _dc_fields
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np

from ivn.mesh_ops import _build_edge_table, _face_labels, _pinch_vertices
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    validate_clean_identifier,
    validate_clean_nested_payload,
    validate_closed_failure_reasons,
    validate_strict_dataclass_dict,
)

__all__ = [
    "MucosaGuideQCError",
    "MUCOSA_GUIDE_ALLOWED_SUPPORT_TYPES",
    "MUCOSA_GUIDE_ALLOWED_STATUSES",
    "MUCOSA_GUIDE_FAILURE_REASONS",
    "MUCOSA_GUIDE_ALLOWED_FAILURE_REASONS",
    "MucosaGuideSeatingThresholds",
    "MucosaGuideSeatingQC",
    "evaluate_mucosa_guide_seating_qc",
]

MUCOSA_GUIDE_ALLOWED_SUPPORT_TYPES: FrozenSet[str] = frozenset({"mucosa", "bone", "tooth"})
MUCOSA_GUIDE_ALLOWED_STATUSES: FrozenSet[str] = frozenset({"PASS", "FAIL", "UNKNOWN"})

MUCOSA_GUIDE_FAILURE_REASONS: Tuple[str, ...] = (
    "MESH_TOPOLOGY_INVALID",
    "MUCOSAL_COMPRESSION_EXCEEDED",
    "RELIEF_GAP_EXCESSIVE",
    "BEARING_CONTACT_AREA_INSUFFICIENT",
    "BEARING_SPAN_INSUFFICIENT",
    "FLANGE_UNDERCUT_EXCEEDED",
    "NO_OPPOSING_INTAGLIO_OVERLAP",
)
MUCOSA_GUIDE_ALLOWED_FAILURE_REASONS: FrozenSet[str] = frozenset(MUCOSA_GUIDE_FAILURE_REASONS)

# Pure numerical / DoS safety bounds (NEVER clinical thresholds).
_MAX_ABS_COORD_MM: float = 1e9
_MAX_ABS_THRESHOLD: float = 1e9
_MAX_VERTICES: int = 2_000_000
_MAX_FACES: int = 4_000_000
_UNIT_AXIS_TOL: float = 1e-6
_NORMAL_AXIS_EPS: float = 1e-6
_BOUNDARY_REL_TOL: float = 1e-9
_DEGEN_EDGE_SQ_TOL: float = 1e-24
_DEGEN_SIN_TOL: float = 1e-12
_GRID_MAX_RES: int = 96
_GRID_OVERSIZE_CELLS: int = 64

_STD_NP_FLOAT_TYPES: Tuple[type, ...] = (np.floating,)
_STD_NP_INT_TYPES: Tuple[type, ...] = (np.integer,)


class MucosaGuideQCError(ValueError):
    """Fail-closed domain error for edentulous mucosa-/bone-supported guide seating QC."""


# =============================================================================
# Strict scalar, vector, and mesh coercion (bool / 1e200 / 10**400 / subclass safe)
# =============================================================================


def _strict_float(
    value: Any,
    name: str,
    *,
    exact_float: bool = False,
    allow_negative: bool = False,
    allow_zero: bool = True,
    max_abs: float = _MAX_ABS_THRESHOLD,
) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise MucosaGuideQCError(f"{name}: bool is not accepted as a numeric value")
    t = type(value)
    if exact_float:
        if t is not float:
            raise MucosaGuideQCError(f"{name}: expected exact plain float")
        fv = value
    else:
        if t is float or t is int:
            try:
                fv = float(value)
            except (OverflowError, ValueError, TypeError):
                raise MucosaGuideQCError(f"{name}: numeric value overflow or invalid") from None
        elif isinstance(value, (_STD_NP_FLOAT_TYPES, _STD_NP_INT_TYPES)) and t.__module__ == "numpy":
            try:
                fv = float(value)
            except (OverflowError, ValueError, TypeError):
                raise MucosaGuideQCError(f"{name}: numeric value overflow or invalid") from None
        else:
            raise MucosaGuideQCError(f"{name}: expected plain float/int (subclasses forbidden)")
    if not math.isfinite(fv) or abs(fv) > max_abs:
        raise MucosaGuideQCError(f"{name}: non-finite or out-of-range numeric value")
    if not allow_negative and (fv < 0.0 or (fv == 0.0 and not allow_zero)):
        raise MucosaGuideQCError(f"{name}: value out of valid non-negative domain")
    return 0.0 if fv == 0.0 else fv


def _strict_int(
    value: Any,
    name: str,
    *,
    exact_int: bool = False,
    min_value: int = 0,
    max_value: int = _MAX_FACES,
) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise MucosaGuideQCError(f"{name}: bool is not accepted as an integer")
    t = type(value)
    if exact_int:
        if t is not int:
            raise MucosaGuideQCError(f"{name}: expected exact plain int")
        iv = value
    else:
        if t is int:
            iv = value
        elif isinstance(value, _STD_NP_INT_TYPES) and t.__module__ == "numpy":
            try:
                iv = int(value)
            except (OverflowError, ValueError, TypeError):
                raise MucosaGuideQCError(f"{name}: invalid integer") from None
        else:
            raise MucosaGuideQCError(f"{name}: expected plain int (subclasses forbidden)")
    if iv < min_value or iv > max_value:
        raise MucosaGuideQCError(f"{name}: integer out of range")
    return iv


def _safe_fsum(values: Sequence[float], name: str) -> float:
    for x in values:
        if not math.isfinite(x):
            raise MucosaGuideQCError(f"{name}: non-finite term in exact summation")
    try:
        total = float(math.fsum(values))
    except (OverflowError, ValueError):
        raise MucosaGuideQCError(f"{name}: arithmetic overflow in exact summation") from None
    if not math.isfinite(total):
        raise MucosaGuideQCError(f"{name}: non-finite exact sum")
    return 0.0 if total == 0.0 else total


def _coerce_unit_axis3(raw: Any, name: str = "insertion_axis_lps") -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise MucosaGuideQCError(f"{name}: expected a 3-element numeric vector")
    if isinstance(raw, np.ndarray):
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise MucosaGuideQCError(f"{name}: bool array forbidden")
        if raw.ndim != 1 or raw.shape != (3,):
            raise MucosaGuideQCError(f"{name}: expected shape (3,)")
        if raw.dtype != object:
            if raw.dtype.kind not in "fiu":
                raise MucosaGuideQCError(f"{name}: expected numeric dtype")
            vals = [
                _strict_float(raw[k], f"{name}[{k}]", allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_COORD_MM)
                for k in range(3)
            ]
        else:
            vals = [
                _strict_float(raw[k], f"{name}[{k}]", allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_COORD_MM)
                for k in range(3)
            ]
    elif isinstance(raw, _AbcIterable):
        vals = []
        for idx, item in enumerate(raw):
            if idx >= 3:
                raise MucosaGuideQCError(f"{name}: expected exactly 3 elements")
            vals.append(
                _strict_float(item, f"{name}[{idx}]", allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_COORD_MM)
            )
        if len(vals) != 3:
            raise MucosaGuideQCError(f"{name}: expected exactly 3 elements")
    else:
        raise MucosaGuideQCError(f"{name}: expected a 3-element numeric vector")

    nrm = math.hypot(vals[0], vals[1], vals[2])
    if not math.isfinite(nrm) or nrm <= 1e-12:
        raise MucosaGuideQCError(f"{name}: zero or degenerate insertion axis")
    ax = np.array([vals[0] / nrm, vals[1] / nrm, vals[2] / nrm], dtype=np.float64)
    nrm2 = math.hypot(float(ax[0]), float(ax[1]), float(ax[2]))
    if not math.isfinite(nrm2) or nrm2 <= 0.0:
        raise MucosaGuideQCError(f"{name}: failed unit normalization")
    ax = ax / nrm2
    return np.where(ax == 0.0, 0.0, ax)


def _coerce_vertices(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise MucosaGuideQCError(f"{name}: expected (N>=3, 3) numeric vertex array")
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise MucosaGuideQCError(f"{name}: bool array forbidden")
        if raw.dtype != object:
            if raw.dtype.kind not in "fiu":
                raise MucosaGuideQCError(f"{name}: expected numeric dtype")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 3 or raw.shape[0] > _MAX_VERTICES:
                raise MucosaGuideQCError(f"{name}: expected shape (3 <= N <= {_MAX_VERTICES}, 3)")
            try:
                v = np.ascontiguousarray(raw, dtype=np.float64)
            except (OverflowError, ValueError, TypeError):
                raise MucosaGuideQCError(f"{name}: failed float64 conversion") from None
            if not np.all(np.isfinite(v)) or float(np.max(np.abs(v))) > _MAX_ABS_COORD_MM:
                raise MucosaGuideQCError(f"{name}: non-finite or out-of-range coordinates")
            return v
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise MucosaGuideQCError(f"{name}: 0-d array invalid")
    if not isinstance(raw, _AbcIterable):
        raise MucosaGuideQCError(f"{name}: expected iterable of 3D vertices")

    rows: List[Tuple[float, float, float]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_VERTICES:
            raise MucosaGuideQCError(f"{name}: exceeds maximum vertex limit {_MAX_VERTICES}")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise MucosaGuideQCError(f"{name}[{r_idx}]: expected 3 numeric coordinates")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise MucosaGuideQCError(f"{name}[{r_idx}]: 0-d array invalid")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "fiu":
                raise MucosaGuideQCError(f"{name}[{r_idx}]: invalid coordinate dtype")
            if row.ndim != 1 or row.shape != (3,):
                raise MucosaGuideQCError(f"{name}[{r_idx}]: expected 3 coordinates")
            try:
                a = np.asarray(row, dtype=np.float64)
            except (OverflowError, ValueError, TypeError):
                raise MucosaGuideQCError(f"{name}[{r_idx}]: coordinate conversion failed") from None
            if not np.all(np.isfinite(a)) or float(np.max(np.abs(a))) > _MAX_ABS_COORD_MM:
                raise MucosaGuideQCError(f"{name}[{r_idx}]: non-finite or out-of-range coordinate")
            rows.append((float(a[0]), float(a[1]), float(a[2])))
            continue
        if not isinstance(row, _AbcIterable):
            raise MucosaGuideQCError(f"{name}[{r_idx}]: expected 3 numeric coordinates")
        vals: List[float] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise MucosaGuideQCError(f"{name}[{r_idx}]: expected exactly 3 coordinates")
            vals.append(
                _strict_float(
                    item, f"{name}[{r_idx}][{c_idx}]", allow_negative=True, allow_zero=True, max_abs=_MAX_ABS_COORD_MM
                )
            )
        if len(vals) != 3:
            raise MucosaGuideQCError(f"{name}[{r_idx}]: expected exactly 3 coordinates")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 3:
        raise MucosaGuideQCError(f"{name}: at least 3 vertices required")
    return np.asarray(rows, dtype=np.float64)


def _coerce_faces(raw: Any, n_vertices: int, name: str) -> np.ndarray:
    if isinstance(raw, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
        raise MucosaGuideQCError(f"{name}: expected (M>=1, 3) integer triangle array")
    max_idx = min(n_vertices - 1, (1 << 62) - 1)
    if type(raw) is np.ndarray:
        if raw.dtype == bool or raw.dtype.kind == "b":
            raise MucosaGuideQCError(f"{name}: bool array forbidden")
        if raw.dtype != object:
            if raw.dtype.kind not in "iu":
                raise MucosaGuideQCError(f"{name}: expected integer dtype")
            if raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1 or raw.shape[0] > _MAX_FACES:
                raise MucosaGuideQCError(f"{name}: expected shape (1 <= M <= {_MAX_FACES}, 3)")
            f_min = int(raw.min())
            f_max = int(raw.max())
            if f_min < 0 or f_max > max_idx:
                raise MucosaGuideQCError(f"{name}: face index out of range [0, {n_vertices - 1}]")
            return np.ascontiguousarray(raw, dtype=np.int64)
    if isinstance(raw, np.ndarray) and raw.ndim == 0:
        raise MucosaGuideQCError(f"{name}: 0-d array invalid")
    if not isinstance(raw, _AbcIterable):
        raise MucosaGuideQCError(f"{name}: expected iterable of integer triangle tuples")

    rows: List[Tuple[int, int, int]] = []
    for r_idx, row in enumerate(raw):
        if r_idx >= _MAX_FACES:
            raise MucosaGuideQCError(f"{name}: exceeds maximum face limit {_MAX_FACES}")
        if isinstance(row, (bool, np.bool_, str, bytes, bytearray, memoryview, _AbcMapping, set, frozenset)):
            raise MucosaGuideQCError(f"{name}[{r_idx}]: expected 3 integer indices")
        if isinstance(row, np.ndarray) and row.ndim == 0:
            raise MucosaGuideQCError(f"{name}[{r_idx}]: 0-d array invalid")
        if type(row) is np.ndarray and row.dtype != object:
            if row.dtype == bool or row.dtype.kind == "b" or row.dtype.kind not in "iu":
                raise MucosaGuideQCError(f"{name}[{r_idx}]: invalid index dtype")
            if row.ndim != 1 or row.shape != (3,):
                raise MucosaGuideQCError(f"{name}[{r_idx}]: expected 3 indices")
            r0, r1, r2 = int(row[0]), int(row[1]), int(row[2])
            if min(r0, r1, r2) < 0 or max(r0, r1, r2) > max_idx:
                raise MucosaGuideQCError(f"{name}[{r_idx}]: index out of range")
            rows.append((r0, r1, r2))
            continue
        if not isinstance(row, _AbcIterable):
            raise MucosaGuideQCError(f"{name}[{r_idx}]: expected 3 integer indices")
        vals: List[int] = []
        for c_idx, item in enumerate(row):
            if c_idx >= 3:
                raise MucosaGuideQCError(f"{name}[{r_idx}]: expected exactly 3 indices")
            vals.append(_strict_int(item, f"{name}[{r_idx}][{c_idx}]", min_value=0, max_value=max_idx))
        if len(vals) != 3:
            raise MucosaGuideQCError(f"{name}[{r_idx}]: expected exactly 3 indices")
        rows.append((vals[0], vals[1], vals[2]))
    if len(rows) < 1:
        raise MucosaGuideQCError(f"{name}: at least 1 triangle face required")
    return np.asarray(rows, dtype=np.int64)


# =============================================================================
# Public frozen dataclasses (zero hardcoded clinical thresholds)
# =============================================================================


@dataclass(frozen=True)
class MucosaGuideSeatingThresholds:
    """Explicit caller-supplied tolerances for mucosa-/bone-supported guide seating QC.

    Zero hardcoded clinical defaults: every threshold field is mandatory.
    """

    min_relief_clearance_mm: float
    max_relief_clearance_mm: float
    max_mucosal_compression_mm: float
    min_bearing_contact_area_mm2: float
    max_flange_undercut_depth_mm: float
    min_bearing_support_span_mm: float

    def __post_init__(self) -> None:
        if type(self) is not MucosaGuideSeatingThresholds:
            raise MucosaGuideQCError("thresholds: subclassing MucosaGuideSeatingThresholds is forbidden")
        # Normalize plain int/NumPy scalar arguments to exact plain Python float once at init.
        for fname in _THRESHOLDS_FIELDS:
            raw_val = object.__getattribute__(self, fname)
            allow_zero = fname not in ("min_bearing_contact_area_mm2", "min_bearing_support_span_mm")
            clean_val = _strict_float(raw_val, f"thresholds.{fname}", allow_negative=False, allow_zero=allow_zero)
            object.__setattr__(self, fname, clean_val)
        MucosaGuideSeatingThresholds.validate(self)

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self,
                _THRESHOLDS_FIELDS,
                label="thresholds",
                expected_type=MucosaGuideSeatingThresholds,
            )
        except PhiF06GuardError as exc:
            raise MucosaGuideQCError(str(exc)) from None

        min_rel = _strict_float(
            raw["min_relief_clearance_mm"],
            "thresholds.min_relief_clearance_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        max_rel = _strict_float(
            raw["max_relief_clearance_mm"],
            "thresholds.max_relief_clearance_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        if max_rel < min_rel:
            raise MucosaGuideQCError(
                "thresholds.max_relief_clearance_mm must be >= thresholds.min_relief_clearance_mm"
            )
        _strict_float(
            raw["max_mucosal_compression_mm"],
            "thresholds.max_mucosal_compression_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        _strict_float(
            raw["min_bearing_contact_area_mm2"],
            "thresholds.min_bearing_contact_area_mm2",
            exact_float=True,
            allow_negative=False,
            allow_zero=False,
        )
        _strict_float(
            raw["max_flange_undercut_depth_mm"],
            "thresholds.max_flange_undercut_depth_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=True,
        )
        _strict_float(
            raw["min_bearing_support_span_mm"],
            "thresholds.min_bearing_support_span_mm",
            exact_float=True,
            allow_negative=False,
            allow_zero=False,
        )


_THRESHOLDS_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MucosaGuideSeatingThresholds))


def _boundary_tol(thr: float) -> float:
    return _BOUNDARY_REL_TOL * max(1.0, abs(thr))


def _expected_failure_reasons_and_status(
    *,
    mesh_topology_valid: bool,
    has_opposing_overlap: bool,
    max_mucosal_compression_mm: Optional[float],
    max_relief_clearance_mm: Optional[float],
    bearing_contact_area_mm2: Optional[float],
    bearing_support_span_mm: Optional[float],
    max_flange_undercut_depth_mm: Optional[float],
    thresholds: MucosaGuideSeatingThresholds,
) -> Tuple[Tuple[str, ...], str, bool]:
    if not mesh_topology_valid:
        return ("MESH_TOPOLOGY_INVALID",), "FAIL", False
    if not has_opposing_overlap:
        return ("NO_OPPOSING_INTAGLIO_OVERLAP",), "UNKNOWN", False
    assert (
        max_mucosal_compression_mm is not None
        and max_relief_clearance_mm is not None
        and bearing_contact_area_mm2 is not None
        and bearing_support_span_mm is not None
        and max_flange_undercut_depth_mm is not None
    )
    reasons: List[str] = []
    if max_mucosal_compression_mm > thresholds.max_mucosal_compression_mm + _boundary_tol(
        thresholds.max_mucosal_compression_mm
    ):
        reasons.append("MUCOSAL_COMPRESSION_EXCEEDED")
    if max_relief_clearance_mm > thresholds.max_relief_clearance_mm + _boundary_tol(
        thresholds.max_relief_clearance_mm
    ):
        reasons.append("RELIEF_GAP_EXCESSIVE")
    if bearing_contact_area_mm2 < thresholds.min_bearing_contact_area_mm2 - _boundary_tol(
        thresholds.min_bearing_contact_area_mm2
    ):
        reasons.append("BEARING_CONTACT_AREA_INSUFFICIENT")
    if bearing_support_span_mm < thresholds.min_bearing_support_span_mm - _boundary_tol(
        thresholds.min_bearing_support_span_mm
    ):
        reasons.append("BEARING_SPAN_INSUFFICIENT")
    if max_flange_undercut_depth_mm > thresholds.max_flange_undercut_depth_mm + _boundary_tol(
        thresholds.max_flange_undercut_depth_mm
    ):
        reasons.append("FLANGE_UNDERCUT_EXCEEDED")
    passed = len(reasons) == 0
    return tuple(reasons), ("PASS" if passed else "FAIL"), passed


@dataclass(frozen=True)
class MucosaGuideSeatingQC:
    """Self-verifying QC report for edentulous mucosa-/bone-supported surgical guide seating."""

    guide_id: str
    support_type: str
    insertion_axis_lps: Tuple[float, float, float]
    thresholds: MucosaGuideSeatingThresholds
    mesh_topology_valid: bool
    has_opposing_overlap: bool
    n_guide_faces: int
    n_support_faces: int
    n_guide_intaglio_faces: int
    n_support_opposing_faces: int
    n_overlapping_pairs: int
    total_overlap_area_mm2: Optional[float]
    max_mucosal_compression_mm: Optional[float]
    min_relief_clearance_mm: Optional[float]
    max_relief_clearance_mm: Optional[float]
    bearing_contact_area_mm2: Optional[float]
    bearing_support_span_mm: Optional[float]
    max_flange_undercut_depth_mm: Optional[float]
    status: str
    passed: bool
    failure_reasons: Tuple[str, ...]
    evidence_tier: str = "ESTIMATED"
    review_mode: str = "draft_ai"
    requires_doctor_confirmation: bool = True
    phi_free: bool = True

    def __post_init__(self) -> None:
        MucosaGuideSeatingQC.validate(self)

    def validate(self) -> None:
        try:
            raw = validate_strict_dataclass_dict(
                self,
                _MUCOSA_QC_FIELDS,
                label="mucosa_guide_qc",
                expected_type=MucosaGuideSeatingQC,
            )
            validate_clean_identifier(raw["guide_id"], field_name="guide_id")
            reasons = validate_closed_failure_reasons(
                raw["failure_reasons"],
                MUCOSA_GUIDE_ALLOWED_FAILURE_REASONS,
                field_name="failure_reasons",
            )
        except PhiF06GuardError as exc:
            raise MucosaGuideQCError(str(exc)) from None

        support_type = raw["support_type"]
        if type(support_type) is not str or support_type not in MUCOSA_GUIDE_ALLOWED_SUPPORT_TYPES:
            raise MucosaGuideQCError("support_type: must be one of 'mucosa', 'bone', 'tooth'")

        thr = raw["thresholds"]
        if type(thr) is not MucosaGuideSeatingThresholds:
            raise MucosaGuideQCError("thresholds: must be exact MucosaGuideSeatingThresholds")
        MucosaGuideSeatingThresholds.validate(thr)

        ax_raw = raw["insertion_axis_lps"]
        if type(ax_raw) is not tuple or len(ax_raw) != 3:
            raise MucosaGuideQCError("insertion_axis_lps: must be a 3-tuple of exact floats")
        ax_vals = [
            _strict_float(
                ax_raw[i],
                f"insertion_axis_lps[{i}]",
                exact_float=True,
                allow_negative=True,
                allow_zero=True,
                max_abs=2.0,
            )
            for i in range(3)
        ]
        ax_norm = math.hypot(ax_vals[0], ax_vals[1], ax_vals[2])
        if not math.isfinite(ax_norm) or abs(ax_norm - 1.0) > _UNIT_AXIS_TOL:
            raise MucosaGuideQCError("insertion_axis_lps: must be unit length")

        topo_ok = raw["mesh_topology_valid"]
        has_ov = raw["has_opposing_overlap"]
        passed_val = raw["passed"]
        req_doc = raw["requires_doctor_confirmation"]
        phi_free = raw["phi_free"]
        if (
            type(topo_ok) is not bool
            or type(has_ov) is not bool
            or type(passed_val) is not bool
            or type(req_doc) is not bool
            or type(phi_free) is not bool
        ):
            raise MucosaGuideQCError("boolean governance/status flags must be exact bool")

        if type(raw["evidence_tier"]) is not str or raw["evidence_tier"] != "ESTIMATED":
            raise MucosaGuideQCError("evidence_tier: must be 'ESTIMATED'")
        if type(raw["review_mode"]) is not str or raw["review_mode"] != "draft_ai":
            raise MucosaGuideQCError("review_mode: must be 'draft_ai'")
        if req_doc is not True:
            raise MucosaGuideQCError("requires_doctor_confirmation: must be True")
        if phi_free is not True:
            raise MucosaGuideQCError("phi_free: must be True")

        n_gf = _strict_int(raw["n_guide_faces"], "n_guide_faces", exact_int=True, min_value=1)
        n_sf = _strict_int(raw["n_support_faces"], "n_support_faces", exact_int=True, min_value=1)
        n_gi = _strict_int(
            raw["n_guide_intaglio_faces"], "n_guide_intaglio_faces", exact_int=True, min_value=0, max_value=n_gf
        )
        n_so = _strict_int(
            raw["n_support_opposing_faces"], "n_support_opposing_faces", exact_int=True, min_value=0, max_value=n_sf
        )
        n_ov = _strict_int(
            raw["n_overlapping_pairs"], "n_overlapping_pairs", exact_int=True, min_value=0, max_value=1 << 50
        )

        metric_keys = (
            "total_overlap_area_mm2",
            "max_mucosal_compression_mm",
            "min_relief_clearance_mm",
            "max_relief_clearance_mm",
            "bearing_contact_area_mm2",
            "bearing_support_span_mm",
            "max_flange_undercut_depth_mm",
        )

        if not topo_ok:
            if has_ov is not False or n_gi != 0 or n_so != 0 or n_ov != 0:
                raise MucosaGuideQCError("mesh_topology_valid=False requires zero overlap/opposing counts")
            for k in metric_keys:
                if raw[k] is not None:
                    raise MucosaGuideQCError(f"{k}: must be None when mesh_topology_valid is False")
            max_comp = max_rel = bear_area = bear_span = max_und = None
        elif not has_ov:
            if n_ov != 0:
                raise MucosaGuideQCError("has_opposing_overlap=False requires n_overlapping_pairs == 0")
            for k in metric_keys:
                if raw[k] is not None:
                    raise MucosaGuideQCError(f"{k}: must be None when has_opposing_overlap is False")
            max_comp = max_rel = bear_area = bear_span = max_und = None
        else:
            if n_gi < 1 or n_so < 1 or n_ov < 1:
                raise MucosaGuideQCError("has_opposing_overlap=True requires >= 1 opposing faces and overlapping pairs")
            tot_area = _strict_float(
                raw["total_overlap_area_mm2"],
                "total_overlap_area_mm2",
                exact_float=True,
                allow_negative=False,
                allow_zero=False,
            )
            max_comp = _strict_float(
                raw["max_mucosal_compression_mm"],
                "max_mucosal_compression_mm",
                exact_float=True,
                allow_negative=False,
                allow_zero=True,
            )
            min_rel = _strict_float(
                raw["min_relief_clearance_mm"],
                "min_relief_clearance_mm",
                exact_float=True,
                allow_negative=True,
                allow_zero=True,
            )
            max_rel = _strict_float(
                raw["max_relief_clearance_mm"],
                "max_relief_clearance_mm",
                exact_float=True,
                allow_negative=True,
                allow_zero=True,
            )
            bear_area = _strict_float(
                raw["bearing_contact_area_mm2"],
                "bearing_contact_area_mm2",
                exact_float=True,
                allow_negative=False,
                allow_zero=True,
            )
            bear_span = _strict_float(
                raw["bearing_support_span_mm"],
                "bearing_support_span_mm",
                exact_float=True,
                allow_negative=False,
                allow_zero=True,
            )
            max_und = _strict_float(
                raw["max_flange_undercut_depth_mm"],
                "max_flange_undercut_depth_mm",
                exact_float=True,
                allow_negative=False,
                allow_zero=True,
            )

            if min_rel > max_rel + 1e-12:
                raise MucosaGuideQCError("min_relief_clearance_mm cannot exceed max_relief_clearance_mm")
            exp_comp = max(0.0, -min_rel)
            if not math.isclose(max_comp, exp_comp, rel_tol=1e-9, abs_tol=1e-9):
                raise MucosaGuideQCError(
                    "max_mucosal_compression_mm inconsistent with min_relief_clearance_mm"
                )
            if bear_area > tot_area * (1.0 + 1e-6) + 1e-9:
                raise MucosaGuideQCError("bearing_contact_area_mm2 cannot exceed total_overlap_area_mm2")
            if bear_area == 0.0 and bear_span > 0.0:
                raise MucosaGuideQCError("bearing_support_span_mm must be 0.0 when bearing_contact_area_mm2 == 0.0")
            if bear_area > 0.0:
                # Exact 2D isodiametric inequality: Area <= (pi / 4) * D^2.
                max_area_from_span = 0.25 * math.pi * bear_span * bear_span * (1.0 + 1e-6) + 1e-9
                if bear_area > max_area_from_span:
                    raise MucosaGuideQCError(
                        "bearing_contact_area_mm2 violates 2D isodiametric bound vs bearing_support_span_mm"
                    )
            if max_rel < thr.min_relief_clearance_mm - 1e-9 or min_rel > thr.max_relief_clearance_mm + 1e-9:
                if bear_area > 0.0 or bear_span > 0.0:
                    raise MucosaGuideQCError(
                        "bearing_contact_area_mm2/span must be 0.0 when clearance range is disjoint from relief band"
                    )
            if min_rel >= thr.min_relief_clearance_mm + 1e-9 and max_rel <= thr.max_relief_clearance_mm - 1e-9:
                if not math.isclose(bear_area, tot_area, rel_tol=1e-6, abs_tol=1e-9):
                    raise MucosaGuideQCError(
                        "bearing_contact_area_mm2 must match total_overlap_area_mm2 when fully inside relief band"
                    )

        exp_reasons, exp_status, exp_passed = _expected_failure_reasons_and_status(
            mesh_topology_valid=topo_ok,
            has_opposing_overlap=has_ov,
            max_mucosal_compression_mm=max_comp,
            max_relief_clearance_mm=max_rel,
            bearing_contact_area_mm2=bear_area,
            bearing_support_span_mm=bear_span,
            max_flange_undercut_depth_mm=max_und,
            thresholds=thr,
        )
        status_val = raw["status"]
        if type(status_val) is not str or status_val not in MUCOSA_GUIDE_ALLOWED_STATUSES or status_val != exp_status:
            raise MucosaGuideQCError("status contradicts measured seating metrics and thresholds")
        if passed_val is not exp_passed:
            raise MucosaGuideQCError("passed flag contradicts measured seating metrics and thresholds")
        if reasons != exp_reasons:
            raise MucosaGuideQCError("failure_reasons do not match expected canonical failure codes")

        # Validate nested JSON cleanliness via canonical guard as defense-in-depth.
        try:
            validate_clean_nested_payload(
                {
                    "guide_id": raw["guide_id"],
                    "support_type": support_type,
                    "status": status_val,
                    "failure_reasons": list(reasons),
                }
            )
        except PhiF06GuardError as exc:
            raise MucosaGuideQCError(str(exc)) from None


_MUCOSA_QC_FIELDS: FrozenSet[str] = frozenset(f.name for f in _dc_fields(MucosaGuideSeatingQC))


# =============================================================================
# SE(3)-invariant recentering, basis, and full mesh topology validation
# =============================================================================


def _two_pass_centroid(pts: np.ndarray) -> np.ndarray:
    n = float(len(pts))
    c0 = np.array([_safe_fsum(pts[:, k].tolist(), "centroid") / n for k in range(3)], dtype=np.float64)
    d0 = pts - c0
    c1 = np.array([_safe_fsum(d0[:, k].tolist(), "centroid_corr") / n for k in range(3)], dtype=np.float64)
    c = c0 + c1
    if not np.all(np.isfinite(c)):
        raise MucosaGuideQCError("non-finite mesh centroid")
    return c


def _ortho_basis(a_hat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(float(a_hat[0])) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    e1 = ref - float(ref @ a_hat) * a_hat
    e1 = e1 / math.hypot(float(e1[0]), float(e1[1]), float(e1[2]))
    # Second Gram-Schmidt pass guarantees orthogonality to machine epsilon.
    e1 = e1 - float(e1 @ a_hat) * a_hat
    e1 = e1 / math.hypot(float(e1[0]), float(e1[1]), float(e1[2]))
    e2 = np.cross(a_hat, e1)
    e2 = e2 / math.hypot(float(e2[0]), float(e2[1]), float(e2[2]))
    return e1, e2


def _signed_volume_shifted(v: np.ndarray, f: np.ndarray) -> float:
    used = np.unique(f)
    c = _two_pass_centroid(v[used])
    p0 = v[f[:, 0]] - c
    p1 = v[f[:, 1]] - c
    p2 = v[f[:, 2]] - c
    det_terms = np.einsum("ij,ij->i", p0, np.cross(p1, p2))
    return _safe_fsum(det_terms.tolist(), "signed_volume") / 6.0


def _check_mesh_topology_valid(v: np.ndarray, f: np.ndarray) -> bool:
    """Verify full mesh topology and orientation without mutating inputs.

    Rejects:
    - Duplicate vertex indices in any face.
    - Degenerate / zero-area faces (scale-invariant cross-product check after recentering).
    - Non-manifold edges (shared by > 2 faces).
    - Inconsistent winding across shared interior edges.
    - Non-manifold pinch vertices (> 1 face fan).
    - Any closed connected component with signed volume <= 0 (inverted closed shell).
    """
    if bool(np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))):
        return False

    ref_idx = np.unique(f)
    n_used = int(len(ref_idx))
    if n_used < 3:
        return False
    remap = np.full(len(v), -1, dtype=np.int64)
    remap[ref_idx] = np.arange(n_used, dtype=np.int64)
    f_used = remap[f]
    v_used = v[ref_idx]
    c = _two_pass_centroid(v_used)
    v_rel = v_used - c
    if not np.all(np.isfinite(v_rel)):
        raise MucosaGuideQCError("non-finite recentered mesh coordinates")

    p0 = v_rel[f_used[:, 0]]
    p1 = v_rel[f_used[:, 1]]
    p2 = v_rel[f_used[:, 2]]
    e01 = p1 - p0
    e12 = p2 - p1
    e20 = p0 - p2
    l01_sq = np.einsum("ij,ij->i", e01, e01)
    l12_sq = np.einsum("ij,ij->i", e12, e12)
    l20_sq = np.einsum("ij,ij->i", e20, e20)
    max_edge_sq = np.maximum(np.maximum(l01_sq, l12_sq), l20_sq)
    if bool(np.any(max_edge_sq <= _DEGEN_EDGE_SQ_TOL)):
        return False

    cross = np.cross(e01, p2 - p0)
    cross_sq = np.einsum("ij,ij->i", cross, cross)
    if not np.all(np.isfinite(cross_sq)):
        raise MucosaGuideQCError("overflow computing triangle face normals")
    if bool(np.any(cross_sq <= (_DEGEN_SIN_TOL * max_edge_sq) ** 2)):
        return False

    # Weld coincident vertices (<= 1e-9 * scale, SO(3)-invariant via cKDTree) before
    # edge-table, non-manifold/winding/pinch, and closed-component signed-volume checks so
    # unwelded STL-soup inverted shells cannot bypass topology validation.
    v_min = v_rel.min(axis=0)
    v_max = v_rel.max(axis=0)
    mesh_scale = max(1.0, float(np.linalg.norm(v_max - v_min)))
    weld_tol = 1e-9 * mesh_scale
    from scipy.spatial import cKDTree

    pairs = cKDTree(v_rel).query_pairs(r=weld_tol, output_type="ndarray")
    if len(pairs) > 0:
        parent = list(range(n_used))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a_i, b_i in pairs.tolist():
            ra = _find(a_i)
            rb = _find(b_i)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb

        roots = [_find(i) for i in range(n_used)]
        uniq_roots: Dict[int, int] = {}
        weld_map = np.empty(n_used, dtype=np.int64)
        rep_indices: List[int] = []
        for idx_v, r_v in enumerate(roots):
            nid = uniq_roots.get(r_v)
            if nid is None:
                nid = len(rep_indices)
                uniq_roots[r_v] = nid
                rep_indices.append(idx_v)
            weld_map[idx_v] = nid
        f_topo = weld_map[f_used]
        if bool(
            np.any(
                (f_topo[:, 0] == f_topo[:, 1])
                | (f_topo[:, 1] == f_topo[:, 2])
                | (f_topo[:, 0] == f_topo[:, 2])
            )
        ):
            return False
        v_topo = v_rel[np.asarray(rep_indices, dtype=np.int64)]
        n_topo = len(rep_indices)
    else:
        f_topo = f_used
        v_topo = v_rel
        n_topo = n_used

    et = _build_edge_table(f_topo, n_topo)
    if bool(np.any(et.group_count > 2)):
        return False

    # Inconsistent winding check across every interior edge shared by 2 faces.
    is_two = et.group_count == 2
    if bool(np.any(is_two)):
        starts = et.group_start[is_two]
        h0 = et.order[starts]
        h1 = et.order[starts + 1]
        if bool(np.any(et.a[h0] == et.a[h1])):
            return False

    if bool(_pinch_vertices(f_topo, et, n_topo).any()):
        return False

    # Check every closed connected component independently for positive outward volume.
    n_comp, lab = _face_labels(et)
    edge_first_half = et.order[et.group_start]
    edge_comp = lab[edge_first_half // 3]
    is_boundary = et.group_count == 1
    comp_is_open = np.zeros(n_comp, dtype=bool)
    if bool(np.any(is_boundary)):
        comp_is_open[edge_comp[is_boundary]] = True

    for cid in range(n_comp):
        if comp_is_open[cid]:
            continue
        fc = f_topo[lab == cid]
        if len(fc) == 0:
            continue
        vol_c = _signed_volume_shifted(v_topo, fc)
        if vol_c <= 0.0:
            return False

    return True


# =============================================================================
# Exact 2D convex polygon geometry, 2D spatial grid, and rotating calipers
# =============================================================================

_Pt2 = Tuple[float, float]
_Poly2 = List[_Pt2]


def _dedup_poly_2d(poly: _Poly2, dup_tol: float) -> _Poly2:
    if not poly:
        return []
    out: _Poly2 = []
    for p in poly:
        if not out or math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > dup_tol:
            out.append(p)
    while len(out) >= 2 and math.hypot(out[-1][0] - out[0][0], out[-1][1] - out[0][1]) <= dup_tol:
        out.pop()
    return out if len(out) >= 3 else []


def _poly_area_2d(poly: _Poly2) -> float:
    n = len(poly)
    if n < 3:
        return 0.0
    # Shift by first vertex to preserve full float64 accuracy on small slivers.
    x0, y0 = poly[0]
    terms: List[float] = []
    for i in range(1, n - 1):
        ax = poly[i][0] - x0
        ay = poly[i][1] - y0
        bx = poly[i + 1][0] - x0
        by = poly[i + 1][1] - y0
        terms.append(ax * by - ay * bx)
    area = 0.5 * math.fsum(terms)
    return abs(area) if area != 0.0 else 0.0


def _clip_poly_edge_left(poly: _Poly2, ax: float, ay: float, bx: float, by: float, tol: float) -> _Poly2:
    """Clip CCW convex polygon to the closed left half-plane of directed edge (a -> b)."""
    if len(poly) < 3:
        return []
    ex = bx - ax
    ey = by - ay
    elen = math.hypot(ex, ey)
    if elen <= 1e-15:
        return []
    nx = -ey / elen
    ny = ex / elen

    out: _Poly2 = []
    prev = poly[-1]
    prev_d = (prev[0] - ax) * nx + (prev[1] - ay) * ny
    prev_in = prev_d >= -tol
    for curr in poly:
        curr_d = (curr[0] - ax) * nx + (curr[1] - ay) * ny
        curr_in = curr_d >= -tol
        if curr_in:
            if not prev_in:
                denom = prev_d - curr_d
                t = 0.0 if abs(denom) <= 1e-30 else max(0.0, min(1.0, prev_d / denom))
                out.append((prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])))
            out.append(curr)
        elif prev_in:
            denom = prev_d - curr_d
            t = 0.0 if abs(denom) <= 1e-30 else max(0.0, min(1.0, prev_d / denom))
            out.append((prev[0] + t * (curr[0] - prev[0]), prev[1] + t * (curr[1] - prev[1])))
        prev = curr
        prev_d = curr_d
        prev_in = curr_in
    return _dedup_poly_2d(out, dup_tol=tol * 0.1)


def _intersect_convex_with_ccw_poly(subject: _Poly2, clipper: _Poly2, tol: float) -> _Poly2:
    poly = subject
    m = len(clipper)
    for k in range(m):
        a = clipper[k]
        b = clipper[(k + 1) % m]
        poly = _clip_poly_edge_left(poly, a[0], a[1], b[0], b[1], tol)
        if not poly:
            return []
    return poly


def _subtract_convex_poly_2d(subject: _Poly2, clipper: _Poly2, tol: float, area_eps: float) -> List[_Poly2]:
    """Exact non-overlapping convex partition of ``subject \\ clipper``."""
    inter = _intersect_convex_with_ccw_poly(subject, clipper, tol)
    if not inter or _poly_area_2d(inter) <= area_eps:
        return [subject]

    pieces: List[_Poly2] = []
    rem = subject
    m = len(inter)
    for k in range(m):
        a = inter[k]
        b = inter[(k + 1) % m]
        # Right side of directed edge (a -> b) == left side of (b -> a).
        outside = _clip_poly_edge_left(rem, b[0], b[1], a[0], a[1], tol)
        if outside and _poly_area_2d(outside) > area_eps:
            pieces.append(outside)
        rem = _clip_poly_edge_left(rem, a[0], a[1], b[0], b[1], tol)
        if not rem:
            break
    return pieces


def _clip_poly_scalar_ge(
    poly: _Poly2,
    vals: List[float],
    bound: float,
    eps: float,
    dup_tol: float,
) -> Tuple[_Poly2, List[float]]:
    """Clip convex polygon to the exact linear half-plane ``val(q) >= bound - eps``."""
    n = len(poly)
    if n < 3:
        return [], []
    out_p: _Poly2 = []
    out_v: List[float] = []
    prev_p = poly[-1]
    prev_v = vals[-1]
    prev_d = prev_v - bound
    prev_in = prev_d >= -eps
    for i in range(n):
        curr_p = poly[i]
        curr_v = vals[i]
        curr_d = curr_v - bound
        curr_in = curr_d >= -eps
        if curr_in:
            if not prev_in:
                denom = prev_d - curr_d
                t = 0.0 if abs(denom) <= 1e-30 else max(0.0, min(1.0, prev_d / denom))
                ip = (prev_p[0] + t * (curr_p[0] - prev_p[0]), prev_p[1] + t * (curr_p[1] - prev_p[1]))
                iv = prev_v + t * (curr_v - prev_v)
                out_p.append(ip)
                out_v.append(iv)
            out_p.append(curr_p)
            out_v.append(curr_v)
        elif prev_in:
            denom = prev_d - curr_d
            t = 0.0 if abs(denom) <= 1e-30 else max(0.0, min(1.0, prev_d / denom))
            ip = (prev_p[0] + t * (curr_p[0] - prev_p[0]), prev_p[1] + t * (curr_p[1] - prev_p[1]))
            iv = prev_v + t * (curr_v - prev_v)
            out_p.append(ip)
            out_v.append(iv)
        prev_p = curr_p
        prev_v = curr_v
        prev_d = curr_d
        prev_in = curr_in

    if len(out_p) < 3:
        return [], []
    clean_p: _Poly2 = []
    clean_v: List[float] = []
    for p, v in zip(out_p, out_v):
        if not clean_p or math.hypot(p[0] - clean_p[-1][0], p[1] - clean_p[-1][1]) > dup_tol:
            clean_p.append(p)
            clean_v.append(v)
    while len(clean_p) >= 2 and math.hypot(clean_p[-1][0] - clean_p[0][0], clean_p[-1][1] - clean_p[0][1]) <= dup_tol:
        clean_p.pop()
        clean_v.pop()
    if len(clean_p) < 3:
        return [], []
    return clean_p, clean_v


def _clip_poly_scalar_le(
    poly: _Poly2,
    vals: List[float],
    bound: float,
    eps: float,
    dup_tol: float,
) -> Tuple[_Poly2, List[float]]:
    neg_p, neg_v = _clip_poly_scalar_ge(poly, [-v for v in vals], -bound, eps, dup_tol)
    return neg_p, [-v for v in neg_v]


def _eval_tri_height_bary(
    q: _Pt2,
    tri2: Tuple[_Pt2, _Pt2, _Pt2],
    heights: Tuple[float, float, float],
    inv_det: float,
) -> float:
    """Bounded exact barycentric height interpolation inside 2D triangle ``tri2``."""
    p0, p1, p2 = tri2
    dx = q[0] - p0[0]
    dy = q[1] - p0[1]
    e1x = p1[0] - p0[0]
    e1y = p1[1] - p0[1]
    e2x = p2[0] - p0[0]
    e2y = p2[1] - p0[1]
    w1 = (dx * e2y - dy * e2x) * inv_det
    w2 = (e1x * dy - e1y * dx) * inv_det
    w0 = 1.0 - w1 - w2
    # Clamp tiny floating-point overshoot at edges so height strictly stays in [min_h, max_h].
    if w0 < 0.0:
        w0 = 0.0
    if w1 < 0.0:
        w1 = 0.0
    if w2 < 0.0:
        w2 = 0.0
    s = w0 + w1 + w2
    if s > 0.0:
        w0 /= s
        w1 /= s
        w2 /= s
    return w0 * heights[0] + w1 * heights[1] + w2 * heights[2]


class _Grid2D:
    """Exact broad-phase 2D uniform spatial grid with oversized-triangle overflow list."""

    def __init__(
        self,
        umin: np.ndarray,
        vmin: np.ndarray,
        umax: np.ndarray,
        vmax: np.ndarray,
        scale: float,
    ) -> None:
        self.n = int(len(umin))
        self.umin = umin
        self.vmin = vmin
        self.umax = umax
        self.vmax = vmax
        self.pad = 1e-9 * scale
        self.oversized: List[int] = []
        self.cells: Dict[Tuple[int, int], List[int]] = {}
        if self.n == 0:
            self.gx0 = 0.0
            self.gy0 = 0.0
            self.dx = 1.0
            self.dy = 1.0
            self.nx = 1
            self.ny = 1
            return

        gx0 = float(umin.min()) - self.pad
        gy0 = float(vmin.min()) - self.pad
        gx1 = float(umax.max()) + self.pad
        gy1 = float(vmax.max()) + self.pad
        span_x = max(gx1 - gx0, 1e-6 * scale)
        span_y = max(gy1 - gy0, 1e-6 * scale)
        target = max(1.0, min(float(_GRID_MAX_RES), math.sqrt(float(self.n))))
        ratio = math.sqrt(span_x / span_y)
        nx = max(1, min(_GRID_MAX_RES, int(round(target * ratio))))
        ny = max(1, min(_GRID_MAX_RES, int(round(target / max(ratio, 1e-6)))))

        self.gx0 = gx0
        self.gy0 = gy0
        self.dx = span_x / float(nx)
        self.dy = span_y / float(ny)
        self.nx = nx
        self.ny = ny

        inv_dx = 1.0 / self.dx
        inv_dy = 1.0 / self.dy
        ix0_arr = np.clip(np.floor((umin - gx0) * inv_dx).astype(np.int64), 0, nx - 1)
        ix1_arr = np.clip(np.floor((umax - gx0) * inv_dx).astype(np.int64), 0, nx - 1)
        iy0_arr = np.clip(np.floor((vmin - gy0) * inv_dy).astype(np.int64), 0, ny - 1)
        iy1_arr = np.clip(np.floor((vmax - gy0) * inv_dy).astype(np.int64), 0, ny - 1)

        cells = self.cells
        oversized = self.oversized
        for idx in range(self.n):
            ix0 = int(ix0_arr[idx])
            ix1 = int(ix1_arr[idx])
            iy0 = int(iy0_arr[idx])
            iy1 = int(iy1_arr[idx])
            if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > _GRID_OVERSIZE_CELLS:
                oversized.append(idx)
                continue
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    key = (ix, iy)
                    bucket = cells.get(key)
                    if bucket is None:
                        cells[key] = [idx]
                    else:
                        bucket.append(idx)

    def query_aabb(self, q_umin: float, q_vmin: float, q_umax: float, q_vmax: float) -> List[int]:
        if self.n == 0:
            return []
        pad = self.pad
        ix0 = max(0, min(self.nx - 1, int(math.floor((q_umin - pad - self.gx0) / self.dx))))
        ix1 = max(0, min(self.nx - 1, int(math.floor((q_umax + pad - self.gx0) / self.dx))))
        iy0 = max(0, min(self.ny - 1, int(math.floor((q_vmin - pad - self.gy0) / self.dy))))
        iy1 = max(0, min(self.ny - 1, int(math.floor((q_vmax + pad - self.gy0) / self.dy))))
        if q_umax + pad < self.gx0 or q_umin - pad > self.gx0 + self.nx * self.dx:
            return []
        if q_vmax + pad < self.gy0 or q_vmin - pad > self.gy0 + self.ny * self.dy:
            return []

        seen = set()
        out: List[int] = []
        umin = self.umin
        vmin = self.vmin
        umax = self.umax
        vmax = self.vmax
        for idx in self.oversized:
            if (
                float(umax[idx]) >= q_umin - pad
                and float(umin[idx]) <= q_umax + pad
                and float(vmax[idx]) >= q_vmin - pad
                and float(vmin[idx]) <= q_vmax + pad
            ):
                seen.add(idx)
                out.append(idx)
        cells = self.cells
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                bucket = cells.get((ix, iy))
                if not bucket:
                    continue
                for idx in bucket:
                    if idx in seen:
                        continue
                    if (
                        float(umax[idx]) >= q_umin - pad
                        and float(umin[idx]) <= q_umax + pad
                        and float(vmax[idx]) >= q_vmin - pad
                        and float(vmin[idx]) <= q_vmax + pad
                    ):
                        seen.add(idx)
                        out.append(idx)
        return out

    def query_point(self, u: float, v: float) -> List[int]:
        return self.query_aabb(u, v, u, v)

    def query_forward_strip(
        self,
        u_out: _Pt2,
        u_perp: _Pt2,
        proj_min: float,
        perp_lo: float,
        perp_hi: float,
    ) -> List[int]:
        """Exact lossless query of all triangles intersecting the forward half-strip
        ``{p : p · u_out >= proj_min, perp_lo <= p · u_perp <= perp_hi}`` in O(nx + ny + hits)."""
        if self.n == 0:
            return []
        pad = self.pad
        p_min = proj_min - pad
        s_lo = perp_lo - pad
        s_hi = perp_hi + pad
        ox, oy = u_out
        px, py = u_perp
        gx0 = self.gx0
        gy0 = self.gy0
        dx = self.dx
        dy = self.dy
        nx = self.nx
        ny = self.ny
        gx1 = gx0 + nx * dx
        gy1 = gy0 + ny * dy

        umin = self.umin
        vmin = self.vmin
        umax = self.umax
        vmax = self.vmax
        seen: set = set()
        out: List[int] = []

        for idx in self.oversized:
            a0 = float(umin[idx])
            a1 = float(umax[idx])
            b0 = float(vmin[idx])
            b1 = float(vmax[idx])
            if (a1 if ox >= 0.0 else a0) * ox + (b1 if oy >= 0.0 else b0) * oy < p_min:
                continue
            if (a1 if px >= 0.0 else a0) * px + (b1 if py >= 0.0 else b0) * py < s_lo:
                continue
            if (a0 if px >= 0.0 else a1) * px + (b0 if py >= 0.0 else b1) * py > s_hi:
                continue
            seen.add(idx)
            out.append(idx)

        cells = self.cells
        if abs(px) >= abs(py):
            inv_px = 1.0 / px
            inv_dx = 1.0 / dx
            gx_ox_max = max(gx0 * ox, gx1 * ox)
            for iy in range(ny):
                v0 = gy0 + iy * dy
                v1 = v0 + dy
                vp0 = v0 * py
                vp1 = v1 * py
                if vp0 <= vp1:
                    vp_min, vp_max = vp0, vp1
                else:
                    vp_min, vp_max = vp1, vp0
                if px > 0.0:
                    u_lo = (s_lo - vp_max) * inv_px
                    u_hi = (s_hi - vp_min) * inv_px
                else:
                    u_lo = (s_hi - vp_min) * inv_px
                    u_hi = (s_lo - vp_max) * inv_px
                vo_max = v1 * oy if oy >= 0.0 else v0 * oy
                if ox > 1e-12:
                    u_fwd = (p_min - vo_max) / ox
                    if u_fwd > u_lo:
                        u_lo = u_fwd
                elif ox < -1e-12:
                    u_fwd = (p_min - vo_max) / ox
                    if u_fwd < u_hi:
                        u_hi = u_fwd
                elif gx_ox_max + vo_max < p_min:
                    continue
                if u_lo > u_hi:
                    continue
                ix0 = max(0, int(math.floor((u_lo - pad - gx0) * inv_dx)))
                ix1 = min(nx - 1, int(math.floor((u_hi + pad - gx0) * inv_dx)))
                if ix0 > ix1:
                    continue
                for ix in range(ix0, ix1 + 1):
                    bucket = cells.get((ix, iy))
                    if not bucket:
                        continue
                    for idx in bucket:
                        if idx in seen:
                            continue
                        a0 = float(umin[idx])
                        a1 = float(umax[idx])
                        b0 = float(vmin[idx])
                        b1 = float(vmax[idx])
                        if (a1 if ox >= 0.0 else a0) * ox + (b1 if oy >= 0.0 else b0) * oy < p_min:
                            continue
                        if (a1 if px >= 0.0 else a0) * px + (b1 if py >= 0.0 else b0) * py < s_lo:
                            continue
                        if (a0 if px >= 0.0 else a1) * px + (b0 if py >= 0.0 else b1) * py > s_hi:
                            continue
                        seen.add(idx)
                        out.append(idx)
        else:
            inv_py = 1.0 / py
            inv_dy = 1.0 / dy
            gy_oy_max = max(gy0 * oy, gy1 * oy)
            for ix in range(nx):
                u0 = gx0 + ix * dx
                u1 = u0 + dx
                up0 = u0 * px
                up1 = u1 * px
                if up0 <= up1:
                    up_min, up_max = up0, up1
                else:
                    up_min, up_max = up1, up0
                if py > 0.0:
                    v_lo = (s_lo - up_max) * inv_py
                    v_hi = (s_hi - up_min) * inv_py
                else:
                    v_lo = (s_hi - up_min) * inv_py
                    v_hi = (s_lo - up_max) * inv_py
                uo_max = u1 * ox if ox >= 0.0 else u0 * ox
                if oy > 1e-12:
                    v_fwd = (p_min - uo_max) / oy
                    if v_fwd > v_lo:
                        v_lo = v_fwd
                elif oy < -1e-12:
                    v_fwd = (p_min - uo_max) / oy
                    if v_fwd < v_hi:
                        v_hi = v_fwd
                elif gy_oy_max + uo_max < p_min:
                    continue
                if v_lo > v_hi:
                    continue
                iy0 = max(0, int(math.floor((v_lo - pad - gy0) * inv_dy)))
                iy1 = min(ny - 1, int(math.floor((v_hi + pad - gy0) * inv_dy)))
                if iy0 > iy1:
                    continue
                for iy in range(iy0, iy1 + 1):
                    bucket = cells.get((ix, iy))
                    if not bucket:
                        continue
                    for idx in bucket:
                        if idx in seen:
                            continue
                        a0 = float(umin[idx])
                        a1 = float(umax[idx])
                        b0 = float(vmin[idx])
                        b1 = float(vmax[idx])
                        if (a1 if ox >= 0.0 else a0) * ox + (b1 if oy >= 0.0 else b0) * oy < p_min:
                            continue
                        if (a1 if px >= 0.0 else a0) * px + (b1 if py >= 0.0 else b0) * py < s_lo:
                            continue
                        if (a0 if px >= 0.0 else a1) * px + (b0 if py >= 0.0 else b1) * py > s_hi:
                            continue
                        seen.add(idx)
                        out.append(idx)
        return out

    def query_ray(self, q0: _Pt2, u_out: _Pt2, max_t: float) -> List[int]:
        """Exact 2D DDA traversal collecting all candidate indices along ray ``q0 + t * u_out``."""
        if self.n == 0:
            return []
        pad = self.pad
        gx0 = self.gx0
        gy0 = self.gy0
        gx1 = gx0 + self.nx * self.dx
        gy1 = gy0 + self.ny * self.dy

        # Clip ray against grid outer AABB.
        t_min = 0.0
        t_max = max_t
        for o, d, lo, hi in ((q0[0], u_out[0], gx0 - pad, gx1 + pad), (q0[1], u_out[1], gy0 - pad, gy1 + pad)):
            if abs(d) <= 1e-15:
                if o < lo or o > hi:
                    return []
            else:
                t1 = (lo - o) / d
                t2 = (hi - o) / d
                if t1 > t2:
                    t1, t2 = t2, t1
                t_min = max(t_min, t1)
                t_max = min(t_max, t2)
                if t_min > t_max:
                    return []

        seen = set()
        out: List[int] = []
        for idx in self.oversized:
            seen.add(idx)
            out.append(idx)

        ux = q0[0] + t_min * u_out[0]
        vy = q0[1] + t_min * u_out[1]
        ix = max(0, min(self.nx - 1, int(math.floor((ux - gx0) / self.dx))))
        iy = max(0, min(self.ny - 1, int(math.floor((vy - gy0) / self.dy))))

        step_x = 1 if u_out[0] > 0.0 else (-1 if u_out[0] < 0.0 else 0)
        step_y = 1 if u_out[1] > 0.0 else (-1 if u_out[1] < 0.0 else 0)
        if step_x != 0:
            next_bx = gx0 + (ix + (1 if step_x > 0 else 0)) * self.dx
            t_max_x = t_min + (next_bx - ux) / u_out[0]
            t_delta_x = abs(self.dx / u_out[0])
        else:
            t_max_x = float("inf")
            t_delta_x = float("inf")
        if step_y != 0:
            next_by = gy0 + (iy + (1 if step_y > 0 else 0)) * self.dy
            t_max_y = t_min + (next_by - vy) / u_out[1]
            t_delta_y = abs(self.dy / u_out[1])
        else:
            t_max_y = float("inf")
            t_delta_y = float("inf")

        cells = self.cells
        max_steps = self.nx + self.ny + 4
        t_cur = t_min
        for _ in range(max_steps):
            # Include current cell plus 1-cell border if ray passes near a cell boundary.
            for dix in (-1, 0, 1):
                cix = ix + dix
                if cix < 0 or cix >= self.nx:
                    continue
                for diy in (-1, 0, 1):
                    ciy = iy + diy
                    if ciy < 0 or ciy >= self.ny:
                        continue
                    if dix != 0 and diy != 0:
                        continue
                    bucket = cells.get((cix, ciy))
                    if bucket:
                        for idx in bucket:
                            if idx not in seen:
                                seen.add(idx)
                                out.append(idx)
            if t_max_x < t_max_y:
                t_cur = t_max_x
                t_max_x += t_delta_x
                ix += step_x
            else:
                t_cur = t_max_y
                t_max_y += t_delta_y
                iy += step_y
            if t_cur > t_max + pad or ix < 0 or ix >= self.nx or iy < 0 or iy >= self.ny:
                break
        return out


def _cross2(o: _Pt2, a: _Pt2, b: _Pt2) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _max_2d_span_mm(pts: List[_Pt2], scale: float) -> float:
    """Exact maximum 2D Euclidean diameter of a point set via convex hull + rotating calipers."""
    if len(pts) < 2:
        return 0.0
    arr = np.asarray(pts, dtype=np.float64)
    order = np.lexsort((arr[:, 1], arr[:, 0]))
    sorted_pts = arr[order]
    dup_tol = 1e-12 * scale
    dedup: List[_Pt2] = []
    for row in sorted_pts:
        p = (float(row[0]), float(row[1]))
        if not dedup or math.hypot(p[0] - dedup[-1][0], p[1] - dedup[-1][1]) > dup_tol:
            dedup.append(p)
    if len(dedup) < 2:
        return 0.0
    if len(dedup) == 2:
        return math.hypot(dedup[1][0] - dedup[0][0], dedup[1][1] - dedup[0][1])

    lower: List[_Pt2] = []
    for p in dedup:
        while len(lower) >= 2 and _cross2(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: List[_Pt2] = []
    for p in reversed(dedup):
        while len(upper) >= 2 and _cross2(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    h = len(hull)
    if h < 2:
        return math.hypot(dedup[-1][0] - dedup[0][0], dedup[-1][1] - dedup[0][1])

    if h <= 512:
        ha = np.asarray(hull, dtype=np.float64)
        diff = ha[:, None, :] - ha[None, :, :]
        d2 = np.einsum("ijk,ijk->ij", diff, diff)
        max_d2 = float(d2.max())
        if not math.isfinite(max_d2) or max_d2 < 0.0:
            raise MucosaGuideQCError("non-finite bearing support span")
        return math.sqrt(max_d2)

    # Exact O(h) antipodal rotating calipers for large convex hulls.
    max_d2 = 0.0
    j = 1
    for i in range(h):
        ni = (i + 1) % h
        ei_x = hull[ni][0] - hull[i][0]
        ei_y = hull[ni][1] - hull[i][1]
        steps = 0
        while steps < h:
            nj = (j + 1) % h
            # Cross product of edge e_i with (hull[nj] - hull[j]) > 0 advances antipodal j.
            area_diff = ei_x * (hull[nj][1] - hull[j][1]) - ei_y * (hull[nj][0] - hull[j][0])
            if area_diff > 0.0:
                j = nj
                steps += 1
            else:
                break
        nj = (j + 1) % h
        for a_idx in (i, ni):
            ax, ay = hull[a_idx]
            for b_idx in (j, nj):
                bx, by = hull[b_idx]
                d2_val = (bx - ax) * (bx - ax) + (by - ay) * (by - ay)
                if d2_val > max_d2:
                    max_d2 = d2_val
    if not math.isfinite(max_d2) or max_d2 < 0.0:
        raise MucosaGuideQCError("non-finite bearing support span")
    return math.sqrt(max_d2)


# =============================================================================
# Exact lateral flange undercut overhang engine (SO(3)-covariant, zero ray-grid)
# =============================================================================


def _clip_tri3_above_h(
    v0: Tuple[float, float, float],
    v1: Tuple[float, float, float],
    v2: Tuple[float, float, float],
    h_cut: float,
) -> List[Tuple[float, float, float]]:
    """Clip 3D triangle ``(u, v, h)`` to half-space ``h >= h_cut``."""
    verts = (v0, v1, v2)
    out: List[Tuple[float, float, float]] = []
    prev = verts[-1]
    prev_d = prev[2] - h_cut
    prev_in = prev_d >= 0.0
    for curr in verts:
        curr_d = curr[2] - h_cut
        curr_in = curr_d >= 0.0
        if curr_in:
            if not prev_in:
                denom = prev_d - curr_d
                t = 0.0 if abs(denom) <= 1e-30 else max(0.0, min(1.0, prev_d / denom))
                out.append(
                    (
                        prev[0] + t * (curr[0] - prev[0]),
                        prev[1] + t * (curr[1] - prev[1]),
                        h_cut,
                    )
                )
            out.append(curr)
        elif prev_in:
            denom = prev_d - curr_d
            t = 0.0 if abs(denom) <= 1e-30 else max(0.0, min(1.0, prev_d / denom))
            out.append(
                (
                    prev[0] + t * (curr[0] - prev[0]),
                    prev[1] + t * (curr[1] - prev[1]),
                    h_cut,
                )
            )
        prev = curr
        prev_d = curr_d
        prev_in = curr_in
    return out


def _ensure_ccw_poly2(poly: _Poly2) -> _Poly2:
    n = len(poly)
    if n < 3:
        return []
    x0, y0 = poly[0]
    signed2 = 0.0
    for i in range(1, n - 1):
        signed2 += (poly[i][0] - x0) * (poly[i + 1][1] - y0) - (poly[i][1] - y0) * (poly[i + 1][0] - x0)
    if signed2 < 0.0:
        return list(reversed(poly))
    return poly


def _ray_intersect_ccw_poly2(
    q0: _Pt2,
    u_out: _Pt2,
    poly: _Poly2,
    eps_edge: float,
    eps_t: float,
) -> Optional[Tuple[float, float]]:
    """Exact Cyrus-Beck intersection of 2D ray ``q0 + t * u_out`` (``t >= 0``) with CCW convex polygon."""
    m = len(poly)
    if m < 3:
        return None
    t_lo = 0.0
    t_hi = float("inf")
    ux, uy = u_out
    q0x, q0y = q0
    for k in range(m):
        ax, ay = poly[k]
        bx, by = poly[(k + 1) % m]
        ex = bx - ax
        ey = by - ay
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            continue
        nx = -ey / elen
        ny = ex / elen
        num = (q0x - ax) * nx + (q0y - ay) * ny
        den = ux * nx + uy * ny
        if abs(den) <= 1e-14:
            if num < -eps_edge:
                return None
        elif den > 0.0:
            t_cand = -num / den
            if t_cand > t_lo:
                t_lo = t_cand
        else:
            t_cand = -num / den
            if t_cand < t_hi:
                t_hi = t_cand
        if t_lo > t_hi + eps_t:
            return None
    if not math.isfinite(t_hi) or t_hi < -eps_t:
        return None
    if t_lo > t_hi:
        mid = 0.5 * (t_lo + t_hi)
        t_lo = mid
        t_hi = mid
    return max(0.0, t_lo), max(0.0, t_hi)


def _ray_intersect_segment2(
    q0: _Pt2,
    u_out: _Pt2,
    a: _Pt2,
    b: _Pt2,
    eps_t: float,
) -> Optional[float]:
    """Exact minimum ``t >= -eps_t`` where 2D ray ``q0 + t * u_out`` hits segment ``[a, b]``."""
    sx = b[0] - a[0]
    sy = b[1] - a[1]
    ux, uy = u_out
    rx = a[0] - q0[0]
    ry = a[1] - q0[1]
    denom = ux * sy - uy * sx
    slen = math.hypot(sx, sy)
    if slen <= 1e-15:
        perp = abs(rx * uy - ry * ux)
        if perp <= eps_t:
            t_pt = rx * ux + ry * uy
            if t_pt >= -eps_t:
                return max(0.0, t_pt)
        return None
    if abs(denom) <= 1e-14 * slen:
        # Collinear ray & segment check.
        perp = abs(rx * uy - ry * ux)
        if perp > eps_t:
            return None
        ta = rx * ux + ry * uy
        tb = (b[0] - q0[0]) * ux + (b[1] - q0[1]) * uy
        lo = min(ta, tb)
        hi = max(ta, tb)
        if hi < -eps_t:
            return None
        return max(0.0, lo)
    t_ray = (rx * sy - ry * sx) / denom
    u_seg = (rx * uy - ry * ux) / denom
    seg_tol = eps_t / slen
    if t_ray >= -eps_t and -seg_tol <= u_seg <= 1.0 + seg_tol:
        return max(0.0, t_ray)
    return None


def _clip_segment_in_ccw_poly2(
    a: _Pt2,
    b: _Pt2,
    poly: _Poly2,
    eps_edge: float,
) -> Optional[Tuple[_Pt2, _Pt2]]:
    """Exact Cyrus-Beck clip of 2D segment ``[a, b]`` against CCW convex polygon ``poly``."""
    m = len(poly)
    if m < 3:
        return None
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    t_lo = 0.0
    t_hi = 1.0
    for k in range(m):
        px, py = poly[k]
        qx, qy = poly[(k + 1) % m]
        ex = qx - px
        ey = qy - py
        elen = math.hypot(ex, ey)
        if elen <= 1e-15:
            continue
        nx = -ey / elen
        ny = ex / elen
        num = (a[0] - px) * nx + (a[1] - py) * ny
        den = dx * nx + dy * ny
        if abs(den) <= 1e-14 * max(1.0, math.hypot(dx, dy)):
            if num < -eps_edge:
                return None
        elif den > 0.0:
            t_cand = -num / den
            if t_cand > t_lo:
                t_lo = t_cand
        else:
            t_cand = -num / den
            if t_cand < t_hi:
                t_hi = t_cand
        if t_lo > t_hi + 1e-12:
            return None
    if t_lo > t_hi:
        t_mid = 0.5 * (t_lo + t_hi)
        t_lo = t_mid
        t_hi = t_mid
    t_lo = max(0.0, min(1.0, t_lo))
    t_hi = max(0.0, min(1.0, t_hi))
    return (a[0] + t_lo * dx, a[1] + t_lo * dy), (a[0] + t_hi * dx, a[1] + t_hi * dy)


def _intersect_vline_s_with_poly2(s_q: float, poly: _Poly2, eps_s: float) -> List[float]:
    """Return all ``h`` coordinates where vertical line ``s = s_q`` intersects edges of ``poly`` in ``(s, h)``."""
    hs: List[float] = []
    m = len(poly)
    for k in range(m):
        sa, ha = poly[k]
        sb, hb = poly[(k + 1) % m]
        if abs(sa - s_q) <= eps_s:
            hs.append(ha)
        ds = sb - sa
        if abs(ds) > eps_s:
            lo = sa if sa < sb else sb
            hi = sb if sa < sb else sa
            if lo - eps_s <= s_q <= hi + eps_s:
                t = max(0.0, min(1.0, (s_q - sa) / ds))
                hs.append(ha + t * (hb - ha))
    return hs


def _slice_tri_at_height(
    v0: Tuple[float, float, float],
    v1: Tuple[float, float, float],
    v2: Tuple[float, float, float],
    h_plane: float,
    eps_h: float,
    dup_tol: float,
) -> List[_Pt2]:
    verts = (v0, v1, v2)
    hmin = min(v0[2], v1[2], v2[2])
    hmax = max(v0[2], v1[2], v2[2])
    if hmax < h_plane - eps_h or hmin > h_plane + eps_h:
        return []
    pts: List[_Pt2] = []
    for k in range(3):
        a = verts[k]
        b = verts[(k + 1) % 3]
        da = a[2] - h_plane
        db = b[2] - h_plane
        if abs(da) <= eps_h:
            pts.append((a[0], a[1]))
        if (da < -eps_h and db > eps_h) or (da > eps_h and db < -eps_h):
            t = da / (da - db)
            pts.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    uniq: List[_Pt2] = []
    for p in pts:
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > dup_tol for q in uniq):
            uniq.append(p)
    return uniq


def _ray_tri_sw_interval(
    q_s: float,
    q_w: float,
    s0: float,
    w0: float,
    s1: float,
    w1: float,
    s2: float,
    w2: float,
    eps_edge: float,
    eps_t: float,
) -> Optional[Tuple[float, float]]:
    """Exact zero-allocation intersection of ray ``s = q_s, w >= q_w`` with 2D triangle in orthonormal ``(s, w)``."""
    w_lo = math.inf
    w_hi = -math.inf
    if (s0 - eps_edge <= q_s <= s1 + eps_edge) or (s1 - eps_edge <= q_s <= s0 + eps_edge):
        ds = s1 - s0
        if abs(ds) <= 1e-15:
            if abs(q_s - 0.5 * (s0 + s1)) <= eps_edge:
                if w0 < w_lo:
                    w_lo = w0
                if w1 < w_lo:
                    w_lo = w1
                if w0 > w_hi:
                    w_hi = w0
                if w1 > w_hi:
                    w_hi = w1
        else:
            t = (q_s - s0) / ds
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            wv = w0 + t * (w1 - w0)
            if wv < w_lo:
                w_lo = wv
            if wv > w_hi:
                w_hi = wv
    if (s1 - eps_edge <= q_s <= s2 + eps_edge) or (s2 - eps_edge <= q_s <= s1 + eps_edge):
        ds = s2 - s1
        if abs(ds) <= 1e-15:
            if abs(q_s - 0.5 * (s1 + s2)) <= eps_edge:
                if w1 < w_lo:
                    w_lo = w1
                if w2 < w_lo:
                    w_lo = w2
                if w1 > w_hi:
                    w_hi = w1
                if w2 > w_hi:
                    w_hi = w2
        else:
            t = (q_s - s1) / ds
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            wv = w1 + t * (w2 - w1)
            if wv < w_lo:
                w_lo = wv
            if wv > w_hi:
                w_hi = wv
    if (s2 - eps_edge <= q_s <= s0 + eps_edge) or (s0 - eps_edge <= q_s <= s2 + eps_edge):
        ds = s0 - s2
        if abs(ds) <= 1e-15:
            if abs(q_s - 0.5 * (s2 + s0)) <= eps_edge:
                if w2 < w_lo:
                    w_lo = w2
                if w0 < w_lo:
                    w_lo = w0
                if w2 > w_hi:
                    w_hi = w2
                if w0 > w_hi:
                    w_hi = w0
        else:
            t = (q_s - s2) / ds
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            wv = w2 + t * (w0 - w2)
            if wv < w_lo:
                w_lo = wv
            if wv > w_hi:
                w_hi = wv
    if w_lo > w_hi:
        return None
    t0 = w_lo - q_w
    t1 = w_hi - q_w
    if t1 < -eps_t:
        return None
    if t0 < 0.0:
        t0 = 0.0
    if t1 < 0.0:
        t1 = 0.0
    return (t0, t1)


def _merge_intervals_from_zero(intervals: List[Tuple[float, float]], merge_tol: float) -> float:
    """Return the end of the first connected interval union starting at ``t = 0`` (or 0.0)."""
    if not intervals:
        return 0.0
    intervals.sort(key=lambda iv: (iv[0], iv[1]))
    if intervals[0][0] > merge_tol:
        return 0.0
    cur_end = intervals[0][1]
    for lo, hi in intervals[1:]:
        if lo <= cur_end + merge_tol:
            if hi > cur_end:
                cur_end = hi
        else:
            break
    return cur_end if cur_end > merge_tol else 0.0


def _intervals_cover_segment(
    intervals: List[Tuple[float, float]],
    seg_lo: float,
    seg_hi: float,
    merge_tol: float,
) -> bool:
    if seg_hi <= seg_lo + merge_tol:
        return True
    if not intervals:
        return False
    intervals.sort(key=lambda iv: (iv[0], iv[1]))
    cur = seg_lo
    for lo, hi in intervals:
        if hi < cur - merge_tol:
            continue
        if lo > cur + merge_tol:
            return False
        if hi > cur:
            cur = hi
        if cur >= seg_hi - merge_tol:
            return True
    return cur >= seg_hi - merge_tol


def _compute_max_flange_undercut_depth_mm(
    vs_uvh: np.ndarray,
    f_sup: np.ndarray,
    ns_local: np.ndarray,
    vg_uvh: np.ndarray,
    f_guide: np.ndarray,
    scale: float,
) -> float:
    """Compute exact maximum horizontal undercut overhang of the support ridge underneath
    the guide's lateral flange along ``insertion_axis_lps`` (100% ``SO(3)``-covariant).
    """
    g_used = np.unique(f_guide)
    s_used = np.unique(f_sup)
    h_guide_min = float(vg_uvh[g_used, 2].min())
    h_sup_max = float(vs_uvh[s_used, 2].max())
    eps_h = 1e-9 * scale
    eps_t = 1e-7 * scale
    eps_edge = 1e-10 * scale
    dup_tol = 1e-11 * scale
    area_eps = 1e-12 * scale * scale

    if h_guide_min >= h_sup_max - eps_h:
        return 0.0

    # Precompute support triangle vertices and bounds.
    s_v0 = vs_uvh[f_sup[:, 0]]
    s_v1 = vs_uvh[f_sup[:, 1]]
    s_v2 = vs_uvh[f_sup[:, 2]]
    s_umin = np.minimum(np.minimum(s_v0[:, 0], s_v1[:, 0]), s_v2[:, 0])
    s_umax = np.maximum(np.maximum(s_v0[:, 0], s_v1[:, 0]), s_v2[:, 0])
    s_vmin = np.minimum(np.minimum(s_v0[:, 1], s_v1[:, 1]), s_v2[:, 1])
    s_vmax = np.maximum(np.maximum(s_v0[:, 1], s_v1[:, 1]), s_v2[:, 1])
    s_hmin = np.minimum(np.minimum(s_v0[:, 2], s_v1[:, 2]), s_v2[:, 2])
    s_hmax = np.maximum(np.maximum(s_v0[:, 2], s_v1[:, 2]), s_v2[:, 2])

    # Precompute guide triangle vertices and bounds.
    g_v0 = vg_uvh[f_guide[:, 0]]
    g_v1 = vg_uvh[f_guide[:, 1]]
    g_v2 = vg_uvh[f_guide[:, 2]]
    g_umin = np.minimum(np.minimum(g_v0[:, 0], g_v1[:, 0]), g_v2[:, 0])
    g_umax = np.maximum(np.maximum(g_v0[:, 0], g_v1[:, 0]), g_v2[:, 0])
    g_vmin = np.minimum(np.minimum(g_v0[:, 1], g_v1[:, 1]), g_v2[:, 1])
    g_vmax = np.maximum(np.maximum(g_v0[:, 1], g_v1[:, 1]), g_v2[:, 1])
    g_hmin = np.minimum(np.minimum(g_v0[:, 2], g_v1[:, 2]), g_v2[:, 2])
    g_hmax = np.maximum(np.maximum(g_v0[:, 2], g_v1[:, 2]), g_v2[:, 2])

    # Only support triangles extending above h_guide_min can overhang or be undercut beneath the flange.
    active_sup_idx = np.flatnonzero(s_hmax >= h_guide_min - eps_h)
    if len(active_sup_idx) == 0:
        return 0.0

    sup_grid = _Grid2D(
        s_umin[active_sup_idx],
        s_vmin[active_sup_idx],
        s_umax[active_sup_idx],
        s_vmax[active_sup_idx],
        scale,
    )
    guide_grid = _Grid2D(g_umin, g_vmin, g_umax, g_vmax, scale)

    # Guide triangles with positive 2D projection for continuous 2D footprint coverage verification.
    g_area2 = np.abs(
        (g_v1[:, 0] - g_v0[:, 0]) * (g_v2[:, 1] - g_v0[:, 1])
        - (g_v1[:, 1] - g_v0[:, 1]) * (g_v2[:, 0] - g_v0[:, 0])
    )
    guide_has_area = (0.5 * g_area2) > area_eps

    # Support triangles with positive 2D projection (for fast unclipped ray slicing when sk_hmin > h_above_cut).
    s_area2 = np.abs(
        (s_v1[:, 0] - s_v0[:, 0]) * (s_v2[:, 1] - s_v0[:, 1])
        - (s_v1[:, 1] - s_v0[:, 1]) * (s_v2[:, 0] - s_v0[:, 0])
    )
    sup_has_area = (0.5 * s_area2) > area_eps

    # Candidate lateral undercut walls:
    # 1. Strictly reentrant or vertical faces (ns_local[:, 2] <= _NORMAL_AXIS_EPS with nonzero horizontal normal).
    # 2. Upward-facing lateral walls (ns_local[:, 2] > _NORMAL_AXIS_EPS with nonzero horizontal normal) that are
    #    genuinely overhung from strictly above by another support face (e.g. a closed 2-manifold hourglass /
    #    exostosis ridge whose horizontal undercut step meets a slightly outward-flared lower wall). Single-valued
    #    positive-draft occlusal surfaces have zero upper-layer 2D overlap and are filtered out in O(N) cell time.
    nh_horiz = np.hypot(ns_local[active_sup_idx, 0], ns_local[active_sup_idx, 1])
    a_nz = ns_local[active_sup_idx, 2]
    a_hmin = s_hmin[active_sup_idx]
    a_hmax = s_hmax[active_sup_idx]
    a_umin = s_umin[active_sup_idx]
    a_umax = s_umax[active_sup_idx]
    a_vmin = s_vmin[active_sup_idx]
    a_vmax = s_vmax[active_sup_idx]

    g_all_umin = float(g_umin.min())
    g_all_umax = float(g_umax.max())
    g_all_vmin = float(g_vmin.min())
    g_all_vmax = float(g_vmax.max())
    s_all_umin = float(a_umin.min())
    s_all_umax = float(a_umax.max())
    s_all_vmin = float(a_vmin.min())
    s_all_vmax = float(a_vmax.max())

    lat_reent_mask = (
        (nh_horiz > _NORMAL_AXIS_EPS)
        & (a_nz <= _NORMAL_AXIS_EPS)
        & (a_hmin < h_sup_max - eps_h)
    )
    up_cand_mask = (
        (nh_horiz > _NORMAL_AXIS_EPS)
        & (a_nz > _NORMAL_AXIS_EPS)
        & (a_hmin < h_sup_max - eps_h)
    )
    overhung_up = np.zeros(len(active_sup_idx), dtype=bool)

    def _tri_plane_height_at_2d(
        a: Tuple[float, float, float],
        b: Tuple[float, float, float],
        c: Tuple[float, float, float],
        q: _Pt2,
    ) -> Optional[float]:
        du1 = b[0] - a[0]
        dv1 = b[1] - a[1]
        du2 = c[0] - a[0]
        dv2 = c[1] - a[1]
        det = du1 * dv2 - dv1 * du2
        if abs(det) <= 1e-24:
            return None
        inv_d = 1.0 / det
        qu = q[0] - a[0]
        qv = q[1] - a[1]
        w1 = (qu * dv2 - qv * du2) * inv_d
        w2 = (du1 * qv - dv1 * qu) * inv_d
        w0 = 1.0 - w1 - w2
        return w0 * a[2] + w1 * b[2] + w2 * c[2]

    if np.any(up_cand_mask):
        a_f0_l = f_sup[active_sup_idx, 0].tolist()
        a_f1_l = f_sup[active_sup_idx, 1].tolist()
        a_f2_l = f_sup[active_sup_idx, 2].tolist()
        a_nz_l = a_nz.tolist()
        a_hmin_l = a_hmin.tolist()
        a_hmax_l = a_hmax.tolist()
        a_umin_l = a_umin.tolist()
        a_umax_l = a_umax.tolist()
        a_vmin_l = a_vmin.tolist()
        a_vmax_l = a_vmax.tolist()
        a_sup_l = active_sup_idx.tolist()
        a_has_area_l = sup_has_area[active_sup_idx].tolist()
        s_v0_l = s_v0.tolist()
        s_v1_l = s_v1.tolist()
        s_v2_l = s_v2.tolist()
        sup_poly_cache: Dict[int, Optional[_Poly2]] = {}

        def _get_sup_poly2(loc_m: int) -> Optional[_Poly2]:
            cached = sup_poly_cache.get(loc_m)
            if cached is not None or loc_m in sup_poly_cache:
                return cached
            sm = a_sup_l[loc_m]
            v0m = s_v0_l[sm]
            v1m = s_v1_l[sm]
            v2m = s_v2_l[sm]
            pm = _ensure_ccw_poly2([(v0m[0], v0m[1]), (v1m[0], v1m[1]), (v2m[0], v2m[1])])
            res = pm if len(pm) == 3 else None
            sup_poly_cache[loc_m] = res
            return res

        def _tri2_strictly_separated(pa: _Poly2, pb: _Poly2, sep_tol: float) -> bool:
            p0, p1, p2 = pa
            q0, q1, q2 = pb
            for a0, a1, r0, r1, r2 in (
                (p0, p1, q0, q1, q2),
                (p1, p2, q0, q1, q2),
                (p2, p0, q0, q1, q2),
                (q0, q1, p0, p1, p2),
                (q1, q2, p0, p1, p2),
                (q2, q0, p0, p1, p2),
            ):
                ex = a1[0] - a0[0]
                ey = a1[1] - a0[1]
                elen = math.hypot(ex, ey)
                if elen <= 1e-15:
                    continue
                thresh = sep_tol * elen
                if (
                    (ex * (r0[1] - a0[1]) - ey * (r0[0] - a0[0])) <= thresh
                    and (ex * (r1[1] - a0[1]) - ey * (r1[0] - a0[0])) <= thresh
                    and (ex * (r2[1] - a0[1]) - ey * (r2[0] - a0[0])) <= thresh
                ):
                    return True
            return False

        def _pair_overhangs_upward(loc_i: int, loc_k: int) -> bool:
            if not a_has_area_l[loc_k]:
                return False
            # On a consistently oriented manifold, two upward faces sharing an edge cannot overlap in 2D interior.
            if a_nz_l[loc_k] > _NORMAL_AXIS_EPS:
                i0, i1, i2 = a_f0_l[loc_i], a_f1_l[loc_i], a_f2_l[loc_i]
                k0, k1, k2 = a_f0_l[loc_k], a_f1_l[loc_k], a_f2_l[loc_k]
                shared = (i0 == k0 or i0 == k1 or i0 == k2) + (i1 == k0 or i1 == k1 or i1 == k2) + (
                    i2 == k0 or i2 == k1 or i2 == k2
                )
                if shared >= 2:
                    return False

            pk = _get_sup_poly2(loc_k)
            if pk is None:
                return False
            pi = _get_sup_poly2(loc_i)
            if pi is None:
                return False
            si_f = a_sup_l[loc_i]
            sk_f = a_sup_l[loc_k]
            vi0 = s_v0_l[si_f]
            vi1 = s_v1_l[si_f]
            vi2 = s_v2_l[si_f]
            vk0 = s_v0_l[sk_f]
            vk1 = s_v1_l[sk_f]
            vk2 = s_v2_l[sk_f]
            svi0 = (vi0[0], vi0[1], vi0[2])
            svi1 = (vi1[0], vi1[1], vi1[2])
            svi2 = (vi2[0], vi2[1], vi2[2])
            svk0 = (vk0[0], vk0[1], vk0[2])
            svk1 = (vk1[0], vk1[1], vk1[2])
            svk2 = (vk2[0], vk2[1], vk2[2])

            if not a_has_area_l[loc_i]:
                # Near-vertical flared wall (sliver 2D projection): test centroid against pk.
                cq = ((vi0[0] + vi1[0] + vi2[0]) / 3.0, (vi0[1] + vi1[1] + vi2[1]) / 3.0)
                ch = (vi0[2] + vi1[2] + vi2[2]) / 3.0
                for k_e in range(3):
                    e0 = pk[k_e]
                    e1 = pk[(k_e + 1) % 3]
                    ex = e1[0] - e0[0]
                    ey = e1[1] - e0[1]
                    elen = math.hypot(ex, ey)
                    if elen > 1e-15 and (ex * (cq[1] - e0[1]) - ey * (cq[0] - e0[0])) < -eps_edge * elen:
                        return False
                hk = _tri_plane_height_at_2d(svk0, svk1, svk2, cq)
                return hk is not None and hk > ch + eps_h

            if _tri2_strictly_separated(pi, pk, eps_edge):
                return False
            inter = _intersect_convex_with_ccw_poly(pi, pk, eps_edge)
            if len(inter) < 3 or _poly_area_2d(inter) <= area_eps:
                return False
            for q_pt in inter:
                hi = _tri_plane_height_at_2d(svi0, svi1, svi2, q_pt)
                hk = _tri_plane_height_at_2d(svk0, svk1, svk2, q_pt)
                if hi is not None and hk is not None and hk > hi + eps_h:
                    return True
            return False

        # Pre-filter upward candidates that pass O(1) guide-AABB separating-axis visibility.
        up_vis_mask = up_cand_mask.copy()
        up_idxs_all = np.flatnonzero(up_cand_mask)
        if len(up_idxs_all) > 0:
            s_up = active_sup_idx[up_idxs_all]
            u_ox = ns_local[s_up, 0] / nh_horiz[up_idxs_all]
            u_oy = ns_local[s_up, 1] / nh_horiz[up_idxs_all]
            u_px = -u_oy
            u_py = u_ox
            gp_max = np.where(u_ox >= 0.0, g_all_umax, g_all_umin) * u_ox + np.where(
                u_oy >= 0.0, g_all_vmax, g_all_vmin
            ) * u_oy
            cp_min = np.where(u_ox >= 0.0, a_umin[up_idxs_all], a_umax[up_idxs_all]) * u_ox + np.where(
                u_oy >= 0.0, a_vmin[up_idxs_all], a_vmax[up_idxs_all]
            ) * u_oy
            g_plo = np.where(u_px >= 0.0, g_all_umin, g_all_umax) * u_px + np.where(
                u_py >= 0.0, g_all_vmin, g_all_vmax
            ) * u_py
            g_phi = np.where(u_px >= 0.0, g_all_umax, g_all_umin) * u_px + np.where(
                u_py >= 0.0, g_all_vmax, g_all_vmin
            ) * u_py
            c_plo = np.where(u_px >= 0.0, a_umin[up_idxs_all], a_umax[up_idxs_all]) * u_px + np.where(
                u_py >= 0.0, a_vmin[up_idxs_all], a_vmax[up_idxs_all]
            ) * u_py
            c_phi = np.where(u_px >= 0.0, a_umax[up_idxs_all], a_umin[up_idxs_all]) * u_px + np.where(
                u_py >= 0.0, a_vmax[up_idxs_all], a_vmin[up_idxs_all]
            ) * u_py
            culled = (gp_max < cp_min - eps_t) | (g_phi < c_plo - eps_t) | (g_plo > c_phi + eps_t)
            up_vis_mask[up_idxs_all[culled]] = False

        overhung_up_l = overhung_up.tolist()
        up_vis_l = up_vis_mask.tolist()

        # 1. Check oversized upper covering faces (e.g. wide occlusal cap above flared lower wall in hourglass ridge).
        up_vis_idx = np.flatnonzero(up_vis_mask)
        oversized_set = set(sup_grid.oversized)
        if len(up_vis_idx) > 0 and sup_grid.oversized:
            for loc_k in sup_grid.oversized:
                if abs(a_nz_l[loc_k]) <= _NORMAL_AXIS_EPS or not a_has_area_l[loc_k]:
                    continue
                k_hmax = a_hmax_l[loc_k]
                k_u0 = a_umin_l[loc_k] - eps_edge
                k_u1 = a_umax_l[loc_k] + eps_edge
                k_v0 = a_vmin_l[loc_k] - eps_edge
                k_v1 = a_vmax_l[loc_k] + eps_edge
                ov_m = (
                    (a_hmin[up_vis_idx] < k_hmax - eps_h)
                    & (a_umax[up_vis_idx] >= k_u0)
                    & (a_umin[up_vis_idx] <= k_u1)
                    & (a_vmax[up_vis_idx] >= k_v0)
                    & (a_vmin[up_vis_idx] <= k_v1)
                )
                for loc_i in up_vis_idx[ov_m].tolist():
                    if not overhung_up_l[loc_i] and loc_i != loc_k and _pair_overhangs_upward(loc_i, loc_k):
                        overhung_up_l[loc_i] = True

            # 1b. Symmetrically check oversized upward/lower faces (spanning > _GRID_OVERSIZE_CELLS cells,
            #     e.g. long rotated flared lower walls) against ALL covering faces (ordinary + oversized).
            oversized_up = [m for m in sup_grid.oversized if up_vis_l[m] and not overhung_up_l[m]]
            if oversized_up:
                cover_idx = np.flatnonzero(
                    (np.abs(a_nz) > _NORMAL_AXIS_EPS) & sup_has_area[active_sup_idx]
                )
                if len(cover_idx) > 0:
                    if len(cover_idx) > 1:
                        cover_idx = cover_idx[np.argsort(-a_hmax[cover_idx], kind="mergesort")]
                    neg_cov_hmax = -a_hmax[cover_idx]
                    cov_umin = a_umin[cover_idx]
                    cov_umax = a_umax[cover_idx]
                    cov_vmin = a_vmin[cover_idx]
                    cov_vmax = a_vmax[cover_idx]
                    for loc_i in oversized_up:
                        if overhung_up_l[loc_i]:
                            continue
                        i_hmin_cut = a_hmin_l[loc_i] + eps_h
                        hi_end = int(np.searchsorted(neg_cov_hmax, -i_hmin_cut, side="left"))
                        if hi_end == 0:
                            continue
                        i_u0 = a_umin_l[loc_i] - eps_edge
                        i_u1 = a_umax_l[loc_i] + eps_edge
                        i_v0 = a_vmin_l[loc_i] - eps_edge
                        i_v1 = a_vmax_l[loc_i] + eps_edge
                        ov_c = (
                            (cov_umax[:hi_end] >= i_u0)
                            & (cov_umin[:hi_end] <= i_u1)
                            & (cov_vmax[:hi_end] >= i_v0)
                            & (cov_vmin[:hi_end] <= i_v1)
                        )
                        for loc_k in cover_idx[:hi_end][ov_c].tolist():
                            if loc_k != loc_i and _pair_overhangs_upward(loc_i, loc_k):
                                overhung_up_l[loc_i] = True
                                break

        # 2. Check cell-local pairs in sup_grid using pure Python lists (descending a_hmax early break).
        if any(up_vis_l[m] and not overhung_up_l[m] and m not in oversized_set for m in up_vis_idx.tolist()):
            for bucket in sup_grid.cells.values():
                nb = len(bucket)
                if nb < 2:
                    continue
                has_unmarked = False
                for m in bucket:
                    if up_vis_l[m] and not overhung_up_l[m]:
                        has_unmarked = True
                        break
                if not has_unmarked:
                    continue
                b_sorted = sorted(bucket, key=a_hmax_l.__getitem__, reverse=True)
                for a_pos in range(nb):
                    loc_i = b_sorted[a_pos]
                    if not up_vis_l[loc_i] or overhung_up_l[loc_i]:
                        continue
                    i_hmin_cut = a_hmin_l[loc_i] + eps_h
                    i_u0 = a_umin_l[loc_i] - eps_edge
                    i_u1 = a_umax_l[loc_i] + eps_edge
                    i_v0 = a_vmin_l[loc_i] - eps_edge
                    i_v1 = a_vmax_l[loc_i] + eps_edge
                    for b_pos in range(nb):
                        if a_pos == b_pos:
                            continue
                        loc_k = b_sorted[b_pos]
                        if a_hmax_l[loc_k] <= i_hmin_cut:
                            break
                        if abs(a_nz_l[loc_k]) <= _NORMAL_AXIS_EPS:
                            continue
                        if (
                            a_umax_l[loc_k] < i_u0
                            or a_umin_l[loc_k] > i_u1
                            or a_vmax_l[loc_k] < i_v0
                            or a_vmin_l[loc_k] > i_v1
                        ):
                            continue
                        if _pair_overhangs_upward(loc_i, loc_k):
                            overhung_up_l[loc_i] = True
                            break

        overhung_up = np.asarray(overhung_up_l, dtype=bool)

    lat_local = np.flatnonzero(lat_reent_mask | overhung_up)
    if len(lat_local) == 0:
        return 0.0

    # Exact lossless branch-and-bound upper bound on each lateral face's maximum possible overhang:
    # ub(si) = max_{p in support AABB}(p · u_out) - min_{v in tri(si)}(v · u_out).
    # Sorting lat_local by ub descending raises max_undercut immediately and lets the loop break
    # once ub <= max_undercut (skipping thousands of outer/mid faces on large real IOS patches!).
    lat_si_arr = active_sup_idx[lat_local]
    lat_nh = nh_horiz[lat_local]
    lat_ox = ns_local[lat_si_arr, 0] / lat_nh
    lat_oy = ns_local[lat_si_arr, 1] / lat_nh
    lat_s_proj_max = np.where(lat_ox >= 0.0, s_all_umax, s_all_umin) * lat_ox + np.where(
        lat_oy >= 0.0, s_all_vmax, s_all_vmin
    ) * lat_oy
    lat_t_proj_min = np.minimum(
        np.minimum(
            s_v0[lat_si_arr, 0] * lat_ox + s_v0[lat_si_arr, 1] * lat_oy,
            s_v1[lat_si_arr, 0] * lat_ox + s_v1[lat_si_arr, 1] * lat_oy,
        ),
        s_v2[lat_si_arr, 0] * lat_ox + s_v2[lat_si_arr, 1] * lat_oy,
    )
    lat_ub = lat_s_proj_max - lat_t_proj_min
    if len(lat_local) > 1:
        ord_lat = np.argsort(-lat_ub, kind="mergesort")
        lat_local = lat_local[ord_lat]
        lat_ub = lat_ub[ord_lat]

    cover_tol = max(eps_edge, 1e-9 * scale)

    def _evaluate_undercut_at_point(
        q_p: _Pt2,
        h_p: float,
        u_out: _Pt2,
        u_perp: _Pt2,
        src_si: int,
        src_is_reentrant: bool,
        strip_sup: List[
            Tuple[
                int,
                float,
                float,
                float,
                float,
                float,
                float,
                bool,
                float,
                float,
                float,
                float,
                float,
                float,
                Tuple[float, float, float],
                Tuple[float, float, float],
                Tuple[float, float, float],
            ]
        ],
        strip_guide: List[
            Tuple[
                int,
                float,
                float,
                float,
                float,
                float,
                bool,
                float,
                float,
                float,
                float,
                float,
                float,
                Tuple[float, float, float],
                Tuple[float, float, float],
                Tuple[float, float, float],
            ]
        ],
        cur_max: float,
    ) -> float:
        if h_p < h_guide_min - 4.0 * eps_h or h_p >= h_sup_max - eps_h:
            return 0.0
        h_above_cut = h_p + eps_h
        q_s = q_p[0] * u_perp[0] + q_p[1] * u_perp[1]
        q_w = q_p[0] * u_out[0] + q_p[1] * u_out[1]

        # strip_sup is sorted by sk_w_lo ascending:
        # 1. Verify local cover FIRST on only the few triangles with sk_w_lo <= q_w + cover_tol.
        # 2. Use zero-allocation (s, w) triangle slicing whenever sk_hmin > h_above_cut (~95% of faces).
        has_local_cover = False
        sup_intervals: List[Tuple[float, float]] = []
        cur_reach = 0.0
        n_ss = len(strip_sup)
        idx_ss = 0

        while idx_ss < n_ss:
            (
                sk,
                sk_s_lo,
                sk_s_hi,
                sk_w_lo,
                sk_w_hi,
                sk_hmin,
                sk_hmax,
                sk_area_ok,
                s0k,
                w0k,
                s1k,
                w1k,
                s2k,
                w2k,
                sv0,
                sv1,
                sv2,
            ) = strip_sup[idx_ss]
            if sk_w_lo > q_w + cover_tol:
                break
            idx_ss += 1
            if sk_hmax <= h_above_cut or sk_w_hi <= q_w + eps_t:
                continue
            if q_s < sk_s_lo - eps_t or q_s > sk_s_hi + eps_t:
                continue
            iv: Optional[Tuple[float, float]]
            if sk_hmin > h_above_cut:
                if not sk_area_ok:
                    continue
                iv = _ray_tri_sw_interval(q_s, q_w, s0k, w0k, s1k, w1k, s2k, w2k, eps_edge, eps_t)
            else:
                clipped = _clip_tri3_above_h(sv0, sv1, sv2, h_above_cut)
                if len(clipped) < 3:
                    continue
                p2 = _ensure_ccw_poly2([(c[0], c[1]) for c in clipped])
                if _poly_area_2d(p2) <= area_eps:
                    continue
                iv = _ray_intersect_ccw_poly2(q_p, u_out, p2, eps_edge, eps_t)
            if iv is None:
                continue
            sup_intervals.append(iv)
            if iv[1] > cur_reach:
                cur_reach = iv[1]
            if not has_local_cover and iv[0] <= cover_tol and iv[1] > eps_t:
                if sk == src_si:
                    if src_is_reentrant:
                        has_local_cover = True
                elif sk_hmin > h_above_cut:
                    has_local_cover = True
                else:
                    t_ent = iv[0] if iv[0] > 0.0 else 0.0
                    q_ent = (q_p[0] + t_ent * u_out[0], q_p[1] + t_ent * u_out[1])
                    h_over = _tri_plane_height_at_2d(sv0, sv1, sv2, q_ent)
                    if h_over is not None and h_over > h_above_cut:
                        has_local_cover = True

        if not has_local_cover:
            return 0.0

        # Fast lossless upper bound on remaining connected sweep before slicing distant triangles.
        rem_reach = cur_reach
        scan_j = idx_ss
        while scan_j < n_ss:
            item_s = strip_sup[scan_j]
            if item_s[3] - q_w > rem_reach + eps_t:
                break
            scan_j += 1
            if item_s[6] <= h_above_cut or item_s[4] <= q_w + eps_t:
                continue
            if q_s < item_s[1] - eps_t or q_s > item_s[2] + eps_t:
                continue
            w_end = item_s[4] - q_w
            if w_end > rem_reach:
                rem_reach = w_end

        if rem_reach <= eps_t or rem_reach <= cur_max:
            return 0.0

        for j_ss in range(idx_ss, scan_j):
            (
                _sk,
                sk_s_lo,
                sk_s_hi,
                sk_w_lo,
                sk_w_hi,
                sk_hmin,
                sk_hmax,
                sk_area_ok,
                s0k,
                w0k,
                s1k,
                w1k,
                s2k,
                w2k,
                sv0,
                sv1,
                sv2,
            ) = strip_sup[j_ss]
            if sk_w_lo - q_w > cur_reach + eps_t:
                break
            if sk_hmax <= h_above_cut or sk_w_hi <= q_w + eps_t:
                continue
            if q_s < sk_s_lo - eps_t or q_s > sk_s_hi + eps_t:
                continue
            if sk_hmin > h_above_cut:
                if not sk_area_ok:
                    continue
                iv = _ray_tri_sw_interval(q_s, q_w, s0k, w0k, s1k, w1k, s2k, w2k, eps_edge, eps_t)
            else:
                clipped = _clip_tri3_above_h(sv0, sv1, sv2, h_above_cut)
                if len(clipped) < 3:
                    continue
                p2 = _ensure_ccw_poly2([(c[0], c[1]) for c in clipped])
                if _poly_area_2d(p2) <= area_eps:
                    continue
                iv = _ray_intersect_ccw_poly2(q_p, u_out, p2, eps_edge, eps_t)
            if iv is not None:
                sup_intervals.append(iv)
                if iv[1] > cur_reach:
                    cur_reach = iv[1]

        t_overhang = _merge_intervals_from_zero(sup_intervals, merge_tol=eps_t)
        if t_overhang <= eps_t or t_overhang <= cur_max:
            return 0.0

        # Verify guide's lateral flange actually flanks this undercut at height h_p along +u_out
        # AND guide 2D footprint continuously bridges the crest exit [t_overhang, t_guide]
        # (never jumping across empty tongue/palate space to an unrelated arch side).
        min_t_guide: Optional[float] = None
        guide_2d_intervals: List[Tuple[float, float]] = []
        for (
            _gi,
            gi_s_lo,
            gi_s_hi,
            gi_w_hi,
            gh_min_i,
            gh_max_i,
            g_area_ok,
            gs0,
            gw0,
            gs1,
            gw1,
            gs2,
            gw2,
            gv0,
            gv1,
            gv2,
        ) in strip_guide:
            if q_s < gi_s_lo - eps_t or q_s > gi_s_hi + eps_t or gi_w_hi < q_w - eps_t:
                continue
            if g_area_ok:
                giv = _ray_tri_sw_interval(q_s, q_w, gs0, gw0, gs1, gw1, gs2, gw2, eps_edge, eps_t)
                if giv is not None:
                    guide_2d_intervals.append(giv)
            if gh_min_i - 4.0 * eps_h <= h_p <= gh_max_i + 4.0 * eps_h:
                h_slice = min(max(h_p, gh_min_i), gh_max_i)
                spts = _slice_tri_at_height(gv0, gv1, gv2, h_slice, 4.0 * eps_h, dup_tol)
                hit_t: Optional[float] = None
                if len(spts) == 1:
                    hit_t = _ray_intersect_segment2(q_p, u_out, spts[0], spts[0], eps_t)
                elif len(spts) == 2:
                    hit_t = _ray_intersect_segment2(q_p, u_out, spts[0], spts[1], eps_t)
                elif len(spts) >= 3:
                    ccw_s = _ensure_ccw_poly2(spts)
                    siv = _ray_intersect_ccw_poly2(q_p, u_out, ccw_s, eps_edge, eps_t)
                    if siv is not None:
                        hit_t = siv[0]
                if hit_t is not None and (min_t_guide is None or hit_t < min_t_guide):
                    min_t_guide = hit_t

        if min_t_guide is None:
            return 0.0

        # Ensure the guide's 2D footprint covers the overhang crest exit and bridges to the flange hit.
        if min_t_guide <= t_overhang + eps_t:
            # Flange hugs directly inside/against the undercut; verify guide overlaps [0, t_overhang].
            if not guide_2d_intervals:
                return 0.0
            return t_overhang
        if _intervals_cover_segment(guide_2d_intervals, t_overhang, min_t_guide, merge_tol=eps_t):
            return t_overhang
        return 0.0

    max_undercut = 0.0
    lat_local_l = lat_local.tolist()
    lat_ub_l = lat_ub.tolist()

    for idx_lat in range(len(lat_local_l)):
        # Lossless branch-and-bound termination: lat_ub is sorted descending.
        if lat_ub_l[idx_lat] <= max(eps_t, max_undercut):
            break
        loc_idx = lat_local_l[idx_lat]
        si = int(active_sup_idx[loc_idx])
        nh_len = float(nh_horiz[loc_idx])
        u_out = (float(ns_local[si, 0]) / nh_len, float(ns_local[si, 1]) / nh_len)
        u_perp = (-u_out[1], u_out[0])
        src_is_reentrant = float(ns_local[si, 2]) < -_NORMAL_AXIS_EPS

        v0 = (float(s_v0[si, 0]), float(s_v0[si, 1]), float(s_v0[si, 2]))
        v1 = (float(s_v1[si, 0]), float(s_v1[si, 1]), float(s_v1[si, 2]))
        v2 = (float(s_v2[si, 0]), float(s_v2[si, 1]), float(s_v2[si, 2]))

        # Clip lateral support triangle to h >= h_guide_min (exact flange floor).
        clipped = _clip_tri3_above_h(v0, v1, v2, h_guide_min)
        if len(clipped) < 3:
            # Handle bottom-edge tangency when SE(3) 1000 mm roundoff (~1e-13) puts h_max within 4*eps_h of h_guide_min.
            clipped = _clip_tri3_above_h(v0, v1, v2, min(h_guide_min, float(s_hmax[si]) - 1e-12 * scale))
            if len(clipped) < 3:
                continue

        # Exact lossless SO(3)-covariant separating-axis cull against guide 2D AABB:
        # skips distant skirts (e.g., disjoint 300-face meshes) in O(1) without ever disabling
        # undercut footprint/height-clipping or overhanging-vertex back-projection.
        g_proj_max = (g_all_umax if u_out[0] >= 0.0 else g_all_umin) * u_out[0] + (
            g_all_vmax if u_out[1] >= 0.0 else g_all_vmin
        ) * u_out[1]
        c_projs = [c[0] * u_out[0] + c[1] * u_out[1] for c in clipped]
        c_proj_min = min(c_projs)
        c_proj_max = max(c_projs)
        if g_proj_max < c_proj_min - eps_t:
            continue
        g_perp_lo = (g_all_umin if u_perp[0] >= 0.0 else g_all_umax) * u_perp[0] + (
            g_all_vmin if u_perp[1] >= 0.0 else g_all_vmax
        ) * u_perp[1]
        g_perp_hi = (g_all_umax if u_perp[0] >= 0.0 else g_all_umin) * u_perp[0] + (
            g_all_vmax if u_perp[1] >= 0.0 else g_all_vmin
        ) * u_perp[1]
        c_perps = [c[0] * u_perp[0] + c[1] * u_perp[1] for c in clipped]
        c_perp_lo = min(c_perps)
        c_perp_hi = max(c_perps)
        if g_perp_hi < c_perp_lo - eps_t or g_perp_lo > c_perp_hi + eps_t:
            continue

        # Exact SO(3)-covariant (s, h) plane bijection on lateral support triangle si:
        # det_sh == (s1 - s0)*(h2 - h0) - (h1 - h0)*(s2 - s0) == ||(N_u, N_v)|| > 0.
        s0 = v0[0] * u_perp[0] + v0[1] * u_perp[1]
        s1 = v1[0] * u_perp[0] + v1[1] * u_perp[1]
        s2 = v2[0] * u_perp[0] + v2[1] * u_perp[1]
        ds1 = s1 - s0
        dh1 = v1[2] - v0[2]
        ds2 = s2 - s0
        dh2 = v2[2] - v0[2]
        det_sh = ds1 * dh2 - dh1 * ds2
        if abs(det_sh) <= 1e-24:
            continue
        inv_det_sh = 1.0 / det_sh

        def _sh_to_uvh(s_val: float, h_val: float) -> Tuple[_Pt2, float]:
            d_s = s_val - s0
            d_h = h_val - v0[2]
            b1 = (d_s * dh2 - d_h * ds2) * inv_det_sh
            b2 = (ds1 * d_h - dh1 * d_s) * inv_det_sh
            b0 = 1.0 - b1 - b2
            if b0 < 0.0:
                b0 = 0.0
            if b1 < 0.0:
                b1 = 0.0
            if b2 < 0.0:
                b2 = 0.0
            bsum = b0 + b1 + b2
            if bsum > 0.0:
                inv_b = 1.0 / bsum
                b0 *= inv_b
                b1 *= inv_b
                b2 *= inv_b
            return (
                (b0 * v0[0] + b1 * v1[0] + b2 * v2[0], b0 * v0[1] + b1 * v1[1] + b2 * v2[1]),
                b0 * v0[2] + b1 * v1[2] + b2 * v2[2],
            )

        p0_sh = _ensure_ccw_poly2([(c[0] * u_perp[0] + c[1] * u_perp[1], c[2]) for c in clipped])
        tri_hmin = min(c[2] for c in clipped)
        tri_hmax = max(c[2] for c in clipped)
        bound_sh_tol = 4.0 * eps_h

        # Exact support forward-strip query bounded strictly by the support mesh extent (never g_all_*):
        # guarantees SE(3)-invariant overhanging cusp detection even when the guide hugs inside the undercut.
        ov_sup = sup_grid.query_forward_strip(
            u_out,
            u_perp,
            c_proj_min - eps_t,
            c_perp_lo - eps_t,
            c_perp_hi + eps_t,
        )
        strip_sup: List[
            Tuple[
                int,
                float,
                float,
                float,
                float,
                float,
                float,
                bool,
                float,
                float,
                float,
                float,
                float,
                float,
                Tuple[float, float, float],
                Tuple[float, float, float],
                Tuple[float, float, float],
            ]
        ] = []
        sup_ov_max_w = -math.inf
        has_any_local_sup = src_is_reentrant
        ox, oy = u_out
        px, py = u_perp
        for loc_k in ov_sup:
            sk = int(active_sup_idx[loc_k])
            sk_hmax = float(s_hmax[sk])
            if sk_hmax <= tri_hmin + eps_h:
                continue
            sv0 = (float(s_v0[sk, 0]), float(s_v0[sk, 1]), float(s_v0[sk, 2]))
            sv1 = (float(s_v1[sk, 0]), float(s_v1[sk, 1]), float(s_v1[sk, 2]))
            sv2 = (float(s_v2[sk, 0]), float(s_v2[sk, 1]), float(s_v2[sk, 2]))
            w0_k = sv0[0] * ox + sv0[1] * oy
            w1_k = sv1[0] * ox + sv1[1] * oy
            w2_k = sv2[0] * ox + sv2[1] * oy
            sk_w_hi = max(w0_k, w1_k, w2_k)
            if sk_w_hi <= c_proj_min + eps_t:
                continue
            s0_k = sv0[0] * px + sv0[1] * py
            s1_k = sv1[0] * px + sv1[1] * py
            s2_k = sv2[0] * px + sv2[1] * py
            sk_s_lo = min(s0_k, s1_k, s2_k)
            sk_s_hi = max(s0_k, s1_k, s2_k)
            if sk_s_hi < c_perp_lo - eps_t or sk_s_lo > c_perp_hi + eps_t:
                continue
            sk_w_lo = min(w0_k, w1_k, w2_k)
            if sk_w_hi > sup_ov_max_w:
                sup_ov_max_w = sk_w_hi
            if not has_any_local_sup and sk != si and sk_w_lo <= c_proj_max + cover_tol:
                has_any_local_sup = True
            strip_sup.append(
                (
                    sk,
                    sk_s_lo,
                    sk_s_hi,
                    sk_w_lo,
                    sk_w_hi,
                    float(s_hmin[sk]),
                    sk_hmax,
                    bool(sup_has_area[sk]),
                    s0_k,
                    w0_k,
                    s1_k,
                    w1_k,
                    s2_k,
                    w2_k,
                    sv0,
                    sv1,
                    sv2,
                )
            )

        if not strip_sup or not has_any_local_sup or (sup_ov_max_w - c_proj_min) <= max(eps_t, max_undercut):
            continue

        # Sort strip_sup by sk_w_lo ascending and compute exact lossless connected-envelope reach_w:
        # any triangle past a gap > eps_t from [c_proj_min, reach_w] can never connect to clipped!
        strip_sup.sort(key=lambda item: item[3])
        reach_w = c_proj_max
        cut_ss = 0
        for item_ss in strip_sup:
            if item_ss[3] > reach_w + eps_t:
                break
            if item_ss[4] > reach_w:
                reach_w = item_ss[4]
            cut_ss += 1
        if cut_ss == 0 or (reach_w - c_proj_min) <= max(eps_t, max_undercut):
            continue
        if cut_ss < len(strip_sup):
            strip_sup = strip_sup[:cut_ss]

        # Exact guide forward-strip query (independent of support swath; O(nx + ny + hits)).
        near_g = guide_grid.query_forward_strip(
            u_out,
            u_perp,
            c_proj_min - eps_t,
            c_perp_lo - eps_t,
            c_perp_hi + eps_t,
        )
        if not near_g:
            continue
        strip_guide: List[
            Tuple[
                int,
                float,
                float,
                float,
                float,
                float,
                bool,
                float,
                float,
                float,
                float,
                float,
                float,
                Tuple[float, float, float],
                Tuple[float, float, float],
                Tuple[float, float, float],
            ]
        ] = []
        has_flanking_guide = False
        for gi in near_g:
            gu0, gv0_c, gh0 = float(g_v0[gi, 0]), float(g_v0[gi, 1]), float(g_v0[gi, 2])
            gu1, gv1_c, gh1 = float(g_v1[gi, 0]), float(g_v1[gi, 1]), float(g_v1[gi, 2])
            gu2, gv2_c, gh2 = float(g_v2[gi, 0]), float(g_v2[gi, 1]), float(g_v2[gi, 2])
            gw0 = gu0 * ox + gv0_c * oy
            gw1 = gu1 * ox + gv1_c * oy
            gw2 = gu2 * ox + gv2_c * oy
            gw_max = max(gw0, gw1, gw2)
            if gw_max < c_proj_min - eps_t:
                continue
            gs0 = gu0 * px + gv0_c * py
            gs1 = gu1 * px + gv1_c * py
            gs2 = gu2 * px + gv2_c * py
            gi_s_lo = min(gs0, gs1, gs2)
            gi_s_hi = max(gs0, gs1, gs2)
            if gi_s_hi < c_perp_lo - eps_t or gi_s_lo > c_perp_hi + eps_t:
                continue
            gh_min_i = float(g_hmin[gi])
            gh_max_i = float(g_hmax[gi])
            if not has_flanking_guide and gh_max_i >= tri_hmin - bound_sh_tol and gh_min_i <= tri_hmax + bound_sh_tol:
                has_flanking_guide = True
            strip_guide.append(
                (
                    gi,
                    gi_s_lo,
                    gi_s_hi,
                    gw_max,
                    gh_min_i,
                    gh_max_i,
                    bool(guide_has_area[gi]),
                    gs0,
                    gw0,
                    gs1,
                    gw1,
                    gs2,
                    gw2,
                    (gu0, gv0_c, gh0),
                    (gu1, gv1_c, gh1),
                    (gu2, gv2_c, gh2),
                )
            )
        if not strip_guide or not has_flanking_guide:
            continue

        # Evaluate clipped triangle corners first: raises max_undercut immediately and skips all
        # p_ig / spike generation if max_undercut already reaches the lossless upper bound for si!
        for c_pt in clipped:
            depth = _evaluate_undercut_at_point(
                (c_pt[0], c_pt[1]),
                c_pt[2],
                u_out,
                u_perp,
                si,
                src_is_reentrant,
                strip_sup,
                strip_guide,
                max_undercut,
            )
            if depth > max_undercut:
                max_undercut = depth
        if (reach_w - c_proj_min) <= max(eps_t, max_undercut):
            continue

        cand_pts: List[Tuple[_Pt2, float]] = []

        # Collect overhanging support vertices in the forward strip for exact back-projection onto both
        # clipped triangle edges AND guide-clipped (s, h) footprint polygons (zero between-vertex spike miss).
        ov_spike_sh: List[Tuple[float, float]] = []
        m_c = len(clipped)
        neg_u = (-ox, -oy)
        seen_vidx: set = set()
        for item_ss in strip_sup:
            sk = item_ss[0]
            if sk == si:
                continue
            for vi_k in (int(f_sup[sk, 0]), int(f_sup[sk, 1]), int(f_sup[sk, 2])):
                if vi_k in seen_vidx:
                    continue
                seen_vidx.add(vi_k)
                vh = float(vs_uvh[vi_k, 2])
                if vh <= tri_hmin + eps_h:
                    continue
                qkx = float(vs_uvh[vi_k, 0])
                qky = float(vs_uvh[vi_k, 1])
                if qkx * ox + qky * oy <= c_proj_min + eps_t:
                    continue
                qk_perp = qkx * px + qky * py
                if qk_perp < c_perp_lo - eps_t or qk_perp > c_perp_hi + eps_t:
                    continue
                ov_spike_sh.append((qk_perp, vh))
                for ek in range(m_c):
                    ca = clipped[ek]
                    cb = clipped[(ek + 1) % m_c]
                    sx = cb[0] - ca[0]
                    sy = cb[1] - ca[1]
                    denom = neg_u[0] * sy - neg_u[1] * sx
                    slen = math.hypot(sx, sy)
                    if slen <= 1e-15 or abs(denom) <= 1e-14 * slen:
                        continue
                    rx = ca[0] - qkx
                    ry = ca[1] - qky
                    s_ray = (rx * sy - ry * sx) / denom
                    u_seg = (rx * neg_u[1] - ry * neg_u[0]) / denom
                    if s_ray > eps_t and 0.0 <= u_seg <= 1.0:
                        hx = ca[0] + u_seg * sx
                        hy = ca[1] + u_seg * sy
                        hh = ca[2] + u_seg * (cb[2] - ca[2])
                        if hh < vh - eps_h:
                            cand_pts.append(((hx, hy), hh))

        # Exact 2D (s, h) lateral footprint & height-range clipping against ALL flanking guide triangles
        # in the forward strip (zero 16-height truncation, zero between-vertex spike miss).
        if len(p0_sh) >= 3:
            clip_sh_tol = 1e-12 * scale
            for (
                _gi,
                _gsl,
                _gsh,
                _gwh,
                gh_min_i,
                gh_max_i,
                _gaok,
                gs0,
                _gw0,
                gs1,
                _gw1,
                gs2,
                _gw2,
                gv0,
                gv1,
                gv2,
            ) in strip_guide:
                if gh_max_i < tri_hmin - bound_sh_tol or gh_min_i > tri_hmax + bound_sh_tol:
                    continue

                h_band_lo = max(tri_hmin, gh_min_i, h_guide_min)
                h_band_hi = min(tri_hmax, gh_max_i)
                if h_band_lo > h_band_hi:
                    h_mid_b = 0.5 * (h_band_lo + h_band_hi)
                    h_band_lo = h_mid_b
                    h_band_hi = h_mid_b

                def _emit_sh(sv_q: float, hv_q: float) -> Tuple[_Pt2, float]:
                    return _sh_to_uvh(sv_q, min(max(hv_q, h_band_lo), h_band_hi))

                tg_raw: _Poly2 = [(gs0, gv0[2]), (gs1, gv1[2]), (gs2, gv2[2])]
                tg_ccw = _ensure_ccw_poly2(tg_raw)
                if len(tg_ccw) >= 3 and _poly_area_2d(tg_ccw) > area_eps:
                    p_ig = _intersect_convex_with_ccw_poly(p0_sh, tg_ccw, clip_sh_tol)
                    if len(p_ig) < 3:
                        p_ig = _intersect_convex_with_ccw_poly(p0_sh, tg_ccw, bound_sh_tol)
                    if len(p_ig) >= 3:
                        m_ig = len(p_ig)
                        sc = sum(pt[0] for pt in p_ig) / float(m_ig)
                        hc = sum(pt[1] for pt in p_ig) / float(m_ig)
                        cand_pts.append(_emit_sh(sc, hc))
                        lo_h_pt = p_ig[0]
                        hi_h_pt = p_ig[0]
                        for sv, hv in p_ig:
                            cand_pts.append(_emit_sh(sv, hv))
                            if hv < lo_h_pt[1]:
                                lo_h_pt = (sv, hv)
                            if hv > hi_h_pt[1]:
                                hi_h_pt = (sv, hv)
                        # Slight interior inset at lowest and highest corners handles exact boundary tangencies.
                        cand_pts.append(
                            _emit_sh(lo_h_pt[0] + 1e-6 * (sc - lo_h_pt[0]), lo_h_pt[1] + 1e-6 * (hc - lo_h_pt[1]))
                        )
                        if hi_h_pt != lo_h_pt:
                            cand_pts.append(
                                _emit_sh(hi_h_pt[0] + 1e-6 * (sc - hi_h_pt[0]), hi_h_pt[1] + 1e-6 * (hc - hi_h_pt[1]))
                            )
                        if ov_spike_sh:
                            p_slo = min(pt[0] for pt in p_ig)
                            p_shi = max(pt[0] for pt in p_ig)
                            for sk_perp, vh_k in ov_spike_sh:
                                if p_slo - eps_t <= sk_perp <= p_shi + eps_t:
                                    s_cl = min(max(sk_perp, p_slo), p_shi)
                                    for h_int in _intersect_vline_s_with_poly2(s_cl, p_ig, bound_sh_tol):
                                        if h_int < vh_k - eps_h:
                                            cand_pts.append(_emit_sh(s_cl, h_int))
                                            cand_pts.append(
                                                _emit_sh(s_cl + 1e-6 * (sc - s_cl), h_int + 1e-6 * (hc - h_int))
                                            )
                else:
                    for e_idx in range(3):
                        seg_clipped = _clip_segment_in_ccw_poly2(
                            tg_raw[e_idx], tg_raw[(e_idx + 1) % 3], p0_sh, bound_sh_tol
                        )
                        if seg_clipped is None:
                            continue
                        pa, pb = seg_clipped
                        cand_pts.append(_emit_sh(pa[0], pa[1]))
                        cand_pts.append(_emit_sh(pb[0], pb[1]))
                        cand_pts.append(_emit_sh(0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])))
                        if ov_spike_sh:
                            seg_slo = min(pa[0], pb[0])
                            seg_shi = max(pa[0], pb[0])
                            ds_seg = pb[0] - pa[0]
                            for sk_perp, vh_k in ov_spike_sh:
                                if seg_slo - eps_t <= sk_perp <= seg_shi + eps_t:
                                    if abs(ds_seg) <= bound_sh_tol:
                                        h_seg = min(pa[1], pb[1])
                                    else:
                                        t_s = max(0.0, min(1.0, (sk_perp - pa[0]) / ds_seg))
                                        h_seg = pa[1] + t_s * (pb[1] - pa[1])
                                    if h_seg < vh_k - eps_h:
                                        cand_pts.append(_emit_sh(min(max(sk_perp, seg_slo), seg_shi), h_seg))

        # O(K) 3D spatial-grid deduplication (eliminates O(K^2) blow-up on dense dental IOS tooth walls).
        dedup_cands: List[Tuple[_Pt2, float]] = []
        if cand_pts:
            cell_u = max(dup_tol, 1e-12)
            cell_h = max(eps_h, 1e-12)
            inv_cu = 1.0 / cell_u
            inv_ch = 1.0 / cell_h
            cand_buckets: Dict[Tuple[int, int, int], List[Tuple[_Pt2, float]]] = {}
            for c_pt in clipped:
                bx0 = int(math.floor(c_pt[0] * inv_cu))
                by0 = int(math.floor(c_pt[1] * inv_cu))
                bz0 = int(math.floor(c_pt[2] * inv_ch))
                cand_buckets.setdefault((bx0, by0, bz0), []).append(((c_pt[0], c_pt[1]), c_pt[2]))
            for q_p, h_p in cand_pts:
                bx = int(math.floor(q_p[0] * inv_cu))
                by = int(math.floor(q_p[1] * inv_cu))
                bz = int(math.floor(h_p * inv_ch))
                is_dup = False
                for dx_b in (-1, 0, 1):
                    for dy_b in (-1, 0, 1):
                        for dz_b in (-1, 0, 1):
                            b_pts = cand_buckets.get((bx + dx_b, by + dy_b, bz + dz_b))
                            if b_pts is not None:
                                for dq, dh in b_pts:
                                    if (
                                        abs(q_p[0] - dq[0]) <= dup_tol
                                        and abs(q_p[1] - dq[1]) <= dup_tol
                                        and abs(h_p - dh) <= eps_h
                                    ):
                                        is_dup = True
                                        break
                            if is_dup:
                                break
                        if is_dup:
                            break
                    if is_dup:
                        break
                if not is_dup:
                    dedup_cands.append((q_p, h_p))
                    key_b = (bx, by, bz)
                    b_list = cand_buckets.get(key_b)
                    if b_list is None:
                        cand_buckets[key_b] = [(q_p, h_p)]
                    else:
                        b_list.append((q_p, h_p))

        for q_p, h_p in dedup_cands:
            if (reach_w - (q_p[0] * ox + q_p[1] * oy)) <= max(eps_t, max_undercut):
                continue
            depth = _evaluate_undercut_at_point(
                q_p,
                h_p,
                u_out,
                u_perp,
                si,
                src_is_reentrant,
                strip_sup,
                strip_guide,
                max_undercut,
            )
            if depth > max_undercut:
                max_undercut = depth
                if (reach_w - c_proj_min) <= max_undercut:
                    break

    return 0.0 if max_undercut <= eps_t else float(max_undercut)


# =============================================================================
# Main public QC evaluator
# =============================================================================


def evaluate_mucosa_guide_seating_qc(
    guide_vertices_lps: Any,
    guide_faces: Any,
    support_surface_vertices_lps: Any,
    support_surface_faces: Any,
    insertion_axis_lps: Any,
    *,
    support_type: str = "mucosa",
    thresholds: MucosaGuideSeatingThresholds,
    guide_id: str = "GDE-46",
) -> MucosaGuideSeatingQC:
    """Evaluate edentulous bone-/mucosa-supported surgical guide seating relief, soft-tissue
    compression buffer, bearing area/span, and lateral flange undercut overhang in ``CBCT_LPS`` (mm).

    ``insertion_axis_lps`` points occlusally (support -> guide / withdrawal axis), so downward-facing
    guide intaglio triangles have outward normal aligned with ``-insertion_axis_lps`` and opposing
    support surface triangles have outward normal aligned with ``+insertion_axis_lps``.
    Positive signed clearance = guide intaglio above support surface; negative signed clearance =
    guide intaglio penetrating below support surface (mucosal/bone compression).
    """
    if type(support_type) is not str or support_type not in MUCOSA_GUIDE_ALLOWED_SUPPORT_TYPES:
        raise MucosaGuideQCError("support_type: must be one of 'mucosa', 'bone', 'tooth'")
    if type(thresholds) is not MucosaGuideSeatingThresholds:
        raise MucosaGuideQCError("thresholds: must be exact MucosaGuideSeatingThresholds")
    MucosaGuideSeatingThresholds.validate(thresholds)
    try:
        clean_guide_id = validate_clean_identifier(guide_id, field_name="guide_id")
    except PhiF06GuardError as exc:
        raise MucosaGuideQCError(str(exc)) from None

    a_hat = _coerce_unit_axis3(insertion_axis_lps, "insertion_axis_lps")
    a_tuple = (float(a_hat[0]), float(a_hat[1]), float(a_hat[2]))

    v_guide = _coerce_vertices(guide_vertices_lps, "guide_vertices_lps")
    f_guide = _coerce_faces(guide_faces, len(v_guide), "guide_faces")
    v_sup = _coerce_vertices(support_surface_vertices_lps, "support_surface_vertices_lps")
    f_sup = _coerce_faces(support_surface_faces, len(v_sup), "support_surface_faces")

    n_guide_faces = int(len(f_guide))
    n_support_faces = int(len(f_sup))

    # Full mesh topology and orientation validation on BOTH guide and support meshes.
    if not (_check_mesh_topology_valid(v_guide, f_guide) and _check_mesh_topology_valid(v_sup, f_sup)):
        return MucosaGuideSeatingQC(
            guide_id=clean_guide_id,
            support_type=support_type,
            insertion_axis_lps=a_tuple,
            thresholds=thresholds,
            mesh_topology_valid=False,
            has_opposing_overlap=False,
            n_guide_faces=n_guide_faces,
            n_support_faces=n_support_faces,
            n_guide_intaglio_faces=0,
            n_support_opposing_faces=0,
            n_overlapping_pairs=0,
            total_overlap_area_mm2=None,
            max_mucosal_compression_mm=None,
            min_relief_clearance_mm=None,
            max_relief_clearance_mm=None,
            bearing_contact_area_mm2=None,
            bearing_support_span_mm=None,
            max_flange_undercut_depth_mm=None,
            status="FAIL",
            passed=False,
            failure_reasons=("MESH_TOPOLOGY_INVALID",),
        )

    # Exact SE(3) 1000 mm recentering around support surface centroid.
    sup_used = np.unique(f_sup)
    origin = _two_pass_centroid(v_sup[sup_used])
    vg_c = v_guide - origin
    vs_c = v_sup - origin
    if not (np.all(np.isfinite(vg_c)) and np.all(np.isfinite(vs_c))):
        raise MucosaGuideQCError("non-finite coordinates after support-centroid recentering")

    e1, e2 = _ortho_basis(a_hat)
    basis = np.column_stack((e1, e2, a_hat))  # shape (3, 3), det == +1

    vg_uvh = vg_c @ basis
    vs_uvh = vs_c @ basis
    if not (np.all(np.isfinite(vg_uvh)) and np.all(np.isfinite(vs_uvh))):
        raise MucosaGuideQCError("non-finite projected local coordinates")

    guide_used = np.unique(f_guide)
    all_min = np.minimum(vg_uvh[guide_used].min(axis=0), vs_uvh[sup_used].min(axis=0))
    all_max = np.maximum(vg_uvh[guide_used].max(axis=0), vs_uvh[sup_used].max(axis=0))
    scale = max(1.0, float(np.linalg.norm(all_max - all_min)))

    # Compute unit face normals directly in the local (e1, e2, a_hat) frame.
    g_p0 = vg_uvh[f_guide[:, 0]]
    g_p1 = vg_uvh[f_guide[:, 1]]
    g_p2 = vg_uvh[f_guide[:, 2]]
    g_cross = np.cross(g_p1 - g_p0, g_p2 - g_p0)
    g_norm = np.linalg.norm(g_cross, axis=1, keepdims=True)
    ng_local = g_cross / g_norm

    s_p0 = vs_uvh[f_sup[:, 0]]
    s_p1 = vs_uvh[f_sup[:, 1]]
    s_p2 = vs_uvh[f_sup[:, 2]]
    s_cross = np.cross(s_p1 - s_p0, s_p2 - s_p0)
    s_norm = np.linalg.norm(s_cross, axis=1, keepdims=True)
    ns_local = s_cross / s_norm

    # Downward-facing guide intaglio triangles (n_g · (-a_hat) > eps <=> n_g · a_hat < -eps)
    # and opposing upward-facing support triangles (n_s · a_hat > eps).
    guide_int_idx = np.flatnonzero(ng_local[:, 2] < -_NORMAL_AXIS_EPS)
    sup_up_idx = np.flatnonzero(ns_local[:, 2] > _NORMAL_AXIS_EPS)
    n_guide_intaglio = int(len(guide_int_idx))
    n_support_opposing = int(len(sup_up_idx))

    def _no_overlap_result() -> MucosaGuideSeatingQC:
        return MucosaGuideSeatingQC(
            guide_id=clean_guide_id,
            support_type=support_type,
            insertion_axis_lps=a_tuple,
            thresholds=thresholds,
            mesh_topology_valid=True,
            has_opposing_overlap=False,
            n_guide_faces=n_guide_faces,
            n_support_faces=n_support_faces,
            n_guide_intaglio_faces=n_guide_intaglio,
            n_support_opposing_faces=n_support_opposing,
            n_overlapping_pairs=0,
            total_overlap_area_mm2=None,
            max_mucosal_compression_mm=None,
            min_relief_clearance_mm=None,
            max_relief_clearance_mm=None,
            bearing_contact_area_mm2=None,
            bearing_support_span_mm=None,
            max_flange_undercut_depth_mm=None,
            status="UNKNOWN",
            passed=False,
            failure_reasons=("NO_OPPOSING_INTAGLIO_OVERLAP",),
        )

    if n_guide_intaglio == 0 or n_support_opposing == 0:
        return _no_overlap_result()

    # Precompute 2D AABBs & cull support upward triangles to the guide intaglio 2D AABB.
    gi_p0 = g_p0[guide_int_idx]
    gi_p1 = g_p1[guide_int_idx]
    gi_p2 = g_p2[guide_int_idx]
    gi_umin = np.minimum(np.minimum(gi_p0[:, 0], gi_p1[:, 0]), gi_p2[:, 0])
    gi_umax = np.maximum(np.maximum(gi_p0[:, 0], gi_p1[:, 0]), gi_p2[:, 0])
    gi_vmin = np.minimum(np.minimum(gi_p0[:, 1], gi_p1[:, 1]), gi_p2[:, 1])
    gi_vmax = np.maximum(np.maximum(gi_p0[:, 1], gi_p1[:, 1]), gi_p2[:, 1])
    gi_hmin = np.minimum(np.minimum(gi_p0[:, 2], gi_p1[:, 2]), gi_p2[:, 2])
    gi_hmax = np.maximum(np.maximum(gi_p0[:, 2], gi_p1[:, 2]), gi_p2[:, 2])

    g_all_umin = float(gi_umin.min())
    g_all_umax = float(gi_umax.max())
    g_all_vmin = float(gi_vmin.min())
    g_all_vmax = float(gi_vmax.max())

    su_p0 = s_p0[sup_up_idx]
    su_p1 = s_p1[sup_up_idx]
    su_p2 = s_p2[sup_up_idx]
    su_umin_all = np.minimum(np.minimum(su_p0[:, 0], su_p1[:, 0]), su_p2[:, 0])
    su_umax_all = np.maximum(np.maximum(su_p0[:, 0], su_p1[:, 0]), su_p2[:, 0])
    su_vmin_all = np.minimum(np.minimum(su_p0[:, 1], su_p1[:, 1]), su_p2[:, 1])
    su_vmax_all = np.maximum(np.maximum(su_p0[:, 1], su_p1[:, 1]), su_p2[:, 1])

    pad_box = 1e-9 * scale
    ov_mask = (
        (su_umax_all >= g_all_umin - pad_box)
        & (su_umin_all <= g_all_umax + pad_box)
        & (su_vmax_all >= g_all_vmin - pad_box)
        & (su_vmin_all <= g_all_vmax + pad_box)
    )
    if not bool(np.any(ov_mask)):
        return _no_overlap_result()

    su_keep = np.flatnonzero(ov_mask)
    su_p0 = su_p0[su_keep]
    su_p1 = su_p1[su_keep]
    su_p2 = su_p2[su_keep]
    su_umin = su_umin_all[su_keep]
    su_umax = su_umax_all[su_keep]
    su_vmin = su_vmin_all[su_keep]
    su_vmax = su_vmax_all[su_keep]
    su_hmin = np.minimum(np.minimum(su_p0[:, 2], su_p1[:, 2]), su_p2[:, 2])
    su_hmax = np.maximum(np.maximum(su_p0[:, 2], su_p1[:, 2]), su_p2[:, 2])

    area_eps = 1e-12 * scale * scale
    poly_tol = 1e-11 * scale
    h_eps = 1e-9 * scale
    clip_eps = 1e-10 * max(1.0, abs(thresholds.min_relief_clearance_mm), abs(thresholds.max_relief_clearance_mm))
    dup_tol = 1e-12 * scale

    # Build CCW 2D triangles + exact barycentric inv_det for guide intaglio (flip (0,2,1) -> CCW)
    # and support upward triangles (already CCW in (e1, e2)).
    g_tris2: List[Optional[Tuple[_Pt2, _Pt2, _Pt2]]] = [None] * n_guide_intaglio
    g_heights: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n_guide_intaglio
    g_inv_det: List[float] = [0.0] * n_guide_intaglio
    for i in range(n_guide_intaglio):
        p0 = (float(gi_p0[i, 0]), float(gi_p0[i, 1]))
        p1 = (float(gi_p2[i, 0]), float(gi_p2[i, 1]))  # swapped 1 <-> 2 for CCW
        p2 = (float(gi_p1[i, 0]), float(gi_p1[i, 1]))
        det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if det <= 2.0 * area_eps:
            continue
        g_tris2[i] = (p0, p1, p2)
        g_heights[i] = (float(gi_p0[i, 2]), float(gi_p2[i, 2]), float(gi_p1[i, 2]))
        g_inv_det[i] = 1.0 / det

    n_su = int(len(su_keep))
    s_tris2: List[Optional[Tuple[_Pt2, _Pt2, _Pt2]]] = [None] * n_su
    s_heights: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * n_su
    s_inv_det: List[float] = [0.0] * n_su
    for j in range(n_su):
        p0 = (float(su_p0[j, 0]), float(su_p0[j, 1]))
        p1 = (float(su_p1[j, 0]), float(su_p1[j, 1]))
        p2 = (float(su_p2[j, 0]), float(su_p2[j, 1]))
        det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
        if det <= 2.0 * area_eps:
            continue
        s_tris2[j] = (p0, p1, p2)
        s_heights[j] = (float(su_p0[j, 2]), float(su_p1[j, 2]), float(su_p2[j, 2]))
        s_inv_det[j] = 1.0 / det

    sup_up_grid = _Grid2D(su_umin, su_vmin, su_umax, su_vmax, scale)
    guide_int_grid = _Grid2D(gi_umin, gi_vmin, gi_umax, gi_vmax, scale)

    total_overlap_areas: List[float] = []
    bearing_areas: List[float] = []
    bearing_pts: List[_Pt2] = []
    min_c = float("inf")
    max_c = float("-inf")
    n_overlapping_pairs = 0

    for i in range(n_guide_intaglio):
        tg = g_tris2[i]
        if tg is None:
            continue
        tg_list: _Poly2 = [tg[0], tg[1], tg[2]]
        hg = g_heights[i]
        ig_det = g_inv_det[i]

        sup_cands = sup_up_grid.query_aabb(
            float(gi_umin[i]), float(gi_vmin[i]), float(gi_umax[i]), float(gi_vmax[i])
        )
        if not sup_cands:
            continue

        for j in sup_cands:
            ts = s_tris2[j]
            if ts is None:
                continue
            ov_poly = _intersect_convex_with_ccw_poly(tg_list, [ts[0], ts[1], ts[2]], poly_tol)
            if not ov_poly or _poly_area_2d(ov_poly) <= area_eps:
                continue

            hs = s_heights[j]
            is_det = s_inv_det[j]

            # Exact multi-layer envelope resolution:
            # 1) Keep only regions where support triangle j is the HIGHEST opposing support surface.
            p_umin = min(p[0] for p in ov_poly)
            p_umax = max(p[0] for p in ov_poly)
            p_vmin = min(p[1] for p in ov_poly)
            p_vmax = max(p[1] for p in ov_poly)
            s_min_on_p = min(_eval_tri_height_bary(p, ts, hs, is_det) for p in ov_poly)

            visible_pieces: List[_Poly2] = [ov_poly]
            occ_sup_cands = sup_up_grid.query_aabb(p_umin, p_vmin, p_umax, p_vmax)
            for k in occ_sup_cands:
                if k == j or not visible_pieces:
                    continue
                tk = s_tris2[k]
                if tk is None:
                    continue
                if float(su_hmax[k]) < s_min_on_p - h_eps:
                    continue
                hk = s_heights[k]
                ik_det = s_inv_det[k]
                tk_list: _Poly2 = [tk[0], tk[1], tk[2]]
                next_pieces: List[_Poly2] = []
                for piece in visible_pieces:
                    inter = _intersect_convex_with_ccw_poly(piece, tk_list, poly_tol)
                    if not inter or _poly_area_2d(inter) <= area_eps:
                        next_pieces.append(piece)
                        continue
                    diffs = [
                        _eval_tri_height_bary(q, tk, hk, ik_det) - _eval_tri_height_bary(q, ts, hs, is_det)
                        for q in inter
                    ]
                    if max(diffs) <= h_eps:
                        # Coplanar tie-break: higher index wins only if strictly coplanar.
                        if min(diffs) >= -h_eps and k > j:
                            next_pieces.extend(_subtract_convex_poly_2d(piece, inter, poly_tol, area_eps))
                        else:
                            next_pieces.append(piece)
                        continue
                    occ_poly, _ = _clip_poly_scalar_ge(inter, diffs, 0.0, h_eps, dup_tol)
                    if not occ_poly or _poly_area_2d(occ_poly) <= area_eps:
                        next_pieces.append(piece)
                    else:
                        next_pieces.extend(_subtract_convex_poly_2d(piece, occ_poly, poly_tol, area_eps))
                visible_pieces = next_pieces

            if not visible_pieces:
                continue

            # 2) Keep only regions where guide intaglio triangle i is the LOWEST intaglio surface.
            g_max_on_p = max(_eval_tri_height_bary(p, tg, hg, ig_det) for piece in visible_pieces for p in piece)
            occ_guide_cands = guide_int_grid.query_aabb(p_umin, p_vmin, p_umax, p_vmax)
            for m in occ_guide_cands:
                if m == i or not visible_pieces:
                    continue
                tm = g_tris2[m]
                if tm is None:
                    continue
                if float(gi_hmin[m]) > g_max_on_p + h_eps:
                    continue
                hm = g_heights[m]
                im_det = g_inv_det[m]
                tm_list: _Poly2 = [tm[0], tm[1], tm[2]]
                next_pieces = []
                for piece in visible_pieces:
                    inter = _intersect_convex_with_ccw_poly(piece, tm_list, poly_tol)
                    if not inter or _poly_area_2d(inter) <= area_eps:
                        next_pieces.append(piece)
                        continue
                    # Triangle m occludes triangle i from below where h_g[i] - h_g[m] >= 0.
                    diffs = [
                        _eval_tri_height_bary(q, tg, hg, ig_det) - _eval_tri_height_bary(q, tm, hm, im_det)
                        for q in inter
                    ]
                    if max(diffs) <= h_eps:
                        if min(diffs) >= -h_eps and m > i:
                            next_pieces.extend(_subtract_convex_poly_2d(piece, inter, poly_tol, area_eps))
                        else:
                            next_pieces.append(piece)
                        continue
                    occ_poly, _ = _clip_poly_scalar_ge(inter, diffs, 0.0, h_eps, dup_tol)
                    if not occ_poly or _poly_area_2d(occ_poly) <= area_eps:
                        next_pieces.append(piece)
                    else:
                        next_pieces.extend(_subtract_convex_poly_2d(piece, occ_poly, poly_tol, area_eps))
                visible_pieces = next_pieces

            if not visible_pieces:
                continue

            pair_contributed = False
            for piece in visible_pieces:
                p_area = _poly_area_2d(piece)
                if p_area <= area_eps:
                    continue
                pair_contributed = True
                total_overlap_areas.append(p_area)

                clearances = [
                    _eval_tri_height_bary(q, tg, hg, ig_det) - _eval_tri_height_bary(q, ts, hs, is_det)
                    for q in piece
                ]
                local_min = min(clearances)
                local_max = max(clearances)
                if local_min < min_c:
                    min_c = local_min
                if local_max > max_c:
                    max_c = local_max

                # Exact bearing relief band clipping: c(q) in [min_relief_clearance_mm, max_relief_clearance_mm].
                band_p, band_v = _clip_poly_scalar_ge(
                    piece, clearances, thresholds.min_relief_clearance_mm, clip_eps, dup_tol
                )
                if band_p:
                    band_p, _ = _clip_poly_scalar_le(
                        band_p, band_v, thresholds.max_relief_clearance_mm, clip_eps, dup_tol
                    )
                if band_p:
                    b_area = _poly_area_2d(band_p)
                    if b_area > area_eps:
                        bearing_areas.append(b_area)
                        bearing_pts.extend(band_p)

            if pair_contributed:
                n_overlapping_pairs += 1

    if n_overlapping_pairs == 0 or not total_overlap_areas:
        return _no_overlap_result()

    total_overlap_area_mm2 = _safe_fsum(total_overlap_areas, "total_overlap_area_mm2")
    if total_overlap_area_mm2 <= area_eps:
        return _no_overlap_result()

    min_relief_meas = 0.0 if min_c == 0.0 else float(min_c)
    max_relief_meas = 0.0 if max_c == 0.0 else float(max_c)
    if max_relief_meas < min_relief_meas:
        max_relief_meas = min_relief_meas
    max_compression_meas = 0.0 if min_relief_meas >= 0.0 else float(-min_relief_meas)

    bearing_area_meas = _safe_fsum(bearing_areas, "bearing_contact_area_mm2") if bearing_areas else 0.0
    if bearing_area_meas > total_overlap_area_mm2:
        bearing_area_meas = total_overlap_area_mm2

    if bearing_area_meas <= 0.0 or len(bearing_pts) < 2:
        bearing_area_meas = 0.0
        bearing_span_meas = 0.0
    else:
        bearing_span_meas = _max_2d_span_mm(bearing_pts, scale)
        bearing_span_meas = 0.0 if bearing_span_meas == 0.0 else float(bearing_span_meas)

    max_flange_undercut_meas = _compute_max_flange_undercut_depth_mm(
        vs_uvh, f_sup, ns_local, vg_uvh, f_guide, scale
    )
    max_flange_undercut_meas = 0.0 if max_flange_undercut_meas == 0.0 else float(max_flange_undercut_meas)

    reasons, status, passed = _expected_failure_reasons_and_status(
        mesh_topology_valid=True,
        has_opposing_overlap=True,
        max_mucosal_compression_mm=max_compression_meas,
        max_relief_clearance_mm=max_relief_meas,
        bearing_contact_area_mm2=bearing_area_meas,
        bearing_support_span_mm=bearing_span_meas,
        max_flange_undercut_depth_mm=max_flange_undercut_meas,
        thresholds=thresholds,
    )

    return MucosaGuideSeatingQC(
        guide_id=clean_guide_id,
        support_type=support_type,
        insertion_axis_lps=a_tuple,
        thresholds=thresholds,
        mesh_topology_valid=True,
        has_opposing_overlap=True,
        n_guide_faces=n_guide_faces,
        n_support_faces=n_support_faces,
        n_guide_intaglio_faces=n_guide_intaglio,
        n_support_opposing_faces=n_support_opposing,
        n_overlapping_pairs=n_overlapping_pairs,
        total_overlap_area_mm2=total_overlap_area_mm2,
        max_mucosal_compression_mm=max_compression_meas,
        min_relief_clearance_mm=min_relief_meas,
        max_relief_clearance_mm=max_relief_meas,
        bearing_contact_area_mm2=bearing_area_meas,
        bearing_support_span_mm=bearing_span_meas,
        max_flange_undercut_depth_mm=max_flange_undercut_meas,
        status=status,
        passed=passed,
        failure_reasons=reasons,
    )
