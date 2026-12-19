"""S3-AI-9: AI Full-Arch All-on-4 / All-on-6 Tilted-Posterior & MUA Parallelism Optimizer.

Deterministic, pure Python/NumPy, ``SE(3)``-invariant full-arch All-on-X implant layout
and Multi-Unit Abutment (MUA) parallelism optimizer in ``CBCT_LPS`` millimetres.

Architecture (``AI đề xuất – lõi toán học kiểm định – bác sĩ quyết định``):
- Intrinsic ``SE(3)``-invariant arch frame built from the ordered alveolar ridge centerline
  (right-to-left) and occlusal normal (root-to-occlusal), with two-pass recentering to
  eliminate float64 cancellation at 1000 mm translations.
- Exact analytical 3D point-to-solid-cylinder clearance against bilateral anatomical hazards
  (mandibular mental foramen / IAN canal; maxillary sinus anterior wall / floor).
- Exact bone height & buccolingual width containment along tilted shafts (narrow ridges
  penalized below ``diameter + 2 * wall_margin``; cortical perforation rejected).
- Optimal per-implant MUA angle & clock orientation solver minimizing divergence to the
  common prosthetic draw path (``occlusal_normal_lps``).
- Direct mathematical QC cross-verification against DIBIX's canonical QC core:
  ``ivn.ap_spread_qc.evaluate_full_arch_ap_spread_qc``,
  ``ivn.mua_drawpath_qc.evaluate_mua_drawpath_qc``, and
  ``ivn.multi_implant.check_implant_pairs``.
- Top-3 distinct ranked clinical proposals (``balanced_biomechanics``,
  ``conservative_clearance``, ``max_ap_spread``) or fail-closed ``INFEASIBLE`` verdict.
- Zero fabricated vendor SKUs/part numbers; zero PHI/DICOM/F06 strings; every proposal
  explicitly marked ``draft_ai=True`` and ``clinician_approval_required=True``.

RESEARCH ONLY — ESTIMATED / ``draft_ai`` — requires clinician confirmation.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ivn.ap_spread_qc import (
    ApSpreadQCError,
    ApSpreadThresholds,
    ArchImplantSite,
    evaluate_full_arch_ap_spread_qc,
)
from ivn.mua_drawpath_qc import (
    MuaDrawPathError,
    MuaDrawPathThresholds,
    MuaSiteSpec,
    evaluate_mua_drawpath_qc,
)
from ivn.multi_implant import (
    ImplantSolid,
    MultiImplantError,
    check_implant_pairs,
)
from ivn.phi_f06_guard import PhiF06GuardError, validate_clean_identifier

_PRESET_DIR = Path(__file__).resolve().parents[1] / "config" / "presets"


def load_allonx_bsr_presets(preset_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load canal, sinus, and VNS preset metadata for All-on-X planning.

    Preserves ``sinus_bsr_observed.json`` as ``preset_source="ivn_synthetic_check"``
    (R-08 §1 confirmed BSR has zero sinus/bone-graft algorithms).
    """
    base = _PRESET_DIR if preset_dir is None else Path(preset_dir)
    try:
        canal = json.loads((base / "canal_bsr_observed.json").read_text(encoding="utf-8"))
        sinus = json.loads((base / "sinus_bsr_observed.json").read_text(encoding="utf-8"))
        vns = json.loads((base / "planning_vns_bsr_observed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AllOnXOptimizerError(f"Failed to load All-on-X preset metadata: {exc}") from exc
    if not isinstance(canal, dict) or canal.get("preset_source") != "bsr_observed" or canal.get("requires_doctor_confirmation") is not True:
        raise AllOnXOptimizerError("canal_bsr_observed.json: invalid preset provenance")
    if not isinstance(sinus, dict) or sinus.get("preset_source") not in ("ivn_synthetic_check", "bsr_observed") or sinus.get("requires_doctor_confirmation") is not True:
        raise AllOnXOptimizerError("sinus_bsr_observed.json: invalid preset provenance")
    if not isinstance(vns, dict) or vns.get("preset_source") != "bsr_observed" or vns.get("requires_doctor_confirmation") is not True:
        raise AllOnXOptimizerError("planning_vns_bsr_observed.json: invalid preset provenance")
    return {
        "canal_preset_source": str(canal["preset_source"]),
        "canal_example_radius_mm": float(canal["radius_mm"]),
        "sinus_preset_source": str(sinus["preset_source"]),
        "vns_preset_source": str(vns["preset_source"]),
        "requires_doctor_confirmation": True,
    }


_ALLONX_BSR_PRESETS = load_allonx_bsr_presets()

__all__ = [
    "AllOnXOptimizerError",
    "IntrinsicArchFrame",
    "AllOnXRequest",
    "AllOnXImplantProposal",
    "AllOnXPlanProposal",
    "AllOnXResult",
    "load_allonx_bsr_presets",
    "build_intrinsic_arch_frame",
    "point_to_cylinder_distance_mm",
    "solve_optimal_mua",
    "propose_allonx_plans",
]

_VALID_ARCHES = ("upper", "lower")
_VALID_PROTOCOLS = ("all_on_4", "all_on_6")
_STRATEGIES = (
    "balanced_biomechanics",
    "conservative_clearance",
    "max_ap_spread",
)

_MIN_CENTERLINE_POINTS = 10
_MAX_CENTERLINE_POINTS = 4096
_MAX_CLOUD_POINTS = 250_000
_MIN_CHORD_SPAN_MM = 15.0
_MIN_ARC_LENGTH_MM = 25.0
_MIN_AP_DEPTH_MM = 3.0
_MAX_COORD_MM = 1.0e5
_MAX_SIZE_MM = 1.0e3
_MAX_CANDIDATE_VALUES = 256
_UNIT_TOL = 1.0e-6
_BOUNDARY_TOL_MM = 1.0e-9
_BOUNDARY_TOL_DEG = 1.0e-7

# Concrete built-in & NumPy real scalar types (excludes bool, complex, timedelta64, and custom subclasses).
_REAL_SCALAR_TYPES = frozenset(
    [int, float]
    + [
        obj
        for obj in vars(np).values()
        if isinstance(obj, type)
        and issubclass(obj, (np.integer, np.floating))
        and not issubclass(obj, np.timedelta64)
        and obj not in (np.integer, np.floating, np.signedinteger, np.unsignedinteger)
        and obj.__module__ == "numpy"
    ]
)


class AllOnXOptimizerError(ValueError):
    """Fail-closed validation or domain error for All-on-X optimization."""


# ---------------------------------------------------------------------------
# Strict fail-closed validation helpers
# ---------------------------------------------------------------------------
def _is_bool(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _is_real_scalar(val: Any) -> bool:
    """Accept exact built-in int/float and concrete NumPy real scalars; reject bool/complex/timedelta64/subclasses."""
    t = type(val)
    if t in _REAL_SCALAR_TYPES:
        return True
    return (
        isinstance(val, (np.integer, np.floating))
        and not isinstance(val, np.timedelta64)
        and t.__module__ == "numpy"
        and getattr(np, t.__name__, None) is t
    )


def _reject_non_real_recursive(obj: Any, name: str, *, depth: int = 0) -> None:
    if depth > 6:
        raise AllOnXOptimizerError(f"{name}: nesting depth exceeded")
    if _is_bool(obj):
        raise AllOnXOptimizerError(f"{name}: boolean values are forbidden in numeric inputs")
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            raise AllOnXOptimizerError(f"{name}: boolean ndarray is forbidden")
        if obj.dtype.kind == "O":
            for item in obj.flat:
                _reject_non_real_recursive(item, name, depth=depth + 1)
            return
        if obj.dtype.kind not in ("i", "u", "f"):
            raise AllOnXOptimizerError(f"{name}: expected real numeric ndarray, got dtype {obj.dtype}")
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _reject_non_real_recursive(item, name, depth=depth + 1)
        return
    if not _is_real_scalar(obj):
        raise AllOnXOptimizerError(f"{name}: expected exact real numeric scalar (not bool/complex/subclass)")


def _make_readonly(arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if arr is not None:
        arr.setflags(write=False)
    return arr


def _strict_float(
    val: Any,
    name: str,
    *,
    allow_negative: bool = False,
    allow_zero: bool = False,
    max_val: Optional[float] = None,
) -> float:
    if val is None or _is_bool(val):
        raise AllOnXOptimizerError(f"{name}: expected finite real number (not bool/None)")
    if type(val) is np.ndarray:
        if val.ndim != 0 or val.dtype == bool or val.dtype.kind == "b":
            raise AllOnXOptimizerError(f"{name}: expected scalar finite real number")
        if val.dtype.kind not in ("i", "u", "f", "O"):
            raise AllOnXOptimizerError(f"{name}: expected real numeric scalar ndarray")
        val = val.item()
        if _is_bool(val):
            raise AllOnXOptimizerError(f"{name}: boolean scalar is forbidden")
    if not _is_real_scalar(val):
        raise AllOnXOptimizerError(f"{name}: expected exact real numeric scalar (not bool/complex/subclass)")
    try:
        out = float(val)
    except (TypeError, ValueError, OverflowError):
        raise AllOnXOptimizerError(f"{name}: numeric conversion failed") from None
    if type(out) is not float or not math.isfinite(out) or abs(out) > _MAX_COORD_MM:
        raise AllOnXOptimizerError(f"{name}: must be finite and within bounds")
    if not allow_negative and out < 0.0:
        raise AllOnXOptimizerError(f"{name}: must be non-negative")
    if not allow_zero and out == 0.0:
        raise AllOnXOptimizerError(f"{name}: must be strictly positive")
    if max_val is not None and out > max_val:
        raise AllOnXOptimizerError(f"{name}: exceeds maximum allowed value ({max_val})")
    return 0.0 if out == 0.0 else out


def _as_points_nx3(
    raw: Any,
    name: str,
    *,
    min_points: int = 0,
    max_points: int = _MAX_CLOUD_POINTS,
) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, bytearray, dict, set, frozenset)):
        raise AllOnXOptimizerError(f"{name}: expected numeric (N, 3) array")
    _reject_non_real_recursive(raw, name)
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise AllOnXOptimizerError(f"{name}: cannot convert to float64 (N, 3) array") from None
    if arr.ndim == 1 and arr.size == 0 and min_points == 0:
        return np.zeros((0, 3), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise AllOnXOptimizerError(f"{name}: expected shape (N, 3), got {arr.shape}")
    n_pts = int(arr.shape[0])
    if n_pts < min_points or n_pts > max_points:
        raise AllOnXOptimizerError(f"{name}: point count {n_pts} outside [{min_points}, {max_points}]")
    if n_pts > 0:
        if not np.all(np.isfinite(arr)):
            raise AllOnXOptimizerError(f"{name}: contains NaN or Inf")
        if float(np.max(np.abs(arr))) > _MAX_COORD_MM:
            raise AllOnXOptimizerError(f"{name}: coordinates exceed magnitude bound")
    return arr.copy()


def _as_vec3(raw: Any, name: str) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, bytearray, dict, set, frozenset)):
        raise AllOnXOptimizerError(f"{name}: expected 3D numeric vector")
    _reject_non_real_recursive(raw, name)
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise AllOnXOptimizerError(f"{name}: cannot convert to float64 3D vector") from None
    if arr.ndim != 1 or arr.shape != (3,):
        raise AllOnXOptimizerError(f"{name}: expected shape (3,), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise AllOnXOptimizerError(f"{name}: contains NaN or Inf")
    if float(np.max(np.abs(arr))) > _MAX_COORD_MM:
        raise AllOnXOptimizerError(f"{name}: coordinates exceed magnitude bound")
    return arr.copy()


def _as_unit_vec3(raw: Any, name: str) -> np.ndarray:
    vec = _as_vec3(raw, name)
    m = float(np.max(np.abs(vec)))
    if not math.isfinite(m) or m <= 1.0e-12:
        raise AllOnXOptimizerError(f"{name}: zero or near-zero direction vector")
    scaled = vec / m
    nrm = float(np.linalg.norm(scaled))
    if not math.isfinite(nrm) or nrm <= 0.0:
        raise AllOnXOptimizerError(f"{name}: cannot normalize direction vector")
    out = scaled / nrm
    if not np.all(np.isfinite(out)):
        raise AllOnXOptimizerError(f"{name}: non-finite unit vector")
    return out


def _require_unit_vec3(raw: Any, name: str) -> np.ndarray:
    vec = _as_vec3(raw, name)
    nrm = math.hypot(float(vec[0]), float(vec[1]), float(vec[2]))
    if not math.isfinite(nrm) or abs(nrm - 1.0) > _UNIT_TOL:
        raise AllOnXOptimizerError(f"{name}: expected unit vector (norm={nrm:.3e})")
    return vec / nrm


def _as_station_1d(raw: Any, name: str, expected_len: int) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, bytearray, dict, set, frozenset)):
        raise AllOnXOptimizerError(f"{name}: expected 1D numeric array of length {expected_len}")
    _reject_non_real_recursive(raw, name)
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise AllOnXOptimizerError(f"{name}: cannot convert to float64 1D array") from None
    if arr.ndim != 1 or arr.shape != (expected_len,):
        raise AllOnXOptimizerError(f"{name}: expected shape ({expected_len},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise AllOnXOptimizerError(f"{name}: contains NaN or Inf")
    if float(np.min(arr)) < 0.0 or float(np.max(arr)) > _MAX_SIZE_MM:
        raise AllOnXOptimizerError(f"{name}: values must be in [0, {_MAX_SIZE_MM}] mm")
    return arr.copy()


def _as_float_tuple(
    raw: Any,
    name: str,
    *,
    allow_zero: bool = False,
    max_val: float = _MAX_SIZE_MM,
    strict_less_than_max: bool = False,
) -> Tuple[float, ...]:
    if raw is None or isinstance(raw, (str, bytes, bytearray, dict, set, frozenset)):
        raise AllOnXOptimizerError(f"{name}: expected non-empty sequence of finite numbers")
    if _is_bool(raw):
        raise AllOnXOptimizerError(f"{name}: boolean is forbidden")
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1 or raw.dtype == bool or raw.dtype.kind == "b":
            raise AllOnXOptimizerError(f"{name}: expected 1D real numeric array")
        if raw.dtype.kind not in ("i", "u", "f", "O"):
            raise AllOnXOptimizerError(f"{name}: expected real numeric array, got dtype {raw.dtype}")
    try:
        it = iter(raw)
    except TypeError:
        raise AllOnXOptimizerError(f"{name}: expected iterable of finite numbers") from None
    items: List[Any] = []
    for idx, item in enumerate(it):
        if idx >= _MAX_CANDIDATE_VALUES:
            raise AllOnXOptimizerError(f"{name}: sequence exceeds maximum allowed length ({_MAX_CANDIDATE_VALUES})")
        items.append(item)
    if not items:
        raise AllOnXOptimizerError(f"{name}: sequence must not be empty")
    vals: List[float] = []
    for idx, item in enumerate(items):
        v = _strict_float(item, f"{name}[{idx}]", allow_negative=False, allow_zero=allow_zero, max_val=max_val)
        if strict_less_than_max and v >= max_val:
            raise AllOnXOptimizerError(f"{name}[{idx}]: must be strictly less than {max_val}")
        vals.append(v)
    return tuple(sorted(set(vals)))


def _tuple3(vec: np.ndarray) -> Tuple[float, float, float]:
    return (
        0.0 if float(vec[0]) == 0.0 else float(vec[0]),
        0.0 if float(vec[1]) == 0.0 else float(vec[1]),
        0.0 if float(vec[2]) == 0.0 else float(vec[2]),
    )


def _two_pass_mean(pts: np.ndarray) -> np.ndarray:
    c0 = np.mean(pts, axis=0, dtype=np.float64)
    return c0 + np.mean(pts - c0[None, :], axis=0, dtype=np.float64)


def _unit_angle_deg(u: np.ndarray, v: np.ndarray) -> float:
    dm = u - v
    dp = u + v
    n_m = math.hypot(float(dm[0]), float(dm[1]), float(dm[2]))
    n_p = math.hypot(float(dp[0]), float(dp[1]), float(dp[2]))
    ang = math.degrees(2.0 * math.atan2(n_m, n_p))
    return 0.0 if ang == 0.0 else ang


def _segment_segment_distance_3d(
    p0: np.ndarray,
    d0: np.ndarray,
    len0: float,
    p1: np.ndarray,
    d1: np.ndarray,
    len1: float,
) -> float:
    """Exact cancellation-free Euclidean distance between two 3D segments."""
    w = p0 - p1
    d0_sq = float(np.dot(d0, d0))
    d1_sq = float(np.dot(d1, d1))
    dist = math.inf

    c_vec = np.cross(d0, d1)
    sin_th = math.hypot(float(c_vec[0]), float(c_vec[1]), float(c_vec[2]))
    if sin_th > 1.0e-15:
        n_hat = c_vec / sin_th
        e0 = np.cross(d1, n_hat)
        e1 = np.cross(d0, n_hat)
        s = -float(np.dot(w, e0)) / sin_th
        t = -float(np.dot(w, e1)) / sin_th
        if 0.0 <= s <= len0 and 0.0 <= t <= len1:
            df = w + s * d0 - t * d1
            dist = math.hypot(float(df[0]), float(df[1]), float(df[2]))
        if d1_sq > 0.0:
            sc = min(len0, max(0.0, s))
            tc = min(len1, max(0.0, float(np.dot(w + sc * d0, d1)) / d1_sq))
            df = w + sc * d0 - tc * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
        if d0_sq > 0.0:
            tc = min(len1, max(0.0, t))
            sc = min(len0, max(0.0, float(np.dot(tc * d1 - w, d0)) / d0_sq))
            df = w + sc * d0 - tc * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd

    for cs in (0.0, len0):
        for ct in (0.0, len1):
            df = w + cs * d0 - ct * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
    if d1_sq > 0.0:
        for cs in (0.0, len0):
            ct = min(len1, max(0.0, float(np.dot(w + cs * d0, d1)) / d1_sq))
            df = w + cs * d0 - ct * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
    if d0_sq > 0.0:
        for ct in (0.0, len1):
            cs = min(len0, max(0.0, float(np.dot(ct * d1 - w, d0)) / d0_sq))
            df = w + cs * d0 - ct * d1
            dd = math.hypot(float(df[0]), float(df[1]), float(df[2]))
            if dd < dist:
                dist = dd
    return dist


# ---------------------------------------------------------------------------
# Intrinsic SE(3)-invariant arch frame & geometric primitives
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class IntrinsicArchFrame:
    """Intrinsic ``SE(3)``-equivariant orthonormal frame for an edentulous arch.

    Basis vectors in ``CBCT_LPS``:
    - ``right_hat``: unit vector pointing toward patient-right (opposite chord R->L)
    - ``ant_hat``: unit vector pointing anteriorly from chord midpoint toward arch apex
    - ``occ_hat``: unit occlusal plane normal (root-to-occlusal)
    """

    origin_lps_mm: np.ndarray
    right_hat: np.ndarray
    ant_hat: np.ndarray
    occ_hat: np.ndarray
    chord_span_mm: float
    arc_length_mm: float
    ap_depth_mm: float
    apex_arc_mm: float

    @property
    def left_hat(self) -> np.ndarray:
        return -self.right_hat

    def world_to_local_points(self, pts_lps: np.ndarray) -> np.ndarray:
        rel = pts_lps - self.origin_lps_mm[None, :]
        basis = np.vstack((self.right_hat, self.ant_hat, self.occ_hat))  # (3, 3)
        return rel @ basis.T

    def local_to_world_point(self, pt_local: np.ndarray) -> np.ndarray:
        return (
            self.origin_lps_mm
            + float(pt_local[0]) * self.right_hat
            + float(pt_local[1]) * self.ant_hat
            + float(pt_local[2]) * self.occ_hat
        )

    def local_to_world_vec(self, vec_local: np.ndarray) -> np.ndarray:
        v = (
            float(vec_local[0]) * self.right_hat
            + float(vec_local[1]) * self.ant_hat
            + float(vec_local[2]) * self.occ_hat
        )
        nrm = math.hypot(float(v[0]), float(v[1]), float(v[2]))
        if nrm <= 1.0e-15:
            raise AllOnXOptimizerError("Degenerate vector transform from local to world frame")
        return v / nrm


def build_intrinsic_arch_frame(
    ridge_centerline_lps_mm: np.ndarray,
    occlusal_normal_lps: np.ndarray,
) -> IntrinsicArchFrame:
    """Build an ``SE(3)``-equivariant orthonormal arch frame from ridge centerline and occlusal normal."""
    pts = _as_points_nx3(
        ridge_centerline_lps_mm,
        "ridge_centerline_lps_mm",
        min_points=_MIN_CENTERLINE_POINTS,
        max_points=_MAX_CENTERLINE_POINTS,
    )
    occ_hat = _as_unit_vec3(occlusal_normal_lps, "occlusal_normal_lps")

    # Two-pass recentering cancels float64 drift under large SE(3) translations.
    origin = _two_pass_mean(pts)
    pts_rel = pts - origin[None, :]

    # Cumulative 3D arc length along ordered ridge centerline (right -> left).
    diffs = np.diff(pts_rel, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    if float(np.min(seg_lens)) <= 1.0e-6:
        raise AllOnXOptimizerError("ridge_centerline_lps_mm contains duplicate or collapsed consecutive stations")
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    arc_len = float(cum_s[-1])
    if arc_len < _MIN_ARC_LENGTH_MM:
        raise AllOnXOptimizerError(
            f"ridge_centerline_lps_mm arc length ({arc_len:.2f} mm) is below minimum {_MIN_ARC_LENGTH_MM} mm"
        )

    # Project recentered centerline into the occlusal plane (orthogonal to occ_hat).
    pts_proj = pts_rel - np.outer(pts_rel @ occ_hat, occ_hat)
    chord_vec = pts_proj[-1] - pts_proj[0]
    chord_span = float(np.linalg.norm(chord_vec))
    if chord_span < _MIN_CHORD_SPAN_MM:
        raise AllOnXOptimizerError(
            f"ridge_centerline_lps_mm bilateral chord span ({chord_span:.2f} mm) is below minimum {_MIN_CHORD_SPAN_MM} mm"
        )
    chord_hat = chord_vec / chord_span
    chord_mid = 0.5 * (pts_proj[0] + pts_proj[-1])

    # Identify arch apex: point(s) farthest perpendicularly from the posterior chord line.
    rel_mid = pts_proj - chord_mid[None, :]
    perp_vecs = rel_mid - np.outer(rel_mid @ chord_hat, chord_hat)
    perp_dists = np.linalg.norm(perp_vecs, axis=1)
    max_perp = float(np.max(perp_dists))
    if not math.isfinite(max_perp) or max_perp < _MIN_AP_DEPTH_MM:
        raise AllOnXOptimizerError(
            f"ridge_centerline_lps_mm anterior-posterior arch depth ({max_perp:.2f} mm) is below minimum {_MIN_AP_DEPTH_MM} mm"
        )
    apex_mask = perp_dists >= max_perp - 1.0e-7
    apex_pt = np.mean(pts_proj[apex_mask], axis=0)
    apex_arc_mm = float(np.mean(cum_s[apex_mask]))

    ant_raw = apex_pt - chord_mid
    ant_raw = ant_raw - float(np.dot(ant_raw, occ_hat)) * occ_hat
    ant_norm = float(np.linalg.norm(ant_raw))
    if not math.isfinite(ant_norm) or ant_norm < _MIN_AP_DEPTH_MM:
        raise AllOnXOptimizerError("ridge_centerline_lps_mm anterior axis is degenerate")
    ant_hat = ant_raw / ant_norm

    # Left axis orthogonal to both occ_hat and ant_hat, aligned with right-to-left chord direction.
    left_raw = chord_vec - float(np.dot(chord_vec, ant_hat)) * ant_hat
    left_raw = left_raw - float(np.dot(left_raw, occ_hat)) * occ_hat
    left_norm = float(np.linalg.norm(left_raw))
    if not math.isfinite(left_norm) or left_norm <= 1.0e-6:
        raise AllOnXOptimizerError("ridge_centerline_lps_mm left-right axis is degenerate")
    left_hat = left_raw / left_norm
    if float(np.dot(left_hat, chord_vec)) < 0.0:
        left_hat = -left_hat
    right_hat = -left_hat

    return IntrinsicArchFrame(
        origin_lps_mm=origin,
        right_hat=right_hat,
        ant_hat=ant_hat,
        occ_hat=occ_hat,
        chord_span_mm=chord_span,
        arc_length_mm=arc_len,
        ap_depth_mm=max_perp,
        apex_arc_mm=apex_arc_mm,
    )


def _point_to_cylinder_distance_core(
    pts: np.ndarray,
    platform: np.ndarray,
    axis_p2a: np.ndarray,
    length_mm: float,
    radius_mm: float,
) -> np.ndarray:
    if pts.size == 0:
        return np.zeros((0,), dtype=np.float64)
    rel = pts - platform[None, :]
    axial = rel @ axis_p2a
    radial_vec = rel - np.outer(axial, axis_p2a)
    rho = np.linalg.norm(radial_vec, axis=1)
    d_ax = np.maximum(0.0, np.maximum(-axial, axial - length_mm))
    d_rad = np.maximum(0.0, rho - radius_mm)
    return np.hypot(d_ax, d_rad)


def point_to_cylinder_distance_mm(
    points: np.ndarray,
    platform: np.ndarray,
    axis_p2a: np.ndarray,
    length_mm: float,
    radius_mm: float,
) -> np.ndarray:
    """Exact analytical Euclidean distance from each 3D point to a finite solid cylinder.

    Cylinder extends from ``platform`` along unit ``axis_p2a`` for ``length_mm`` with radius ``radius_mm``.
    Returns ``0.0`` for points on or inside the cylinder. Strictly ``SE(3)``-invariant.
    """
    plat = _as_vec3(platform, "platform")
    axis = _require_unit_vec3(axis_p2a, "axis_p2a")
    length_f = _strict_float(length_mm, "length_mm", allow_negative=False, allow_zero=True, max_val=_MAX_SIZE_MM)
    radius_f = _strict_float(radius_mm, "radius_mm", allow_negative=False, allow_zero=True, max_val=_MAX_SIZE_MM)

    if points is None or isinstance(points, (str, bytes, bytearray, dict, set, frozenset)):
        raise AllOnXOptimizerError("points: expected numeric (N, 3) or (3,) array")
    _reject_non_real_recursive(points, "points")
    try:
        pts_raw = np.asarray(points, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise AllOnXOptimizerError("points: cannot convert to float64 array") from None
    if pts_raw.ndim == 1 and pts_raw.shape == (3,):
        pts = _as_vec3(pts_raw, "points").reshape(1, 3)
    else:
        pts = _as_points_nx3(pts_raw, "points", min_points=0)
    return _point_to_cylinder_distance_core(pts, plat, axis, length_f, radius_f)


def _solve_optimal_mua_core(
    coronal_axis: np.ndarray,
    draw_axis: np.ndarray,
    allowed_angles_deg: Sequence[float],
    arch_ant_hat: np.ndarray,
    arch_left_hat: np.ndarray,
) -> Tuple[float, Optional[np.ndarray], np.ndarray, float, float]:
    t_perp = draw_axis - float(np.dot(draw_axis, coronal_axis)) * coronal_axis
    t_nrm = math.hypot(float(t_perp[0]), float(t_perp[1]), float(t_perp[2]))
    if t_nrm > 1.0e-7:
        t_hat = t_perp / t_nrm
    else:
        # Implant is already parallel to draw_axis; pick deterministic intrinsic tangent if angle > 0.
        alt = arch_ant_hat - float(np.dot(arch_ant_hat, coronal_axis)) * coronal_axis
        alt_n = math.hypot(float(alt[0]), float(alt[1]), float(alt[2]))
        if alt_n <= 1.0e-7:
            alt = arch_left_hat - float(np.dot(arch_left_hat, coronal_axis)) * coronal_axis
            alt_n = math.hypot(float(alt[0]), float(alt[1]), float(alt[2]))
        if alt_n <= 1.0e-7:
            raise AllOnXOptimizerError("arch_ant_hat and arch_left_hat are collinear with coronal_axis")
        t_hat = alt / alt_n

    best_key: Optional[Tuple[float, float]] = None
    best_out: Optional[Tuple[float, Optional[np.ndarray], np.ndarray, float, float]] = None

    for ang in sorted(allowed_angles_deg):
        ang_f = float(ang)
        if ang_f == 0.0:
            u_mua = coronal_axis.copy()
            az_out: Optional[np.ndarray] = None
            clock_deg = 0.0
        else:
            rad = math.radians(ang_f)
            u_raw = math.cos(rad) * coronal_axis + math.sin(rad) * t_hat
            u_nrm = math.hypot(float(u_raw[0]), float(u_raw[1]), float(u_raw[2]))
            u_mua = u_raw / u_nrm
            az_out = t_hat.copy()
            c_ant = float(np.dot(az_out, arch_ant_hat))
            c_left = float(np.dot(az_out, arch_left_hat))
            if math.hypot(c_ant, c_left) <= 1.0e-12:
                clock_deg = 0.0
            else:
                clock_deg = math.degrees(math.atan2(c_left, c_ant)) % 360.0
                if abs(clock_deg - 360.0) <= 1.0e-9 or abs(clock_deg) <= 1.0e-9:
                    clock_deg = 0.0

        div_deg = _unit_angle_deg(u_mua, draw_axis)
        key = (round(div_deg, 9), ang_f)
        if best_key is None or key < best_key:
            best_key = key
            best_out = (ang_f, az_out, u_mua, div_deg, clock_deg)

    if best_out is None:
        raise AllOnXOptimizerError("allowed_mua_angles_deg produced no valid MUA configuration")
    return best_out


def solve_optimal_mua(
    coronal_axis: np.ndarray,
    draw_axis: np.ndarray,
    allowed_angles_deg: Sequence[float],
    arch_ant_hat: np.ndarray,
    arch_left_hat: np.ndarray,
) -> Tuple[float, Optional[np.ndarray], np.ndarray, float, float]:
    """Select optimal MUA angle and azimuth so corrected screw axis converges to ``draw_axis``.

    Returns ``(mua_angle_deg, azimuth_dir_unit_or_None, mua_axis_unit, divergence_deg, mua_clock_deg)``.
    Clock angle is defined in ``[0, 360)`` within the intrinsic occlusal plane:
    ``0 deg = anterior``, ``90 deg = left``, ``180 deg = posterior``, ``270 deg = right``.
    """
    cor_u = _require_unit_vec3(coronal_axis, "coronal_axis")
    draw_u = _require_unit_vec3(draw_axis, "draw_axis")
    ant_u = _require_unit_vec3(arch_ant_hat, "arch_ant_hat")
    left_u = _require_unit_vec3(arch_left_hat, "arch_left_hat")
    angles = _as_float_tuple(
        allowed_angles_deg,
        "allowed_angles_deg",
        allow_zero=True,
        max_val=90.0,
        strict_less_than_max=True,
    )
    return _solve_optimal_mua_core(cor_u, draw_u, angles, ant_u, left_u)


# ---------------------------------------------------------------------------
# Public request & result dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AllOnXRequest:
    """Validated input specification for Full-Arch All-on-4 / All-on-6 optimization."""

    arch: str
    protocol: str
    ridge_centerline_lps_mm: np.ndarray
    occlusal_normal_lps: np.ndarray
    ridge_bone_height_mm: Optional[np.ndarray] = None
    ridge_bone_width_mm: Optional[np.ndarray] = None
    bone_points_lps_mm: Optional[np.ndarray] = None
    hazard_points_lps_mm: Optional[np.ndarray] = None
    posterior_prosthesis_end_lps_mm: Optional[Tuple[np.ndarray, np.ndarray]] = None
    candidate_lengths_mm: Tuple[float, ...] = (10.0, 11.5, 13.0, 15.0)
    candidate_diameters_mm: Tuple[float, ...] = (3.5, 4.0, 4.3)
    allowed_mua_angles_deg: Tuple[float, ...] = (0.0, 17.0, 30.0, 45.0)
    min_hazard_clearance_mm: float = 2.0
    min_inter_implant_mm: float = 3.0
    max_mua_divergence_deg: float = 15.0
    max_cantilever_ap_ratio: float = 1.5
    min_buccolingual_bone_wall_mm: float = 1.0
    max_cantilever_length_mm: float = 25.0
    min_ap_spread_mm: float = 4.0
    min_support_polygon_area_mm2: float = 20.0
    min_posterior_tilt_deg: float = 15.0
    max_posterior_tilt_deg: float = 45.0
    max_anterior_tilt_deg: float = 15.0
    mua_collar_height_mm: float = 2.0
    mua_platform_radius_mm: float = 2.2
    prosthetic_screw_head_radius_mm: float = 0.9
    driver_access_length_mm: float = 15.0
    hazard_radius_mm: float = 0.0
    case_tag: str = "allonx_case"

    def __post_init__(self) -> None:
        if type(self) is not AllOnXRequest:
            raise AllOnXOptimizerError("AllOnXRequest subclasses are forbidden")
        if type(self.arch) is not str or self.arch not in _VALID_ARCHES:
            raise AllOnXOptimizerError(f"arch must be one of {_VALID_ARCHES}")
        if type(self.protocol) is not str or self.protocol not in _VALID_PROTOCOLS:
            raise AllOnXOptimizerError(f"protocol must be one of {_VALID_PROTOCOLS}")
        try:
            clean_tag = validate_clean_identifier(self.case_tag, field_name="case_tag")
        except PhiF06GuardError as exc:
            raise AllOnXOptimizerError(str(exc)) from None

        centerline = _as_points_nx3(
            self.ridge_centerline_lps_mm,
            "ridge_centerline_lps_mm",
            min_points=_MIN_CENTERLINE_POINTS,
            max_points=_MAX_CENTERLINE_POINTS,
        )
        n_stations = int(centerline.shape[0])
        occ_hat = _as_unit_vec3(self.occlusal_normal_lps, "occlusal_normal_lps")

        # Validate intrinsic arch span fail-closed during request construction.
        build_intrinsic_arch_frame(centerline, occ_hat)

        bone_pts: Optional[np.ndarray] = None
        if self.bone_points_lps_mm is not None:
            bone_pts = _as_points_nx3(
                self.bone_points_lps_mm,
                "bone_points_lps_mm",
                min_points=_MIN_CENTERLINE_POINTS,
                max_points=_MAX_CLOUD_POINTS,
            )

        heights: Optional[np.ndarray] = None
        widths: Optional[np.ndarray] = None
        if self.ridge_bone_height_mm is not None:
            heights = _as_station_1d(self.ridge_bone_height_mm, "ridge_bone_height_mm", n_stations)
        if self.ridge_bone_width_mm is not None:
            widths = _as_station_1d(self.ridge_bone_width_mm, "ridge_bone_width_mm", n_stations)

        if bone_pts is None and (heights is None or widths is None):
            raise AllOnXOptimizerError(
                "Must provide either (ridge_bone_height_mm and ridge_bone_width_mm) or bone_points_lps_mm"
            )

        hazards: Optional[np.ndarray] = None
        if self.hazard_points_lps_mm is not None:
            hazards = _as_points_nx3(
                self.hazard_points_lps_mm,
                "hazard_points_lps_mm",
                min_points=0,
                max_points=_MAX_CLOUD_POINTS,
            )
            if hazards.shape[0] == 0:
                hazards = None

        prosthesis_ends: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if self.posterior_prosthesis_end_lps_mm is not None:
            raw_ends = self.posterior_prosthesis_end_lps_mm
            if isinstance(raw_ends, (str, bytes, bytearray, dict, set, frozenset)) or _is_bool(raw_ends):
                raise AllOnXOptimizerError("posterior_prosthesis_end_lps_mm must be a 2-tuple of 3D points")
            try:
                end_list = list(raw_ends)
            except TypeError:
                raise AllOnXOptimizerError("posterior_prosthesis_end_lps_mm must be a 2-tuple of 3D points") from None
            if len(end_list) != 2:
                raise AllOnXOptimizerError("posterior_prosthesis_end_lps_mm must contain exactly 2 points (right, left)")
            prosthesis_ends = (
                _as_vec3(end_list[0], "posterior_prosthesis_end_lps_mm[0]"),
                _as_vec3(end_list[1], "posterior_prosthesis_end_lps_mm[1]"),
            )

        lengths = _as_float_tuple(self.candidate_lengths_mm, "candidate_lengths_mm", allow_zero=False, max_val=40.0)
        diameters = _as_float_tuple(self.candidate_diameters_mm, "candidate_diameters_mm", allow_zero=False, max_val=12.0)
        mua_angles = _as_float_tuple(
            self.allowed_mua_angles_deg,
            "allowed_mua_angles_deg",
            allow_zero=True,
            max_val=90.0,
            strict_less_than_max=True,
        )

        min_haz = _strict_float(self.min_hazard_clearance_mm, "min_hazard_clearance_mm", allow_zero=False, max_val=50.0)
        min_inter = _strict_float(self.min_inter_implant_mm, "min_inter_implant_mm", allow_zero=False, max_val=50.0)
        max_div = _strict_float(self.max_mua_divergence_deg, "max_mua_divergence_deg", allow_zero=False, max_val=89.0)
        max_ratio = _strict_float(self.max_cantilever_ap_ratio, "max_cantilever_ap_ratio", allow_zero=False, max_val=20.0)
        min_wall = _strict_float(
            self.min_buccolingual_bone_wall_mm, "min_buccolingual_bone_wall_mm", allow_zero=True, max_val=10.0
        )
        max_cant = _strict_float(self.max_cantilever_length_mm, "max_cantilever_length_mm", allow_zero=False, max_val=100.0)
        min_ap = _strict_float(self.min_ap_spread_mm, "min_ap_spread_mm", allow_zero=False, max_val=100.0)
        min_area = _strict_float(
            self.min_support_polygon_area_mm2, "min_support_polygon_area_mm2", allow_zero=False, max_val=10000.0
        )
        min_ptilt = _strict_float(self.min_posterior_tilt_deg, "min_posterior_tilt_deg", allow_zero=True, max_val=60.0)
        max_ptilt = _strict_float(self.max_posterior_tilt_deg, "max_posterior_tilt_deg", allow_zero=False, max_val=60.0)
        if min_ptilt > max_ptilt:
            raise AllOnXOptimizerError("min_posterior_tilt_deg must be <= max_posterior_tilt_deg")
        max_atilt = _strict_float(self.max_anterior_tilt_deg, "max_anterior_tilt_deg", allow_zero=True, max_val=45.0)
        collar_h = _strict_float(self.mua_collar_height_mm, "mua_collar_height_mm", allow_zero=True, max_val=15.0)
        mua_r = _strict_float(self.mua_platform_radius_mm, "mua_platform_radius_mm", allow_zero=False, max_val=10.0)
        screw_r = _strict_float(
            self.prosthetic_screw_head_radius_mm, "prosthetic_screw_head_radius_mm", allow_zero=False, max_val=5.0
        )
        drv_len = _strict_float(self.driver_access_length_mm, "driver_access_length_mm", allow_zero=False, max_val=100.0)
        haz_rad = _strict_float(self.hazard_radius_mm, "hazard_radius_mm", allow_zero=True, max_val=10.0)

        if prosthesis_ends is not None:
            prosthesis_ends = (
                _make_readonly(prosthesis_ends[0]),
                _make_readonly(prosthesis_ends[1]),
            )

        object.__setattr__(self, "ridge_centerline_lps_mm", _make_readonly(centerline))
        object.__setattr__(self, "occlusal_normal_lps", _make_readonly(occ_hat))
        object.__setattr__(self, "ridge_bone_height_mm", _make_readonly(heights))
        object.__setattr__(self, "ridge_bone_width_mm", _make_readonly(widths))
        object.__setattr__(self, "bone_points_lps_mm", _make_readonly(bone_pts))
        object.__setattr__(self, "hazard_points_lps_mm", _make_readonly(hazards))
        object.__setattr__(self, "posterior_prosthesis_end_lps_mm", prosthesis_ends)
        object.__setattr__(self, "candidate_lengths_mm", lengths)
        object.__setattr__(self, "candidate_diameters_mm", diameters)
        object.__setattr__(self, "allowed_mua_angles_deg", mua_angles)
        object.__setattr__(self, "min_hazard_clearance_mm", min_haz)
        object.__setattr__(self, "min_inter_implant_mm", min_inter)
        object.__setattr__(self, "max_mua_divergence_deg", max_div)
        object.__setattr__(self, "max_cantilever_ap_ratio", max_ratio)
        object.__setattr__(self, "min_buccolingual_bone_wall_mm", min_wall)
        object.__setattr__(self, "max_cantilever_length_mm", max_cant)
        object.__setattr__(self, "min_ap_spread_mm", min_ap)
        object.__setattr__(self, "min_support_polygon_area_mm2", min_area)
        object.__setattr__(self, "min_posterior_tilt_deg", min_ptilt)
        object.__setattr__(self, "max_posterior_tilt_deg", max_ptilt)
        object.__setattr__(self, "max_anterior_tilt_deg", max_atilt)
        object.__setattr__(self, "mua_collar_height_mm", collar_h)
        object.__setattr__(self, "mua_platform_radius_mm", mua_r)
        object.__setattr__(self, "prosthetic_screw_head_radius_mm", screw_r)
        object.__setattr__(self, "driver_access_length_mm", drv_len)
        object.__setattr__(self, "hazard_radius_mm", haz_rad)
        object.__setattr__(self, "case_tag", clean_tag)


@dataclass(frozen=True)
class AllOnXImplantProposal:
    """Single implant + Multi-Unit Abutment specification inside a full-arch proposal."""

    site_id: str
    side: str
    role: str
    is_distal_tilted: bool
    platform_lps_mm: Tuple[float, float, float]
    apex_lps_mm: Tuple[float, float, float]
    axis_lps: Tuple[float, float, float]
    coronal_axis_lps: Tuple[float, float, float]
    length_mm: float
    diameter_mm: float
    tilt_from_occlusal_deg: float
    mua_angle_deg: float
    mua_clock_deg: float
    mua_azimuth_dir_lps: Optional[Tuple[float, float, float]]
    mua_axis_lps: Tuple[float, float, float]
    mua_divergence_from_draw_deg: float
    hazard_clearance_mm: Optional[float]
    available_bone_height_mm: float
    available_bone_width_mm: float
    buccolingual_wall_margin_mm: float
    narrow_ridge_warning: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "site_id": self.site_id,
            "side": self.side,
            "role": self.role,
            "is_distal_tilted": bool(self.is_distal_tilted),
            "platform_lps_mm": [float(c) for c in self.platform_lps_mm],
            "apex_lps_mm": [float(c) for c in self.apex_lps_mm],
            "axis_lps": [float(c) for c in self.axis_lps],
            "coronal_axis_lps": [float(c) for c in self.coronal_axis_lps],
            "length_mm": float(self.length_mm),
            "diameter_mm": float(self.diameter_mm),
            "tilt_from_occlusal_deg": float(self.tilt_from_occlusal_deg),
            "mua_angle_deg": float(self.mua_angle_deg),
            "mua_clock_deg": float(self.mua_clock_deg),
            "mua_azimuth_dir_lps": (
                None if self.mua_azimuth_dir_lps is None else [float(c) for c in self.mua_azimuth_dir_lps]
            ),
            "mua_axis_lps": [float(c) for c in self.mua_axis_lps],
            "mua_divergence_from_draw_deg": float(self.mua_divergence_from_draw_deg),
            "hazard_clearance_mm": None if self.hazard_clearance_mm is None else float(self.hazard_clearance_mm),
            "available_bone_height_mm": float(self.available_bone_height_mm),
            "available_bone_width_mm": float(self.available_bone_width_mm),
            "buccolingual_wall_margin_mm": float(self.buccolingual_wall_margin_mm),
            "narrow_ridge_warning": bool(self.narrow_ridge_warning),
        }


@dataclass(frozen=True)
class AllOnXPlanProposal:
    """Single ranked, QC-verified full-arch All-on-X proposal (always ``draft_ai``)."""

    rank: int
    strategy: str
    score: float
    strategy_score: float
    arch: str
    protocol: str
    implants: Tuple[AllOnXImplantProposal, ...]
    prosthetic_draw_axis_lps: Tuple[float, float, float]
    ap_spread_mm: float
    support_polygon_area_mm2: float
    cantilever_right_mm: float
    cantilever_left_mm: float
    max_cantilever_mm: float
    cantilever_ap_ratio: float
    min_hazard_clearance_mm: Optional[float]
    min_inter_implant_mm: float
    max_mua_divergence_deg: float
    max_pairwise_mua_divergence_deg: float
    max_posterior_tilt_deg: float
    min_buccolingual_wall_margin_mm: float
    ap_spread_qc_status: str
    mua_drawpath_qc_status: str
    multi_implant_qc_passed: bool
    warnings_vi: Tuple[str, ...]
    summary_vi: str
    draft_ai: bool = True
    clinician_approval_required: bool = True
    evidence_tier: str = "ESTIMATED"
    phi_free: bool = True

    def __post_init__(self) -> None:
        if type(self) is not AllOnXPlanProposal:
            raise AllOnXOptimizerError("AllOnXPlanProposal subclasses are forbidden")
        if type(self.draft_ai) is not bool or self.draft_ai is not True:
            raise AllOnXOptimizerError("AllOnXPlanProposal.draft_ai must be True")
        if type(self.clinician_approval_required) is not bool or self.clinician_approval_required is not True:
            raise AllOnXOptimizerError("AllOnXPlanProposal.clinician_approval_required must be True")
        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise AllOnXOptimizerError("AllOnXPlanProposal.evidence_tier must be 'ESTIMATED'")
        if type(self.phi_free) is not bool or self.phi_free is not True:
            raise AllOnXOptimizerError("AllOnXPlanProposal.phi_free must be True")
        if type(self.ap_spread_qc_status) is not str or self.ap_spread_qc_status != "PASS":
            raise AllOnXOptimizerError("AllOnXPlanProposal.ap_spread_qc_status must be 'PASS'")
        if type(self.mua_drawpath_qc_status) is not str or self.mua_drawpath_qc_status != "PASS":
            raise AllOnXOptimizerError("AllOnXPlanProposal.mua_drawpath_qc_status must be 'PASS'")
        if type(self.multi_implant_qc_passed) is not bool or self.multi_implant_qc_passed is not True:
            raise AllOnXOptimizerError("AllOnXPlanProposal.multi_implant_qc_passed must be True")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rank": int(self.rank),
            "strategy": self.strategy,
            "score": float(self.score),
            "strategy_score": float(self.strategy_score),
            "arch": self.arch,
            "protocol": self.protocol,
            "implants": [imp.to_dict() for imp in self.implants],
            "prosthetic_draw_axis_lps": [float(c) for c in self.prosthetic_draw_axis_lps],
            "ap_spread_mm": float(self.ap_spread_mm),
            "support_polygon_area_mm2": float(self.support_polygon_area_mm2),
            "cantilever_right_mm": float(self.cantilever_right_mm),
            "cantilever_left_mm": float(self.cantilever_left_mm),
            "max_cantilever_mm": float(self.max_cantilever_mm),
            "cantilever_ap_ratio": float(self.cantilever_ap_ratio),
            "min_hazard_clearance_mm": (
                None if self.min_hazard_clearance_mm is None else float(self.min_hazard_clearance_mm)
            ),
            "min_inter_implant_mm": float(self.min_inter_implant_mm),
            "max_mua_divergence_deg": float(self.max_mua_divergence_deg),
            "max_pairwise_mua_divergence_deg": float(self.max_pairwise_mua_divergence_deg),
            "max_posterior_tilt_deg": float(self.max_posterior_tilt_deg),
            "min_buccolingual_wall_margin_mm": float(self.min_buccolingual_wall_margin_mm),
            "ap_spread_qc_status": self.ap_spread_qc_status,
            "mua_drawpath_qc_status": self.mua_drawpath_qc_status,
            "multi_implant_qc_passed": bool(self.multi_implant_qc_passed),
            "warnings_vi": list(self.warnings_vi),
            "summary_vi": self.summary_vi,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
            "evidence_tier": self.evidence_tier,
            "phi_free": bool(self.phi_free),
        }


@dataclass(frozen=True)
class AllOnXResult:
    """Top-level optimizer output (Top-3 ranked proposals or fail-closed ``INFEASIBLE``)."""

    status: str
    arch: str
    protocol: str
    proposals: Tuple[AllOnXPlanProposal, ...]
    reason_vi: str
    arch_frame_origin_lps_mm: Tuple[float, float, float]
    arch_frame_right_lps: Tuple[float, float, float]
    arch_frame_anterior_lps: Tuple[float, float, float]
    arch_frame_occlusal_lps: Tuple[float, float, float]
    evaluated_candidates: int
    feasible_candidates: int
    draft_ai: bool = True
    clinician_approval_required: bool = True
    evidence_tier: str = "ESTIMATED"
    phi_free: bool = True

    def __post_init__(self) -> None:
        if type(self) is not AllOnXResult:
            raise AllOnXOptimizerError("AllOnXResult subclasses are forbidden")
        if type(self.status) is not str or self.status not in ("FEASIBLE", "INFEASIBLE"):
            raise AllOnXOptimizerError("AllOnXResult.status must be 'FEASIBLE' or 'INFEASIBLE'")
        if type(self.draft_ai) is not bool or self.draft_ai is not True:
            raise AllOnXOptimizerError("AllOnXResult.draft_ai must be True")
        if type(self.clinician_approval_required) is not bool or self.clinician_approval_required is not True:
            raise AllOnXOptimizerError("AllOnXResult.clinician_approval_required must be True")
        if type(self.evidence_tier) is not str or self.evidence_tier != "ESTIMATED":
            raise AllOnXOptimizerError("AllOnXResult.evidence_tier must be 'ESTIMATED'")
        if type(self.phi_free) is not bool or self.phi_free is not True:
            raise AllOnXOptimizerError("AllOnXResult.phi_free must be True")
        if type(self.proposals) is not tuple or not all(type(p) is AllOnXPlanProposal for p in self.proposals):
            raise AllOnXOptimizerError("AllOnXResult.proposals must be a tuple of AllOnXPlanProposal")
        if self.status == "INFEASIBLE" and len(self.proposals) != 0:
            raise AllOnXOptimizerError("INFEASIBLE result must have empty proposals")
        if self.status == "FEASIBLE" and len(self.proposals) == 0:
            raise AllOnXOptimizerError("FEASIBLE result must contain at least one proposal")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "arch": self.arch,
            "protocol": self.protocol,
            "proposals": [p.to_dict() for p in self.proposals],
            "reason_vi": self.reason_vi,
            "arch_frame_origin_lps_mm": [float(c) for c in self.arch_frame_origin_lps_mm],
            "arch_frame_right_lps": [float(c) for c in self.arch_frame_right_lps],
            "arch_frame_anterior_lps": [float(c) for c in self.arch_frame_anterior_lps],
            "arch_frame_occlusal_lps": [float(c) for c in self.arch_frame_occlusal_lps],
            "evaluated_candidates": int(self.evaluated_candidates),
            "feasible_candidates": int(self.feasible_candidates),
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
            "evidence_tier": self.evidence_tier,
            "phi_free": bool(self.phi_free),
        }


# ---------------------------------------------------------------------------
# Internal ridge geometry & candidate evaluation in intrinsic arch frame
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _LocalRidgeModel:
    pts_local: np.ndarray  # (N, 3) in (right, ant, occ)
    cum_s: np.ndarray  # (N,) arc length [0, L]
    heights: np.ndarray  # (N,)
    widths: np.ndarray  # (N,)
    arc_length: float
    apex_s: float
    right_arm_len: float
    left_arm_len: float
    z_span: float

    def sample_at_s(self, s_val: float) -> Tuple[np.ndarray, float, float]:
        s_c = min(self.arc_length, max(0.0, float(s_val)))
        idx = int(np.searchsorted(self.cum_s, s_c, side="right")) - 1
        idx = min(max(idx, 0), len(self.cum_s) - 2)
        s0 = float(self.cum_s[idx])
        s1 = float(self.cum_s[idx + 1])
        t = 0.0 if s1 <= s0 else (s_c - s0) / (s1 - s0)
        pos = (1.0 - t) * self.pts_local[idx] + t * self.pts_local[idx + 1]
        h = (1.0 - t) * float(self.heights[idx]) + t * float(self.heights[idx + 1])
        w = (1.0 - t) * float(self.widths[idx]) + t * float(self.widths[idx + 1])
        return pos, h, w

    def mesial_direction_xy(self, s_val: float, side: str, reach_mm: float) -> np.ndarray:
        """Unit horizontal (z=0) secant vector pointing mesially along the ridge curve.

        Aiming along the ridge secant from ``s_val`` toward ``s_mesial`` keeps both platform
        and apex centered inside the curved alveolar ridge.
        """
        step = max(2.0, min(reach_mm, 14.0))
        if side == "right":
            s_target = min(self.apex_s, s_val + step) if s_val < self.apex_s else min(self.arc_length, s_val + step)
            s_back = max(0.0, s_val - 2.0)
        else:
            s_target = max(self.apex_s, s_val - step) if s_val > self.apex_s else max(0.0, s_val - step)
            s_back = min(self.arc_length, s_val + 2.0)
        p0, _, _ = self.sample_at_s(s_val)
        p1, _, _ = self.sample_at_s(s_target)
        v = np.array([p1[0] - p0[0], p1[1] - p0[1], 0.0], dtype=np.float64)
        nrm = math.hypot(float(v[0]), float(v[1]))
        if nrm <= 1.0e-6:
            pb, _, _ = self.sample_at_s(s_back)
            v = np.array([p0[0] - pb[0], p0[1] - pb[1], 0.0], dtype=np.float64)
            nrm = math.hypot(float(v[0]), float(v[1]))
        if nrm <= 1.0e-6:
            # Fallback to anterior direction
            return np.array([0.0, 1.0, 0.0], dtype=np.float64)
        return v / nrm

    def nearest_station_metrics_xy(self, xy_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """For each 2D query point ``(M, 2)``, return ``(crest_z, height, width, lateral_offset)``."""
        seg_a = self.pts_local[:-1, :2]  # (N-1, 2)
        seg_b = self.pts_local[1:, :2]
        ab = seg_b - seg_a
        ab_sq = np.sum(ab * ab, axis=1)
        ab_sq_safe = np.where(ab_sq > 1.0e-18, ab_sq, 1.0)

        m = xy_pts.shape[0]
        crest_z = np.empty(m, dtype=np.float64)
        h_out = np.empty(m, dtype=np.float64)
        w_out = np.empty(m, dtype=np.float64)
        lat_out = np.empty(m, dtype=np.float64)

        for k in range(m):
            q = xy_pts[k]
            aq = q[None, :] - seg_a
            t = np.clip(np.sum(aq * ab, axis=1) / ab_sq_safe, 0.0, 1.0)
            proj = seg_a + t[:, None] * ab
            d2 = np.sum((proj - q[None, :]) ** 2, axis=1)
            j = int(np.argmin(d2))
            tj = float(t[j])
            crest_z[k] = (1.0 - tj) * float(self.pts_local[j, 2]) + tj * float(self.pts_local[j + 1, 2])
            h_out[k] = (1.0 - tj) * float(self.heights[j]) + tj * float(self.heights[j + 1])
            w_out[k] = (1.0 - tj) * float(self.widths[j]) + tj * float(self.widths[j + 1])
            lat_out[k] = math.sqrt(max(0.0, float(d2[j])))
        return crest_z, h_out, w_out, lat_out


def _derive_bone_profile_from_cloud(
    pts_local: np.ndarray,
    bone_local: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """SE(3)-invariant per-station vertical bone height and buccolingual width from bone cloud."""
    n = pts_local.shape[0]
    heights = np.zeros(n, dtype=np.float64)
    widths = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p = pts_local[i]
        if i == 0:
            t_vec = pts_local[1, :2] - pts_local[0, :2]
        elif i == n - 1:
            t_vec = pts_local[-1, :2] - pts_local[-2, :2]
        else:
            t_vec = pts_local[i + 1, :2] - pts_local[i - 1, :2]
        t_n = math.hypot(float(t_vec[0]), float(t_vec[1]))
        if t_n <= 1.0e-9:
            t_hat = np.array([1.0, 0.0], dtype=np.float64)
        else:
            t_hat = t_vec / t_n
        bl_hat = np.array([-t_hat[1], t_hat[0]], dtype=np.float64)

        rel_xy = bone_local[:, :2] - p[:2][None, :]
        along = np.abs(rel_xy @ t_hat)
        across = rel_xy @ bl_hat
        mask = (along <= 3.0) & (np.abs(across) <= 12.0)
        if not np.any(mask):
            mask = (along <= 6.0) & (np.abs(across) <= 16.0)
        if np.any(mask):
            sel_z = p[2] - bone_local[mask, 2]  # depth below crest along -occ_hat
            heights[i] = max(0.0, float(np.max(sel_z)))
            sel_bl = across[mask]
            # Symmetric usable half-width around the centerline so one-sided bone never false-passes.
            min_bl = float(np.min(sel_bl))
            max_bl = float(np.max(sel_bl))
            usable_half_w = min(max(0.0, max_bl), max(0.0, -min_bl))
            widths[i] = 2.0 * usable_half_w
    return heights, widths


@dataclass(frozen=True)
class _LocalImplantCand:
    site_id: str
    side: str
    role: str
    is_distal_tilted: bool
    s_arc: float
    platform_local: np.ndarray
    apex_local: np.ndarray
    axis_p2a_local: np.ndarray
    coronal_axis_local: np.ndarray
    length_mm: float
    diameter_mm: float
    tilt_deg: float
    mua_angle_deg: float
    mua_clock_deg: float
    mua_azimuth_local: Optional[np.ndarray]
    mua_axis_local: np.ndarray
    mua_div_deg: float
    hazard_clearance_mm: Optional[float]
    avail_height_mm: float
    avail_width_mm: float
    wall_margin_mm: float
    narrow_warning: bool
    key_tuple: Tuple[int, int, int, int]


def _evaluate_single_implant(
    *,
    ridge: _LocalRidgeModel,
    hazards_local: Optional[np.ndarray],
    req: AllOnXRequest,
    site_id: str,
    side: str,
    role: str,
    is_distal_tilted: bool,
    s_arc: float,
    tilt_deg: float,
    tilt_sign: float,
    length_mm: float,
    diameter_mm: float,
    key_tuple: Tuple[int, int, int, int],
    reject_counts: Dict[str, int],
) -> Optional[_LocalImplantCand]:
    """Evaluate bone containment, hazard clearance, and optimal MUA for one candidate implant."""
    pos, _, _ = ridge.sample_at_s(s_arc)
    radius_mm = 0.5 * diameter_mm

    # Local intrinsic frame axes: right=(1,0,0), ant=(0,1,0), occ=(0,0,1).
    occ_local = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ant_local = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    left_local = np.array([-1.0, 0.0, 0.0], dtype=np.float64)

    tilt_rad = math.radians(tilt_deg)
    if tilt_deg <= 1.0e-9:
        axis_p2a = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        horiz_reach = length_mm * math.sin(tilt_rad)
        mesial_xy = ridge.mesial_direction_xy(s_arc, side, horiz_reach) * tilt_sign
        if is_distal_tilted and float(np.dot(mesial_xy, ant_local)) <= 1.0e-6:
            reject_counts["bone_height"] += 1
            return None
        axis_p2a = math.cos(tilt_rad) * (-occ_local) + math.sin(tilt_rad) * mesial_xy
        axis_p2a = axis_p2a / float(np.linalg.norm(axis_p2a))

    coronal_axis = -axis_p2a
    apex = pos + length_mm * axis_p2a

    # 1. Exact bone height & width containment sampled along the entire implant shaft.
    taus = np.linspace(0.0, length_mm, 17, dtype=np.float64)
    shaft_pts = pos[None, :] + taus[:, None] * axis_p2a[None, :]
    crest_z, h_along, w_along, lat_along = ridge.nearest_station_metrics_xy(shaft_pts[:, :2])

    # Reject shafts emerging coronally above the alveolar crest (e.g. steep mesial drop)
    # as well as shafts/apical rims perforating vertically past available bone height.
    rim_drop = radius_mm * math.sin(tilt_rad)
    depths = crest_z - shaft_pts[:, 2]
    if np.any(depths < -_BOUNDARY_TOL_MM):
        reject_counts["bone_height"] += 1
        return None
    eff_depths = depths.copy()
    eff_depths[-1] += rim_drop
    if np.any(eff_depths > h_along + _BOUNDARY_TOL_MM):
        reject_counts["bone_height"] += 1
        return None

    # Buccolingual containment: cylinder must NEVER perforate cortex (wall_margin >= 0).
    wall_margins = 0.5 * w_along - (lat_along + radius_mm)
    min_wall_margin = float(np.min(wall_margins))
    if min_wall_margin < -_BOUNDARY_TOL_MM:
        reject_counts["bone_width"] += 1
        return None
    min_wall_margin = max(0.0, min_wall_margin)
    narrow_warning = min_wall_margin < req.min_buccolingual_bone_wall_mm - _BOUNDARY_TOL_MM

    # 2. Exact analytical point-to-cylinder hazard clearance (subtracting optional tube radius).
    haz_clear: Optional[float] = None
    if hazards_local is not None and hazards_local.shape[0] > 0:
        dists = _point_to_cylinder_distance_core(hazards_local, pos, axis_p2a, length_mm, radius_mm)
        haz_clear = float(np.min(dists)) - float(req.hazard_radius_mm)
        if haz_clear < req.min_hazard_clearance_mm - _BOUNDARY_TOL_MM:
            reject_counts["hazard_clearance"] += 1
            return None

    # 3. Solve exact optimal MUA angle & orientation toward occlusal_normal_lps.
    mua_ang, mua_az, mua_ax, mua_div, mua_clock = _solve_optimal_mua_core(
        coronal_axis=coronal_axis,
        draw_axis=occ_local,
        allowed_angles_deg=req.allowed_mua_angles_deg,
        arch_ant_hat=ant_local,
        arch_left_hat=left_local,
    )
    if mua_div > req.max_mua_divergence_deg + _BOUNDARY_TOL_DEG:
        reject_counts["mua_divergence"] += 1
        return None

    return _LocalImplantCand(
        site_id=site_id,
        side=side,
        role=role,
        is_distal_tilted=is_distal_tilted,
        s_arc=s_arc,
        platform_local=pos,
        apex_local=apex,
        axis_p2a_local=axis_p2a,
        coronal_axis_local=coronal_axis,
        length_mm=length_mm,
        diameter_mm=diameter_mm,
        tilt_deg=tilt_deg,
        mua_angle_deg=mua_ang,
        mua_clock_deg=mua_clock,
        mua_azimuth_local=mua_az,
        mua_axis_local=mua_ax,
        mua_div_deg=mua_div,
        hazard_clearance_mm=haz_clear,
        avail_height_mm=float(np.min(h_along)),
        avail_width_mm=float(np.min(w_along)),
        wall_margin_mm=min_wall_margin,
        narrow_warning=narrow_warning,
        key_tuple=key_tuple,
    )


def _implant_quality_score(cand: _LocalImplantCand, req: AllOnXRequest) -> float:
    """Intrinsic single-implant biomechanical quality (higher is better)."""
    len_norm = cand.length_mm / max(req.candidate_lengths_mm)
    wall_bonus = 1.0 if not cand.narrow_warning else max(0.0, cand.wall_margin_mm / max(req.min_buccolingual_bone_wall_mm, 1.0e-6))
    mua_bonus = 1.0 - (cand.mua_div_deg / max(req.max_mua_divergence_deg, 1.0))
    haz_bonus = (
        1.0
        if cand.hazard_clearance_mm is None
        else min(1.0, (cand.hazard_clearance_mm - req.min_hazard_clearance_mm) / 4.0)
    )
    return 0.30 * len_norm + 0.30 * wall_bonus + 0.25 * mua_bonus + 0.15 * haz_bonus


def _select_best_anterior_implant(
    *,
    ridge: _LocalRidgeModel,
    hazards_local: Optional[np.ndarray],
    req: AllOnXRequest,
    site_id: str,
    side: str,
    s_arc: float,
    s_idx: int,
    reject_counts: Dict[str, int],
) -> Optional[_LocalImplantCand]:
    """Pick the best feasible axial/near-axial anterior implant at station ``s_arc``."""
    tilt_grid: List[Tuple[float, float]] = [(0.0, 1.0)]
    if req.max_anterior_tilt_deg >= 5.0:
        for deg in (8.0, min(15.0, req.max_anterior_tilt_deg)):
            if deg <= req.max_anterior_tilt_deg + 1.0e-9:
                tilt_grid.append((deg, 1.0))
                tilt_grid.append((deg, -1.0))

    best: Optional[_LocalImplantCand] = None
    best_rank: Optional[Tuple[float, Tuple[int, int, int, int]]] = None

    for t_idx, (t_deg, t_sign) in enumerate(tilt_grid):
        for l_idx, length_mm in enumerate(req.candidate_lengths_mm):
            for d_idx, diam_mm in enumerate(req.candidate_diameters_mm):
                cand = _evaluate_single_implant(
                    ridge=ridge,
                    hazards_local=hazards_local,
                    req=req,
                    site_id=site_id,
                    side=side,
                    role="anterior_axial",
                    is_distal_tilted=False,
                    s_arc=s_arc,
                    tilt_deg=t_deg,
                    tilt_sign=t_sign,
                    length_mm=length_mm,
                    diameter_mm=diam_mm,
                    key_tuple=(s_idx, t_idx, l_idx, d_idx),
                    reject_counts=reject_counts,
                )
                if cand is None:
                    continue
                # Prefer 0-deg axial, clean wall margin, good length, and clearance.
                axial_pref = 1.0 - (t_deg / max(req.max_anterior_tilt_deg, 15.0))
                q = 0.65 * _implant_quality_score(cand, req) + 0.35 * axial_pref
                rk = (round(q, 9), (-s_idx, -t_idx, l_idx, d_idx))
                if best_rank is None or rk > best_rank:
                    best_rank = rk
                    best = cand
    return best


def _build_posterior_candidates(
    *,
    ridge: _LocalRidgeModel,
    hazards_local: Optional[np.ndarray],
    req: AllOnXRequest,
    side: str,
    reject_counts: Dict[str, int],
) -> List[_LocalImplantCand]:
    """Generate and Pareto-prune diverse feasible posterior tilted candidates for one side."""
    site_id = "R_POST" if side == "right" else "L_POST"
    arm_len = ridge.right_arm_len if side == "right" else ridge.left_arm_len
    f_start = 0.56 if req.protocol == "all_on_6" else 0.44
    f_vals = np.linspace(f_start, 0.96, 15, dtype=np.float64)

    # Tilt grid spans [min_posterior_tilt_deg, max_posterior_tilt_deg] and explicitly includes allowed MUA angles.
    raw_tilts = {float(req.min_posterior_tilt_deg), float(req.max_posterior_tilt_deg)}
    for base in (15.0, 17.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0):
        if req.min_posterior_tilt_deg - 1.0e-9 <= base <= req.max_posterior_tilt_deg + 1.0e-9:
            raw_tilts.add(base)
    for mua_a in req.allowed_mua_angles_deg:
        if req.min_posterior_tilt_deg - 1.0e-9 <= mua_a <= req.max_posterior_tilt_deg + 1.0e-9:
            raw_tilts.add(float(mua_a))
    tilt_grid = sorted(raw_tilts)

    # For each station, keep the best conservative candidate AND the best biomechanical candidate.
    per_station_best: List[_LocalImplantCand] = []
    for s_idx, frac in enumerate(f_vals):
        d_from_mid = float(frac) * arm_len
        s_arc = (ridge.apex_s - d_from_mid) if side == "right" else (ridge.apex_s + d_from_mid)
        s_arc = min(ridge.arc_length, max(0.0, s_arc))

        best_bio: Optional[Tuple[float, _LocalImplantCand]] = None
        best_cons: Optional[Tuple[float, _LocalImplantCand]] = None
        best_low_div: Optional[Tuple[float, _LocalImplantCand]] = None

        for t_idx, t_deg in enumerate(tilt_grid):
            for l_idx, length_mm in enumerate(req.candidate_lengths_mm):
                for d_idx, diam_mm in enumerate(req.candidate_diameters_mm):
                    cand = _evaluate_single_implant(
                        ridge=ridge,
                        hazards_local=hazards_local,
                        req=req,
                        site_id=site_id,
                        side=side,
                        role="posterior_tilted",
                        is_distal_tilted=True,
                        s_arc=s_arc,
                        tilt_deg=t_deg,
                        tilt_sign=1.0,
                        length_mm=length_mm,
                        diameter_mm=diam_mm,
                        key_tuple=(s_idx, t_idx, l_idx, d_idx),
                        reject_counts=reject_counts,
                    )
                    if cand is None:
                        continue
                    q_bio = _implant_quality_score(cand, req)
                    haz_s = 10.0 if cand.hazard_clearance_mm is None else cand.hazard_clearance_mm
                    q_cons = 0.55 * min(haz_s, 10.0) / 10.0 + 0.25 * (1.0 - t_deg / 60.0) + 0.20 * q_bio
                    q_div = 1.0 - cand.mua_div_deg / max(req.max_mua_divergence_deg, 1.0) + 0.2 * q_bio

                    if best_bio is None or round(q_bio, 9) > round(best_bio[0], 9):
                        best_bio = (q_bio, cand)
                    if best_cons is None or round(q_cons, 9) > round(best_cons[0], 9):
                        best_cons = (q_cons, cand)
                    if best_low_div is None or round(q_div, 9) > round(best_low_div[0], 9):
                        best_low_div = (q_div, cand)

        seen_keys = set()
        for pair in (best_bio, best_cons, best_low_div):
            if pair is not None and pair[1].key_tuple not in seen_keys:
                seen_keys.add(pair[1].key_tuple)
                per_station_best.append(pair[1])

    if len(per_station_best) <= 14:
        return per_station_best

    # Diverse deterministic pruning preserving max-distal, conservative-clearance, and balanced span.
    chosen: Dict[Tuple[int, int, int, int], _LocalImplantCand] = {}
    # 1. Most posterior (lowest y in local frame => largest AP-spread).
    by_post = sorted(per_station_best, key=lambda c: (round(float(c.platform_local[1]), 9), c.key_tuple))
    for c in by_post[:5]:
        chosen[c.key_tuple] = c
    # 2. Highest hazard clearance + gentle tilt.
    by_cons = sorted(
        per_station_best,
        key=lambda c: (
            -round(10.0 if c.hazard_clearance_mm is None else c.hazard_clearance_mm, 9),
            round(c.tilt_deg, 9),
            c.key_tuple,
        ),
    )
    for c in by_cons[:5]:
        chosen[c.key_tuple] = c
    # 3. Highest balanced quality across stations.
    by_bio = sorted(
        per_station_best,
        key=lambda c: (-round(_implant_quality_score(c, req), 9), c.key_tuple),
    )
    for c in by_bio[:6]:
        chosen[c.key_tuple] = c

    return sorted(chosen.values(), key=lambda c: c.key_tuple)


def _build_anterior_sets(
    *,
    ridge: _LocalRidgeModel,
    hazards_local: Optional[np.ndarray],
    req: AllOnXRequest,
    reject_counts: Dict[str, int],
) -> List[Tuple[_LocalImplantCand, ...]]:
    """Generate candidate symmetric anterior implant groups (2 for All-on-4, 4 for All-on-6)."""
    sets: List[Tuple[_LocalImplantCand, ...]] = []
    if req.protocol == "all_on_4":
        f_ants = (0.14, 0.20, 0.26, 0.32)
        for idx, f_a in enumerate(f_ants):
            s_r = max(0.0, ridge.apex_s - f_a * ridge.right_arm_len)
            s_l = min(ridge.arc_length, ridge.apex_s + f_a * ridge.left_arm_len)
            c_r = _select_best_anterior_implant(
                ridge=ridge,
                hazards_local=hazards_local,
                req=req,
                site_id="R_ANT",
                side="right",
                s_arc=s_r,
                s_idx=idx,
                reject_counts=reject_counts,
            )
            if c_r is None:
                continue
            c_l = _select_best_anterior_implant(
                ridge=ridge,
                hazards_local=hazards_local,
                req=req,
                site_id="L_ANT",
                side="left",
                s_arc=s_l,
                s_idx=idx,
                reject_counts=reject_counts,
            )
            if c_l is None:
                continue
            sets.append((c_r, c_l))
    else:
        # All-on-6: 2 inner anterior + 2 middle/premolar axial implants.
        configs = (
            (0.11, 0.34),
            (0.13, 0.40),
            (0.16, 0.44),
            (0.12, 0.38),
        )
        for idx, (f_in, f_mid) in enumerate(configs):
            s_r_ant = max(0.0, ridge.apex_s - f_in * ridge.right_arm_len)
            s_l_ant = min(ridge.arc_length, ridge.apex_s + f_in * ridge.left_arm_len)
            s_r_mid = max(0.0, ridge.apex_s - f_mid * ridge.right_arm_len)
            s_l_mid = min(ridge.arc_length, ridge.apex_s + f_mid * ridge.left_arm_len)
            c_ra = _select_best_anterior_implant(
                ridge=ridge,
                hazards_local=hazards_local,
                req=req,
                site_id="R_ANT",
                side="right",
                s_arc=s_r_ant,
                s_idx=idx,
                reject_counts=reject_counts,
            )
            if c_ra is None:
                continue
            c_la = _select_best_anterior_implant(
                ridge=ridge,
                hazards_local=hazards_local,
                req=req,
                site_id="L_ANT",
                side="left",
                s_arc=s_l_ant,
                s_idx=idx,
                reject_counts=reject_counts,
            )
            if c_la is None:
                continue
            c_rm = _select_best_anterior_implant(
                ridge=ridge,
                hazards_local=hazards_local,
                req=req,
                site_id="R_MID",
                side="right",
                s_arc=s_r_mid,
                s_idx=idx + 10,
                reject_counts=reject_counts,
            )
            if c_rm is None:
                continue
            c_lm = _select_best_anterior_implant(
                ridge=ridge,
                hazards_local=hazards_local,
                req=req,
                site_id="L_MID",
                side="left",
                s_arc=s_l_mid,
                s_idx=idx + 10,
                reject_counts=reject_counts,
            )
            if c_lm is None:
                continue
            sets.append((c_rm, c_ra, c_la, c_lm))
    return sets


def _compute_local_ap_and_cantilevers(
    implants: Sequence[_LocalImplantCand],
    post_r: _LocalImplantCand,
    post_l: _LocalImplantCand,
    ends_local: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[float, float, float, float]:
    """Exact AP-spread and bilateral posterior cantilever lengths in occlusal plane."""
    pr = post_r.platform_local[:2]
    pl = post_l.platform_local[:2]
    edge = pr - pl
    edge_len = math.hypot(float(edge[0]), float(edge[1]))
    if edge_len <= 1.0e-6:
        return 0.0, 0.0, 0.0, math.inf

    # Unit normal pointing anteriorly (+y) and posteriorly (-y) relative to fulcrum line.
    # Since pr is on +right (x > 0) and pl is on -right (x < 0), edge[0] > 0.
    n_ant = np.array([-edge[1] / edge_len, edge[0] / edge_len], dtype=np.float64)
    if float(n_ant[1]) < 0.0:
        n_ant = -n_ant
    n_post = -n_ant

    ap_spread = 0.0
    for imp in implants:
        proj = float(np.dot(imp.platform_local[:2] - pr, n_ant))
        if proj > ap_spread:
            ap_spread = proj

    if ends_local is None:
        return ap_spread, 0.0, 0.0, 0.0

    end_r, end_l = ends_local
    cant_r = max(0.0, float(np.dot(end_r[:2] - pr, n_post)))
    cant_l = max(0.0, float(np.dot(end_l[:2] - pl, n_post)))
    max_cant = max(cant_r, cant_l)
    ratio = (max_cant / ap_spread) if ap_spread > 1.0e-9 else math.inf
    return ap_spread, cant_r, cant_l, ratio


@dataclass
class _PreScoredLayout:
    implants_local: Tuple[_LocalImplantCand, ...]
    ap_local_mm: float
    cantilever_right_mm: float
    cantilever_left_mm: float
    ratio_local: float
    min_hazard_clearance_mm: Optional[float]
    min_capsule_inter_mm: float
    max_site_div_deg: float
    max_pair_div_deg: float
    max_posterior_tilt_deg: float
    min_wall_margin_mm: float
    balanced_score: float
    conservative_score: float
    max_ap_score: float
    tie_key: Tuple[Tuple[int, int, int, int], ...]


@dataclass
class _EvaluatedLayout:
    implants_local: Tuple[_LocalImplantCand, ...]
    implants_world: Tuple[AllOnXImplantProposal, ...]
    ap_spread_mm: float
    support_polygon_area_mm2: float
    cantilever_right_mm: float
    cantilever_left_mm: float
    max_cantilever_mm: float
    cantilever_ap_ratio: float
    min_hazard_clearance_mm: Optional[float]
    min_inter_implant_mm: float
    max_mua_divergence_deg: float
    max_pairwise_mua_divergence_deg: float
    max_posterior_tilt_deg: float
    min_wall_margin_mm: float
    ap_qc_status: str
    mua_qc_status: str
    balanced_score: float
    conservative_score: float
    max_ap_score: float
    tie_key: Tuple[Tuple[int, int, int, int], ...]


def _layout_is_distinct_local(
    a_imps: Sequence[_LocalImplantCand],
    b_imps: Sequence[_LocalImplantCand],
) -> bool:
    """True when two layouts differ meaningfully in platform position, tilt, or hardware."""
    for ia, ib in zip(a_imps, b_imps):
        if float(np.linalg.norm(ia.platform_local - ib.platform_local)) >= 0.75:
            return True
        if abs(ia.tilt_deg - ib.tilt_deg) >= 3.0:
            return True
        if abs(ia.length_mm - ib.length_mm) >= 0.5 or abs(ia.diameter_mm - ib.diameter_mm) >= 0.2:
            return True
        if abs(ia.mua_angle_deg - ib.mua_angle_deg) >= 1.0:
            return True
    return False


def _compute_strategy_scores(
    *,
    ordered_local: Sequence[_LocalImplantCand],
    ap_mm: float,
    ratio_val: float,
    has_ends: bool,
    min_haz: Optional[float],
    min_inter_mm: float,
    max_site_div: float,
    max_pair_div: float,
    max_ptilt: float,
    min_wall: float,
    frame: IntrinsicArchFrame,
    req: AllOnXRequest,
) -> Tuple[float, float, float]:
    n_imp = len(ordered_local)
    pr = ordered_local[0]
    pl = ordered_local[-1]
    narrow_penalty = sum(1.0 for c in ordered_local if c.narrow_warning) / float(n_imp)
    sym_err = abs(float(pr.platform_local[1] - pl.platform_local[1])) / max(frame.ap_depth_mm, 1.0)

    ap_norm = min(1.5, ap_mm / max(frame.ap_depth_mm, 1.0))
    cant_score = 1.0 if not has_ends else max(0.0, 1.0 - ratio_val / max(req.max_cantilever_ap_ratio, 1.0e-6))
    haz_margin_norm = (
        1.0 if min_haz is None else min(1.5, (min_haz - req.min_hazard_clearance_mm) / 4.0)
    )
    inter_margin_norm = min(1.2, max(0.0, (min_inter_mm - req.min_inter_implant_mm) / 5.0))
    div_score = 1.0 - max(max_site_div, max_pair_div) / max(req.max_mua_divergence_deg, 1.0)
    len_score = sum(c.length_mm for c in ordered_local) / (float(n_imp) * max(req.candidate_lengths_mm))
    wall_score = min(1.0, min_wall / max(req.min_buccolingual_bone_wall_mm, 1.0e-6))
    gentle_tilt_score = 1.0 - (max_ptilt - req.min_posterior_tilt_deg) / max(
        req.max_posterior_tilt_deg - req.min_posterior_tilt_deg, 1.0
    )

    balanced_score = (
        0.28 * ap_norm
        + 0.16 * cant_score
        + 0.18 * haz_margin_norm
        + 0.14 * div_score
        + 0.10 * len_score
        + 0.08 * wall_score
        + 0.06 * inter_margin_norm
        - 0.12 * narrow_penalty
        - 0.06 * sym_err
    )
    conservative_score = (
        0.42 * haz_margin_norm
        + 0.18 * inter_margin_norm
        + 0.14 * wall_score
        + 0.12 * gentle_tilt_score
        + 0.08 * div_score
        + 0.06 * ap_norm
        - 0.15 * narrow_penalty
    )
    max_ap_score = (
        0.56 * ap_norm
        + 0.22 * cant_score
        + 0.08 * div_score
        + 0.06 * len_score
        + 0.04 * wall_score
        + 0.04 * haz_margin_norm
        - 0.08 * narrow_penalty
    )
    return float(balanced_score), float(conservative_score), float(max_ap_score)


def _materialize_world_implant(
    cand: _LocalImplantCand,
    frame: IntrinsicArchFrame,
) -> AllOnXImplantProposal:
    plat_w = frame.local_to_world_point(cand.platform_local)
    apex_w = frame.local_to_world_point(cand.apex_local)
    axis_w = frame.local_to_world_vec(cand.axis_p2a_local)
    cor_w = frame.local_to_world_vec(cand.coronal_axis_local)
    mua_ax_w = frame.local_to_world_vec(cand.mua_axis_local)
    mua_az_w = None if cand.mua_azimuth_local is None else _tuple3(frame.local_to_world_vec(cand.mua_azimuth_local))
    return AllOnXImplantProposal(
        site_id=cand.site_id,
        side=cand.side,
        role=cand.role,
        is_distal_tilted=cand.is_distal_tilted,
        platform_lps_mm=_tuple3(plat_w),
        apex_lps_mm=_tuple3(apex_w),
        axis_lps=_tuple3(axis_w),
        coronal_axis_lps=_tuple3(cor_w),
        length_mm=float(cand.length_mm),
        diameter_mm=float(cand.diameter_mm),
        tilt_from_occlusal_deg=float(cand.tilt_deg),
        mua_angle_deg=float(cand.mua_angle_deg),
        mua_clock_deg=float(cand.mua_clock_deg),
        mua_azimuth_dir_lps=mua_az_w,
        mua_axis_lps=_tuple3(mua_ax_w),
        mua_divergence_from_draw_deg=float(cand.mua_div_deg),
        hazard_clearance_mm=None if cand.hazard_clearance_mm is None else float(cand.hazard_clearance_mm),
        available_bone_height_mm=float(cand.avail_height_mm),
        available_bone_width_mm=float(cand.avail_width_mm),
        buccolingual_wall_margin_mm=float(cand.wall_margin_mm),
        narrow_ridge_warning=bool(cand.narrow_warning),
    )


def _cross_check_layout_with_ivn_qc(
    *,
    implants_world: Sequence[AllOnXImplantProposal],
    frame: IntrinsicArchFrame,
    ridge_z_span: float,
    req: AllOnXRequest,
    reject_counts: Dict[str, int],
) -> Optional[Tuple[float, float, float, float, float, float, float, str, str]]:
    """Cross-verify candidate layout directly against DIBIX's mathematical QC core.

    Returns ``(ap_spread_mm, support_area_mm2, max_cantilever_mm, ratio, min_inter_gjk_mm,
    max_site_div_deg, max_pair_div_deg, ap_status, mua_status)`` or ``None`` if any QC gate fails.
    """
    # 1. Exact GJK 3D cylinder-to-cylinder clearance via ivn.multi_implant.check_implant_pairs
    solids = [
        ImplantSolid.cylinder(
            implant_id=imp.site_id,
            platform_lps=imp.platform_lps_mm,
            axis_lps=imp.axis_lps,
            length_mm=imp.length_mm,
            diameter_mm=imp.diameter_mm,
        )
        for imp in implants_world
    ]
    try:
        pair_results = check_implant_pairs(
            solids,
            min_surface_distance_mm=req.min_inter_implant_mm,
            max_axis_angle_deg=180.0,
        )
    except MultiImplantError:
        reject_counts["multi_implant_qc"] += 1
        return None
    if not pair_results or not all(pr.passed for pr in pair_results):
        reject_counts["inter_implant_clearance"] += 1
        return None
    min_inter_gjk = min(float(pr.surface_distance_mm) for pr in pair_results)
    if min_inter_gjk < req.min_inter_implant_mm - _BOUNDARY_TOL_MM:
        reject_counts["inter_implant_clearance"] += 1
        return None

    # 2. Full-arch A-P spread & cantilever ratio QC via ivn.ap_spread_qc
    arch_sites = [
        ArchImplantSite(
            site_id=imp.site_id,
            platform_lps=imp.platform_lps_mm,
            axis_lps=imp.axis_lps,
            is_distal_tilted=imp.is_distal_tilted,
        )
        for imp in implants_world
    ]
    cant_endpoints: Tuple[Tuple[float, float, float], ...] = ()
    if req.posterior_prosthesis_end_lps_mm is not None:
        cant_endpoints = (
            _tuple3(req.posterior_prosthesis_end_lps_mm[0]),
            _tuple3(req.posterior_prosthesis_end_lps_mm[1]),
        )
    ap_thr = ApSpreadThresholds(
        min_ap_spread_mm=req.min_ap_spread_mm,
        max_cantilever_to_ap_ratio=req.max_cantilever_ap_ratio,
        max_cantilever_length_mm=req.max_cantilever_length_mm,
        min_support_polygon_area_mm2=req.min_support_polygon_area_mm2,
        max_distal_tilt_deg=req.max_posterior_tilt_deg,
        min_inter_implant_span_mm=req.min_inter_implant_mm,
    )
    try:
        ap_qc = evaluate_full_arch_ap_spread_qc(
            arch_sites,
            _tuple3(frame.occ_hat),
            _tuple3(frame.ant_hat),
            cantilever_endpoints_lps=cant_endpoints,
            thresholds=ap_thr,
            jaw=req.arch,
            case_tag=req.case_tag,
        )
    except ApSpreadQCError:
        reject_counts["ap_spread_qc"] += 1
        return None
    if ap_qc.status != "PASS" or ap_qc.cantilever_to_ap_ratio is None:
        reject_counts["ap_spread_qc"] += 1
        return None

    # 3. MUA passive-fit draw-path & driver-access QC via ivn.mua_drawpath_qc
    mua_sites = [
        MuaSiteSpec(
            site_id=imp.site_id,
            implant_platform_lps=imp.platform_lps_mm,
            implant_axis_lps=imp.coronal_axis_lps,
            mua_nominal_angle_deg=imp.mua_angle_deg,
            mua_azimuth_dir_lps=imp.mua_azimuth_dir_lps,
            mua_collar_height_mm=req.mua_collar_height_mm,
            mua_platform_radius_mm=req.mua_platform_radius_mm,
            prosthetic_screw_head_radius_mm=req.prosthetic_screw_head_radius_mm,
            driver_access_length_mm=req.driver_access_length_mm,
        )
        for imp in implants_world
    ]
    mua_thr = MuaDrawPathThresholds(
        max_site_divergence_from_draw_path_deg=req.max_mua_divergence_deg,
        max_pairwise_mua_divergence_deg=req.max_mua_divergence_deg,
        min_inter_mua_edge_clearance_mm=0.0,
        min_screw_driver_clearance_mm=0.0,
        max_platform_plane_step_mm=max(12.0, ridge_z_span + max(6.0, req.mua_collar_height_mm)),
        min_arch_span_mm=10.0,
    )
    try:
        mua_qc = evaluate_mua_drawpath_qc(
            mua_sites,
            thresholds=mua_thr,
            preferred_draw_path_lps=_tuple3(frame.occ_hat),
            case_id=req.case_tag,
        )
    except MuaDrawPathError:
        reject_counts["mua_drawpath_qc"] += 1
        return None
    if (
        not mua_qc.passed
        or mua_qc.max_site_divergence_deg is None
        or mua_qc.max_pairwise_divergence_deg is None
    ):
        reject_counts["mua_drawpath_qc"] += 1
        return None

    return (
        float(ap_qc.ap_spread_mm),
        float(ap_qc.support_polygon_area_mm2),
        float(ap_qc.max_cantilever_mm),
        float(ap_qc.cantilever_to_ap_ratio),
        float(min_inter_gjk),
        float(mua_qc.max_site_divergence_deg),
        float(mua_qc.max_pairwise_divergence_deg),
        str(ap_qc.status),
        str(mua_qc.status),
    )


def _build_infeasible_reason_vi(reject_counts: Dict[str, int], req: AllOnXRequest) -> str:
    """Build deterministic Vietnamese clinical explanation when no safe layout survives."""
    ordered = sorted(
        ((cnt, key) for key, cnt in reject_counts.items() if cnt > 0),
        key=lambda item: (-item[0], item[1]),
    )
    label_map = {
        "hazard_clearance": f"khoảng cách an toàn cấu trúc nguy hiểm (< {req.min_hazard_clearance_mm:.1f} mm)",
        "bone_height": "chiều cao xương dọc trục không đủ chứa chiều dài implant ứng viên",
        "bone_width": "bề rộng sống hàm không đủ chứa đường kính implant ứng viên",
        "inter_implant_clearance": f"khoảng cách giữa các implant (< {req.min_inter_implant_mm:.1f} mm)",
        "mua_divergence": f"độ lệch trục phục hình MUA (> {req.max_mua_divergence_deg:.1f} độ)",
        "cantilever_ratio": f"tỷ lệ cantilever/A-P vượt ngưỡng (> {req.max_cantilever_ap_ratio:.2f})",
        "ap_spread_qc": "kiểm định hình học A-P spread / đa giác nâng đỡ chưa đạt",
        "mua_drawpath_qc": "kiểm định hướng lắp thụ động MUA / va chạm tua-vít chưa đạt",
        "multi_implant_qc": "kiểm định va chạm hình học đa implant chưa đạt",
    }
    top_reasons = [label_map[k] for _, k in ordered[:3] if k in label_map]
    if not top_reasons:
        return (
            "Không tìm thấy phương án All-on-X an toàn thỏa mãn đồng thời các ràng buộc hình học và sinh cơ học "
            "(cần bác sĩ xem xét điều chỉnh chiều dài/đường kính implant, mức hạ xương hoặc phác đồ)."
        )
    return (
        "Không tìm thấy phương án All-on-X khả thi và an toàn; nguyên nhân chính: "
        + "; ".join(top_reasons)
        + ". Yêu cầu bác sĩ đánh giá trực tiếp trên CBCT."
    )


def _format_strategy_summary_vi(
    strategy: str,
    layout: _EvaluatedLayout,
    protocol: str,
) -> Tuple[str, Tuple[str, ...]]:
    names = {
        "balanced_biomechanics": "Cân bằng sinh cơ học",
        "conservative_clearance": "Ưu tiên khoảng an toàn cấu trúc giải phẫu",
        "max_ap_spread": "Tối đa hóa A-P spread và giảm cantilever",
    }
    proto_label = "All-on-4" if protocol == "all_on_4" else "All-on-6"
    haz_str = (
        "không khai báo vùng nguy hiểm"
        if layout.min_hazard_clearance_mm is None
        else f"khoảng an toàn tối thiểu {layout.min_hazard_clearance_mm:.2f} mm"
    )
    summary = (
        f"[Bản nháp AI – cần bác sĩ phê duyệt] {proto_label} ({names[strategy]}): "
        f"A-P spread {layout.ap_spread_mm:.2f} mm, tỷ lệ cantilever/A-P {layout.cantilever_ap_ratio:.2f}, "
        f"{haz_str}, độ lệch trục MUA tối đa {layout.max_mua_divergence_deg:.2f} độ."
    )
    warnings: List[str] = []
    if any(imp.narrow_warning for imp in layout.implants_local):
        warnings.append(
            f"Sống hàm hẹp tại một số vị trí (vách xương còn lại tối thiểu {layout.min_wall_margin_mm:.2f} mm): "
            "cần bác sĩ cân nhắc hạ xương (alveoloplasty) hoặc ghép xương."
        )
    if layout.max_posterior_tilt_deg >= 40.0:
        warnings.append(
            f"Góc nghiêng implant sau lớn ({layout.max_posterior_tilt_deg:.1f} độ): "
            "cần kiểm tra kỹ hướng đặt mũi khoan và MUA góc lớn."
        )
    return summary, tuple(warnings)


def propose_allonx_plans(request: AllOnXRequest) -> AllOnXResult:
    """Run deterministic, ``SE(3)``-invariant multi-objective Full-Arch All-on-X optimization.

    Returns up to 3 distinct ranked, QC-verified ``AllOnXPlanProposal`` strategies
    (``balanced_biomechanics``, ``conservative_clearance``, ``max_ap_spread``), or a
    fail-closed ``AllOnXResult(status='INFEASIBLE')`` if no clinically safe plan exists.
    """
    if type(request) is not AllOnXRequest:
        raise AllOnXOptimizerError("request must be an AllOnXRequest instance")

    frame = build_intrinsic_arch_frame(request.ridge_centerline_lps_mm, request.occlusal_normal_lps)
    pts_local = frame.world_to_local_points(request.ridge_centerline_lps_mm)
    diffs = np.diff(pts_local, axis=0)
    cum_s = np.concatenate(([0.0], np.cumsum(np.linalg.norm(diffs, axis=1))))

    if request.ridge_bone_height_mm is not None and request.ridge_bone_width_mm is not None:
        heights = request.ridge_bone_height_mm
        widths = request.ridge_bone_width_mm
    else:
        assert request.bone_points_lps_mm is not None
        bone_local = frame.world_to_local_points(request.bone_points_lps_mm)
        est_h, est_w = _derive_bone_profile_from_cloud(pts_local, bone_local)
        heights = est_h if request.ridge_bone_height_mm is None else request.ridge_bone_height_mm
        widths = est_w if request.ridge_bone_width_mm is None else request.ridge_bone_width_mm

    ridge = _LocalRidgeModel(
        pts_local=pts_local,
        cum_s=cum_s,
        heights=heights,
        widths=widths,
        arc_length=float(cum_s[-1]),
        apex_s=frame.apex_arc_mm,
        right_arm_len=max(1.0, frame.apex_arc_mm),
        left_arm_len=max(1.0, float(cum_s[-1]) - frame.apex_arc_mm),
        z_span=float(np.max(pts_local[:, 2]) - np.min(pts_local[:, 2])),
    )

    hazards_local: Optional[np.ndarray] = None
    if request.hazard_points_lps_mm is not None and request.hazard_points_lps_mm.shape[0] > 0:
        hazards_local = frame.world_to_local_points(request.hazard_points_lps_mm)

    ends_local: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if request.posterior_prosthesis_end_lps_mm is not None:
        e_pair = np.vstack((request.posterior_prosthesis_end_lps_mm[0], request.posterior_prosthesis_end_lps_mm[1]))
        e_loc = frame.world_to_local_points(e_pair)
        ends_local = (e_loc[0], e_loc[1])

    reject_counts: Dict[str, int] = {
        "hazard_clearance": 0,
        "bone_height": 0,
        "bone_width": 0,
        "inter_implant_clearance": 0,
        "mua_divergence": 0,
        "cantilever_ratio": 0,
        "ap_spread_qc": 0,
        "mua_drawpath_qc": 0,
        "multi_implant_qc": 0,
    }

    anterior_sets = _build_anterior_sets(
        ridge=ridge,
        hazards_local=hazards_local,
        req=request,
        reject_counts=reject_counts,
    )
    post_r_cands = _build_posterior_candidates(
        ridge=ridge,
        hazards_local=hazards_local,
        req=request,
        side="right",
        reject_counts=reject_counts,
    )
    post_l_cands = _build_posterior_candidates(
        ridge=ridge,
        hazards_local=hazards_local,
        req=request,
        side="left",
        reject_counts=reject_counts,
    )

    evaluated_layouts = 0
    prescored: List[_PreScoredLayout] = []
    max_r_cand = 0.5 * max(request.candidate_diameters_mm)
    has_ends = ends_local is not None

    for ant_group in anterior_sets:
        for pr in post_r_cands:
            for pl in post_l_cands:
                evaluated_layouts += 1
                if request.protocol == "all_on_4":
                    ordered_local = (pr, ant_group[0], ant_group[1], pl)
                else:
                    ordered_local = (pr, ant_group[0], ant_group[1], ant_group[2], ant_group[3], pl)

                # Fast inter-implant capsule pre-screen (conservative lower bound; never drops valid pairs).
                n_imp = len(ordered_local)
                min_cap_lb = math.inf
                for i in range(n_imp):
                    ci = ordered_local[i]
                    for j in range(i + 1, n_imp):
                        cj = ordered_local[j]
                        seg_d = _segment_segment_distance_3d(
                            ci.platform_local,
                            ci.axis_p2a_local,
                            ci.length_mm,
                            cj.platform_local,
                            cj.axis_p2a_local,
                            cj.length_mm,
                        )
                        cap_lb = seg_d - 0.5 * (ci.diameter_mm + cj.diameter_mm)
                        if cap_lb < min_cap_lb:
                            min_cap_lb = cap_lb
                if min_cap_lb < request.min_inter_implant_mm - 2.0 * max_r_cand:
                    reject_counts["inter_implant_clearance"] += 1
                    continue

                # Pairwise MUA divergence pre-check.
                max_pair_div = 0.0
                for i in range(n_imp):
                    for j in range(i + 1, n_imp):
                        ang = _unit_angle_deg(ordered_local[i].mua_axis_local, ordered_local[j].mua_axis_local)
                        if ang > max_pair_div:
                            max_pair_div = ang
                if max_pair_div > request.max_mua_divergence_deg + _BOUNDARY_TOL_DEG:
                    reject_counts["mua_divergence"] += 1
                    continue

                # Fast AP-spread & cantilever ratio pre-check.
                ap_loc, cant_r, cant_l, ratio_loc = _compute_local_ap_and_cantilevers(
                    ordered_local, pr, pl, ends_local
                )
                if ap_loc < request.min_ap_spread_mm - _BOUNDARY_TOL_MM:
                    reject_counts["ap_spread_qc"] += 1
                    continue
                if has_ends and (
                    ratio_loc > request.max_cantilever_ap_ratio + 1.0e-7
                    or max(cant_r, cant_l) > request.max_cantilever_length_mm + _BOUNDARY_TOL_MM
                ):
                    reject_counts["cantilever_ratio"] += 1
                    continue

                haz_vals = [c.hazard_clearance_mm for c in ordered_local if c.hazard_clearance_mm is not None]
                min_haz = min(haz_vals) if haz_vals else None
                max_site_div = max(c.mua_div_deg for c in ordered_local)
                max_ptilt = max(pr.tilt_deg, pl.tilt_deg)
                min_wall = min(c.wall_margin_mm for c in ordered_local)

                bal_s, cons_s, map_s = _compute_strategy_scores(
                    ordered_local=ordered_local,
                    ap_mm=ap_loc,
                    ratio_val=ratio_loc,
                    has_ends=has_ends,
                    min_haz=min_haz,
                    min_inter_mm=min_cap_lb,
                    max_site_div=max_site_div,
                    max_pair_div=max_pair_div,
                    max_ptilt=max_ptilt,
                    min_wall=min_wall,
                    frame=frame,
                    req=request,
                )
                prescored.append(
                    _PreScoredLayout(
                        implants_local=ordered_local,
                        ap_local_mm=ap_loc,
                        cantilever_right_mm=cant_r,
                        cantilever_left_mm=cant_l,
                        ratio_local=ratio_loc,
                        min_hazard_clearance_mm=min_haz,
                        min_capsule_inter_mm=min_cap_lb,
                        max_site_div_deg=max_site_div,
                        max_pair_div_deg=max_pair_div,
                        max_posterior_tilt_deg=max_ptilt,
                        min_wall_margin_mm=min_wall,
                        balanced_score=bal_s,
                        conservative_score=cons_s,
                        max_ap_score=map_s,
                        tie_key=tuple(c.key_tuple for c in ordered_local),
                    )
                )

    if not prescored:
        return AllOnXResult(
            status="INFEASIBLE",
            arch=request.arch,
            protocol=request.protocol,
            proposals=(),
            reason_vi=_build_infeasible_reason_vi(reject_counts, request),
            arch_frame_origin_lps_mm=_tuple3(frame.origin_lps_mm),
            arch_frame_right_lps=_tuple3(frame.right_hat),
            arch_frame_anterior_lps=_tuple3(frame.ant_hat),
            arch_frame_occlusal_lps=_tuple3(frame.occ_hat),
            evaluated_candidates=evaluated_layouts,
            feasible_candidates=0,
        )

    # Lazily cross-verify top ranked candidates per strategy against DIBIX's exact QC core
    # (GJK multi-implant + AP-spread QC + MUA draw-path QC), caching per layout tie_key.
    qc_cache: Dict[Tuple[Tuple[int, int, int, int], ...], Optional[_EvaluatedLayout]] = {}

    def _verify_candidate(pre: _PreScoredLayout) -> Optional[_EvaluatedLayout]:
        if pre.tie_key in qc_cache:
            return qc_cache[pre.tie_key]
        world_implants = tuple(_materialize_world_implant(c, frame) for c in pre.implants_local)
        qc_out = _cross_check_layout_with_ivn_qc(
            implants_world=world_implants,
            frame=frame,
            ridge_z_span=ridge.z_span,
            req=request,
            reject_counts=reject_counts,
        )
        if qc_out is None:
            qc_cache[pre.tie_key] = None
            return None
        (
            ap_qc_mm,
            poly_area,
            max_cant_qc,
            ratio_qc,
            min_inter_gjk,
            max_site_div_qc,
            max_pair_div_qc,
            ap_status,
            mua_status,
        ) = qc_out
        bal_s, cons_s, map_s = _compute_strategy_scores(
            ordered_local=pre.implants_local,
            ap_mm=ap_qc_mm,
            ratio_val=ratio_qc,
            has_ends=has_ends,
            min_haz=pre.min_hazard_clearance_mm,
            min_inter_mm=min_inter_gjk,
            max_site_div=max_site_div_qc,
            max_pair_div=max_pair_div_qc,
            max_ptilt=pre.max_posterior_tilt_deg,
            min_wall=pre.min_wall_margin_mm,
            frame=frame,
            req=request,
        )
        ev = _EvaluatedLayout(
            implants_local=pre.implants_local,
            implants_world=world_implants,
            ap_spread_mm=ap_qc_mm,
            support_polygon_area_mm2=poly_area,
            cantilever_right_mm=pre.cantilever_right_mm,
            cantilever_left_mm=pre.cantilever_left_mm,
            max_cantilever_mm=max_cant_qc,
            cantilever_ap_ratio=ratio_qc,
            min_hazard_clearance_mm=pre.min_hazard_clearance_mm,
            min_inter_implant_mm=min_inter_gjk,
            max_mua_divergence_deg=max_site_div_qc,
            max_pairwise_mua_divergence_deg=max_pair_div_qc,
            max_posterior_tilt_deg=pre.max_posterior_tilt_deg,
            min_wall_margin_mm=pre.min_wall_margin_mm,
            ap_qc_status=ap_status,
            mua_qc_status=mua_status,
            balanced_score=bal_s,
            conservative_score=cons_s,
            max_ap_score=map_s,
            tie_key=pre.tie_key,
        )
        qc_cache[pre.tie_key] = ev
        return ev

    pre_extractors = {
        "balanced_biomechanics": lambda x: (round(x.balanced_score, 9), round(x.ap_local_mm, 6)),
        "conservative_clearance": lambda x: (
            round(x.conservative_score, 9),
            round(100.0 if x.min_hazard_clearance_mm is None else x.min_hazard_clearance_mm, 6),
        ),
        "max_ap_spread": lambda x: (round(x.max_ap_score, 9), round(x.ap_local_mm, 6)),
    }
    verified_extractors = {
        "balanced_biomechanics": lambda x: (round(x.balanced_score, 9), round(x.ap_spread_mm, 6)),
        "conservative_clearance": lambda x: (
            round(x.conservative_score, 9),
            round(100.0 if x.min_hazard_clearance_mm is None else x.min_hazard_clearance_mm, 6),
        ),
        "max_ap_spread": lambda x: (round(x.max_ap_score, 9), round(x.ap_spread_mm, 6)),
    }

    # Select specialist extremes first so max_ap_spread & conservative_clearance keep their
    # true clinical optima rather than being displaced by balanced_biomechanics deduplication.
    selection_order = (
        "max_ap_spread",
        "conservative_clearance",
        "balanced_biomechanics",
    )
    selected: List[Tuple[str, _EvaluatedLayout]] = []
    for strat in selection_order:
        pre_ext = pre_extractors[strat]
        ranked_pre = sorted(
            prescored,
            key=lambda x: (-pre_ext(x)[0], -pre_ext(x)[1], x.tie_key),
        )
        verified_pool: List[_EvaluatedLayout] = []
        for pre in ranked_pre:
            if not all(_layout_is_distinct_local(pre.implants_local, prev.implants_local) for _, prev in selected):
                continue
            ev = _verify_candidate(pre)
            if ev is not None:
                verified_pool.append(ev)
                if len(verified_pool) >= 5:
                    break
        if verified_pool:
            ver_ext = verified_extractors[strat]
            verified_pool.sort(key=lambda x: (-ver_ext(x)[0], -ver_ext(x)[1], x.tie_key))
            selected.append((strat, verified_pool[0]))

    if not selected:
        return AllOnXResult(
            status="INFEASIBLE",
            arch=request.arch,
            protocol=request.protocol,
            proposals=(),
            reason_vi=_build_infeasible_reason_vi(reject_counts, request),
            arch_frame_origin_lps_mm=_tuple3(frame.origin_lps_mm),
            arch_frame_right_lps=_tuple3(frame.right_hat),
            arch_frame_anterior_lps=_tuple3(frame.ant_hat),
            arch_frame_occlusal_lps=_tuple3(frame.occ_hat),
            evaluated_candidates=evaluated_layouts,
            feasible_candidates=0,
        )

    verified_count = sum(1 for v in qc_cache.values() if v is not None)

    # Order final proposals by balanced composite score descending so rank=1 is top overall.
    selected.sort(key=lambda item: (-round(item[1].balanced_score, 9), _STRATEGIES.index(item[0])))

    proposals_out: List[AllOnXPlanProposal] = []
    for rank_idx, (strat, layout) in enumerate(selected, start=1):
        strat_score = (
            layout.balanced_score
            if strat == "balanced_biomechanics"
            else (layout.conservative_score if strat == "conservative_clearance" else layout.max_ap_score)
        )
        # Recompute exact per-side cantilever lengths via canonical ivn.ap_spread_qc on the final winners
        # so max(cantilever_right_mm, cantilever_left_mm) == max_cantilever_mm holds identically even on asymmetric arches.
        cant_r_exact = layout.cantilever_right_mm
        cant_l_exact = layout.cantilever_left_mm
        if request.posterior_prosthesis_end_lps_mm is not None:
            arch_sites_w = [
                ArchImplantSite(
                    site_id=imp.site_id,
                    platform_lps=imp.platform_lps_mm,
                    axis_lps=imp.axis_lps,
                    is_distal_tilted=imp.is_distal_tilted,
                )
                for imp in layout.implants_world
            ]
            ap_thr_w = ApSpreadThresholds(
                min_ap_spread_mm=request.min_ap_spread_mm,
                max_cantilever_to_ap_ratio=request.max_cantilever_ap_ratio,
                max_cantilever_length_mm=request.max_cantilever_length_mm,
                min_support_polygon_area_mm2=request.min_support_polygon_area_mm2,
                max_distal_tilt_deg=request.max_posterior_tilt_deg,
                min_inter_implant_span_mm=request.min_inter_implant_mm,
            )
            qc_r = evaluate_full_arch_ap_spread_qc(
                arch_sites_w,
                _tuple3(frame.occ_hat),
                _tuple3(frame.ant_hat),
                cantilever_endpoints_lps=(_tuple3(request.posterior_prosthesis_end_lps_mm[0]),),
                thresholds=ap_thr_w,
                jaw=request.arch,
                case_tag=request.case_tag,
            )
            qc_l = evaluate_full_arch_ap_spread_qc(
                arch_sites_w,
                _tuple3(frame.occ_hat),
                _tuple3(frame.ant_hat),
                cantilever_endpoints_lps=(_tuple3(request.posterior_prosthesis_end_lps_mm[1]),),
                thresholds=ap_thr_w,
                jaw=request.arch,
                case_tag=request.case_tag,
            )
            cant_r_exact = float(qc_r.max_cantilever_mm)
            cant_l_exact = float(qc_l.max_cantilever_mm)

        summary_vi, warnings_vi = _format_strategy_summary_vi(strat, layout, request.protocol)
        if (
            request.arch == "lower"
            and request.hazard_points_lps_mm is not None
            and request.hazard_radius_mm == 0.0
        ):
            ex_r = float(_ALLONX_BSR_PRESETS["canal_example_radius_mm"])
            warnings_vi = warnings_vi + (
                f"Khoảng cách vùng nguy hiểm hàm dưới chưa trừ bán kính ống thần kinh (hazard_radius_mm=0.0; "
                f"nếu nhập trục giữa, tham khảo bsr_observed={ex_r:.2f} mm).",
            )
        proposals_out.append(
            AllOnXPlanProposal(
                rank=rank_idx,
                strategy=strat,
                score=float(layout.balanced_score),
                strategy_score=float(strat_score),
                arch=request.arch,
                protocol=request.protocol,
                implants=layout.implants_world,
                prosthetic_draw_axis_lps=_tuple3(frame.occ_hat),
                ap_spread_mm=float(layout.ap_spread_mm),
                support_polygon_area_mm2=float(layout.support_polygon_area_mm2),
                cantilever_right_mm=cant_r_exact,
                cantilever_left_mm=cant_l_exact,
                max_cantilever_mm=float(layout.max_cantilever_mm),
                cantilever_ap_ratio=float(layout.cantilever_ap_ratio),
                min_hazard_clearance_mm=layout.min_hazard_clearance_mm,
                min_inter_implant_mm=float(layout.min_inter_implant_mm),
                max_mua_divergence_deg=float(layout.max_mua_divergence_deg),
                max_pairwise_mua_divergence_deg=float(layout.max_pairwise_mua_divergence_deg),
                max_posterior_tilt_deg=float(layout.max_posterior_tilt_deg),
                min_buccolingual_wall_margin_mm=float(layout.min_wall_margin_mm),
                ap_spread_qc_status=layout.ap_qc_status,
                mua_drawpath_qc_status=layout.mua_qc_status,
                multi_implant_qc_passed=True,
                warnings_vi=warnings_vi,
                summary_vi=summary_vi,
            )
        )

    proto_label = "All-on-4" if request.protocol == "all_on_4" else "All-on-6"
    return AllOnXResult(
        status="FEASIBLE",
        arch=request.arch,
        protocol=request.protocol,
        proposals=tuple(proposals_out),
        reason_vi=(
            f"Đã tạo {len(proposals_out)} phương án {proto_label} khả thi đạt kiểm định toán học "
            "(bản nháp AI – cần bác sĩ kiểm tra và phê duyệt)."
        ),
        arch_frame_origin_lps_mm=_tuple3(frame.origin_lps_mm),
        arch_frame_right_lps=_tuple3(frame.right_hat),
        arch_frame_anterior_lps=_tuple3(frame.ant_hat),
        arch_frame_occlusal_lps=_tuple3(frame.occ_hat),
        evaluated_candidates=evaluated_layouts,
        feasible_candidates=verified_count,
    )
