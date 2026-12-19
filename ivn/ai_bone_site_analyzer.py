"""S3-AI-7: AI Edentulous Site Detector, Virtual Tooth Extraction & Misch D1-D4 Bone Profiler.

Pure Python / NumPy / SciPy geometric analysis module in ``CBCT_LPS`` millimeters
(Python 3.9 compatible). All outputs are immutable frozen dataclasses stamped
``draft_ai=True`` and ``clinician_approval_required=True``, with strictly
JSON-serializable ``to_dict()`` payloads free of PHI and local file paths.

Clinical safety invariants:
- Never mutates input volumes, masks, meshes, or arrays.
- Fails closed (``ValueError``) on invalid ISO 3950 FDI numbers, upper/lower arch
  mismatches, non-finite coordinates, degenerate/collinear frames, invalid affines,
  missing labels, or sites without alveolar bone.
- When ``hu_calibrated=False``, NEVER assigns a Misch D1-D4 class from raw CBCT
  grayscale values; sets ``misch_class="UNVERIFIED_NON_CALIBRATED_CBCT"`` with an
  explicit Vietnamese clinical warning.
- Volume indexing follows ImplantVN convention ``volume[k, j, i]`` with 4x4
  ``affine_lps`` mapping voxel index ``[i, j, k, 1]`` -> ``CBCT_LPS`` mm.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from scipy.spatial import cKDTree

from ivn.fdi_assign import _OBSERVED_WIDTHS as _BSR_OBSERVED_SLOT_WIDTHS
from ivn.frames import FrameError, assert_rigid

_PRESET_DIR = Path(__file__).resolve().parents[1] / "config" / "presets"

__all__ = [
    "UPPER_ARCH_FDI",
    "LOWER_ARCH_FDI",
    "SUBCRESTAL_DEPTHS_MM",
    "NON_CALIBRATED_MISCH_CLASS",
    "EdentulousSite",
    "SocketProfile",
    "VirtualExtractionResult",
    "ImmediateSocketEngagement",
    "BoneSiteProfile",
    "load_bone_site_preset_metadata",
    "detect_edentulous_sites",
    "apply_virtual_extraction",
    "estimate_immediate_socket_engagement",
    "analyze_site_bone_profile",
]

# Canonical ISO 3950 FDI right-to-left arch order (matching ivn.fdi_assign).
UPPER_ARCH_FDI: Tuple[int, ...] = (
    18, 17, 16, 15, 14, 13, 12, 11,
    21, 22, 23, 24, 25, 26, 27, 28,
)
LOWER_ARCH_FDI: Tuple[int, ...] = (
    48, 47, 46, 45, 44, 43, 42, 41,
    31, 32, 33, 34, 35, 36, 37, 38,
)
_UPPER_FDI_SET = frozenset(UPPER_ARCH_FDI)
_LOWER_FDI_SET = frozenset(LOWER_ARCH_FDI)

# Single source of truth reused from ivn.fdi_assign (R-11 §3, EXE!14143d420, bsr_observed).
# WARNING (R-11 §3 / unverified_table_jaw): BSR Table A/B jaw selector flag was NOT verified
# statically; mapping A->upper, B->lower is inferred by magnitude only and emits a caveat.
_REF_SLOT_WIDTH_UPPER_MM: Tuple[float, ...] = _BSR_OBSERVED_SLOT_WIDTHS["A"]
_REF_SLOT_WIDTH_LOWER_MM: Tuple[float, ...] = _BSR_OBSERVED_SLOT_WIDTHS["B"]

SUBCRESTAL_DEPTHS_MM: Tuple[float, ...] = (1.0, 3.0, 5.0, 8.0)
NON_CALIBRATED_MISCH_CLASS = "UNVERIFIED_NON_CALIBRATED_CBCT"
INSUFFICIENT_SAMPLES_MISCH_CLASS = "UNVERIFIED_INSUFFICIENT_SAMPLES"

# Clinical & geometric defaults (explicitly surfaced in returned records).
# Note: _DEFAULT_HAZARD_SAFETY_MARGIN_MM = 2.0 aligns with BSR CImplantValidator nerve clearance (R-14 §3.4).
# BSR raw-grey heuristics (500/1200 in R-15 §5.1, 600/1000 in R-32, COIDensity -1000 OOB in R-08 §2)
# are strictly EXCLUDED under F06; _DEFAULT_BONE/CORTICAL_THRESHOLD_HU apply to calibrated CT unless
# overridden, and sinus_bsr_observed.json is honestly labeled preset_source="ivn_synthetic_check"
# because R-08 §1 proved BSR has zero sinus/bone-graft algorithms.
_DEFAULT_HAZARD_SAFETY_MARGIN_MM = 2.0
_DEFAULT_MIN_APICAL_ENGAGEMENT_MM = 3.0
_DEFAULT_MIN_BUCCAL_PLATE_MM = 1.5
_DEFAULT_BONE_THRESHOLD_HU = 150.0
_DEFAULT_CORTICAL_THRESHOLD_HU = 800.0
_MAX_PROBE_STEPS = 4000
_FOV_EPS = 1e-9
_DEGENERATE_TOL = 1e-6


def load_bone_site_preset_metadata(preset_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load canal and sinus preset provenance metadata without mislabeling synthetic sinus checks.

    R-08 §1 confirmed BlueSky Plan has zero maxillary-sinus or bone-graft algorithms, so
    ``sinus_bsr_observed.json`` carries ``preset_source="ivn_synthetic_check"`` (preserved verbatim).
    """
    base = _PRESET_DIR if preset_dir is None else Path(preset_dir)
    try:
        canal = json.loads((base / "canal_bsr_observed.json").read_text(encoding="utf-8"))
        sinus = json.loads((base / "sinus_bsr_observed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Failed to load canal/sinus preset metadata: {exc}") from exc
    if not isinstance(canal, dict) or canal.get("preset_source") != "bsr_observed" or canal.get("requires_doctor_confirmation") is not True:
        raise ValueError("canal_bsr_observed.json: invalid preset provenance")
    if not isinstance(sinus, dict) or sinus.get("preset_source") not in ("ivn_synthetic_check", "bsr_observed") or sinus.get("requires_doctor_confirmation") is not True:
        raise ValueError("sinus_bsr_observed.json: invalid preset provenance")
    return {
        "canal_preset_source": str(canal["preset_source"]),
        "canal_example_radius_mm": float(canal["radius_mm"]),
        "sinus_preset_source": str(sinus["preset_source"]),
        "sinus_air_threshold": float(sinus["air_threshold"]),
        "sinus_bone_threshold": float(sinus["bone_threshold"]),
        "sinus_error_budget_mm": float(sinus["error_budget_mm"]),
        "requires_doctor_confirmation": True,
        "bsr_missing_tooth_table_jaw_verified": False,
    }

_SUSPICIOUS_PATH_RE = re.compile(
    r"(?:[/](?:Users|home|Volumes|var|tmp|private|mnt|media|opt|root)[/]"
    r"|(?<![A-Za-z])[A-Za-z]:[/\\]"
    r"|\\\\[A-Za-z0-9._-]+\\"
    r"|file:[/]{2,})",
    re.IGNORECASE,
)


# =============================================================================
# Validation & Serialization Helpers (Fail Closed)
# =============================================================================


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _strict_bool(value: Any, name: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name}: expected exact bool")
    return value


def _strict_float(
    value: Any,
    name: str,
    *,
    allow_negative: bool = True,
    allow_zero: bool = True,
) -> float:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError(f"{name}: expected finite real number (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == np.dtype(bool) or value.dtype.kind not in "iuf":
            raise ValueError(f"{name}: expected scalar finite real number")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name}: expected finite real number (not bool)")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name}: expected real scalar")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: cannot convert to float64") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name}: value must be finite")
    if not allow_negative and (out < 0.0 or (out == 0.0 and not allow_zero)):
        raise ValueError(f"{name}: value out of valid domain")
    return _clean_zero(out)


def _strict_int(value: Any, name: str, *, min_value: Optional[int] = None) -> int:
    if isinstance(value, (bool, np.bool_)) or value is None:
        raise ValueError(f"{name}: expected integer (not bool)")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype == np.dtype(bool) or value.dtype.kind not in "iu":
            raise ValueError(f"{name}: expected scalar integer")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name}: expected integer (not bool)")
    if not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name}: expected integer")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name}: integer must be >= {min_value}")
    return out


def _strict_arch(arch: Any) -> str:
    if type(arch) is not str or arch not in ("upper", "lower"):
        raise ValueError("arch must be exact str 'upper' or 'lower'")
    return arch


def _strict_fdi(code: Any, arch: str, name: str) -> int:
    fdi = _strict_int(code, name)
    allowed = _UPPER_FDI_SET if arch == "upper" else _LOWER_FDI_SET
    if fdi not in allowed:
        raise ValueError(f"{name}: invalid ISO 3950 FDI number for arch={arch!r}")
    return fdi


def _reject_nested_bool(value: Any, name: str, *, _depth: int = 0) -> None:
    if _depth > 16:
        raise ValueError(f"{name}: nesting depth exceeded")
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name}: bool values are not allowed")
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or value.dtype.kind == "b":
            raise ValueError(f"{name}: bool arrays are not allowed")
        if value.dtype == object:
            for item in value.ravel():
                _reject_nested_bool(item, name, _depth=_depth + 1)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_nested_bool(item, name, _depth=_depth + 1)


def _strict_vec3(value: Any, name: str) -> np.ndarray:
    if value is None or isinstance(value, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise ValueError(f"{name}: expected 3D finite real vector")
    _reject_nested_bool(value, name)
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: cannot convert to 3D numeric array") from exc
    if raw.dtype == np.dtype(bool) or raw.dtype.kind not in "iuf" or raw.shape != (3,):
        raise ValueError(f"{name}: expected shape (3,) finite real vector (not bool)")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: float64 conversion failed") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: coordinates must be finite")
    arr[arr == 0.0] = 0.0
    return arr


def _strict_points_nx3(value: Any, name: str, *, min_points: int = 0) -> np.ndarray:
    if value is None or isinstance(value, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise ValueError(f"{name}: expected (N, 3) finite real point array")
    _reject_nested_bool(value, name)
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: cannot convert to (N, 3) numeric array") from exc
    if raw.dtype == np.dtype(bool) or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name}: must have real numeric dtype (not bool)")
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"{name}: expected shape (N, 3)")
    if raw.shape[0] < min_points:
        raise ValueError(f"{name}: expected at least {min_points} points")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: float64 conversion failed") from exc
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: coordinates must be finite")
    arr[arr == 0.0] = 0.0
    return arr


def _normalize3(vec: np.ndarray, name: str) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"{name}: vector norm is zero or non-finite")
    unit = vec / norm
    if not np.all(np.isfinite(unit)):
        raise ValueError(f"{name}: normalized vector is non-finite")
    unit[unit == 0.0] = 0.0
    return unit


def _to_vec3_tuple(vec: np.ndarray) -> Tuple[float, float, float]:
    return (
        _clean_zero(float(vec[0])),
        _clean_zero(float(vec[1])),
        _clean_zero(float(vec[2])),
    )


def _validate_spacing(spacing: Any, name: str = "voxel_spacing_mm") -> Tuple[float, float, float]:
    vec = _strict_vec3(spacing, name)
    for idx in range(3):
        if vec[idx] <= 0.0:
            raise ValueError(f"{name}[{idx}]: spacing must be > 0")
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _validate_voxel_affine(affine: Any, name: str = "affine_lps") -> Tuple[np.ndarray, np.ndarray]:
    """Validate 4x4 right-handed voxel-to-LPS affine and return ``(affine_copy, spacing_ijk)``."""
    if affine is None or isinstance(affine, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise ValueError(f"{name}: expected 4x4 finite numeric matrix")
    _reject_nested_bool(affine, name)
    try:
        raw = np.asarray(affine)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: invalid matrix input") from exc
    if raw.dtype == np.dtype(bool) or raw.dtype.kind not in "iuf" or raw.shape != (4, 4):
        raise ValueError(f"{name}: expected shape (4, 4) numeric matrix (not bool)")
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name}: float64 conversion failed") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: affine contains NaN/Inf")
    if not np.allclose(arr[3], (0.0, 0.0, 0.0, 1.0), atol=1e-6, rtol=0.0):
        raise ValueError(f"{name}: bottom row must be [0, 0, 0, 1]")
    spacing = np.linalg.norm(arr[:3, :3], axis=0)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 1e-6):
        raise ValueError(f"{name}: voxel spacing norms must be finite and > 1e-6 mm")
    ori = arr.copy()
    ori[:3, :3] = ori[:3, :3] / spacing
    ori[3] = (0.0, 0.0, 0.0, 1.0)
    try:
        assert_rigid(ori, tol=1e-3, name=name)
    except FrameError as exc:
        raise ValueError(f"{name}: orientation must be right-handed orthonormal SE(3)") from exc
    arr[3] = (0.0, 0.0, 0.0, 1.0)
    return arr, spacing


def _validate_volume_3d(volume: Any, name: str, *, allow_bool: bool = False, require_int: bool = False) -> np.ndarray:
    if not isinstance(volume, np.ndarray):
        raise ValueError(f"{name}: expected numpy.ndarray")
    if volume.ndim != 3 or volume.size == 0 or any(dim <= 0 for dim in volume.shape):
        raise ValueError(f"{name}: expected non-empty 3D array [k, j, i]")
    if allow_bool:
        if volume.dtype != np.dtype(bool):
            raise ValueError(f"{name}: expected dtype bool")
    elif require_int:
        if volume.dtype == np.dtype(bool) or volume.dtype.kind not in "iu":
            raise ValueError(f"{name}: expected integer dtype (not bool)")
    else:
        if volume.dtype == np.dtype(bool) or volume.dtype.kind not in "iuf":
            raise ValueError(f"{name}: expected real numeric dtype (not bool)")
    return volume


def _verify_json_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure strict JSON serializability (no NaN/Inf) and zero local filesystem paths."""

    def _scan_strings(obj: Any) -> None:
        if isinstance(obj, str):
            if _SUSPICIOUS_PATH_RE.search(obj):
                raise ValueError("Serialized payload contains disallowed local path fragment")
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _scan_strings(k)
                _scan_strings(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _scan_strings(item)

    _scan_strings(payload)
    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Serialized payload is not strictly JSON-serializable") from exc
    return payload


def _build_orthonormal_basis(
    arch_tangent_lps: Any,
    buccal_normal_lps: Any,
    occlusal_normal_lps: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormalize ``(t_hat, b_hat, o_hat)``; fail closed on zero or near-collinear inputs."""
    o_raw = _strict_vec3(occlusal_normal_lps, "occlusal_normal_lps")
    b_raw = _strict_vec3(buccal_normal_lps, "buccal_normal_lps")
    t_raw = _strict_vec3(arch_tangent_lps, "arch_tangent_lps")

    o_hat = _normalize3(o_raw, "occlusal_normal_lps")
    b_unit = _normalize3(b_raw, "buccal_normal_lps")
    t_unit = _normalize3(t_raw, "arch_tangent_lps")

    b_perp = b_unit - float(np.dot(b_unit, o_hat)) * o_hat
    b_norm = float(np.linalg.norm(b_perp))
    if not math.isfinite(b_norm) or b_norm < 0.5:
        raise ValueError("buccal_normal_lps is degenerate or nearly collinear with occlusal_normal_lps")
    b_hat = b_perp / b_norm

    t_perp = t_unit - float(np.dot(t_unit, o_hat)) * o_hat - float(np.dot(t_unit, b_hat)) * b_hat
    t_norm = float(np.linalg.norm(t_perp))
    if not math.isfinite(t_norm) or t_norm < 0.5:
        raise ValueError("arch_tangent_lps is degenerate or nearly collinear with occlusal/buccal plane")
    t_hat = t_perp / t_norm
    return t_hat, b_hat, o_hat


def _lps_to_ijk(affine_lps: np.ndarray, points_lps: np.ndarray) -> np.ndarray:
    flat = np.asarray(points_lps, dtype=np.float64).reshape(-1, 3)
    ijk = np.linalg.solve(affine_lps[:3, :3], (flat - affine_lps[:3, 3]).T).T
    if not np.all(np.isfinite(ijk)):
        raise ValueError("Failed to map LPS points to finite voxel indices")
    return ijk


def _trilinear_sample_with_oob(
    volume_kji: np.ndarray,
    affine_lps: np.ndarray,
    points_lps: np.ndarray,
    *,
    is_bool_mask: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Trilinearly sample ``volume_kji[k, j, i]`` at ``points_lps`` returning ``(values, in_bounds)``.

    Out-of-bounds points receive ``np.nan`` and ``in_bounds=False``.
    Any non-finite voxel corner referenced inside the FOV raises ``ValueError``.
    """
    pts = np.asarray(points_lps, dtype=np.float64)
    orig_shape = pts.shape[:-1]
    flat = pts.reshape(-1, 3)
    n_pts = flat.shape[0]
    if n_pts == 0:
        return np.empty(orig_shape, dtype=np.float64), np.empty(orig_shape, dtype=bool)

    ijk = _lps_to_ijk(affine_lps, flat)
    nk, nj, ni = volume_kji.shape
    hi = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    in_bounds = np.all((ijk >= -_FOV_EPS) & (ijk <= hi + _FOV_EPS), axis=1)

    values = np.full(n_pts, np.nan, dtype=np.float64)
    if np.any(in_bounds):
        ijk_in = np.clip(ijk[in_bounds], 0.0, hi)
        ic, jc, kc = ijk_in[:, 0], ijk_in[:, 1], ijk_in[:, 2]
        i0 = np.floor(ic).astype(np.intp)
        j0 = np.floor(jc).astype(np.intp)
        k0 = np.floor(kc).astype(np.intp)
        i1 = np.minimum(i0 + 1, ni - 1)
        j1 = np.minimum(j0 + 1, nj - 1)
        k1 = np.minimum(k0 + 1, nk - 1)
        di = ic - i0
        dj = jc - j0
        dk = kc - k0
        omi = 1.0 - di
        omj = 1.0 - dj
        omk = 1.0 - dk

        src = volume_kji
        if is_bool_mask:
            c000 = src[k0, j0, i0].astype(np.float64)
            c001 = src[k0, j0, i1].astype(np.float64)
            c010 = src[k0, j1, i0].astype(np.float64)
            c011 = src[k0, j1, i1].astype(np.float64)
            c100 = src[k1, j0, i0].astype(np.float64)
            c101 = src[k1, j0, i1].astype(np.float64)
            c110 = src[k1, j1, i0].astype(np.float64)
            c111 = src[k1, j1, i1].astype(np.float64)
        else:
            c000 = src[k0, j0, i0].astype(np.float64, copy=False)
            c001 = src[k0, j0, i1].astype(np.float64, copy=False)
            c010 = src[k0, j1, i0].astype(np.float64, copy=False)
            c011 = src[k0, j1, i1].astype(np.float64, copy=False)
            c100 = src[k1, j0, i0].astype(np.float64, copy=False)
            c101 = src[k1, j0, i1].astype(np.float64, copy=False)
            c110 = src[k1, j1, i0].astype(np.float64, copy=False)
            c111 = src[k1, j1, i1].astype(np.float64, copy=False)
            for corner in (c000, c001, c010, c011, c100, c101, c110, c111):
                if not np.all(np.isfinite(corner)):
                    raise ValueError("Sampled volume contains NaN/Inf values inside site ROI")

        c00 = c000 * omi + c001 * di
        c01 = c010 * omi + c011 * di
        c10 = c100 * omi + c101 * di
        c11 = c110 * omi + c111 * di
        c0 = c00 * omj + c01 * dj
        c1 = c10 * omj + c11 * dj
        vals_in = c0 * omk + c1 * dk
        if not np.all(np.isfinite(vals_in)):
            raise ValueError("Trilinear interpolation produced non-finite value")
        values[in_bounds] = vals_in

    return values.reshape(orig_shape), in_bounds.reshape(orig_shape)


def _linear_crossing_pos(s0: float, v0: float, s1: float, v1: float, thresh: float) -> float:
    denom = v1 - v0
    if abs(denom) <= 1e-15:
        return s0
    frac = max(0.0, min(1.0, (thresh - v0) / denom))
    return s0 + frac * (s1 - s0)


def _effective_step_mm(requested_step: float, spacing: np.ndarray, max_dist_mm: float) -> float:
    min_sp = float(np.min(spacing))
    step = min(requested_step, max(0.05, 0.5 * min_sp))
    min_allowed_step = max_dist_mm / float(_MAX_PROBE_STEPS)
    if step < min_allowed_step:
        step = min_allowed_step
    return step


# =============================================================================
# Public Frozen Data Models
# =============================================================================


@dataclass(frozen=True)
class EdentulousSite:
    """Detected edentulous implant site in ``CBCT_LPS`` mm (``draft_ai``)."""

    site_id: str
    arch: str
    missing_fdi: Tuple[int, ...]
    site_kind: str
    center_lps_mm: Tuple[float, float, float]
    arch_tangent_lps: Tuple[float, float, float]
    buccal_normal_lps: Tuple[float, float, float]
    occlusal_normal_lps: Tuple[float, float, float]
    mesial_distal_span_mm: float
    mesial_fdi: Optional[int]
    distal_fdi: Optional[int]
    confidence_0_1: float
    warnings_vi: Tuple[str, ...]
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "site_id": self.site_id,
            "arch": self.arch,
            "missing_fdi": list(self.missing_fdi),
            "site_kind": self.site_kind,
            "center_lps_mm": list(self.center_lps_mm),
            "arch_tangent_lps": list(self.arch_tangent_lps),
            "buccal_normal_lps": list(self.buccal_normal_lps),
            "occlusal_normal_lps": list(self.occlusal_normal_lps),
            "mesial_distal_span_mm": float(self.mesial_distal_span_mm),
            "mesial_fdi": self.mesial_fdi,
            "distal_fdi": self.distal_fdi,
            "confidence_0_1": float(self.confidence_0_1),
            "warnings_vi": list(self.warnings_vi),
            "frame": "CBCT_LPS",
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        return _verify_json_payload(payload)


@dataclass(frozen=True)
class SocketProfile:
    """Geometric profile of one virtually extracted tooth socket in ``CBCT_LPS`` mm."""

    label_id: int
    socket_centroid_lps_mm: Tuple[float, float, float]
    socket_axis_lps: Tuple[float, float, float]
    socket_depth_mm: float
    crestal_width_mm: float
    apical_tip_lps_mm: Tuple[float, float, float]
    volume_mm3: float

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "label_id": int(self.label_id),
            "socket_centroid_lps_mm": list(self.socket_centroid_lps_mm),
            "socket_axis_lps": list(self.socket_axis_lps),
            "socket_depth_mm": float(self.socket_depth_mm),
            "crestal_width_mm": float(self.crestal_width_mm),
            "apical_tip_lps_mm": list(self.apical_tip_lps_mm),
            "volume_mm3": float(self.volume_mm3),
            "frame": "CBCT_LPS",
        }
        return _verify_json_payload(payload)


@dataclass(frozen=True)
class VirtualExtractionResult:
    """Non-destructive result of virtual tooth extraction (inputs never mutated)."""

    cleaned_labels: np.ndarray
    extracted_mask: np.ndarray
    extracted_label_ids: Tuple[int, ...]
    socket_profiles: Tuple[SocketProfile, ...]
    cleaned_ios_vertices_mm: Optional[np.ndarray] = None
    cleaned_ios_faces: Optional[np.ndarray] = None
    removed_ios_face_count: int = 0
    removed_ios_vertex_count: int = 0
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "volume_shape_kji": [int(x) for x in self.cleaned_labels.shape],
            "extracted_label_ids": list(self.extracted_label_ids),
            "extracted_voxel_count": int(np.count_nonzero(self.extracted_mask)),
            "socket_profiles": [sp.to_dict() for sp in self.socket_profiles],
            "has_cleaned_ios": self.cleaned_ios_vertices_mm is not None,
            "cleaned_ios_vertex_count": (
                int(self.cleaned_ios_vertices_mm.shape[0])
                if self.cleaned_ios_vertices_mm is not None
                else None
            ),
            "cleaned_ios_face_count": (
                int(self.cleaned_ios_faces.shape[0])
                if self.cleaned_ios_faces is not None
                else None
            ),
            "removed_ios_face_count": int(self.removed_ios_face_count),
            "removed_ios_vertex_count": int(self.removed_ios_vertex_count),
            "frame": "CBCT_LPS",
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        return _verify_json_payload(payload)


@dataclass(frozen=True)
class ImmediateSocketEngagement:
    """Immediate-implant socket bone engagement and risk assessment in ``CBCT_LPS`` mm."""

    label_id: int
    apical_engagement_bone_mm: float
    buccal_plate_thickness_mm: float
    min_hazard_distance_mm: Optional[float]
    hazard_safety_margin_mm: float
    insufficient_apical_engagement: bool
    thin_buccal_plate: bool
    immediate_implant_risk: bool
    fov_truncated: bool
    buccal_direction_estimated: bool
    warnings_vi: Tuple[str, ...]
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "label_id": int(self.label_id),
            "apical_engagement_bone_mm": float(self.apical_engagement_bone_mm),
            "buccal_plate_thickness_mm": float(self.buccal_plate_thickness_mm),
            "min_hazard_distance_mm": (
                None if self.min_hazard_distance_mm is None else float(self.min_hazard_distance_mm)
            ),
            "hazard_safety_margin_mm": float(self.hazard_safety_margin_mm),
            "insufficient_apical_engagement": bool(self.insufficient_apical_engagement),
            "thin_buccal_plate": bool(self.thin_buccal_plate),
            "immediate_implant_risk": bool(self.immediate_implant_risk),
            "fov_truncated": bool(self.fov_truncated),
            "buccal_direction_estimated": bool(self.buccal_direction_estimated),
            "warnings_vi": list(self.warnings_vi),
            "frame": "CBCT_LPS",
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        return _verify_json_payload(payload)


@dataclass(frozen=True)
class BoneSiteProfile:
    """Crestal morphology, cortical thickness, trabecular HU stats & Misch class."""

    site_center_lps_mm: Tuple[float, float, float]
    crest_lps_mm: Tuple[float, float, float]
    arch_tangent_lps: Tuple[float, float, float]
    buccal_normal_lps: Tuple[float, float, float]
    occlusal_normal_lps: Tuple[float, float, float]
    ridge_widths_mm: Dict[str, Optional[float]]
    total_bone_height_mm: float
    available_bone_height_mm: float
    hazard_limited: bool
    hazard_safety_margin_mm: float
    min_hazard_distance_mm: Optional[float]
    buccal_cortical_thickness_mm: Optional[float]
    lingual_cortical_thickness_mm: Optional[float]
    buccal_cortical_by_depth_mm: Dict[str, Optional[float]]
    lingual_cortical_by_depth_mm: Dict[str, Optional[float]]
    trabecular_hu_mean: Optional[float]
    trabecular_hu_median: Optional[float]
    trabecular_hu_p10: Optional[float]
    trabecular_hu_p90: Optional[float]
    trabecular_sample_count: int
    cortical_threshold_hu: float
    hu_calibrated: bool
    misch_class: str
    fov_truncated: bool
    warnings_vi: Tuple[str, ...]
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "site_center_lps_mm": list(self.site_center_lps_mm),
            "crest_lps_mm": list(self.crest_lps_mm),
            "arch_tangent_lps": list(self.arch_tangent_lps),
            "buccal_normal_lps": list(self.buccal_normal_lps),
            "occlusal_normal_lps": list(self.occlusal_normal_lps),
            "ridge_widths_mm": dict(self.ridge_widths_mm),
            "total_bone_height_mm": float(self.total_bone_height_mm),
            "available_bone_height_mm": float(self.available_bone_height_mm),
            "hazard_limited": bool(self.hazard_limited),
            "hazard_safety_margin_mm": float(self.hazard_safety_margin_mm),
            "min_hazard_distance_mm": (
                None if self.min_hazard_distance_mm is None else float(self.min_hazard_distance_mm)
            ),
            "buccal_cortical_thickness_mm": (
                None if self.buccal_cortical_thickness_mm is None else float(self.buccal_cortical_thickness_mm)
            ),
            "lingual_cortical_thickness_mm": (
                None if self.lingual_cortical_thickness_mm is None else float(self.lingual_cortical_thickness_mm)
            ),
            "buccal_cortical_by_depth_mm": dict(self.buccal_cortical_by_depth_mm),
            "lingual_cortical_by_depth_mm": dict(self.lingual_cortical_by_depth_mm),
            "trabecular_hu_mean": (
                None if self.trabecular_hu_mean is None else float(self.trabecular_hu_mean)
            ),
            "trabecular_hu_median": (
                None if self.trabecular_hu_median is None else float(self.trabecular_hu_median)
            ),
            "trabecular_hu_p10": (
                None if self.trabecular_hu_p10 is None else float(self.trabecular_hu_p10)
            ),
            "trabecular_hu_p90": (
                None if self.trabecular_hu_p90 is None else float(self.trabecular_hu_p90)
            ),
            "trabecular_sample_count": int(self.trabecular_sample_count),
            "cortical_threshold_hu": float(self.cortical_threshold_hu),
            "hu_calibrated": bool(self.hu_calibrated),
            "misch_class": self.misch_class,
            "fov_truncated": bool(self.fov_truncated),
            "warnings_vi": list(self.warnings_vi),
            "frame": "CBCT_LPS",
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        return _verify_json_payload(payload)


# =============================================================================
# Capability 1: Automated Edentulous Site Detection (SE(3)-Invariant)
# =============================================================================


def _fit_arch_spline_and_superior_normal(
    curve_pts: np.ndarray,
    label: str,
) -> Tuple[CubicSpline, float, np.ndarray]:
    """Fit SE(3)-equivariant natural cubic spline and right-to-left superior plane normal.

    For a horseshoe arch (or convex sub-arc) ordered right-to-left in ``CBCT_LPS``
    (``18->11->21->28`` or ``48->41->31->38``), the centroid-referenced Newell
    area vector ``sum((p_i - c) x (p_{i+1} - c))`` transforms covariantly under
    ``SO(3)`` and points strictly toward anatomical superior (``+Z`` in canonical LPS).
    """
    if curve_pts.shape[0] < 3:
        raise ValueError(f"{label}: need at least 3 non-collinear points to define an arch frame")

    # Reject exact/near-duplicate points anywhere in the polyline.
    dists_mat = np.linalg.norm(curve_pts[:, None, :] - curve_pts[None, :, :], axis=2)
    tri_idx = np.triu_indices(curve_pts.shape[0], k=1)
    if np.any(dists_mat[tri_idx] <= _DEGENERATE_TOL):
        raise ValueError(f"{label}: duplicate or coincident points detected")

    seg_lens = np.linalg.norm(np.diff(curve_pts, axis=0), axis=1)
    if np.any(seg_lens <= _DEGENERATE_TOL):
        raise ValueError(f"{label}: zero-length arch curve segment")
    s_knots = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(s_knots[-1])
    if not math.isfinite(total_len) or total_len <= _DEGENERATE_TOL:
        raise ValueError(f"{label}: degenerate zero-length arch curve")

    centroid = np.mean(curve_pts, axis=0)
    centered = curve_pts - centroid
    _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
    if singular_vals[0] <= _DEGENERATE_TOL or singular_vals[1] <= 1e-5 * max(1.0, float(singular_vals[0])):
        raise ValueError(f"{label}: degenerate collinear arch points (cannot determine plane normal)")

    rel = centered
    area_vec = np.sum(np.cross(rel[:-1], rel[1:]), axis=0)
    area_norm = float(np.linalg.norm(area_vec))
    area_scale = max(1.0, float(singular_vals[0] * singular_vals[1]))
    if not math.isfinite(area_norm) or area_norm <= 1e-6 * area_scale:
        raise ValueError(f"{label}: degenerate arch curve with zero signed curvature area")

    normal = vt[2].copy()
    if float(np.dot(normal, area_vec)) < 0.0:
        normal = -normal
    superior_hat = _normalize3(normal, f"{label}.superior_normal")

    spline = CubicSpline(s_knots, curve_pts, axis=0, bc_type="natural")
    return spline, total_len, superior_hat


def _eval_arch_frame(
    spline: CubicSpline,
    total_len: float,
    s_val: float,
    superior_hat: np.ndarray,
    arch: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate ``(center, t_hat, b_hat, o_hat)`` along the smooth arch spline."""
    s_clamped = max(0.0, min(total_len, float(s_val)))
    center = np.asarray(spline(s_clamped), dtype=np.float64)
    t_raw = np.asarray(spline(s_clamped, 1), dtype=np.float64)
    t_proj = t_raw - float(np.dot(t_raw, superior_hat)) * superior_hat
    t_norm = float(np.linalg.norm(t_proj))
    if not math.isfinite(t_norm) or t_norm <= 1e-9:
        t_hat = _normalize3(t_raw, "arch_tangent_lps")
    else:
        t_hat = t_proj / t_norm
    b_hat = _normalize3(np.cross(t_hat, superior_hat), "buccal_normal_lps")
    o_hat = superior_hat.copy() if arch == "lower" else -superior_hat.copy()
    return center, t_hat, b_hat, o_hat


def _project_point_to_spline(
    spline: CubicSpline,
    total_len: float,
    point_lps: np.ndarray,
) -> Tuple[float, float]:
    """Return ``(closest_s_mm, perp_distance_mm)`` via dense grid + Brent refinement."""
    n_samples = min(2048, max(256, int(math.ceil(total_len / 0.25)) + 1))
    s_grid = np.linspace(0.0, total_len, n_samples, dtype=np.float64)
    pts_grid = np.asarray(spline(s_grid), dtype=np.float64)
    dists_sq = np.sum((pts_grid - point_lps[None, :]) ** 2, axis=1)
    best_idx = int(np.argmin(dists_sq))
    s_lo = float(s_grid[max(0, best_idx - 2)])
    s_hi = float(s_grid[min(n_samples - 1, best_idx + 2)])

    def _obj(s: float) -> float:
        diff = np.asarray(spline(s), dtype=np.float64) - point_lps
        return float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])

    res = minimize_scalar(_obj, bounds=(s_lo, s_hi), method="bounded", options={"xatol": 1e-10})
    s_opt = float(res.x)
    d_opt = math.sqrt(max(0.0, float(res.fun)))
    # Check exact endpoints explicitly for distal boundary teeth.
    for s_end in (0.0, total_len):
        d_end = float(np.linalg.norm(np.asarray(spline(s_end), dtype=np.float64) - point_lps))
        if d_end < d_opt:
            s_opt = s_end
            d_opt = d_end
    return s_opt, d_opt


def _estimate_distal_missing_slots(
    candidate_fdis_from_adjacent: Sequence[int],
    free_len_mm: float,
    min_gap_mm: float,
    arch: str,
) -> Tuple[int, ...]:
    """Assign distal free-end missing FDI codes from available ridge length."""
    widths = _REF_SLOT_WIDTH_UPPER_MM if arch == "upper" else _REF_SLOT_WIDTH_LOWER_MM
    selected: List[int] = []
    remaining = free_len_mm
    for idx, fdi in enumerate(candidate_fdis_from_adjacent):
        slot = fdi % 10
        slot_w = widths[slot - 1]
        if idx == 0 or remaining >= min_gap_mm:
            selected.append(fdi)
            remaining -= slot_w
        else:
            break
    arch_order = UPPER_ARCH_FDI if arch == "upper" else LOWER_ARCH_FDI
    selected_set = set(selected)
    return tuple(f for f in arch_order if f in selected_set)


def _tooth_half_width_mm(
    info: Mapping[str, Any],
    arch_tangent_lps: np.ndarray,
) -> Tuple[float, bool]:
    """Return ``(half_width_mm, has_explicit_width)`` along ``arch_tangent_lps``.

    Prefers scalar ``mesial_distal_mm`` (strictly SE(3)-invariant). Falls back to
    ``bounds_lps_mm`` extent projected onto ``arch_tangent_lps`` when provided.
    """
    md_val = info.get("mesial_distal_mm")
    if md_val is not None:
        return 0.5 * _strict_float(md_val, "mesial_distal_mm", allow_negative=False, allow_zero=False), True
    bounds_val = info.get("bounds_lps_mm")
    if bounds_val is not None:
        if isinstance(bounds_val, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
            raise ValueError("bounds_lps_mm: expected shape (2, 3) finite real min/max corners")
        _reject_nested_bool(bounds_val, "bounds_lps_mm")
        try:
            raw_b = np.asarray(bounds_val)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("bounds_lps_mm: invalid bounds array") from exc
        if raw_b.dtype == np.dtype(bool) or raw_b.dtype.kind not in "iuf" or raw_b.shape != (2, 3):
            raise ValueError("bounds_lps_mm: expected shape (2, 3) finite real min/max corners")
        try:
            b = np.array(raw_b, dtype=np.float64, copy=True)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("bounds_lps_mm: float64 conversion failed") from exc
        if not np.all(np.isfinite(b)) or np.any(b[1] < b[0]):
            raise ValueError("bounds_lps_mm: min corner must be <= max corner and finite")
        ext = b[1] - b[0]
        proj = float(np.dot(ext, np.abs(arch_tangent_lps)))
        return 0.5 * max(0.0, proj), True
    return 0.0, False


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def detect_edentulous_sites(
    present_teeth: Mapping[int, Mapping[str, Any]],
    arch: str,
    arch_curve_lps_mm: Optional[np.ndarray] = None,
    min_gap_mm: float = 4.5,
) -> Tuple[EdentulousSite, ...]:
    """Detect bounded, distal-extension (free-end), and full-arch edentulous sites.

    Strictly ``SE(3)``-invariant: applying any rigid transform ``(R, t)`` with
    ``R in SO(3)`` transforms ``center_lps_mm``, ``arch_tangent_lps``,
    ``buccal_normal_lps``, and ``occlusal_normal_lps`` identically while leaving
    FDI assignments, site kinds, and spans unchanged.

    Parameters
    ----------
    present_teeth:
        Mapping ``fdi_int -> {"centroid_lps_mm": (x,y,z), ...}`` with optional
        ``bounds_lps_mm``, ``mesial_distal_mm``, and ``buccal_lingual_mm``.
    arch:
        ``"upper"`` or ``"lower"``.
    arch_curve_lps_mm:
        Optional ``(N, 3)`` arch curve points ordered right-to-left
        (``18->28`` upper, ``48->38`` lower). Required for full-arch edentulous
        detection and distal free-end saddle detection.
    min_gap_mm:
        Minimum edentulous span (mm) required to emit a site.
    """
    arch_norm = _strict_arch(arch)
    min_gap = _strict_float(min_gap_mm, "min_gap_mm", allow_negative=False, allow_zero=False)
    if not isinstance(present_teeth, Mapping):
        raise ValueError("present_teeth must be a mapping from FDI int to tooth metadata")

    arch_order = UPPER_ARCH_FDI if arch_norm == "upper" else LOWER_ARCH_FDI
    order_rank = {code: idx for idx, code in enumerate(arch_order)}

    parsed_teeth: Dict[int, Dict[str, Any]] = {}
    for raw_fdi, info in present_teeth.items():
        fdi = _strict_fdi(raw_fdi, arch_norm, f"present_teeth[{raw_fdi!r}]")
        if fdi in parsed_teeth:
            raise ValueError(f"Duplicate FDI key {fdi} in present_teeth")
        if not isinstance(info, Mapping):
            raise ValueError(f"present_teeth[{fdi}] must be a mapping containing 'centroid_lps_mm'")
        if "centroid_lps_mm" not in info:
            raise ValueError(f"present_teeth[{fdi}] missing required 'centroid_lps_mm'")
        centroid = _strict_vec3(info["centroid_lps_mm"], f"present_teeth[{fdi}].centroid_lps_mm")
        # Validate optional scalars early so invalid entries always fail closed.
        if info.get("mesial_distal_mm") is not None:
            _strict_float(info["mesial_distal_mm"], f"present_teeth[{fdi}].mesial_distal_mm", allow_negative=False, allow_zero=False)
        if info.get("buccal_lingual_mm") is not None:
            _strict_float(info["buccal_lingual_mm"], f"present_teeth[{fdi}].buccal_lingual_mm", allow_negative=False, allow_zero=False)
        if info.get("bounds_lps_mm") is not None:
            b_val = info["bounds_lps_mm"]
            b_name = f"present_teeth[{fdi}].bounds_lps_mm"
            if isinstance(b_val, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
                raise ValueError(f"{b_name}: expected shape (2, 3) finite numeric array")
            _reject_nested_bool(b_val, b_name)
            try:
                raw_b = np.asarray(b_val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{b_name}: invalid bounds array") from exc
            if raw_b.dtype == np.dtype(bool) or raw_b.dtype.kind not in "iuf" or raw_b.shape != (2, 3):
                raise ValueError(f"{b_name}: expected shape (2, 3) finite numeric array")
            try:
                b_arr = np.array(raw_b, dtype=np.float64, copy=True)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{b_name}: float64 conversion failed") from exc
            if not np.all(np.isfinite(b_arr)) or np.any(b_arr[1] < b_arr[0]):
                raise ValueError(f"{b_name}: invalid min/max bounds")
        parsed_teeth[fdi] = {"centroid": centroid, "raw": info}

    # Check pairwise duplicate tooth centroids.
    present_ordered = [code for code in arch_order if code in parsed_teeth]
    if len(present_ordered) >= 2:
        pts_check = np.vstack([parsed_teeth[f]["centroid"] for f in present_ordered])
        dmat = np.linalg.norm(pts_check[:, None, :] - pts_check[None, :, :], axis=2)
        tri = np.triu_indices(len(present_ordered), k=1)
        if np.any(dmat[tri] <= _DEGENERATE_TOL):
            raise ValueError("Duplicate or coincident tooth centroids detected in present_teeth")

    has_explicit_curve = arch_curve_lps_mm is not None
    if has_explicit_curve:
        curve_pts = _strict_points_nx3(arch_curve_lps_mm, "arch_curve_lps_mm", min_points=3)
        spline, total_len, superior_hat = _fit_arch_spline_and_superior_normal(curve_pts, "arch_curve_lps_mm")
    else:
        if len(present_ordered) == 0:
            raise ValueError("Full-arch edentulous detection requires a valid non-collinear arch_curve_lps_mm")
        if len(present_ordered) < 3:
            raise ValueError(
                "Cannot fit an SE(3)-invariant arch frame from fewer than 3 present teeth without arch_curve_lps_mm"
            )
        curve_pts = np.vstack([parsed_teeth[f]["centroid"] for f in present_ordered])
        spline, total_len, superior_hat = _fit_arch_spline_and_superior_normal(curve_pts, "present_teeth")

    # Case 1: Fully edentulous arch (0 present teeth with valid arch curve).
    if not present_ordered:
        if total_len < min_gap:
            raise ValueError("arch_curve_lps_mm total length is shorter than min_gap_mm for full-arch detection")
        center, t_hat, b_hat, o_hat = _eval_arch_frame(spline, total_len, 0.5 * total_len, superior_hat, arch_norm)
        warnings_vi = (
            "Cung hàm mất răng toàn bộ: cần bác sĩ xác nhận vị trí trụ, khoảng phục hình và đường giữa.",
            "Danh sách missing_fdi bao gồm cả răng khôn (răng số 8), thường không cần phục hình.",
        )
        return (
            EdentulousSite(
                site_id=f"{arch_norm}_full_arch",
                arch=arch_norm,
                missing_fdi=arch_order,
                site_kind="full_arch",
                center_lps_mm=_to_vec3_tuple(center),
                arch_tangent_lps=_to_vec3_tuple(t_hat),
                buccal_normal_lps=_to_vec3_tuple(b_hat),
                occlusal_normal_lps=_to_vec3_tuple(o_hat),
                mesial_distal_span_mm=float(total_len),
                mesial_fdi=None,
                distal_fdi=None,
                confidence_0_1=0.70,
                warnings_vi=warnings_vi,
            ),
        )

    # Project present teeth onto the fitted smooth arch curve.
    tooth_s: Dict[int, float] = {}
    tooth_off_mm: Dict[int, float] = {}
    tooth_hw: Dict[int, float] = {}
    tooth_has_w: Dict[int, bool] = {}
    for fdi in present_ordered:
        c_pt = parsed_teeth[fdi]["centroid"]
        s_i, off_i = _project_point_to_spline(spline, total_len, c_pt)
        tooth_s[fdi] = s_i
        tooth_off_mm[fdi] = off_i
        _, t_i, _, _ = _eval_arch_frame(spline, total_len, s_i, superior_hat, arch_norm)
        hw_i, has_w_i = _tooth_half_width_mm(parsed_teeth[fdi]["raw"], t_i)
        tooth_hw[fdi] = hw_i
        tooth_has_w[fdi] = has_w_i

    non_monotonic = any(
        tooth_s[present_ordered[k + 1]] < tooth_s[present_ordered[k]] - 1e-3
        for k in range(len(present_ordered) - 1)
    )
    sparse_inferred = (not has_explicit_curve) and (len(present_ordered) < 5)

    sites: List[EdentulousSite] = []

    # Case 2: Distal-extension (free-end) right saddle (only when explicit arch curve provided).
    if has_explicit_curve:
        first_fdi = present_ordered[0]
        first_idx = order_rank[first_fdi]
        end_right = max(0.0, tooth_s[first_fdi] - tooth_hw[first_fdi])
        if end_right >= min_gap and first_idx > 0:
            cand_right = list(reversed(arch_order[:first_idx]))  # adjacent distal slot first
            missing_right = _estimate_distal_missing_slots(cand_right, end_right, min_gap, arch_norm)
            if missing_right:
                s_mid = 0.5 * end_right
                center, t_hat, b_hat, o_hat = _eval_arch_frame(spline, total_len, s_mid, superior_hat, arch_norm)
                w_list: List[str] = [
                    "Mất răng yên tự do phía xa (distal free-end): số lượng răng mất được ước lượng từ chiều dài cung hàm "
                    "(bảng bề rộng tham chiếu bsr_observed chưa xác minh cờ chọn hàm trên và hàm dưới ở R-11 §3 — cần bác sĩ xác nhận)."
                ]
                conf = 0.78
                if not tooth_has_w[first_fdi]:
                    w_list.append("Thiếu kích thước gần-xa của răng trụ giáp khoảng mất răng; mốc bắt đầu tính từ tâm răng.")
                    conf -= 0.08
                if tooth_off_mm[first_fdi] > 10.0:
                    w_list.append("Răng giới hạn nằm lệch xa cung hàm tham chiếu (> 10 mm).")
                    conf -= 0.15
                if non_monotonic:
                    w_list.append("Thứ tự tọa độ các răng không đơn điệu theo cung hàm tham chiếu.")
                    conf -= 0.20
                right_quad = 1 if arch_norm == "upper" else 4
                if (first_fdi // 10) != right_quad:
                    w_list.append("Vùng yên tự do kéo dài qua đường giữa; cần bác sĩ xác nhận lại mã FDI.")
                    conf -= 0.15
                site_id = (
                    f"{arch_norm}_distal_{missing_right[0]}"
                    if len(missing_right) == 1
                    else f"{arch_norm}_distal_{missing_right[0]}_{missing_right[-1]}"
                )
                sites.append(
                    EdentulousSite(
                        site_id=site_id,
                        arch=arch_norm,
                        missing_fdi=missing_right,
                        site_kind="distal_free_end",
                        center_lps_mm=_to_vec3_tuple(center),
                        arch_tangent_lps=_to_vec3_tuple(t_hat),
                        buccal_normal_lps=_to_vec3_tuple(b_hat),
                        occlusal_normal_lps=_to_vec3_tuple(o_hat),
                        mesial_distal_span_mm=float(end_right),
                        mesial_fdi=first_fdi,
                        distal_fdi=None,
                        confidence_0_1=_clamp01(conf),
                        warnings_vi=tuple(w_list),
                    )
                )

    # Case 3: Bounded edentulous spans between consecutive present teeth in right-to-left order.
    for idx in range(len(present_ordered) - 1):
        fdi_a = present_ordered[idx]
        fdi_b = present_ordered[idx + 1]
        rank_a = order_rank[fdi_a]
        rank_b = order_rank[fdi_b]
        missing = arch_order[rank_a + 1 : rank_b]
        if not missing:
            continue

        s_a = tooth_s[fdi_a]
        s_b = tooth_s[fdi_b]
        if s_b >= s_a:
            s_start = s_a + tooth_hw[fdi_a]
            s_end = s_b - tooth_hw[fdi_b]
            span_mm = s_end - s_start
            pair_reversed = False
        else:
            s_start = s_b + tooth_hw[fdi_b]
            s_end = s_a - tooth_hw[fdi_a]
            span_mm = s_end - s_start
            pair_reversed = True

        if span_mm < min_gap:
            continue

        s_mid = 0.5 * (s_start + s_end)
        center, t_hat, b_hat, o_hat = _eval_arch_frame(spline, total_len, s_mid, superior_hat, arch_norm)
        site_kind = "single_bounded" if len(missing) == 1 else "multi_bounded"

        quad_a = fdi_a // 10
        quad_b = fdi_b // 10
        w_list = []
        if quad_a == quad_b:
            # Mesial tooth is closer to midline (smaller FDI slot digit).
            if (fdi_a % 10) < (fdi_b % 10):
                mesial_fdi, distal_fdi = fdi_a, fdi_b
            else:
                mesial_fdi, distal_fdi = fdi_b, fdi_a
        else:
            mesial_fdi, distal_fdi = fdi_a, fdi_b
            w_list.append(
                "Khoảng mất răng bắc qua đường giữa; mesial_fdi/distal_fdi lần lượt là răng giới hạn bên phải và bên trái."
            )

        conf = 0.92 if site_kind == "single_bounded" else 0.86
        if not (tooth_has_w[fdi_a] and tooth_has_w[fdi_b]):
            w_list.append("Khoảng mất răng tính theo tâm-đến-tâm do thiếu kích thước gần-xa của răng kế cận.")
            conf -= 0.10
        if sparse_inferred:
            w_list.append("Đường cung hàm nội suy từ ít hơn 5 răng hiện diện; cần kiểm tra lại hướng ngoài-trong.")
            conf -= 0.10
        if tooth_off_mm[fdi_a] > 10.0 or tooth_off_mm[fdi_b] > 10.0:
            w_list.append("Răng giới hạn nằm lệch xa cung hàm tham chiếu (> 10 mm).")
            conf -= 0.15
        if non_monotonic or pair_reversed:
            w_list.append("Thứ tự vị trí răng không đơn điệu theo cung hàm tham chiếu; cần bác sĩ xác nhận mã FDI.")
            conf -= 0.25

        site_id = (
            f"{arch_norm}_{missing[0]}"
            if len(missing) == 1
            else f"{arch_norm}_{missing[0]}_{missing[-1]}"
        )
        sites.append(
            EdentulousSite(
                site_id=site_id,
                arch=arch_norm,
                missing_fdi=missing,
                site_kind=site_kind,
                center_lps_mm=_to_vec3_tuple(center),
                arch_tangent_lps=_to_vec3_tuple(t_hat),
                buccal_normal_lps=_to_vec3_tuple(b_hat),
                occlusal_normal_lps=_to_vec3_tuple(o_hat),
                mesial_distal_span_mm=float(span_mm),
                mesial_fdi=mesial_fdi,
                distal_fdi=distal_fdi,
                confidence_0_1=_clamp01(conf),
                warnings_vi=tuple(w_list),
            )
        )

    # Case 4: Distal-extension (free-end) left saddle (only when explicit arch curve provided).
    if has_explicit_curve:
        last_fdi = present_ordered[-1]
        last_idx = order_rank[last_fdi]
        start_left = min(total_len, tooth_s[last_fdi] + tooth_hw[last_fdi])
        free_left = max(0.0, total_len - start_left)
        if free_left >= min_gap and last_idx < len(arch_order) - 1:
            cand_left = list(arch_order[last_idx + 1 :])
            missing_left = _estimate_distal_missing_slots(cand_left, free_left, min_gap, arch_norm)
            if missing_left:
                s_mid = 0.5 * (start_left + total_len)
                center, t_hat, b_hat, o_hat = _eval_arch_frame(spline, total_len, s_mid, superior_hat, arch_norm)
                w_list = [
                    "Mất răng yên tự do phía xa (distal free-end): số lượng răng mất được ước lượng từ chiều dài cung hàm "
                    "(bảng bề rộng tham chiếu bsr_observed chưa xác minh cờ chọn hàm trên và hàm dưới ở R-11 §3 — cần bác sĩ xác nhận)."
                ]
                conf = 0.78
                if not tooth_has_w[last_fdi]:
                    w_list.append("Thiếu kích thước gần-xa của răng trụ giáp khoảng mất răng; mốc bắt đầu tính từ tâm răng.")
                    conf -= 0.08
                if tooth_off_mm[last_fdi] > 10.0:
                    w_list.append("Răng giới hạn nằm lệch xa cung hàm tham chiếu (> 10 mm).")
                    conf -= 0.15
                if non_monotonic:
                    w_list.append("Thứ tự tọa độ các răng không đơn điệu theo cung hàm tham chiếu.")
                    conf -= 0.20
                left_quad = 2 if arch_norm == "upper" else 3
                if (last_fdi // 10) != left_quad:
                    w_list.append("Vùng yên tự do kéo dài qua đường giữa; cần bác sĩ xác nhận lại mã FDI.")
                    conf -= 0.15
                site_id = (
                    f"{arch_norm}_distal_{missing_left[0]}"
                    if len(missing_left) == 1
                    else f"{arch_norm}_distal_{missing_left[0]}_{missing_left[-1]}"
                )
                sites.append(
                    EdentulousSite(
                        site_id=site_id,
                        arch=arch_norm,
                        missing_fdi=missing_left,
                        site_kind="distal_free_end",
                        center_lps_mm=_to_vec3_tuple(center),
                        arch_tangent_lps=_to_vec3_tuple(t_hat),
                        buccal_normal_lps=_to_vec3_tuple(b_hat),
                        occlusal_normal_lps=_to_vec3_tuple(o_hat),
                        mesial_distal_span_mm=float(free_left),
                        mesial_fdi=last_fdi,
                        distal_fdi=None,
                        confidence_0_1=_clamp01(conf),
                        warnings_vi=tuple(w_list),
                    )
                )

    return tuple(sites)


# =============================================================================
# Capability 2: Non-Destructive Virtual Tooth Extraction & Socket Engagement
# =============================================================================


def _compute_socket_profile(
    label_id: int,
    mask_kji: np.ndarray,
    affine_lps: np.ndarray,
    arch: Optional[str],
) -> SocketProfile:
    coords_kji = np.argwhere(mask_kji)
    if coords_kji.shape[0] == 0:
        raise ValueError(f"Requested extract label_id {label_id} has zero voxels in label_volume")

    linear = affine_lps[:3, :3]
    origin = affine_lps[:3, 3]
    ijk = coords_kji[:, [2, 1, 0]].astype(np.float64)
    pts_lps = ijk @ linear.T + origin
    voxel_vol_mm3 = float(abs(np.linalg.det(linear)))
    volume_mm3 = float(coords_kji.shape[0]) * voxel_vol_mm3

    grid_axes = [
        _normalize3(linear[:, idx], f"affine_lps.axis_{idx}")
        for idx in range(3)
    ]
    grid_sup = grid_axes[2]

    centroid = np.mean(pts_lps, axis=0)
    if pts_lps.shape[0] == 1:
        axis = grid_sup.copy() if arch == "upper" else -grid_sup.copy()
        sp_extent = float(np.sum(np.abs(linear.T @ axis)))
        return SocketProfile(
            label_id=int(label_id),
            socket_centroid_lps_mm=_to_vec3_tuple(centroid),
            socket_axis_lps=_to_vec3_tuple(axis),
            socket_depth_mm=sp_extent,
            crestal_width_mm=sp_extent,
            apical_tip_lps_mm=_to_vec3_tuple(centroid),
            volume_mm3=volume_mm3,
        )

    centered = pts_lps - centroid
    _, singular_vals, vt = np.linalg.svd(centered, full_matrices=False)
    axis = _normalize3(vt[0].copy(), "socket_axis_lps")

    # Orient coronal -> apical using SE(3)-invariant crown-vs-root radial taper when asymmetric.
    proj = centered @ axis
    p25 = float(np.percentile(proj, 25.0))
    p75 = float(np.percentile(proj, 75.0))
    neg_mask = proj <= p25
    pos_mask = proj >= p75
    oriented = False
    if np.any(neg_mask) and np.any(pos_mask):
        neg_perp = centered[neg_mask] - proj[neg_mask, None] * axis[None, :]
        pos_perp = centered[pos_mask] - proj[pos_mask, None] * axis[None, :]
        r_neg = float(np.sqrt(np.mean(np.sum(neg_perp ** 2, axis=1))))
        r_pos = float(np.sqrt(np.mean(np.sum(pos_perp ** 2, axis=1))))
        r_scale = max(1e-6, r_neg, r_pos)
        if abs(r_pos - r_neg) > 1e-3 * r_scale:
            # Wider end is coronal; orient axis toward narrower apical tip.
            if r_pos > r_neg:
                axis = -axis
            oriented = True

    if not oriented:
        # Resolve sign covariantly against affine image-lattice axes (zero world-axis fallback).
        sup_dot = float(np.dot(axis, grid_sup))
        if arch == "upper":
            if abs(sup_dot) > 1e-6:
                if sup_dot < 0.0:
                    axis = -axis
            else:
                for g_ax in grid_axes:
                    g_dot = float(np.dot(axis, g_ax))
                    if abs(g_dot) > 1e-6:
                        if g_dot < 0.0:
                            axis = -axis
                        break
        elif arch == "lower":
            if abs(sup_dot) > 1e-6:
                if sup_dot > 0.0:
                    axis = -axis
            else:
                for g_ax in grid_axes:
                    g_dot = float(np.dot(axis, g_ax))
                    if abs(g_dot) > 1e-6:
                        if g_dot > 0.0:
                            axis = -axis
                        break
        else:
            if abs(sup_dot) > 1e-6:
                if sup_dot > 0.0:
                    axis = -axis
            else:
                for g_ax in grid_axes:
                    g_dot = float(np.dot(axis, g_ax))
                    if abs(g_dot) > 1e-6:
                        if g_dot < 0.0:
                            axis = -axis
                        break

    proj = centered @ axis
    t_min = float(np.min(proj))
    t_max = float(np.max(proj))
    # Physical extent along axis (strictly SE(3)-invariant when transforming grid+affine together).
    axis_voxel_ext = float(np.sum(np.abs(linear.T @ axis)))
    socket_depth_mm = max(axis_voxel_ext, (t_max - t_min) + axis_voxel_ext)
    apical_tip = centroid + t_max * axis

    # Crestal width: SE(3)-invariant RMS diameter in the coronal 25% transverse slab.
    # For a filled circular cross-section of radius R, E[r^2] = R^2 / 2, so
    # 2 * sqrt(2 * mean(r^2)) recovers the exact diameter 2R with zero SVD angle ambiguity.
    coronal_cut = t_min + 0.25 * max(0.0, t_max - t_min)
    coronal_mask = proj <= coronal_cut + 1e-9
    cor_pts = centered[coronal_mask]
    cor_perp = cor_pts - (cor_pts @ axis)[:, None] * axis[None, :]
    if cor_perp.shape[0] >= 3 and singular_vals[0] > 0.0:
        transverse_r2 = np.sum(cor_perp ** 2, axis=1)
        rms_diam = 2.0 * math.sqrt(2.0 * float(np.mean(transverse_r2)))
        sp_geom = float(np.cbrt(abs(np.linalg.det(linear))))
        crestal_width_mm = max(sp_geom, rms_diam)
    else:
        transverse = vt[1]
        crestal_width_mm = float(np.linalg.norm(linear.T @ transverse))

    return SocketProfile(
        label_id=int(label_id),
        socket_centroid_lps_mm=_to_vec3_tuple(centroid),
        socket_axis_lps=_to_vec3_tuple(axis),
        socket_depth_mm=float(socket_depth_mm),
        crestal_width_mm=float(crestal_width_mm),
        apical_tip_lps_mm=_to_vec3_tuple(apical_tip),
        volume_mm3=float(volume_mm3),
    )


def _excise_ios_mesh(
    ios_vertices_mm: np.ndarray,
    ios_faces: np.ndarray,
    ios_vertex_labels: np.ndarray,
    unique_ids: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    verts = _strict_points_nx3(ios_vertices_mm, "ios_vertices_mm", min_points=0)
    if ios_faces is None or isinstance(ios_faces, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise ValueError("ios_faces: expected shape (F, 3) integer triangle array (not bool)")
    _reject_nested_bool(ios_faces, "ios_faces")
    if not isinstance(ios_faces, np.ndarray):
        try:
            ios_faces = np.asarray(ios_faces)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("ios_faces: invalid array") from exc
    if ios_faces.ndim != 2 or ios_faces.shape[1] != 3 or ios_faces.dtype == np.dtype(bool) or ios_faces.dtype.kind not in "iu":
        raise ValueError("ios_faces: expected shape (F, 3) integer triangle array (not bool)")

    if ios_vertex_labels is None or isinstance(
        ios_vertex_labels, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)
    ):
        raise ValueError("ios_vertex_labels: expected 1D integer label array (not bool)")
    _reject_nested_bool(ios_vertex_labels, "ios_vertex_labels")
    if not isinstance(ios_vertex_labels, np.ndarray):
        try:
            ios_vertex_labels = np.asarray(ios_vertex_labels)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("ios_vertex_labels: invalid array") from exc
    if ios_vertex_labels.ndim != 1 or ios_vertex_labels.shape[0] != verts.shape[0]:
        raise ValueError("ios_vertex_labels: must be 1D array matching len(ios_vertices_mm)")
    if ios_vertex_labels.dtype == np.dtype(bool) or ios_vertex_labels.dtype.kind not in "iu":
        raise ValueError("ios_vertex_labels: expected integer label dtype (not bool)")

    n_verts = verts.shape[0]
    n_faces = ios_faces.shape[0]
    if n_faces > 0:
        if int(np.min(ios_faces)) < 0 or int(np.max(ios_faces)) >= n_verts:
            raise ValueError("ios_faces: face index out of bounds for ios_vertices_mm")

    if n_faces == 0 or n_verts == 0:
        empty_v = np.empty((0, 3), dtype=np.float64)
        empty_f = np.empty((0, 3), dtype=np.int64)
        empty_v.setflags(write=False)
        empty_f.setflags(write=False)
        return empty_v, empty_f, 0, n_verts

    lbl_max = int(np.iinfo(ios_vertex_labels.dtype).max)
    valid_ids = [lid for lid in unique_ids if lid <= lbl_max]
    if valid_ids:
        ids_arr = np.asarray(valid_ids, dtype=ios_vertex_labels.dtype)
        remove_vert = np.isin(ios_vertex_labels, ids_arr)
    else:
        remove_vert = np.zeros(n_verts, dtype=bool)
    touches_removed = np.any(remove_vert[ios_faces], axis=1)

    f_i64 = ios_faces.astype(np.int64, copy=False)
    distinct_idx = (f_i64[:, 0] != f_i64[:, 1]) & (f_i64[:, 1] != f_i64[:, 2]) & (f_i64[:, 0] != f_i64[:, 2])
    tri_v0 = verts[f_i64[:, 0]]
    tri_v1 = verts[f_i64[:, 1]]
    tri_v2 = verts[f_i64[:, 2]]
    areas2 = np.linalg.norm(np.cross(tri_v1 - tri_v0, tri_v2 - tri_v0), axis=1)
    non_degen = distinct_idx & np.isfinite(areas2) & (areas2 > 2e-12)

    keep_face = (~touches_removed) & non_degen
    kept_faces = f_i64[keep_face]
    removed_faces = int(n_faces - kept_faces.shape[0])

    if kept_faces.shape[0] == 0:
        empty_v = np.empty((0, 3), dtype=np.float64)
        empty_f = np.empty((0, 3), dtype=np.int64)
        empty_v.setflags(write=False)
        empty_f.setflags(write=False)
        return empty_v, empty_f, removed_faces, n_verts

    referenced = np.unique(kept_faces)
    remap = np.full(n_verts, -1, dtype=np.int64)
    remap[referenced] = np.arange(referenced.shape[0], dtype=np.int64)
    cleaned_v = np.array(verts[referenced], dtype=np.float64, copy=True)
    cleaned_f = np.array(remap[kept_faces], dtype=np.int64, copy=True)
    cleaned_v.setflags(write=False)
    cleaned_f.setflags(write=False)
    removed_verts = int(n_verts - cleaned_v.shape[0])
    return cleaned_v, cleaned_f, removed_faces, removed_verts


def apply_virtual_extraction(
    label_volume: np.ndarray,
    extract_label_ids: Sequence[int],
    ios_vertices_mm: Optional[np.ndarray] = None,
    ios_faces: Optional[np.ndarray] = None,
    ios_vertex_labels: Optional[np.ndarray] = None,
    voxel_spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    affine_lps: Optional[np.ndarray] = None,
    *,
    arch: Optional[str] = None,
) -> VirtualExtractionResult:
    """Non-destructively virtually extract tooth labels from a segmentation volume and optional IOS mesh.

    Inputs are NEVER mutated; returned NumPy arrays are freshly copied and read-only.
    Preserves bone, IAN canal, sinus, and non-extracted tooth labels verbatim.
    """
    vol = _validate_volume_3d(label_volume, "label_volume", require_int=True)
    if arch is not None:
        arch = _strict_arch(arch)

    if isinstance(extract_label_ids, (str, bytes, bytearray, Mapping)) or not isinstance(extract_label_ids, Sequence):
        raise ValueError("extract_label_ids must be a non-empty sequence of positive integer label IDs")
    if len(extract_label_ids) == 0:
        raise ValueError("extract_label_ids must be non-empty")

    unique_ids: List[int] = []
    seen_ids = set()
    max_label_val = int(np.iinfo(vol.dtype).max)
    for idx, raw_id in enumerate(extract_label_ids):
        lid = _strict_int(raw_id, f"extract_label_ids[{idx}]", min_value=1)
        if lid > max_label_val:
            raise ValueError(f"extract_label_ids[{idx}]: label_id {lid} exceeds label_volume dtype range")
        if lid not in seen_ids:
            seen_ids.add(lid)
            unique_ids.append(lid)
    unique_ids.sort()

    if affine_lps is not None:
        aff, _ = _validate_voxel_affine(affine_lps, "affine_lps")
    else:
        sx, sy, sz = _validate_spacing(voxel_spacing_mm, "voxel_spacing_mm")
        aff = np.diag([sx, sy, sz, 1.0]).astype(np.float64)

    ios_args = (ios_vertices_mm, ios_faces, ios_vertex_labels)
    any_ios = any(x is not None for x in ios_args)
    all_ios = all(x is not None for x in ios_args)
    if any_ios and not all_ios:
        raise ValueError("Provide all three of ios_vertices_mm, ios_faces, and ios_vertex_labels (or none)")

    ids_arr = np.asarray(unique_ids, dtype=vol.dtype)
    # Build socket profiles first (fails closed if any requested label is absent).
    profiles = tuple(
        _compute_socket_profile(lid, vol == lid, aff, arch)
        for lid in unique_ids
    )

    extracted_mask = np.isin(vol, ids_arr)
    cleaned_labels = np.array(vol, copy=True)
    cleaned_labels[extracted_mask] = 0
    cleaned_labels.setflags(write=False)
    extracted_mask.setflags(write=False)

    cleaned_v: Optional[np.ndarray] = None
    cleaned_f: Optional[np.ndarray] = None
    removed_faces = 0
    removed_verts = 0
    if all_ios:
        cleaned_v, cleaned_f, removed_faces, removed_verts = _excise_ios_mesh(
            ios_vertices_mm,  # type: ignore[arg-type]
            ios_faces,  # type: ignore[arg-type]
            ios_vertex_labels,  # type: ignore[arg-type]
            unique_ids,
        )

    return VirtualExtractionResult(
        cleaned_labels=cleaned_labels,
        extracted_mask=extracted_mask,
        extracted_label_ids=tuple(unique_ids),
        socket_profiles=profiles,
        cleaned_ios_vertices_mm=cleaned_v,
        cleaned_ios_faces=cleaned_f,
        removed_ios_face_count=removed_faces,
        removed_ios_vertex_count=removed_verts,
    )


def _measure_wall_along_ray(
    bone_mask: np.ndarray,
    affine_lps: np.ndarray,
    spacing: np.ndarray,
    origin_lps: np.ndarray,
    unit_dir: np.ndarray,
    fallback_inner_r_mm: float,
    max_probe_mm: float,
    probe_step_mm: float,
) -> Tuple[float, bool]:
    """Measure cortical/alveolar wall thickness outward along ``unit_dir`` from socket center."""
    step = _effective_step_mm(probe_step_mm, spacing, max_probe_mm)
    n_steps = int(math.ceil(max_probe_mm / step))
    s_vals = np.linspace(0.0, float(n_steps) * step, n_steps + 1, dtype=np.float64)
    pts = origin_lps[None, :] + s_vals[:, None] * unit_dir[None, :]
    occ, in_b = _trilinear_sample_with_oob(bone_mask, affine_lps, pts, is_bool_mask=True)

    if not in_b[0]:
        raise ValueError("Socket wall probe origin lies outside bone_mask FOV")

    inside = np.where(in_b, occ >= 0.5, False)
    oob_indices = np.flatnonzero(~in_b)
    valid_end = int(oob_indices[0]) if oob_indices.size > 0 else len(s_vals)
    if valid_end <= 1:
        return 0.0, True

    if inside[0]:
        # Solid bone mask (socket cavity not subtracted): measure remaining bone beyond socket radius.
        start_idx = int(np.searchsorted(s_vals[:valid_end], fallback_inner_r_mm))
        if start_idx >= valid_end:
            return 0.0, oob_indices.size > 0
        if not inside[start_idx]:
            return 0.0, False
        s_in = float(fallback_inner_r_mm)
        exit_rel = np.flatnonzero(~inside[start_idx:valid_end])
        if exit_rel.size == 0:
            s_out = float(s_vals[valid_end - 1])
            return max(0.0, s_out - s_in), oob_indices.size > 0
        e_idx = start_idx + int(exit_rel[0])
        s_out = _linear_crossing_pos(
            float(s_vals[e_idx - 1]), float(occ[e_idx - 1]),
            float(s_vals[e_idx]), float(occ[e_idx]),
            0.5,
        )
        return max(0.0, s_out - s_in), False

    # Void socket cavity inside bone mask: locate inner wall entry within socket margin
    # so a complete buccal dehiscence never jumps across air to distant bone (e.g., adjacent arch/zygoma).
    max_entry_mm = fallback_inner_r_mm + max(2.0, 2.0 * float(np.max(spacing)))
    valid_s = s_vals[:valid_end]
    entry_rel = np.flatnonzero(inside[:valid_end] & (valid_s <= max_entry_mm + 1e-9))
    if entry_rel.size == 0:
        trunc_in_window = bool(oob_indices.size > 0 and float(valid_s[-1]) <= max_entry_mm + 1e-9)
        return 0.0, trunc_in_window
    en_idx = int(entry_rel[0])
    s_in = _linear_crossing_pos(
        float(s_vals[en_idx - 1]), float(occ[en_idx - 1]),
        float(s_vals[en_idx]), float(occ[en_idx]),
        0.5,
    )
    exit_rel = np.flatnonzero(~inside[en_idx:valid_end])
    if exit_rel.size == 0:
        s_out = float(s_vals[valid_end - 1])
        return max(0.0, s_out - s_in), oob_indices.size > 0
    ex_idx = en_idx + int(exit_rel[0])
    s_out = _linear_crossing_pos(
        float(s_vals[ex_idx - 1]), float(occ[ex_idx - 1]),
        float(s_vals[ex_idx]), float(occ[ex_idx]),
        0.5,
    )
    return max(0.0, s_out - s_in), False


def estimate_immediate_socket_engagement(
    bone_mask: np.ndarray,
    socket_profile: SocketProfile,
    affine_lps: np.ndarray,
    hazard_points_lps: Optional[np.ndarray] = None,
    *,
    buccal_normal_lps: Optional[Sequence[float]] = None,
    hazard_safety_margin_mm: float = _DEFAULT_HAZARD_SAFETY_MARGIN_MM,
    min_apical_engagement_mm: float = _DEFAULT_MIN_APICAL_ENGAGEMENT_MM,
    min_buccal_plate_mm: float = _DEFAULT_MIN_BUCCAL_PLATE_MM,
    max_probe_mm: float = 25.0,
    probe_step_mm: float = 0.25,
) -> ImmediateSocketEngagement:
    """Estimate immediate-implant apical bone engagement and buccal plate thickness at 2 mm subcrestal.

    Flags ``immediate_implant_risk=True`` if ``apical_engagement_bone_mm < 3.0`` or
    ``buccal_plate_thickness_mm < 1.5`` (default caller-overridable thresholds).
    """
    mask = _validate_volume_3d(bone_mask, "bone_mask", allow_bool=True)
    if not isinstance(socket_profile, SocketProfile):
        raise ValueError("socket_profile must be a SocketProfile instance")
    aff, spacing = _validate_voxel_affine(affine_lps, "affine_lps")

    haz_margin = _strict_float(hazard_safety_margin_mm, "hazard_safety_margin_mm", allow_negative=False, allow_zero=False)
    min_apical = _strict_float(min_apical_engagement_mm, "min_apical_engagement_mm", allow_negative=False, allow_zero=False)
    min_buccal = _strict_float(min_buccal_plate_mm, "min_buccal_plate_mm", allow_negative=False, allow_zero=False)
    max_probe = _strict_float(max_probe_mm, "max_probe_mm", allow_negative=False, allow_zero=False)
    step_req = _strict_float(probe_step_mm, "probe_step_mm", allow_negative=False, allow_zero=False)

    label_id = _strict_int(socket_profile.label_id, "socket_profile.label_id", min_value=1)
    apical_tip = _strict_vec3(socket_profile.apical_tip_lps_mm, "socket_profile.apical_tip_lps_mm")
    axis = _normalize3(_strict_vec3(socket_profile.socket_axis_lps, "socket_profile.socket_axis_lps"), "socket_axis_lps")
    socket_depth = _strict_float(socket_profile.socket_depth_mm, "socket_profile.socket_depth_mm", allow_negative=False, allow_zero=False)
    crestal_width = _strict_float(socket_profile.crestal_width_mm, "socket_profile.crestal_width_mm", allow_negative=False, allow_zero=False)

    haz_tree: Optional[cKDTree] = None
    if hazard_points_lps is not None:
        haz_pts = _strict_points_nx3(hazard_points_lps, "hazard_points_lps", min_points=0)
        if haz_pts.shape[0] > 0:
            haz_tree = cKDTree(haz_pts)

    warnings_vi: List[str] = []
    fov_truncated = False

    # 1. Apical bone engagement depth along socket axis beyond apical_tip.
    step = _effective_step_mm(step_req, spacing, max_probe)
    n_steps = int(math.ceil(max_probe / step))
    s_vals = np.linspace(0.0, float(n_steps) * step, n_steps + 1, dtype=np.float64)
    apical_pts = apical_tip[None, :] + s_vals[:, None] * axis[None, :]
    occ, in_b = _trilinear_sample_with_oob(mask, aff, apical_pts, is_bool_mask=True)
    if not in_b[0]:
        raise ValueError("socket_profile.apical_tip_lps_mm lies outside bone_mask FOV")

    inside = np.where(in_b, occ >= 0.5, False)
    oob_idx = np.flatnonzero(~in_b)
    valid_end = int(oob_idx[0]) if oob_idx.size > 0 else len(s_vals)

    max_entry_gap = 1.5 * float(np.max(spacing))
    valid_s = s_vals[:valid_end]
    entry_candidates = np.flatnonzero(inside[:valid_end] & (valid_s <= max_entry_gap + 1e-9))

    min_hazard_dist: Optional[float] = None
    if entry_candidates.size == 0:
        apical_engagement = 0.0
        if haz_tree is not None:
            min_hazard_dist = float(haz_tree.query(apical_tip)[0])
        if oob_idx.size > 0 and valid_s[-1] <= max_entry_gap:
            fov_truncated = True
    else:
        en_idx = int(entry_candidates[0])
        if en_idx == 0:
            s_start = 0.0
        else:
            s_start = _linear_crossing_pos(
                float(s_vals[en_idx - 1]), float(occ[en_idx - 1]),
                float(s_vals[en_idx]), float(occ[en_idx]),
                0.5,
            )
        exit_rel = np.flatnonzero(~inside[en_idx:valid_end])
        if exit_rel.size == 0:
            s_end = float(s_vals[valid_end - 1])
            if oob_idx.size > 0:
                fov_truncated = True
        else:
            ex_idx = en_idx + int(exit_rel[0])
            s_end = _linear_crossing_pos(
                float(s_vals[ex_idx - 1]), float(occ[ex_idx - 1]),
                float(s_vals[ex_idx]), float(occ[ex_idx]),
                0.5,
            )

        if haz_tree is not None:
            # Query hazard distance along the bone column from apical_tip to bone exit.
            n_col_end = max(en_idx + 1, int(np.searchsorted(s_vals[:valid_end], s_end)) + 1)
            n_col_end = min(valid_end, n_col_end)
            haz_d = np.asarray(haz_tree.query(apical_pts[:n_col_end])[0], dtype=np.float64)
            min_hazard_dist = float(np.min(haz_d))
            viol = np.flatnonzero(haz_d < haz_margin)
            if viol.size > 0:
                v_idx = int(viol[0])
                if v_idx == 0:
                    s_end = s_start
                else:
                    s_haz = _linear_crossing_pos(
                        float(s_vals[v_idx - 1]), float(haz_d[v_idx - 1]),
                        float(s_vals[v_idx]), float(haz_d[v_idx]),
                        haz_margin,
                    )
                    s_end = min(s_end, s_haz)

        apical_engagement = max(0.0, float(s_end - s_start))

    # 2. Buccal plate thickness at 2 mm subcrestal.
    crest_lps = apical_tip - socket_depth * axis
    if socket_depth < 2.0:
        subcrestal_d = 0.5 * socket_depth
        warnings_vi.append("Chiều sâu ổ răng < 2.0 mm; đo thành xương ngoài tại giữa chiều sâu ổ răng.")
    else:
        subcrestal_d = 2.0
    p_sub = crest_lps + subcrestal_d * axis
    fallback_r = 0.5 * crestal_width

    buccal_estimated = buccal_normal_lps is None
    if buccal_normal_lps is not None:
        b_raw = _strict_vec3(buccal_normal_lps, "buccal_normal_lps")
        b_unit = _normalize3(b_raw, "buccal_normal_lps")
        b_perp = b_unit - float(np.dot(b_unit, axis)) * axis
        b_norm = float(np.linalg.norm(b_perp))
        if not math.isfinite(b_norm) or b_norm < 0.25:
            raise ValueError("buccal_normal_lps is nearly collinear with socket_axis_lps")
        b_hat = b_perp / b_norm
        buccal_plate, wall_oob = _measure_wall_along_ray(
            mask, aff, spacing, p_sub, b_hat, fallback_r, max_probe, step_req
        )
        fov_truncated = fov_truncated or wall_oob
    else:
        # Build SE(3)-covariant orthonormal transverse basis from affine lattice axes (zero world-axis fallback)
        # and take thinnest wall over 72 rays (5-deg spacing).
        col_axes = [
            _normalize3(aff[:3, idx], f"affine_lps.axis_{idx}")
            for idx in range(3)
        ]
        ortho_scores = [abs(float(np.dot(axis, c_ax))) for c_ax in col_axes]
        ref = col_axes[int(np.argmin(ortho_scores))]
        u_ax = _normalize3(np.cross(axis, ref), "socket_u")
        v_ax = _normalize3(np.cross(axis, u_ax), "socket_v")
        angles = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False, dtype=np.float64)
        min_wall = float("inf")
        any_wall_oob = False
        for ang in angles:
            d_vec = math.cos(float(ang)) * u_ax + math.sin(float(ang)) * v_ax
            w_val, w_oob = _measure_wall_along_ray(
                mask, aff, spacing, p_sub, d_vec, fallback_r, max_probe, step_req
            )
            any_wall_oob = any_wall_oob or w_oob
            if w_val < min_wall:
                min_wall = w_val
        buccal_plate = 0.0 if not math.isfinite(min_wall) else float(min_wall)
        fov_truncated = fov_truncated or any_wall_oob
        warnings_vi.append(
            "Không cung cấp hướng ngoài (buccal_normal_lps); báo cáo độ dày thành xương mỏng nhất quanh ổ răng."
        )

    insufficient_apical = apical_engagement < min_apical
    thin_buccal = buccal_plate < min_buccal
    risk = insufficient_apical or thin_buccal

    if insufficient_apical:
        warnings_vi.append(
            f"Cảnh báo nguy cơ cấy tức thì: xương neo chóp ({apical_engagement:.2f} mm) < {min_apical:.1f} mm."
        )
    if thin_buccal:
        warnings_vi.append(
            f"Cảnh báo nguy cơ cấy tức thì: thành xương ngoài ({buccal_plate:.2f} mm) < {min_buccal:.1f} mm."
        )
    if fov_truncated:
        warnings_vi.append("Mặt nạ xương chạm biên FOV trước khi kết thúc tia đo; cần bác sĩ kiểm tra trực tiếp.")

    return ImmediateSocketEngagement(
        label_id=label_id,
        apical_engagement_bone_mm=float(apical_engagement),
        buccal_plate_thickness_mm=float(buccal_plate),
        min_hazard_distance_mm=min_hazard_dist,
        hazard_safety_margin_mm=float(haz_margin),
        insufficient_apical_engagement=bool(insufficient_apical),
        thin_buccal_plate=bool(thin_buccal),
        immediate_implant_risk=bool(risk),
        fov_truncated=bool(fov_truncated),
        buccal_direction_estimated=bool(buccal_estimated),
        warnings_vi=tuple(warnings_vi),
    )


# =============================================================================
# Capability 3: Misch D1-D4 HU Bone Quality & Crestal Morphology Profiler
# =============================================================================


def _classify_misch(mean_hu: Optional[float], hu_calibrated: bool) -> str:
    if not hu_calibrated:
        return NON_CALIBRATED_MISCH_CLASS
    if mean_hu is None or not math.isfinite(mean_hu):
        return INSUFFICIENT_SAMPLES_MISCH_CLASS
    if mean_hu > 1250.0:
        return "D1"
    if mean_hu >= 850.0:
        return "D2"
    if mean_hu >= 350.0:
        return "D3"
    return "D4"


def _measure_cortical_from_boundary(
    u_vals: np.ndarray,
    hu_vals: np.ndarray,
    valid_lo: int,
    valid_hi: int,
    u_outer: float,
    u_mid: float,
    cortical_threshold_hu: float,
    *,
    from_buccal: bool,
) -> float:
    """Measure contiguous cortical plate (``HU >= cortical_threshold_hu``) inward from outer boundary."""
    if from_buccal:
        # Walk decreasing u from u_outer toward u_mid.
        mask_zone = (u_vals[valid_lo:valid_hi] <= u_outer + 1e-6) & (u_vals[valid_lo:valid_hi] >= u_mid - 1e-6)
        idxs = np.flatnonzero(mask_zone)[::-1] + valid_lo
    else:
        # Walk increasing u from u_outer toward u_mid.
        mask_zone = (u_vals[valid_lo:valid_hi] >= u_outer - 1e-6) & (u_vals[valid_lo:valid_hi] <= u_mid + 1e-6)
        idxs = np.flatnonzero(mask_zone) + valid_lo

    if idxs.size == 0:
        return 0.0

    # Find first cortical voxel within 1.0 mm of outer bone boundary (partial-volume allowance).
    start_pos: Optional[int] = None
    for pos, arr_idx in enumerate(idxs):
        dist_from_outer = abs(float(u_vals[arr_idx]) - u_outer)
        if hu_vals[arr_idx] >= cortical_threshold_hu:
            start_pos = pos
            break
        if dist_from_outer > 1.0:
            break
    if start_pos is None:
        return 0.0

    first_idx = int(idxs[start_pos])
    if start_pos == 0:
        u_cort_out = float(u_vals[first_idx])
        # Check slightly outside first_idx if neighbor still inside valid range to catch partial-volume ramp.
        ext_idx = first_idx + 1 if from_buccal else first_idx - 1
        if valid_lo <= ext_idx < valid_hi and hu_vals[ext_idx] < cortical_threshold_hu:
            u_cort_out = _linear_crossing_pos(
                float(u_vals[first_idx]), float(hu_vals[first_idx]),
                float(u_vals[ext_idx]), float(hu_vals[ext_idx]),
                cortical_threshold_hu,
            )
            if from_buccal:
                u_cort_out = min(u_outer, u_cort_out)
            else:
                u_cort_out = max(u_outer, u_cort_out)
    else:
        prev_idx = int(idxs[start_pos - 1])
        u_cort_out = _linear_crossing_pos(
            float(u_vals[prev_idx]), float(hu_vals[prev_idx]),
            float(u_vals[first_idx]), float(hu_vals[first_idx]),
            cortical_threshold_hu,
        )

    end_pos = start_pos
    while end_pos + 1 < idxs.size and hu_vals[int(idxs[end_pos + 1])] >= cortical_threshold_hu:
        end_pos += 1

    last_idx = int(idxs[end_pos])
    if end_pos + 1 < idxs.size:
        next_idx = int(idxs[end_pos + 1])
        u_cort_in = _linear_crossing_pos(
            float(u_vals[last_idx]), float(hu_vals[last_idx]),
            float(u_vals[next_idx]), float(hu_vals[next_idx]),
            cortical_threshold_hu,
        )
    else:
        u_cort_in = float(u_mid)

    return max(0.0, abs(u_cort_out - u_cort_in))


def analyze_site_bone_profile(
    hu_volume: np.ndarray,
    affine_lps: np.ndarray,
    site_center_lps_mm: Sequence[float],
    arch_tangent_lps: Sequence[float],
    buccal_normal_lps: Sequence[float],
    occlusal_normal_lps: Sequence[float],
    bone_mask: Optional[np.ndarray] = None,
    hazard_points_lps: Optional[np.ndarray] = None,
    hu_calibrated: bool = False,
    *,
    bone_threshold_hu: float = _DEFAULT_BONE_THRESHOLD_HU,
    cortical_threshold_hu: float = _DEFAULT_CORTICAL_THRESHOLD_HU,
    hazard_safety_margin_mm: float = _DEFAULT_HAZARD_SAFETY_MARGIN_MM,
    sample_step_mm: float = 0.25,
    half_width_probe_mm: float = 15.0,
    max_depth_probe_mm: float = 30.0,
    coronal_search_mm: float = 10.0,
) -> BoneSiteProfile:
    """Profile alveolar ridge morphology, cortical plate thickness, and Misch D1-D4 bone density.

    If ``hu_calibrated=False``, sets ``misch_class="UNVERIFIED_NON_CALIBRATED_CBCT"`` and emits
    an explicit Vietnamese clinical warning instead of assigning a calibrated Misch class.
    """
    vol = _validate_volume_3d(hu_volume, "hu_volume")
    aff, spacing = _validate_voxel_affine(affine_lps, "affine_lps")
    calibrated = _strict_bool(hu_calibrated, "hu_calibrated")
    center = _strict_vec3(site_center_lps_mm, "site_center_lps_mm")
    t_hat, b_hat, o_hat = _build_orthonormal_basis(arch_tangent_lps, buccal_normal_lps, occlusal_normal_lps)
    apical_dir = -o_hat

    mask: Optional[np.ndarray] = None
    if bone_mask is not None:
        mask = _validate_volume_3d(bone_mask, "bone_mask", allow_bool=True)
        if mask.shape != vol.shape:
            raise ValueError("bone_mask shape must match hu_volume shape")

    haz_tree: Optional[cKDTree] = None
    if hazard_points_lps is not None:
        haz_pts = _strict_points_nx3(hazard_points_lps, "hazard_points_lps", min_points=0)
        if haz_pts.shape[0] > 0:
            haz_tree = cKDTree(haz_pts)

    bone_thr = _strict_float(bone_threshold_hu, "bone_threshold_hu")
    cort_thr = _strict_float(cortical_threshold_hu, "cortical_threshold_hu")
    haz_margin = _strict_float(hazard_safety_margin_mm, "hazard_safety_margin_mm", allow_negative=False, allow_zero=False)
    step_req = _strict_float(sample_step_mm, "sample_step_mm", allow_negative=False, allow_zero=False)
    half_w = _strict_float(half_width_probe_mm, "half_width_probe_mm", allow_negative=False, allow_zero=False)
    max_depth = _strict_float(max_depth_probe_mm, "max_depth_probe_mm", allow_negative=False, allow_zero=False)
    cor_search = _strict_float(coronal_search_mm, "coronal_search_mm", allow_negative=False, allow_zero=True)

    # Confirm site_center_lps_mm itself lies inside volume FOV.
    _, center_in = _trilinear_sample_with_oob(vol, aff, center[None, :])
    if not bool(center_in[0]):
        raise ValueError("site_center_lps_mm lies outside hu_volume FOV")

    warnings_vi: List[str] = []
    fov_truncated = False

    if not calibrated:
        warnings_vi.append(
            "CBCT chưa hiệu chuẩn thang Hounsfield (HU): KHÔNG được phân loại mật độ xương Misch D1–D4 "
            "định lượng từ giá trị xám thô và đã ẩn các chỉ số HU/bề dày vỏ theo ngưỡng HU; "
            "cần bác sĩ đánh giá trực tiếp trên phim."
        )
        if mask is None:
            warnings_vi.append(
                "Không có mặt nạ xương (bone_mask) khi CBCT chưa hiệu chuẩn: chiều cao và bề rộng "
                "sống hàm chỉ ước lượng theo ngưỡng xám thô; cần bác sĩ xác nhận trực tiếp."
            )

    # 1. Vertical ridge axis: locate crest and available bone height.
    v_span = cor_search + max_depth
    v_step = _effective_step_mm(step_req, spacing, v_span)
    n_cor = int(math.ceil(cor_search / v_step))
    n_api = int(math.ceil(max_depth / v_step))
    h_vals = np.concatenate([
        -np.arange(n_cor, 0, -1, dtype=np.float64) * v_step,
        np.arange(0, n_api + 1, dtype=np.float64) * v_step,
    ])
    v_pts = center[None, :] + h_vals[:, None] * apical_dir[None, :]
    v_hu, v_in = _trilinear_sample_with_oob(vol, aff, v_pts)
    if mask is not None:
        v_occ, v_m_in = _trilinear_sample_with_oob(mask, aff, v_pts, is_bool_mask=True)
        v_in = v_in & v_m_in
        v_bone_signal = np.where(v_in, v_occ, -1.0)
        v_thr = 0.5
    else:
        v_bone_signal = np.where(v_in, v_hu, -np.inf)
        v_thr = bone_thr

    v_is_bone = v_in & (v_bone_signal >= v_thr)
    bone_indices = np.flatnonzero(v_is_bone)
    if bone_indices.size == 0:
        raise ValueError("No alveolar bone detected along the vertical site axis")

    c_idx = int(bone_indices[0])
    if c_idx > 0 and v_in[c_idx - 1]:
        h_crest = _linear_crossing_pos(
            float(h_vals[c_idx - 1]), float(v_bone_signal[c_idx - 1]),
            float(h_vals[c_idx]), float(v_bone_signal[c_idx]),
            v_thr,
        )
    else:
        h_crest = float(h_vals[c_idx])
        fov_truncated = True

    # Follow contiguous bone segment from crest apically.
    end_idx = c_idx
    while end_idx + 1 < len(h_vals) and v_is_bone[end_idx + 1]:
        end_idx += 1

    if end_idx + 1 < len(h_vals) and v_in[end_idx + 1]:
        h_floor = _linear_crossing_pos(
            float(h_vals[end_idx]), float(v_bone_signal[end_idx]),
            float(h_vals[end_idx + 1]), float(v_bone_signal[end_idx + 1]),
            v_thr,
        )
    else:
        h_floor = float(h_vals[end_idx])
        fov_truncated = True

    total_height = max(0.0, float(h_floor - h_crest))
    crest_lps = center + h_crest * apical_dir

    # Hazard clearance (IAN canal / sinus floor) minus safety margin.
    available_height = total_height
    hazard_limited = False
    min_haz_dist: Optional[float] = None
    if haz_tree is not None:
        col_pts = v_pts[c_idx : end_idx + 1]
        col_h = h_vals[c_idx : end_idx + 1]
        haz_d = np.asarray(haz_tree.query(col_pts)[0], dtype=np.float64)
        min_haz_dist = float(np.min(haz_d))
        viol = np.flatnonzero(haz_d < haz_margin)
        if viol.size > 0:
            vi = int(viol[0])
            if vi == 0:
                h_haz = h_crest
            else:
                h_haz = _linear_crossing_pos(
                    float(col_h[vi - 1]), float(haz_d[vi - 1]),
                    float(col_h[vi]), float(haz_d[vi]),
                    haz_margin,
                )
            safe_h = max(0.0, float(h_haz - h_crest))
            if safe_h < available_height:
                available_height = safe_h
                hazard_limited = True

    # 2. Orthogonal buccolingual cross-sections at 1, 3, 5, 8 mm subcrestal.
    w_step = _effective_step_mm(step_req, spacing, 2.0 * half_w)
    n_hw = int(math.ceil(half_w / w_step))
    u_vals = np.linspace(-float(n_hw) * w_step, float(n_hw) * w_step, 2 * n_hw + 1, dtype=np.float64)
    u_zero_idx = n_hw

    ridge_widths: Dict[str, Optional[float]] = {}
    buccal_cort_by_d: Dict[str, Optional[float]] = {}
    lingual_cort_by_d: Dict[str, Optional[float]] = {}
    slice_bounds: Dict[float, Tuple[float, float, float, float]] = {}

    for depth_mm in SUBCRESTAL_DEPTHS_MM:
        key = f"{int(depth_mm)}mm"
        if depth_mm > total_height + 1e-6:
            ridge_widths[key] = None
            buccal_cort_by_d[key] = None
            lingual_cort_by_d[key] = None
            continue

        anchor = crest_lps + depth_mm * apical_dir
        pts_bl = anchor[None, :] + u_vals[:, None] * b_hat[None, :]
        hu_bl, in_bl = _trilinear_sample_with_oob(vol, aff, pts_bl)
        if mask is not None:
            occ_bl, m_in_bl = _trilinear_sample_with_oob(mask, aff, pts_bl, is_bool_mask=True)
            in_bl = in_bl & m_in_bl
            sig_bl = np.where(in_bl, occ_bl, -1.0)
            thr_bl = 0.5
        else:
            sig_bl = np.where(in_bl, hu_bl, -np.inf)
            thr_bl = bone_thr

        if not (in_bl[u_zero_idx] and sig_bl[u_zero_idx] >= thr_bl):
            ridge_widths[key] = None
            buccal_cort_by_d[key] = None
            lingual_cort_by_d[key] = None
            continue

        # Expand lingual (negative u) and buccal (positive u) from u = 0 while inside bone.
        l_idx = u_zero_idx
        while l_idx - 1 >= 0 and in_bl[l_idx - 1] and sig_bl[l_idx - 1] >= thr_bl:
            l_idx -= 1
        if l_idx - 1 >= 0 and in_bl[l_idx - 1]:
            u_lin = _linear_crossing_pos(
                float(u_vals[l_idx - 1]), float(sig_bl[l_idx - 1]),
                float(u_vals[l_idx]), float(sig_bl[l_idx]),
                thr_bl,
            )
        else:
            u_lin = float(u_vals[l_idx])
            fov_truncated = True

        r_idx = u_zero_idx
        while r_idx + 1 < len(u_vals) and in_bl[r_idx + 1] and sig_bl[r_idx + 1] >= thr_bl:
            r_idx += 1
        if r_idx + 1 < len(u_vals) and in_bl[r_idx + 1]:
            u_buc = _linear_crossing_pos(
                float(u_vals[r_idx]), float(sig_bl[r_idx]),
                float(u_vals[r_idx + 1]), float(sig_bl[r_idx + 1]),
                thr_bl,
            )
        else:
            u_buc = float(u_vals[r_idx])
            fov_truncated = True

        width_mm = max(0.0, float(u_buc - u_lin))
        u_mid = 0.5 * (u_lin + u_buc)
        valid_lo = max(0, l_idx - 1)
        valid_hi = min(len(u_vals), r_idx + 2)
        if calibrated:
            b_cort: Optional[float] = float(
                _measure_cortical_from_boundary(
                    u_vals, hu_bl, valid_lo, valid_hi, u_buc, u_mid, cort_thr, from_buccal=True
                )
            )
            l_cort: Optional[float] = float(
                _measure_cortical_from_boundary(
                    u_vals, hu_bl, valid_lo, valid_hi, u_lin, u_mid, cort_thr, from_buccal=False
                )
            )
            slice_bounds[depth_mm] = (u_lin, u_buc, l_cort, b_cort)
        else:
            b_cort = None
            l_cort = None
            slice_bounds[depth_mm] = (u_lin, u_buc, 0.0, 0.0)

        ridge_widths[key] = float(width_mm)
        buccal_cort_by_d[key] = b_cort
        lingual_cort_by_d[key] = l_cort

    # Primary cortical plate summary: prefer 3 mm subcrestal, else shallowest valid depth.
    primary_depth: Optional[float] = None
    if 3.0 in slice_bounds:
        primary_depth = 3.0
    else:
        for d_cand in SUBCRESTAL_DEPTHS_MM:
            if d_cand in slice_bounds:
                primary_depth = d_cand
                break

    buccal_cort_summary = buccal_cort_by_d[f"{int(primary_depth)}mm"] if primary_depth is not None else None
    lingual_cort_summary = lingual_cort_by_d[f"{int(primary_depth)}mm"] if primary_depth is not None else None

    if primary_depth is None:
        warnings_vi.append(
            "Sống hàm quá thấp (< 1 mm) hoặc không liên tục; không đo được bề rộng tại các mức 1/3/5/8 mm."
        )

    # 3. Trabecular core HU statistics (strictly withheld when hu_calibrated=False).
    hu_mean: Optional[float] = None
    hu_median: Optional[float] = None
    hu_p10: Optional[float] = None
    hu_p90: Optional[float] = None
    n_samples = 0

    if calibrated:
        trab_samples: List[np.ndarray] = []
        margin_in = 1.0 * float(np.min(spacing))
        valid_depths = [d for d in sorted(slice_bounds) if d <= available_height + 1e-6 or not hazard_limited]
        if not valid_depths:
            safe_height = available_height if hazard_limited else total_height
            if safe_height > 0.0:
                valid_depths = [0.5 * safe_height]

        t_offsets = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        for d_val in valid_depths:
            if d_val in slice_bounds:
                u_lin, u_buc, l_cort, b_cort = slice_bounds[d_val]
            else:
                # Thin ridge fallback (< 1 mm safe height): probe around midpoint strictly inside safe bone.
                anchor_fb = crest_lps + d_val * apical_dir
                v_fb, in_fb = _trilinear_sample_with_oob(vol, aff, anchor_fb[None, :])
                if bool(in_fb[0]):
                    if mask is not None:
                        m_fb, m_in_fb = _trilinear_sample_with_oob(mask, aff, anchor_fb[None, :], is_bool_mask=True)
                        if bool(m_in_fb[0]) and float(m_fb[0]) >= 0.5:
                            trab_samples.append(v_fb)
                    elif float(v_fb[0]) >= bone_thr:
                        trab_samples.append(v_fb)
                continue

            width = u_buc - u_lin
            if width <= 1e-6:
                continue
            inner_lo = u_lin + l_cort
            inner_hi = u_buc - b_cort
            inner_w = inner_hi - inner_lo
            has_detected_cortex = (l_cort > 1e-6) or (b_cort > 1e-6)
            if has_detected_cortex and inner_w > 0.25:
                pad = min(margin_in, 0.25 * inner_w)
                sample_lo = inner_lo + pad
                sample_hi = inner_hi - pad
            else:
                # Uniform dense cortical bone (D1/D2) or sub-threshold outer shell (D4):
                # sample strictly central 35% core to avoid peripheral cortical bleed.
                sample_lo = u_lin + 0.325 * width
                sample_hi = u_buc - 0.325 * width

            n_u = max(3, int(math.ceil((sample_hi - sample_lo) / max(0.25, w_step))) + 1)
            n_u = min(65, n_u)
            u_core = np.linspace(sample_lo, sample_hi, n_u, dtype=np.float64)
            anchor = crest_lps + d_val * apical_dir
            grid_pts = (
                anchor[None, None, :]
                + t_offsets[:, None, None] * t_hat[None, None, :]
                + u_core[None, :, None] * b_hat[None, None, :]
            )
            g_hu, g_in = _trilinear_sample_with_oob(vol, aff, grid_pts)
            if mask is not None:
                g_occ, g_m_in = _trilinear_sample_with_oob(mask, aff, grid_pts, is_bool_mask=True)
                keep = g_in & g_m_in & (g_occ >= 0.5)
            else:
                keep = g_in & (g_hu >= bone_thr)
            if np.any(keep):
                trab_samples.append(g_hu[keep])

        if trab_samples:
            all_hu = np.concatenate(trab_samples)
            hu_mean = float(np.mean(all_hu))
            hu_median = float(np.median(all_hu))
            hu_p10 = float(np.percentile(all_hu, 10.0))
            hu_p90 = float(np.percentile(all_hu, 90.0))
            n_samples = int(all_hu.size)
            if (hu_p90 - hu_p10) > 400.0:
                warnings_vi.append("Vùng xương xốp không đồng nhất (P90 - P10 > 400 HU); cần bác sĩ đánh giá thêm.")
        else:
            warnings_vi.append("Không lấy đủ mẫu vùng xương xốp bên trong sống hàm.")

    misch_class = _classify_misch(hu_mean, calibrated)

    if hazard_limited:
        warnings_vi.append(
            f"Chiều cao xương khả dụng bị giới hạn bởi cấu trúc nguy hiểm (trừ lề an toàn {haz_margin:.1f} mm)."
        )
    if fov_truncated:
        warnings_vi.append("Tia khảo sát xương chạm biên FOV; số đo hình thái có thể chưa đầy đủ.")

    return BoneSiteProfile(
        site_center_lps_mm=_to_vec3_tuple(center),
        crest_lps_mm=_to_vec3_tuple(crest_lps),
        arch_tangent_lps=_to_vec3_tuple(t_hat),
        buccal_normal_lps=_to_vec3_tuple(b_hat),
        occlusal_normal_lps=_to_vec3_tuple(o_hat),
        ridge_widths_mm=ridge_widths,
        total_bone_height_mm=float(total_height),
        available_bone_height_mm=float(available_height),
        hazard_limited=bool(hazard_limited),
        hazard_safety_margin_mm=float(haz_margin),
        min_hazard_distance_mm=min_haz_dist,
        buccal_cortical_thickness_mm=buccal_cort_summary,
        lingual_cortical_thickness_mm=lingual_cort_summary,
        buccal_cortical_by_depth_mm=buccal_cort_by_d,
        lingual_cortical_by_depth_mm=lingual_cort_by_d,
        trabecular_hu_mean=hu_mean,
        trabecular_hu_median=hu_median,
        trabecular_hu_p10=hu_p10,
        trabecular_hu_p90=hu_p90,
        trabecular_sample_count=n_samples,
        cortical_threshold_hu=float(cort_thr),
        hu_calibrated=calibrated,
        misch_class=misch_class,
        fov_truncated=bool(fov_truncated),
        warnings_vi=tuple(warnings_vi),
    )
