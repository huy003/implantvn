"""S3-AI-10: AI segmentation mask -> IAN canal centerline / anterior-loop &
maxillary sinus floor Residual Bone Height (RBH) extractors.

Pure Python / NumPy / SciPy (Python 3.9+ AST clean; zero Qt / VTK / network imports).
All coordinates, vectors, and surfaces are strictly in ``CBCT_LPS`` (mm).
LPS <-> RAS conversion is forbidden here (belongs exclusively in ``ivn.frames``).

- Clinical safety & provenance invariants:
  - Prototype / research draft-AI output only: every result strictly carries
    ``draft_ai=True`` and ``clinician_approval_required=True``.
  - RBH is ALWAYS measured through ``maxilla_bone_mask`` from the crestal bone
    surface to the bony sinus floor facing ``sinus_mask`` (NEVER to the air lumen
    when thickened Schneiderian mucosa is present, matching ``ivn.sinus``).
  - Fail closed (``AnatomyExtractionError``) on invalid/non-rigid/degenerate affines,
    empty or malformed masks, NaN/Inf, bool inputs, or out-of-bounds arch stations.
  - Strictly zero-PHI / zero-F06 JSON-serializable ``to_dict()`` outputs.

Algorithmic & preset references (clean-room, zero GPL/BSR binary code copied):
- BSR observed canal radius (1.25 mm = example Nerve 0 width 2.5 mm / 2):
  ``config/presets/canal_bsr_observed.json`` (``preset_source="bsr_observed"``,
  BS-LS-0161-en Rev 3, p. 76).
- BSR implant-nerve safety margin (2.0 mm): ``CImplantValidator`` default
  (``!0x140b2ade0``, used in ``!0x140b2eb30``), documented in ``R_B_registration_safety_L3.md``
  and ``ALGORITHM_TRANSFER_MATRIX.csv`` (B07, B10).
- ImplantVN synthetic sinus error budget reference (0.5 mm — NOT BSR-observed; BSR K5/H03
  has no sinus class/threshold): ``config/presets/sinus_bsr_observed.json``
  (``preset_source="ivn_synthetic_check"``, ``requires_doctor_confirmation=true``).
- BSR spline comparison (uniform alpha=0 vs ImplantVN default centripetal alpha=0.5):
  ``ivn.canal.CanalPath`` and ``ALGORITHM_TRANSFER_MATRIX.csv`` (C01-C03).
- BSR side-assignment lesson (R-28): avoids BSR ``14077c100`` naive ``x >= 0.5*W`` by
  anchoring midline to ``mandible_mask`` centroid / bilateral midpoint / FOV center.
- OSS ``dentistry-implant-planner@4934dc0`` (MIT): ``dentistry/plan_safety.py``
  (``SAFETY_MARGIN_MM=2.0``, ``MODEL_INWARD_P95_MM=0.46``, ``GAP_DISQUALIFIES_MM=3.0``),
  ``dentistry/plan_metrics.py`` (interior break vs terminal mental foramen), and
  ``dentistry/ridge.py`` (``FOV_LIMITED`` sinus truncation check via ``ivn.bone_audit``).
- OSS ``Dental-CBCT-Viewer@3251032`` (MIT): ``src/core/safety.ts``, ``src/types/dicom.ts``,
  and ``src/core/guideValidate.ts`` (segment-to-polyline clearance; reference margins
  ``nerveMm=2.0``, ``sinusMm=1.0``, default marker radii ``nerve=1.5``, ``sinus=1.0``).
- OSS ``SlicerDentalSegmentator@90e1ecc`` (Apache-2.0): ``Segment_5`` (``"Mandibular canal"``)
  is not destructively island-filtered in ``_postProcessSegments``; ``min_voxels`` only skips
  specks during tracing without mutating input masks.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage

from .bone_audit import audit_sinus_fov
from .geom.grid import LabelMap

# Deprecated IAN import path. All centerline extraction lives in ivn.canal.
from .canal import (
    ANTERIOR_LOOP_THRESHOLD_MM,
    AnatomyExtractionError,
    BSR_OBSERVED_CANAL_RADIUS_MM,
    BSR_SAFETY_MARGIN_MM,
    IANCanalResult,
    IANExtractionReport,
    OSS_CANAL_GAP_DISQUALIFIES_MM,
    OSS_IAN_INWARD_P95_MM,
    _ALLOWED_SIDES,
    _canonical_metric_spacing,
    _clean_float,
    _guard_payload,
    _ijk_to_lps,
    _mask_contains_bool,
    _resolve_anatomical_axes,
    _snap_axis_vec3,
    _tight_bbox_kji,
    _tuple3,
    _unpack_mask_3d,
    _validate_affine_lps,
    _validate_draft_ai_invariants,
    _validate_enum_str,
    _validate_positive_float,
    _validate_positive_int,
    _validate_warnings_tuple,
    extract_ian_canals_from_mask,
)

__all__ = [
    "ANTERIOR_LOOP_THRESHOLD_MM",
    "BSR_OBSERVED_CANAL_RADIUS_MM",
    "BSR_SAFETY_MARGIN_MM",
    "OSS_CANAL_GAP_DISQUALIFIES_MM",
    "OSS_IAN_INWARD_P95_MM",
    "SINUS_ERROR_BUDGET_REF_MM",
    "RBH_CRESTAL_MIN_MM",
    "RBH_STANDARD_MIN_MM",
    "PROTOCOL_STANDARD_IMPLANT",
    "PROTOCOL_CRESTAL_SINUS_LIFT",
    "PROTOCOL_LATERAL_WINDOW_SINUS_LIFT",
    "PROTOCOL_NO_SINUS_OVERLYING",
    "PROTOCOL_NO_SUBANTRAL_BONE",
    "AnatomyExtractionError",
    "IANCanalResult",
    "IANExtractionReport",
    "SinusFloorRBHStation",
    "SinusFloorRBHProfile",
    "classify_rbh_protocol_hint",
    "extract_ian_canals_from_mask",
    "extract_sinus_floor_rbh_profile",
]

# Surgical protocol hint boundaries & BSR/OSS reference constants (mm).
# All outputs remain draft_ai=True and require clinician confirmation before use.
SINUS_ERROR_BUDGET_REF_MM: float = 0.5  # ivn_synthetic_check in config/presets/sinus_bsr_observed.json (NOT BSR)
RBH_STANDARD_MIN_MM: float = 8.0
RBH_CRESTAL_MIN_MM: float = 4.0

PROTOCOL_STANDARD_IMPLANT: str = "standard_implant_candidate"
PROTOCOL_CRESTAL_SINUS_LIFT: str = "crestal_sinus_lift_candidate"
PROTOCOL_LATERAL_WINDOW_SINUS_LIFT: str = "lateral_window_sinus_lift_candidate"
PROTOCOL_NO_SINUS_OVERLYING: str = "no_sinus_overlying"
PROTOCOL_NO_SUBANTRAL_BONE: str = "no_subantral_bone_detected"

_FOV_INDEX_EPS: float = 1e-6
_IJK_SNAP_EPS: float = 1e-9
_TRI_TIE_EPS: float = 1e-12
_TRI_ISO_THR: float = 0.5 - _TRI_TIE_EPS
_RAY_CROSSING_SNAP_MM: float = 1e-10
_MIDLINE_TIE_EPS: float = 1e-9
_MAX_COORD_ABS_MM: float = 1e9
_MAX_RAY_STEPS: int = 200_000
_BISECT_ITERS: int = 64
_INFERIOR_NORMAL_MAX_DOT: float = -0.5  # outward normal within 60 deg of -occlusal_up

_ALLOWED_PROTOCOL_HINTS: FrozenSet[str] = frozenset(
    {
        PROTOCOL_STANDARD_IMPLANT,
        PROTOCOL_CRESTAL_SINUS_LIFT,
        PROTOCOL_LATERAL_WINDOW_SINUS_LIFT,
        PROTOCOL_NO_SINUS_OVERLYING,
        PROTOCOL_NO_SUBANTRAL_BONE,
    }
)
_ALLOWED_FOV_FACES: FrozenSet[str] = frozenset(
    {"k_min", "k_max", "j_min", "j_max", "i_min", "i_max"}
)

def _validate_stations_nx3(stations: object, name: str = "arch_stations_lps") -> np.ndarray:
    if stations is None or isinstance(stations, (str, bytes, bytearray, Mapping)):
        raise AnatomyExtractionError(f"{name}: cần mảng tọa độ shape (M, 3)")
    if _mask_contains_bool(stations):
        raise AnatomyExtractionError(f"{name}: không nhận giá trị bool")
    try:
        raw = np.asarray(stations)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnatomyExtractionError(f"{name}: không chuyển được thành mảng số") from exc
    if raw.dtype.kind not in "iuf" or raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1:
        raise AnatomyExtractionError(f"{name}: cần shape (M>=1, 3), nhận {raw.shape}")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise AnatomyExtractionError(f"{name}: chứa giá trị NaN/Inf")
    if float(np.max(np.abs(arr))) > _MAX_COORD_ABS_MM:
        raise AnatomyExtractionError(f"{name}: tọa độ vượt giới hạn an toàn số học")
    return arr


def _lps_to_ijk_from_affine(
    points_lps: np.ndarray, aff: np.ndarray, spacing_xyz: np.ndarray
) -> np.ndarray:
    """Convert ``(N, 3)`` LPS coordinates to ``(i, j, k)`` via orthonormal columns (reduced cancellation)."""
    rot_cols = aff[:3, :3] / spacing_xyz[None, :]
    return ((points_lps - aff[:3, 3][None, :]) @ rot_cols) / spacing_xyz[None, :]


def _snap_ijk_half_int(ijk: np.ndarray) -> np.ndarray:
    """Snap near-integer / near-half-integer voxel coordinates deterministically."""
    half = 0.5 * np.rint(2.0 * ijk)
    return np.where(np.abs(ijk - half) <= _IJK_SNAP_EPS, half, ijk)


def _validate_fov_faces_tuple(faces: object) -> None:
    if type(faces) is not tuple:
        raise AnatomyExtractionError("sinus_fov_touched_faces: phải là tuple")
    for face in faces:
        _validate_enum_str(face, _ALLOWED_FOV_FACES, "sinus_fov_touched_faces")


@dataclass(frozen=True)
class SinusFloorRBHStation:
    """Per-station Residual Bone Height (RBH) measurement and draft surgical protocol hint."""

    station_index: int
    arch_station_lps: Tuple[float, float, float]
    side: str
    crest_point_lps: Optional[Tuple[float, float, float]]
    sinus_floor_point_lps: Optional[Tuple[float, float, float]]
    sinus_lumen_entry_lps: Optional[Tuple[float, float, float]]
    mucosa_gap_mm: Optional[float]
    rbh_mm: Optional[float]
    protocol_hint: str
    lateral_window_qc_recommended: bool
    fov_truncated: bool = False
    warnings: Tuple[str, ...] = ()
    frame: str = "CBCT_LPS"
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def _validate_self(self) -> None:
        _validate_draft_ai_invariants(
            draft_ai=self.draft_ai,
            clinician_approval_required=self.clinician_approval_required,
            frame=self.frame,
        )
        _validate_enum_str(self.side, _ALLOWED_SIDES, "side")
        _validate_enum_str(self.protocol_hint, _ALLOWED_PROTOCOL_HINTS, "protocol_hint")
        _validate_warnings_tuple(self.warnings)

    def __post_init__(self) -> None:
        self._validate_self()

    def to_dict(self) -> Dict[str, Any]:
        self._validate_self()
        payload: Dict[str, Any] = {
            "station_index": int(self.station_index),
            "arch_station_lps": list(self.arch_station_lps),
            "side": self.side,
            "crest_point_lps": None if self.crest_point_lps is None else list(self.crest_point_lps),
            "sinus_floor_point_lps": (
                None if self.sinus_floor_point_lps is None else list(self.sinus_floor_point_lps)
            ),
            "sinus_lumen_entry_lps": (
                None if self.sinus_lumen_entry_lps is None else list(self.sinus_lumen_entry_lps)
            ),
            "mucosa_gap_mm": None if self.mucosa_gap_mm is None else float(self.mucosa_gap_mm),
            "rbh_mm": None if self.rbh_mm is None else float(self.rbh_mm),
            "protocol_hint": self.protocol_hint,
            "lateral_window_qc_recommended": bool(self.lateral_window_qc_recommended),
            "fov_truncated": bool(self.fov_truncated),
            "warnings": list(self.warnings),
            "frame": self.frame,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        return _guard_payload(payload)


@dataclass(frozen=True)
class SinusFloorRBHProfile:
    """Bilateral maxillary sinus floor contour and arch-station RBH profile."""

    stations: Tuple[SinusFloorRBHStation, ...]
    left_floor_points_lps: Tuple[Tuple[float, float, float], ...]
    right_floor_points_lps: Tuple[Tuple[float, float, float], ...]
    left_floor_point_count_total: int
    right_floor_point_count_total: int
    floor_points_subsampled: bool
    occlusal_up_lps: Tuple[float, float, float]
    voxel_spacing_mm: Tuple[float, float, float]
    measured_station_count: int
    min_rbh_mm: Optional[float]
    lateral_window_station_count: int
    crestal_lift_station_count: int
    standard_station_count: int
    sinus_fov_truncated: bool = False
    sinus_fov_touched_faces: Tuple[str, ...] = ()
    sinus_error_budget_ref_mm: float = SINUS_ERROR_BUDGET_REF_MM
    warnings: Tuple[str, ...] = ()
    frame: str = "CBCT_LPS"
    source: str = "from_mask"
    draft_ai: bool = True
    clinician_approval_required: bool = True

    def _validate_self(self) -> None:
        _validate_draft_ai_invariants(
            draft_ai=self.draft_ai,
            clinician_approval_required=self.clinician_approval_required,
            frame=self.frame,
            source=self.source,
            require_source=True,
        )
        if type(self.stations) is not tuple or any(
            type(st) is not SinusFloorRBHStation for st in self.stations
        ):
            raise AnatomyExtractionError("stations: phải là tuple SinusFloorRBHStation")
        _validate_fov_faces_tuple(self.sinus_fov_touched_faces)
        _validate_warnings_tuple(self.warnings)

    def __post_init__(self) -> None:
        self._validate_self()

    def to_dict(self) -> Dict[str, Any]:
        self._validate_self()
        payload: Dict[str, Any] = {
            "stations": [st.to_dict() for st in self.stations],
            "left_floor_points_lps": [list(p) for p in self.left_floor_points_lps],
            "right_floor_points_lps": [list(p) for p in self.right_floor_points_lps],
            "left_floor_point_count_total": int(self.left_floor_point_count_total),
            "right_floor_point_count_total": int(self.right_floor_point_count_total),
            "floor_points_subsampled": bool(self.floor_points_subsampled),
            "occlusal_up_lps": list(self.occlusal_up_lps),
            "voxel_spacing_mm": list(self.voxel_spacing_mm),
            "measured_station_count": int(self.measured_station_count),
            "min_rbh_mm": None if self.min_rbh_mm is None else float(self.min_rbh_mm),
            "lateral_window_station_count": int(self.lateral_window_station_count),
            "crestal_lift_station_count": int(self.crestal_lift_station_count),
            "standard_station_count": int(self.standard_station_count),
            "sinus_fov_truncated": bool(self.sinus_fov_truncated),
            "sinus_fov_touched_faces": list(self.sinus_fov_touched_faces),
            "sinus_error_budget_ref_mm": float(self.sinus_error_budget_ref_mm),
            "warnings": list(self.warnings),
            "frame": self.frame,
            "source": self.source,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        total_pts = len(self.left_floor_points_lps) + len(self.right_floor_points_lps)
        max_nodes = max(10_000, 16 * total_pts + 64 * len(self.stations) + 512)
        return _guard_payload(payload, max_nodes=max_nodes)


# ---------------------------------------------------------------------------
# 2. Maxillary Sinus Floor Contour & Residual Bone Height (RBH) Profiler
# ---------------------------------------------------------------------------


def classify_rbh_protocol_hint(rbh_mm: float) -> str:
    """Classify draft surgical protocol hint from bony Residual Bone Height (mm).

    - ``rbh_mm >= 8.0``: ``"standard_implant_candidate"``
    - ``4.0 <= rbh_mm < 8.0``: ``"crestal_sinus_lift_candidate"``
    - ``rbh_mm < 4.0``: ``"lateral_window_sinus_lift_candidate"``
    """
    val = _validate_positive_float(rbh_mm, "rbh_mm", allow_zero=True)
    if val >= RBH_STANDARD_MIN_MM:
        return PROTOCOL_STANDARD_IMPLANT
    if val >= RBH_CRESTAL_MIN_MM:
        return PROTOCOL_CRESTAL_SINUS_LIFT
    return PROTOCOL_LATERAL_WINDOW_SINUS_LIFT


def _sample_mask_trilinear_batch(mask: np.ndarray, ijk: np.ndarray) -> np.ndarray:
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
    wi, wj, wk = ii - i0, jj - j0, kk - k0
    w0i, w0j, w0k = 1.0 - wi, 1.0 - wj, 1.0 - wk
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


def _sample_mask_trilinear_scalar(mask: np.ndarray, ijk: np.ndarray) -> float:
    return float(_sample_mask_trilinear_batch(mask, ijk[None, :])[0])


def _sample_mask_nearest_batch(mask: np.ndarray, ijk: np.ndarray) -> np.ndarray:
    nk, nj, ni = mask.shape
    ijk_s = _snap_ijk_half_int(ijk)
    ii = np.clip(np.floor(ijk_s[:, 0] + 0.5).astype(np.intp), 0, ni - 1)
    jj = np.clip(np.floor(ijk_s[:, 1] + 0.5).astype(np.intp), 0, nj - 1)
    kk = np.clip(np.floor(ijk_s[:, 2] + 0.5).astype(np.intp), 0, nk - 1)
    return mask[kk, jj, ii]


def _refine_crossing(
    mask: np.ndarray,
    origin_ijk: np.ndarray,
    d_ijk: np.ndarray,
    w_lo: float,
    w_hi: float,
    *,
    rising: bool,
) -> float:
    lo = float(w_lo)
    hi = float(w_hi)
    for _ in range(_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        if mid == lo or mid == hi:
            break
        val = _sample_mask_trilinear_scalar(mask, origin_ijk + mid * d_ijk)
        if rising:
            if val >= _TRI_ISO_THR:
                hi = mid
            else:
                lo = mid
        else:
            if val >= _TRI_ISO_THR:
                lo = mid
            else:
                hi = mid
    return 0.5 * (lo + hi)


def _resolve_rbh_crossing_value(rbh_mm: float) -> float:
    """Snap sub-1e-10 mm float64 affine/bisection uncertainty at exact protocol boundaries."""
    val = float(rbh_mm)
    for boundary in (RBH_STANDARD_MIN_MM, RBH_CRESTAL_MIN_MM):
        if abs(val - boundary) <= _RAY_CROSSING_SNAP_MM:
            return boundary
    return val


def _find_contiguous_segments(
    ws: np.ndarray,
    vals_tri: np.ndarray,
    in_flag: np.ndarray,
    mask: np.ndarray,
    origin_ijk: np.ndarray,
    d_ijk: np.ndarray,
    *,
    use_trilinear_refine: bool,
) -> List[Tuple[float, float]]:
    if not bool(in_flag.any()):
        return []
    padded = np.concatenate(([False], in_flag, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1) - 1
    segs: List[Tuple[float, float]] = []
    n_pts = int(ws.shape[0])
    for s_idx, e_idx in zip(starts, ends):
        if (
            use_trilinear_refine
            and s_idx > 0
            and float(vals_tri[s_idx]) >= _TRI_ISO_THR
            and float(vals_tri[s_idx - 1]) < _TRI_ISO_THR
        ):
            w_start = _refine_crossing(mask, origin_ijk, d_ijk, float(ws[s_idx - 1]), float(ws[s_idx]), rising=True)
        else:
            w_start = float(ws[s_idx])
        if (
            use_trilinear_refine
            and e_idx + 1 < n_pts
            and float(vals_tri[e_idx]) >= _TRI_ISO_THR
            and float(vals_tri[e_idx + 1]) < _TRI_ISO_THR
        ):
            w_end = _refine_crossing(mask, origin_ijk, d_ijk, float(ws[e_idx]), float(ws[e_idx + 1]), rising=False)
        else:
            w_end = float(ws[e_idx])
        if w_end >= w_start:
            segs.append((w_start, w_end))
    return segs


def _ray_fov_slab(
    origin_ijk: np.ndarray,
    d_ijk: np.ndarray,
    shape_kji: Tuple[int, int, int],
) -> Tuple[float, float]:
    nk, nj, ni = shape_kji
    hi_bounds = (float(ni - 1), float(nj - 1), float(nk - 1))
    w_min = -math.inf
    w_max = math.inf
    for dim in range(3):
        orig = float(origin_ijk[dim])
        dd = float(d_ijk[dim])
        hi = hi_bounds[dim]
        if abs(dd) < 1e-12:
            if orig < -_FOV_INDEX_EPS or orig > hi + _FOV_INDEX_EPS:
                raise AnatomyExtractionError("tia đo RBH nằm ngoài FOV thể tích")
        else:
            t1 = (0.0 - orig) / dd
            t2 = (hi - orig) / dd
            w_min = max(w_min, min(t1, t2))
            w_max = min(w_max, max(t1, t2))
    if not (math.isfinite(w_min) and math.isfinite(w_max) and w_max >= w_min - _FOV_INDEX_EPS):
        raise AnatomyExtractionError("tia đo RBH không cắt FOV thể tích")
    return w_min, w_max


def _subsample_points(
    pts_lps: np.ndarray, max_points: int
) -> Tuple[Tuple[Tuple[float, float, float], ...], int, bool]:
    total = int(pts_lps.shape[0])
    if total == 0:
        return (), 0, False
    if total <= max_points:
        return tuple(_tuple3(p) for p in pts_lps), total, False
    idx = np.linspace(0, total - 1, max_points, dtype=np.int64)
    return tuple(_tuple3(pts_lps[i]) for i in idx), total, True


def _extract_inferior_sinus_floor_points(
    sinus_bool: np.ndarray,
    aff: np.ndarray,
    spacing_xyz: np.ndarray,
    up_hat: np.ndarray,
    ant_hat: np.ndarray,
    left_hat: np.ndarray,
    midline_ijk: np.ndarray,
    *,
    min_sinus_voxels: int,
    max_floor_points_per_side: int,
) -> Tuple[
    Tuple[Tuple[float, float, float], ...],
    Tuple[Tuple[float, float, float], ...],
    int,
    int,
    bool,
    np.ndarray,
    int,
]:
    """Extract bilateral inferior sinus floor surface points (SE(3)-equivariant).

    Also returns ``(eligible_sinus_bool, rejected_sinus_voxels)`` so RBH ray-casting
    enforces the exact same component eligibility without mutating the caller's mask.
    """
    struct6 = ndimage.generate_binary_structure(3, 1)
    struct26 = np.ones((3, 3, 3), dtype=np.int8)
    bb = _tight_bbox_kji(sinus_bool)
    if bb is None:
        raise AnatomyExtractionError("sinus_mask: mask rỗng — fail closed")
    k0, k1, j0, j1, i0, i1 = bb
    sub_full = sinus_bool[k0:k1, j0:j1, i0:i1]
    labeled, n_comp = ndimage.label(sub_full, structure=struct26)
    if n_comp == 0:
        raise AnatomyExtractionError("sinus_mask: không có thành phần xoang hợp lệ")
    counts = np.bincount(labeled.ravel())[1:]
    valid_labels = [idx + 1 for idx, cnt in enumerate(counts) if int(cnt) >= min_sinus_voxels]
    if not valid_labels:
        raise AnatomyExtractionError(
            f"sinus_mask: không có thành phần xoang nào đạt min_sinus_voxels={min_sinus_voxels}"
        )
    rejected_sinus_voxels = int(sum(int(cnt) for cnt in counts if int(cnt) < min_sinus_voxels))

    eligible_sinus_bool = np.zeros(sinus_bool.shape, dtype=bool)
    if len(valid_labels) == int(n_comp):
        eligible_sinus_bool[k0:k1, j0:j1, i0:i1] = sub_full
    else:
        eligible_sinus_bool[k0:k1, j0:j1, i0:i1] = np.isin(labeled, valid_labels)

    metric_spacing, _metric_scale = _canonical_metric_spacing(spacing_xyz)
    mx, my, mz = float(metric_spacing[0]), float(metric_spacing[1]), float(metric_spacing[2])
    rot_cols = aff[:3, :3] / spacing_xyz[None, :]
    up_hat_ijk = _snap_axis_vec3(rot_cols.T @ up_hat)
    ant_hat_ijk = _snap_axis_vec3(rot_cols.T @ ant_hat)
    left_hat_ijk = _snap_axis_vec3(rot_cols.T @ left_hat)
    objs = ndimage.find_objects(labeled)

    # Pre-compute centroids in intrinsic voxel index space (SE(3)-invariant).
    comp_infos: List[Tuple[int, np.ndarray, Tuple[slice, slice, slice]]] = []
    for lbl in valid_labels:
        sl = objs[lbl - 1]
        if sl is None:
            continue
        sk, sj, si = sl
        ck, cj, ci = np.nonzero(labeled[sk, sj, si] == lbl)
        cijk = np.column_stack(
            (ci + i0 + si.start, cj + j0 + sj.start, ck + k0 + sk.start)
        ).astype(np.float64)
        cent_ijk = np.mean(cijk, axis=0)
        comp_infos.append((lbl, cent_ijk, sl))

    left_ijk_list: List[np.ndarray] = []
    right_ijk_list: List[np.ndarray] = []

    for lbl, cent_ijk, (sk, sj, si) in comp_infos:
        comp_sub = labeled[sk, sj, si] == lbl
        pad = 1
        sub_pad = np.pad(comp_sub, pad, mode="constant", constant_values=False)
        eroded = ndimage.binary_erosion(sub_pad, structure=struct6, border_value=0)
        surface = sub_pad & (~eroded)
        if not bool(surface.any()):
            continue

        # Canonical normalized signed distance transform gives bit-identical outward normals.
        edt_in = ndimage.distance_transform_edt(sub_pad, sampling=(mz, my, mx))
        edt_out = ndimage.distance_transform_edt(~sub_pad, sampling=(mz, my, mx))
        sdt = edt_out - edt_in
        gk, gj, gi = np.gradient(sdt, mz, my, mx)

        sk_idx, sj_idx, si_idx = np.nonzero(surface)
        n_ijk = np.column_stack(
            (gi[sk_idx, sj_idx, si_idx], gj[sk_idx, sj_idx, si_idx], gk[sk_idx, sj_idx, si_idx])
        )
        n_norm = np.linalg.norm(n_ijk, axis=1)
        valid_n = n_norm > 1e-12
        if not bool(valid_n.any()):
            continue
        n_unit_ijk = n_ijk[valid_n] / n_norm[valid_n, None]
        dot_up = n_unit_ijk @ up_hat_ijk
        inferior_sel = dot_up <= _INFERIOR_NORMAL_MAX_DOT
        if not bool(inferior_sel.any()):
            continue

        f_k = sk_idx[valid_n][inferior_sel] - pad + k0 + sk.start
        f_j = sj_idx[valid_n][inferior_sel] - pad + j0 + sj.start
        f_i = si_idx[valid_n][inferior_sel] - pad + i0 + si.start
        floor_ijk = np.column_stack((f_i, f_j, f_k)).astype(np.float64)

        if len(comp_infos) == 1:
            # Handle rare single merged bilateral sinus mask with deterministic tie rule in intrinsic frame.
            signed = ((floor_ijk - midline_ijk[None, :]) * metric_spacing[None, :]) @ left_hat_ijk
            left_sel = signed >= -_MIDLINE_TIE_EPS
            if bool(np.any(left_sel)):
                left_ijk_list.append(floor_ijk[left_sel])
            if bool(np.any(~left_sel)):
                right_ijk_list.append(floor_ijk[~left_sel])
        else:
            signed_c = float(np.dot((cent_ijk - midline_ijk) * metric_spacing, left_hat_ijk))
            if signed_c < -1e-3:
                right_ijk_list.append(floor_ijk)
            else:
                left_ijk_list.append(floor_ijk)

    def _order_and_stack(chunks: List[np.ndarray]) -> np.ndarray:
        if not chunks:
            return np.empty((0, 3), dtype=np.float64)
        ijk_all = np.vstack(chunks)
        # Order purely in intrinsic voxel metric so lexsort tie-breaks are SE(3)-invariant.
        rel = (ijk_all - np.mean(ijk_all, axis=0)[None, :]) * metric_spacing[None, :]
        key_a = np.round(rel @ ant_hat_ijk, 6)
        key_l = np.round(rel @ left_hat_ijk, 6)
        key_u = np.round(rel @ up_hat_ijk, 6)
        order = np.lexsort((key_u, key_l, key_a))
        return _ijk_to_lps(ijk_all[order], aff)

    left_arr = _order_and_stack(left_ijk_list)
    right_arr = _order_and_stack(right_ijk_list)
    left_t, left_total, left_sub = _subsample_points(left_arr, max_floor_points_per_side)
    right_t, right_total, right_sub = _subsample_points(right_arr, max_floor_points_per_side)
    return (
        left_t,
        right_t,
        left_total,
        right_total,
        (left_sub or right_sub),
        eligible_sinus_bool,
        rejected_sinus_voxels,
    )


def extract_sinus_floor_rbh_profile(
    sinus_mask: np.ndarray,
    maxilla_bone_mask: np.ndarray,
    affine_lps: np.ndarray,
    arch_stations_lps: np.ndarray,
    occlusal_up_lps: Optional[Sequence[float]] = None,
    *,
    anterior_dir_lps: Optional[Sequence[float]] = None,
    right_to_left_lps: Optional[Sequence[float]] = None,
    min_sinus_voxels: int = 20,
    max_floor_points_per_side: int = 500,
    ray_step_mm: Optional[float] = None,
) -> SinusFloorRBHProfile:
    """Extract bilateral inferior maxillary sinus floor points and per-station RBH profile.

    RBH is measured strictly through ``maxilla_bone_mask`` from the crestal bone
    surface to the bony sinus floor beneath ``sinus_mask`` (never extending through
    thickened Schneiderian mucosa into the air lumen). Any omitted anatomical axis
    is derived from ``affine_lps`` (zero world-axis fallbacks). Every station carries
    ``draft_ai=True`` and ``clinician_approval_required=True``.
    """
    aff, inv_aff, spacing_xyz = _validate_affine_lps(affine_lps, "affine_lps")
    min_vox = _validate_positive_int(min_sinus_voxels, "min_sinus_voxels")
    max_pts = _validate_positive_int(max_floor_points_per_side, "max_floor_points_per_side")
    up_hat, ant_hat, left_hat = _resolve_anatomical_axes(
        aff, occlusal_up_lps, anterior_dir_lps, right_to_left_lps
    )

    sinus_bool, _ = _unpack_mask_3d(sinus_mask, aff, "sinus_mask", allow_empty=False)
    bone_bool, _ = _unpack_mask_3d(maxilla_bone_mask, aff, "maxilla_bone_mask", allow_empty=False)
    if sinus_bool.shape != bone_bool.shape:
        raise AnatomyExtractionError(
            f"sinus_mask shape {sinus_bool.shape} khác maxilla_bone_mask shape {bone_bool.shape}"
        )

    stations_arr = _validate_stations_nx3(arch_stations_lps, "arch_stations_lps")
    stations_ijk = _snap_ijk_half_int(_lps_to_ijk_from_affine(stations_arr, aff, spacing_xyz))
    nk, nj, ni = bone_bool.shape
    max_ijk = np.array([float(ni - 1), float(nj - 1), float(nk - 1)], dtype=np.float64)
    if bool(np.any(stations_ijk < -_FOV_INDEX_EPS)) or bool(np.any(stations_ijk > max_ijk + _FOV_INDEX_EPS)):
        raise AnatomyExtractionError(
            "arch_stations_lps: tồn tại trạm nằm ngoài giới hạn FOV của thể tích — fail closed"
        )

    # Audit sinus mask FOV truncation on the full uncropped input grid (ivn.bone_audit / ridge.py).
    sinus_fov = audit_sinus_fov(LabelMap(sinus_bool, aff))
    sinus_fov_truncated = bool(sinus_fov.truncated)
    sinus_fov_faces = tuple(str(f) for f in sinus_fov.touched_faces)

    # Anchor midline using maxilla bone centroid in intrinsic voxel index space (R-28).
    bk, bj, bi = np.nonzero(bone_bool)
    bone_ijk = np.column_stack((bi, bj, bk)).astype(np.float64)
    midline_ijk = np.mean(bone_ijk, axis=0)
    rot_cols = aff[:3, :3] / spacing_xyz[None, :]
    up_hat_ijk = _snap_axis_vec3(rot_cols.T @ up_hat)
    left_hat_ijk = _snap_axis_vec3(rot_cols.T @ left_hat)
    metric_spacing, metric_scale = _canonical_metric_spacing(spacing_xyz)

    (
        left_floor,
        right_floor,
        left_total,
        right_total,
        subsampled,
        eligible_sinus_bool,
        rejected_sinus_voxels,
    ) = _extract_inferior_sinus_floor_points(
        sinus_bool,
        aff,
        spacing_xyz,
        up_hat,
        ant_hat,
        left_hat,
        midline_ijk,
        min_sinus_voxels=min_vox,
        max_floor_points_per_side=max_pts,
    )

    sp_min = float(spacing_xyz.min())
    sp_max = float(spacing_xyz.max())
    dw = (
        min(0.25 * sp_min, 0.1)
        if ray_step_mm is None
        else _validate_positive_float(ray_step_mm, "ray_step_mm")
    )
    d_ijk = up_hat_ijk / spacing_xyz

    station_results: List[SinusFloorRBHStation] = []
    profile_warnings: List[str] = []
    if sinus_fov_truncated:
        profile_warnings.append(
            "Mask xoang chạm biên FOV ảnh CBCT; cần kiểm tra biên cắt trước khi tin RBH."
        )
    if rejected_sinus_voxels > 0:
        profile_warnings.append(
            "Đã loại đảo xoang nhỏ hơn ngưỡng voxel tối thiểu khỏi đường sàn và RBH; cần bác sĩ kiểm tra."
        )
    measured_rbh_values: List[float] = []
    n_lat = 0
    n_crestal = 0
    n_std = 0

    for idx in range(stations_arr.shape[0]):
        p_lps = stations_arr[idx]
        p_ijk = stations_ijk[idx]
        signed_side = float(np.dot((p_ijk - midline_ijk) * metric_spacing * metric_scale, left_hat_ijk))
        side = "left" if signed_side > 1e-3 else ("right" if signed_side < -1e-3 else "midline")
        w_min, w_max = _ray_fov_slab(p_ijk, d_ijk, (nk, nj, ni))
        span = max(0.0, w_max - w_min)
        n_steps = max(2, int(math.ceil(span / max(dw, 1e-6))) + 1)
        if n_steps > _MAX_RAY_STEPS:
            raise AnatomyExtractionError("ray_step_mm quá nhỏ — vượt giới hạn số mẫu tia đo RBH")
        ws = np.linspace(w_min, w_max, n_steps, dtype=np.float64)
        ray_ijk = p_ijk[None, :] + ws[:, None] * d_ijk[None, :]

        bone_tri = _sample_mask_trilinear_batch(bone_bool, ray_ijk)
        sinus_tri = _sample_mask_trilinear_batch(eligible_sinus_bool, ray_ijk)
        in_bone = bone_tri >= _TRI_ISO_THR
        in_sinus = sinus_tri >= _TRI_ISO_THR

        sinus_segs = _find_contiguous_segments(
            ws, sinus_tri, in_sinus, eligible_sinus_bool, p_ijk, d_ijk, use_trilinear_refine=True
        )
        st_warns: List[str] = []
        if not sinus_segs:
            station_results.append(
                SinusFloorRBHStation(
                    station_index=idx,
                    arch_station_lps=_tuple3(p_lps),
                    side=side,
                    crest_point_lps=None,
                    sinus_floor_point_lps=None,
                    sinus_lumen_entry_lps=None,
                    mucosa_gap_mm=None,
                    rbh_mm=None,
                    protocol_hint=PROTOCOL_NO_SINUS_OVERLYING,
                    lateral_window_qc_recommended=False,
                    fov_truncated=False,
                    warnings=("Không phát hiện xoang hàm phía trên trạm đo.",),
                )
            )
            continue

        bone_segs = _find_contiguous_segments(
            ws, bone_tri, in_bone, bone_bool, p_ijk, d_ijk, use_trilinear_refine=True
        )
        # Choose lowest sinus lumen segment that has bone inferior to it (avoids ethmoid/roof confusion).
        chosen_pair: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
        for s_seg in sinus_segs:
            s_start = s_seg[0]
            below_bone = [b_seg for b_seg in bone_segs if b_seg[0] < s_start - 1e-9]
            if below_bone:
                chosen_pair = (below_bone[-1], s_seg)
                break

        if chosen_pair is None:
            st_warns.append("Có xoang phía trên nhưng không có xương dưới xoang tại trạm đo; cần bác sĩ kiểm tra.")
            station_results.append(
                SinusFloorRBHStation(
                    station_index=idx,
                    arch_station_lps=_tuple3(p_lps),
                    side=side,
                    crest_point_lps=None,
                    sinus_floor_point_lps=None,
                    sinus_lumen_entry_lps=None,
                    mucosa_gap_mm=None,
                    rbh_mm=None,
                    protocol_hint=PROTOCOL_NO_SUBANTRAL_BONE,
                    lateral_window_qc_recommended=False,
                    fov_truncated=False,
                    warnings=tuple(st_warns),
                )
            )
            continue

        (b_start, b_end), (s_start, _s_end) = chosen_pair
        entry_ijk = p_ijk + w_min * d_ijk
        entry_in_bone = bool(_sample_mask_nearest_batch(bone_bool, entry_ijk[None, :])[0])
        fov_truncated = bool(
            (b_start <= w_min + max(dw, 1e-6))
            or (entry_in_bone and b_start <= w_min + max(dw, 0.5 * sp_max))
        )
        if fov_truncated:
            st_warns.append("Đoạn xương tại trạm đo chạm biên ảnh CBCT; RBH có thể bị cắt, cần bác sĩ xác nhận.")

        if b_end > s_start + 1e-6:
            st_warns.append("Mask xương và mask xoang chồng lấn tại trạm đo; đã cắt tại biên xoang, cần bác sĩ duyệt.")
            w_floor = s_start
        else:
            w_floor = b_end

        w_crest = b_start
        rbh_val = _clean_float(_resolve_rbh_crossing_value(max(0.0, w_floor - w_crest)))
        mucosa_gap = _clean_float(max(0.0, s_start - w_floor))
        if mucosa_gap > sp_max + 1e-6:
            st_warns.append("Phát hiện khoảng trống mô mềm hoặc khe khí giữa sàn xương xoang và khí xoang; RBH chỉ đo trên xương.")

        hint = classify_rbh_protocol_hint(rbh_val)
        lat_rec = hint == PROTOCOL_LATERAL_WINDOW_SINUS_LIFT
        if hint == PROTOCOL_STANDARD_IMPLANT:
            n_std += 1
        elif hint == PROTOCOL_CRESTAL_SINUS_LIFT:
            n_crestal += 1
        elif hint == PROTOCOL_LATERAL_WINDOW_SINUS_LIFT:
            n_lat += 1

        crest_pt = p_lps + w_crest * up_hat
        floor_pt = p_lps + w_floor * up_hat
        lumen_pt = p_lps + s_start * up_hat
        measured_rbh_values.append(rbh_val)
        profile_warnings.extend(st_warns)

        station_results.append(
            SinusFloorRBHStation(
                station_index=idx,
                arch_station_lps=_tuple3(p_lps),
                side=side,
                crest_point_lps=_tuple3(crest_pt),
                sinus_floor_point_lps=_tuple3(floor_pt),
                sinus_lumen_entry_lps=_tuple3(lumen_pt),
                mucosa_gap_mm=mucosa_gap,
                rbh_mm=rbh_val,
                protocol_hint=hint,
                lateral_window_qc_recommended=lat_rec,
                fov_truncated=fov_truncated,
                warnings=tuple(st_warns),
            )
        )

    if subsampled:
        profile_warnings.append("Điểm bề mặt sàn xoang được lấy mẫu đều để giữ kích thước báo cáo gọn.")

    min_rbh = None if not measured_rbh_values else _clean_float(min(measured_rbh_values))
    return SinusFloorRBHProfile(
        stations=tuple(station_results),
        left_floor_points_lps=left_floor,
        right_floor_points_lps=right_floor,
        left_floor_point_count_total=left_total,
        right_floor_point_count_total=right_total,
        floor_points_subsampled=subsampled,
        occlusal_up_lps=_tuple3(up_hat),
        voxel_spacing_mm=_tuple3(spacing_xyz),
        measured_station_count=len(measured_rbh_values),
        min_rbh_mm=min_rbh,
        lateral_window_station_count=n_lat,
        crestal_lift_station_count=n_crestal,
        standard_station_count=n_std,
        sinus_fov_truncated=sinus_fov_truncated,
        sinus_fov_touched_faces=sinus_fov_faces,
        warnings=tuple(dict.fromkeys(profile_warnings)),
    )
