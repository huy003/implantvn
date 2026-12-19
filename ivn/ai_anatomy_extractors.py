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

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
import math
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline
from scipy.signal import savgol_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .bone_audit import audit_sinus_fov
from .frames import FrameError, assert_rigid
from .geom.grid import GeometryError, LabelMap, assert_affine_matches, validate_voxel_affine
from .phi_f06_guard import PhiF06GuardError, validate_clean_identifier, validate_clean_nested_payload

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
ANTERIOR_LOOP_THRESHOLD_MM: float = 1.0
BSR_OBSERVED_CANAL_RADIUS_MM: float = 1.25  # config/presets/canal_bsr_observed.json
BSR_SAFETY_MARGIN_MM: float = 2.0  # BSR CImplantValidator (!0x140b2ade0) & plan_safety.py
OSS_IAN_INWARD_P95_MM: float = 0.46  # dentistry-implant-planner (MIT) 20-case IAC p95
OSS_CANAL_GAP_DISQUALIFIES_MM: float = 3.0  # dentistry-implant-planner (MIT) interior gap
SINUS_ERROR_BUDGET_REF_MM: float = 0.5  # ivn_synthetic_check in config/presets/sinus_bsr_observed.json (NOT BSR)
RBH_STANDARD_MIN_MM: float = 8.0
RBH_CRESTAL_MIN_MM: float = 4.0

PROTOCOL_STANDARD_IMPLANT: str = "standard_implant_candidate"
PROTOCOL_CRESTAL_SINUS_LIFT: str = "crestal_sinus_lift_candidate"
PROTOCOL_LATERAL_WINDOW_SINUS_LIFT: str = "lateral_window_sinus_lift_candidate"
PROTOCOL_NO_SINUS_OVERLYING: str = "no_sinus_overlying"
PROTOCOL_NO_SUBANTRAL_BONE: str = "no_subantral_bone_detected"

_MIN_SEGMENT_MM: float = 1e-6
_FOV_INDEX_EPS: float = 1e-6
_BOUNDARY_EPS_MM: float = 1e-9
_IJK_SNAP_EPS: float = 1e-9
_TRI_TIE_EPS: float = 1e-12
_TRI_ISO_THR: float = 0.5 - _TRI_TIE_EPS
_RAY_CROSSING_SNAP_MM: float = 1e-10
_AXIS_SNAP_EPS: float = 1e-12
_MIDLINE_TIE_EPS: float = 1e-9
_METRIC_QUANT_DECIMALS: int = 10
_MAX_COORD_ABS_MM: float = 1e9
_MAX_RAY_STEPS: int = 200_000
_BISECT_ITERS: int = 64
_MAX_MULTI_LABELS: int = 64
_INFERIOR_NORMAL_MAX_DOT: float = -0.5  # outward normal within 60 deg of -occlusal_up

_ALLOWED_SIDES: FrozenSet[str] = frozenset({"left", "right", "midline"})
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
_NO_SOURCE: object = object()

_HALF_NEIGHBORS_26: Tuple[Tuple[int, int, int], ...] = tuple(
    (dk, dj, di)
    for dk in (-1, 0, 1)
    for dj in (-1, 0, 1)
    for di in (-1, 0, 1)
    if (dk, dj, di) > (0, 0, 0)
)


class AnatomyExtractionError(ValueError):
    """Fail-closed error raised by IAN canal or maxillary sinus floor extractors."""


# ---------------------------------------------------------------------------
# Validation helpers (fail closed)
# ---------------------------------------------------------------------------


def _contains_bool(value: object, *, _depth: int = 0) -> bool:
    if _depth > 12:
        raise AnatomyExtractionError("cấu trúc đầu vào lồng quá sâu")
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == np.dtype(bool) or value.dtype.kind == "b":
            return True
        if value.dtype == np.dtype(object):
            return any(_contains_bool(item, _depth=_depth + 1) for item in value.flat)
        return False
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        return False
    if isinstance(value, Iterable):
        return any(_contains_bool(item, _depth=_depth + 1) for item in value)
    return False


def _validate_positive_float(value: object, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise AnatomyExtractionError(f"{name}: phải là số thực hữu hạn")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise AnatomyExtractionError(f"{name}: không chuyển được sang float64") from exc
    if not math.isfinite(out) or out < 0.0 or (out == 0.0 and not allow_zero):
        op = ">= 0" if allow_zero else "> 0"
        raise AnatomyExtractionError(f"{name}: phải hữu hạn và {op}")
    return out


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise AnatomyExtractionError(f"{name}: phải là số nguyên >= 1")
    out = int(value)
    if out < 1:
        raise AnatomyExtractionError(f"{name}: phải >= 1")
    return out


def _validate_unit_vec3(value: object, name: str) -> np.ndarray:
    if value is None or isinstance(value, (str, bytes, bytearray, Mapping)):
        raise AnatomyExtractionError(f"{name}: cần vector 3 phần tử hữu hạn")
    if _contains_bool(value):
        raise AnatomyExtractionError(f"{name}: không nhận giá trị bool")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AnatomyExtractionError(f"{name}: không chuyển được thành mảng số") from exc
    if raw.dtype.kind not in "iuf" or raw.shape != (3,):
        raise AnatomyExtractionError(f"{name}: cần mảng số thực shape (3,)")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise AnatomyExtractionError(f"{name}: chứa giá trị NaN/Inf")
    scale = float(np.max(np.abs(arr)))
    if not math.isfinite(scale) or scale <= 1e-12:
        raise AnatomyExtractionError(f"{name}: vector không hợp lệ (chuẩn bằng 0)")
    scaled = arr / scale
    sn = float(math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2])))
    if not math.isfinite(sn) or sn <= 0.0:
        raise AnatomyExtractionError(f"{name}: không chuẩn hóa được vector")
    unit = scaled / sn
    if not np.all(np.isfinite(unit)):
        raise AnatomyExtractionError(f"{name}: vector đơn vị không hữu hạn")
    return unit


def _validate_affine_lps(affine_lps: object, name: str = "affine_lps") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate right-handed orthogonal voxel-to-LPS 4x4 affine.

    Returns ``(affine_4x4, inv_affine_4x4, spacing_xyz_mm)``.
    """
    try:
        aff = validate_voxel_affine(affine_lps, name=name)
    except GeometryError:
        raise AnatomyExtractionError(f"{name}: ma trận affine 4x4 không hợp lệ") from None
    lin = aff[:3, :3]
    spacing = np.linalg.norm(lin, axis=0)
    if not np.all(np.isfinite(spacing)) or np.any(spacing <= 1e-6):
        raise AnatomyExtractionError(f"{name}: spacing voxel phải hữu hạn và > 1e-6 mm")
    if float(np.max(np.abs(aff[:3, 3]))) > _MAX_COORD_ABS_MM:
        raise AnatomyExtractionError(f"{name}: origin vượt giới hạn an toàn số học")
    rot4 = np.eye(4, dtype=np.float64)
    rot4[:3, :3] = lin / spacing[None, :]
    try:
        assert_rigid(rot4, tol=1e-3, name=f"{name}.rotation")
    except FrameError:
        raise AnatomyExtractionError(
            f"{name}: phép xoay affine không trực chuẩn thuận tay phải"
        ) from None
    try:
        inv_aff = np.linalg.inv(aff)
    except np.linalg.LinAlgError:
        raise AnatomyExtractionError(f"{name}: ma trận không khả nghịch") from None
    if not np.all(np.isfinite(inv_aff)):
        raise AnatomyExtractionError(f"{name}: ma trận nghịch đảo không hữu hạn")
    return aff, inv_aff, spacing


def _unpack_mask_3d(
    mask: object,
    affine_lps: np.ndarray,
    name: str,
    *,
    allow_empty: bool = False,
    preserve_int_labels: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate a 3D binary/integer mask ``[k, j, i]`` (or ``LabelMap``).

    Returns ``(bool_mask, int_labels_or_None)``. Negative integer labels fail closed.
    """
    if isinstance(mask, LabelMap):
        try:
            assert_affine_matches(mask.affine, affine_lps, name)
        except GeometryError:
            raise AnatomyExtractionError(f"{name}: affine lưới không khớp volume") from None
        raw = mask.data
    elif isinstance(mask, np.ndarray):
        raw = mask
    else:
        raise AnatomyExtractionError(f"{name}: phải là numpy.ndarray 3D hoặc LabelMap")

    if raw.ndim != 3 or any(int(dim) <= 0 for dim in raw.shape):
        raise AnatomyExtractionError(f"{name}: cần mảng 3D [k, j, i] có kích thước > 0, nhận {raw.shape}")
    if np.iscomplexobj(raw) or raw.dtype.kind not in "biu":
        raise AnatomyExtractionError(
            f"{name}: chỉ nhận mask nhị phân hoặc số nguyên (bool, int, uint)"
        )
    if raw.dtype.kind == "i" and bool(np.any(raw < 0)):
        raise AnatomyExtractionError(f"{name}: mask chứa nhãn số nguyên âm không hợp lệ")

    if raw.dtype == np.dtype(bool):
        bool_mask = np.array(raw, dtype=bool, copy=False)
        int_labels = None
    else:
        bool_mask = raw > 0
        int_labels = raw if preserve_int_labels else None

    if not allow_empty and not bool(bool_mask.any()):
        raise AnatomyExtractionError(f"{name}: mask rỗng — fail closed")
    return bool_mask, int_labels


def _validate_stations_nx3(stations: object, name: str = "arch_stations_lps") -> np.ndarray:
    if stations is None or isinstance(stations, (str, bytes, bytearray, Mapping)):
        raise AnatomyExtractionError(f"{name}: cần mảng tọa độ shape (M, 3)")
    if _contains_bool(stations):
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


def _lps_to_ijk(points_lps: np.ndarray, inv_aff: np.ndarray) -> np.ndarray:
    """Convert ``(N, 3)`` LPS coordinates to continuous voxel ``(i, j, k)``."""
    return points_lps @ inv_aff[:3, :3].T + inv_aff[:3, 3]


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


def _snap_axis_vec3(vec: np.ndarray) -> np.ndarray:
    """Zero float64 rotation-noise components of a unit vector in intrinsic voxel axes."""
    arr = np.where(np.abs(vec) <= _AXIS_SNAP_EPS, 0.0, vec)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise AnatomyExtractionError("trục nội tại voxel suy biến")
    return arr / norm


def _canonical_metric_spacing(spacing_xyz: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return SE(3)-invariant normalized voxel spacings and physical scale (mm).

    Quantizes ratios relative to ``max(spacing_xyz)`` and clusters near-equal
    components so float64 rotation drift (~1e-15) never breaks EDT or Dijkstra ties.
    """
    sp = np.asarray(spacing_xyz, dtype=np.float64)
    scale = float(np.max(sp))
    ratios = sp / scale
    out = np.empty(3, dtype=np.float64)
    order = np.argsort(-ratios)
    reps: List[float] = []
    for idx in order:
        val = float(ratios[idx])
        matched: Optional[float] = None
        for rep in reps:
            if abs(val - rep) <= 1e-10 * max(1.0, abs(rep)):
                matched = rep
                break
        if matched is None:
            qval = 1.0 if abs(val - 1.0) <= 1e-10 else round(val, _METRIC_QUANT_DECIMALS)
            if qval <= 0.0:
                qval = val
            reps.append(qval)
            out[idx] = qval
        else:
            out[idx] = matched
    return out, scale


def _ijk_to_lps(ijk: np.ndarray, aff: np.ndarray) -> np.ndarray:
    """Convert ``(N, 3)`` continuous voxel ``(i, j, k)`` to ``CBCT_LPS`` mm."""
    return ijk @ aff[:3, :3].T + aff[:3, 3]


def _volume_center_lps(shape_kji: Tuple[int, int, int], aff: np.ndarray) -> np.ndarray:
    nk, nj, ni = shape_kji
    center_ijk = np.array([[0.5 * (ni - 1), 0.5 * (nj - 1), 0.5 * (nk - 1)]], dtype=np.float64)
    return _ijk_to_lps(center_ijk, aff)[0]


def _resolve_anatomical_axes(
    affine_lps: np.ndarray,
    occlusal_up_lps: Optional[Sequence[float]],
    anterior_dir_lps: Optional[Sequence[float]],
    right_to_left_lps: Optional[Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve right-handed anatomical ``(up_hat, anterior_hat, left_hat)`` in ``CBCT_LPS``.

    Zero world-axis fallbacks: any omitted axis is derived strictly from the validated
    voxel-to-LPS affine's orthonormal basis columns ``(col_i=+L, -col_j=+A, col_k=+S)``
    or cross products, guaranteeing strict SE(3) equivariance under arbitrary 3D rotations
    and translations. Collinear, coplanar, or left-handed axis triples fail closed.
    """
    lin = affine_lps[:3, :3]
    spacing = np.linalg.norm(lin, axis=0)
    col_i = lin[:, 0] / float(spacing[0])
    col_j = lin[:, 1] / float(spacing[1])
    col_k = lin[:, 2] / float(spacing[2])

    up_hat = (
        col_k.copy()
        if occlusal_up_lps is None
        else _validate_unit_vec3(occlusal_up_lps, "occlusal_up_lps")
    )

    if anterior_dir_lps is not None:
        ant_hat = _validate_unit_vec3(anterior_dir_lps, "anterior_dir_lps")
        cross_rl = np.cross(up_hat, ant_hat)
        cn = float(np.linalg.norm(cross_rl))
        if not math.isfinite(cn) or cn <= 1e-6:
            raise AnatomyExtractionError(
                "anterior_dir_lps và occlusal_up_lps cộng tuyến — không xác định được hướng trái/phải"
            )
        left_from_cross = cross_rl / cn
        if right_to_left_lps is not None:
            left_hat = _validate_unit_vec3(right_to_left_lps, "right_to_left_lps")
            if float(np.dot(left_from_cross, left_hat)) <= 1e-6:
                raise AnatomyExtractionError(
                    "bộ trục (occlusal_up_lps, anterior_dir_lps, right_to_left_lps) đồng phẳng hoặc nghịch tay trái"
                )
        else:
            left_hat = left_from_cross
    elif right_to_left_lps is not None:
        left_hat = _validate_unit_vec3(right_to_left_lps, "right_to_left_lps")
        # In CBCT_LPS: (+L) x (+S) = (+A).
        cross_ant = np.cross(left_hat, up_hat)
        cn = float(np.linalg.norm(cross_ant))
        if not math.isfinite(cn) or cn <= 1e-6:
            raise AnatomyExtractionError(
                "right_to_left_lps và occlusal_up_lps cộng tuyến — không xác định được hướng trước/sau"
            )
        ant_hat = cross_ant / cn
    else:
        ant_hat = None
        for cand in (-col_j, col_i, col_k):
            proj = cand - float(np.dot(cand, up_hat)) * up_hat
            pn = float(np.linalg.norm(proj))
            if pn > 1e-6:
                ant_hat = proj / pn
                break
        if ant_hat is None:
            raise AnatomyExtractionError("không dựng được trục trước/sau trực giao với occlusal_up_lps")
        cross_rl = np.cross(up_hat, ant_hat)
        cn = float(np.linalg.norm(cross_rl))
        if not math.isfinite(cn) or cn <= 1e-6:
            raise AnatomyExtractionError("không dựng được trục trái/phải trực giao")
        left_hat = cross_rl / cn

    return up_hat, ant_hat, left_hat


def _validate_draft_ai_invariants(
    *,
    draft_ai: bool,
    clinician_approval_required: bool,
    frame: str,
    source: object = _NO_SOURCE,
    require_source: bool = False,
) -> None:
    if type(draft_ai) is not bool or not draft_ai:
        raise AnatomyExtractionError("draft_ai phải luôn là True (chưa duyệt lâm sàng)")
    if type(clinician_approval_required) is not bool or not clinician_approval_required:
        raise AnatomyExtractionError("clinician_approval_required phải luôn là True")
    if type(frame) is not str or frame != "CBCT_LPS":
        raise AnatomyExtractionError("frame phải luôn là 'CBCT_LPS'")
    if require_source or source is not _NO_SOURCE:
        if type(source) is not str or source != "from_mask":
            raise AnatomyExtractionError("source phải luôn là 'from_mask'")


def _validate_enum_str(value: object, allowed: FrozenSet[str], field_name: str) -> None:
    if type(value) is not str or value not in allowed:
        raise AnatomyExtractionError(f"{field_name}: giá trị không thuộc tập hợp lệ")


def _validate_warnings_tuple(warnings: object) -> None:
    if type(warnings) is not tuple:
        raise AnatomyExtractionError("warnings: phải là tuple chuỗi")
    for item in warnings:
        try:
            validate_clean_identifier(
                item,
                field_name="warning",
                ascii_only=False,
                max_len=128,
                allow_iso_utc=False,
                allow_dicom_geometry_keys=False,
            )
        except PhiF06GuardError as exc:
            raise AnatomyExtractionError(str(exc)) from None


def _validate_fov_faces_tuple(faces: object) -> None:
    if type(faces) is not tuple:
        raise AnatomyExtractionError("sinus_fov_touched_faces: phải là tuple")
    for face in faces:
        _validate_enum_str(face, _ALLOWED_FOV_FACES, "sinus_fov_touched_faces")


def _json_safe_check(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        json.dumps(payload, allow_nan=False, ensure_ascii=False)
    except (TypeError, ValueError):
        raise AnatomyExtractionError("không tuần tự hóa được JSON sạch") from None
    return payload


def _guard_payload(payload: Dict[str, Any], *, max_nodes: int = 10_000) -> Dict[str, Any]:
    _json_safe_check(payload)
    try:
        validate_clean_nested_payload(
            payload,
            max_nodes=max_nodes,
            allow_dicom_geometry_keys=False,
            allow_iso_utc=False,
        )
    except PhiF06GuardError as exc:
        raise AnatomyExtractionError(str(exc)) from None
    return payload


def _tight_bbox_kji(mask: np.ndarray) -> Optional[Tuple[int, int, int, int, int, int]]:
    nk, _nj, _ni = mask.shape
    k_lo = -1
    k_hi = -1
    for k in range(nk):
        if bool(mask[k].any()):
            if k_lo < 0:
                k_lo = k
            k_hi = k + 1
    if k_lo < 0:
        return None
    sub = mask[k_lo:k_hi]
    j_idx = np.flatnonzero(sub.any(axis=(0, 2)))
    j_lo, j_hi = int(j_idx[0]), int(j_idx[-1]) + 1
    i_idx = np.flatnonzero(sub[:, j_lo:j_hi, :].any(axis=(0, 1)))
    i_lo, i_hi = int(i_idx[0]), int(i_idx[-1]) + 1
    return k_lo, k_hi, j_lo, j_hi, i_lo, i_hi


def _slice_pair(n: int, delta: int) -> Tuple[slice, slice]:
    if delta >= 0:
        return slice(0, n - delta), slice(delta, n)
    return slice(-delta, n), slice(0, n + delta)


def _assign_side(centroid_lps: np.ndarray, midline_lps: np.ndarray, left_hat: np.ndarray) -> str:
    signed = float(np.dot(centroid_lps - midline_lps, left_hat))
    if signed > 1e-3:
        return "left"
    if signed < -1e-3:
        return "right"
    return "midline"


def _tuple3(vec: np.ndarray) -> Tuple[float, float, float]:
    return (0.0 if vec[0] == 0.0 else float(vec[0]),
            0.0 if vec[1] == 0.0 else float(vec[1]),
            0.0 if vec[2] == 0.0 else float(vec[2]))


def _clean_float(val: float) -> float:
    out = float(val)
    if not math.isfinite(out):
        raise AnatomyExtractionError("kết quả hình học không hữu hạn")
    return 0.0 if out == 0.0 else out


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IANCanalResult:
    """Extracted mandibular canal (IAN) centerline and mental-foramen anterior loop."""

    side: str
    component_id: int
    voxel_count: int
    centerline_lps: Tuple[Tuple[float, float, float], ...]
    radii_mm: Tuple[float, ...]
    arc_length_mm: Tuple[float, ...]
    total_length_mm: float
    posterior_foramen_lps: Tuple[float, float, float]
    mental_foramen_lps: Tuple[float, float, float]
    mental_foramen_exit_tangent_lps: Tuple[float, float, float]
    anterior_loop_apex_lps: Optional[Tuple[float, float, float]]
    anterior_loop_length_mm: float
    anterior_loop_present: bool
    warnings: Tuple[str, ...] = ()
    bsr_observed_radius_mm: float = BSR_OBSERVED_CANAL_RADIUS_MM
    safety_margin_ref_mm: float = BSR_SAFETY_MARGIN_MM
    inward_p95_ref_mm: float = OSS_IAN_INWARD_P95_MM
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
        _validate_enum_str(self.side, _ALLOWED_SIDES, "side")
        _validate_warnings_tuple(self.warnings)

    def __post_init__(self) -> None:
        self._validate_self()

    def to_canal_path(self) -> Any:
        """Convert directly into DIBIX ``ivn.canal.CanalPath`` (``source='from_mask'``)."""
        from .canal import CanalPath

        self._validate_self()
        provenance: Dict[str, Any] = {
            "extractor": "s3_ai_10_extract_ian_canals_from_mask",
            "side": self.side,
            "confirmed": False,
            "draft_ai": True,
            "clinician_approval_required": True,
            "anterior_loop_length_mm": self.anterior_loop_length_mm,
            "anterior_loop_present": self.anterior_loop_present,
            "bsr_observed_radius_mm": self.bsr_observed_radius_mm,
            "safety_margin_ref_mm": self.safety_margin_ref_mm,
            "inward_p95_ref_mm": self.inward_p95_ref_mm,
        }
        _guard_payload(provenance)
        return CanalPath(
            points=np.asarray(self.centerline_lps, dtype=np.float64),
            radii_mm=np.asarray(self.radii_mm, dtype=np.float64),
            alpha=0.5,
            source="from_mask",
            provenance=provenance,
        )

    def to_dict(self) -> Dict[str, Any]:
        self._validate_self()
        payload: Dict[str, Any] = {
            "side": self.side,
            "component_id": int(self.component_id),
            "voxel_count": int(self.voxel_count),
            "centerline_lps": [list(p) for p in self.centerline_lps],
            "radii_mm": [float(r) for r in self.radii_mm],
            "arc_length_mm": [float(s) for s in self.arc_length_mm],
            "total_length_mm": float(self.total_length_mm),
            "posterior_foramen_lps": list(self.posterior_foramen_lps),
            "mental_foramen_lps": list(self.mental_foramen_lps),
            "mental_foramen_exit_tangent_lps": list(self.mental_foramen_exit_tangent_lps),
            "anterior_loop_apex_lps": (
                None if self.anterior_loop_apex_lps is None else list(self.anterior_loop_apex_lps)
            ),
            "anterior_loop_length_mm": float(self.anterior_loop_length_mm),
            "anterior_loop_present": bool(self.anterior_loop_present),
            "warnings": list(self.warnings),
            "bsr_observed_radius_mm": float(self.bsr_observed_radius_mm),
            "safety_margin_ref_mm": float(self.safety_margin_ref_mm),
            "inward_p95_ref_mm": float(self.inward_p95_ref_mm),
            "frame": self.frame,
            "source": self.source,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        max_nodes = max(10_000, 16 * len(self.centerline_lps) + 512)
        return _guard_payload(payload, max_nodes=max_nodes)


@dataclass(frozen=True)
class IANExtractionReport:
    """Bilateral mandibular canal extraction report (draft AI, requires clinician confirmation)."""

    canals: Tuple[IANCanalResult, ...]
    left_canal: Optional[IANCanalResult]
    right_canal: Optional[IANCanalResult]
    rejected_components: int
    rejected_voxels: int
    voxel_spacing_mm: Tuple[float, float, float]
    step_mm: float
    anterior_loop_threshold_mm: float
    min_voxels: int
    left_interior_gap_mm: float = 0.0
    right_interior_gap_mm: float = 0.0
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
        if type(self.canals) is not tuple or any(type(c) is not IANCanalResult for c in self.canals):
            raise AnatomyExtractionError("canals: phải là tuple IANCanalResult")
        if self.left_canal is not None and type(self.left_canal) is not IANCanalResult:
            raise AnatomyExtractionError("left_canal: phải là IANCanalResult hoặc None")
        if self.right_canal is not None and type(self.right_canal) is not IANCanalResult:
            raise AnatomyExtractionError("right_canal: phải là IANCanalResult hoặc None")
        _validate_warnings_tuple(self.warnings)

    def __post_init__(self) -> None:
        self._validate_self()

    def to_dict(self) -> Dict[str, Any]:
        self._validate_self()
        payload: Dict[str, Any] = {
            "canals": [c.to_dict() for c in self.canals],
            "left_side_present": self.left_canal is not None,
            "right_side_present": self.right_canal is not None,
            "rejected_components": int(self.rejected_components),
            "rejected_voxels": int(self.rejected_voxels),
            "voxel_spacing_mm": list(self.voxel_spacing_mm),
            "step_mm": float(self.step_mm),
            "anterior_loop_threshold_mm": float(self.anterior_loop_threshold_mm),
            "min_voxels": int(self.min_voxels),
            "left_interior_gap_mm": float(self.left_interior_gap_mm),
            "right_interior_gap_mm": float(self.right_interior_gap_mm),
            "warnings": list(self.warnings),
            "frame": self.frame,
            "source": self.source,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
        }
        total_pts = sum(len(c.centerline_lps) for c in self.canals)
        max_nodes = max(10_000, 16 * total_pts + 64 * len(self.canals) + 512)
        return _guard_payload(payload, max_nodes=max_nodes)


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
# 1. Mandibular Canal (IAN) Centerline & Mental Foramen Anterior Loop
# ---------------------------------------------------------------------------


def _build_weighted_graph_26(
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    spacing_xyz: np.ndarray,
    *,
    center_bias: float,
) -> Tuple[Any, Any, np.ndarray, np.ndarray]:
    """Build 26-neighbor pure-Euclidean and EDT-ridge-weighted CSR graphs on ``sub_mask``."""
    sx, sy, sz = float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2])
    nk, nj, ni = sub_mask.shape
    kk, jj, ii = np.nonzero(sub_mask)
    n_vox = int(kk.shape[0])
    ids = np.full(sub_mask.shape, -1, dtype=np.int32)
    ids[kk, jj, ii] = np.arange(n_vox, dtype=np.int32)
    edt_fg = np.maximum(edt_sub[kk, jj, ii], 1e-12)
    edt_max = float(edt_fg.max())
    weights = (edt_max / edt_fg) ** float(center_bias)

    rows_list: List[np.ndarray] = []
    cols_list: List[np.ndarray] = []
    len_list: List[np.ndarray] = []
    wcost_list: List[np.ndarray] = []

    for dk, dj, di in _HALF_NEIGHBORS_26:
        ka, kb = _slice_pair(nk, dk)
        ja, jb = _slice_pair(nj, dj)
        ia, ib = _slice_pair(ni, di)
        pair_mask = sub_mask[ka, ja, ia] & sub_mask[kb, jb, ib]
        if not bool(pair_mask.any()):
            continue
        ra = ids[ka, ja, ia][pair_mask]
        rb = ids[kb, jb, ib][pair_mask]
        edge_len = math.sqrt((dk * sz) ** 2 + (dj * sy) ** 2 + (di * sx) ** 2)
        rows_list.append(ra)
        cols_list.append(rb)
        len_list.append(np.full(ra.shape[0], edge_len, dtype=np.float64))
        wcost_list.append(edge_len * 0.5 * (weights[ra] + weights[rb]))

    if not rows_list:
        raise AnatomyExtractionError("thành phần ống thần kinh không có hai voxel kề nhau")

    rows = np.concatenate(rows_list)
    cols = np.concatenate(cols_list)
    g_euclid = coo_matrix((np.concatenate(len_list), (rows, cols)), shape=(n_vox, n_vox)).tocsr()
    g_ridge = coo_matrix((np.concatenate(wcost_list), (rows, cols)), shape=(n_vox, n_vox)).tocsr()
    kji_fg = np.column_stack((kk, jj, ii))
    return g_euclid, g_ridge, kji_fg, edt_fg


def _center_cap_endpoint(
    raw_path_lps: np.ndarray,
    raw_edt: np.ndarray,
    fg_lps: np.ndarray,
    dist_from_end: np.ndarray,
    local_radius_mm: float,
    sp_max: float,
    *,
    is_start: bool,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Center an endpoint transversely on its terminal cap slab using the interior ridge axis.

    Returns ``(centered_point_lps, inward_axis_unit_or_None)``.
    """
    if raw_path_lps.shape[0] < 3:
        return raw_path_lps[0 if is_start else -1].copy(), None
    pts = raw_path_lps if is_start else raw_path_lps[::-1]
    edts = raw_edt if is_start else raw_edt[::-1]
    p_end = pts[0]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(seg)))
    total = float(arc[-1])
    if total <= 1e-6:
        return p_end.copy(), None
    # Anchor axis strictly on the interior EDT ridge so end-cap rim wobble cannot tilt the slab.
    hit = np.flatnonzero(edts >= 0.85 * local_radius_mm)
    if hit.size >= 2 and float(arc[int(hit[0])]) <= 0.6 * total:
        s_near = float(arc[int(hit[0])])
    else:
        s_near = min(0.4 * total, max(sp_max, local_radius_mm))
    s_far = min(total, s_near + max(1.5 * sp_max, 0.75 * local_radius_mm))
    if s_far <= s_near + 1e-6:
        s_near, s_far = 0.0, total
    p_near = np.array([float(np.interp(s_near, arc, pts[:, c])) for c in range(3)])
    p_far = np.array([float(np.interp(s_far, arc, pts[:, c])) for c in range(3)])
    inward = p_far - p_near
    in_norm = float(np.linalg.norm(inward))
    if in_norm <= 1e-6:
        return p_end.copy(), None
    axis_hat = inward / in_norm
    geo_lim = max(3.0 * local_radius_mm, 2.5 * sp_max)
    near_mask = np.isfinite(dist_from_end) & (dist_from_end <= geo_lim)
    if not bool(near_mask.any()):
        return p_end.copy(), axis_hat
    near_pts = fg_lps[near_mask]
    proj = (near_pts - p_end[None, :]) @ axis_hat
    slab_mask = np.abs(proj) <= 0.75 * sp_max
    if int(np.count_nonzero(slab_mask)) < 2:
        return p_end.copy(), axis_hat
    slab_pts = near_pts[slab_mask]
    centroid = np.mean(slab_pts, axis=0)
    # Keep longitudinal coordinate locked to p_end so tube length is never shrunk.
    shift = centroid - p_end
    trans_shift = shift - float(np.dot(shift, axis_hat)) * axis_hat
    return p_end + trans_shift, axis_hat


def _snap_cap_endpoint_in_mask(
    cand_lps: np.ndarray,
    inward_axis: Optional[np.ndarray],
    inv_aff: np.ndarray,
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
    sp_max: float,
) -> Optional[np.ndarray]:
    """Keep centered cap endpoint inside mask, stepping inward along ``inward_axis`` on slanted caps."""
    if _is_point_inside_mask(cand_lps, inv_aff, sub_mask, edt_sub, offset_kji, 1e-6):
        return cand_lps
    if inward_axis is None:
        return None
    step = 0.25 * sp_max
    for k in range(1, 9):
        stepped = cand_lps + (k * step) * inward_axis
        if _is_point_inside_mask(stepped, inv_aff, sub_mask, edt_sub, offset_kji, 1e-6):
            return stepped
    return None


def _straighten_cap_lead(
    raw_pts: np.ndarray,
    raw_edt: np.ndarray,
    r_interior_med: float,
    inv_aff: np.ndarray,
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
    *,
    is_start: bool,
) -> None:
    """Replace flat-cap rim wobble between centered endpoint and first interior ridge point."""
    n_pts = raw_pts.shape[0]
    if n_pts < 4:
        return
    thr = 0.8 * r_interior_med
    if is_start:
        hit = np.flatnonzero(raw_edt >= thr)
        if hit.size == 0 or int(hit[0]) <= 1:
            return
        k_int = min(int(hit[0]), n_pts - 2)
        p0, p1 = raw_pts[0], raw_pts[k_int]
        cands = [p0 + (idx / float(k_int)) * (p1 - p0) for idx in range(1, k_int)]
        if all(_is_point_inside_mask(c, inv_aff, sub_mask, edt_sub, offset_kji, 1e-6) for c in cands):
            for idx, cand in enumerate(cands, start=1):
                raw_pts[idx] = cand
    else:
        hit = np.flatnonzero(raw_edt >= thr)
        if hit.size == 0 or int(hit[-1]) >= n_pts - 2:
            return
        k_int = max(int(hit[-1]), 1)
        span = (n_pts - 1) - k_int
        p0, p1 = raw_pts[k_int], raw_pts[-1]
        cands = [p0 + (idx / float(span)) * (p1 - p0) for idx in range(1, span)]
        if all(_is_point_inside_mask(c, inv_aff, sub_mask, edt_sub, offset_kji, 1e-6) for c in cands):
            for idx, cand in enumerate(cands, start=1):
                raw_pts[k_int + idx] = cand


def _is_point_inside_mask(
    pt_lps: np.ndarray,
    inv_aff: np.ndarray,
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
    min_edt_mm: float,
) -> bool:
    ijk = _lps_to_ijk(pt_lps[None, :], inv_aff)[0]
    local_kji = np.array(
        [ijk[2] - float(offset_kji[0]), ijk[1] - float(offset_kji[1]), ijk[0] - float(offset_kji[2])],
        dtype=np.float64,
    )
    nk, nj, ni = sub_mask.shape
    rk, rj, ri = int(round(local_kji[0])), int(round(local_kji[1])), int(round(local_kji[2]))
    if not (0 <= rk < nk and 0 <= rj < nj and 0 <= ri < ni):
        return False
    if not bool(sub_mask[rk, rj, ri]):
        return False
    edt_val = float(
        ndimage.map_coordinates(
            edt_sub,
            local_kji[:, None],
            order=1,
            mode="constant",
            cval=0.0,
        )[0]
    )
    return edt_val >= min_edt_mm


def _sample_edt_at_lps(
    pts_lps: np.ndarray,
    inv_aff: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
) -> np.ndarray:
    ijk = _lps_to_ijk(pts_lps, inv_aff)
    coords = np.vstack(
        [
            ijk[:, 2] - float(offset_kji[0]),
            ijk[:, 1] - float(offset_kji[1]),
            ijk[:, 0] - float(offset_kji[2]),
        ]
    )
    return np.asarray(
        ndimage.map_coordinates(edt_sub, coords, order=1, mode="constant", cval=0.0),
        dtype=np.float64,
    )


def _cubic_smooth_in_mask(
    raw_pts_lps: np.ndarray,
    raw_edt: np.ndarray,
    inv_aff: np.ndarray,
    sub_mask: np.ndarray,
    edt_sub: np.ndarray,
    offset_kji: np.ndarray,
    spacing_xyz: np.ndarray,
    step_mm: float,
    smooth_sigma_mm: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cubic-smooth centerline and resample uniformly by arc length without exiting the mask.

    Returns ``(pts_out, arc_out, pts_dense, arc_dense)`` so anterior-loop and exit-tangent
    measurements run on the dense smoothed curve regardless of output decimation ``step_mm``.
    """
    sp_min = float(spacing_xyz.min())
    sp_max = float(spacing_xyz.max())
    seg_raw = np.linalg.norm(np.diff(raw_pts_lps, axis=0), axis=1)
    arc_raw = np.concatenate(([0.0], np.cumsum(seg_raw)))
    total_raw = float(arc_raw[-1])
    if not math.isfinite(total_raw) or total_raw <= _MIN_SEGMENT_MM:
        raise AnatomyExtractionError("đường trục giữa ống thần kinh suy biến")

    ds_fine = max(0.1, min(0.5 * sp_min, 0.5 * step_mm))
    m_fine = max(2, int(math.ceil(total_raw / ds_fine)) + 1)
    if m_fine > 200_000:
        raise AnatomyExtractionError("chiều dài ống quá lớn vượt giới hạn lấy mẫu")
    s_fine = np.linspace(0.0, total_raw, m_fine)
    pts_fine = np.column_stack([np.interp(s_fine, arc_raw, raw_pts_lps[:, c]) for c in range(3)])
    edt_fine = np.interp(s_fine, arc_raw, raw_edt)

    win_mm = (2.5 * smooth_sigma_mm) if smooth_sigma_mm is not None else (3.5 * sp_max)
    win = int(round(win_mm / (total_raw / max(1, m_fine - 1))))
    if win % 2 == 0:
        win += 1
    win = min(win, m_fine if m_fine % 2 == 1 else m_fine - 1)

    if win >= 5:
        pts_sm = np.column_stack(
            [savgol_filter(pts_fine[:, c], window_length=win, polyorder=3, mode="interp") for c in range(3)]
        )
        pts_sm[0] = raw_pts_lps[0]
        pts_sm[-1] = raw_pts_lps[-1]
    else:
        pts_sm = pts_fine.copy()

    # Guaranteed in-mask pullback: pull any sample drifting toward/outside mask boundary back toward raw ridge.
    for idx in range(1, m_fine - 1):
        min_edt = max(1e-6, min(0.35 * float(edt_fine[idx]), 0.5 * sp_min))
        if _is_point_inside_mask(pts_sm[idx], inv_aff, sub_mask, edt_sub, offset_kji, min_edt):
            continue
        p_raw = pts_fine[idx]
        p_try = pts_sm[idx]
        accepted = p_raw
        for alpha in (0.75, 0.5, 0.25, 0.1):
            cand = (1.0 - alpha) * p_raw + alpha * p_try
            if _is_point_inside_mask(cand, inv_aff, sub_mask, edt_sub, offset_kji, min_edt):
                accepted = cand
                break
        pts_sm[idx] = accepted

    # Also verify segment midpoints stay strictly inside mask (prevents cutting across sharp U-turn gap).
    for _pass in range(4):
        adjusted = False
        for idx in range(m_fine - 1):
            mid = 0.5 * (pts_sm[idx] + pts_sm[idx + 1])
            min_edt_mid = max(1e-6, min(0.25 * float(min(edt_fine[idx], edt_fine[idx + 1])), 0.4 * sp_min))
            if _is_point_inside_mask(mid, inv_aff, sub_mask, edt_sub, offset_kji, min_edt_mid):
                continue
            if 0 < idx < m_fine - 1:
                pts_sm[idx] = 0.5 * (pts_sm[idx] + pts_fine[idx])
                adjusted = True
            if 0 < idx + 1 < m_fine - 1:
                pts_sm[idx + 1] = 0.5 * (pts_sm[idx + 1] + pts_fine[idx + 1])
                adjusted = True
        if not adjusted:
            break

    # Remove near-duplicate consecutive knots before cubic spline arc-length parameterization.
    keep_idx = [0]
    for idx in range(1, pts_sm.shape[0]):
        if float(np.linalg.norm(pts_sm[idx] - pts_sm[keep_idx[-1]])) > _MIN_SEGMENT_MM:
            keep_idx.append(idx)
    if keep_idx[-1] != pts_sm.shape[0] - 1:
        if len(keep_idx) >= 2:
            keep_idx[-1] = pts_sm.shape[0] - 1
        else:
            keep_idx.append(pts_sm.shape[0] - 1)
    pts_knots = pts_sm[keep_idx]
    seg_sm = np.linalg.norm(np.diff(pts_knots, axis=0), axis=1)
    arc_sm = np.concatenate(([0.0], np.cumsum(seg_sm)))
    total_sm = float(arc_sm[-1])
    if not math.isfinite(total_sm) or total_sm <= _MIN_SEGMENT_MM:
        raise AnatomyExtractionError("đường trục giữa sau làm trơn suy biến")

    n_steps = int(math.floor(total_sm / step_mm + 1e-9))
    if n_steps + 2 > 200_000:
        raise AnatomyExtractionError(f"step_mm={step_mm} tạo quá nhiều điểm lấy mẫu")
    s_out = np.arange(n_steps + 1, dtype=np.float64) * step_mm
    if total_sm - float(s_out[-1]) > max(1e-6, 1e-6 * step_mm):
        s_out = np.append(s_out, total_sm)
    else:
        s_out[-1] = total_sm

    if pts_knots.shape[0] >= 4:
        cs = CubicSpline(arc_sm, pts_knots, axis=0, bc_type="natural")
        pts_out = np.asarray(cs(s_out), dtype=np.float64)
        pts_out[0] = pts_knots[0]
        pts_out[-1] = pts_knots[-1]
        # Verify cubic-interpolated samples remain inside mask; pull back to linear interp if needed.
        pts_lin = np.column_stack([np.interp(s_out, arc_sm, pts_knots[:, c]) for c in range(3)])
        for idx in range(1, pts_out.shape[0] - 1):
            if not _is_point_inside_mask(pts_out[idx], inv_aff, sub_mask, edt_sub, offset_kji, 1e-6):
                pts_out[idx] = pts_lin[idx]
    else:
        pts_out = np.column_stack([np.interp(s_out, arc_sm, pts_knots[:, c]) for c in range(3)])

    # Recompute exact cumulative polyline arc length on output stations.
    seg_out = np.linalg.norm(np.diff(pts_out, axis=0), axis=1)
    if np.any(seg_out <= _MIN_SEGMENT_MM):
        raise AnatomyExtractionError("tồn tại hai trạm trục giữa trùng nhau")
    arc_out = np.concatenate(([0.0], np.cumsum(seg_out)))
    return pts_out, arc_out, pts_knots, arc_sm


def _detect_anterior_loop(
    pts_lps: np.ndarray,
    arc_mm: np.ndarray,
    *,
    up_hat: np.ndarray,
    ant_hat: np.ndarray,
    anterior_dir_explicit: Optional[np.ndarray],
    threshold_mm: float,
) -> Tuple[float, bool, Optional[Tuple[float, float, float]], Tuple[float, float, float], bool]:
    """Measure mesial overhang of the IAN anterior loop past the mental foramen exit.

    Returns ``(loop_length_mm, loop_present, apex_lps_or_None, exit_tangent_unit, used_affine_fallback)``.
    """
    n_pts = pts_lps.shape[0]
    total_len = float(arc_mm[-1])

    # Outward exit tangent at the mental foramen endpoint (pointing away from lumen).
    # Step back at least min(0.5 * total_len, 0.5 mm) so tiny trailing spline segments do not amplify noise.
    min_exit_span = min(0.5 * total_len, 0.5)
    ref_idx = n_pts - 2
    while ref_idx > 0 and (float(arc_mm[-1]) - float(arc_mm[ref_idx])) < min_exit_span - 1e-9:
        ref_idx -= 1
    exit_vec = pts_lps[-1] - pts_lps[ref_idx]
    exit_norm = float(np.linalg.norm(exit_vec))
    if exit_norm <= 1e-12:
        raise AnatomyExtractionError("tiếp tuyến lỗ cằm suy biến")
    exit_tan = exit_vec / exit_norm

    if n_pts < 3 or total_len <= _MIN_SEGMENT_MM:
        return 0.0, False, None, _tuple3(exit_tan), False

    used_affine_fallback = False
    if anterior_dir_explicit is not None:
        d_mesial = anterior_dir_explicit
    else:
        # Intrinsic pre-foramen horizontal body direction (SE(3)-invariant; NEVER unprojected 3D ramus).
        d_mesial = None
        if total_len >= 30.0:
            s_a, s_b = 0.45 * total_len, 0.70 * total_len
            p_a = np.array([float(np.interp(s_a, arc_mm, pts_lps[:, c])) for c in range(3)])
            p_b = np.array([float(np.interp(s_b, arc_mm, pts_lps[:, c])) for c in range(3)])
            body_vec = p_b - p_a
            body_norm = float(np.linalg.norm(body_vec))
            if body_norm > 1e-6:
                d_body = body_vec / body_norm
                d_horiz = d_body - float(np.dot(d_body, up_hat)) * up_hat
                h_norm = float(np.linalg.norm(d_horiz))
                if h_norm > 0.2:
                    d_mesial = d_horiz / h_norm

        if d_mesial is None:
            # Accumulate predominantly horizontal pre-foramen body segments so descending ramus
            # and upward exit displacement contribute zero vertical bias.
            s_body_end = max(0.0, total_len - min(4.0, 0.25 * total_len))
            body_h_sum = np.zeros(3, dtype=np.float64)
            for idx in range(n_pts - 1):
                if float(arc_mm[idx]) >= s_body_end:
                    break
                dv = pts_lps[idx + 1] - pts_lps[idx]
                dv_norm = float(np.linalg.norm(dv))
                if dv_norm <= 1e-9:
                    continue
                dv_h = dv - float(np.dot(dv, up_hat)) * up_hat
                dv_h_norm = float(np.linalg.norm(dv_h))
                if dv_h_norm >= 0.5 * dv_norm:
                    body_h_sum += dv_h
            bh_norm = float(np.linalg.norm(body_h_sum))
            if bh_norm >= max(1.0, 0.1 * total_len):
                d_mesial = body_h_sum / bh_norm

        if d_mesial is None:
            # In-plane fallback from validated affine/explicit anterior axis (guaranteed non-collinear with up_hat).
            ant_h = ant_hat - float(np.dot(ant_hat, up_hat)) * up_hat
            ah_norm = float(np.linalg.norm(ant_h))
            if not math.isfinite(ah_norm) or ah_norm <= 1e-6:
                raise AnatomyExtractionError("không xác định được hướng trước trong mặt phẳng khớp cắn")
            d_mesial = ant_h / ah_norm
            used_affine_fallback = True

    s_search_min = max(0.0, total_len - 18.0)
    cand_mask = arc_mm >= s_search_min - 1e-9
    cand_indices = np.flatnonzero(cand_mask)
    if cand_indices.size < 2:
        return 0.0, False, None, _tuple3(exit_tan), used_affine_fallback

    foramen_pt = pts_lps[-1]
    projs = (pts_lps[cand_indices] - foramen_pt[None, :]) @ d_mesial
    best_loc = int(np.argmax(projs))
    max_proj = float(projs[best_loc])
    apex_idx = int(cand_indices[best_loc])
    if max_proj <= 1e-9 or apex_idx >= n_pts - 1:
        return 0.0, False, None, _tuple3(exit_tan), used_affine_fallback

    loop_len = _clean_float(max_proj)
    loop_present = bool(loop_len >= threshold_mm - _BOUNDARY_EPS_MM)
    apex_pt = pts_lps[apex_idx]
    if float(np.dot(apex_pt - foramen_pt, d_mesial)) <= 1e-9:
        return 0.0, False, None, _tuple3(exit_tan), used_affine_fallback
    apex_lps = _tuple3(apex_pt)
    return loop_len, loop_present, apex_lps, _tuple3(exit_tan), used_affine_fallback


def _label_canal_components(
    bool_mask: np.ndarray,
    int_labels: Optional[np.ndarray],
) -> Tuple[List[Tuple[int, Tuple[int, int, int, int, int, int, np.ndarray], int]], int, bool]:
    """Return ``(components, count, merged_multilabel_fallback)`` per 26-connected region."""
    struct26 = np.ones((3, 3, 3), dtype=np.int8)
    components: List[Tuple[int, Tuple[int, int, int, int, int, int, np.ndarray], int]] = []
    next_id = 1

    def _collect_from_binary(src: np.ndarray) -> None:
        nonlocal next_id
        bb = _tight_bbox_kji(src)
        if bb is None:
            return
        k0, k1, j0, j1, i0, i1 = bb
        sub = src[k0:k1, j0:j1, i0:i1]
        labeled, n_comp = ndimage.label(sub, structure=struct26)
        if n_comp == 0:
            return
        counts = np.bincount(labeled.ravel())[1:]
        objs = ndimage.find_objects(labeled)
        for lbl_idx in range(n_comp):
            cnt = int(counts[lbl_idx])
            sl = objs[lbl_idx]
            if sl is None:
                continue
            sk, sj, si = sl
            comp_sub = labeled[sk, sj, si] == (lbl_idx + 1)
            gk0, gk1 = k0 + sk.start, k0 + sk.stop
            gj0, gj1 = j0 + sj.start, j0 + sj.stop
            gi0, gi1 = i0 + si.start, i0 + si.stop
            components.append((next_id, (gk0, gk1, gj0, gj1, gi0, gi1, comp_sub), cnt))
            next_id += 1

    merged_fallback = False
    if int_labels is not None:
        uniq = np.unique(int_labels[bool_mask])
        if 1 < int(uniq.size) <= _MAX_MULTI_LABELS:
            for val in uniq:
                _collect_from_binary(int_labels == val)
            return components, next_id - 1, False
        if int(uniq.size) > _MAX_MULTI_LABELS:
            merged_fallback = True

    _collect_from_binary(bool_mask)
    return components, next_id - 1, merged_fallback


def _extract_single_canal_component(
    comp_id: int,
    gk0: int,
    gk1: int,
    gj0: int,
    gj1: int,
    gi0: int,
    gi1: int,
    comp_sub: np.ndarray,
    voxel_count: int,
    aff: np.ndarray,
    inv_aff: np.ndarray,
    spacing_xyz: np.ndarray,
    *,
    up_hat: np.ndarray,
    ant_hat: np.ndarray,
    ant_explicit: Optional[np.ndarray],
    step_mm: float,
    anterior_loop_threshold_mm: float,
    smooth_sigma_mm: Optional[float],
    max_bbox_voxels: int,
) -> Tuple[IANCanalResult, np.ndarray]:
    if voxel_count < 2:
        raise AnatomyExtractionError("thành phần ống thần kinh có < 2 voxel — không dựng được trục")
    pad = 1
    bbox_voxels = (gk1 - gk0 + 2 * pad) * (gj1 - gj0 + 2 * pad) * (gi1 - gi0 + 2 * pad)
    if bbox_voxels > max_bbox_voxels:
        raise AnatomyExtractionError(
            f"hộp bao ống thần kinh có {bbox_voxels} voxel > max_bbox_voxels={max_bbox_voxels}"
        )

    sub_pad = np.pad(comp_sub, pad, mode="constant", constant_values=False)
    offset_kji = np.array([gk0 - pad, gj0 - pad, gi0 - pad], dtype=np.int64)
    sp_min = float(spacing_xyz.min())
    sp_max = float(spacing_xyz.max())

    # Canonical normalized voxel metric guarantees bit-identical EDT and Dijkstra predecessor
    # chains across arbitrary SE(3) rotations/translations (prevents ~1e-16 spacing drift flips).
    metric_spacing, metric_scale = _canonical_metric_spacing(spacing_xyz)
    mx, my, mz = float(metric_spacing[0]), float(metric_spacing[1]), float(metric_spacing[2])
    edt_metric = ndimage.distance_transform_edt(sub_pad, sampling=(mz, my, mx))
    g_euclid, g_ridge, kji_fg, edt_fg_metric = _build_weighted_graph_26(
        sub_pad, edt_metric, metric_spacing, center_bias=2.0
    )
    edt_sub = edt_metric * metric_scale
    edt_fg = edt_fg_metric * metric_scale

    fg_ijk = np.column_stack(
        (kji_fg[:, 2] + offset_kji[2], kji_fg[:, 1] + offset_kji[1], kji_fg[:, 0] + offset_kji[0])
    ).astype(np.float64)
    fg_lps = _ijk_to_lps(fg_ijk, aff)
    centroid_ijk = np.mean(fg_ijk, axis=0)
    centroid_lps = _ijk_to_lps(centroid_ijk[None, :], aff)[0]

    # Double-sweep pure-Euclidean geodesic diameter: finds true topological endpoints (SE(3)-invariant).
    seed_idx = int(np.argmax(edt_fg_metric))
    d0 = dijkstra(g_euclid, directed=False, indices=seed_idx, return_predecessors=False)
    if not np.all(np.isfinite(d0)):
        raise AnatomyExtractionError("thành phần ống thần kinh không liên thông 26-lân cận")
    end_a_idx = int(np.argmax(d0))
    d_from_a = dijkstra(g_euclid, directed=False, indices=end_a_idx, return_predecessors=False)
    end_b_idx = int(np.argmax(d_from_a))
    if end_a_idx == end_b_idx:
        raise AnatomyExtractionError("không tìm được hai đầu mút phân biệt cho ống thần kinh")

    # Ridge-weighted minimal path between endpoints pulls centerline cleanly to EDT axis.
    dist_ridge, pred = dijkstra(g_ridge, directed=False, indices=end_a_idx, return_predecessors=True)
    if not math.isfinite(float(dist_ridge[end_b_idx])):
        raise AnatomyExtractionError("không dựng được đường trục giữa nối hai đầu ống thần kinh")

    chain = [end_b_idx]
    while chain[-1] != end_a_idx:
        prev = int(pred[chain[-1]])
        if prev < 0:
            raise AnatomyExtractionError("predecessor lỗi khi truy vết trục giữa ống thần kinh")
        chain.append(prev)
    chain.reverse()
    chain_arr = np.asarray(chain, dtype=np.int64)
    raw_pts = fg_lps[chain_arr].copy()
    raw_edt = edt_fg[chain_arr].copy()

    # Order posterior mandibular foramen -> anterior mental foramen in intrinsic voxel frame.
    rot_cols = aff[:3, :3] / spacing_xyz[None, :]
    ant_ijk = _snap_axis_vec3(rot_cols.T @ ant_hat)
    d_end_metric = (fg_ijk[chain_arr[0]] - fg_ijk[chain_arr[-1]]) * metric_spacing
    if float(np.dot(d_end_metric, ant_ijk)) > 0.0:
        raw_pts = raw_pts[::-1].copy()
        raw_edt = raw_edt[::-1].copy()
        post_idx, ment_idx = end_b_idx, end_a_idx
    else:
        post_idx, ment_idx = end_a_idx, end_b_idx

    # Center endpoints transversely on their terminal cap slabs (preserves total length).
    d_from_post_m = (
        d_from_a
        if post_idx == end_a_idx
        else dijkstra(g_euclid, directed=False, indices=post_idx, return_predecessors=False)
    )
    d_from_ment_m = (
        d_from_a
        if ment_idx == end_a_idx
        else dijkstra(g_euclid, directed=False, indices=ment_idx, return_predecessors=False)
    )
    d_from_post = d_from_post_m * metric_scale
    d_from_ment = d_from_ment_m * metric_scale
    r_interior_med = float(np.median(raw_edt))
    post_center, post_axis = _center_cap_endpoint(
        raw_pts, raw_edt, fg_lps, d_from_post, r_interior_med, sp_max, is_start=True
    )
    ment_center, ment_axis = _center_cap_endpoint(
        raw_pts, raw_edt, fg_lps, d_from_ment, r_interior_med, sp_max, is_start=False
    )
    post_snapped = _snap_cap_endpoint_in_mask(
        post_center, post_axis, inv_aff, sub_pad, edt_sub, offset_kji, sp_max
    )
    if post_snapped is not None:
        raw_pts[0] = post_snapped
        _straighten_cap_lead(raw_pts, raw_edt, r_interior_med, inv_aff, sub_pad, edt_sub, offset_kji, is_start=True)
    ment_snapped = _snap_cap_endpoint_in_mask(
        ment_center, ment_axis, inv_aff, sub_pad, edt_sub, offset_kji, sp_max
    )
    if ment_snapped is not None:
        raw_pts[-1] = ment_snapped
        _straighten_cap_lead(raw_pts, raw_edt, r_interior_med, inv_aff, sub_pad, edt_sub, offset_kji, is_start=False)

    pts_out, arc_out, pts_dense, arc_dense = _cubic_smooth_in_mask(
        raw_pts,
        raw_edt,
        inv_aff,
        sub_pad,
        edt_sub,
        offset_kji,
        spacing_xyz,
        step_mm,
        smooth_sigma_mm,
    )

    edt_samples = _sample_edt_at_lps(pts_out, inv_aff, edt_sub, offset_kji)
    rad_floor = 0.5 * sp_min
    radii_arr = np.maximum(edt_samples - 0.5 * sp_max, rad_floor)

    loop_len, loop_present, apex_lps, exit_tan, used_affine_fallback = _detect_anterior_loop(
        pts_dense,
        arc_dense,
        up_hat=up_hat,
        ant_hat=ant_hat,
        anterior_dir_explicit=ant_explicit,
        threshold_mm=anterior_loop_threshold_mm,
    )

    canal_warnings: List[str] = []
    if used_affine_fallback:
        canal_warnings.append(
            "Không đủ đoạn thân ngang trước lỗ cằm; đã dùng hướng trước theo affine, cần bác sĩ duyệt."
        )
    if loop_present:
        canal_warnings.append(
            f"Quai trước lỗ cằm {loop_len:.1f} mm, cảnh báo All-on-4 implant nghiêng sau; cần bác sĩ duyệt CBCT."
        )
    if float(np.median(radii_arr)) < BSR_OBSERVED_CANAL_RADIUS_MM - _BOUNDARY_EPS_MM:
        canal_warnings.append(
            "Bán kính EDT thấp hơn mức tham khảo quan sát BSR 1.25 mm; cần bác sĩ kiểm tra độ dày ống."
        )

    res = IANCanalResult(
        side="midline",
        component_id=int(comp_id),
        voxel_count=int(voxel_count),
        centerline_lps=tuple(_tuple3(p) for p in pts_out),
        radii_mm=tuple(_clean_float(r) for r in radii_arr),
        arc_length_mm=tuple(_clean_float(s) for s in arc_out),
        total_length_mm=_clean_float(float(arc_out[-1])),
        posterior_foramen_lps=_tuple3(pts_out[0]),
        mental_foramen_lps=_tuple3(pts_out[-1]),
        mental_foramen_exit_tangent_lps=exit_tan,
        anterior_loop_apex_lps=apex_lps,
        anterior_loop_length_mm=_clean_float(loop_len),
        anterior_loop_present=bool(loop_present),
        warnings=tuple(canal_warnings),
    )
    return res, centroid_lps


def extract_ian_canals_from_mask(
    ian_mask: np.ndarray,
    affine_lps: np.ndarray,
    mandible_mask: Optional[np.ndarray] = None,
    occlusal_up_lps: Optional[Sequence[float]] = None,
    *,
    step_mm: float = 1.0,
    min_voxels: int = 20,
    anterior_loop_threshold_mm: float = ANTERIOR_LOOP_THRESHOLD_MM,
    anterior_dir_lps: Optional[Sequence[float]] = None,
    right_to_left_lps: Optional[Sequence[float]] = None,
    smooth_sigma_mm: Optional[float] = None,
    max_bbox_voxels: int = 4_000_000,
) -> IANExtractionReport:
    """Extract bilateral IAN mandibular canal centerlines and mental-foramen anterior loops.

    Parameters:
        ian_mask: 3D binary or non-negative integer mask ``[k, j, i]`` (or ``LabelMap``).
        affine_lps: Right-handed orthogonal ``4x4`` voxel ``(i, j, k)`` -> ``CBCT_LPS`` (mm).
        mandible_mask: Optional matching 3D mandible mask used to anchor midsagittal side assignment.
        occlusal_up_lps: Optional superior/occlusal unit vector in ``CBCT_LPS``
            (default: normalized affine ``+k`` column; no world-axis fallback).
        step_mm: Uniform arc-length resampling interval in mm (default ``1.0``).
        min_voxels: Minimum foreground voxel count to retain a canal component (default ``20``).
        anterior_loop_threshold_mm: Anterior-loop warning threshold in mm (default ``1.0``).
        anterior_dir_lps: Optional explicit patient-anterior unit vector in ``CBCT_LPS``.
        right_to_left_lps: Optional explicit patient-right-to-left unit vector in ``CBCT_LPS``.
        smooth_sigma_mm: Optional smoothing window scale in mm.
        max_bbox_voxels: Safety ceiling on per-component cropped bounding-box voxel count.
    """
    aff, inv_aff, spacing_xyz = _validate_affine_lps(affine_lps, "affine_lps")
    step = _validate_positive_float(step_mm, "step_mm")
    min_vox = _validate_positive_int(min_voxels, "min_voxels")
    loop_thr = _validate_positive_float(
        anterior_loop_threshold_mm, "anterior_loop_threshold_mm", allow_zero=True
    )
    sigma_opt = (
        None if smooth_sigma_mm is None else _validate_positive_float(smooth_sigma_mm, "smooth_sigma_mm")
    )
    max_bb = _validate_positive_int(max_bbox_voxels, "max_bbox_voxels")

    bool_ian, int_ian = _unpack_mask_3d(
        ian_mask, aff, "ian_mask", allow_empty=False, preserve_int_labels=True
    )

    mandible_centroid: Optional[np.ndarray] = None
    if mandible_mask is not None:
        bool_mand, _ = _unpack_mask_3d(mandible_mask, aff, "mandible_mask", allow_empty=False)
        if bool_mand.shape != bool_ian.shape:
            raise AnatomyExtractionError(
                f"mandible_mask: shape {bool_mand.shape} khác ian_mask {bool_ian.shape}"
            )
        mk, mj, mi = np.nonzero(bool_mand)
        mand_ijk = np.column_stack((mi, mj, mk)).astype(np.float64)
        mandible_centroid = np.mean(_ijk_to_lps(mand_ijk, aff), axis=0)

    ant_explicit = (
        None if anterior_dir_lps is None else _validate_unit_vec3(anterior_dir_lps, "anterior_dir_lps")
    )
    up_hat, ant_hat, left_hat = _resolve_anatomical_axes(
        aff, occlusal_up_lps, anterior_dir_lps, right_to_left_lps
    )

    raw_components, _, merged_multilabel_fallback = _label_canal_components(bool_ian, int_ian)
    kept_components: List[Tuple[int, Tuple[int, int, int, int, int, int, np.ndarray], int]] = []
    rejected_components = 0
    rejected_voxels = 0
    for cid, payload, cnt in raw_components:
        if cnt < min_vox:
            rejected_components += 1
            rejected_voxels += cnt
        else:
            kept_components.append((cid, payload, cnt))

    if not kept_components:
        raise AnatomyExtractionError(
            f"không còn thành phần ống thần kinh nào đạt min_voxels={min_vox} — fail closed"
        )

    extracted: List[Tuple[IANCanalResult, np.ndarray]] = []
    for cid, (gk0, gk1, gj0, gj1, gi0, gi1, comp_sub), cnt in kept_components:
        res, centroid_lps = _extract_single_canal_component(
            cid,
            gk0,
            gk1,
            gj0,
            gj1,
            gi0,
            gi1,
            comp_sub,
            cnt,
            aff,
            inv_aff,
            spacing_xyz,
            up_hat=up_hat,
            ant_hat=ant_hat,
            ant_explicit=ant_explicit,
            step_mm=step,
            anterior_loop_threshold_mm=loop_thr,
            smooth_sigma_mm=sigma_opt,
            max_bbox_voxels=max_bb,
        )
        extracted.append((res, centroid_lps))

    if mandible_centroid is not None:
        midline_lps = mandible_centroid
    elif len(extracted) >= 2:
        # Use midpoint of the two largest components along left_hat.
        top2 = sorted(extracted, key=lambda item: -item[0].voxel_count)[:2]
        midline_lps = 0.5 * (top2[0][1] + top2[1][1])
    else:
        midline_lps = _volume_center_lps(bool_ian.shape, aff)

    final_canals: List[IANCanalResult] = []
    for res, centroid_lps in extracted:
        side = _assign_side(centroid_lps, midline_lps, left_hat)
        final_canals.append(
            IANCanalResult(
                side=side,
                component_id=res.component_id,
                voxel_count=res.voxel_count,
                centerline_lps=res.centerline_lps,
                radii_mm=res.radii_mm,
                arc_length_mm=res.arc_length_mm,
                total_length_mm=res.total_length_mm,
                posterior_foramen_lps=res.posterior_foramen_lps,
                mental_foramen_lps=res.mental_foramen_lps,
                mental_foramen_exit_tangent_lps=res.mental_foramen_exit_tangent_lps,
                anterior_loop_apex_lps=res.anterior_loop_apex_lps,
                anterior_loop_length_mm=res.anterior_loop_length_mm,
                anterior_loop_present=res.anterior_loop_present,
                warnings=res.warnings,
            )
        )

    side_rank = {"right": 0, "left": 1, "midline": 2}
    final_canals.sort(key=lambda c: (side_rank.get(c.side, 3), -c.voxel_count, -c.total_length_mm, c.component_id))

    left_list = [c for c in final_canals if c.side == "left"]
    right_list = [c for c in final_canals if c.side == "right"]
    left_canal = left_list[0] if left_list else None
    right_canal = right_list[0] if right_list else None

    def _max_interior_gap_mm(side_canals: List[IANCanalResult]) -> float:
        """Largest nearest-neighbor gap between fragmented segments on the same side (mm)."""
        if len(side_canals) < 2:
            return 0.0
        # Minimum spanning gap across same-side centerlines using cKDTree (O(N log N), SE(3)-invariant).
        max_edge = 0.0
        best_pts = [np.asarray(c.centerline_lps, dtype=np.float64) for c in side_canals]
        trees = [cKDTree(pts) for pts in best_pts]
        visited = {0}
        while len(visited) < len(best_pts):
            best_d = math.inf
            best_j = -1
            for i_vis in visited:
                tree_i = trees[i_vis]
                for j_cand in range(len(best_pts)):
                    if j_cand in visited:
                        continue
                    dists, _ = tree_i.query(best_pts[j_cand], k=1)
                    d_ij = float(np.min(dists))
                    if d_ij < best_d:
                        best_d = d_ij
                        best_j = j_cand
            if best_j < 0 or not math.isfinite(best_d):
                break
            visited.add(best_j)
            if best_d > max_edge:
                max_edge = best_d
        return _clean_float(max_edge)

    left_gap_mm = _max_interior_gap_mm(left_list)
    right_gap_mm = _max_interior_gap_mm(right_list)

    report_warnings: List[str] = []
    if merged_multilabel_fallback:
        report_warnings.append(
            f"Số nhãn số nguyên trong mask ống thần kinh vượt {_MAX_MULTI_LABELS}; đã gộp theo vùng liên thông 26-lân cận, cần bác sĩ kiểm tra."
        )
    if len(left_list) > 1:
        report_warnings.append(
            f"Phát hiện {len(left_list)} mảnh ống thần kinh bên trái; cần bác sĩ kiểm tra gián đoạn."
        )
        if left_gap_mm > OSS_CANAL_GAP_DISQUALIFIES_MM:
            report_warnings.append(
                f"Phát hiện hở {left_gap_mm:.1f} mm giữa các mảnh ống thần kinh bên trái; cần bác sĩ duyệt CBCT."
            )
    if len(right_list) > 1:
        report_warnings.append(
            f"Phát hiện {len(right_list)} mảnh ống thần kinh bên phải; cần bác sĩ kiểm tra gián đoạn."
        )
        if right_gap_mm > OSS_CANAL_GAP_DISQUALIFIES_MM:
            report_warnings.append(
                f"Phát hiện hở {right_gap_mm:.1f} mm giữa các mảnh ống thần kinh bên phải; cần bác sĩ duyệt CBCT."
            )
    for canal in final_canals:
        report_warnings.extend(canal.warnings)

    return IANExtractionReport(
        canals=tuple(final_canals),
        left_canal=left_canal,
        right_canal=right_canal,
        rejected_components=rejected_components,
        rejected_voxels=rejected_voxels,
        voxel_spacing_mm=_tuple3(spacing_xyz),
        step_mm=step,
        anterior_loop_threshold_mm=loop_thr,
        min_voxels=min_vox,
        left_interior_gap_mm=left_gap_mm,
        right_interior_gap_mm=right_gap_mm,
        warnings=tuple(report_warnings),
    )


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
