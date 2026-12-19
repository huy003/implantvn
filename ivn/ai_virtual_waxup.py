"""S3-AI-8: AI Prosthetic Virtual Wax-Up & Contralateral Mirror Crown Predictor.

Pure Python/NumPy/SciPy (Python 3.9+ AST compatible), strictly ``CBCT_LPS`` (mm),
SE(3)-invariant virtual wax-up engine supporting Blue Sky Plan style
"Add Virtual Tooth / Prosthetic-Driven Planning" workflows:

1. **Anatomical FDI Crown Priors (``FDI_ANATOMICAL_PRIORS``):**
   Wheeler/Nelson permanent dentition reference dimensions (mesiodistal width,
   buccolingual width, cervico-incisal/occlusal crown height, tooth class,
   emergence profile offset, and palatal/lingual screw-channel offset ratio)
   for all 32 permanent FDI teeth (``11..18, 21..28, 31..38, 41..48``), with
   symmetric lookup helper ``contralateral_fdi(fdi)``.
2. **Two-Mode Virtual Crown Proposal (``propose_virtual_waxup``):**
   - Mode A (``source="contralateral_mirror"``): Reflects a validated closed
     contralateral tooth mesh across the sagittal symmetry plane, flips
     triangle winding to preserve outward normals and positive signed volume,
     aligns into the target edentulous site frame, and clamps mesiodistal
     scaling within safe anatomical bounds ``[0.75, 1.25]`` to clear adjacent
     contacts by ``target_contact_clearance_mm``.
   - Mode B (``source="parametric_anatomical"``): Synthesizes a closed,
     watertight, manifold, outward-oriented genus-0 triangle mesh sculpted per
     tooth class (``incisor``, ``canine``, ``premolar``, ``molar``) inside the
     bounded mesiodistal span, buccolingual ridge envelope, and available
     vertical height minus ``occlusal_clearance_mm`` (warning when vertical
     restorative space ``< 5.0 mm``).
3. **Prosthetic-Driven Implant Target Axis & Screw-Channel Analysis
   (``compute_prosthetic_target_axis``):**
   Computes the coronal prosthetic screw-channel target axis (compatible with
   ``ivn.asc_emergence_qc``), central occlusal fossa exit for posterior teeth
   and palatal/lingual cingulum exit for anterior teeth (avoiding labial
   esthetic perforation), bone-vs-prosthetic angulation, restoration feasibility
   (``straight_screw_retained`` <= 5 deg, ``angulated_screw_channel_asc``
   5..25 deg, ``cement_or_custom_abutment_required`` > 25 deg), occlusal
   clearance, and mesiodistal contact clearance.

Every output is marked ``ESTIMATED`` / ``draft_ai=True`` with
``clinician_approval_required=True`` and requires clinician confirmation.
Zero patient PHI, zero bone-density claims, zero network calls.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from ivn.crown_eval import CrownEvalError, check_generated_crown, load_crown_size_preset
from ivn.mesh_selfint import self_intersections

_PRESET_DIR = Path(__file__).resolve().parents[1] / "config" / "presets"
_CROWN_SIZE_PRESET_PATH = _PRESET_DIR / "crown_size_bsr_observed.json"
_CROWN_TIBASE_PRESET_PATH = _PRESET_DIR / "crown_tibase_bsr_observed.json"
_PROSTHETIC_PRESET_PATH = _PRESET_DIR / "prosthetic_bsr_observed.json"
PRESET_SOURCE_BSR_OBSERVED = "bsr_observed"

__all__ = [
    "VirtualWaxupError",
    "FdiCrownPrior",
    "FDI_ANATOMICAL_PRIORS",
    "ProstheticAxisAnalysis",
    "VirtualWaxupProposal",
    "load_waxup_bsr_presets",
    "contralateral_fdi",
    "get_fdi_prior",
    "verify_watertight_manifold",
    "compute_prosthetic_target_axis",
    "propose_virtual_waxup",
]


class VirtualWaxupError(ValueError):
    """Fail-closed domain error for invalid wax-up inputs, geometry, or topology."""


def load_waxup_bsr_presets(preset_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load verified BSR-observed crown size, Ti-base, and prosthetic presets.

    Fail-closed: requires ``preset_source == "bsr_observed"`` and
    ``requires_doctor_confirmation is True`` on every JSON file.
    """
    base = _PRESET_DIR if preset_dir is None else Path(preset_dir)
    size_preset = load_crown_size_preset(base / "crown_size_bsr_observed.json")
    try:
        tibase_data = json.loads((base / "crown_tibase_bsr_observed.json").read_text(encoding="utf-8"))
        prosth_data = json.loads((base / "prosthetic_bsr_observed.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VirtualWaxupError(f"Failed to load wax-up/prosthetic BSR presets: {exc}") from exc

    for label, data in (
        ("crown_tibase_bsr_observed.json", tibase_data),
        ("prosthetic_bsr_observed.json", prosth_data),
    ):
        if (
            not isinstance(data, dict)
            or data.get("preset_source") != PRESET_SOURCE_BSR_OBSERVED
            or data.get("requires_doctor_confirmation") is not True
        ):
            raise VirtualWaxupError(
                f"{label}: requires preset_source='bsr_observed' and requires_doctor_confirmation=true"
            )

    tibase_params = tibase_data["bsr_observations"]["crown_tibase"]["parameters"]
    tibase_bevel = tibase_data["bsr_observations"]["crown_tibase"]["emergence_profile"]["parameters"]
    margin_obs = prosth_data["bsr_observations"]["margin"]["parameters"]
    bottom_obs = prosth_data["bsr_observations"]["crown_bottom"]["parameters"]
    margin_ivn = prosth_data["ivn_parameters"]["margin"]["parameters"]

    return {
        "preset_source": PRESET_SOURCE_BSR_OBSERVED,
        "requires_doctor_confirmation": True,
        "crown_size": {
            "min_xyz_mm": size_preset.min_xyz_mm,
            "max_xyz_mm": size_preset.max_xyz_mm,
            "x_correction_mm": size_preset.x_correction_mm,
            "max_shift_mm": size_preset.max_shift_mm,
            "preset_source": size_preset.preset_source,
        },
        "crown_tibase": {
            "min_thickness_mm": float(tibase_params["min_thickness_mm"]["value"]),
            "bsr_r08_observed_h_mm": float(tibase_params["min_thickness_mm"]["bsr_r08_observed_h_mm"]),
            "tibase_margin_mm": float(tibase_params["tibase_margin_mm"]["value"]),
            "chimney_cut_below_top_mm": float(tibase_params["chimney_cut_below_top_mm"]["value"]),
            "chimney_extension_mm": float(tibase_params["chimney_extension_mm"]["value"]),
            "screw_channel_enabled": bool(tibase_params["screw_channel_enabled"]["value"]),
            "screw_channel_polygon_sides": int(tibase_params["screw_channel_polygon_sides"]["value"]),
            "bevel_height_h_mm": float(tibase_bevel["bevel_height_h_mm"]["value"]),
            "bevel_factor": float(tibase_bevel["bevel_factor"]["value"]),
            "margin_z_offset_mm": float(tibase_bevel["margin_z_offset_mm"]["value"]),
            "bevel_sides": int(tibase_bevel["sides"]["value"]),
        },
        "prosthetic": {
            "margin_snap_radius_mm": float(margin_obs["snap_radius_mm"]),
            "margin_subdivision_max_edge_mm": float(margin_obs["subdivision_max_edge_mm"]),
            "margin_min_perimeter_mm": float(margin_ivn["min_perimeter_mm"]),
            "margin_max_perimeter_mm": float(margin_ivn["max_perimeter_mm"]),
            "crown_bottom_bias_c": float(bottom_obs["bias_c"]),
            "crown_bottom_no_cement_gap_mm": float(bottom_obs["no_cement_gap_mm"]),
            "crown_bottom_transition_len_mm": float(bottom_obs["transition_len_mm"]),
        },
    }


# Default prosthetic wax-up design parameters (ESTIMATED, draft_ai — NOT clinical approval gates).
DEFAULT_TARGET_CONTACT_CLEARANCE_MM: float = 0.05
DEFAULT_OCCLUSAL_CLEARANCE_MM: float = 0.5
MIN_VERTICAL_SPACE_WARNING_MM: float = 5.0
MIN_MD_SCALE_BOUND: float = 0.75
MAX_MD_SCALE_BOUND: float = 1.25
STRAIGHT_SCREW_MAX_DEG: float = 5.0
ASC_MAX_DEG: float = 25.0

_DEFAULT_N_LAT: int = 32
_DEFAULT_N_LON: int = 48
_MIN_VECTOR_NORM: float = 1e-9
_COLLINEAR_SIN_TOL: float = 1e-6
_DEGEN_AREA_TOL_MM2: float = 1e-12
_CROSS_ROUNDOFF_FACTOR: float = 64.0 * float(np.finfo(np.float64).eps)
_MIN_SIGNED_VOLUME_MM3: float = 1e-12
_RAY_BARY_TOL: float = 1e-9
_LABIAL_NORMAL_TOL: float = 1e-6
_ANGLE_ULP_TOL_DEG: float = 1e-12
_NON_ORTHO_WARN_DEG: float = 10.0
_ANTERIOR_PALATAL_FRACS: Tuple[float, ...] = (
    1.0, 1.15, 1.30, 1.45, 1.60, 1.75, 1.90, 0.85, 0.70, 0.55, 0.40, 0.25
)


@dataclass(frozen=True)
class FdiCrownPrior:
    """Wheeler/Nelson anatomical crown reference dimensions in millimeters."""

    fdi: int
    arch: str
    tooth_class: str
    md_width_mm: float
    bl_width_mm: float
    crown_height_mm: float
    emergence_profile_offset_mm: float
    screw_lingual_offset_ratio: float


# Wheeler/Nelson permanent tooth average crown dimensions (mm), strictly symmetric left/right.
# screw_lingual_offset_ratio shifts the screw exit palatally/lingually (-buccal_normal_lps)
# as a fraction of the buccolingual half-width for incisors and canines; posterior teeth use 0.0.
# Note: kept intentionally distinct from BSR EXE!14143d420 1D missing-tooth-counting tables
# (used in ivn.fdi_assign / ivn.ai_bone_site_analyzer), whose jaw selector flag is unverified
# statically (R-11 §3) and which lack BL width, height, emergence offset, and screw ratios.
_QUADRANT_SPECS: Dict[Tuple[str, int], Tuple[str, float, float, float, float, float]] = {
    # (arch, slot) -> (tooth_class, md_mm, bl_mm, height_mm, emergence_offset_mm, lingual_ratio)
    ("maxillary", 1): ("incisor", 8.5, 7.0, 10.5, 1.4, 0.42),
    ("maxillary", 2): ("incisor", 6.5, 6.0, 9.0, 1.0, 0.42),
    ("maxillary", 3): ("canine", 7.5, 8.0, 10.0, 1.4, 0.35),
    ("maxillary", 4): ("premolar", 7.0, 9.0, 8.5, 1.5, 0.0),
    ("maxillary", 5): ("premolar", 7.0, 9.0, 8.5, 1.5, 0.0),
    ("maxillary", 6): ("molar", 10.0, 11.0, 7.5, 2.2, 0.0),
    ("maxillary", 7): ("molar", 9.0, 11.0, 7.0, 2.0, 0.0),
    ("maxillary", 8): ("molar", 8.5, 10.0, 6.5, 1.8, 0.0),
    ("mandibular", 1): ("incisor", 5.0, 6.0, 9.0, 0.8, 0.38),
    ("mandibular", 2): ("incisor", 5.5, 6.5, 9.5, 0.8, 0.38),
    ("mandibular", 3): ("canine", 7.0, 7.5, 11.0, 1.2, 0.35),
    ("mandibular", 4): ("premolar", 7.0, 7.5, 8.5, 1.4, 0.0),
    ("mandibular", 5): ("premolar", 7.0, 8.0, 8.0, 1.5, 0.0),
    ("mandibular", 6): ("molar", 11.0, 10.5, 7.5, 2.2, 0.0),
    ("mandibular", 7): ("molar", 10.5, 10.0, 7.0, 2.0, 0.0),
    ("mandibular", 8): ("molar", 10.0, 9.5, 7.0, 1.8, 0.0),
}

_CONTRALATERAL_QUADRANT: Dict[int, int] = {1: 2, 2: 1, 3: 4, 4: 3}


def _build_fdi_priors() -> Dict[int, FdiCrownPrior]:
    priors: Dict[int, FdiCrownPrior] = {}
    for quadrant in (1, 2, 3, 4):
        arch = "maxillary" if quadrant in (1, 2) else "mandibular"
        for slot in range(1, 9):
            fdi = quadrant * 10 + slot
            t_cls, md_mm, bl_mm, h_mm, emerg_mm, ling_ratio = _QUADRANT_SPECS[(arch, slot)]
            priors[fdi] = FdiCrownPrior(
                fdi=fdi,
                arch=arch,
                tooth_class=t_cls,
                md_width_mm=md_mm,
                bl_width_mm=bl_mm,
                crown_height_mm=h_mm,
                emergence_profile_offset_mm=emerg_mm,
                screw_lingual_offset_ratio=ling_ratio,
            )
    return priors


FDI_ANATOMICAL_PRIORS: Dict[int, FdiCrownPrior] = _build_fdi_priors()


@dataclass(frozen=True)
class ProstheticAxisAnalysis:
    """Prosthetic-driven screw-channel target axis and clearance analysis (``CBCT_LPS``)."""

    fdi: int
    tooth_class: str
    prosthetic_axis_lps: Tuple[float, float, float]
    screw_exit_lps_mm: Tuple[float, float, float]
    cervical_anchor_lps_mm: Tuple[float, float, float]
    exit_normal_lps: Tuple[float, float, float]
    exit_buccal_offset_mm: float
    restoration_mode: str
    angulation_vs_bone_deg: float
    occlusal_clearance_mm: Optional[float]
    mesial_clearance_mm: Optional[float]
    distal_clearance_mm: Optional[float]
    mesial_distal_clearance_mm: Optional[float]
    warnings_vi: Tuple[str, ...] = ()


@dataclass(frozen=True)
class VirtualWaxupProposal:
    """Immutable prosthetic virtual wax-up crown proposal in ``CBCT_LPS`` (mm)."""

    fdi: int
    source: str
    vertices_mm: np.ndarray
    faces: np.ndarray
    signed_volume_mm3: float
    md_width_mm: float
    bl_width_mm: float
    crown_height_mm: float
    prosthetic_axis_lps: Tuple[float, float, float]
    screw_exit_lps_mm: Tuple[float, float, float]
    restoration_mode: str
    angulation_vs_bone_deg: float
    occlusal_clearance_mm: Optional[float]
    mesial_clearance_mm: Optional[float] = None
    distal_clearance_mm: Optional[float] = None
    mesial_distal_clearance_mm: Optional[float] = None
    md_scale_factor: float = 1.0
    draft_ai: bool = True
    clinician_approval_required: bool = True
    warnings_vi: Tuple[str, ...] = ()
    frame: str = "CBCT_LPS"
    crown_size_preset_source: str = PRESET_SOURCE_BSR_OBSERVED
    crown_size_checked_mm: Optional[Tuple[float, float, float]] = None
    crown_size_shift_mm: Optional[float] = None

    def __post_init__(self) -> None:
        if self.draft_ai is not True or self.clinician_approval_required is not True:
            raise VirtualWaxupError("VirtualWaxupProposal must remain draft_ai=True with clinician_approval_required=True")
        if self.frame != "CBCT_LPS":
            raise VirtualWaxupError(f"VirtualWaxupProposal.frame must be 'CBCT_LPS', got {self.frame!r}")
        verts = np.array(self.vertices_mm, dtype=np.float64, copy=True)
        tris = np.array(self.faces, dtype=np.int32, copy=True)
        verts.setflags(write=False)
        tris.setflags(write=False)
        object.__setattr__(self, "vertices_mm", verts)
        object.__setattr__(self, "faces", tris)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return a strictly JSON-serializable summary without raw vertex arrays or PHI."""
        prior = get_fdi_prior(self.fdi)
        return {
            "fdi": int(self.fdi),
            "arch": prior.arch,
            "tooth_class": prior.tooth_class,
            "source": str(self.source),
            "frame": str(self.frame),
            "n_vertices": int(self.vertices_mm.shape[0]),
            "n_faces": int(self.faces.shape[0]),
            "signed_volume_mm3": _clean_zero(self.signed_volume_mm3),
            "md_width_mm": _clean_zero(self.md_width_mm),
            "bl_width_mm": _clean_zero(self.bl_width_mm),
            "crown_height_mm": _clean_zero(self.crown_height_mm),
            "md_scale_factor": _clean_zero(self.md_scale_factor),
            "prosthetic_axis_lps": [_clean_zero(v) for v in self.prosthetic_axis_lps],
            "screw_exit_lps_mm": [_clean_zero(v) for v in self.screw_exit_lps_mm],
            "restoration_mode": str(self.restoration_mode),
            "angulation_vs_bone_deg": _clean_zero(self.angulation_vs_bone_deg),
            "occlusal_clearance_mm": None if self.occlusal_clearance_mm is None else _clean_zero(self.occlusal_clearance_mm),
            "mesial_clearance_mm": None if self.mesial_clearance_mm is None else _clean_zero(self.mesial_clearance_mm),
            "distal_clearance_mm": None if self.distal_clearance_mm is None else _clean_zero(self.distal_clearance_mm),
            "mesial_distal_clearance_mm": (
                None if self.mesial_distal_clearance_mm is None else _clean_zero(self.mesial_distal_clearance_mm)
            ),
            "evidence_label": "ESTIMATED",
            "crown_size_preset_source": str(self.crown_size_preset_source),
            "crown_size_checked_mm": (
                None if self.crown_size_checked_mm is None else [_clean_zero(v) for v in self.crown_size_checked_mm]
            ),
            "crown_size_shift_mm": None if self.crown_size_shift_mm is None else _clean_zero(self.crown_size_shift_mm),
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
            "warnings_vi": list(self.warnings_vi),
        }


# ---------------------------------------------------------------------------
# Validation helpers (fail closed -> VirtualWaxupError)
# ---------------------------------------------------------------------------


def _clean_zero(value: float) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise VirtualWaxupError(f"Expected finite float, got {value!r}")
    return 0.0 if fval == 0.0 else fval


def _has_bool(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == bool or obj.dtype.kind == "b":
            return True
        if obj.dtype == object:
            return any(_has_bool(item) for item in obj.flat)
        return False
    if isinstance(obj, (list, tuple)):
        return any(_has_bool(item) for item in obj)
    return False


def _validate_fdi(fdi: Any) -> int:
    if isinstance(fdi, (bool, np.bool_)) or not isinstance(fdi, (int, np.integer)):
        raise VirtualWaxupError(f"FDI tooth number must be a permanent int (not bool), got {fdi!r}")
    val = int(fdi)
    if val not in FDI_ANATOMICAL_PRIORS:
        raise VirtualWaxupError(f"Invalid permanent FDI tooth number: {val}")
    return val


def get_fdi_prior(fdi: int) -> FdiCrownPrior:
    """Return the Wheeler/Nelson anatomical prior for permanent FDI tooth ``fdi``."""
    return FDI_ANATOMICAL_PRIORS[_validate_fdi(fdi)]


def contralateral_fdi(fdi: int) -> int:
    """Return the symmetric contralateral permanent FDI tooth number (e.g. 11<->21, 36<->46)."""
    val = _validate_fdi(fdi)
    quadrant = val // 10
    slot = val % 10
    return _CONTRALATERAL_QUADRANT[quadrant] * 10 + slot


def _validate_real(
    value: Any,
    name: str,
    *,
    min_value: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    if _has_bool(value) or isinstance(value, (str, bytes, dict, list, tuple, complex, np.complexfloating)):
        raise VirtualWaxupError(f"{name} must be a finite real scalar, got {type(value).__name__}")
    if isinstance(value, np.ndarray):
        if value.ndim != 0 or value.dtype.kind not in "fiu":
            raise VirtualWaxupError(f"{name} must be a scalar numeric value")
        value = value.item()
        if isinstance(value, (bool, np.bool_)):
            raise VirtualWaxupError(f"{name} must not be bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise VirtualWaxupError(f"{name} must be a finite real scalar, got {type(value).__name__}")
    try:
        out = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VirtualWaxupError(f"{name} cannot be converted to float64") from exc
    if not math.isfinite(out):
        raise VirtualWaxupError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min:
            if not (out > min_value):
                raise VirtualWaxupError(f"{name} must be > {min_value}, got {out}")
        else:
            if not (out >= min_value):
                raise VirtualWaxupError(f"{name} must be >= {min_value}, got {out}")
    return _clean_zero(out)


def _validate_vec3(value: Any, name: str) -> np.ndarray:
    if value is None or isinstance(value, (str, bytes, dict)) or _has_bool(value):
        raise VirtualWaxupError(f"{name} must be a 3-element finite numeric vector")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VirtualWaxupError(f"{name} must be a numeric vector") from exc
    if raw.dtype == object or raw.dtype.kind not in "fiu" or raw.ndim != 1 or raw.shape != (3,):
        raise VirtualWaxupError(f"{name} must have shape (3,) and numeric dtype, got {raw.shape} {raw.dtype}")
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise VirtualWaxupError(f"{name} contains non-finite values")
    return arr


def _validate_unit_vec3(value: Any, name: str) -> np.ndarray:
    arr = _validate_vec3(value, name)
    vmax = float(np.max(np.abs(arr)))
    if not math.isfinite(vmax) or vmax <= _MIN_VECTOR_NORM:
        raise VirtualWaxupError(f"{name} must be a non-zero finite direction vector")
    scaled = arr / vmax
    norm = math.hypot(float(scaled[0]), float(scaled[1]), float(scaled[2]))
    if not math.isfinite(norm) or norm <= 0.0:
        raise VirtualWaxupError(f"{name} normalization failed")
    unit = scaled / norm
    if not np.all(np.isfinite(unit)):
        raise VirtualWaxupError(f"{name} contains non-finite normalized components")
    return unit


def _validate_points_nx3(value: Any, name: str) -> np.ndarray:
    if value is None or isinstance(value, (str, bytes, dict)) or _has_bool(value):
        raise VirtualWaxupError(f"{name} must be a non-empty (K, 3) finite numeric array")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VirtualWaxupError(f"{name} must be a numeric array") from exc
    if raw.dtype == object or raw.dtype.kind not in "fiu" or raw.ndim != 2 or raw.shape[1] != 3 or raw.shape[0] < 1:
        raise VirtualWaxupError(f"{name} must have numeric shape (K>=1, 3), got {raw.shape} {raw.dtype}")
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise VirtualWaxupError(f"{name} contains NaN/Inf")
    return arr


def _tuple3(vec: np.ndarray) -> Tuple[float, float, float]:
    return (_clean_zero(float(vec[0])), _clean_zero(float(vec[1])), _clean_zero(float(vec[2])))


def _build_site_frame(
    arch_tangent_lps: Any,
    buccal_normal_lps: Any,
    occlusal_normal_lps: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Construct an SE(3)-covariant orthonormal site basis ``(t_hat, b_hat, u_hat)``.

    ``u_hat`` is preserved exactly as unit ``occlusal_normal_lps``.
    ``b_hat`` is the unit orthogonal projection of ``buccal_normal_lps`` onto the
    plane perpendicular to ``u_hat``.
    ``t_hat`` is collinear with ``cross(u_hat, b_hat)`` and oriented to match
    the sign of ``arch_tangent_lps``.
    """
    warnings: List[str] = []
    t_in = _validate_unit_vec3(arch_tangent_lps, "arch_tangent_lps")
    b_in = _validate_unit_vec3(buccal_normal_lps, "buccal_normal_lps")
    u_hat = _validate_unit_vec3(occlusal_normal_lps, "occlusal_normal_lps")

    b_perp = b_in - float(np.dot(b_in, u_hat)) * u_hat
    b_perp_norm = float(np.linalg.norm(b_perp))
    if not math.isfinite(b_perp_norm) or b_perp_norm <= _COLLINEAR_SIN_TOL:
        raise VirtualWaxupError("buccal_normal_lps is collinear with occlusal_normal_lps")
    b_hat = b_perp / b_perp_norm

    t_axis = np.cross(u_hat, b_hat)
    t_axis_norm = float(np.linalg.norm(t_axis))
    if not math.isfinite(t_axis_norm) or t_axis_norm <= _MIN_VECTOR_NORM:
        raise VirtualWaxupError("Failed to construct orthonormal site frame")
    t_axis = t_axis / t_axis_norm

    t_proj = float(np.dot(t_in, t_axis))
    if abs(t_proj) <= _COLLINEAR_SIN_TOL:
        raise VirtualWaxupError("arch_tangent_lps lies in the buccal-occlusal plane (degenerate site frame)")
    t_hat = t_axis if t_proj >= 0.0 else -t_axis

    max_dev_deg = max(
        math.degrees(math.acos(float(np.clip(abs(float(np.dot(b_in, b_hat))), 0.0, 1.0)))),
        math.degrees(math.acos(float(np.clip(abs(float(np.dot(t_in, t_hat))), 0.0, 1.0)))),
    )
    if max_dev_deg > _NON_ORTHO_WARN_DEG:
        warnings.append(
            "Hệ trục vùng mất răng không hoàn toàn trực giao; đã trực giao hóa theo trục mặt nhai và trục ngoài-trong."
        )
    return t_hat, b_hat, u_hat, warnings


def _signed_volume_shifted(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Translation-stabilized enclosed signed volume (mm^3) for a closed oriented mesh."""
    origin = vertices[int(faces[0, 0])]
    v0 = vertices[faces[:, 0]] - origin
    v1 = vertices[faces[:, 1]] - origin
    v2 = vertices[faces[:, 2]] - origin
    cross = np.cross(v1, v2)
    return float(np.sum(np.einsum("ij,ij->i", v0, cross)) / 6.0)


def _validate_mesh_arrays(vertices: Any, faces: Any, *, name: str = "mesh") -> Tuple[np.ndarray, np.ndarray]:
    if vertices is None or faces is None or _has_bool(vertices) or _has_bool(faces):
        raise VirtualWaxupError(f"{name}: vertices/faces must be numeric arrays (not bool or None)")
    try:
        v_raw = np.asarray(vertices)
        f_raw = np.asarray(faces)
    except (TypeError, ValueError, OverflowError) as exc:
        raise VirtualWaxupError(f"{name}: invalid mesh arrays") from exc
    if v_raw.dtype == object or v_raw.dtype.kind not in "fiu" or v_raw.ndim != 2 or v_raw.shape[1] != 3:
        raise VirtualWaxupError(f"{name}: vertices must have numeric shape (N, 3), got {v_raw.shape} {v_raw.dtype}")
    if f_raw.dtype == object or f_raw.dtype.kind not in "iu" or f_raw.ndim != 2 or f_raw.shape[1] != 3:
        raise VirtualWaxupError(f"{name}: faces must have integer shape (M, 3), got {f_raw.shape} {f_raw.dtype}")
    if v_raw.shape[0] < 4 or f_raw.shape[0] < 4:
        raise VirtualWaxupError(f"{name}: closed mesh requires at least 4 vertices and 4 faces")
    if int(f_raw.min()) < 0 or int(f_raw.max()) >= int(v_raw.shape[0]):
        raise VirtualWaxupError(f"{name}: face index out of range [0, {v_raw.shape[0] - 1}]")
    v = np.ascontiguousarray(v_raw, dtype=np.float64)
    f = np.ascontiguousarray(f_raw, dtype=np.int64)
    if not np.all(np.isfinite(v)):
        raise VirtualWaxupError(f"{name}: vertices contain NaN/Inf")
    if np.any((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])):
        raise VirtualWaxupError(f"{name}: face contains duplicate vertex indices")
    return v, f


def _verify_watertight_manifold_checked(
    vertices: Any, faces: Any, *, name: str = "mesh"
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Validate and verify closed watertight genus-0 outward non-self-intersecting mesh."""
    v, f = _validate_mesh_arrays(vertices, faces, name=name)
    n_faces = int(f.shape[0])
    used_verts = np.unique(f)
    n_used_verts = int(used_verts.shape[0])

    # Triangle area & SE(3)-invariant collinearity check (translation-invariant edge vectors).
    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    n2 = np.cross(e1, e2)
    n2_norms = np.linalg.norm(n2, axis=1)
    areas = 0.5 * n2_norms
    e1_norms = np.linalg.norm(e1, axis=1)
    e2_norms = np.linalg.norm(e2, axis=1)
    rel_tol = _CROSS_ROUNDOFF_FACTOR * e1_norms * e2_norms
    bad_tri = (
        ~np.isfinite(areas)
        | ~np.isfinite(rel_tol)
        | (areas <= _DEGEN_AREA_TOL_MM2)
        | (n2_norms <= rel_tol)
    )
    if bool(np.any(bad_tri)):
        n_bad = int(np.sum(bad_tri))
        raise VirtualWaxupError(f"{name}: detected {n_bad} degenerate zero-area triangle(s)")

    # Directed half-edges and undirected edges.
    e01 = f[:, [0, 1]]
    e12 = f[:, [1, 2]]
    e20 = f[:, [2, 0]]
    directed = np.concatenate((e01, e12, e20), axis=0)
    undirected = np.sort(directed, axis=1)

    if int(v.shape[0]) < (1 << 32):
        d_keys = (directed[:, 0].astype(np.uint64) << np.uint64(32)) | directed[:, 1].astype(np.uint64)
        u_keys = (undirected[:, 0].astype(np.uint64) << np.uint64(32)) | undirected[:, 1].astype(np.uint64)
        n_d_uniq = int(np.unique(d_keys).shape[0])
        _, u_counts = np.unique(u_keys, return_counts=True)
        order = np.argsort(u_keys, kind="mergesort")
    else:
        n_d_uniq = int(np.unique(directed, axis=0).shape[0])
        _, u_counts = np.unique(undirected, axis=0, return_counts=True)
        order = np.lexsort((undirected[:, 1], undirected[:, 0]))

    n_bnd = int(np.sum(u_counts == 1))
    n_nm = int(np.sum(u_counts > 2))
    if n_bnd > 0:
        raise VirtualWaxupError(f"{name}: mesh is open / non-watertight ({n_bnd} boundary edges)")
    if n_nm > 0:
        raise VirtualWaxupError(f"{name}: mesh has {n_nm} non-manifold edge(s)")
    if n_d_uniq != 3 * n_faces:
        raise VirtualWaxupError(f"{name}: inconsistent face winding (duplicate directed half-edges)")

    # Single connected component via paired faces sharing each undirected edge.
    face_ids = np.tile(np.arange(n_faces, dtype=np.int64), 3)
    paired_faces = face_ids[order].reshape(-1, 2)
    rows = np.concatenate((paired_faces[:, 0], paired_faces[:, 1]))
    cols = np.concatenate((paired_faces[:, 1], paired_faces[:, 0]))
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_faces, n_faces))
    n_comp, _ = connected_components(adj, directed=False)
    if n_comp != 1:
        raise VirtualWaxupError(f"{name}: expected 1 connected closed shell, found {n_comp}")

    # Pinched / non-manifold vertex check: each vertex link must be a single directed cycle.
    links: Dict[int, Dict[int, int]] = {}
    for row in f.tolist():
        a, b, c = row[0], row[1], row[2]
        links.setdefault(a, {})[b] = c
        links.setdefault(b, {})[c] = a
        links.setdefault(c, {})[a] = b
    for v_idx, nxt_map in links.items():
        deg = len(nxt_map)
        start = next(iter(nxt_map))
        cur = start
        steps = 0
        while True:
            cur = nxt_map.get(cur, -1)
            steps += 1
            if cur == start:
                break
            if cur < 0 or steps >= deg:
                raise VirtualWaxupError(f"{name}: pinched / non-manifold vertex at index {v_idx}")
        if steps != deg:
            raise VirtualWaxupError(f"{name}: pinched / non-manifold vertex at index {v_idx}")

    n_edges = int(u_counts.shape[0])
    euler = n_used_verts - n_edges + n_faces
    if euler != 2:
        raise VirtualWaxupError(f"{name}: Euler characteristic V - E + F = {euler} != 2 (expected genus-0 crown)")

    vol = _signed_volume_shifted(v, f)
    if not math.isfinite(vol) or vol <= _MIN_SIGNED_VOLUME_MM3:
        raise VirtualWaxupError(
            f"{name}: signed volume must be strictly positive (outward normals), got {vol:.6g}"
        )

    # Pure-NumPy Möller + coplanar patch self-intersection gate (zero VTK/Qt imports).
    try:
        n_si, _ = self_intersections(v, f, check_patch=True, backend="numpy")
    except ValueError as exc:
        raise VirtualWaxupError(f"{name}: self-intersection check failed: {exc}") from exc
    if n_si > 0:
        raise VirtualWaxupError(f"{name}: detected {n_si} self-intersecting triangle pair(s)")

    return v, f, _clean_zero(vol)


def verify_watertight_manifold(vertices: Any, faces: Any, *, name: str = "mesh") -> float:
    """Verify closed, watertight, manifold, genus-0 outward-oriented non-self-intersecting mesh.

    Checks:
    - Finite float64 vertices ``(N>=4, 3)`` and integer faces ``(M>=4, 3)`` in bounds
    - Zero degenerate (zero-area or SE(3)-collinear) triangles
    - Every undirected edge shared by exactly 2 triangles
    - Zero duplicate directed half-edges (consistent orientation)
    - Zero pinched / non-manifold vertices (each vertex link is one cycle)
    - Single face-connected component with Euler characteristic ``V - E + F == 2``
    - Strictly positive translation-stabilized enclosed signed volume (``> 0``)
    - Zero self-intersecting or coplanar-overlapping triangle pairs (``check_patch=True``)

    Returns the positive enclosed signed volume in mm^3, or raises
    :class:`VirtualWaxupError` (fail closed) on any violation.
    """
    _, _, vol = _verify_watertight_manifold_checked(vertices, faces, name=name)
    return vol


# ---------------------------------------------------------------------------
# Adjacent & antagonist clearance helpers (SE(3)-invariant in site frame)
# ---------------------------------------------------------------------------


def _partition_adjacent_bounds(
    site_center: np.ndarray,
    t_hat: np.ndarray,
    mesial_pts: Optional[np.ndarray],
    distal_pts: Optional[np.ndarray],
) -> Tuple[Optional[float], Optional[float], Optional[np.ndarray], Optional[np.ndarray]]:
    """Classify adjacent tooth clouds onto negative/positive sides along ``t_hat``.

    Returns ``(lo_bound_t, hi_bound_t, neg_pts, pos_pts)`` where ``lo_bound_t``
    is the maximum projection of the negative-side cloud relative to
    ``site_center`` and ``hi_bound_t`` is the minimum projection of the
    positive-side cloud.
    """
    neg_pts: Optional[np.ndarray] = None
    pos_pts: Optional[np.ndarray] = None
    lo_bound: Optional[float] = None
    hi_bound: Optional[float] = None

    items: List[Tuple[str, np.ndarray, float]] = []
    if mesial_pts is not None:
        m_proj = (mesial_pts - site_center) @ t_hat
        items.append(("mesial", mesial_pts, float(np.median(m_proj))))
    if distal_pts is not None:
        d_proj = (distal_pts - site_center) @ t_hat
        items.append(("distal", distal_pts, float(np.median(d_proj))))

    if len(items) == 2:
        m_med = items[0][2]
        d_med = items[1][2]
        if (m_med <= 0.0 and d_med <= 0.0) or (m_med >= 0.0 and d_med >= 0.0):
            raise VirtualWaxupError("mesial and distal adjacent teeth must lie on opposite sides of site_center_lps_mm")
        if m_med < d_med:
            neg_pts, pos_pts = items[0][1], items[1][1]
        else:
            neg_pts, pos_pts = items[1][1], items[0][1]
    elif len(items) == 1:
        _, pts, med = items[0]
        if med <= 0.0:
            neg_pts = pts
        else:
            pos_pts = pts

    if neg_pts is not None:
        lo_bound = float(np.max((neg_pts - site_center) @ t_hat))
    if pos_pts is not None:
        hi_bound = float(np.min((pos_pts - site_center) @ t_hat))

    if lo_bound is not None and hi_bound is not None and hi_bound <= lo_bound:
        raise VirtualWaxupError(
            f"Adjacent teeth overlap across site center (available mesiodistal gap = {hi_bound - lo_bound:.4g} mm)"
        )
    return lo_bound, hi_bound, neg_pts, pos_pts


def _measure_proximal_clearances(
    crown_vertices: np.ndarray,
    site_center: np.ndarray,
    t_hat: np.ndarray,
    mesial_pts: Optional[np.ndarray],
    distal_pts: Optional[np.ndarray],
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Measure conservative signed proximal clearances along ``t_hat`` (positive=gap, negative=overlap)."""
    if mesial_pts is None and distal_pts is None:
        return None, None, None
    c_t = (crown_vertices - site_center) @ t_hat
    c_min = float(np.min(c_t))
    c_max = float(np.max(c_t))
    c_mid = 0.5 * (c_min + c_max)

    def _side_clearance(pts: Optional[np.ndarray]) -> Optional[float]:
        if pts is None:
            return None
        p_t = (pts - site_center) @ t_hat
        if float(np.median(p_t)) <= c_mid:
            return _clean_zero(c_min - float(np.max(p_t)))
        return _clean_zero(float(np.min(p_t)) - c_max)

    mes_clr = _side_clearance(mesial_pts)
    dis_clr = _side_clearance(distal_pts)
    vals = [x for x in (mes_clr, dis_clr) if x is not None]
    min_clr = _clean_zero(min(vals)) if vals else None
    return mes_clr, dis_clr, min_clr


def _antagonist_min_u_in_footprint(
    antagonist_pts: np.ndarray,
    origin: np.ndarray,
    t_hat: np.ndarray,
    b_hat: np.ndarray,
    u_hat: np.ndarray,
    md_half_mm: float,
    bl_half_mm: float,
) -> Optional[float]:
    """Minimum antagonist projection along ``u_hat`` within the horizontal crown footprint."""
    rel = antagonist_pts - origin
    dt = rel @ t_hat
    db = rel @ b_hat
    du = rel @ u_hat
    mask = (np.abs(dt) <= 1.3 * md_half_mm) & (np.abs(db) <= 1.3 * bl_half_mm)
    if not bool(np.any(mask)):
        return None
    return _clean_zero(float(np.min(du[mask])))


def _measure_occlusal_clearance(
    crown_vertices: np.ndarray,
    origin: np.ndarray,
    t_hat: np.ndarray,
    b_hat: np.ndarray,
    u_hat: np.ndarray,
    antagonist_pts: Optional[np.ndarray],
) -> Optional[float]:
    """Conservative occlusal clearance (mm) = min antagonist height minus max crown height."""
    if antagonist_pts is None:
        return None
    rel_c = crown_vertices - origin
    c_t = rel_c @ t_hat
    c_b = rel_c @ b_hat
    c_u = rel_c @ u_hat
    c_t_mid = 0.5 * (float(np.min(c_t)) + float(np.max(c_t)))
    c_b_mid = 0.5 * (float(np.min(c_b)) + float(np.max(c_b)))
    c_center = origin + c_t_mid * t_hat + c_b_mid * b_hat
    md_half = 0.5 * (float(np.max(c_t)) - float(np.min(c_t)))
    bl_half = 0.5 * (float(np.max(c_b)) - float(np.min(c_b)))
    antag_min_u = _antagonist_min_u_in_footprint(antagonist_pts, c_center, t_hat, b_hat, u_hat, md_half, bl_half)
    if antag_min_u is None:
        return None
    return _clean_zero(antag_min_u - float(np.max(c_u)))


# ---------------------------------------------------------------------------
# Mode A: Contralateral mirror wax-up
# ---------------------------------------------------------------------------


def _mirror_and_fit_contralateral(
    contralateral_mesh: Tuple[Any, Any],
    plane_origin_lps_mm: Any,
    plane_normal_lps: Any,
    site_center: np.ndarray,
    t_hat: np.ndarray,
    b_hat: np.ndarray,
    u_hat: np.ndarray,
    *,
    mesiodistal_span_mm: Optional[float],
    lo_bound: Optional[float],
    hi_bound: Optional[float],
    target_contact_clearance_mm: float,
    min_md_scale: float,
    max_md_scale: float,
) -> Tuple[np.ndarray, np.ndarray, float, List[str]]:
    """Reflect a validated contralateral tooth mesh, flip winding, align & MD-clamp."""
    if not isinstance(contralateral_mesh, (tuple, list)) or len(contralateral_mesh) != 2:
        raise VirtualWaxupError("contralateral_mesh must be a (vertices_mm, faces) tuple")
    v_raw, f_raw = contralateral_mesh
    v_c, f_c, _ = _verify_watertight_manifold_checked(v_raw, f_raw, name="contralateral_mesh")
    if int(v_c.shape[0]) > int(np.iinfo(np.int32).max):
        raise VirtualWaxupError("contralateral_mesh exceeds int32 face-index capacity")

    p0 = _validate_vec3(plane_origin_lps_mm, "plane_origin_lps_mm")
    n_hat = _validate_unit_vec3(plane_normal_lps, "plane_normal_lps")

    # Reflect across plane (p0, n_hat). Sign of n_hat cancels out identically.
    signed_d = (v_c - p0) @ n_hat
    v_ref = v_c - 2.0 * signed_d[:, None] * n_hat
    # Flip triangle winding (0, 2, 1) to restore outward normals and positive signed volume.
    f_ref = np.ascontiguousarray(f_c[:, [0, 2, 1]], dtype=np.int32)

    # Compute bounding-box center over referenced vertices only in the SE(3)-covariant site frame.
    used_idx = np.unique(f_ref)
    rel = v_ref - site_center
    ct = rel @ t_hat
    cb = rel @ b_hat
    cu = rel @ u_hat
    ct_u = ct[used_idx]
    cb_u = cb[used_idx]
    cu_u = cu[used_idx]
    mid_t = 0.5 * (float(np.min(ct_u)) + float(np.max(ct_u)))
    mid_b = 0.5 * (float(np.min(cb_u)) + float(np.max(cb_u)))
    mid_u = 0.5 * (float(np.min(cu_u)) + float(np.max(cu_u)))
    ct -= mid_t
    cb -= mid_b
    cu -= mid_u

    raw_md = float(np.max(ct[used_idx]) - np.min(ct[used_idx]))
    if not math.isfinite(raw_md) or raw_md <= _MIN_VECTOR_NORM:
        raise VirtualWaxupError("Reflected contralateral mesh has degenerate mesiodistal width")

    warnings: List[str] = []
    target_clear_span: Optional[float] = None
    shift_t = 0.0

    if lo_bound is not None and hi_bound is not None:
        avail_gap = hi_bound - lo_bound
        target_clear_span = avail_gap - 2.0 * target_contact_clearance_mm
        shift_t = 0.5 * (lo_bound + hi_bound)

    if mesiodistal_span_mm is not None:
        span_clear = mesiodistal_span_mm - 2.0 * target_contact_clearance_mm
        target_clear_span = span_clear if target_clear_span is None else min(target_clear_span, span_clear)

    scale_md = 1.0
    if target_clear_span is not None:
        if target_clear_span <= 0.0:
            scale_md = min_md_scale
            warnings.append(
                f"Khoảng gần-xa quá hẹp ngay cả khi thu nhỏ mão về giới hạn {min_md_scale:.2f}x; có nguy cơ chạm lấn răng kế cận."
            )
        else:
            desired_scale = target_clear_span / raw_md
            if desired_scale < min_md_scale:
                scale_md = min_md_scale
                warnings.append(
                    f"Khoảng gần-xa quá hẹp ngay cả khi thu nhỏ mão về giới hạn {min_md_scale:.2f}x; có nguy cơ chạm lấn răng kế cận."
                )
            elif desired_scale > max_md_scale:
                scale_md = max_md_scale
                warnings.append(
                    f"Khoảng gần-xa rộng vượt giới hạn phóng đại {max_md_scale:.2f}x; cần bác sĩ đánh giá tỷ lệ mão hoặc khe thưa."
                )
            else:
                scale_md = desired_scale

    ct_scaled = ct * scale_md
    if lo_bound is not None and hi_bound is None:
        # Single adjacent tooth on negative side: translate only if needed to maintain clearance.
        cur_min = float(np.min(ct_scaled[used_idx]))
        min_allowed = lo_bound + target_contact_clearance_mm
        if cur_min < min_allowed:
            shift_t = min_allowed - cur_min
    elif hi_bound is not None and lo_bound is None:
        # Single adjacent tooth on positive side: translate only if needed to maintain clearance.
        cur_max = float(np.max(ct_scaled[used_idx]))
        max_allowed = hi_bound - target_contact_clearance_mm
        if cur_max > max_allowed:
            shift_t = max_allowed - cur_max

    v_out = (
        site_center[None, :]
        + (ct_scaled + shift_t)[:, None] * t_hat[None, :]
        + cb[:, None] * b_hat[None, :]
        + cu[:, None] * u_hat[None, :]
    )
    v_out = np.ascontiguousarray(v_out, dtype=np.float64)
    return v_out, f_ref, _clean_zero(scale_md), warnings


# ---------------------------------------------------------------------------
# Mode B: Parametric anatomical superellipsoid wax-up (genus-0 watertight)
# ---------------------------------------------------------------------------


def _signed_pow(x: np.ndarray, exp: float) -> np.ndarray:
    return np.sign(x) * np.power(np.abs(x), exp)


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _uv_sphere_connectivity(n_lat: int, n_lon: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate unit-sphere angles ``(phi, theta)`` and outward genus-0 triangle faces.

    Vertices layout: ``0`` = south pole (cervical), ``1 .. (n_lat-1)*n_lon`` = rings
    from south to north, last index = north pole (occlusal center).
    Guaranteed ``V - E + F == 2`` with consistent outward winding.
    """
    n_rings = n_lat - 1
    phis = np.linspace(-0.5 * math.pi, 0.5 * math.pi, n_lat + 1)[1:-1]
    thetas = np.linspace(0.0, 2.0 * math.pi, n_lon, endpoint=False)
    phi_grid, theta_grid = np.meshgrid(phis, thetas, indexing="ij")
    phi_flat = phi_grid.ravel()
    theta_flat = theta_grid.ravel()

    south_idx = 0
    north_idx = 1 + n_rings * n_lon

    faces_list: List[List[int]] = []
    # South cap (outward normal points -z).
    for j in range(n_lon):
        j1 = (j + 1) % n_lon
        faces_list.append([south_idx, 1 + j1, 1 + j])

    # Interior quads (outward normal points radially outward).
    for i in range(n_rings - 1):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            j1 = (j + 1) % n_lon
            a = row0 + j
            b = row0 + j1
            c = row1 + j1
            d = row1 + j
            faces_list.append([a, b, c])
            faces_list.append([a, c, d])

    # North cap (outward normal points +z).
    top_row = 1 + (n_rings - 1) * n_lon
    for j in range(n_lon):
        j1 = (j + 1) % n_lon
        faces_list.append([north_idx, top_row + j, top_row + j1])

    faces = np.ascontiguousarray(faces_list, dtype=np.int32)
    return phi_flat, theta_flat, faces


def _sculpt_local_crown_coords(
    tooth_class: str,
    md_mm: float,
    bl_mm: float,
    height_mm: float,
    *,
    n_lat: int = _DEFAULT_N_LAT,
    n_lon: int = _DEFAULT_N_LON,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize a closed, non-self-intersecting sculpted tooth crown in local ``(x_md, y_bl, z_occ)``.

    Conventions: ``+y`` = buccal/labial, ``-y`` = lingual/palatal, ``+z`` = occlusal/incisal.
    """
    if n_lat < 8 or n_lon < 12:
        raise VirtualWaxupError("Parametric crown grid requires n_lat >= 8 and n_lon >= 12")
    phi, theta, faces = _uv_sphere_connectivity(n_lat, n_lon)
    u = np.sin(phi)
    r_lat = np.cos(phi)
    cx = np.cos(theta)
    cy = np.sin(theta)

    # All rings remain on a strictly single-valued graph on top and bottom caps,
    # guaranteeing zero self-intersections and positive signed volume.
    if tooth_class == "incisor":
        e_xy = 0.78
        base_r = np.power(r_lat, 0.72)
        sx = _signed_pow(cx, e_xy)
        sy = _signed_pow(cy, e_xy)
        # Cervical MD narrowing widening up to proximal contacts and broad incisal edge.
        taper_md = 0.72 + 0.28 * _smoothstep(-0.98, 0.10, u) - 0.08 * _smoothstep(0.75, 1.0, u)
        # Full BL at cingulum/middle third, tapering cleanly to an incisal wedge coronally.
        taper_bl = 0.76 + 0.24 * _smoothstep(-0.98, -0.15, u) - 0.68 * _smoothstep(-0.05, 0.96, u)
        taper_bl = np.clip(taper_bl, 0.24, 1.0)
        x_raw = base_r * sx * taper_md
        y_raw = base_r * sy * taper_bl
        # Subtle labial convexity and palatal cingulum bulge + lingual fossa concavity.
        incisal_shift = 0.14 * _smoothstep(-0.15, 0.95, u)
        cingulum = -0.14 * np.exp(-((u + 0.28) / 0.28) ** 2) * np.exp(-(sx / 0.75) ** 2) * np.clip(-cy, 0.0, 1.0)
        lingual_fossa = 0.16 * np.exp(-((u - 0.36) / 0.32) ** 2) * np.exp(-(sx / 0.62) ** 2) * np.clip(-cy, 0.0, 1.0)
        y_raw = y_raw + incisal_shift + cingulum + lingual_fossa
        z_raw = _signed_pow(u, 0.68)
        # Slightly flatter cervical base and gently arched incisal edge.
        z_raw = z_raw + 0.04 * _smoothstep(0.45, 1.0, u) * np.exp(-(sx / 0.8) ** 2)
        north_pt = np.array([0.0, 0.14, 1.04], dtype=np.float64)
        south_pt = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    elif tooth_class == "canine":
        e_xy = 0.84
        base_r = np.power(r_lat, 0.70)
        sx = _signed_pow(cx, e_xy)
        sy = _signed_pow(cy, e_xy)
        taper_md = 0.74 + 0.26 * _smoothstep(-0.98, 0.05, u) - 0.18 * _smoothstep(0.55, 1.0, u)
        taper_bl = 0.78 + 0.22 * _smoothstep(-0.98, -0.12, u) - 0.50 * _smoothstep(0.05, 0.96, u)
        taper_bl = np.clip(taper_bl, 0.38, 1.0)
        x_raw = base_r * sx * taper_md
        y_raw = base_r * sy * taper_bl
        labial_ridge = 0.10 * np.exp(-(sx / 0.45) ** 2) * np.clip(cy, 0.0, 1.0)
        cingulum = -0.12 * np.exp(-((u + 0.25) / 0.28) ** 2) * np.exp(-(sx / 0.72) ** 2) * np.clip(-cy, 0.0, 1.0)
        y_raw = y_raw + labial_ridge + cingulum
        # Pointed single cusp centered slightly labial of midline.
        w_top = _smoothstep(0.32, 0.98, u)
        xn = x_raw
        yn = y_raw
        cusp = 0.24 * np.exp(-((xn / 0.42) ** 2 + ((yn - 0.08) / 0.45) ** 2))
        z_raw = 0.86 * _signed_pow(u, 0.65) + w_top * cusp
        north_pt = np.array([0.0, 0.0, 0.86 + 0.24 * math.exp(-((0.08 / 0.45) ** 2))], dtype=np.float64)
        south_pt = np.array([0.0, 0.0, -0.86], dtype=np.float64)

    elif tooth_class == "premolar":
        e_xy = 0.68
        base_r = np.power(r_lat, 0.56)
        sx = _signed_pow(cx, e_xy)
        sy = _signed_pow(cy, e_xy)
        taper = 0.78 + 0.22 * _smoothstep(-0.98, -0.05, u) - 0.06 * _smoothstep(0.55, 0.96, u)
        x_raw = base_r * sx * taper
        y_raw = base_r * sy * taper
        w_top = _smoothstep(0.45, 0.94, u)
        # Bi-cuspid buccal (+y) and lingual (-y) lobes separated by central MD groove.
        buccal_cusp = 0.24 * np.exp(-((x_raw / 0.55) ** 2 + ((y_raw - 0.52) / 0.34) ** 2))
        lingual_cusp = 0.17 * np.exp(-((x_raw / 0.52) ** 2 + ((y_raw + 0.52) / 0.34) ** 2))
        central_groove = -0.14 * np.exp(-((x_raw / 0.70) ** 2 + (y_raw / 0.22) ** 2))
        marginal = 0.06 * np.exp(-((np.abs(x_raw) - 0.76) / 0.20) ** 2) * np.exp(-(y_raw / 0.65) ** 2)
        z_raw = 0.86 * _signed_pow(u, 0.52) + w_top * (buccal_cusp + lingual_cusp + central_groove + marginal)
        north_z = 0.86 + (
            0.24 * math.exp(-((0.52 / 0.34) ** 2))
            + 0.17 * math.exp(-((0.52 / 0.34) ** 2))
            - 0.14
            + 0.06 * math.exp(-((0.76 / 0.20) ** 2))
        )
        north_pt = np.array([0.0, 0.0, north_z], dtype=np.float64)
        south_pt = np.array([0.0, 0.0, -0.86], dtype=np.float64)

    elif tooth_class == "molar":
        e_xy = 0.52
        p_sup = 3.2
        denom = np.power(np.power(r_lat, p_sup) + np.power(np.abs(u), p_sup), 1.0 / p_sup)
        sx = _signed_pow(cx, e_xy)
        sy = _signed_pow(cy, e_xy)
        taper = 0.78 + 0.22 * _smoothstep(-0.98, -0.08, u) - 0.05 * _smoothstep(0.55, 0.96, u)
        x_raw = (r_lat / denom) * sx * taper
        y_raw = (r_lat / denom) * sy * taper
        w_top = _smoothstep(0.42, 0.92, u)
        # 4 cusps with distinct heights (MB > DB > ML > DL) surrounding a smooth central fossa basin at (0, 0).
        c_mb = 0.26 * np.exp(-(((x_raw + 0.58) / 0.30) ** 2 + ((y_raw - 0.56) / 0.30) ** 2))
        c_db = 0.24 * np.exp(-(((x_raw - 0.58) / 0.30) ** 2 + ((y_raw - 0.56) / 0.30) ** 2))
        c_ml = 0.22 * np.exp(-(((x_raw + 0.58) / 0.30) ** 2 + ((y_raw + 0.56) / 0.30) ** 2))
        c_dl = 0.20 * np.exp(-(((x_raw - 0.58) / 0.30) ** 2 + ((y_raw + 0.56) / 0.30) ** 2))
        central_fossa = -0.10 * np.exp(-((x_raw / 0.42) ** 4 + (y_raw / 0.42) ** 4))
        relief = c_mb + c_db + c_ml + c_dl + central_fossa
        z_raw = 0.84 * (u / denom) + w_top * relief
        r0 = (0.58 / 0.30) ** 2 + (0.56 / 0.30) ** 2
        e0 = math.exp(-r0)
        north_z = 0.84 + ((0.26 + 0.24 + 0.22 + 0.20) * e0 - 0.10)
        north_pt = np.array([0.0, 0.0, north_z], dtype=np.float64)
        south_pt = np.array([0.0, 0.0, -0.84], dtype=np.float64)
    else:
        raise VirtualWaxupError(f"Unsupported tooth_class: {tooth_class!r}")

    rings = np.column_stack((x_raw, y_raw, z_raw))
    local_v = np.vstack((south_pt[None, :], rings, north_pt[None, :]))

    # Exact bounding-box centering & scaling to requested (md_mm, bl_mm, height_mm).
    vmin = local_v.min(axis=0)
    vmax = local_v.max(axis=0)
    span = vmax - vmin
    if np.any(span <= _MIN_VECTOR_NORM) or not np.all(np.isfinite(span)):
        raise VirtualWaxupError("Synthesized crown has degenerate local extent")
    mid = 0.5 * (vmin + vmax)
    target = np.array([md_mm, bl_mm, height_mm], dtype=np.float64)
    scaled = (local_v - mid[None, :]) * (target / span)[None, :]
    return np.ascontiguousarray(scaled, dtype=np.float64), faces


def _synthesize_parametric_crown(
    prior: FdiCrownPrior,
    site_center: np.ndarray,
    t_hat: np.ndarray,
    b_hat: np.ndarray,
    u_hat: np.ndarray,
    *,
    mesiodistal_span_mm: Optional[float],
    buccolingual_width_mm: Optional[float],
    available_height_mm: Optional[float],
    lo_bound: Optional[float],
    hi_bound: Optional[float],
    antagonist_pts: Optional[np.ndarray],
    target_contact_clearance_mm: float,
    occlusal_clearance_mm: float,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Size and map a closed anatomical parametric tooth crown into ``CBCT_LPS``."""
    warnings: List[str] = []

    # 1. Mesiodistal width & center shift.
    md_target = prior.md_width_mm
    shift_t = 0.0
    clear_span: Optional[float] = None
    if lo_bound is not None and hi_bound is not None:
        clear_span = (hi_bound - lo_bound) - 2.0 * target_contact_clearance_mm
        shift_t = 0.5 * (lo_bound + hi_bound)
    if mesiodistal_span_mm is not None:
        span_clear = mesiodistal_span_mm - 2.0 * target_contact_clearance_mm
        clear_span = span_clear if clear_span is None else min(clear_span, span_clear)

    if clear_span is not None:
        if clear_span <= 0.0:
            raise VirtualWaxupError("Available mesiodistal space after contact clearance must be > 0 mm")
        md_target = clear_span
        if md_target < MIN_MD_SCALE_BOUND * prior.md_width_mm:
            warnings.append(
                "Khoảng gần-xa quá hẹp ngay cả khi thu nhỏ mão về giới hạn 0.75x; có nguy cơ chạm lấn răng kế cận."
            )
        elif md_target > MAX_MD_SCALE_BOUND * prior.md_width_mm:
            warnings.append(
                "Khoảng gần-xa rộng vượt giới hạn phóng đại 1.25x; cần bác sĩ đánh giá tỷ lệ mão hoặc khe thưa."
            )
    if lo_bound is not None and hi_bound is None:
        min_allowed = lo_bound + target_contact_clearance_mm
        if -0.5 * md_target < min_allowed:
            shift_t = min_allowed + 0.5 * md_target
    elif hi_bound is not None and lo_bound is None:
        max_allowed = hi_bound - target_contact_clearance_mm
        if 0.5 * md_target > max_allowed:
            shift_t = max_allowed - 0.5 * md_target

    # 2. Buccolingual width (capped by ridge envelope if supplied).
    bl_target = prior.bl_width_mm
    if buccolingual_width_mm is not None:
        if buccolingual_width_mm < prior.bl_width_mm:
            bl_target = buccolingual_width_mm
            warnings.append(
                "Bề rộng ngoài-trong đã được giới hạn theo sống hàm hiện có; cần bác sĩ xác nhận đường viền thoát nướu."
            )

    # 3. Crown height & vertical occlusal space check.
    h_target = prior.crown_height_mm
    shift_u = 0.0
    if available_height_mm is not None:
        if available_height_mm < MIN_VERTICAL_SPACE_WARNING_MM:
            warnings.append(
                "Không gian phục hình theo chiều đứng không đủ (< 5.0 mm); cần đánh giá nâng khớp hoặc điều chỉnh vị trí implant."
            )
        usable_h = available_height_mm - occlusal_clearance_mm
        if usable_h <= 0.0:
            raise VirtualWaxupError(
                f"available_height_mm ({available_height_mm:.4g}) must exceed occlusal_clearance_mm ({occlusal_clearance_mm:.4g})"
            )
        h_target = usable_h
    elif antagonist_pts is not None:
        footprint_origin = site_center + shift_t * t_hat
        antag_min_u = _antagonist_min_u_in_footprint(
            antagonist_pts, footprint_origin, t_hat, b_hat, u_hat, 0.5 * md_target, 0.5 * bl_target
        )
        if antag_min_u is not None:
            cervical_u = -0.5 * prior.crown_height_mm
            vertical_space = antag_min_u - cervical_u
            if vertical_space < MIN_VERTICAL_SPACE_WARNING_MM:
                warnings.append(
                    "Không gian phục hình theo chiều đứng không đủ (< 5.0 mm); cần đánh giá nâng khớp hoặc điều chỉnh vị trí implant."
                )
            usable_h = vertical_space - occlusal_clearance_mm
            if usable_h <= 0.0:
                raise VirtualWaxupError(
                    "Insufficient inter-arch space against antagonist points after occlusal clearance"
                )
            if usable_h < h_target:
                h_target = usable_h
                shift_u = cervical_u + 0.5 * h_target

    local_v, faces = _sculpt_local_crown_coords(prior.tooth_class, md_target, bl_target, h_target)

    # Guarantee right-handed mapping into LPS: e_md = b_hat x u_hat (det([e_md, b_hat, u_hat]) == +1),
    # preserving positive volume, buccal (+b_hat), occlusal (+u_hat), and SE(3) covariance.
    e_md = np.cross(b_hat, u_hat)
    e_md /= float(np.linalg.norm(e_md))
    center_mapped = site_center + shift_t * t_hat + shift_u * u_hat
    v_lps = (
        center_mapped[None, :]
        + local_v[:, 0:1] * e_md[None, :]
        + local_v[:, 1:2] * b_hat[None, :]
        + local_v[:, 2:3] * u_hat[None, :]
    )
    return np.ascontiguousarray(v_lps, dtype=np.float64), faces, warnings


# ---------------------------------------------------------------------------
# Prosthetic screw-channel target axis & exit ray-casting (SE(3)-invariant)
# ---------------------------------------------------------------------------


def _ray_vertical_top_hit(
    local_v: np.ndarray,
    faces: np.ndarray,
    q_t: float,
    q_b: float,
) -> Optional[Tuple[float, np.ndarray]]:
    """Intersect vertical ray ``(q_t, q_b, u)`` in direction ``+u`` with triangle mesh.

    Returns ``(max_u_hit, unit_outward_normal_local)`` or ``None`` if no hit.
    """
    v0 = local_v[faces[:, 0]]
    v1 = local_v[faces[:, 1]]
    v2 = local_v[faces[:, 2]]

    x0, y0 = v0[:, 0], v0[:, 1]
    x1, y1 = v1[:, 0], v1[:, 1]
    x2, y2 = v2[:, 0], v2[:, 1]

    det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    valid = np.abs(det) > 1e-12
    if not bool(np.any(valid)):
        return None

    idx = np.flatnonzero(valid)
    d = det[idx]
    w0 = ((y1[idx] - y2[idx]) * (q_t - x2[idx]) + (x2[idx] - x1[idx]) * (q_b - y2[idx])) / d
    w1 = ((y2[idx] - y0[idx]) * (q_t - x2[idx]) + (x0[idx] - x2[idx]) * (q_b - y2[idx])) / d
    w2 = 1.0 - w0 - w1

    inside = (
        (w0 >= -_RAY_BARY_TOL)
        & (w1 >= -_RAY_BARY_TOL)
        & (w2 >= -_RAY_BARY_TOL)
    )
    if not bool(np.any(inside)):
        return None

    hit_faces = idx[inside]
    hw0, hw1, hw2 = w0[inside], w1[inside], w2[inside]
    u_hits = hw0 * v0[hit_faces, 2] + hw1 * v1[hit_faces, 2] + hw2 * v2[hit_faces, 2]
    max_u = float(np.max(u_hits))
    top_mask = np.abs(u_hits - max_u) <= 1e-7
    top_ids = hit_faces[top_mask]

    normals = np.cross(v1[top_ids] - v0[top_ids], v2[top_ids] - v0[top_ids])
    norms = np.linalg.norm(normals, axis=1)
    good = norms > 1e-12
    if not bool(np.any(good)):
        return None
    unit_normals = normals[good] / norms[good, None]
    avg_n = unit_normals.mean(axis=0)
    avg_norm = float(np.linalg.norm(avg_n))
    if avg_norm <= 1e-12:
        avg_n = unit_normals[0]
    else:
        avg_n = avg_n / avg_norm
    return _clean_zero(max_u), avg_n


def _classify_restoration_mode(angulation_deg: float) -> Tuple[str, List[str]]:
    if angulation_deg <= STRAIGHT_SCREW_MAX_DEG + _ANGLE_ULP_TOL_DEG:
        return "straight_screw_retained", []
    if angulation_deg <= ASC_MAX_DEG + _ANGLE_ULP_TOL_DEG:
        return "angulated_screw_channel_asc", [
            "Góc lệch trục trong khoảng 5°–25°; cần sử dụng kênh vít nghiêng (ASC) và kiểm tra bề dày thành sứ."
        ]
    return "cement_or_custom_abutment_required", [
        "Góc lệch giữa trục xương và trục phục hình vượt quá 25°; không thể bắt vít trực tiếp hoặc ASC, cần phục hình gắn xi-măng hoặc trụ tùy chỉnh."
    ]


def _compute_prosthetic_target_axis_checked(
    prior: FdiCrownPrior,
    v: np.ndarray,
    f: np.ndarray,
    site_center: np.ndarray,
    t_hat: np.ndarray,
    b_hat: np.ndarray,
    u_hat: np.ndarray,
    frame_warnings: Sequence[str],
    bone_axis_lps: Any,
    *,
    antag_pts: Optional[np.ndarray],
    mes_pts: Optional[np.ndarray],
    dis_pts: Optional[np.ndarray],
    req_contact: float,
    req_occl: float,
) -> ProstheticAxisAnalysis:
    warnings: List[str] = list(frame_warnings)
    if bone_axis_lps is None:
        bone_hat = u_hat.copy()
    else:
        bone_hat = _validate_unit_vec3(bone_axis_lps, "bone_axis_lps")
        if float(np.dot(bone_hat, u_hat)) < 0.0:
            bone_hat = -bone_hat

    # Express crown in SE(3)-invariant site-aligned local frame centered at referenced crown bbox midpoint.
    used_idx = np.unique(f)
    used_v = v[used_idx]
    rel = v - site_center
    ct = rel @ t_hat
    cb = rel @ b_hat
    cu = rel @ u_hat
    ct_u = ct[used_idx]
    cb_u = cb[used_idx]
    cu_u = cu[used_idx]
    mid_t = 0.5 * (float(np.min(ct_u)) + float(np.max(ct_u)))
    mid_b = 0.5 * (float(np.min(cb_u)) + float(np.max(cb_u)))
    mid_u = 0.5 * (float(np.min(cu_u)) + float(np.max(cu_u)))
    local_v = np.column_stack((ct - mid_t, cb - mid_b, cu - mid_u))

    crown_center_lps = site_center + mid_t * t_hat + mid_b * b_hat + mid_u * u_hat
    bl_width = float(np.max(cb_u) - np.min(cb_u))
    min_u_local = float(np.min(local_v[used_idx, 2]))

    # Posterior: central occlusal fossa (0, 0). Anterior: palatal/lingual cingulum (-offset).
    target_t = 0.0
    if prior.tooth_class in ("incisor", "canine"):
        desired_b = -prior.screw_lingual_offset_ratio * (0.5 * bl_width)
        hit: Optional[Tuple[float, np.ndarray]] = None
        chosen_b = desired_b
        neutral_hit: Optional[Tuple[float, np.ndarray]] = None
        neutral_b = desired_b
        saw_labial = False
        for frac in _ANTERIOR_PALATAL_FRACS:
            cand_b = desired_b * frac
            cand_hit = _ray_vertical_top_hit(local_v, f, target_t, cand_b)
            if cand_hit is None:
                continue
            cand_u, cand_n = cand_hit
            if cand_u <= min_u_local + _MIN_VECTOR_NORM:
                continue
            n_b = float(cand_n[1])
            if n_b < -_LABIAL_NORMAL_TOL:
                hit = cand_hit
                chosen_b = cand_b
                break
            if n_b <= _LABIAL_NORMAL_TOL:
                if neutral_hit is None:
                    neutral_hit = cand_hit
                    neutral_b = cand_b
            else:
                saw_labial = True
        if hit is None:
            if neutral_hit is not None:
                hit = neutral_hit
                chosen_b = neutral_b
            elif saw_labial:
                raise VirtualWaxupError(
                    "Anterior screw-channel exit would emerge labially (no palatal/lingual cingulum exit found)"
                )
            else:
                raise VirtualWaxupError("Failed to intersect palatal/lingual screw-channel exit on anterior crown")
        exit_u, exit_n_local = hit
        target_b = chosen_b
    else:
        target_b = 0.0
        hit = _ray_vertical_top_hit(local_v, f, target_t, target_b)
        if hit is None:
            raise VirtualWaxupError("Failed to intersect central occlusal fossa exit on posterior crown")
        exit_u, exit_n_local = hit

    cervical_local = np.array([0.0, 0.0, min_u_local], dtype=np.float64)
    exit_local = np.array([target_t, target_b, exit_u], dtype=np.float64)
    axis_local = exit_local - cervical_local
    axis_norm = float(np.linalg.norm(axis_local))
    if not math.isfinite(axis_norm) or axis_norm <= _MIN_VECTOR_NORM:
        raise VirtualWaxupError("Degenerate prosthetic screw-channel axis (zero crown height)")
    axis_local_hat = axis_local / axis_norm

    def _to_lps_vec(lv: np.ndarray) -> np.ndarray:
        return lv[0] * t_hat + lv[1] * b_hat + lv[2] * u_hat

    prosthetic_hat = _to_lps_vec(axis_local_hat)
    prosthetic_hat /= float(np.linalg.norm(prosthetic_hat))
    exit_n_lps = _to_lps_vec(exit_n_local)
    exit_n_lps /= float(np.linalg.norm(exit_n_lps))

    cervical_lps = crown_center_lps + _to_lps_vec(cervical_local)
    screw_exit_lps = crown_center_lps + _to_lps_vec(exit_local)

    # Exact undirected line-axis angle in [0, 90] (continuous across dot == 0 and bone_hat sign flips).
    cross_norm = float(np.linalg.norm(np.cross(bone_hat, prosthetic_hat)))
    dot_val = abs(float(np.dot(bone_hat, prosthetic_hat)))
    angulation_deg = _clean_zero(math.degrees(math.atan2(cross_norm, dot_val)))
    restoration_mode, mode_warnings = _classify_restoration_mode(angulation_deg)
    warnings.extend(mode_warnings)

    # Clearances against optional antagonist and adjacent tooth clouds.
    measured_occl = _measure_occlusal_clearance(used_v, site_center, t_hat, b_hat, u_hat, antag_pts)
    if antag_pts is not None:
        if measured_occl is None:
            warnings.append(
                "Không tìm thấy bề mặt răng đối diện trong phạm vi mão; không thể ước lượng khoảng hở khớp cắn."
            )
        elif measured_occl < req_occl - 1e-6:
            warnings.append(
                "Khoảng hở khớp cắn với răng đối diện không đủ hoặc bị va chạm; cần điều chỉnh vị trí/chiều cao mão."
            )

    mes_clr, dis_clr, min_md_clr = _measure_proximal_clearances(used_v, site_center, t_hat, mes_pts, dis_pts)
    if min_md_clr is not None and min_md_clr < req_contact - 1e-6:
        warnings.append(
            "Khoảng hở gần-xa nhỏ hơn mức an toàn hoặc có xâm lấn răng kế cận; cần điều chỉnh trước khi duyệt."
        )

    return ProstheticAxisAnalysis(
        fdi=prior.fdi,
        tooth_class=prior.tooth_class,
        prosthetic_axis_lps=_tuple3(prosthetic_hat),
        screw_exit_lps_mm=_tuple3(screw_exit_lps),
        cervical_anchor_lps_mm=_tuple3(cervical_lps),
        exit_normal_lps=_tuple3(exit_n_lps),
        exit_buccal_offset_mm=_clean_zero(target_b),
        restoration_mode=restoration_mode,
        angulation_vs_bone_deg=angulation_deg,
        occlusal_clearance_mm=measured_occl,
        mesial_clearance_mm=mes_clr,
        distal_clearance_mm=dis_clr,
        mesial_distal_clearance_mm=min_md_clr,
        warnings_vi=tuple(warnings),
    )


def compute_prosthetic_target_axis(
    fdi: int,
    vertices_mm: Any,
    faces: Any,
    site_center_lps_mm: Any,
    arch_tangent_lps: Any,
    buccal_normal_lps: Any,
    occlusal_normal_lps: Any,
    bone_axis_lps: Any = None,
    *,
    antagonist_points_lps_mm: Any = None,
    mesial_points_lps_mm: Any = None,
    distal_points_lps_mm: Any = None,
    target_contact_clearance_mm: float = DEFAULT_TARGET_CONTACT_CLEARANCE_MM,
    occlusal_clearance_mm: float = DEFAULT_OCCLUSAL_CLEARANCE_MM,
) -> ProstheticAxisAnalysis:
    """Compute ideal prosthetic screw-channel target axis and feasibility analysis.

    Posterior teeth (``premolar``, ``molar``) exit at the central occlusal fossa
    (``buccal_offset = 0``). Anterior teeth (``incisor``, ``canine``) shift the
    screw exit palatally/lingually along ``-buccal_normal_lps`` into the
    cingulum zone so the screw hole never perforates the labial esthetic surface.

    ``prosthetic_axis_lps`` points coronally (compatible with
    ``ivn.asc_emergence_qc.AscImplantSiteSpec.implant_axis_lps``).
    ``bone_axis_lps`` is treated as an undirected ridge line, so either apical
    (``ivn.crown``) or coronal (``ivn.asc_emergence_qc``) conventions yield the
    same continuous ``angulation_vs_bone_deg`` in ``[0, 90]``.
    """
    prior = get_fdi_prior(fdi)
    v, f, _ = _verify_watertight_manifold_checked(vertices_mm, faces, name="crown_mesh")
    site_center = _validate_vec3(site_center_lps_mm, "site_center_lps_mm")
    t_hat, b_hat, u_hat, frame_warnings = _build_site_frame(
        arch_tangent_lps, buccal_normal_lps, occlusal_normal_lps
    )
    req_contact = _validate_real(target_contact_clearance_mm, "target_contact_clearance_mm", min_value=0.0)
    req_occl = _validate_real(occlusal_clearance_mm, "occlusal_clearance_mm", min_value=0.0)

    antag_pts = (
        None
        if antagonist_points_lps_mm is None
        else _validate_points_nx3(antagonist_points_lps_mm, "antagonist_points_lps_mm")
    )
    mes_pts = None if mesial_points_lps_mm is None else _validate_points_nx3(mesial_points_lps_mm, "mesial_points_lps_mm")
    dis_pts = None if distal_points_lps_mm is None else _validate_points_nx3(distal_points_lps_mm, "distal_points_lps_mm")

    return _compute_prosthetic_target_axis_checked(
        prior,
        v,
        f,
        site_center,
        t_hat,
        b_hat,
        u_hat,
        frame_warnings,
        bone_axis_lps,
        antag_pts=antag_pts,
        mes_pts=mes_pts,
        dis_pts=dis_pts,
        req_contact=req_contact,
        req_occl=req_occl,
    )


# ---------------------------------------------------------------------------
# Public entry point: two-mode virtual wax-up engine
# ---------------------------------------------------------------------------


def propose_virtual_waxup(
    fdi: int,
    site_center_lps_mm: Any,
    arch_tangent_lps: Any,
    buccal_normal_lps: Any,
    occlusal_normal_lps: Any,
    *,
    contralateral_mesh: Optional[Tuple[Any, Any]] = None,
    plane_origin_lps_mm: Any = None,
    plane_normal_lps: Any = None,
    bone_axis_lps: Any = None,
    mesiodistal_span_mm: Optional[float] = None,
    buccolingual_width_mm: Optional[float] = None,
    available_height_mm: Optional[float] = None,
    antagonist_points_lps_mm: Any = None,
    mesial_points_lps_mm: Any = None,
    distal_points_lps_mm: Any = None,
    target_contact_clearance_mm: float = DEFAULT_TARGET_CONTACT_CLEARANCE_MM,
    occlusal_clearance_mm: float = DEFAULT_OCCLUSAL_CLEARANCE_MM,
    min_md_scale: float = MIN_MD_SCALE_BOUND,
    max_md_scale: float = MAX_MD_SCALE_BOUND,
) -> VirtualWaxupProposal:
    """Propose a closed, watertight, outward-oriented virtual wax-up crown in ``CBCT_LPS`` (mm).

    - **Mode A (``contralateral_mirror``):** Activated when ``contralateral_mesh``
      is supplied (requires ``plane_origin_lps_mm`` and ``plane_normal_lps``).
    - **Mode B (``parametric_anatomical``):** Activated when ``contralateral_mesh``
      is ``None``.

    Every returned proposal passes :func:`verify_watertight_manifold` (fail closed),
    uses ``float64`` vertices and ``int32`` faces, and is tagged ``draft_ai=True``
    with ``clinician_approval_required=True``.
    """
    prior = get_fdi_prior(fdi)
    site_center = _validate_vec3(site_center_lps_mm, "site_center_lps_mm")
    t_hat, b_hat, u_hat, frame_warnings = _build_site_frame(
        arch_tangent_lps, buccal_normal_lps, occlusal_normal_lps
    )

    contact_clr = _validate_real(target_contact_clearance_mm, "target_contact_clearance_mm", min_value=0.0)
    occl_clr = _validate_real(occlusal_clearance_mm, "occlusal_clearance_mm", min_value=0.0)
    lo_scale = _validate_real(min_md_scale, "min_md_scale", min_value=0.0, strict_min=True)
    hi_scale = _validate_real(max_md_scale, "max_md_scale", min_value=0.0, strict_min=True)
    if lo_scale > hi_scale:
        raise VirtualWaxupError(f"min_md_scale ({lo_scale}) must be <= max_md_scale ({hi_scale})")

    md_span = (
        None
        if mesiodistal_span_mm is None
        else _validate_real(mesiodistal_span_mm, "mesiodistal_span_mm", min_value=0.0, strict_min=True)
    )
    bl_limit = (
        None
        if buccolingual_width_mm is None
        else _validate_real(buccolingual_width_mm, "buccolingual_width_mm", min_value=0.0, strict_min=True)
    )
    avail_h = (
        None
        if available_height_mm is None
        else _validate_real(available_height_mm, "available_height_mm", min_value=0.0, strict_min=True)
    )
    antag_pts = (
        None
        if antagonist_points_lps_mm is None
        else _validate_points_nx3(antagonist_points_lps_mm, "antagonist_points_lps_mm")
    )
    mes_pts = (
        None if mesial_points_lps_mm is None else _validate_points_nx3(mesial_points_lps_mm, "mesial_points_lps_mm")
    )
    dis_pts = (
        None if distal_points_lps_mm is None else _validate_points_nx3(distal_points_lps_mm, "distal_points_lps_mm")
    )

    lo_bound, hi_bound, _, _ = _partition_adjacent_bounds(site_center, t_hat, mes_pts, dis_pts)

    warnings: List[str] = list(frame_warnings)
    if contralateral_mesh is not None:
        if plane_origin_lps_mm is None or plane_normal_lps is None:
            raise VirtualWaxupError(
                "Mode A (contralateral_mirror) requires plane_origin_lps_mm and plane_normal_lps"
            )
        source = "contralateral_mirror"
        vertices_mm, faces, md_scale, mode_warnings = _mirror_and_fit_contralateral(
            contralateral_mesh,
            plane_origin_lps_mm,
            plane_normal_lps,
            site_center,
            t_hat,
            b_hat,
            u_hat,
            mesiodistal_span_mm=md_span,
            lo_bound=lo_bound,
            hi_bound=hi_bound,
            target_contact_clearance_mm=contact_clr,
            min_md_scale=lo_scale,
            max_md_scale=hi_scale,
        )
        warnings.extend(mode_warnings)
        if avail_h is not None and avail_h < MIN_VERTICAL_SPACE_WARNING_MM:
            warnings.append(
                "Không gian phục hình theo chiều đứng không đủ (< 5.0 mm); cần đánh giá nâng khớp hoặc điều chỉnh vị trí implant."
            )
    else:
        source = "parametric_anatomical"
        vertices_mm, faces, mode_warnings = _synthesize_parametric_crown(
            prior,
            site_center,
            t_hat,
            b_hat,
            u_hat,
            mesiodistal_span_mm=md_span,
            buccolingual_width_mm=bl_limit,
            available_height_mm=avail_h,
            lo_bound=lo_bound,
            hi_bound=hi_bound,
            antagonist_pts=antag_pts,
            target_contact_clearance_mm=contact_clr,
            occlusal_clearance_mm=occl_clr,
        )
        md_scale = 1.0
        warnings.extend(mode_warnings)

    # Fail-closed topology + self-intersection verification on every output mesh (run once).
    v_chk, f_chk, signed_vol = _verify_watertight_manifold_checked(
        vertices_mm, faces, name=f"waxup_{source}_{prior.fdi}"
    )

    # Exact measured bounding extents over referenced vertices in the site frame (SE(3)-invariant).
    used_out = v_chk[np.unique(f_chk)]
    rel_out = used_out - site_center
    proj_t = rel_out @ t_hat
    proj_b = rel_out @ b_hat
    proj_u = rel_out @ u_hat
    md_width = _clean_zero(float(np.max(proj_t) - np.min(proj_t)))
    bl_width = _clean_zero(float(np.max(proj_b) - np.min(proj_b)))
    crown_height = _clean_zero(float(np.max(proj_u) - np.min(proj_u)))

    # BSR-observed generated-crown bounds guard (R11-CROWN-SIZE-GUARD, EXE!1414444d0,
    # config/presets/crown_size_bsr_observed.json): checks local (BL, MD, height) with
    # x_correction_mm applied ONLY to measured BL, plus 3D shift from site_center.
    out_center_lps = (
        site_center
        + 0.5 * (float(np.min(proj_t)) + float(np.max(proj_t))) * t_hat
        + 0.5 * (float(np.min(proj_b)) + float(np.max(proj_b))) * b_hat
        + 0.5 * (float(np.min(proj_u)) + float(np.max(proj_u))) * u_hat
    )
    try:
        size_audit = check_generated_crown(
            (bl_width, md_width, crown_height),
            out_center_lps,
            site_center,
        )
    except CrownEvalError as exc:
        raise VirtualWaxupError(str(exc)) from exc

    axis_info = _compute_prosthetic_target_axis_checked(
        prior,
        v_chk,
        f_chk,
        site_center,
        t_hat,
        b_hat,
        u_hat,
        (),
        bone_axis_lps,
        antag_pts=antag_pts,
        mes_pts=mes_pts,
        dis_pts=dis_pts,
        req_contact=contact_clr,
        req_occl=occl_clr,
    )
    for msg in axis_info.warnings_vi:
        if msg not in warnings:
            warnings.append(msg)

    return VirtualWaxupProposal(
        fdi=prior.fdi,
        source=source,
        vertices_mm=vertices_mm,
        faces=faces,
        signed_volume_mm3=signed_vol,
        md_width_mm=md_width,
        bl_width_mm=bl_width,
        crown_height_mm=crown_height,
        prosthetic_axis_lps=axis_info.prosthetic_axis_lps,
        screw_exit_lps_mm=axis_info.screw_exit_lps_mm,
        restoration_mode=axis_info.restoration_mode,
        angulation_vs_bone_deg=axis_info.angulation_vs_bone_deg,
        occlusal_clearance_mm=axis_info.occlusal_clearance_mm,
        mesial_clearance_mm=axis_info.mesial_clearance_mm,
        distal_clearance_mm=axis_info.distal_clearance_mm,
        mesial_distal_clearance_mm=axis_info.mesial_distal_clearance_mm,
        md_scale_factor=md_scale,
        draft_ai=True,
        clinician_approval_required=True,
        warnings_vi=tuple(warnings),
        frame="CBCT_LPS",
        crown_size_preset_source=size_audit.preset_source,
        crown_size_checked_mm=tuple(_clean_zero(v) for v in size_audit.checked_size_mm),
        crown_size_shift_mm=_clean_zero(size_audit.shift_mm),
    )
