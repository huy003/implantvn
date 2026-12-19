"""Cluster F — End-to-End AI Implant Planning Pipeline Orchestrator.

Connects all 7 audited Cluster F AI/BSR modules inside one canonical ``CBCT_LPS``
(mm) coordinate system with strict fail-closed governance:

1. ``ivn.reg_global_init`` (S3-AI-6): Multi-start SO(3) + Trimmed-ICP auto-registration
2. ``ivn.ai_bone_site_analyzer`` (S3-AI-7): Virtual extraction, edentulous site detection &
   Misch D1-D4 / uncalibrated CBCT ridge profiling
3. ``ivn.ai_virtual_waxup`` (S3-AI-8): Contralateral mirror / parametric virtual wax-up crown
4. ``ivn.ai_implant_proposer`` (S3-AI-4): Prosthetic-driven & hazard-aware implant proposer
5. ``ivn.arch_cross_section`` (S3-UX-1): Panoramic arch spline, 1 mm cross-sections & IAN
   projection (canonicalizing root->occlusal normals to anatomical superior so upper arches
   never reverse Right->Left ordering)
6. ``ivn.ai_allonx_optimizer`` (S3-AI-9): Full-arch All-on-4 / All-on-6 MUA optimizer
7. ``ivn.clinical_copilot`` (S3-AI-5): Offline zero-PHI Vietnamese Clinical QC Copilot

Safety & Governance Guarantees:
- Pure Python 3.9+ / NumPy / SciPy; ZERO ``qt`` / ``slicer`` / ``vtk`` / network imports.
- Every returned dataclass is frozen, carries ``draft_ai=True``,
  ``clinician_approval_required=True``, ``approval_implied=False``, ``phi_free=True``,
  ``frame="CBCT_LPS"``, and provides strictly JSON-serializable ``to_dict()``
  (``allow_nan=False``) free of PHI and filesystem paths.
- Auto-registration handoff fails closed on ``AMBIGUOUS_FAIL_CLOSED`` and ``FAILED``,
  blocking downstream planning (never passes an unverified candidate transform).
- F06 fail-closed propagation: ``hu_calibrated=False`` (default) keeps
  ``misch_class="UNVERIFIED_NON_CALIBRATED_CBCT"`` with ``trabecular_hu_*=None`` and
  propagates ``GV_UNCALIBRATED`` warning all the way to the pipeline summary and Copilot.
  Claiming ``hu_calibrated=True`` on CBCT or unverified non-CT data triggers
  ``F06_BLOCKED`` / ``F06_UNCALIBRATED_HU_CLAIM_BLOCKED`` and forces uncalibrated profiling.
- Research prototype only — never approves clinical plans or mutates ``ReviewGraph``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.ndimage import binary_erosion

from ivn.ai_allonx_optimizer import (
    AllOnXImplantProposal,
    AllOnXPlanProposal,
    AllOnXRequest,
    AllOnXResult,
    propose_allonx_plans,
)
from ivn.ai_bone_site_analyzer import (
    LOWER_ARCH_FDI,
    NON_CALIBRATED_MISCH_CLASS,
    UPPER_ARCH_FDI,
    BoneSiteProfile,
    EdentulousSite,
    ImmediateSocketEngagement,
    VirtualExtractionResult,
    analyze_site_bone_profile,
    apply_virtual_extraction,
    detect_edentulous_sites,
    estimate_immediate_socket_engagement,
)
from ivn.ai_implant_proposer import (
    AIImplantProposalReport,
    AIProposerConfig,
    ImplantSizeOption,
    propose_implant_placements,
)
from ivn.ai_virtual_waxup import (
    DEFAULT_OCCLUSAL_CLEARANCE_MM,
    DEFAULT_TARGET_CONTACT_CLEARANCE_MM,
    VirtualWaxupProposal,
    propose_virtual_waxup,
)
from ivn.arch_cross_section import (
    F06_INTENSITY_LABEL,
    F06_INTENSITY_NOTE,
    CrossSectionPlane,
    CrossSectionSet,
    DentalArchCurve,
    ImplantCrossSectionProjection,
    PolylineCrossSectionProjection,
    fit_dental_arch_curve,
    generate_cross_section_planes,
    project_implant_to_cross_section,
    project_polyline_to_cross_section,
)
from ivn.catalog import CatalogItem
from ivn.clinical_copilot import (
    ClinicalCopilotBrief,
    explain_case_qc_state,
)
from ivn.decision.model import ImplantPlan
from ivn.frames import FrameError, assert_rigid
from ivn.phi_f06_guard import (
    PhiF06GuardError,
    has_dicom_numeric_tag,
    validate_clean_identifier,
)
from ivn.report_guard import check_narrative_phi
from ivn.reg_global_init import (
    DEFAULT_MAX_RMS_MM,
    DEFAULT_MIN_AMBIGUITY_RATIO,
    DEFAULT_MIN_INLIER_FRACTION,
    STATUS_AMBIGUOUS_FAIL_CLOSED,
    STATUS_ESTIMATED,
    STATUS_FAILED,
    GlobalRegProposal,
    global_init_rigid_icp,
)

_PRESET_DIR = Path(__file__).resolve().parents[1] / "config" / "presets"
_ALL_BSR_PRESET_FILES: Tuple[str, ...] = (
    "bite_bsr_observed.json",
    "canal_bsr_observed.json",
    "crown_size_bsr_observed.json",
    "crown_tibase_bsr_observed.json",
    "guide_bsr_observed.json",
    "planning_vns_bsr_observed.json",
    "prosthetic_bsr_observed.json",
    "registration_bsr_observed.json",
    "sinus_bsr_observed.json",
)


def load_cluster_f_bsr_presets(preset_dir: Optional[Path] = None) -> Dict[str, Dict[str, Any]]:
    """Load provenance summaries for all 9 ``config/presets/*_bsr_observed.json`` files.

    Fail-closed on missing files, malformed JSON, or missing ``requires_doctor_confirmation=true``.
    Honestly preserves ``sinus_bsr_observed.json`` as ``preset_source="ivn_synthetic_check"``.
    """
    base = _PRESET_DIR if preset_dir is None else Path(preset_dir)
    out: Dict[str, Dict[str, Any]] = {}
    for fname in _ALL_BSR_PRESET_FILES:
        path = base / fname
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise AIImplantPipelineError(f"Failed to load preset {fname}: {exc}") from exc
        if not isinstance(data, dict) or data.get("requires_doctor_confirmation") is not True:
            raise AIImplantPipelineError(f"Preset {fname}: requires_doctor_confirmation=true is mandatory")
        src = data.get("preset_source")
        if src not in ("bsr_observed", "ivn_synthetic_check"):
            raise AIImplantPipelineError(f"Preset {fname}: invalid preset_source {src!r}")
        out[fname] = data
    return out


__all__ = [
    "CANONICAL_FRAME",
    "PIPELINE_DISCLAIMER_VI",
    "AIImplantPipelineError",
    "load_cluster_f_bsr_presets",
    "AutoRegHandoffResult",
    "SiteCrossSectionInspection",
    "SingleSitePipelineResult",
    "FullArchAllOnXPipelineResult",
    "run_cbct_ios_auto_reg_handoff",
    "run_single_site_ai_workflow",
    "run_full_arch_allonx_ai_workflow",
]

CANONICAL_FRAME = "CBCT_LPS"
PIPELINE_DISCLAIMER_VI = (
    "Bản nháp AI tích hợp (ESTIMATED / draft_ai) — chỉ hỗ trợ nghiên cứu và lập kế hoạch "
    "dưới giám sát chuyên gia; KHÔNG tự động duyệt và bắt buộc bác sĩ xác nhận trước khi quyết định."
)

_STATUS_BLOCKED_BY_REG = "BLOCKED_BY_REGISTRATION"
_SUSPICIOUS_PATH_RE = re.compile(
    r"(?:[/](?:Users|home|Volumes|var|tmp|private|mnt|media|opt|root)[/]"
    r"|(?<![A-Za-z])[A-Za-z]:[/\\]"
    r"|\\\\[A-Za-z0-9._-]+\\"
    r"|file:[/]{2,})",
    re.IGNORECASE,
)


class AIImplantPipelineError(ValueError):
    """Fail-closed domain or cross-module validation error for the AI implant pipeline."""


# ---------------------------------------------------------------------------
# Strict Validation, Geometry & Serialization Helpers
# ---------------------------------------------------------------------------


def _clean_zero(val: float) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise AIImplantPipelineError(f"Non-finite numeric value encountered: {val!r}")
    return 0.0 if fv == 0.0 else fv


def _strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise AIImplantPipelineError(f"{name}: expected exact bool")
    return val


def _strict_arch(arch: Any) -> str:
    if type(arch) is not str or arch not in ("upper", "lower"):
        raise AIImplantPipelineError("arch must be exact str 'upper' or 'lower'")
    return arch


def _strict_case_label(label: Any) -> str:
    try:
        return validate_clean_identifier(label, field_name="case_label", max_len=96)
    except PhiF06GuardError as exc:
        raise AIImplantPipelineError(f"case_label failed PHI/F06 validation: {exc}") from exc


def _readonly_copy(arr: np.ndarray, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(arr, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _as_points_nx3(raw: Any, name: str, *, min_rows: int = 1) -> np.ndarray:
    if raw is None or isinstance(raw, (bool, np.bool_, str, bytes, bytearray, Mapping, set, frozenset)):
        raise AIImplantPipelineError(f"{name}: expected (N, 3) finite numeric array")
    try:
        arr = np.asarray(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise AIImplantPipelineError(f"{name}: invalid array input") from exc
    if arr.dtype == np.dtype(bool) or arr.dtype.kind not in "iuf" or arr.ndim != 2 or arr.shape[1] != 3:
        raise AIImplantPipelineError(f"{name}: expected numeric shape (N, 3)")
    out = np.array(arr, dtype=np.float64, copy=True)
    if out.shape[0] < min_rows:
        raise AIImplantPipelineError(f"{name}: expected at least {min_rows} points")
    if out.size > 0 and not np.all(np.isfinite(out)):
        raise AIImplantPipelineError(f"{name}: contains NaN or Inf")
    return out


def _verify_json_clean(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Guarantee strict JSON serializability (no NaN/Inf) and zero PHI/filesystem paths."""

    def _scan(obj: Any) -> None:
        if isinstance(obj, str):
            if _SUSPICIOUS_PATH_RE.search(obj) or has_dicom_numeric_tag(obj) or check_narrative_phi(obj):
                raise AIImplantPipelineError("Serialized pipeline payload contains disallowed path or PHI text")
        elif isinstance(obj, Mapping):
            for k, v in obj.items():
                _scan(k)
                _scan(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _scan(item)

    _scan(payload)
    try:
        json.dumps(payload, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AIImplantPipelineError("Pipeline payload is not strictly JSON-serializable") from exc
    return payload


def _validate_governance_flags(
    *,
    frame: str,
    draft_ai: bool,
    clinician_approval_required: bool,
    approval_implied: bool,
    phi_free: bool,
) -> None:
    if frame != CANONICAL_FRAME:
        raise AIImplantPipelineError(f"frame must be {CANONICAL_FRAME!r}")
    if draft_ai is not True:
        raise AIImplantPipelineError("draft_ai must remain True")
    if clinician_approval_required is not True:
        raise AIImplantPipelineError("clinician_approval_required must remain True")
    if approval_implied is not False:
        raise AIImplantPipelineError("approval_implied must remain False")
    if phi_free is not True:
        raise AIImplantPipelineError("phi_free must remain True")


def _root_to_occlusal_to_superior(occlusal_normal_lps: Sequence[float], arch: str) -> np.ndarray:
    """Convert root->occlusal normal (S3-AI-7/8/4/9) to anatomical superior (S3-UX-1).

    In ``CBCT_LPS``, ``ai_bone_site_analyzer`` / ``ai_virtual_waxup`` / ``ai_implant_proposer`` /
    ``ai_allonx_optimizer`` define ``occlusal_normal_lps`` pointing root->occlusal (``+Z`` lower,
    ``-Z`` upper), whereas ``arch_cross_section.fit_dental_arch_curve`` canonicalizes Right->Left
    curve order against anatomical superior (``+Z`` for both arches).
    """
    vec = np.asarray(occlusal_normal_lps, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise AIImplantPipelineError("occlusal_normal_lps must be a non-zero finite vector")
    unit = vec / norm
    return unit if arch == "lower" else -unit


def _resolve_f06_mode(
    *,
    hu_calibrated: bool,
    imaging_modality: str,
    is_cbct_device: bool,
    phantom_calibrated: bool,
) -> Tuple[bool, bool, str, Tuple[str, ...]]:
    """Resolve effective calibration, F06 contradiction block, intensity mode, and warnings."""
    cal = _strict_bool(hu_calibrated, "hu_calibrated")
    is_cbct = _strict_bool(is_cbct_device, "is_cbct_device")
    phantom = _strict_bool(phantom_calibrated, "phantom_calibrated")
    if type(imaging_modality) is not str or not imaging_modality.strip():
        raise AIImplantPipelineError("imaging_modality must be a non-empty string")
    mod = imaging_modality.strip().upper()

    if cal and (is_cbct or mod != "CT" or not phantom):
        return (
            False,
            True,
            "F06_BLOCKED",
            (
                "Khóa an toàn F06: từ chối gán hiệu chuẩn Hounsfield/Misch trên ảnh CBCT hoặc ảnh CT "
                "chưa xác minh phantom; hệ thống đã buộc chế độ chưa hiệu chuẩn (GV_UNCALIBRATED).",
            ),
        )
    if cal:
        return True, False, "HU_CALIBRATED_CT", ()
    return (
        False,
        False,
        "GV_UNCALIBRATED",
        (
            "CBCT chưa hiệu chuẩn (F06): không quy đổi giá trị xám sang HU định lượng hay phân loại "
            "mật độ xương; cần bác sĩ đánh giá trực tiếp trên phim.",
        ),
    )


def _apply_rigid_to_points(transform_4x4: np.ndarray, pts_nx3: np.ndarray) -> np.ndarray:
    assert_rigid(transform_4x4, tol=1e-9, name="ai_implant_pipeline_handoff")
    return pts_nx3 @ transform_4x4[:3, :3].T + transform_4x4[:3, 3][None, :]


def _apply_rigid_to_teeth(
    transform_4x4: np.ndarray,
    present_teeth: Mapping[int, Mapping[str, Any]],
) -> Tuple[Dict[int, Dict[str, Any]], bool]:
    """Transform ``present_teeth`` centroids rigidly; drop non-covariant axis-aligned bounds."""
    assert_rigid(transform_4x4, tol=1e-9, name="ai_implant_pipeline_teeth_handoff")
    rot = transform_4x4[:3, :3]
    trans = transform_4x4[:3, 3]
    out: Dict[int, Dict[str, Any]] = {}
    dropped_bounds = False
    for raw_fdi, info in present_teeth.items():
        if not isinstance(info, Mapping) or "centroid_lps_mm" not in info:
            raise AIImplantPipelineError(f"present_teeth[{raw_fdi!r}] must map to a dict with 'centroid_lps_mm'")
        c_arr = np.asarray(info["centroid_lps_mm"], dtype=np.float64)
        if c_arr.shape != (3,) or not np.all(np.isfinite(c_arr)):
            raise AIImplantPipelineError(f"present_teeth[{raw_fdi!r}].centroid_lps_mm must be finite shape (3,)")
        c_new = rot @ c_arr + trans
        entry: Dict[str, Any] = {}
        for k, v in info.items():
            if k == "centroid_lps_mm":
                entry[k] = (float(c_new[0]), float(c_new[1]), float(c_new[2]))
            elif k == "bounds_lps_mm":
                # Axis-aligned AABBs do not remain valid under arbitrary SO(3) rotation.
                dropped_bounds = True
            else:
                entry[k] = v
        out[int(raw_fdi)] = entry
    return out, dropped_bounds


def _extract_bone_surface_points_from_mask(
    bone_mask: np.ndarray,
    affine_lps: np.ndarray,
    center_lps: Sequence[float],
    *,
    roi_radius_mm: float = 20.0,
    max_points: int = 4000,
) -> Optional[np.ndarray]:
    """Extract deterministic SE(3)-covariant outer surface points from ``bone_mask[k, j, i]``."""
    mask = np.asarray(bone_mask, dtype=bool)
    if mask.ndim != 3 or not np.any(mask):
        return None
    aff = np.asarray(affine_lps, dtype=np.float64)
    center = np.asarray(center_lps, dtype=np.float64).reshape(3)
    inv_lin = np.linalg.inv(aff[:3, :3])
    c_ijk = inv_lin @ (center - aff[:3, 3])
    spacing = np.linalg.norm(aff[:3, :3], axis=0)
    rad_ijk = np.ceil(float(roi_radius_mm) / np.maximum(spacing, 1e-6)).astype(np.intp)

    nk, nj, ni = mask.shape
    i_lo = max(0, int(math.floor(c_ijk[0])) - int(rad_ijk[0]))
    i_hi = min(ni, int(math.ceil(c_ijk[0])) + int(rad_ijk[0]) + 1)
    j_lo = max(0, int(math.floor(c_ijk[1])) - int(rad_ijk[1]))
    j_hi = min(nj, int(math.ceil(c_ijk[1])) + int(rad_ijk[1]) + 1)
    k_lo = max(0, int(math.floor(c_ijk[2])) - int(rad_ijk[2]))
    k_hi = min(nk, int(math.ceil(c_ijk[2])) + int(rad_ijk[2]) + 1)
    if i_lo >= i_hi or j_lo >= j_hi or k_lo >= k_hi:
        return None

    # Include a 1-voxel real halo from bone_mask so interior ROI crop faces never create fake walls.
    pk_lo, pk_hi = max(0, k_lo - 1), min(nk, k_hi + 1)
    pj_lo, pj_hi = max(0, j_lo - 1), min(nj, j_hi + 1)
    pi_lo, pi_hi = max(0, i_lo - 1), min(ni, i_hi + 1)
    padded = mask[pk_lo:pk_hi, pj_lo:pj_hi, pi_lo:pi_hi]
    if not np.any(padded):
        return None
    struct = np.ones((3, 3, 3), dtype=bool)
    eroded_pad = binary_erosion(padded, structure=struct, border_value=0)
    surface_pad = padded & (~eroded_pad)

    sk0, sk1 = k_lo - pk_lo, (k_hi - k_lo) + (k_lo - pk_lo)
    sj0, sj1 = j_lo - pj_lo, (j_hi - j_lo) + (j_lo - pj_lo)
    si0, si1 = i_lo - pi_lo, (i_hi - i_lo) + (i_lo - pi_lo)
    surf_roi = surface_pad[sk0:sk1, sj0:sj1, si0:si1]
    coords_kji = np.argwhere(surf_roi)
    if coords_kji.shape[0] == 0:
        return None

    coords_kji[:, 0] += k_lo
    coords_kji[:, 1] += j_lo
    coords_kji[:, 2] += i_lo
    ijk = coords_kji[:, [2, 1, 0]].astype(np.float64)
    pts = ijk @ aff[:3, :3].T + aff[:3, 3][None, :]
    if pts.shape[0] > max_points:
        sel = np.round(np.linspace(0, pts.shape[0] - 1, max_points)).astype(np.intp)
        pts = pts[sel]
    return pts


def _crown_site_center_lps(waxup: VirtualWaxupProposal, site: EdentulousSite) -> Tuple[float, float, float]:
    """Compute SE(3)-covariant bounding-box midpoint of the wax-up crown in the site frame."""
    used_idx = np.unique(waxup.faces)
    used_v = waxup.vertices_mm[used_idx]
    origin = np.asarray(site.center_lps_mm, dtype=np.float64)
    t_hat = np.asarray(site.arch_tangent_lps, dtype=np.float64)
    b_hat = np.asarray(site.buccal_normal_lps, dtype=np.float64)
    u_hat = np.asarray(site.occlusal_normal_lps, dtype=np.float64)
    rel = used_v - origin[None, :]
    pt_t = rel @ t_hat
    pt_b = rel @ b_hat
    pt_u = rel @ u_hat
    mid_t = 0.5 * (float(np.min(pt_t)) + float(np.max(pt_t)))
    mid_b = 0.5 * (float(np.min(pt_b)) + float(np.max(pt_b)))
    mid_u = 0.5 * (float(np.min(pt_u)) + float(np.max(pt_u)))
    c_lps = origin + mid_t * t_hat + mid_b * b_hat + mid_u * u_hat
    return (_clean_zero(c_lps[0]), _clean_zero(c_lps[1]), _clean_zero(c_lps[2]))


def _select_nearest_polyline(
    polylines: Sequence[np.ndarray],
    target_pt: Sequence[float],
) -> np.ndarray:
    pt = np.asarray(target_pt, dtype=np.float64).reshape(3)
    best_poly = polylines[0]
    best_d = math.inf
    for poly in polylines:
        d = float(np.min(np.linalg.norm(poly - pt[None, :], axis=1)))
        if d < best_d:
            best_d = d
            best_poly = poly
    return best_poly


def _combine_hazard_points(
    canal_polylines: Sequence[np.ndarray],
    sinus_points: Optional[np.ndarray],
    sinus_mesh: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Optional[np.ndarray]:
    parts: List[np.ndarray] = []
    for poly in canal_polylines:
        if poly.shape[0] > 0:
            parts.append(poly)
    if sinus_points is not None and sinus_points.shape[0] > 0:
        parts.append(sinus_points)
    if sinus_mesh is not None:
        sv = _as_points_nx3(sinus_mesh[0], "sinus_mesh.vertices", min_rows=1)
        parts.append(sv)
    if not parts:
        return None
    return np.vstack(parts)


def _resample_station_scalars_to_arch(
    orig_pts: np.ndarray,
    values: np.ndarray,
    target_s: np.ndarray,
    total_target_len: float,
) -> np.ndarray:
    """Resample 1D ridge station scalars onto ``target_s`` using SE(3)-invariant arc length."""
    if values.shape[0] == target_s.shape[0]:
        return np.array(values, dtype=np.float64, copy=True)
    seg_lens = np.linalg.norm(np.diff(orig_pts, axis=0), axis=1)
    orig_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    orig_total = float(orig_s[-1])
    if orig_total <= 1e-12 or total_target_len <= 1e-12:
        raise AIImplantPipelineError("Cannot resample ridge station scalars on degenerate arch curve")
    u_orig = orig_s / orig_total
    u_tgt = target_s / total_target_len
    return np.interp(u_tgt, u_orig, values)


def _inspect_implant_on_cross_section(
    *,
    site_id: str,
    implant_plan: Optional[ImplantPlan],
    anchor_lps: Sequence[float],
    cross_sections: CrossSectionSet,
    canal_polylines: Sequence[np.ndarray],
    canal_radius_mm: float,
    safety_margin_mm: float,
) -> SiteCrossSectionInspection:
    """Project an implant (or anchor point) and all canal polylines onto the nearest slice."""
    if not cross_sections.planes:
        raise AIImplantPipelineError("cross_sections contains no planes")
    eff_c_rad: Optional[float] = float(canal_radius_mm) if canal_radius_mm > 0.0 else None
    eff_margin: Optional[float] = float(safety_margin_mm) if safety_margin_mm >= 0.0 else None

    if implant_plan is not None:
        plat = np.asarray(implant_plan.platform_lps, dtype=np.float64)
        axis = np.asarray(implant_plan.axis_lps, dtype=np.float64)
        ref_pt = plat + (0.5 * float(implant_plan.length_mm)) * axis
    else:
        ref_pt = np.asarray(anchor_lps, dtype=np.float64).reshape(3)

    origins = np.asarray([pl.origin_lps for pl in cross_sections.planes], dtype=np.float64)
    best_idx = int(np.argmin(np.linalg.norm(origins - ref_pt[None, :], axis=1)))
    plane = cross_sections.planes[best_idx]

    canal_projs = tuple(
        project_polyline_to_cross_section(
            poly,
            plane,
            canal_radius_mm=eff_c_rad,
            safety_margin_mm=eff_margin,
            polyline_id=f"canal_{idx}",
        )
        for idx, poly in enumerate(canal_polylines)
    )

    imp_proj: Optional[ImplantCrossSectionProjection] = None
    min_center_d: Optional[float] = None
    min_surf_d: Optional[float] = None
    hit_count = sum(len(cp.hits) for cp in canal_projs)
    oop_deg = 0.0

    if implant_plan is not None:
        imp_proj = project_implant_to_cross_section(
            implant_plan,
            cross_sections,
            plane_index=best_idx,
            canal_projections=canal_projs if canal_projs else None,
            canal_radius_mm=eff_c_rad,
            safety_margin_mm=eff_margin,
        )
        min_center_d = imp_proj.min_canal_center_distance_2d_mm
        min_surf_d = imp_proj.min_canal_surface_clearance_2d_mm
        hit_count = imp_proj.canal_hit_count
        oop_deg = imp_proj.out_of_plane_angle_deg

    return SiteCrossSectionInspection(
        site_id=site_id,
        plane_index=plane.index,
        s_mm=plane.s_mm,
        plane=plane,
        implant_projection=imp_proj,
        canal_projections=canal_projs,
        min_canal_surface_clearance_2d_mm=min_surf_d,
        min_canal_center_distance_2d_mm=min_center_d,
        canal_hit_count=hit_count,
        out_of_plane_angle_deg=oop_deg,
        slice_image_intensity_label=cross_sections.intensity_label,
        f06_intensity_note=cross_sections.f06_intensity_note,
    )


def _build_imaging_qc_entries(
    *,
    effective_hu_calibrated: bool,
    f06_contradiction: bool,
    fov_truncated: bool = False,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build F06-clean ``(card, diagnostic)`` dicts for ``ivn.clinical_copilot``."""
    if f06_contradiction:
        card = {
            "domain_key": "imaging_f06",
            "status": "BLOCKED",
            "reason_codes": ["F06_UNCALIBRATED_HU_CLAIM_BLOCKED"],
            "checked_count": 1,
            "passed_count": 0,
            "f06_calibrated_hu": False,
        }
        diag = {
            "intensity_unit": "GV_uncalibrated",
            "is_cbct_device": True,
            "requires_cbct_gv_disclaimer": True,
            "allows_misch_hu_classification": False,
        }
        return card, diag
    if effective_hu_calibrated:
        codes = ["DICOM_CALIBRATED_CT_HU"]
        status = "PASS"
        if fov_truncated:
            status = "UNKNOWN"
            codes.append("FOV_TRUNCATED")
        card = {
            "domain_key": "imaging_f06",
            "status": status,
            "reason_codes": codes,
            "checked_count": 1,
            "passed_count": 1 if status == "PASS" else 0,
            "f06_calibrated_hu": True,
        }
        diag = {
            "modality": "CT",
            "is_cbct_device": False,
            "phantom_calibrated": True,
        }
        return card, diag
    codes = ["DICOM_GV_UNCALIBRATED_LABELED"]
    status = "PASS"
    if fov_truncated:
        status = "UNKNOWN"
        codes.append("FOV_TRUNCATED")
    card = {
        "domain_key": "imaging_f06",
        "status": status,
        "reason_codes": codes,
        "checked_count": 1,
        "passed_count": 1 if status == "PASS" else 0,
        "f06_calibrated_hu": False,
    }
    diag = {
        "intensity_unit": "GV_uncalibrated",
        "is_cbct_device": True,
        "requires_cbct_gv_disclaimer": True,
        "allows_misch_hu_classification": False,
    }
    return card, diag


def _build_registration_qc_entries(
    reg_handoff: Optional["AutoRegHandoffResult"],
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    if reg_handoff is None:
        return (
            {
                "domain_key": "registration_arch",
                "status": "UNKNOWN",
                "reason_codes": ["REGISTRATION_PENDING", "FDI_UNCONFIRMED"],
                "checked_count": 0,
                "passed_count": 0,
            },
            None,
        )
    if reg_handoff.handoff_allowed:
        diag: Dict[str, Any] = {
            "status": "PASS",
            "max_rmse_mm": float(reg_handoff.max_rms_mm),
        }
        if reg_handoff.inlier_rms_mm is not None:
            diag["rmse_mm"] = float(reg_handoff.inlier_rms_mm)
        return (
            {
                "domain_key": "registration_arch",
                "status": "PASS",
                "reason_codes": ["READY_VERIFIED"],
                "checked_count": 1,
                "passed_count": 1,
            },
            diag,
        )
    if reg_handoff.status == STATUS_AMBIGUOUS_FAIL_CLOSED:
        return (
            {
                "domain_key": "registration_arch",
                "status": "BLOCKED",
                "reason_codes": ["REGISTRATION_PENDING", "UPSTREAM_STEP_LOCKED"],
                "checked_count": 1,
                "passed_count": 0,
            },
            {
                "status": "BLOCKED",
                "max_rmse_mm": float(reg_handoff.max_rms_mm),
                **(
                    {"rmse_mm": float(reg_handoff.inlier_rms_mm)}
                    if reg_handoff.inlier_rms_mm is not None
                    else {}
                ),
            },
        )
    return (
        {
            "domain_key": "registration_arch",
            "status": "FAIL",
            "reason_codes": ["REGISTRATION_TRE_FAIL"],
            "checked_count": 1,
            "passed_count": 0,
        },
        {
            "status": "FAIL",
            "max_rmse_mm": float(reg_handoff.max_rms_mm),
            **(
                {"rmse_mm": float(reg_handoff.inlier_rms_mm)}
                if reg_handoff.inlier_rms_mm is not None
                else {}
            ),
        },
    )


def _overall_qc_status_from_cards(cards: Sequence[Mapping[str, Any]]) -> str:
    statuses = {str(c.get("status", "UNKNOWN")) for c in cards}
    for st in ("BLOCKED", "FAIL", "UNKNOWN", "PASS"):
        if st in statuses:
            return st
    return "UNKNOWN"


def _blocked_registration_copilot(
    *,
    case_label: str,
    pathway_label_vi: str,
    reg_handoff: "AutoRegHandoffResult",
    effective_hu_calibrated: bool,
    f06_contradiction: bool,
    llm_refiner: Optional[Callable[[Dict[str, Any]], str]],
) -> ClinicalCopilotBrief:
    img_card, img_diag = _build_imaging_qc_entries(
        effective_hu_calibrated=effective_hu_calibrated,
        f06_contradiction=f06_contradiction,
    )
    reg_card, reg_diag = _build_registration_qc_entries(reg_handoff)
    cards = [
        img_card,
        {
            "domain_key": "anatomy_canal_sinus",
            "status": "UNKNOWN",
            "reason_codes": ["NOT_EVALUATED"],
            "checked_count": 0,
            "passed_count": 0,
        },
        reg_card,
        {
            "domain_key": "implant_bone",
            "status": "BLOCKED",
            "reason_codes": ["UPSTREAM_STEP_LOCKED"],
            "checked_count": 0,
            "passed_count": 0,
        },
        {
            "domain_key": "surgical_guide",
            "status": "UNKNOWN",
            "reason_codes": ["GUIDE_NOT_BUILT"],
            "checked_count": 0,
            "passed_count": 0,
        },
        {
            "domain_key": "prosthetics",
            "status": "UNKNOWN",
            "reason_codes": ["PROSTHETIC_NOT_BUILT"],
            "checked_count": 0,
            "passed_count": 0,
        },
        {
            "domain_key": "export_governance",
            "status": "UNKNOWN",
            "reason_codes": ["EXPORT_DRAFT_DEMO_ONLY", "DOCTOR_CONFIRMATION_PENDING"],
            "checked_count": 0,
            "passed_count": 0,
        },
    ]
    intensity_mode = "F06_BLOCKED" if f06_contradiction else ("HU_CALIBRATED_CT" if effective_hu_calibrated else "GV_UNCALIBRATED")
    qc_state = {
        "overall_status": _overall_qc_status_from_cards(cards),
        "case_label": case_label,
        "pathway_label_vi": pathway_label_vi,
        "intensity_mode": intensity_mode,
        "cards": cards,
    }
    diagnostics: Dict[str, Any] = {"imaging_f06": img_diag}
    if reg_diag is not None:
        diagnostics["registration_arch"] = reg_diag
    return explain_case_qc_state(qc_state, diagnostics=diagnostics, llm_refiner=llm_refiner)


# ---------------------------------------------------------------------------
# Public Frozen Result Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AutoRegHandoffResult:
    """Fail-closed CBCT-IOS global auto-registration handoff gate."""

    status: str
    handoff_allowed: bool
    proposal: GlobalRegProposal
    transform_4x4: Optional[np.ndarray]
    transformed_ios_points_lps: Optional[np.ndarray]
    transformed_present_teeth: Optional[Dict[int, Dict[str, Any]]]
    inlier_rms_mm: Optional[float]
    inlier_p95_mm: Optional[float]
    inlier_fraction: Optional[float]
    ambiguity_ratio: Optional[float]
    det_rotation: Optional[float]
    orthogonality_error: Optional[float]
    max_rms_mm: float
    reasons: Tuple[str, ...]
    warnings_vi: Tuple[str, ...]
    frame: str = CANONICAL_FRAME
    draft_ai: bool = True
    clinician_approval_required: bool = True
    approval_implied: bool = False
    phi_free: bool = True

    def __post_init__(self) -> None:
        _validate_governance_flags(
            frame=self.frame,
            draft_ai=self.draft_ai,
            clinician_approval_required=self.clinician_approval_required,
            approval_implied=self.approval_implied,
            phi_free=self.phi_free,
        )
        if type(self.status) is not str or self.status not in (
            STATUS_ESTIMATED,
            STATUS_AMBIGUOUS_FAIL_CLOSED,
            STATUS_FAILED,
        ):
            raise AIImplantPipelineError(f"Invalid auto-reg handoff status: {self.status!r}")
        if self.status != STATUS_ESTIMATED:
            if (
                self.handoff_allowed
                or self.transform_4x4 is not None
                or self.transformed_ios_points_lps is not None
                or self.transformed_present_teeth is not None
            ):
                raise AIImplantPipelineError(
                    "Fail-closed violation: unverified registration cannot allow downstream handoff"
                )
        else:
            if not self.handoff_allowed or self.transform_4x4 is None:
                raise AIImplantPipelineError("ESTIMATED handoff requires handoff_allowed=True and transform_4x4")
            try:
                assert_rigid(self.transform_4x4, tol=1e-9, name="handoff_transform_4x4")
            except FrameError as exc:
                raise AIImplantPipelineError(f"handoff transform failed rigid check: {exc}") from exc

    def apply_transform_to_points(self, points_lps: Any) -> np.ndarray:
        """Transform IOS points into ``CBCT_LPS``; raises fail-closed if handoff is blocked."""
        if not self.handoff_allowed or self.transform_4x4 is None:
            raise AIImplantPipelineError(
                f"Cannot apply auto-registration transform: handoff blocked (status={self.status})"
            )
        pts = _as_points_nx3(points_lps, "points_lps", min_rows=1)
        return _apply_rigid_to_points(self.transform_4x4, pts)

    def apply_transform_to_teeth(
        self,
        present_teeth: Mapping[int, Mapping[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """Transform IOS ``present_teeth`` centroids into ``CBCT_LPS``; raises if blocked."""
        if not self.handoff_allowed or self.transform_4x4 is None:
            raise AIImplantPipelineError(
                f"Cannot apply auto-registration transform to teeth: handoff blocked (status={self.status})"
            )
        teeth_out, _ = _apply_rigid_to_teeth(self.transform_4x4, present_teeth)
        return teeth_out

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": self.status,
            "handoff_allowed": bool(self.handoff_allowed),
            "frame": self.frame,
            "transform_4x4": (
                None if self.transform_4x4 is None else [[_clean_zero(v) for v in row] for row in self.transform_4x4]
            ),
            "transformed_ios_point_count": (
                None if self.transformed_ios_points_lps is None else int(self.transformed_ios_points_lps.shape[0])
            ),
            "transformed_teeth_fdi": (
                None if self.transformed_present_teeth is None else sorted(int(k) for k in self.transformed_present_teeth)
            ),
            "inlier_rms_mm": None if self.inlier_rms_mm is None else _clean_zero(self.inlier_rms_mm),
            "inlier_p95_mm": None if self.inlier_p95_mm is None else _clean_zero(self.inlier_p95_mm),
            "inlier_fraction": None if self.inlier_fraction is None else _clean_zero(self.inlier_fraction),
            "ambiguity_ratio": None if self.ambiguity_ratio is None else _clean_zero(self.ambiguity_ratio),
            "det_rotation": None if self.det_rotation is None else _clean_zero(self.det_rotation),
            "orthogonality_error": (
                None if self.orthogonality_error is None else _clean_zero(self.orthogonality_error)
            ),
            "max_rms_mm": _clean_zero(self.max_rms_mm),
            "n_starts_evaluated": int(self.proposal.n_starts_evaluated),
            "n_distinct_basins": int(self.proposal.n_distinct_basins),
            "fine_iterations": int(self.proposal.fine_iterations),
            "reasons": list(self.reasons),
            "warnings_vi": list(self.warnings_vi),
            "review_status": "draft_auto",
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
            "approval_implied": bool(self.approval_implied),
            "phi_free": bool(self.phi_free),
        }
        return _verify_json_clean(payload)


@dataclass(frozen=True)
class SiteCrossSectionInspection:
    """Cross-sectional slice plane and implant/canal projection summary at one site."""

    site_id: str
    plane_index: int
    s_mm: float
    plane: CrossSectionPlane
    implant_projection: Optional[ImplantCrossSectionProjection]
    canal_projections: Tuple[PolylineCrossSectionProjection, ...]
    min_canal_surface_clearance_2d_mm: Optional[float]
    min_canal_center_distance_2d_mm: Optional[float]
    canal_hit_count: int
    out_of_plane_angle_deg: float
    slice_image_intensity_label: Optional[str]
    f06_intensity_note: str

    def to_dict(self) -> Dict[str, Any]:
        canal_hits_out: List[Dict[str, Any]] = []
        for cp in self.canal_projections:
            for hit in cp.hits:
                canal_hits_out.append(
                    {
                        "polyline_id": cp.polyline_id,
                        "u_buccal_mm": _clean_zero(hit.u_buccal_mm),
                        "v_vertical_mm": _clean_zero(hit.v_vertical_mm),
                        "piercing_angle_deg": _clean_zero(hit.piercing_angle_deg),
                        "in_plane_bounds": bool(hit.in_plane_bounds),
                        "is_coplanar_segment": bool(hit.is_coplanar_segment),
                    }
                )
        imp_dict: Optional[Dict[str, Any]] = None
        if self.implant_projection is not None:
            ip = self.implant_projection
            imp_dict = {
                "platform_uv_mm": [_clean_zero(ip.platform_uv_mm[0]), _clean_zero(ip.platform_uv_mm[1])],
                "apex_uv_mm": [_clean_zero(ip.apex_uv_mm[0]), _clean_zero(ip.apex_uv_mm[1])],
                "diameter_mm": _clean_zero(ip.diameter_mm),
                "length_mm": _clean_zero(ip.length_mm),
                "out_of_plane_angle_deg": _clean_zero(ip.out_of_plane_angle_deg),
                "intersects_plane": bool(ip.intersects_plane),
                "signed_plane_offset_mm": _clean_zero(ip.signed_plane_offset_mm),
            }
        payload: Dict[str, Any] = {
            "site_id": self.site_id,
            "plane_index": int(self.plane_index),
            "s_mm": _clean_zero(self.s_mm),
            "origin_lps": [_clean_zero(v) for v in self.plane.origin_lps],
            "u_axis_lps": [_clean_zero(v) for v in self.plane.u_axis_lps],
            "v_axis_lps": [_clean_zero(v) for v in self.plane.v_axis_lps],
            "w_axis_lps": [_clean_zero(v) for v in self.plane.w_axis_lps],
            "implant_projection": imp_dict,
            "canal_hits": canal_hits_out,
            "min_canal_surface_clearance_2d_mm": (
                None
                if self.min_canal_surface_clearance_2d_mm is None
                else _clean_zero(self.min_canal_surface_clearance_2d_mm)
            ),
            "min_canal_center_distance_2d_mm": (
                None
                if self.min_canal_center_distance_2d_mm is None
                else _clean_zero(self.min_canal_center_distance_2d_mm)
            ),
            "canal_hit_count": int(self.canal_hit_count),
            "out_of_plane_angle_deg": _clean_zero(self.out_of_plane_angle_deg),
            "slice_image_intensity_label": self.slice_image_intensity_label,
            "f06_intensity_note": self.f06_intensity_note,
            "frame": CANONICAL_FRAME,
        }
        return _verify_json_clean(payload)


@dataclass(frozen=True)
class SingleSitePipelineResult:
    """Unified output of the 7-stage single-site / immediate-extraction AI workflow."""

    status: str
    arch: str
    target_fdi: Optional[int]
    downstream_executed: bool
    hu_calibrated: bool
    f06_uncalibrated_warning: bool
    intensity_mode: str
    reg_handoff: Optional[AutoRegHandoffResult]
    virtual_extraction: Optional[VirtualExtractionResult]
    immediate_engagements: Tuple[ImmediateSocketEngagement, ...]
    detected_sites: Tuple[EdentulousSite, ...]
    selected_site: Optional[EdentulousSite]
    bone_profile: Optional[BoneSiteProfile]
    waxup: Optional[VirtualWaxupProposal]
    implant_report: Optional[AIImplantProposalReport]
    arch_curve: Optional[DentalArchCurve]
    cross_sections: Optional[CrossSectionSet]
    cross_section_inspection: Optional[SiteCrossSectionInspection]
    copilot_brief: ClinicalCopilotBrief
    warnings_vi: Tuple[str, ...]
    summary_vi: str
    frame: str = CANONICAL_FRAME
    draft_ai: bool = True
    clinician_approval_required: bool = True
    approval_implied: bool = False
    phi_free: bool = True

    def __post_init__(self) -> None:
        _validate_governance_flags(
            frame=self.frame,
            draft_ai=self.draft_ai,
            clinician_approval_required=self.clinician_approval_required,
            approval_implied=self.approval_implied,
            phi_free=self.phi_free,
        )
        if self.status == _STATUS_BLOCKED_BY_REG and self.downstream_executed:
            raise AIImplantPipelineError("BLOCKED_BY_REGISTRATION cannot report downstream_executed=True")

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": self.status,
            "arch": self.arch,
            "target_fdi": self.target_fdi,
            "frame": self.frame,
            "downstream_executed": bool(self.downstream_executed),
            "hu_calibrated": bool(self.hu_calibrated),
            "f06_uncalibrated_warning": bool(self.f06_uncalibrated_warning),
            "intensity_mode": self.intensity_mode,
            "disclaimer_vi": PIPELINE_DISCLAIMER_VI,
            "reg_handoff": None if self.reg_handoff is None else self.reg_handoff.to_dict(),
            "virtual_extraction": None if self.virtual_extraction is None else self.virtual_extraction.to_dict(),
            "immediate_engagements": [eng.to_dict() for eng in self.immediate_engagements],
            "detected_site_count": len(self.detected_sites),
            "selected_site": None if self.selected_site is None else self.selected_site.to_dict(),
            "bone_profile": None if self.bone_profile is None else self.bone_profile.to_dict(),
            "waxup": None if self.waxup is None else self.waxup.to_summary_dict(),
            "implant_report": None if self.implant_report is None else self.implant_report.to_dict(),
            "arch_summary": (
                None
                if self.arch_curve is None
                else {
                    "total_arc_length_mm": _clean_zero(self.arch_curve.total_arc_length_mm),
                    "total_chord_length_mm": _clean_zero(self.arch_curve.total_chord_length_mm),
                    "min_curvature_radius_mm": _clean_zero(self.arch_curve.min_curvature_radius_mm),
                    "cpr_distortion_warnings": list(self.arch_curve.cpr_distortion_warnings),
                    "f06_intensity_note": self.arch_curve.f06_intensity_note,
                }
            ),
            "cross_section_count": None if self.cross_sections is None else len(self.cross_sections.planes),
            "caustic_foldover_risk": None if self.cross_sections is None else bool(self.cross_sections.caustic_foldover_risk),
            "cross_section_inspection": (
                None if self.cross_section_inspection is None else self.cross_section_inspection.to_dict()
            ),
            "copilot_brief": self.copilot_brief.to_dict(),
            "warnings_vi": list(self.warnings_vi),
            "summary_vi": self.summary_vi,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
            "approval_implied": bool(self.approval_implied),
            "phi_free": bool(self.phi_free),
        }
        return _verify_json_clean(payload)


@dataclass(frozen=True)
class FullArchAllOnXPipelineResult:
    """Unified output of the full-arch All-on-4 / All-on-6 + cross-section + Copilot workflow."""

    status: str
    arch: str
    protocol: str
    downstream_executed: bool
    hu_calibrated: bool
    f06_uncalibrated_warning: bool
    intensity_mode: str
    reg_handoff: Optional[AutoRegHandoffResult]
    arch_curve: Optional[DentalArchCurve]
    allonx_result: Optional[AllOnXResult]
    cross_sections: Optional[CrossSectionSet]
    fixture_inspections: Tuple[SiteCrossSectionInspection, ...]
    copilot_brief: ClinicalCopilotBrief
    warnings_vi: Tuple[str, ...]
    summary_vi: str
    frame: str = CANONICAL_FRAME
    draft_ai: bool = True
    clinician_approval_required: bool = True
    approval_implied: bool = False
    phi_free: bool = True

    def __post_init__(self) -> None:
        _validate_governance_flags(
            frame=self.frame,
            draft_ai=self.draft_ai,
            clinician_approval_required=self.clinician_approval_required,
            approval_implied=self.approval_implied,
            phi_free=self.phi_free,
        )
        if self.status == _STATUS_BLOCKED_BY_REG and self.downstream_executed:
            raise AIImplantPipelineError("BLOCKED_BY_REGISTRATION cannot report downstream_executed=True")

    def to_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "status": self.status,
            "arch": self.arch,
            "protocol": self.protocol,
            "frame": self.frame,
            "downstream_executed": bool(self.downstream_executed),
            "hu_calibrated": bool(self.hu_calibrated),
            "f06_uncalibrated_warning": bool(self.f06_uncalibrated_warning),
            "intensity_mode": self.intensity_mode,
            "disclaimer_vi": PIPELINE_DISCLAIMER_VI,
            "reg_handoff": None if self.reg_handoff is None else self.reg_handoff.to_dict(),
            "arch_summary": (
                None
                if self.arch_curve is None
                else {
                    "total_arc_length_mm": _clean_zero(self.arch_curve.total_arc_length_mm),
                    "total_chord_length_mm": _clean_zero(self.arch_curve.total_chord_length_mm),
                    "min_curvature_radius_mm": _clean_zero(self.arch_curve.min_curvature_radius_mm),
                    "cpr_distortion_warnings": list(self.arch_curve.cpr_distortion_warnings),
                    "f06_intensity_note": self.arch_curve.f06_intensity_note,
                }
            ),
            "allonx_result": None if self.allonx_result is None else self.allonx_result.to_dict(),
            "cross_section_count": None if self.cross_sections is None else len(self.cross_sections.planes),
            "caustic_foldover_risk": None if self.cross_sections is None else bool(self.cross_sections.caustic_foldover_risk),
            "fixture_inspections": [fi.to_dict() for fi in self.fixture_inspections],
            "copilot_brief": self.copilot_brief.to_dict(),
            "warnings_vi": list(self.warnings_vi),
            "summary_vi": self.summary_vi,
            "draft_ai": bool(self.draft_ai),
            "clinician_approval_required": bool(self.clinician_approval_required),
            "approval_implied": bool(self.approval_implied),
            "phi_free": bool(self.phi_free),
        }
        return _verify_json_clean(payload)


# ---------------------------------------------------------------------------
# Public Orchestrator 1: CBCT-IOS Auto-Registration Fail-Closed Handoff
# ---------------------------------------------------------------------------


def run_cbct_ios_auto_reg_handoff(
    source_ios_points_lps: Any,
    target_cbct_teeth_points_lps: Any,
    *,
    ios_present_teeth: Optional[Mapping[int, Mapping[str, Any]]] = None,
    occlusal_up_hint_lps: Optional[Sequence[float]] = None,
    max_rms_mm: float = DEFAULT_MAX_RMS_MM,
    min_inlier_fraction: float = DEFAULT_MIN_INLIER_FRACTION,
    min_ambiguity_ratio: float = DEFAULT_MIN_AMBIGUITY_RATIO,
    **reg_kwargs: Any,
) -> AutoRegHandoffResult:
    """Run ``global_init_rigid_icp`` with strict fail-closed downstream handoff gating.

    Only ``consensus_status == "ESTIMATED"`` with a verified rigid ``SE(3)`` matrix
    (``det(R) == +1``, ``ortho_err < 1e-9``) unlocks ``handoff_allowed=True`` and
    returns transformed IOS points / teeth in ``CBCT_LPS``.
    """
    proposal = global_init_rigid_icp(
        source_ios_points_lps,
        target_cbct_teeth_points_lps,
        occlusal_up_hint_lps=occlusal_up_hint_lps,
        max_rms_mm=max_rms_mm,
        min_inlier_fraction=min_inlier_fraction,
        min_ambiguity_ratio=min_ambiguity_ratio,
        **reg_kwargs,
    )

    warnings_vi: List[str] = []
    if proposal.consensus_status != STATUS_ESTIMATED or proposal.transform_4x4 is None:
        if proposal.consensus_status == STATUS_AMBIGUOUS_FAIL_CLOSED:
            warnings_vi.append(
                "Đăng ký tự động bị khóa (AMBIGUOUS_FAIL_CLOSED) do đa nghiệm đối xứng/gần nhau; "
                "cần bác sĩ chấm tay 3 mốc tương ứng và KHÔNG chuyển sang lập kế hoạch tự động."
            )
        else:
            warnings_vi.append(
                "Đăng ký tự động thất bại (FAILED); đã chặn chuyển tiếp sang lập kế hoạch và "
                "yêu cầu bác sĩ kiểm tra hoặc đăng ký thủ công."
            )
        return AutoRegHandoffResult(
            status=proposal.consensus_status,
            handoff_allowed=False,
            proposal=proposal,
            transform_4x4=None,
            transformed_ios_points_lps=None,
            transformed_present_teeth=None,
            inlier_rms_mm=proposal.inlier_rms_mm,
            inlier_p95_mm=proposal.inlier_p95_mm,
            inlier_fraction=proposal.inlier_fraction,
            ambiguity_ratio=proposal.ambiguity_ratio,
            det_rotation=proposal.det_rotation,
            orthogonality_error=proposal.orthogonality_error,
            max_rms_mm=float(max_rms_mm),
            reasons=proposal.reasons,
            warnings_vi=tuple(warnings_vi),
        )

    # Extra independent rigid verification before unlocking downstream planning.
    try:
        assert_rigid(proposal.transform_4x4, tol=1e-9, name="reg_handoff_verify")
    except FrameError:
        warnings_vi.append(
            "Ma trận biến đổi không đạt kiểm tra trực chuẩn SE(3) (det=+1); đã chặn chuyển tiếp."
        )
        return AutoRegHandoffResult(
            status=STATUS_FAILED,
            handoff_allowed=False,
            proposal=proposal,
            transform_4x4=None,
            transformed_ios_points_lps=None,
            transformed_present_teeth=None,
            inlier_rms_mm=proposal.inlier_rms_mm,
            inlier_p95_mm=proposal.inlier_p95_mm,
            inlier_fraction=proposal.inlier_fraction,
            ambiguity_ratio=proposal.ambiguity_ratio,
            det_rotation=proposal.det_rotation,
            orthogonality_error=proposal.orthogonality_error,
            max_rms_mm=float(max_rms_mm),
            reasons=("handoff_assert_rigid_failed",),
            warnings_vi=tuple(warnings_vi),
        )

    mat_ro = _readonly_copy(proposal.transform_4x4)
    src_pts = _as_points_nx3(source_ios_points_lps, "source_ios_points_lps", min_rows=1)
    transformed_pts = _readonly_copy(_apply_rigid_to_points(mat_ro, src_pts))

    transformed_teeth: Optional[Dict[int, Dict[str, Any]]] = None
    if ios_present_teeth is not None:
        teeth_xform, dropped_bounds = _apply_rigid_to_teeth(mat_ro, ios_present_teeth)
        transformed_teeth = teeth_xform
        if dropped_bounds:
            warnings_vi.append(
                "Đã bỏ qua hộp bao trục tọa độ (bounds_lps_mm) sau phép xoay SO(3); "
                "dùng tâm răng và bề rộng gần-xa bất biến SE(3)."
            )

    warnings_vi.append(
        "Kết quả đăng ký tự động chỉ ở mức nháp (ESTIMATED / draft_auto); "
        "cần bác sĩ kiểm tra trực quan độ khít viền CBCT–IOS trước khi xác nhận."
    )
    return AutoRegHandoffResult(
        status=STATUS_ESTIMATED,
        handoff_allowed=True,
        proposal=proposal,
        transform_4x4=mat_ro,
        transformed_ios_points_lps=transformed_pts,
        transformed_present_teeth=transformed_teeth,
        inlier_rms_mm=proposal.inlier_rms_mm,
        inlier_p95_mm=proposal.inlier_p95_mm,
        inlier_fraction=proposal.inlier_fraction,
        ambiguity_ratio=proposal.ambiguity_ratio,
        det_rotation=proposal.det_rotation,
        orthogonality_error=proposal.orthogonality_error,
        max_rms_mm=float(max_rms_mm),
        reasons=proposal.reasons,
        warnings_vi=tuple(warnings_vi),
    )


# ---------------------------------------------------------------------------
# Public Orchestrator 2: 7-Stage Single-Site / Immediate-Extraction Workflow
# ---------------------------------------------------------------------------


def run_single_site_ai_workflow(
    *,
    present_teeth: Mapping[int, Mapping[str, Any]],
    arch: str,
    target_fdi: Optional[int] = None,
    arch_curve_lps_mm: Optional[Any] = None,
    reg_handoff: Optional[AutoRegHandoffResult] = None,
    hu_volume: Optional[np.ndarray] = None,
    affine_lps: Optional[np.ndarray] = None,
    bone_mask: Optional[np.ndarray] = None,
    label_volume: Optional[np.ndarray] = None,
    extract_label_ids: Optional[Sequence[int]] = None,
    extract_fdis: Optional[Sequence[int]] = None,
    ios_vertices_mm: Optional[np.ndarray] = None,
    ios_faces: Optional[np.ndarray] = None,
    ios_vertex_labels: Optional[np.ndarray] = None,
    hu_calibrated: bool = False,
    imaging_modality: str = "CBCT",
    is_cbct_device: bool = True,
    phantom_calibrated: bool = False,
    bone_points_lps: Optional[Any] = None,
    bone_mesh: Optional[Tuple[Any, Any]] = None,
    canal_polylines_lps: Optional[Sequence[Any]] = None,
    sinus_points_lps: Optional[Any] = None,
    sinus_mesh: Optional[Tuple[Any, Any]] = None,
    adjacent_roots_lps: Optional[Any] = None,
    adjacent_root_meshes: Optional[Sequence[Tuple[Any, Any]]] = None,
    contralateral_mesh: Optional[Tuple[Any, Any]] = None,
    mirror_plane_origin_lps_mm: Optional[Sequence[float]] = None,
    mirror_plane_normal_lps: Optional[Sequence[float]] = None,
    available_prosthetic_height_mm: Optional[float] = None,
    antagonist_points_lps_mm: Optional[Any] = None,
    mesial_points_lps_mm: Optional[Any] = None,
    distal_points_lps_mm: Optional[Any] = None,
    clamp_waxup_to_ridge_width: bool = False,
    implant_sizes: Sequence[Union[Tuple[float, float], ImplantSizeOption, CatalogItem]] = (
        (3.5, 8.0),
        (4.0, 10.0),
        (4.5, 11.5),
    ),
    proposer_config: Optional[AIProposerConfig] = None,
    cross_section_step_mm: float = 1.0,
    cross_section_width_mm: float = 16.0,
    cross_section_height_mm: float = 24.0,
    canal_radius_mm: float = 0.0,
    slice_volume_for_cross_section: bool = False,
    min_gap_mm: float = 4.5,
    case_label: str = "single_site_draft",
    bone_threshold_hu: float = 150.0,
    cortical_threshold_hu: float = 800.0,
    hazard_safety_margin_mm: float = 2.0,
    immediate_min_apical_engagement_mm: float = 3.0,
    immediate_min_buccal_plate_mm: float = 1.5,
    llm_refiner: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> SingleSitePipelineResult:
    """Execute the full 7-stage single-site / immediate-extraction AI workflow in ``CBCT_LPS``."""
    arch_norm = _strict_arch(arch)
    clean_label = _strict_case_label(case_label)
    cfg = AIProposerConfig() if proposer_config is None else proposer_config
    if type(cfg) is not AIProposerConfig:
        raise AIImplantPipelineError("proposer_config must be an AIProposerConfig instance")

    eff_cal, f06_contradiction, intensity_mode, f06_warnings = _resolve_f06_mode(
        hu_calibrated=hu_calibrated,
        imaging_modality=imaging_modality,
        is_cbct_device=is_cbct_device,
        phantom_calibrated=phantom_calibrated,
    )
    warnings_vi: List[str] = list(f06_warnings)
    pathway_vi = "Hàm trên (đơn vị mất răng)" if arch_norm == "upper" else "Hàm dưới (đơn vị mất răng)"

    # 0. Fail-closed auto-registration handoff gate.
    if reg_handoff is not None:
        if not isinstance(reg_handoff, AutoRegHandoffResult):
            raise AIImplantPipelineError("reg_handoff must be an AutoRegHandoffResult instance")
        if not reg_handoff.handoff_allowed:
            warnings_vi.extend(reg_handoff.warnings_vi)
            brief = _blocked_registration_copilot(
                case_label=clean_label,
                pathway_label_vi=pathway_vi,
                reg_handoff=reg_handoff,
                effective_hu_calibrated=eff_cal,
                f06_contradiction=f06_contradiction,
                llm_refiner=llm_refiner,
            )
            return SingleSitePipelineResult(
                status=_STATUS_BLOCKED_BY_REG,
                arch=arch_norm,
                target_fdi=target_fdi,
                downstream_executed=False,
                hu_calibrated=eff_cal,
                f06_uncalibrated_warning=(not eff_cal),
                intensity_mode=intensity_mode,
                reg_handoff=reg_handoff,
                virtual_extraction=None,
                immediate_engagements=(),
                detected_sites=(),
                selected_site=None,
                bone_profile=None,
                waxup=None,
                implant_report=None,
                arch_curve=None,
                cross_sections=None,
                cross_section_inspection=None,
                copilot_brief=brief,
                warnings_vi=tuple(warnings_vi),
                summary_vi=(
                    f"Quy trình đơn răng ({clean_label}) đã bị chặn tại cổng đăng ký CBCT–IOS "
                    f"({reg_handoff.status}); không chuyển tiếp sang lập kế hoạch."
                ),
            )

    # Validate optional hazard polylines/clouds early.
    canal_polys: Tuple[np.ndarray, ...] = ()
    if canal_polylines_lps is not None:
        if isinstance(canal_polylines_lps, (str, bytes, bytearray, Mapping)):
            raise AIImplantPipelineError("canal_polylines_lps must be a sequence of (N, 3) arrays")
        canal_polys = tuple(
            _as_points_nx3(p, f"canal_polylines_lps[{idx}]", min_rows=2)
            for idx, p in enumerate(canal_polylines_lps)
        )
    sinus_pts_arr = (
        None
        if sinus_points_lps is None
        else _as_points_nx3(sinus_points_lps, "sinus_points_lps", min_rows=1)
    )
    arch_curve_arr = (
        None
        if arch_curve_lps_mm is None
        else _as_points_nx3(arch_curve_lps_mm, "arch_curve_lps_mm", min_rows=3)
    )
    combined_hazards = _combine_hazard_points(canal_polys, sinus_pts_arr, sinus_mesh)

    # Stage 1 (optional): Non-destructive virtual tooth extraction.
    extraction: Optional[VirtualExtractionResult] = None
    if extract_label_ids is not None:
        if label_volume is None:
            raise AIImplantPipelineError("label_volume is required when extract_label_ids is specified")
        if affine_lps is None:
            raise AIImplantPipelineError("affine_lps is required when extract_label_ids is specified")
        extraction = apply_virtual_extraction(
            label_volume,
            extract_label_ids,
            ios_vertices_mm=ios_vertices_mm,
            ios_faces=ios_faces,
            ios_vertex_labels=ios_vertex_labels,
            affine_lps=affine_lps,
            arch=arch_norm,
        )

    # Prepare non-mutated present_teeth dict (removing extracted FDIs when specified).
    effective_teeth: Dict[int, Dict[str, Any]] = {int(k): dict(v) for k, v in present_teeth.items()}
    if extract_fdis is not None:
        for fdi_rm in extract_fdis:
            effective_teeth.pop(int(fdi_rm), None)

    # Stage 2: Automated edentulous site detection (SE(3)-invariant).
    detected_sites = detect_edentulous_sites(
        effective_teeth,
        arch=arch_norm,
        arch_curve_lps_mm=arch_curve_arr,
        min_gap_mm=min_gap_mm,
    )
    if not detected_sites:
        raise AIImplantPipelineError("No edentulous sites detected for the supplied arch")

    selected_site: Optional[EdentulousSite] = None
    if target_fdi is not None:
        t_fdi = int(target_fdi)
        for st in detected_sites:
            if t_fdi in st.missing_fdi:
                selected_site = st
                break
        if selected_site is None:
            raise AIImplantPipelineError(f"Requested target_fdi={t_fdi} was not found in detected edentulous sites")
        selected_fdi = t_fdi
    else:
        bounded = [st for st in detected_sites if st.site_kind == "single_bounded"]
        selected_site = bounded[0] if bounded else detected_sites[0]
        selected_fdi = int(selected_site.missing_fdi[0])

    warnings_vi.extend(selected_site.warnings_vi)
    # R-14 §4 (help.pdf): BSR wizard auto-adds virtual crowns only when consecutive missing teeth <= 3.
    if len(selected_site.missing_fdi) > 3:
        warnings_vi.append(
            f"Vùng mất răng có {len(selected_site.missing_fdi)} răng liên tiếp (> 3 răng — vượt phạm vi "
            "tự sinh mão đơn theo quan sát BSR R-14 §4); cần bác sĩ đánh giá cầu răng hoặc All-on-X."
        )

    # Stage 3: Misch D1-D4 / uncalibrated CBCT ridge profiling & immediate socket engagement.
    bone_profile: Optional[BoneSiteProfile] = None
    if hu_volume is not None:
        if affine_lps is None:
            raise AIImplantPipelineError("affine_lps is required when hu_volume is supplied")
        bone_profile = analyze_site_bone_profile(
            hu_volume,
            affine_lps,
            selected_site.center_lps_mm,
            selected_site.arch_tangent_lps,
            selected_site.buccal_normal_lps,
            selected_site.occlusal_normal_lps,
            bone_mask=bone_mask,
            hazard_points_lps=combined_hazards,
            hu_calibrated=eff_cal,
            bone_threshold_hu=bone_threshold_hu,
            cortical_threshold_hu=cortical_threshold_hu,
            hazard_safety_margin_mm=hazard_safety_margin_mm,
        )
        # Do not duplicate the exact F06 uncalibrated message if already emitted.
        for msg in bone_profile.warnings_vi:
            if msg not in warnings_vi:
                warnings_vi.append(msg)

    immediate_engagements: Tuple[ImmediateSocketEngagement, ...] = ()
    if extraction is not None and bone_mask is not None and affine_lps is not None:
        eng_list: List[ImmediateSocketEngagement] = []
        for sp in extraction.socket_profiles:
            eng = estimate_immediate_socket_engagement(
                bone_mask,
                sp,
                affine_lps,
                hazard_points_lps=combined_hazards,
                buccal_normal_lps=selected_site.buccal_normal_lps,
                hazard_safety_margin_mm=hazard_safety_margin_mm,
                min_apical_engagement_mm=immediate_min_apical_engagement_mm,
                min_buccal_plate_mm=immediate_min_buccal_plate_mm,
            )
            eng_list.append(eng)
            for msg in eng.warnings_vi:
                if msg not in warnings_vi:
                    warnings_vi.append(msg)
        immediate_engagements = tuple(eng_list)

    # Stage 4: Prosthetic virtual wax-up (NEVER confuse intra-bony height with inter-arch space!).
    waxup_md_span = (
        selected_site.mesial_distal_span_mm
        if selected_site.site_kind == "single_bounded"
        else None
    )
    waxup_bl_limit: Optional[float] = None
    if clamp_waxup_to_ridge_width and bone_profile is not None:
        waxup_bl_limit = bone_profile.ridge_widths_mm.get("3mm") or bone_profile.ridge_widths_mm.get("1mm")

    waxup = propose_virtual_waxup(
        selected_fdi,
        selected_site.center_lps_mm,
        selected_site.arch_tangent_lps,
        selected_site.buccal_normal_lps,
        selected_site.occlusal_normal_lps,
        contralateral_mesh=contralateral_mesh,
        plane_origin_lps_mm=mirror_plane_origin_lps_mm,
        plane_normal_lps=mirror_plane_normal_lps,
        bone_axis_lps=selected_site.occlusal_normal_lps,
        mesiodistal_span_mm=waxup_md_span,
        buccolingual_width_mm=waxup_bl_limit,
        available_height_mm=available_prosthetic_height_mm,
        antagonist_points_lps_mm=antagonist_points_lps_mm,
        mesial_points_lps_mm=mesial_points_lps_mm,
        distal_points_lps_mm=distal_points_lps_mm,
    )
    for msg in waxup.warnings_vi:
        if msg not in warnings_vi:
            warnings_vi.append(msg)

    # Stage 5: Prosthetic-driven & hazard-aware implant auto-proposal.
    proposer_site_center = (
        bone_profile.crest_lps_mm if bone_profile is not None else selected_site.center_lps_mm
    )
    crown_center_lps = _crown_site_center_lps(waxup, selected_site)
    eff_bone_pts: Optional[np.ndarray] = None
    if bone_mesh is None:
        if bone_points_lps is not None:
            eff_bone_pts = _as_points_nx3(bone_points_lps, "bone_points_lps", min_rows=1)
        elif bone_mask is not None and affine_lps is not None:
            eff_bone_pts = _extract_bone_surface_points_from_mask(
                bone_mask, affine_lps, proposer_site_center
            )

    canal_for_proposer = (
        _select_nearest_polyline(canal_polys, proposer_site_center) if canal_polys else None
    )
    implant_report = propose_implant_placements(
        site_center_lps=proposer_site_center,
        arch_tangent_lps=selected_site.arch_tangent_lps,
        occlusal_up_lps=selected_site.occlusal_normal_lps,
        jaw=arch_norm,
        site_fdi=selected_fdi,
        implant_sizes=implant_sizes,
        bone_points_lps=eff_bone_pts,
        bone_mesh=bone_mesh,
        crown_center_lps=crown_center_lps,
        crown_axis_lps=waxup.prosthetic_axis_lps,
        adjacent_roots_lps=adjacent_roots_lps,
        adjacent_root_meshes=adjacent_root_meshes,
        canal_points_lps=canal_for_proposer,
        sinus_points_lps=sinus_pts_arr,
        sinus_mesh=sinus_mesh,
        buccal_dir_lps=selected_site.buccal_normal_lps,
        config=cfg,
    )

    # Stage 6: Panoramic arch spline + 1 mm cross-sections + canal & implant projection.
    if arch_curve_arr is not None:
        ctrl_pts = arch_curve_arr
    else:
        arch_order = UPPER_ARCH_FDI if arch_norm == "upper" else LOWER_ARCH_FDI
        ordered_pts = [effective_teeth[f]["centroid_lps_mm"] for f in arch_order if f in effective_teeth]
        if len(ordered_pts) < 3:
            raise AIImplantPipelineError("Need arch_curve_lps_mm or >= 3 present teeth to build arch curve")
        ctrl_pts = np.asarray(ordered_pts, dtype=np.float64)

    superior_up = _root_to_occlusal_to_superior(selected_site.occlusal_normal_lps, arch_norm)
    arch_curve = fit_dental_arch_curve(ctrl_pts, occlusal_up_lps=superior_up)
    do_slice = bool(slice_volume_for_cross_section and hu_volume is not None and affine_lps is not None)
    cross_sections = generate_cross_section_planes(
        arch_curve,
        step_mm=cross_section_step_mm,
        width_mm=cross_section_width_mm,
        height_mm=cross_section_height_mm,
        volume_kji=(hu_volume if do_slice else None),
        ijk_to_lps_4x4=(affine_lps if do_slice else None),
    )
    for msg in cross_sections.cpr_distortion_warnings:
        if msg not in warnings_vi:
            warnings_vi.append(msg)

    inspect_plan: Optional[ImplantPlan] = None
    if implant_report.status == "ESTIMATED" and implant_report.candidates:
        inspect_plan = implant_report.candidates[0].plan
    elif implant_report.top_blocked_diagnostics:
        inspect_plan = implant_report.top_blocked_diagnostics[0].plan

    eff_canal_rad = canal_radius_mm if canal_radius_mm > 0.0 else cfg.canal_radius_mm
    if canal_polys and eff_canal_rad == 0.0:
        canal_presets = load_cluster_f_bsr_presets()["canal_bsr_observed.json"]
        ex_rad = float(canal_presets["radius_mm"])
        warnings_vi.append(
            f"Khoảng cách tới ống thần kinh đang tính theo đường tâm (canal_radius_mm=0.0; "
            f"tham khảo bán kính ví dụ bsr_observed={ex_rad:.2f} mm từ canal_bsr_observed.json nếu chưa trừ bán kính ống)."
        )
    cross_section_inspection = _inspect_implant_on_cross_section(
        site_id=selected_site.site_id,
        implant_plan=inspect_plan,
        anchor_lps=proposer_site_center,
        cross_sections=cross_sections,
        canal_polylines=canal_polys,
        canal_radius_mm=eff_canal_rad,
        safety_margin_mm=cfg.min_canal_mm,
    )

    # Stage 7: Offline zero-PHI Vietnamese Clinical QC Copilot summary.
    img_card, img_diag = _build_imaging_qc_entries(
        effective_hu_calibrated=eff_cal,
        f06_contradiction=f06_contradiction,
        fov_truncated=bool(bone_profile.fov_truncated) if bone_profile is not None else False,
    )
    reg_card, reg_diag = _build_registration_qc_entries(reg_handoff)

    anat_reasons: List[str] = []
    anat_status = "UNKNOWN"
    anat_diag: Dict[str, Any] = {}
    top_cand = implant_report.candidates[0] if implant_report.candidates else (
        implant_report.top_blocked_diagnostics[0] if implant_report.top_blocked_diagnostics else None
    )
    if top_cand is not None:
        if top_cand.canal_clearance_mm is not None:
            anat_diag["canal_clearance_mm"] = float(top_cand.canal_clearance_mm)
            anat_diag["min_required_mm"] = float(cfg.min_canal_mm)
            if top_cand.canal_clearance_mm < cfg.min_canal_mm:
                anat_reasons.append("CANAL_CLEARANCE_FAIL")
        if top_cand.sinus_clearance_mm is not None:
            anat_diag["sinus_clearance_mm"] = float(top_cand.sinus_clearance_mm)
            anat_diag["min_sinus_clearance_mm"] = float(cfg.min_sinus_mm)
            if top_cand.sinus_clearance_mm < cfg.min_sinus_mm and not cfg.allow_sinus_lift:
                anat_reasons.append("SINUS_CLEARANCE_FAIL")
    if bone_profile is not None and bone_profile.fov_truncated:
        anat_reasons.append("FOV_TRUNCATED")
    if anat_reasons and any(rc.endswith("_FAIL") for rc in anat_reasons):
        anat_status = "FAIL"
    elif "FOV_TRUNCATED" in anat_reasons or not anat_diag:
        anat_status = "UNKNOWN"
        if not anat_diag:
            anat_reasons.append("MASK_UNCERTIFIED")
    else:
        anat_status = "PASS"
        anat_reasons.append("READY_VERIFIED")
    anat_card = {
        "domain_key": "anatomy_canal_sinus",
        "status": anat_status,
        "reason_codes": anat_reasons,
        "checked_count": 1 if anat_diag else 0,
        "passed_count": 1 if anat_status == "PASS" else 0,
    }

    imp_reasons: List[str] = []
    imp_diag: Dict[str, Any] = {}
    has_imm_risk = any(eng.immediate_implant_risk for eng in immediate_engagements)
    if implant_report.status == "ESTIMATED" and implant_report.candidates:
        tc = implant_report.candidates[0]
        if tc.buccal_wall_mm is not None:
            imp_diag["buccal_plate_mm"] = float(tc.buccal_wall_mm)
            imp_diag["min_plate_mm"] = float(cfg.min_bone_wall_mm)
        if tc.lingual_wall_mm is not None:
            imp_diag["lingual_plate_mm"] = float(tc.lingual_wall_mm)
            imp_diag["min_plate_mm"] = float(cfg.min_bone_wall_mm)
        imp_diag["angle_diff_deg"] = float(tc.prosthetic_angle_deg)
        imp_diag["max_angle_diff_deg"] = float(cfg.angle_steep_deg)
        if has_imm_risk:
            imp_status = "FAIL"
            imp_reasons.append("BONE_ENVELOPE_FAIL")
        elif tc.prosthetic_angle_deg > cfg.angle_steep_deg:
            imp_status = "FAIL"
            imp_reasons.append("PARALLELISM_FAIL")
        else:
            imp_status = "PASS"
            imp_reasons.append("READY_VERIFIED")
    elif implant_report.status == "NO_SAFE_CANDIDATE":
        imp_status = "FAIL"
        imp_reasons.append("BONE_ENVELOPE_FAIL")
        if implant_report.top_blocked_diagnostics:
            tb = implant_report.top_blocked_diagnostics[0]
            if tb.buccal_wall_mm is not None:
                imp_diag["buccal_plate_mm"] = float(tb.buccal_wall_mm)
                imp_diag["min_plate_mm"] = float(cfg.min_bone_wall_mm)
            if tb.lingual_wall_mm is not None:
                imp_diag["lingual_plate_mm"] = float(tb.lingual_wall_mm)
                imp_diag["min_plate_mm"] = float(cfg.min_bone_wall_mm)
    else:
        imp_status = "UNKNOWN"
        imp_reasons.append("POSE_MISSING")
    imp_card = {
        "domain_key": "implant_bone",
        "status": imp_status,
        "reason_codes": imp_reasons,
        "checked_count": 1 if implant_report.status != "UNKNOWN" else 0,
        "passed_count": 1 if imp_status == "PASS" else 0,
    }

    pros_status = "PASS"
    pros_reasons = ["READY_VERIFIED"]
    if (
        waxup.mesial_distal_clearance_mm is not None
        and waxup.mesial_distal_clearance_mm < DEFAULT_TARGET_CONTACT_CLEARANCE_MM - 1e-6
    ) or (
        waxup.occlusal_clearance_mm is not None
        and waxup.occlusal_clearance_mm < DEFAULT_OCCLUSAL_CLEARANCE_MM - 1e-6
    ):
        pros_status = "FAIL"
        pros_reasons = ["CROWN_CONTACT_FAIL"]
    elif waxup.restoration_mode == "cement_or_custom_abutment_required":
        pros_status = "UNKNOWN"
        pros_reasons = ["DOCTOR_CONFIRMATION_PENDING"]
    pros_card = {
        "domain_key": "prosthetics",
        "status": pros_status,
        "reason_codes": pros_reasons,
        "checked_count": 1,
        "passed_count": 1 if pros_status == "PASS" else 0,
    }

    cards = [
        img_card,
        anat_card,
        reg_card,
        imp_card,
        {
            "domain_key": "surgical_guide",
            "status": "UNKNOWN",
            "reason_codes": ["GUIDE_NOT_BUILT"],
            "checked_count": 0,
            "passed_count": 0,
        },
        pros_card,
        {
            "domain_key": "export_governance",
            "status": "UNKNOWN",
            "reason_codes": ["EXPORT_DRAFT_DEMO_ONLY", "DOCTOR_CONFIRMATION_PENDING"],
            "checked_count": 0,
            "passed_count": 0,
        },
    ]
    qc_state = {
        "overall_status": _overall_qc_status_from_cards(cards),
        "case_label": clean_label,
        "pathway_label_vi": pathway_vi,
        "intensity_mode": intensity_mode,
        "cards": cards,
    }
    diagnostics: Dict[str, Any] = {"imaging_f06": img_diag}
    if anat_diag:
        diagnostics["anatomy_canal_sinus"] = anat_diag
    if reg_diag is not None:
        diagnostics["registration_arch"] = reg_diag
    if imp_diag:
        diagnostics["implant_bone"] = imp_diag
    copilot_brief = explain_case_qc_state(qc_state, diagnostics=diagnostics, llm_refiner=llm_refiner)

    top_status = implant_report.status
    cal_note = (
        "CT đã xác minh hiệu chuẩn"
        if eff_cal
        else ("CBCT bị khóa F06 do mâu thuẫn hiệu chuẩn" if f06_contradiction else "CBCT chưa hiệu chuẩn (GV_UNCALIBRATED, F06)")
    )
    summary_vi = (
        f"[Bản nháp AI – cần bác sĩ xác nhận] Vị trí FDI {selected_fdi} ({arch_norm}): "
        f"đề xuất implant={top_status}, chế độ phục hình={waxup.restoration_mode}, "
        f"lát cắt s={cross_section_inspection.s_mm:.1f} mm, ảnh={cal_note}."
    )
    return SingleSitePipelineResult(
        status=top_status,
        arch=arch_norm,
        target_fdi=selected_fdi,
        downstream_executed=True,
        hu_calibrated=eff_cal,
        f06_uncalibrated_warning=(not eff_cal),
        intensity_mode=intensity_mode,
        reg_handoff=reg_handoff,
        virtual_extraction=extraction,
        immediate_engagements=immediate_engagements,
        detected_sites=detected_sites,
        selected_site=selected_site,
        bone_profile=bone_profile,
        waxup=waxup,
        implant_report=implant_report,
        arch_curve=arch_curve,
        cross_sections=cross_sections,
        cross_section_inspection=cross_section_inspection,
        copilot_brief=copilot_brief,
        warnings_vi=tuple(warnings_vi),
        summary_vi=summary_vi,
    )


# ---------------------------------------------------------------------------
# Public Orchestrator 3: Full-Arch All-on-4 / All-on-6 AI Workflow
# ---------------------------------------------------------------------------


def _allonx_fixture_to_plan(imp: AllOnXImplantProposal) -> ImplantPlan:
    return ImplantPlan(
        implant_kind="allonx_draft",
        diameter_mm=float(imp.diameter_mm),
        length_mm=float(imp.length_mm),
        platform_lps=imp.platform_lps_mm,
        axis_lps=imp.axis_lps,
        graft_type="none",
    )


def run_full_arch_allonx_ai_workflow(
    *,
    arch: str,
    protocol: str,
    ridge_centerline_lps_mm: Any,
    occlusal_normal_lps: Sequence[float],
    reg_handoff: Optional[AutoRegHandoffResult] = None,
    ridge_bone_height_mm: Optional[Any] = None,
    ridge_bone_width_mm: Optional[Any] = None,
    bone_points_lps_mm: Optional[Any] = None,
    hazard_points_lps_mm: Optional[Any] = None,
    canal_polylines_lps: Optional[Sequence[Any]] = None,
    posterior_prosthesis_end_lps_mm: Optional[Tuple[Sequence[float], Sequence[float]]] = None,
    hu_calibrated: bool = False,
    imaging_modality: str = "CBCT",
    is_cbct_device: bool = True,
    phantom_calibrated: bool = False,
    hu_volume: Optional[np.ndarray] = None,
    affine_lps: Optional[np.ndarray] = None,
    slice_volume_for_cross_section: bool = False,
    arch_samples: int = 41,
    cross_section_step_mm: float = 1.0,
    cross_section_width_mm: float = 16.0,
    cross_section_height_mm: float = 24.0,
    canal_radius_mm: float = 0.0,
    case_label: str = "allonx_draft",
    allonx_kwargs: Optional[Mapping[str, Any]] = None,
    llm_refiner: Optional[Callable[[Dict[str, Any]], str]] = None,
) -> FullArchAllOnXPipelineResult:
    """Chain arch spline -> All-on-4/6 MUA optimizer -> fixture cross-sections -> Copilot."""
    arch_norm = _strict_arch(arch)
    if type(protocol) is not str or protocol not in ("all_on_4", "all_on_6"):
        raise AIImplantPipelineError("protocol must be 'all_on_4' or 'all_on_6'")
    clean_label = _strict_case_label(case_label)
    extra_kw = dict(allonx_kwargs) if allonx_kwargs is not None else {}

    eff_cal, f06_contradiction, intensity_mode, f06_warnings = _resolve_f06_mode(
        hu_calibrated=hu_calibrated,
        imaging_modality=imaging_modality,
        is_cbct_device=is_cbct_device,
        phantom_calibrated=phantom_calibrated,
    )
    warnings_vi: List[str] = list(f06_warnings)
    proto_label = "All-on-4" if protocol == "all_on_4" else "All-on-6"
    pathway_vi = f"{'Hàm trên' if arch_norm == 'upper' else 'Hàm dưới'} ({proto_label})"

    # 0. Fail-closed auto-registration handoff gate.
    if reg_handoff is not None:
        if not isinstance(reg_handoff, AutoRegHandoffResult):
            raise AIImplantPipelineError("reg_handoff must be an AutoRegHandoffResult instance")
        if not reg_handoff.handoff_allowed:
            warnings_vi.extend(reg_handoff.warnings_vi)
            brief = _blocked_registration_copilot(
                case_label=clean_label,
                pathway_label_vi=pathway_vi,
                reg_handoff=reg_handoff,
                effective_hu_calibrated=eff_cal,
                f06_contradiction=f06_contradiction,
                llm_refiner=llm_refiner,
            )
            return FullArchAllOnXPipelineResult(
                status=_STATUS_BLOCKED_BY_REG,
                arch=arch_norm,
                protocol=protocol,
                downstream_executed=False,
                hu_calibrated=eff_cal,
                f06_uncalibrated_warning=(not eff_cal),
                intensity_mode=intensity_mode,
                reg_handoff=reg_handoff,
                arch_curve=None,
                allonx_result=None,
                cross_sections=None,
                fixture_inspections=(),
                copilot_brief=brief,
                warnings_vi=tuple(warnings_vi),
                summary_vi=(
                    f"Quy trình {proto_label} ({clean_label}) đã bị chặn tại cổng đăng ký CBCT–IOS "
                    f"({reg_handoff.status}); không chuyển tiếp sang tối ưu All-on-X."
                ),
            )

    centerline = _as_points_nx3(ridge_centerline_lps_mm, "ridge_centerline_lps_mm", min_rows=3)
    occ_vec = np.asarray(occlusal_normal_lps, dtype=np.float64).reshape(3)
    occ_norm = float(np.linalg.norm(occ_vec))
    if not math.isfinite(occ_norm) or occ_norm <= 1e-12:
        raise AIImplantPipelineError("occlusal_normal_lps must be a finite non-zero vector")
    occ_unit = occ_vec / occ_norm

    canal_polys: Tuple[np.ndarray, ...] = ()
    if canal_polylines_lps is not None:
        if isinstance(canal_polylines_lps, (str, bytes, bytearray, Mapping)):
            raise AIImplantPipelineError("canal_polylines_lps must be a sequence of (N, 3) arrays")
        canal_polys = tuple(
            _as_points_nx3(p, f"canal_polylines_lps[{idx}]", min_rows=2)
            for idx, p in enumerate(canal_polylines_lps)
        )

    # Combine explicit hazard points and canal polylines for All-on-X clearance optimization.
    hazard_parts: List[np.ndarray] = []
    if hazard_points_lps_mm is not None:
        hp = _as_points_nx3(hazard_points_lps_mm, "hazard_points_lps_mm", min_rows=1)
        hazard_parts.append(hp)
    for cp in canal_polys:
        hazard_parts.append(cp)
    combined_hazards = np.vstack(hazard_parts) if hazard_parts else None

    # Stage 1: Panoramic arch spline (canonicalizing root->occlusal to anatomical superior!).
    superior_up = _root_to_occlusal_to_superior(occ_unit, arch_norm)
    n_samples = max(11, int(arch_samples))
    arch_curve = fit_dental_arch_curve(centerline, occlusal_up_lps=superior_up, n_samples=n_samples)
    for msg in arch_curve.cpr_distortion_warnings:
        if msg not in warnings_vi:
            warnings_vi.append(msg)

    # Resample optional 1D ridge bone height/width onto fitted arch stations (SE(3)-invariant).
    req_heights: Optional[np.ndarray] = None
    req_widths: Optional[np.ndarray] = None
    if ridge_bone_height_mm is not None:
        h_raw = np.asarray(ridge_bone_height_mm, dtype=np.float64)
        if h_raw.ndim != 1 or h_raw.shape[0] != centerline.shape[0]:
            raise AIImplantPipelineError("ridge_bone_height_mm length must match ridge_centerline_lps_mm")
        req_heights = _resample_station_scalars_to_arch(
            centerline, h_raw, arch_curve.sample_s_mm, arch_curve.total_arc_length_mm
        )
    if ridge_bone_width_mm is not None:
        w_raw = np.asarray(ridge_bone_width_mm, dtype=np.float64)
        if w_raw.ndim != 1 or w_raw.shape[0] != centerline.shape[0]:
            raise AIImplantPipelineError("ridge_bone_width_mm length must match ridge_centerline_lps_mm")
        req_widths = _resample_station_scalars_to_arch(
            centerline, w_raw, arch_curve.sample_s_mm, arch_curve.total_arc_length_mm
        )

    # Stage 2: Full-arch All-on-4 / All-on-6 + MUA optimization.
    request = AllOnXRequest(
        arch=arch_norm,
        protocol=protocol,
        ridge_centerline_lps_mm=arch_curve.sample_points_lps,
        occlusal_normal_lps=occ_unit,
        ridge_bone_height_mm=req_heights,
        ridge_bone_width_mm=req_widths,
        bone_points_lps_mm=(
            None if bone_points_lps_mm is None else _as_points_nx3(bone_points_lps_mm, "bone_points_lps_mm", min_rows=10)
        ),
        hazard_points_lps_mm=combined_hazards,
        posterior_prosthesis_end_lps_mm=posterior_prosthesis_end_lps_mm,
        case_tag=clean_label,
        **extra_kw,
    )
    allonx_res = propose_allonx_plans(request)

    # Stage 3: Synchronized cross-sections at every proposed fixture of the top-ranked plan.
    if hasattr(allonx_res, "warnings_vi"):
        for msg in allonx_res.warnings_vi:
            if msg not in warnings_vi:
                warnings_vi.append(msg)
    do_slice = bool(slice_volume_for_cross_section and hu_volume is not None and affine_lps is not None)
    cross_sections = generate_cross_section_planes(
        arch_curve,
        step_mm=cross_section_step_mm,
        width_mm=cross_section_width_mm,
        height_mm=cross_section_height_mm,
        volume_kji=(hu_volume if do_slice else None),
        ijk_to_lps_4x4=(affine_lps if do_slice else None),
    )
    for msg in cross_sections.cpr_distortion_warnings:
        if msg not in warnings_vi:
            warnings_vi.append(msg)

    inspections: List[SiteCrossSectionInspection] = []
    top_plan: Optional[AllOnXPlanProposal] = (
        allonx_res.proposals[0] if (allonx_res.status == "FEASIBLE" and allonx_res.proposals) else None
    )
    if top_plan is not None:
        for msg in top_plan.warnings_vi:
            if msg not in warnings_vi:
                warnings_vi.append(msg)
        for imp in top_plan.implants:
            plan = _allonx_fixture_to_plan(imp)
            insp = _inspect_implant_on_cross_section(
                site_id=imp.site_id,
                implant_plan=plan,
                anchor_lps=imp.platform_lps_mm,
                cross_sections=cross_sections,
                canal_polylines=canal_polys,
                canal_radius_mm=canal_radius_mm,
                safety_margin_mm=request.min_hazard_clearance_mm,
            )
            inspections.append(insp)

    # Stage 4: Offline zero-PHI Vietnamese Clinical QC Copilot summary.
    img_card, img_diag = _build_imaging_qc_entries(
        effective_hu_calibrated=eff_cal,
        f06_contradiction=f06_contradiction,
    )
    reg_card, reg_diag = _build_registration_qc_entries(reg_handoff)

    anat_diag: Dict[str, Any] = {}
    anat_reasons: List[str] = []
    anat_status = "UNKNOWN"
    if top_plan is not None and top_plan.min_hazard_clearance_mm is not None:
        if arch_norm == "lower":
            anat_diag["canal_clearance_mm"] = float(top_plan.min_hazard_clearance_mm)
            anat_diag["min_required_mm"] = float(request.min_hazard_clearance_mm)
        else:
            anat_diag["sinus_clearance_mm"] = float(top_plan.min_hazard_clearance_mm)
            anat_diag["min_sinus_clearance_mm"] = float(request.min_hazard_clearance_mm)
        anat_status = "PASS"
        anat_reasons = ["READY_VERIFIED"]
    elif allonx_res.status == "INFEASIBLE":
        anat_status = "FAIL"
        anat_reasons = ["CANAL_CLEARANCE_FAIL" if arch_norm == "lower" else "SINUS_CLEARANCE_FAIL"]
    else:
        anat_reasons = ["MASK_UNCERTIFIED"]

    anat_card = {
        "domain_key": "anatomy_canal_sinus",
        "status": anat_status,
        "reason_codes": anat_reasons,
        "checked_count": 1 if anat_status != "UNKNOWN" else 0,
        "passed_count": 1 if anat_status == "PASS" else 0,
    }

    imp_diag: Dict[str, Any] = {}
    if top_plan is not None:
        imp_status = "PASS"
        imp_reasons = ["READY_VERIFIED"]
        imp_diag["angle_diff_deg"] = float(top_plan.max_mua_divergence_deg)
        imp_diag["max_angle_diff_deg"] = float(request.max_mua_divergence_deg)
        imp_diag["buccal_plate_mm"] = float(top_plan.min_buccolingual_wall_margin_mm)
        imp_diag["min_plate_mm"] = float(request.min_buccolingual_bone_wall_mm)
    else:
        imp_status = "FAIL"
        imp_reasons = ["BONE_ENVELOPE_FAIL"]
    imp_card = {
        "domain_key": "implant_bone",
        "status": imp_status,
        "reason_codes": imp_reasons,
        "checked_count": 1,
        "passed_count": 1 if imp_status == "PASS" else 0,
    }

    cards = [
        img_card,
        anat_card,
        reg_card,
        imp_card,
        {
            "domain_key": "surgical_guide",
            "status": "UNKNOWN",
            "reason_codes": ["GUIDE_NOT_BUILT"],
            "checked_count": 0,
            "passed_count": 0,
        },
        {
            "domain_key": "prosthetics",
            "status": "UNKNOWN" if top_plan is None else "PASS",
            "reason_codes": ["PROSTHETIC_NOT_BUILT"] if top_plan is None else ["READY_VERIFIED"],
            "checked_count": 1 if top_plan is not None else 0,
            "passed_count": 1 if top_plan is not None else 0,
        },
        {
            "domain_key": "export_governance",
            "status": "UNKNOWN",
            "reason_codes": ["EXPORT_DRAFT_DEMO_ONLY", "DOCTOR_CONFIRMATION_PENDING"],
            "checked_count": 0,
            "passed_count": 0,
        },
    ]
    qc_state = {
        "overall_status": _overall_qc_status_from_cards(cards),
        "case_label": clean_label,
        "pathway_label_vi": pathway_vi,
        "intensity_mode": intensity_mode,
        "cards": cards,
    }
    diagnostics: Dict[str, Any] = {"imaging_f06": img_diag}
    if anat_diag:
        diagnostics["anatomy_canal_sinus"] = anat_diag
    if reg_diag is not None:
        diagnostics["registration_arch"] = reg_diag
    if imp_diag:
        diagnostics["implant_bone"] = imp_diag
    copilot_brief = explain_case_qc_state(qc_state, diagnostics=diagnostics, llm_refiner=llm_refiner)

    cal_note = (
        "CT đã xác minh hiệu chuẩn"
        if eff_cal
        else ("CBCT bị khóa F06 do mâu thuẫn hiệu chuẩn" if f06_contradiction else "CBCT chưa hiệu chuẩn (GV_UNCALIBRATED, F06)")
    )
    if top_plan is not None:
        summary_vi = (
            f"[Bản nháp AI – cần bác sĩ xác nhận] {proto_label} ({arch_norm}): "
            f"status=FEASIBLE, A-P spread={top_plan.ap_spread_mm:.2f} mm, "
            f"lệch trục MUA tối đa={top_plan.max_mua_divergence_deg:.2f} độ, "
            f"{len(inspections)} lát cắt kiểm tra, ảnh={cal_note}."
        )
    else:
        summary_vi = (
            f"[Bản nháp AI – cần bác sĩ xác nhận] {proto_label} ({arch_norm}): "
            f"status=INFEASIBLE ({allonx_res.reason_vi}), ảnh={cal_note}."
        )

    return FullArchAllOnXPipelineResult(
        status=allonx_res.status,
        arch=arch_norm,
        protocol=protocol,
        downstream_executed=True,
        hu_calibrated=eff_cal,
        f06_uncalibrated_warning=(not eff_cal),
        intensity_mode=intensity_mode,
        reg_handoff=reg_handoff,
        arch_curve=arch_curve,
        allonx_result=allonx_res,
        cross_sections=cross_sections,
        fixture_inspections=tuple(inspections),
        copilot_brief=copilot_brief,
        warnings_vi=tuple(warnings_vi),
        summary_vi=summary_vi,
    )
