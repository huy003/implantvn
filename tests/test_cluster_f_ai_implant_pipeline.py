"""Cluster F — Brutal Cross-Module Semantic Integration Test Suite.

Exercises the REAL end-to-end 7-module pipeline in ``ivn.ai_implant_pipeline``
with ZERO mocks on any of the 7 audited Cluster F engines:
1. ``ivn.reg_global_init`` (S3-AI-6)
2. ``ivn.ai_bone_site_analyzer`` (S3-AI-7)
3. ``ivn.ai_virtual_waxup`` (S3-AI-8)
4. ``ivn.ai_implant_proposer`` (S3-AI-4)
5. ``ivn.arch_cross_section`` (S3-UX-1)
6. ``ivn.ai_allonx_optimizer`` (S3-AI-9)
7. ``ivn.clinical_copilot`` (S3-AI-5)
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import re
from typing import Dict, List, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.ai_bone_site_analyzer import (
    LOWER_ARCH_FDI,
    NON_CALIBRATED_MISCH_CLASS,
    UPPER_ARCH_FDI,
)
from ivn.ai_implant_pipeline import (
    AIImplantPipelineError,
    AutoRegHandoffResult,
    FullArchAllOnXPipelineResult,
    SingleSitePipelineResult,
    run_cbct_ios_auto_reg_handoff,
    run_full_arch_allonx_ai_workflow,
    run_single_site_ai_workflow,
)
from ivn.ai_implant_proposer import AIProposerConfig
from ivn.clinical_copilot import format_brief_text_vi
from ivn.frames import assert_rigid
from ivn.reg_global_init import (
    STATUS_AMBIGUOUS_FAIL_CLOSED,
    STATUS_ESTIMATED,
    STATUS_FAILED,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_PATH = REPO_ROOT / "ivn" / "ai_implant_pipeline.py"

_PATH_LEAK_RE = re.compile(
    r"[/](?:Users|home|Volumes|tmp|private|var)[/]|[A-Za-z]:\\|file://",
    re.IGNORECASE,
)
_PHI_LEAK_RE = re.compile(
    r"\b(?:PatientName|PatientID|MRN|SSN|CCCD|CMND|BHYT|StudyInstanceUID|SeriesInstanceUID)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Synthetic anatomical phantom builders (strict CBCT_LPS, mm)
# ---------------------------------------------------------------------------


def _make_horseshoe_teeth_and_curve(
    arch: str,
    *,
    width_mm: float = 28.0,
    depth_mm: float = 42.0,
    z_mm: float = 0.0,
    md_mm: float = 5.5,
) -> Tuple[Dict[int, Dict[str, object]], np.ndarray]:
    """Ordered right-to-left horseshoe arch in CBCT_LPS (-X Right, -Y Anterior, +Z Superior)."""
    fdis = UPPER_ARCH_FDI if arch == "upper" else LOWER_ARCH_FDI
    u_vals = np.linspace(-1.0, 1.0, 16)
    teeth: Dict[int, Dict[str, object]] = {}
    for fdi, u in zip(fdis, u_vals):
        x = width_mm * math.sin(0.5 * math.pi * float(u))
        y = -0.5 * depth_mm + depth_mm * (1.0 - math.cos(0.5 * math.pi * float(u)))
        teeth[fdi] = {"centroid_lps_mm": (x, y, z_mm), "mesial_distal_mm": md_mm}

    u_dense = np.linspace(-1.0, 1.0, 65)
    curve = np.column_stack(
        [
            width_mm * np.sin(0.5 * math.pi * u_dense),
            -0.5 * depth_mm + depth_mm * (1.0 - np.cos(0.5 * math.pi * u_dense)),
            np.full_like(u_dense, z_mm),
        ]
    )
    return teeth, curve


def _site_frame_from_curve(curve: np.ndarray, target_pt: np.ndarray, arch: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute local (t_hat, b_hat, o_hat) along a right-to-left horseshoe curve near target_pt."""
    dists = np.linalg.norm(curve - target_pt[None, :], axis=1)
    idx = int(np.argmin(dists))
    i0 = max(0, idx - 1)
    i1 = min(len(curve) - 1, idx + 1)
    t_hat = curve[i1] - curve[i0]
    t_hat = t_hat / float(np.linalg.norm(t_hat))
    sup = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    b_hat = np.cross(t_hat, sup)
    b_hat = b_hat / float(np.linalg.norm(b_hat))
    o_hat = sup if arch == "lower" else -sup
    return t_hat, b_hat, o_hat


def _make_local_site_volume_and_geometry(
    *,
    site_center_lps: np.ndarray,
    t_hat: np.ndarray,
    b_hat: np.ndarray,
    o_hat: np.ndarray,
    ridge_half_md_mm: float = 12.0,
    ridge_half_bl_mm: float = 5.0,
    crest_offset_from_site_mm: float = -2.0,
    ridge_height_mm: float = 18.0,
    buccal_cort_mm: float = 1.6,
    lingual_cort_mm: float = 1.4,
    cort_hu: float = 1400.0,
    trab_hu: float = 600.0,
    spacing_mm: float = 0.5,
    include_tooth_label_id: int | None = None,
    socket_depth_mm: float = 9.0,
    canal_depth_below_crest_mm: float = 15.0,
) -> Dict[str, object]:
    """Build a right-handed 3D voxel volume oriented to the site frame with affine_lps.

    Volume axes (i, j, k) align with (t_hat, b_hat, o_hat) or (-t_hat, b_hat, -o_hat)
    ensuring strictly right-handed det(R) == +1!
    """
    e_i = t_hat.copy()
    e_j = b_hat.copy()
    e_k = np.cross(e_i, e_j)
    e_k /= float(np.linalg.norm(e_k))
    # Track sign of o_hat relative to e_k so voxels span coronal & apical cleanly.
    o_dot_k = float(np.dot(o_hat, e_k))
    assert abs(o_dot_k) > 0.99

    t_coords = np.arange(-ridge_half_md_mm - 4.0, ridge_half_md_mm + 4.0 + 1e-9, spacing_mm)
    b_coords = np.arange(-ridge_half_bl_mm - 4.0, ridge_half_bl_mm + 4.0 + 1e-9, spacing_mm)
    # Build coordinates along +o_hat from (crest - ridge_height - 5) up to (max(0, crest) + 8).
    o_lo = crest_offset_from_site_mm - ridge_height_mm - 5.0
    o_hi = max(0.0, crest_offset_from_site_mm) + 8.0
    u_vals_raw = np.arange(o_lo, o_hi + 1e-9, spacing_mm)
    k_coords = u_vals_raw if o_dot_k > 0.0 else (-u_vals_raw[::-1])

    ni, nj, nk = len(t_coords), len(b_coords), len(k_coords)
    origin_lps = site_center_lps + t_coords[0] * e_i + b_coords[0] * e_j + k_coords[0] * e_k
    aff = np.eye(4, dtype=np.float64)
    aff[:3, 0] = e_i * spacing_mm
    aff[:3, 1] = e_j * spacing_mm
    aff[:3, 2] = e_k * spacing_mm
    aff[:3, 3] = origin_lps

    # Construct 3D local (t, b, o) coordinate grids indexed [k, j, i].
    KK, JJ, II = np.meshgrid(k_coords, b_coords, t_coords, indexing="ij")
    OO = KK * o_dot_k

    crest_o = crest_offset_from_site_mm
    floor_o = crest_o - ridge_height_mm
    in_bone = (
        (np.abs(II) <= ridge_half_md_mm + 1e-9)
        & (np.abs(JJ) <= ridge_half_bl_mm + 1e-9)
        & (OO <= crest_o + 1e-9)
        & (OO >= floor_o - 1e-9)
    )
    in_b_cort = in_bone & (JJ >= ridge_half_bl_mm - buccal_cort_mm - 1e-9)
    in_l_cort = in_bone & (JJ <= -ridge_half_bl_mm + lingual_cort_mm + 1e-9)

    hu_vol = np.full((nk, nj, ni), -1000.0, dtype=np.float64)
    hu_vol[in_bone] = trab_hu
    hu_vol[in_b_cort | in_l_cort] = cort_hu

    labels = np.zeros((nk, nj, ni), dtype=np.int32)
    labels[in_bone] = 1
    if include_tooth_label_id is not None:
        # Tapered intra-bony root socket (wider coronally at crest_o, narrower apically).
        frac = np.clip((crest_o - OO) / max(socket_depth_mm, 1e-6), 0.0, 1.0)
        rad = 2.6 - 1.3 * frac
        in_tooth = (
            (OO <= crest_o + 1e-9)
            & (OO >= crest_o - socket_depth_mm - 1e-9)
            & ((II * II + JJ * JJ) <= rad * rad)
        )
        labels[in_tooth] = int(include_tooth_label_id)

    # Canal polyline running mesiodistally along t_hat at canal_depth_below_crest_mm.
    crest_pt = site_center_lps + crest_o * o_hat
    canal_o = crest_o - canal_depth_below_crest_mm
    canal_poly = np.vstack(
        [
            site_center_lps - 14.0 * t_hat + canal_o * o_hat,
            site_center_lps + 0.0 * t_hat + canal_o * o_hat,
            site_center_lps + 14.0 * t_hat + canal_o * o_hat,
        ]
    )

    # Adjacent roots at +/- 6.0 mm along t_hat (far enough for 4.0 mm implant + 1.5 mm margin!).
    root_pts = []
    for sgn in (-1.0, 1.0):
        for depth in (2.0, 6.0, 10.0):
            root_pts.append(site_center_lps + (sgn * 6.0) * t_hat + (crest_o - depth) * o_hat)
    adjacent_roots = np.asarray(root_pts, dtype=np.float64)

    # Antagonist occlusal cloud 9.5 mm coronal to crest_o.
    antag_pts = []
    for dt in np.linspace(-3.0, 3.0, 5):
        for db in np.linspace(-3.0, 3.0, 5):
            antag_pts.append(site_center_lps + dt * t_hat + db * b_hat + (crest_o + 9.5) * o_hat)
    antagonist = np.asarray(antag_pts, dtype=np.float64)

    return {
        "hu_volume": hu_vol,
        "bone_mask": in_bone,
        "label_volume": labels,
        "affine_lps": aff,
        "crest_lps": crest_pt,
        "canal_poly": canal_poly,
        "adjacent_roots": adjacent_roots,
        "antagonist_points": antagonist,
    }


def _make_allonx_horseshoe(
    arch: str,
    *,
    n_pts: int = 33,
    half_width_mm: float = 27.0,
    depth_mm: float = 34.0,
    crest_z_mm: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    thetas = np.linspace(-math.pi / 2.0, math.pi / 2.0, n_pts)
    x = half_width_mm * np.sin(thetas)
    y = (0.5 * depth_mm) - depth_mm * np.cos(thetas)
    z = np.full_like(x, crest_z_mm, dtype=np.float64)
    centerline = np.column_stack((x, y, z))
    occ_normal = np.array([0.0, 0.0, 1.0 if arch == "lower" else -1.0], dtype=np.float64)
    heights = np.full(n_pts, 18.0, dtype=np.float64)
    widths = np.full(n_pts, 9.0, dtype=np.float64)

    # Bilateral IAN canals (lower) or maxillary sinuses (upper).
    haz_pts = []
    canal_polys = []
    for side_sign in (-1.0, 1.0):
        ys = np.linspace(3.0, 22.0, 12)
        if arch == "lower":
            poly = np.column_stack(
                [
                    side_sign * (22.0 + 0.12 * (ys - 3.0)),
                    ys,
                    -8.0 - 0.15 * (ys - 3.0),
                ]
            )
            canal_polys.append(poly)
            haz_pts.append(poly)
        else:
            for zv in np.linspace(7.0, 18.0, 4):
                haz_pts.append(
                    np.column_stack(
                        [
                            side_sign * (22.0 + 0.08 * (ys - 3.0)),
                            ys,
                            np.full_like(ys, zv),
                        ]
                    )
                )
    hazards = np.vstack(haz_pts)
    ends = (
        np.array([-half_width_mm, 0.5 * depth_mm, crest_z_mm], dtype=np.float64),
        np.array([half_width_mm, 0.5 * depth_mm, crest_z_mm], dtype=np.float64),
    )
    return centerline, occ_normal, heights, widths, hazards, ends


def _make_asymmetric_teeth_cloud(seed: int = 7) -> np.ndarray:
    """Create an asymmetric 3D dental arch point cloud with unambiguous SO(3) chirality."""
    rng = np.random.default_rng(seed)
    pts: List[np.ndarray] = []
    # 11 asymmetric tooth crowns (missing tooth 46 -> deliberate L/R chirality break!)
    thetas = np.linspace(-math.pi * 0.48, math.pi * 0.48, 12)
    for idx, th in enumerate(thetas):
        if idx == 1:  # Edentulous gap at right molar (breaks L/R symmetry)
            continue
        cx = 26.0 * math.sin(th)
        cy = 18.0 - 34.0 * math.cos(th)
        # Distinct crown height/width progression from molar to incisor
        rx = 2.6 + (0.9 if abs(th) > 0.7 else 0.0) + (0.5 if idx == 10 else 0.0)
        ry = 2.4 + (0.7 if idx in (0, 11) else 0.0)
        rz = 3.2 + (0.8 if idx in (4, 5, 6, 7) else 0.0)
        u = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
        v = np.linspace(-0.4 * math.pi, 0.45 * math.pi, 5)
        uu, vv = np.meshgrid(u, v)
        sx = cx + rx * np.cos(vv) * np.cos(uu)
        sy = cy + ry * np.cos(vv) * np.sin(uu)
        sz = rz * np.sin(vv) + (1.2 * math.sin(th) if idx > 6 else 0.0)
        pts.append(np.column_stack([sx.ravel(), sy.ravel(), sz.ravel()]))
    cloud = np.vstack(pts)
    cloud += rng.normal(0.0, 0.01, size=cloud.shape)
    return cloud


def _make_symmetric_arch_cloud() -> np.ndarray:
    """Perfectly bilaterally symmetric arch cloud (triggers AMBIGUOUS_FAIL_CLOSED mirror veto)."""
    pts: List[np.ndarray] = []
    half_thetas = np.linspace(0.10, math.pi * 0.45, 5)
    for th in half_thetas:
        for sgn in (-1.0, 1.0):
            cx = sgn * 25.0 * math.sin(th)
            cy = 16.0 - 32.0 * math.cos(th)
            u = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
            v = np.linspace(-0.4 * math.pi, 0.4 * math.pi, 4)
            uu, vv = np.meshgrid(u, v)
            pts.append(
                np.column_stack(
                    [
                        (cx + 2.8 * np.cos(vv) * np.cos(uu)).ravel(),
                        (cy + 2.8 * np.cos(vv) * np.sin(uu)).ravel(),
                        (3.5 * np.sin(vv)).ravel(),
                    ]
                )
            )
    return np.vstack(pts)


def _random_se3(seed: int, trans_mag: float = 800.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    trans = rng.uniform(-trans_mag, trans_mag, size=(3,))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans
    assert_rigid(mat, tol=1e-12)
    return rot, trans, mat


def _xform_pts(pts: np.ndarray, rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    return pts @ rot.T + trans[None, :]


def _xform_teeth(teeth: Dict[int, Dict[str, object]], rot: np.ndarray, trans: np.ndarray) -> Dict[int, Dict[str, object]]:
    out: Dict[int, Dict[str, object]] = {}
    for fdi, info in teeth.items():
        d = dict(info)
        c = np.asarray(info["centroid_lps_mm"], dtype=np.float64)
        d["centroid_lps_mm"] = tuple((rot @ c + trans).tolist())
        out[fdi] = d
    return out


def _assert_clean_json_and_governance(payload: dict) -> str:
    raw = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    decoded = json.loads(raw)
    assert decoded == payload
    assert payload["frame"] == "CBCT_LPS"
    assert payload["draft_ai"] is True
    assert payload["clinician_approval_required"] is True
    assert payload["approval_implied"] is False
    assert payload["phi_free"] is True
    assert not _PATH_LEAK_RE.search(raw), f"Path leak found in JSON: {raw[:400]}"
    assert not _PHI_LEAK_RE.search(raw), f"PHI token found in JSON: {raw[:400]}"
    return raw


# ---------------------------------------------------------------------------
# 1. Static Py3.9 AST & Zero Qt/VTK/Network Import Gate
# ---------------------------------------------------------------------------


def test_pipeline_module_py39_ast_and_pure_imports() -> None:
    src = PIPELINE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(PIPELINE_PATH))
    forbidden_roots = {
        "qt", "PyQt5", "PyQt6", "PySide2", "PySide6", "slicer", "vtk",
        "urllib", "http", "socket", "requests", "httpx", "ssl", "ftplib", "smtplib",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                assert root not in forbidden_roots, f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            assert root not in forbidden_roots, f"Forbidden from-import: {node.module}"
        elif isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    kw_names = {k.arg for k in dec.keywords if k.arg}
                    assert "slots" not in kw_names, "Py3.10+ dataclass(slots=...) forbidden"
                    assert "kw_only" not in kw_names, "Py3.10+ dataclass(kw_only=...) forbidden"
        elif isinstance(node, ast.Match):
            raise AssertionError("Py3.10+ match statement forbidden")


# ---------------------------------------------------------------------------
# 2. Full 7-Stage Single-Tooth & Immediate-Extraction End-to-End Workflows
# ---------------------------------------------------------------------------


def test_single_site_full_7_stage_immediate_extraction_calibrated_ct() -> None:
    teeth_full, curve = _make_horseshoe_teeth_and_curve("lower", z_mm=0.0)
    site_pt = np.asarray(teeth_full[46]["centroid_lps_mm"], dtype=np.float64)
    t_hat, b_hat, o_hat = _site_frame_from_curve(curve, site_pt, "lower")
    geom = _make_local_site_volume_and_geometry(
        site_center_lps=site_pt,
        t_hat=t_hat,
        b_hat=b_hat,
        o_hat=o_hat,
        include_tooth_label_id=46,
        socket_depth_mm=9.0,
        canal_depth_below_crest_mm=15.0,
        trab_hu=620.0,  # Misch D3 (350..850)
    )
    labels_orig = geom["label_volume"].copy()

    res = run_single_site_ai_workflow(
        present_teeth=teeth_full,
        arch="lower",
        target_fdi=46,
        arch_curve_lps_mm=curve,
        hu_volume=geom["hu_volume"],
        affine_lps=geom["affine_lps"],
        bone_mask=geom["bone_mask"],
        label_volume=geom["label_volume"],
        extract_label_ids=(46,),
        extract_fdis=(46,),
        hu_calibrated=True,
        imaging_modality="CT",
        is_cbct_device=False,
        phantom_calibrated=True,
        canal_polylines_lps=[geom["canal_poly"]],
        adjacent_roots_lps=geom["adjacent_roots"],
        antagonist_points_lps_mm=geom["antagonist_points"],
        implant_sizes=((3.5, 8.0), (4.0, 10.0), (4.5, 11.5)),
        slice_volume_for_cross_section=True,
        case_label="cluster_f_imm_46",
    )

    assert isinstance(res, SingleSitePipelineResult)
    assert res.downstream_executed is True
    assert res.status == "ESTIMATED"
    assert res.target_fdi == 46
    assert res.hu_calibrated is True
    assert res.f06_uncalibrated_warning is False
    assert res.intensity_mode == "HU_CALIBRATED_CT"
    # Non-destructive virtual extraction: input label_volume untouched!
    assert np.array_equal(geom["label_volume"], labels_orig)
    assert res.virtual_extraction is not None
    assert res.virtual_extraction.extracted_label_ids == (46,)
    assert len(res.immediate_engagements) == 1
    assert res.immediate_engagements[0].buccal_plate_thickness_mm >= 1.5
    assert res.immediate_engagements[0].apical_engagement_bone_mm >= 3.0
    assert res.immediate_engagements[0].immediate_implant_risk is False
    assert res.selected_site is not None and res.selected_site.missing_fdi == (46,)
    assert res.bone_profile is not None
    assert res.bone_profile.misch_class == "UNVERIFIED"
    assert res.bone_profile.trabecular_hu_mean is not None
    assert 500.0 <= res.bone_profile.trabecular_hu_mean <= 750.0
    assert res.waxup is not None and res.waxup.signed_volume_mm3 > 0.0
    assert res.implant_report is not None and res.implant_report.status == "ESTIMATED"
    top = res.implant_report.candidates[0]
    assert top.canal_clearance_mm is not None and top.canal_clearance_mm >= 2.0
    assert res.arch_curve is not None
    assert res.cross_sections is not None and res.cross_sections.slices is not None
    assert res.cross_section_inspection is not None
    insp = res.cross_section_inspection
    assert insp.implant_projection is not None
    assert insp.canal_hit_count == 1
    assert insp.min_canal_center_distance_2d_mm is not None
    assert insp.min_canal_center_distance_2d_mm >= 2.0
    # Verify exact clinical Copilot integration with zero redactions!
    assert res.copilot_brief.redaction_count == 0
    assert res.copilot_brief.intensity_mode == "HU_CALIBRATED_CT"
    assert res.copilot_brief.approval_implied is False
    assert res.copilot_brief.can_mutate_review_graph is False
    payload = res.to_dict()
    _assert_clean_json_and_governance(payload)


def test_single_site_upper_arch_preserves_right_to_left_order_and_anterior_palatal_exit() -> None:
    """Critical cross-module sign check: upper arch occlusal_normal=-Z MUST NOT reverse arch curve!"""
    teeth_full, curve = _make_horseshoe_teeth_and_curve("upper", z_mm=10.0)
    teeth_missing = {f: v for f, v in teeth_full.items() if f != 11}
    site_pt = np.asarray(teeth_full[11]["centroid_lps_mm"], dtype=np.float64)
    t_hat, b_hat, o_hat = _site_frame_from_curve(curve, site_pt, "upper")
    assert o_hat[2] < -0.99  # root -> occlusal points inferiorly (-Z) in maxilla!

    geom = _make_local_site_volume_and_geometry(
        site_center_lps=site_pt,
        t_hat=t_hat,
        b_hat=b_hat,
        o_hat=o_hat,
        ridge_half_md_mm=12.0,
        ridge_half_bl_mm=5.0,
        ridge_height_mm=16.0,
        canal_depth_below_crest_mm=20.0,
    )
    sinus_pts = np.array(
        [
            site_pt - 5.0 * t_hat + 16.0 * (-o_hat),
            site_pt + 0.0 * t_hat + 16.0 * (-o_hat),
            site_pt + 5.0 * t_hat + 16.0 * (-o_hat),
        ],
        dtype=np.float64,
    )

    res = run_single_site_ai_workflow(
        present_teeth=teeth_missing,
        arch="upper",
        target_fdi=11,
        arch_curve_lps_mm=curve,
        hu_volume=geom["hu_volume"],
        affine_lps=geom["affine_lps"],
        bone_mask=geom["bone_mask"],
        hu_calibrated=False,
        sinus_points_lps=sinus_pts,
        adjacent_roots_lps=geom["adjacent_roots"],
        implant_sizes=((3.5, 8.0), (4.0, 10.0)),
        case_label="cluster_f_upper_11",
    )

    assert res.status == "ESTIMATED"
    assert res.arch_curve is not None
    # s=0 MUST remain patient RIGHT (-X) and s=L patient LEFT (+X), NOT reversed!
    assert res.arch_curve.sample_points_lps[0, 0] < -20.0
    assert res.arch_curve.sample_points_lps[-1, 0] > 20.0
    # Cross-section v_axis aligns with anatomical SUPERIOR (+Z)
    assert res.cross_section_inspection is not None
    assert res.cross_section_inspection.plane.v_axis_lps[2] > 0.99
    # Maxillary implant axis points apically (+Z toward sinus), NOT inferiorly!
    assert res.implant_report is not None
    top_plan = res.implant_report.candidates[0].plan
    assert top_plan.axis_lps[2] > 0.85
    # Anterior incisor 11 screw exit shifts palatally (-b_hat), avoiding labial surface!
    assert res.waxup is not None
    exit_rel = np.asarray(res.waxup.screw_exit_lps_mm) - np.asarray(res.selected_site.center_lps_mm)
    assert float(np.dot(exit_rel, b_hat)) < -0.5
    # F06 uncalibrated warning propagated end-to-end!
    assert res.f06_uncalibrated_warning is True
    assert res.bone_profile is not None and res.bone_profile.misch_class == NON_CALIBRATED_MISCH_CLASS
    assert res.copilot_brief.intensity_mode == "GV_UNCALIBRATED"
    assert res.copilot_brief.redaction_count == 0
    _assert_clean_json_and_governance(res.to_dict())


# ---------------------------------------------------------------------------
# 3. Full-Arch All-on-4 (Lower) & All-on-6 (Upper) + Cross-Sections + Copilot
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch,protocol,expected_n", [("lower", "all_on_4", 4), ("upper", "all_on_6", 6)])
def test_full_arch_allonx_workflow_end_to_end(arch: str, protocol: str, expected_n: int) -> None:
    cl, occ, heights, widths, hazards, ends = _make_allonx_horseshoe(arch)
    canal_polys = [hazards[:12], hazards[12:]] if arch == "lower" else None

    res = run_full_arch_allonx_ai_workflow(
        arch=arch,
        protocol=protocol,
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths,
        hazard_points_lps_mm=hazards,
        canal_polylines_lps=canal_polys,
        posterior_prosthesis_end_lps_mm=ends,
        hu_calibrated=False,
        case_label=f"cluster_f_{arch}_{protocol}",
    )

    assert isinstance(res, FullArchAllOnXPipelineResult)
    assert res.downstream_executed is True
    assert res.status == "FEASIBLE"
    assert res.arch_curve is not None
    # Right-to-left preserved for BOTH lower and upper arches!
    assert res.arch_curve.sample_points_lps[0, 0] < -20.0
    assert res.arch_curve.sample_points_lps[-1, 0] > 20.0
    assert res.allonx_result is not None and len(res.allonx_result.proposals) >= 1
    top_prop = res.allonx_result.proposals[0]
    assert len(top_prop.implants) == expected_n
    assert len(res.fixture_inspections) == expected_n
    # Distal tilted fixtures must show genuine out-of-plane tilt on cross-section slices!
    tilted_insps = [fi for fi, imp in zip(res.fixture_inspections, top_prop.implants) if imp.is_distal_tilted]
    assert len(tilted_insps) == 2
    for fi in tilted_insps:
        assert fi.implant_projection is not None
        assert fi.out_of_plane_angle_deg >= 14.0
    assert res.f06_uncalibrated_warning is True
    assert res.copilot_brief.intensity_mode == "GV_UNCALIBRATED"
    assert res.copilot_brief.redaction_count == 0
    _assert_clean_json_and_governance(res.to_dict())


# ---------------------------------------------------------------------------
# 4. Global Auto-Reg Handoff (45°/110°) & Mirrored-Arch Fail-Closed Blocking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("yaw_deg", [45.0, 110.0])
def test_auto_reg_handoff_recovers_large_misalignment_and_feeds_downstream(yaw_deg: float) -> None:
    target_cloud = _make_asymmetric_teeth_cloud(seed=11)
    # Build ground-truth misalignment: IOS starts rotated by yaw_deg + slight pitch and translated.
    r_mis = Rotation.from_euler("ZYX", [yaw_deg, 12.0, -7.0], degrees=True).as_matrix()
    t_mis = np.array([65.0, -48.0, 32.0], dtype=np.float64)
    source_ios = _xform_pts(target_cloud, r_mis, t_mis)

    # Also build IOS teeth map in the SAME misaligned IOS frame.
    teeth_cbct, curve_cbct = _make_horseshoe_teeth_and_curve("lower", z_mm=0.0)
    teeth_cbct_missing = {f: v for f, v in teeth_cbct.items() if f != 46}
    teeth_ios = _xform_teeth(teeth_cbct_missing, r_mis, t_mis)

    handoff = run_cbct_ios_auto_reg_handoff(
        source_ios,
        target_cloud,
        ios_present_teeth=teeth_ios,
        occlusal_up_hint_lps=(0.0, 0.0, 1.0),
    )

    assert isinstance(handoff, AutoRegHandoffResult)
    assert handoff.status == STATUS_ESTIMATED
    assert handoff.handoff_allowed is True
    assert handoff.transform_4x4 is not None
    assert_rigid(handoff.transform_4x4, tol=1e-9)
    assert handoff.transformed_ios_points_lps is not None
    assert handoff.transformed_present_teeth is not None
    err_pts = np.linalg.norm(handoff.transformed_ios_points_lps - target_cloud, axis=1)
    assert float(np.max(err_pts)) < 0.25
    _assert_clean_json_and_governance(handoff.to_dict())

    # Feed registered IOS teeth straight into site detection & virtual wax-up (CBCT_LPS)!
    site_pt = np.asarray(teeth_cbct[46]["centroid_lps_mm"], dtype=np.float64)
    t_hat, b_hat, o_hat = _site_frame_from_curve(curve_cbct, site_pt, "lower")
    geom = _make_local_site_volume_and_geometry(
        site_center_lps=site_pt, t_hat=t_hat, b_hat=b_hat, o_hat=o_hat
    )
    res = run_single_site_ai_workflow(
        present_teeth=handoff.transformed_present_teeth,
        arch="lower",
        target_fdi=46,
        arch_curve_lps_mm=curve_cbct,
        reg_handoff=handoff,
        hu_volume=geom["hu_volume"],
        affine_lps=geom["affine_lps"],
        bone_mask=geom["bone_mask"],
        canal_polylines_lps=[geom["canal_poly"]],
        adjacent_roots_lps=geom["adjacent_roots"],
        implant_sizes=((3.5, 8.0), (4.0, 10.0)),
        case_label=f"cluster_f_reg_{int(yaw_deg)}",
    )
    assert res.downstream_executed is True
    assert res.status == "ESTIMATED"
    assert res.selected_site is not None and res.selected_site.missing_fdi == (46,)
    assert np.linalg.norm(np.asarray(res.selected_site.center_lps_mm) - site_pt) < 1.5
    assert res.waxup is not None and res.waxup.signed_volume_mm3 > 0.0
    assert res.copilot_brief.redaction_count == 0
    _assert_clean_json_and_governance(res.to_dict())


def test_mirrored_symmetric_arch_ambiguous_fail_closed_blocks_downstream() -> None:
    sym_cloud = _make_symmetric_arch_cloud()
    r_mis = Rotation.from_euler("Z", 35.0, degrees=True).as_matrix()
    t_mis = np.array([25.0, -30.0, 15.0], dtype=np.float64)
    src_sym = _xform_pts(sym_cloud, r_mis, t_mis)

    handoff = run_cbct_ios_auto_reg_handoff(
        src_sym,
        sym_cloud,
        occlusal_up_hint_lps=(0.0, 0.0, 1.0),
    )
    assert handoff.status == STATUS_AMBIGUOUS_FAIL_CLOSED
    assert handoff.handoff_allowed is False
    assert handoff.transform_4x4 is None
    assert handoff.transformed_ios_points_lps is None
    assert handoff.transformed_present_teeth is None
    _assert_clean_json_and_governance(handoff.to_dict())

    with pytest.raises(AIImplantPipelineError):
        handoff.apply_transform_to_points(src_sym)

    # Blocked handoff MUST block BOTH single-site and All-on-X downstream workflows!
    teeth_full, curve = _make_horseshoe_teeth_and_curve("lower")
    res_single = run_single_site_ai_workflow(
        present_teeth={f: v for f, v in teeth_full.items() if f != 46},
        arch="lower",
        target_fdi=46,
        arch_curve_lps_mm=curve,
        reg_handoff=handoff,
        case_label="cluster_f_blocked_reg",
    )
    assert res_single.status == "BLOCKED_BY_REGISTRATION"
    assert res_single.downstream_executed is False
    assert res_single.bone_profile is None
    assert res_single.waxup is None
    assert res_single.implant_report is None
    assert res_single.cross_section_inspection is None
    assert res_single.copilot_brief.overall_status == "BLOCKED"
    _assert_clean_json_and_governance(res_single.to_dict())

    cl, occ, h, w, haz, ends = _make_allonx_horseshoe("lower")
    res_allonx = run_full_arch_allonx_ai_workflow(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        ridge_bone_height_mm=h,
        ridge_bone_width_mm=w,
        hazard_points_lps_mm=haz,
        posterior_prosthesis_end_lps_mm=ends,
        reg_handoff=handoff,
        case_label="cluster_f_blocked_allonx",
    )
    assert res_allonx.status == "BLOCKED_BY_REGISTRATION"
    assert res_allonx.downstream_executed is False
    assert res_allonx.allonx_result is None
    assert res_allonx.copilot_brief.overall_status == "BLOCKED"
    _assert_clean_json_and_governance(res_allonx.to_dict())


def test_failed_registration_blocks_downstream() -> None:
    bad_handoff = run_cbct_ios_auto_reg_handoff(
        np.zeros((5, 3), dtype=np.float64),
        np.zeros((5, 3), dtype=np.float64),
    )
    assert bad_handoff.status == STATUS_FAILED
    assert bad_handoff.handoff_allowed is False
    assert bad_handoff.transform_4x4 is None


# ---------------------------------------------------------------------------
# 5. End-to-End SE(3) Rigid Invariance & Covariance Across ALL 7 Stages
# ---------------------------------------------------------------------------


def test_end_to_end_se3_invariance_single_site_pipeline() -> None:
    teeth_full, curve = _make_horseshoe_teeth_and_curve("lower", z_mm=0.0)
    teeth_missing = {f: v for f, v in teeth_full.items() if f != 46}
    site_pt = np.asarray(teeth_full[46]["centroid_lps_mm"], dtype=np.float64)
    t_hat, b_hat, o_hat = _site_frame_from_curve(curve, site_pt, "lower")
    geom = _make_local_site_volume_and_geometry(
        site_center_lps=site_pt,
        t_hat=t_hat,
        b_hat=b_hat,
        o_hat=o_hat,
        include_tooth_label_id=46,
        trab_hu=960.0,  # Misch D2 (850..1250)
    )
    cfg = AIProposerConfig(top_k=3)

    base = run_single_site_ai_workflow(
        present_teeth=teeth_missing,
        arch="lower",
        target_fdi=46,
        arch_curve_lps_mm=curve,
        hu_volume=geom["hu_volume"],
        affine_lps=geom["affine_lps"],
        bone_mask=geom["bone_mask"],
        label_volume=geom["label_volume"],
        extract_label_ids=(46,),
        hu_calibrated=True,
        imaging_modality="CT",
        is_cbct_device=False,
        phantom_calibrated=True,
        canal_polylines_lps=[geom["canal_poly"]],
        adjacent_roots_lps=geom["adjacent_roots"],
        antagonist_points_lps_mm=geom["antagonist_points"],
        implant_sizes=((3.5, 8.0), (4.0, 10.0), (4.5, 11.5)),
        proposer_config=cfg,
        case_label="se3_base_46",
    )

    R, t, T = _random_se3(seed=20261219, trans_mag=950.0)
    aff_t = T @ geom["affine_lps"]
    assert_rigid(T, tol=1e-12)

    xform = run_single_site_ai_workflow(
        present_teeth=_xform_teeth(teeth_missing, R, t),
        arch="lower",
        target_fdi=46,
        arch_curve_lps_mm=_xform_pts(curve, R, t),
        hu_volume=geom["hu_volume"],
        affine_lps=aff_t,
        bone_mask=geom["bone_mask"],
        label_volume=geom["label_volume"],
        extract_label_ids=(46,),
        hu_calibrated=True,
        imaging_modality="CT",
        is_cbct_device=False,
        phantom_calibrated=True,
        canal_polylines_lps=[_xform_pts(geom["canal_poly"], R, t)],
        adjacent_roots_lps=_xform_pts(geom["adjacent_roots"], R, t),
        antagonist_points_lps_mm=_xform_pts(geom["antagonist_points"], R, t),
        implant_sizes=((3.5, 8.0), (4.0, 10.0), (4.5, 11.5)),
        proposer_config=cfg,
        case_label="se3_xform_46",
    )

    # Scalar invariants (MUST be identical across arbitrary 3D rotation + ~1m translation!)
    assert xform.status == base.status == "ESTIMATED"
    assert abs(xform.selected_site.mesial_distal_span_mm - base.selected_site.mesial_distal_span_mm) < 1e-6
    assert xform.bone_profile.misch_class == base.bone_profile.misch_class == "UNVERIFIED"
    assert abs(xform.bone_profile.trabecular_hu_mean - base.bone_profile.trabecular_hu_mean) < 1e-6
    assert abs(xform.bone_profile.available_bone_height_mm - base.bone_profile.available_bone_height_mm) < 1e-4
    assert xform.bone_profile.ridge_widths_mm.keys() == base.bone_profile.ridge_widths_mm.keys()
    for dk in base.bone_profile.ridge_widths_mm:
        assert abs(xform.bone_profile.ridge_widths_mm[dk] - base.bone_profile.ridge_widths_mm[dk]) < 1e-4
    assert xform.waxup.restoration_mode == base.waxup.restoration_mode
    assert abs(xform.waxup.signed_volume_mm3 - base.waxup.signed_volume_mm3) < 1e-5
    assert abs(xform.waxup.md_width_mm - base.waxup.md_width_mm) < 1e-6
    assert abs(xform.waxup.bl_width_mm - base.waxup.bl_width_mm) < 1e-6
    assert abs(xform.waxup.angulation_vs_bone_deg - base.waxup.angulation_vs_bone_deg) < 1e-5

    b_top = base.implant_report.candidates[0]
    x_top = xform.implant_report.candidates[0]
    assert x_top.plan.diameter_mm == b_top.plan.diameter_mm
    assert x_top.plan.length_mm == b_top.plan.length_mm
    # Note: discrete 0.5 mm voxel-extracted bone_points_lps has a 0.05 mm compass depth step
    # discontinuity right at half-voxel slice boundary (da=0.25 vs 0.30 mm).
    assert abs(x_top.canal_clearance_mm - b_top.canal_clearance_mm) < 0.06
    assert abs(x_top.buccal_wall_mm - b_top.buccal_wall_mm) < 0.06
    assert abs(x_top.lingual_wall_mm - b_top.lingual_wall_mm) < 0.06
    assert abs(x_top.prosthetic_angle_deg - b_top.prosthetic_angle_deg) < 0.05

    assert abs(xform.arch_curve.total_arc_length_mm - base.arch_curve.total_arc_length_mm) < 1e-6
    assert abs(xform.cross_section_inspection.s_mm - base.cross_section_inspection.s_mm) < 1e-6
    assert abs(
        xform.cross_section_inspection.min_canal_center_distance_2d_mm
        - base.cross_section_inspection.min_canal_center_distance_2d_mm
    ) < 0.06

    # 3D pose covariance (MUST transform exactly as R@p + t and R@v!)
    assert np.allclose(
        np.asarray(xform.selected_site.center_lps_mm),
        R @ np.asarray(base.selected_site.center_lps_mm) + t,
        atol=1e-5,
    )
    assert np.allclose(
        np.asarray(xform.bone_profile.crest_lps_mm),
        R @ np.asarray(base.bone_profile.crest_lps_mm) + t,
        atol=1e-4,
    )
    assert np.allclose(
        np.asarray(xform.waxup.prosthetic_axis_lps),
        R @ np.asarray(base.waxup.prosthetic_axis_lps),
        atol=1e-5,
    )
    assert np.allclose(
        np.asarray(xform.waxup.screw_exit_lps_mm),
        R @ np.asarray(base.waxup.screw_exit_lps_mm) + t,
        atol=1e-5,
    )
    assert np.allclose(
        np.asarray(x_top.plan.platform_lps),
        R @ np.asarray(b_top.plan.platform_lps) + t,
        atol=0.06,
    )
    assert np.allclose(
        np.asarray(x_top.plan.axis_lps),
        R @ np.asarray(b_top.plan.axis_lps),
        atol=0.01,
    )
    assert np.allclose(
        np.asarray(xform.cross_section_inspection.plane.origin_lps),
        R @ np.asarray(base.cross_section_inspection.plane.origin_lps) + t,
        atol=1e-4,
    )


def test_end_to_end_se3_invariance_allonx_pipeline() -> None:
    cl, occ, heights, widths, hazards, ends = _make_allonx_horseshoe("lower")
    canal_polys = [hazards[:12], hazards[12:]]
    base = run_full_arch_allonx_ai_workflow(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=cl,
        occlusal_normal_lps=occ,
        ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths,
        hazard_points_lps_mm=hazards,
        canal_polylines_lps=canal_polys,
        posterior_prosthesis_end_lps_mm=ends,
        case_label="se3_allonx_base",
    )

    R, t, _ = _random_se3(seed=991177, trans_mag=1100.0)
    xform = run_full_arch_allonx_ai_workflow(
        arch="lower",
        protocol="all_on_4",
        ridge_centerline_lps_mm=_xform_pts(cl, R, t),
        occlusal_normal_lps=R @ occ,
        ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths,
        hazard_points_lps_mm=_xform_pts(hazards, R, t),
        canal_polylines_lps=[_xform_pts(p, R, t) for p in canal_polys],
        posterior_prosthesis_end_lps_mm=(R @ ends[0] + t, R @ ends[1] + t),
        case_label="se3_allonx_xform",
    )

    bp = base.allonx_result.proposals[0]
    xp = xform.allonx_result.proposals[0]
    assert abs(xp.ap_spread_mm - bp.ap_spread_mm) < 1e-4
    assert abs(xp.cantilever_ap_ratio - bp.cantilever_ap_ratio) < 1e-4
    assert abs(xp.max_mua_divergence_deg - bp.max_mua_divergence_deg) < 1e-4
    assert abs(xp.min_hazard_clearance_mm - bp.min_hazard_clearance_mm) < 1e-4
    for bi, xi in zip(bp.implants, xp.implants):
        assert xi.site_id == bi.site_id
        assert xi.mua_angle_deg == bi.mua_angle_deg
        assert abs(xi.tilt_from_occlusal_deg - bi.tilt_from_occlusal_deg) < 1e-4
        assert np.allclose(np.asarray(xi.platform_lps_mm), R @ np.asarray(bi.platform_lps_mm) + t, atol=1e-4)
        assert np.allclose(np.asarray(xi.axis_lps), R @ np.asarray(bi.axis_lps), atol=1e-4)
    for bf, xf in zip(base.fixture_inspections, xform.fixture_inspections):
        assert abs(xf.s_mm - bf.s_mm) < 1e-4
        assert abs(xf.out_of_plane_angle_deg - bf.out_of_plane_angle_deg) < 1e-4


# ---------------------------------------------------------------------------
# 6. Zero-PHI & F06 Fail-Closed Propagation Tests
# ---------------------------------------------------------------------------


def test_f06_uncalibrated_and_contradiction_block_and_zero_phi() -> None:
    teeth_full, curve = _make_horseshoe_teeth_and_curve("lower")
    teeth_missing = {f: v for f, v in teeth_full.items() if f != 46}
    site_pt = np.asarray(teeth_full[46]["centroid_lps_mm"], dtype=np.float64)
    t_hat, b_hat, o_hat = _site_frame_from_curve(curve, site_pt, "lower")
    geom = _make_local_site_volume_and_geometry(
        site_center_lps=site_pt, t_hat=t_hat, b_hat=b_hat, o_hat=o_hat, trab_hu=1400.0
    )

    # Case A: default hu_calibrated=False -> zero Misch D1-D4 claim, GV_UNCALIBRATED everywhere!
    res_uncal = run_single_site_ai_workflow(
        present_teeth=teeth_missing,
        arch="lower",
        target_fdi=46,
        arch_curve_lps_mm=curve,
        hu_volume=geom["hu_volume"],
        affine_lps=geom["affine_lps"],
        bone_mask=geom["bone_mask"],
        canal_polylines_lps=[geom["canal_poly"]],
        adjacent_roots_lps=geom["adjacent_roots"],
        case_label="f06_uncal_46",
    )
    assert res_uncal.hu_calibrated is False
    assert res_uncal.f06_uncalibrated_warning is True
    assert res_uncal.intensity_mode == "GV_UNCALIBRATED"
    assert res_uncal.bone_profile.misch_class == NON_CALIBRATED_MISCH_CLASS
    assert res_uncal.bone_profile.trabecular_hu_mean is None
    assert res_uncal.bone_profile.buccal_cortical_thickness_mm is None
    assert res_uncal.copilot_brief.intensity_mode == "GV_UNCALIBRATED"
    assert res_uncal.copilot_brief.redaction_count == 0
    raw_json = _assert_clean_json_and_governance(res_uncal.to_dict())
    copilot_txt = format_brief_text_vi(res_uncal.copilot_brief)
    assert not _PATH_LEAK_RE.search(copilot_txt)
    assert not _PHI_LEAK_RE.search(copilot_txt)
    assert "GV chưa hiệu chuẩn" in copilot_txt or "F06" in copilot_txt
    assert '"misch_class": "D1"' not in raw_json

    # Case B: contradiction — claiming hu_calibrated=True on CBCT MUST trigger F06_BLOCKED!
    res_contra = run_single_site_ai_workflow(
        present_teeth=teeth_missing,
        arch="lower",
        target_fdi=46,
        arch_curve_lps_mm=curve,
        hu_volume=geom["hu_volume"],
        affine_lps=geom["affine_lps"],
        bone_mask=geom["bone_mask"],
        hu_calibrated=True,
        imaging_modality="CBCT",
        is_cbct_device=True,
        phantom_calibrated=False,
        canal_polylines_lps=[geom["canal_poly"]],
        adjacent_roots_lps=geom["adjacent_roots"],
        case_label="f06_contra_46",
    )
    assert res_contra.hu_calibrated is False
    assert res_contra.f06_uncalibrated_warning is True
    assert res_contra.intensity_mode == "F06_BLOCKED"
    assert res_contra.bone_profile.misch_class == NON_CALIBRATED_MISCH_CLASS
    assert res_contra.bone_profile.trabecular_hu_mean is None
    assert res_contra.copilot_brief.intensity_mode == "F06_BLOCKED"
    assert res_contra.copilot_brief.overall_status == "BLOCKED"
    assert res_contra.copilot_brief.redaction_count == 0
    _assert_clean_json_and_governance(res_contra.to_dict())

    # Case C: PHI / developer path in case_label MUST raise fail-closed!
    with pytest.raises(AIImplantPipelineError):
        run_single_site_ai_workflow(
            present_teeth=teeth_missing,
            arch="lower",
            target_fdi=46,
            arch_curve_lps_mm=curve,
            case_label="Patient_Nguyen_Van_A_MRN_123456",
        )
    with pytest.raises(AIImplantPipelineError):
        run_full_arch_allonx_ai_workflow(
            arch="lower",
            protocol="all_on_4",
            ridge_centerline_lps_mm=_make_allonx_horseshoe("lower")[0],
            occlusal_normal_lps=(0.0, 0.0, 1.0),
            ridge_bone_height_mm=np.full(33, 18.0),
            ridge_bone_width_mm=np.full(33, 9.0),
            case_label="/Users/dev/secret_case",
        )


def test_copilot_raw_imaging_f06_contradiction_blocks_even_after_scrub() -> None:
    """Regression: explain_case_qc_state must block raw CBCT HU claims before sanitizer redacts them."""
    from ivn.clinical_copilot import explain_case_qc_state

    brief = explain_case_qc_state(
        diagnostics={
            "imaging_f06": {
                "status": "PASS",
                "is_cbct_device": True,
                "intensity_unit": "HU_calibrated_CT",
            }
        }
    )
    assert brief.overall_status == "BLOCKED"
    assert brief.intensity_mode == "F06_BLOCKED"
    assert brief.prioritized_findings[0].domain == "imaging_f06"
    assert brief.prioritized_findings[0].status == "BLOCKED"


def test_cluster_f_bsr_preset_and_dossier_parity() -> None:
    """Verify Cluster F loads canonical BSR-observed presets and enforces key dossier guards."""
    from ivn.ai_allonx_optimizer import AllOnXRequest, load_allonx_bsr_presets, propose_allonx_plans
    from ivn.ai_bone_site_analyzer import (
        _REF_SLOT_WIDTH_LOWER_MM,
        _REF_SLOT_WIDTH_UPPER_MM,
        detect_edentulous_sites,
        load_bone_site_preset_metadata,
    )
    from ivn.ai_implant_pipeline import load_cluster_f_bsr_presets
    from ivn.ai_implant_proposer import (
        AIProposerConfig,
        bsr_observed_proposer_config,
        load_proposer_bsr_presets,
        propose_implant_placements,
    )
    from ivn.ai_virtual_waxup import VirtualWaxupError, load_waxup_bsr_presets, propose_virtual_waxup
    from ivn.arch_cross_section import load_canal_bsr_preset_radius_mm
    from ivn.clinical_copilot import bsr_validator_flag_reason_codes, explain_case_qc_state, format_brief_text_vi
    from ivn.fdi_assign import _OBSERVED_WIDTHS
    from ivn.reg_global_init import (
        DEFAULT_DISTINCT_ANGLE_DEG,
        DEFAULT_DISTINCT_TRANSLATION_MM,
        DEFAULT_FINE_MAX_ITERS,
        DEFAULT_INLIER_DISTANCE_THRESHOLD_MM,
        DEFAULT_MAX_COARSE_SOURCE_POINTS,
        DEFAULT_MAX_COARSE_TARGET_POINTS,
        DEFAULT_MAX_FINE_SOURCE_POINTS,
        DEFAULT_MAX_FINE_TARGET_POINTS,
        DEFAULT_MAX_RMS_MM,
        DEFAULT_MIN_AMBIGUITY_RATIO,
        DEFAULT_MIN_INLIER_FRACTION,
        load_registration_bsr_preset,
    )

    # 1. All 9 presets load cleanly; sinus honestly preserves ivn_synthetic_check (R-08 §1).
    all_presets = load_cluster_f_bsr_presets()
    assert len(all_presets) == 9
    assert all_presets["sinus_bsr_observed.json"]["preset_source"] == "ivn_synthetic_check"
    assert all_presets["canal_bsr_observed.json"]["radius_mm"] == pytest.approx(1.25)

    # 2. Registration preset alignment (never weaker than canonical presets).
    reg_p = load_registration_bsr_preset()
    assert DEFAULT_MAX_RMS_MM == pytest.approx(reg_p["max_surface_rms_mm"]) == pytest.approx(0.5)
    assert DEFAULT_INLIER_DISTANCE_THRESHOLD_MM == pytest.approx(reg_p["surface_match_radius_mm"]) == pytest.approx(1.0)
    assert DEFAULT_MAX_COARSE_SOURCE_POINTS == reg_p["coarse_ios_points"] == 600
    assert DEFAULT_MAX_COARSE_TARGET_POINTS == reg_p["coarse_target_points"] == 8000
    assert DEFAULT_MAX_FINE_SOURCE_POINTS == reg_p["final_ios_points"] == 4000
    assert DEFAULT_MAX_FINE_TARGET_POINTS == reg_p["max_target_points"] == 30000
    assert DEFAULT_DISTINCT_ANGLE_DEG == pytest.approx(reg_p["distinct_angle_deg"]) == pytest.approx(10.0)
    assert DEFAULT_FINE_MAX_ITERS == reg_p["scanbody_icp_max_iterations"] == 150
    assert DEFAULT_MIN_INLIER_FRACTION >= reg_p["min_icp_fitness"]
    assert DEFAULT_MIN_AMBIGUITY_RATIO >= 1.0 / reg_p["auto_ambiguity_score_ratio"]
    assert DEFAULT_DISTINCT_TRANSLATION_MM <= reg_p["auto_distinct_shift_mm"]

    # 3. Wax-up preset loader & R11-CROWN-SIZE-GUARD (crown_size_bsr_observed.json).
    wx_p = load_waxup_bsr_presets()
    assert wx_p["crown_size"]["x_correction_mm"] == pytest.approx(-0.2)
    assert wx_p["crown_tibase"]["screw_channel_polygon_sides"] == 100
    assert wx_p["prosthetic"]["crown_bottom_bias_c"] == pytest.approx(-0.28)
    ok_wx = propose_virtual_waxup(
        46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    )
    assert ok_wx.crown_size_preset_source == "bsr_observed"
    assert ok_wx.crown_size_checked_mm is not None
    assert ok_wx.crown_size_shift_mm == pytest.approx(0.0)
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            available_height_mm=30.0,  # 29.5 mm > 25.0 mm BSR bound
        )
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            buccolingual_width_mm=2.6,  # 2.6 - 0.2 = 2.4 < 2.5 mm BSR bound
        )

    # 4. Bone site analyzer reuses ivn.fdi_assign._OBSERVED_WIDTHS & warns on distal free-end.
    assert _REF_SLOT_WIDTH_UPPER_MM == _OBSERVED_WIDTHS["A"]
    assert _REF_SLOT_WIDTH_LOWER_MM == _OBSERVED_WIDTHS["B"]
    bs_meta = load_bone_site_preset_metadata()
    assert bs_meta["sinus_preset_source"] == "ivn_synthetic_check"
    assert bs_meta["bsr_missing_tooth_table_jaw_verified"] is False
    teeth_full, pts_curve = _make_horseshoe_teeth_and_curve("lower")
    teeth_map = {k: v for k, v in teeth_full.items() if k not in (46, 47, 48)}
    # Extend curve distally past tooth 45 so distal free-end detection triggers.
    distal_sites = detect_edentulous_sites(teeth_map, arch="lower", arch_curve_lps_mm=pts_curve)
    assert any(
        s.site_kind == "distal_free_end" and any("R-11 §3" in w for w in s.warnings_vi)
        for s in distal_sites
    )

    # 5. Proposer BSR presets & canal_radius_mm=1.25 subtraction.
    prop_p = load_proposer_bsr_presets()
    assert prop_p["canal_example_radius_mm"] == pytest.approx(1.25)
    assert prop_p["sinus_preset_source"] == "ivn_synthetic_check"
    cfg_bsr = bsr_observed_proposer_config()
    assert cfg_bsr.canal_radius_mm == pytest.approx(1.25)
    xs = np.linspace(-10.0, 10.0, 21)
    ys = np.linspace(-4.0, 4.0, 9)
    zs = np.linspace(-16.0, 0.0, 17)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    bone_pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    canal_line = np.array([[-10.0, 0.0, -14.0], [10.0, 0.0, -14.0]])
    rep_cl = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0), arch_tangent_lps=(1.0, 0.0, 0.0), occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower", site_fdi=46, implant_sizes=[(4.0, 10.0)], bone_points_lps=bone_pts,
        canal_points_lps=canal_line, config=AIProposerConfig(),
    )
    rep_bsr = propose_implant_placements(
        site_center_lps=(0.0, 0.0, 0.0), arch_tangent_lps=(1.0, 0.0, 0.0), occlusal_up_lps=(0.0, 0.0, 1.0),
        jaw="lower", site_fdi=46, implant_sizes=[(4.0, 10.0)], bone_points_lps=bone_pts,
        canal_points_lps=canal_line, config=bsr_observed_proposer_config(),
    )
    assert rep_cl.thresholds_used["canal_radius_mode"] == "centerline_only_unpadded"
    assert rep_bsr.thresholds_used["canal_radius_mode"] == "surface_radius_subtracted"
    assert rep_cl.candidates[0].canal_clearance_mm is not None
    assert rep_bsr.candidates[0].canal_clearance_mm is not None
    assert rep_cl.candidates[0].canal_clearance_mm - rep_bsr.candidates[0].canal_clearance_mm == pytest.approx(1.25, abs=1e-6)

    # 6. All-on-X preset loader & hazard_radius_mm subtraction + lower-arch caveat.
    ax_p = load_allonx_bsr_presets()
    assert ax_p["canal_example_radius_mm"] == pytest.approx(1.25)
    assert ax_p["sinus_preset_source"] == "ivn_synthetic_check"
    centerline, occ_normal, heights, widths, haz_pts, ends = _make_allonx_horseshoe("lower")
    ax_res0 = propose_allonx_plans(AllOnXRequest(
        arch="lower", protocol="all_on_4", ridge_centerline_lps_mm=centerline,
        occlusal_normal_lps=occ_normal, ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths, hazard_points_lps_mm=haz_pts,
        posterior_prosthesis_end_lps_mm=ends,
    ))
    assert ax_res0.status == "FEASIBLE"
    assert any("hazard_radius_mm=0.0" in w for w in ax_res0.proposals[0].warnings_vi)
    ax_res_r = propose_allonx_plans(AllOnXRequest(
        arch="lower", protocol="all_on_4", ridge_centerline_lps_mm=centerline,
        occlusal_normal_lps=occ_normal, ridge_bone_height_mm=heights,
        ridge_bone_width_mm=widths, hazard_points_lps_mm=haz_pts,
        posterior_prosthesis_end_lps_mm=ends,
        hazard_radius_mm=1.25,
    ))
    assert ax_res_r.status == "FEASIBLE"
    assert not any("hazard_radius_mm=0.0" in w for w in ax_res_r.proposals[0].warnings_vi)

    # 7. Cross-section canal preset helper.
    assert load_canal_bsr_preset_radius_mm() == pytest.approx(1.25)

    # 8. Clinical Copilot BSR validator bitmask & R-26 / R31-03 routing (no self-redaction).
    codes = bsr_validator_flag_reason_codes(0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40)
    assert codes == (
        "BONE_ENVELOPE_FAIL",
        "PARALLELISM_FAIL",
        "CANAL_CLEARANCE_FAIL",
        "DRILL_KINEMATICS_FAIL",
        "DRILL_KIT_INCOMPATIBLE",
        "SLEEVE_MODEL_COLLISION_FAIL",
    )
    brief = explain_case_qc_state(
        qc_state={
            "cards": [
                {"domain_key": "surgical_guide", "status": "FAIL", "reason_codes": ["SLEEVE_MODEL_COLLISION_FAIL"]},
                {"domain_key": "implant_bone", "status": "FAIL", "reason_codes": ["CATALOG_ITEM_MISMATCH", "DRILL_KIT_INCOMPATIBLE"]},
                {"domain_key": "registration_arch", "status": "FAIL", "reason_codes": ["ARCH_ORIENTATION_MISMATCH"]},
            ]
        }
    )
    text = format_brief_text_vi(brief)
    assert "<đã ẩn>" not in text
    by_dom = {f.domain: f for f in brief.prioritized_findings}
    assert by_dom["surgical_guide"].target_step == 7
    assert by_dom["implant_bone"].target_step == 7
    assert by_dom["registration_arch"].target_step == 4

    # 9. Single-site pipeline emits >3 missing teeth warning (R-14 §4) & centerline canal caveat.
    teeth_all, curve = _make_horseshoe_teeth_and_curve("lower")
    # Remove 43, 44, 45, 46 so a bounded 4-tooth span (> 3 consecutive missing teeth) is guaranteed.
    teeth_4 = {k: v for k, v in teeth_all.items() if k not in (43, 44, 45, 46)}
    site_pt = np.asarray(teeth_all[45]["centroid_lps_mm"], dtype=np.float64)
    t_hat, b_hat, o_hat = _site_frame_from_curve(curve, site_pt, "lower")
    geom = _make_local_site_volume_and_geometry(
        site_center_lps=site_pt,
        t_hat=t_hat,
        b_hat=b_hat,
        o_hat=o_hat,
    )
    pipe_res = run_single_site_ai_workflow(
        present_teeth=teeth_4,
        arch="lower",
        target_fdi=45,
        arch_curve_lps_mm=curve,
        hu_volume=geom["hu_volume"],
        affine_lps=geom["affine_lps"],
        bone_mask=geom["bone_mask"],
        canal_polylines_lps=[geom["canal_poly"]],
        adjacent_roots_lps=geom["adjacent_roots"],
        case_label="bsr_parity_4",
    )
    assert any("R-14 §4" in w for w in pipe_res.warnings_vi)
    assert any("canal_radius_mm=0.0" in w for w in pipe_res.warnings_vi)
    assert pipe_res.copilot_brief.redaction_count == 0
    _assert_clean_json_and_governance(pipe_res.to_dict())


# ---------------------------------------------------------------------------
# 7. Connected Slicer Shell Wiring Tests (Codex P1-1 Closure)
# ---------------------------------------------------------------------------


def _make_shell_fake_qt_and_ctk():
    """Minimal duck-typed PythonQt/CTK test double with Q_PROPERTY parity."""
    from types import SimpleNamespace as NS

    class _Sig:
        def __init__(self) -> None:
            self._cbs: List[object] = []

        def connect(self, fn) -> None:
            self._cbs.append(fn)

        def disconnect(self, fn) -> None:
            if fn in self._cbs:
                self._cbs.remove(fn)

        def emit(self, *args) -> None:
            for fn in list(self._cbs):
                fn(*args)

    class _W:
        def __init__(self, *args, **kwargs) -> None:
            self.text = str(args[0]) if args and isinstance(args[0], str) else ""
            self.objectName = ""
            self.toolTip = ""
            self.styleSheet = ""
            self.wordWrap = False
            self.visible = True
            self.enabled = True
            self.collapsed = False
            self.clicked = _Sig()
            self.toggled = _Sig()
            self.currentIndexChanged = _Sig()
            self.valueChanged = _Sig()
            self.timeout = _Sig()
            self._lay = None
            self._checked = False
            self._val = 0
            self._lo = 0
            self._hi = 0
            self._items: List[Tuple[str, object]] = []
            self._idx = -1
            self._blocked = False
            self._widget = None
            self.parent = None
            self.deleted = False

        def setObjectName(self, n: str) -> None:
            self.objectName = str(n)

        def setStyleSheet(self, s: str) -> None:
            self.styleSheet = str(s)

        def setText(self, s: str) -> None:
            self.text = str(s)

        def setToolTip(self, s: str) -> None:
            self.toolTip = str(s)

        def setWordWrap(self, flag: bool) -> None:
            self.wordWrap = bool(flag)

        def setVisible(self, flag: bool) -> None:
            self.visible = bool(flag)

        def setEnabled(self, flag: bool) -> None:
            self.enabled = bool(flag)

        def setMinimumWidth(self, _w: int) -> None:
            pass

        def setMinimumHeight(self, _h: int) -> None:
            pass

        def setMaximumHeight(self, _h: int) -> None:
            pass

        def setMaximumWidth(self, _w: int) -> None:
            pass

        def setSizePolicy(self, *_a) -> None:
            pass

        def setSizeAdjustPolicy(self, *_a) -> None:
            pass

        def setAlignment(self, *_a) -> None:
            pass

        def setCheckable(self, _f: bool) -> None:
            pass

        def setReadOnly(self, _f: bool) -> None:
            pass

        def setPlainText(self, s: str) -> None:
            self.text = str(s)

        def setWidgetResizable(self, _f: bool) -> None:
            pass

        def setWidget(self, w) -> None:
            self._widget = w

        def setParent(self, p) -> None:
            self.parent = p

        def deleteLater(self) -> None:
            self.deleted = True

        def blockSignals(self, flag: bool) -> None:
            self._blocked = bool(flag)

        def layout(self):
            return self._lay

        def isChecked(self) -> bool:
            return self._checked

        @property
        def checked(self) -> bool:
            return self._checked

        def setChecked(self, flag: bool) -> None:
            nf = bool(flag)
            if nf != self._checked:
                self._checked = nf
                if not self._blocked:
                    self.toggled.emit(nf)

        def click(self) -> None:
            if self.enabled:
                self.clicked.emit(False)

        def clear(self) -> None:
            self._items.clear()
            self._idx = -1
            if not self._blocked:
                self.currentIndexChanged.emit(-1)

        def addItem(self, label: str, data=None) -> None:
            self._items.append((str(label), data))
            if self._idx == -1:
                self._idx = 0
                if not self._blocked:
                    self.currentIndexChanged.emit(0)

        def findData(self, val) -> int:
            for i, (_lbl, data) in enumerate(self._items):
                if data == val:
                    return i
            return -1

        def itemData(self, idx: int):
            if 0 <= idx < len(self._items):
                return self._items[idx][1]
            return None

        @property
        def count(self) -> int:
            return len(self._items)

        @property
        def currentIndex(self) -> int:
            return self._idx

        @property
        def currentData(self):
            return self.itemData(self._idx)

        @property
        def currentText(self) -> str:
            if 0 <= self._idx < len(self._items):
                return self._items[self._idx][0]
            return ""

        def setCurrentIndex(self, idx: int) -> None:
            if 0 <= idx < len(self._items):
                changed = idx != self._idx
                self._idx = idx
                if changed and not self._blocked:
                    self.currentIndexChanged.emit(idx)

        def setRange(self, lo: int, hi: int) -> None:
            self._lo = int(lo)
            self._hi = int(hi)
            self._val = max(self._lo, min(self._hi, self._val))

        def setSingleStep(self, _s: int) -> None:
            pass

        def setPageStep(self, _s: int) -> None:
            pass

        def setValue(self, val: int) -> None:
            clamped = max(self._lo, min(self._hi, int(val)))
            if clamped != self._val:
                self._val = clamped
                if not self._blocked:
                    self.valueChanged.emit(clamped)

        @property
        def value(self) -> int:
            return self._val

        def setSingleShot(self, _f: bool) -> None:
            pass

        def isActive(self) -> bool:
            return False

        def start(self, _ms: int = 0) -> None:
            pass

        def stop(self) -> None:
            pass

    class _TabWidget(_W):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._tabs: List[Tuple[_W, str]] = []
            self._tab_tooltips: dict[int, str] = {}
            self._cur = -1
            self.currentChanged = _Sig()

        def addTab(self, widget, label: str) -> int:
            self._tabs.append((widget, str(label)))
            idx = len(self._tabs) - 1
            if self._cur == -1:
                self._cur = 0
            return idx

        def tabText(self, idx: int) -> str:
            return self._tabs[idx][1]

        def setTabToolTip(self, idx: int, tip: str) -> None:
            self._tab_tooltips[idx] = str(tip)

        def tabToolTip(self, idx: int) -> str:
            return self._tab_tooltips.get(idx, "")

        def widget(self, idx: int):
            return self._tabs[idx][0]

        @property
        def count(self) -> int:
            return len(self._tabs)

        @property
        def currentIndex(self) -> int:
            return self._cur

        def setCurrentIndex(self, idx: int) -> None:
            if 0 <= idx < len(self._tabs) and idx != self._cur:
                self._cur = idx
                self.currentChanged.emit(idx)

    class _StackedWidget(_W):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._pages: List[_W] = []
            self._cur = 0

        def addWidget(self, w) -> int:
            self._pages.append(w)
            return len(self._pages) - 1

        def widget(self, idx: int):
            return self._pages[idx]

        def setCurrentIndex(self, idx: int) -> None:
            if 0 <= idx < len(self._pages):
                self._cur = idx

    class _LayItem:
        def __init__(self, w) -> None:
            self._w = w

        def widget(self):
            return self._w

    class _Lay:
        def __init__(self, parent=None) -> None:
            self.items: List[object] = []
            if parent is not None:
                parent._lay = self

        def setContentsMargins(self, *_a) -> None:
            pass

        def setSpacing(self, *_a) -> None:
            pass

        def addWidget(self, w, *_a) -> None:
            self.items.append(_LayItem(w))

        def addLayout(self, lay, *_a) -> None:
            self.items.append(lay)

        def addStretch(self, *_a) -> None:
            pass

        def removeWidget(self, w) -> None:
            self.items = [it for it in self.items if getattr(it, "_w", None) is not w]

        def takeAt(self, idx: int):
            if 0 <= idx < len(self.items):
                return self.items.pop(idx)
            return None

    fake_qt = NS(
        QWidget=_W,
        QFrame=_W,
        QLabel=_W,
        QPushButton=_W,
        QCheckBox=_W,
        QComboBox=_W,
        QSlider=_W,
        QScrollArea=_W,
        QPlainTextEdit=_W,
        QTabWidget=_TabWidget,
        QStackedWidget=_StackedWidget,
        QTimer=_W,
        QVBoxLayout=_Lay,
        QHBoxLayout=_Lay,
        QGridLayout=_Lay,
        QSizePolicy=NS(Ignored=0, Preferred=1, Fixed=2),
        Qt=NS(Horizontal=1, AlignTop=1, AlignLeft=2),
    )
    fake_ctk = NS(ctkCollapsibleButton=_W)
    return fake_qt, fake_ctk


def test_ui_package_exports_ai_studio_panel(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    ext_dir = str(REPO_ROOT / "slicer" / "ImplantVN")
    if ext_dir not in sys.path:
        monkeypatch.syspath_prepend(ext_dir)

    import ImplantVNLib.ui as ui_pkg
    from ImplantVNLib.ui.ai_studio_panel import AIStudioPanel

    assert "AIStudioPanel" in ui_pkg.__all__
    assert "ImplantVNShellView" in ui_pkg.__all__
    assert ui_pkg.AIStudioPanel is AIStudioPanel


def test_main_shell_wires_ai_studio_panel_tab_indices_and_guarded_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy
    import sys
    from types import SimpleNamespace as NS

    ext_dir = str(REPO_ROOT / "slicer" / "ImplantVN")
    if ext_dir not in sys.path:
        monkeypatch.syspath_prepend(ext_dir)

    import ImplantVNLib.ui.case_qc_dashboard as qc_mod
    import ImplantVNLib.ui.chairside_panel as chair_mod
    import ImplantVNLib.ui.canal_panel as canal_mod
    import ImplantVNLib.ui.guide_export_panel as guide_mod
    import ImplantVNLib.ui.main_shell as ms
    import ImplantVNLib.ui.prosthetic_panel as pro_mod
    import ImplantVNLib.ui.real_seed_panel as seed_mod
    import ImplantVNLib.ui.reg_panel as reg_mod
    import ImplantVNLib.ui.reslice_measure_panel as reslice_mod
    import ImplantVNLib.ui.session_adapter as sad_mod
    import ImplantVNLib.ui.session_panel as span_mod
    import ImplantVNLib.ui.sinus_panel as sinus_mod
    from ImplantVNLib.logic.implant_edit import EditPose
    from ImplantVNLib.logic.real_sample import REAL_BANNER_VI, REAL_DATA_KIND, RealSampleBundle
    from ImplantVNLib.logic.shell_logic import ShellSession
    from ImplantVNLib.ui import AIStudioPanel

    fake_qt, fake_ctk = _make_shell_fake_qt_and_ctk()
    monkeypatch.setattr(ms, "qt", fake_qt)
    monkeypatch.setattr(ms, "ctk", fake_ctk)
    monkeypatch.setattr(ms, "_HAS_QT", True)

    # Stub unrelated sibling panels so real ImplantVNShellView._build_ui() & real AIStudioPanel execute.
    class _StubPanel:
        def __init__(self, *_a, **_kw) -> None:
            self.widget = fake_qt.QWidget()
            self.advanced = fake_qt.QCheckBox()
            self.on_change = None
            self._buttons = {"save": fake_qt.QPushButton()}
            self.panel = self

        def refresh(self, *_a, **_kw) -> None:
            pass

        def apply_state(self, *_a, **_kw) -> None:
            pass

        def bind_case(self, *_a, **_kw) -> None:
            pass

        def unbind(self, *_a, **_kw) -> None:
            pass

        def clear_scene(self, *_a, **_kw) -> None:
            pass

        def dispose(self, *_a, **_kw) -> None:
            pass

        def cancel(self, *_a, **_kw) -> None:
            pass

        def show_message(self, *_a, **_kw) -> None:
            pass

        def technical_step(self, *_a, **_kw) -> None:
            pass

    monkeypatch.setattr(ms, "ImplantEditPanel", _StubPanel)
    monkeypatch.setattr(ms, "GuideWindowPanel", _StubPanel)
    monkeypatch.setattr(ms, "IOSClosePanel", _StubPanel)
    monkeypatch.setattr(qc_mod, "StudioCaseQcDashboard", _StubPanel)
    monkeypatch.setattr(qc_mod, "collect_live_case_qc_inputs", lambda _s: {})
    monkeypatch.setattr(qc_mod, "build_case_qc_dashboard_state", lambda _s, **_kw: None)
    monkeypatch.setattr(chair_mod, "ChairsidePanel", _StubPanel)
    monkeypatch.setattr(canal_mod, "attach_canal_panel", lambda *_a, **_kw: _StubPanel())
    monkeypatch.setattr(guide_mod, "attach_guide_export_panel", lambda *_a, **_kw: _StubPanel())
    monkeypatch.setattr(pro_mod, "ProstheticPanel", _StubPanel)
    monkeypatch.setattr(seed_mod, "RealSeedPanel", _StubPanel)
    monkeypatch.setattr(reg_mod, "attach_reg_panel", lambda *_a, **_kw: _StubPanel())
    monkeypatch.setattr(reslice_mod, "attach_reslice_measure_panel", lambda *_a, **_kw: _StubPanel())
    monkeypatch.setattr(sinus_mod, "register_sinus_step", lambda *_a, **_kw: _StubPanel())
    monkeypatch.setattr(sad_mod, "ShellSessionAdapter", _StubPanel)
    monkeypatch.setattr(span_mod, "attach_session_panel", lambda *_a, **_kw: _StubPanel())

    session = ShellSession(pathway="mandible", workflow_mode="demo")
    shell = ms.ImplantVNShellView(session)

    # 1. Existing tab indices 0 and 1 MUST be unchanged; AI Studio sits at tab 2.
    assert shell._tabs.count == 3
    assert shell._tabs.tabText(0) == "Quy trình"
    assert shell._tabs.tabText(1) == "Kiểm định"
    assert shell._tabs.tabToolTip(1) == "Kiểm định / Audit"
    assert shell._tabs.tabText(2) == "AI Đề xuất (Nháp)"
    shell._tabs.setCurrentIndex(1)
    assert shell._tabs.currentIndex == 1
    shell._tabs.setCurrentIndex(2)
    assert shell._tabs.currentIndex == 2
    shell._tabs.setCurrentIndex(0)
    assert shell._tabs.currentIndex == 0
    assert isinstance(shell.ai_studio_panel, AIStudioPanel)
    assert shell.ai_studio_panel.preview_only is True  # locked when no case loaded

    # 2. Load synthetic mandibular real-like bundle with teeth, bone, canal & IOS cloud.
    teeth_full, curve = _make_horseshoe_teeth_and_curve("lower", z_mm=0.0)
    site_pt = np.asarray(teeth_full[46]["centroid_lps_mm"], dtype=np.float64)
    t_hat, b_hat, o_hat = _site_frame_from_curve(curve, site_pt, "lower")
    geom = _make_local_site_volume_and_geometry(
        site_center_lps=site_pt,
        t_hat=t_hat,
        b_hat=b_hat,
        o_hat=o_hat,
        ridge_half_md_mm=14.0,
        ridge_half_bl_mm=5.5,
        ridge_height_mm=18.0,
        canal_depth_below_crest_mm=15.0,
        trab_hu=950.0,
    )
    aff = geom["affine_lps"]
    inv_aff = np.linalg.inv(aff)
    nk, nj, ni = geom["bone_mask"].shape
    canal_mask = np.zeros((nk, nj, ni), dtype=bool)
    for p in geom["canal_poly"]:
        ijk = np.rint((inv_aff @ np.r_[p, 1.0])[:3]).astype(int)
        for dk in (-1, 0, 1):
            for dj in (-1, 0, 1):
                kk, jj, ii = ijk[2] + dk, ijk[1] + dj, ijk[0]
                if 0 <= kk < nk and 0 <= jj < nj and 0 <= ii < ni:
                    canal_mask[kk, jj, ii] = True

    teeth_mask = np.zeros((nk, nj, ni), dtype=bool)
    for sgn in (-1.0, 1.0):
        c_pt = site_pt + (sgn * 7.0) * t_hat
        ijk = np.rint((inv_aff @ np.r_[c_pt, 1.0])[:3]).astype(int)
        for dk in range(-2, 3):
            for dj in range(-2, 3):
                for di in range(-2, 3):
                    kk, jj, ii = ijk[2] + dk, ijk[1] + dj, ijk[0] + di
                    if 0 <= kk < nk and 0 <= jj < nj and 0 <= ii < ni:
                        teeth_mask[kk, jj, ii] = True

    ios_pts = _make_asymmetric_teeth_cloud(seed=3)
    bundle = RealSampleBundle(
        case_key="real_lower",
        case_id="SYNTH-REAL-LOWER-CHECK",
        pathway="mandible",
        data_kind=REAL_DATA_KIND,
        disclaimer_vi=REAL_BANNER_VI,
        volume_data=geom["hu_volume"].astype(np.int16),
        volume_affine_lps=aff,
        meshes=[NS(name="Mandibular_Jaw_Scan", vertices_lps=ios_pts, faces=np.zeros((0, 3), dtype=np.int64))],
        meta={
            "dims_kji": [nk, nj, ni],
            "spacing_mm": [0.5, 0.5, 0.5],
            "source_kind": "SYNTHETIC_PHANTOM",
            "gray_min": float(geom["hu_volume"].min()),
            "gray_max": float(geom["hu_volume"].max()),
            "intensity_unit": "unknown",
            "meshes": [],
        },
        locks={},
        site_fdi=46,
        is_real=True,
        masks={
            "mandible": geom["bone_mask"],
            "lower_teeth": teeth_mask,
            "mandibular_canal": canal_mask,
        },
        fdi_suggestion={
            "ok": True,
            "suggested_fdi": 46,
            "arch_frame_lps": {
                "origin": site_pt.tolist(),
                "left": t_hat.tolist(),
                "anterior": b_hat.tolist(),
                "superior": o_hat.tolist(),
            },
        },
    )
    session.load_real_bundle(bundle)
    shell.refresh()

    panel = shell.ai_studio_panel
    assert panel.preview_only is False
    assert panel.patient_consultation is False

    graph_before = deepcopy(vars(session.gate.graph))
    log_before = deepcopy(session.gate.graph.log)

    # 3. Execute connected read-only AI Studio callbacks through the shell panel UI.
    panel.reg_run_btn.click()
    assert panel.last_registration_proposal is not None

    panel.site_detect_btn.click()
    assert len(panel.detected_sites) == 1
    assert panel.detected_sites[0].missing_fdi == (46,)
    assert panel.detected_sites[0].draft_ai is True
    assert panel.detected_sites[0].clinician_approval_required is True

    panel.bone_profile_btn.click()
    assert panel.last_bone_profile is not None
    assert panel.last_bone_profile.hu_calibrated is False
    assert panel.last_bone_profile.misch_class == NON_CALIBRATED_MISCH_CLASS
    assert "Chưa hiệu chuẩn HU CBCT" in panel.misch_label.text

    panel.waxup_run_btn.click()
    assert panel.last_waxup_proposal is not None
    assert panel.last_waxup_proposal.signed_volume_mm3 > 0.0

    panel.propose_run_btn.click()
    assert len(panel.draft_proposals) >= 1
    top = panel.draft_proposals[0]
    assert top.draft_ai is True
    assert top.clinician_approval_required is True
    assert top.approval_implied is False
    assert top.status == "SAFE_ESTIMATED"

    # 4. Guarded apply: blocked without explicit clinician confirmation checkbox.
    assert panel.apply_btn.enabled is False
    assert panel.apply_proposal() is False
    assert session.draft_implant_pose is None

    # 5. Explicit confirmation enables apply -> updates ONLY session.draft_implant_pose.
    assert panel.set_confirmation_checked(True) is True
    assert panel.apply_btn.enabled is True
    panel.apply_btn.click()
    assert panel.apply_count == 1
    assert isinstance(session.draft_implant_pose, EditPose)
    assert session.draft_implant_pose.diameter_mm == pytest.approx(top.payload.plan.diameter_mm)
    assert session.draft_implant_pose.length_mm == pytest.approx(top.payload.plan.length_mm)
    assert session.real_seed is None
    assert session.real_decision_pose is None
    # ReviewGraph MUST remain completely untouched (zero auto-approval!).
    assert vars(session.gate.graph) == graph_before
    assert session.gate.graph.log == log_before

    # 6. Audit mode / intake block / patient consultation MUST lock apply fail-closed.
    session.gate.set_intake_blocked(["QC"])
    shell.refresh()
    assert panel.preview_only is True
    assert panel.apply_btn.enabled is False
    with pytest.raises(ValueError):
        shell._apply_ai_studio_proposal(top)
    session.gate.clear_intake_blocked()

    session.set_workflow_mode("audit")
    shell.refresh()
    assert panel.preview_only is True
    assert session.draft_implant_pose is None

    # 7. Closing case clears stale proposals; dispose_panels disposes AIStudioPanel cleanly.
    session.set_workflow_mode("demo")
    shell.refresh()
    panel.propose_run_btn.click()
    assert len(panel.draft_proposals) >= 1
    shell.scene_closing()
    assert panel.draft_proposals == ()
    assert panel.selected_proposal is None
    assert panel.last_bone_profile is None
    assert panel.last_registration_proposal is None
    shell.dispose_panels()
    assert panel.is_disposed is True
