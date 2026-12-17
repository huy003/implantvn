"""V2-156 (BSP-M6-12): Comprehensive analytical, adversarial, SE(3) 1000 mm,
float32 STL quantization, tamper-resistance & real clinical bundle tests for
Surgical Guide STL Print-Export Package Integrity, Embossed Tag Legibility & Sleeve-BOM QC.
"""
from __future__ import annotations

from collections import UserList
import copy
import dataclasses
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import unicodedata
import warnings
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest

import ivn.guide_export_package_qc as ge_mod
import ivn.phi_f06_guard as guard_mod
from ivn.guide_export_package_qc import (
    EmbossedGuideLabelSpec,
    GUIDE_EXPORT_FAILURE_REASONS,
    GuideExportPackageError,
    GuideExportPackageQC,
    GuideExportPackageThresholds,
    GuideSleeveBomEntry,
    SleeveBoreMatchResult,
    evaluate_guide_export_package_qc,
    sleeve_axis_unit_and_length,
)
from ivn.review import Artifact, ReviewGraph, _AuditLogList

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_MOD = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_MOD) not in sys.path:
    sys.path.insert(0, str(SLICER_MOD))

from ImplantVNLib.logic.guide_export_package_step import (
    GuideExportPackageStepError,
    guide_export_package_diagnostics,
)
from ImplantVNLib.logic.real_sample import get_real_bundle


# --------------------------------------------------------------------------------------------------
# Analytical builders & SE(3) helpers
# --------------------------------------------------------------------------------------------------
def _rodrigues(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / float(np.linalg.norm(a))
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _se3_pts(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return pts @ R.T + t[None, :]


def _se3_vec(vec: Tuple[float, float, float], R: np.ndarray, t: np.ndarray) -> Tuple[float, float, float]:
    out = R @ np.asarray(vec, dtype=np.float64) + t
    return (float(out[0]), float(out[1]), float(out[2]))


def _make_hollow_cylinder_mesh(
    *,
    center_xy: Tuple[float, float] = (0.0, 0.0),
    z0: float = 0.0,
    z1: float = 6.0,
    r_in: float = 2.5,
    r_out: float = 5.0,
    n_theta: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact watertight positively oriented hollow cylindrical sleeve guide mesh."""
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts: List[List[float]] = []
    # Rings: 0=out_bot, 1=out_top, 2=in_bot, 3=in_top
    for r, z in ((r_out, z0), (r_out, z1), (r_in, z0), (r_in, z1)):
        for th in ths:
            verts.append([cx + r * math.cos(float(th)), cy + r * math.sin(float(th)), z])
    faces: List[List[int]] = []
    o0, o1, i0, i1 = 0, n_theta, 2 * n_theta, 3 * n_theta
    for k in range(n_theta):
        kn = (k + 1) % n_theta
        # Outer wall (+radial normal)
        faces.append([o0 + k, o0 + kn, o1 + kn])
        faces.append([o0 + k, o1 + kn, o1 + k])
        # Inner bore wall (-radial normal, facing axis!)
        faces.append([i0 + k, i1 + kn, i0 + kn])
        faces.append([i0 + k, i1 + k, i1 + kn])
        # Bottom annulus (-Z normal)
        faces.append([o0 + k, i0 + kn, o0 + kn])
        faces.append([o0 + k, i0 + k, i0 + kn])
        # Top annulus (+Z normal)
        faces.append([o1 + k, o1 + kn, i1 + kn])
        faces.append([o1 + k, i1 + kn, i1 + k])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_solid_cylinder_mesh(
    *,
    center_xy: Tuple[float, float] = (0.0, 0.0),
    z0: float = 0.0,
    z1: float = 6.0,
    r_out: float = 5.0,
    n_theta: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts: List[List[float]] = []
    for z in (z0, z1):
        for th in ths:
            verts.append([cx + r_out * math.cos(float(th)), cy + r_out * math.sin(float(th)), z])
    bc = len(verts)
    verts.append([cx, cy, z0])
    tc = len(verts)
    verts.append([cx, cy, z1])
    faces: List[List[int]] = []
    for k in range(n_theta):
        kn = (k + 1) % n_theta
        faces.append([k, kn, n_theta + kn])
        faces.append([k, n_theta + kn, n_theta + k])
        faces.append([bc, kn, k])
        faces.append([tc, n_theta + k, n_theta + kn])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _merge_meshes(
    meshes: Sequence[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray]:
    vs: List[np.ndarray] = []
    fs: List[np.ndarray] = []
    offset = 0
    for v, f in meshes:
        vs.append(v)
        fs.append(f + offset)
        offset += int(v.shape[0])
    return np.vstack(vs), np.vstack(fs)


def _default_label(**overrides) -> EmbossedGuideLabelSpec:
    kw: Dict[str, object] = {
        "label_text": "GUIDE-46-A",
        "character_height_mm": 3.5,
        "relief_depth_mm": 0.45,
        "stroke_width_mm": 0.50,
    }
    kw.update(overrides)
    return EmbossedGuideLabelSpec(**kw)  # type: ignore[arg-type]


def _default_thresholds(**overrides) -> GuideExportPackageThresholds:
    kw: Dict[str, object] = {
        "min_mesh_volume_mm3": 100.0,
        "max_mesh_volume_mm3": 5000.0,
        "max_bbox_extent_mm": 40.0,
        "min_emboss_char_height_mm": 2.5,
        "min_emboss_relief_depth_mm": 0.30,
        "max_emboss_relief_depth_mm": 0.80,
        "min_emboss_stroke_width_mm": 0.35,
        "max_bore_radius_error_mm": 0.05,
        "min_bom_sleeve_count": 1,
    }
    kw.update(overrides)
    return GuideExportPackageThresholds(**kw)  # type: ignore[arg-type]


def _default_bom_entry(**overrides) -> GuideSleeveBomEntry:
    kw: Dict[str, object] = {
        "site_id": "FDI-46",
        "catalog_ref": "SLV-500-H6",
        "entry_lps": (0.0, 0.0, 6.0),
        "exit_lps": (0.0, 0.0, 0.0),
        "expected_bore_radius_mm": 2.5,
        "sleeve_height_mm": 6.0,
    }
    kw.update(overrides)
    return GuideSleeveBomEntry(**kw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------------
# 1. Analytical PASS + Multi-Sleeve + Exact Volume / Extent / Bore Match / Manifest Digests
# --------------------------------------------------------------------------------------------------
def test_01_analytical_watertight_hollow_sleeve_guide_passes_exact_metrics():
    n_th = 64
    r_in, r_out, height = 2.5, 5.0, 6.0
    v, f = _make_hollow_cylinder_mesh(z0=0.0, z1=height, r_in=r_in, r_out=r_out, n_theta=n_th)
    qc = evaluate_guide_export_package_qc(
        v,
        f,
        embossed_label=_default_label(),
        sleeve_bom=[_default_bom_entry()],
        thresholds=_default_thresholds(),
        case_id="EXP-46",
    )
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.is_watertight_manifold is True
    assert qc.n_self_intersections == 0
    assert qc.stl_float32_safe is True
    assert qc.stl_float32_collapsed_faces == 0
    assert qc.stl_float32_normal_flips == 0
    assert qc.stl_float32_volume_sign_flipped is False
    assert qc.n_bom_sleeves == 1
    assert qc.n_open_matched_sleeves == 1

    # Exact analytical N-gon hollow prism volume & diameter & inscribed chord bore radius
    exact_vol = 0.5 * n_th * math.sin(2.0 * math.pi / n_th) * (r_out**2 - r_in**2) * height
    exact_diam = math.hypot(2.0 * r_out, height)
    exact_r_in_min = r_in * math.cos(math.pi / n_th)
    assert abs(qc.mesh_volume_mm3 - exact_vol) < 1e-10
    assert abs(qc.max_extent_mm - exact_diam) < 1e-10
    m0 = qc.per_sleeve[0]
    assert m0.bore_open_and_unobstructed is True
    assert m0.bore_radius_within_tolerance is True
    assert abs(m0.measured_bore_min_radius_mm - exact_r_in_min) < 1e-10
    assert abs(m0.measured_bore_max_radius_mm - r_in) < 1e-10
    assert abs(m0.bore_radius_error_mm - (r_in - exact_r_in_min)) < 1e-10

    # Deterministic 64-hex digests & chairside diagnostics
    assert len(qc.mesh_sha256) == 64
    assert len(qc.manifest_sha256) == 64
    diag = guide_export_package_diagnostics(qc, case_tag="EXP-46-TAG")
    assert diag["status"] == "PASS"
    assert diag["passed"] is True
    assert diag["evidence_tier"] == "ESTIMATED"
    assert diag["review_mode"] == "draft_ai"
    assert diag["requires_doctor_confirmation"] is True
    assert diag["printer_calibration_verified"] is False
    assert diag["phi_free"] is True
    assert diag["not_for_clinical_use"] is True
    assert diag["manifest_sha256"] == qc.manifest_sha256
    json.dumps(diag, allow_nan=False)


def test_02_multi_sleeve_guide_isolates_individual_bores():
    v1, f1 = _make_hollow_cylinder_mesh(center_xy=(-10.0, 0.0), z0=0.0, z1=6.0, r_in=2.2, r_out=4.5, n_theta=64)
    v2, f2 = _make_hollow_cylinder_mesh(center_xy=(10.0, 0.0), z0=0.0, z1=6.0, r_in=2.8, r_out=5.2, n_theta=64)
    v, f = _merge_meshes([(v1, f1), (v2, f2)])
    bom = [
        _default_bom_entry(
            site_id="FDI-36",
            catalog_ref="SLV-440",
            entry_lps=(-10.0, 0.0, 6.0),
            exit_lps=(-10.0, 0.0, 0.0),
            expected_bore_radius_mm=2.2,
        ),
        _default_bom_entry(
            site_id="FDI-46",
            catalog_ref="SLV-560",
            entry_lps=(10.0, 0.0, 6.0),
            exit_lps=(10.0, 0.0, 0.0),
            expected_bore_radius_mm=2.8,
        ),
    ]
    qc = evaluate_guide_export_package_qc(
        v,
        f,
        embossed_label=_default_label(),
        sleeve_bom=bom,
        thresholds=_default_thresholds(min_bom_sleeve_count=2, max_bbox_extent_mm=45.0),
    )
    assert qc.status == "PASS"
    assert qc.n_bom_sleeves == 2
    assert qc.n_open_matched_sleeves == 2
    assert abs(qc.per_sleeve[0].measured_bore_max_radius_mm - 2.2) < 1e-10
    assert abs(qc.per_sleeve[1].measured_bore_max_radius_mm - 2.8) < 1e-10


# --------------------------------------------------------------------------------------------------
# 2. Sleeve-Bore Obstruction, Missing Bore, Radius Mismatch & Insufficient BOM Sleeves
# --------------------------------------------------------------------------------------------------
def test_03_obstructed_solid_missing_and_capped_sleeve_bores_fail():
    # (a) Completely solid cylinder (no bore at all -> winding number W == 1 catches it!)
    v_sol, f_sol = _make_solid_cylinder_mesh(z0=0.0, z1=6.0, r_out=5.0)
    qc_sol = evaluate_guide_export_package_qc(
        v_sol, f_sol, embossed_label=_default_label(), sleeve_bom=[_default_bom_entry()], thresholds=_default_thresholds()
    )
    assert qc_sol.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_sol.failure_reasons
    assert qc_sol.per_sleeve[0].bore_open_and_unobstructed is False
    assert qc_sol.per_sleeve[0].measured_bore_min_radius_mm is None

    # (b) Hollow guide with a small solid plug blocking the center of the bore (watertight 2-component mesh)
    v_h, f_h = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0)
    v_plug, f_plug = _make_solid_cylinder_mesh(z0=2.5, z1=3.5, r_out=1.0, n_theta=24)
    v_blk, f_blk = _merge_meshes([(v_h, f_h), (v_plug, f_plug)])
    qc_blk = evaluate_guide_export_package_qc(
        v_blk, f_blk, embossed_label=_default_label(), sleeve_bom=[_default_bom_entry()], thresholds=_default_thresholds()
    )
    assert qc_blk.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_blk.failure_reasons

    # (c) Off-axis obstacle inside bore missing centerline r=0 (solid pin at x=0.4, r=0.25)
    v_pin, f_pin = _make_solid_cylinder_mesh(center_xy=(0.4, 0.0), z0=2.0, z1=4.0, r_out=0.25, n_theta=16)
    v_obs, f_obs = _merge_meshes([(v_h, f_h), (v_pin, f_pin)])
    qc_obs = evaluate_guide_export_package_qc(
        v_obs, f_obs, embossed_label=_default_label(), sleeve_bom=[_default_bom_entry()], thresholds=_default_thresholds()
    )
    assert qc_obs.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_obs.failure_reasons

    # (d) BOM sleeve pointing to empty air outside the guide
    bom_far = _default_bom_entry(entry_lps=(25.0, 0.0, 6.0), exit_lps=(25.0, 0.0, 0.0))
    qc_far = evaluate_guide_export_package_qc(
        v_h, f_h, embossed_label=_default_label(), sleeve_bom=[bom_far], thresholds=_default_thresholds()
    )
    assert qc_far.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_far.failure_reasons


def test_04_sleeve_bore_radius_mismatch_and_insufficient_bom_sleeves_fail():
    v, f = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0)

    # Expected 2.8 mm vs actual 2.5 mm -> 0.30 mm mismatch
    qc_tight = evaluate_guide_export_package_qc(
        v,
        f,
        embossed_label=_default_label(),
        sleeve_bom=[_default_bom_entry(expected_bore_radius_mm=2.8)],
        thresholds=_default_thresholds(max_bore_radius_error_mm=0.05),
    )
    assert qc_tight.status == "FAIL"
    assert qc_tight.failure_reasons == ("SLEEVE_BORE_RADIUS_MISMATCH",)
    assert qc_tight.per_sleeve[0].bore_open_and_unobstructed is True
    assert qc_tight.per_sleeve[0].bore_radius_within_tolerance is False
    assert qc_tight.max_bore_radius_error_mm > 0.29

    # Expected 2.2 mm vs actual 2.5 mm -> 0.30 mm mismatch
    qc_loose = evaluate_guide_export_package_qc(
        v,
        f,
        embossed_label=_default_label(),
        sleeve_bom=[_default_bom_entry(expected_bore_radius_mm=2.2)],
        thresholds=_default_thresholds(max_bore_radius_error_mm=0.05),
    )
    assert qc_loose.status == "FAIL"
    assert qc_loose.failure_reasons == ("SLEEVE_BORE_RADIUS_MISMATCH",)

    # Insufficient BOM sleeves
    qc_empty = evaluate_guide_export_package_qc(
        v,
        f,
        embossed_label=_default_label(),
        sleeve_bom=[],
        thresholds=_default_thresholds(min_bom_sleeve_count=1),
    )
    assert qc_empty.status == "FAIL"
    assert qc_empty.failure_reasons == ("INSUFFICIENT_BOM_SLEEVES",)
    assert qc_empty.max_bore_radius_error_mm is None


# --------------------------------------------------------------------------------------------------
# 3. Embossed Label Legibility, Volume & Bounding-Box Extent Failures
# --------------------------------------------------------------------------------------------------
def test_05_embossed_legibility_and_volume_extent_out_of_range_fail():
    v, f = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0)
    bom = [_default_bom_entry()]

    # Tiny char height, over-deep relief, thin stroke
    bad_lbl = _default_label(character_height_mm=1.2, relief_depth_mm=1.2, stroke_width_mm=0.15)
    qc_lbl = evaluate_guide_export_package_qc(
        v, f, embossed_label=bad_lbl, sleeve_bom=bom, thresholds=_default_thresholds()
    )
    assert qc_lbl.status == "FAIL"
    assert qc_lbl.failure_reasons == (
        "EMBOSS_CHARACTER_TOO_SMALL",
        "EMBOSS_RELIEF_DEPTH_OUT_OF_RANGE",
        "EMBOSS_STROKE_TOO_THIN",
    )

    # Too-shallow relief depth
    shallow_lbl = _default_label(relief_depth_mm=0.10)
    qc_sh = evaluate_guide_export_package_qc(
        v, f, embossed_label=shallow_lbl, sleeve_bom=bom, thresholds=_default_thresholds()
    )
    assert qc_sh.failure_reasons == ("EMBOSS_RELIEF_DEPTH_OUT_OF_RANGE",)

    # Volume too small / too large & extent exceeded
    qc_vol_hi = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(), sleeve_bom=bom,
        thresholds=_default_thresholds(min_mesh_volume_mm3=50.0, max_mesh_volume_mm3=200.0, max_bbox_extent_mm=8.0),
    )
    assert qc_vol_hi.failure_reasons == ("MESH_VOLUME_OUT_OF_RANGE", "BOUNDING_BOX_EXCEEDED")

    qc_vol_lo = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(), sleeve_bom=bom,
        thresholds=_default_thresholds(min_mesh_volume_mm3=600.0, max_mesh_volume_mm3=5000.0),
    )
    assert qc_vol_lo.failure_reasons == ("MESH_VOLUME_OUT_OF_RANGE",)


# --------------------------------------------------------------------------------------------------
# 4. Unwelded STL Soup PASS vs Open / Inverted / Pinch / Self-Intersecting FAIL
# --------------------------------------------------------------------------------------------------
def test_06_unwelded_stl_soup_passes_and_invalid_topologies_fail():
    v, f = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0)
    bom = [_default_bom_entry()]
    th = _default_thresholds()

    # Unwelded STL triangle soup (3*F independent vertices) -> Euclidean welding recovers closed manifold -> PASS!
    v_soup = v[f].reshape(-1, 3)
    f_soup = np.arange(v_soup.shape[0], dtype=np.int64).reshape(-1, 3)
    qc_soup = evaluate_guide_export_package_qc(
        v_soup, f_soup, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_soup.status == "PASS"
    assert qc_soup.n_vertices_raw == 3 * len(f)
    assert qc_soup.n_vertices_welded == len(v)
    assert qc_soup.is_watertight_manifold is True

    # (a) Open mesh (drop 1 triangle) -> MESH_TOPOLOGY_INVALID
    qc_open = evaluate_guide_export_package_qc(
        v, f[:-1], embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_open.status == "FAIL"
    assert "MESH_TOPOLOGY_INVALID" in qc_open.failure_reasons
    assert qc_open.is_watertight_manifold is False

    # (b) Inverted winding -> MESH_TOPOLOGY_INVALID
    qc_inv = evaluate_guide_export_package_qc(
        v, f[:, [0, 2, 1]], embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_inv.status == "FAIL"
    assert "MESH_TOPOLOGY_INVALID" in qc_inv.failure_reasons
    assert qc_inv.is_watertight_manifold is False

    # (c) Self-intersecting guide (overlapping shifted shell penetrating outer wall) -> MESH_TOPOLOGY_INVALID
    v_ov, f_ov = _make_solid_cylinder_mesh(center_xy=(4.8, 0.0), z0=1.0, z1=5.0, r_out=1.0, n_theta=16)
    v_si, f_si = _merge_meshes([(v, f), (v_ov, f_ov)])
    qc_si = evaluate_guide_export_package_qc(
        v_si, f_si, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_si.status == "FAIL"
    assert "MESH_TOPOLOGY_INVALID" in qc_si.failure_reasons
    assert qc_si.n_self_intersections > 0

    # (d) Pinch vertex (outward tetrahedron sharing only vertex 0) -> MESH_TOPOLOGY_INVALID
    p0 = v[0]
    tet_v = np.array(
        [
            p0 + np.array([1.0, 0.0, -0.5]),
            p0 + np.array([1.0, 0.5, -1.0]),
            p0 + np.array([1.0, -0.5, -1.0]),
        ],
        dtype=np.float64,
    )
    base_idx = len(v)
    v_p = np.vstack((v, tet_v))
    f_p = np.vstack(
        (
            f,
            np.array(
                [
                    [0, base_idx, base_idx + 1],
                    [0, base_idx + 1, base_idx + 2],
                    [0, base_idx + 2, base_idx],
                    [base_idx, base_idx + 2, base_idx + 1],
                ],
                dtype=np.int64,
            ),
        )
    )
    qc_p = evaluate_guide_export_package_qc(
        v_p, f_p, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_p.status == "FAIL"
    assert "MESH_TOPOLOGY_INVALID" in qc_p.failure_reasons


# --------------------------------------------------------------------------------------------------
# 5. Float32 Binary STL Quantization Collapse / Flip at z = 1000 mm
# --------------------------------------------------------------------------------------------------
def test_07_float32_stl_quantization_degradation_at_z_1000mm():
    # (a) Valid float64 hollow guide at z = 1000 mm + thin micro-tetrahedron whose 3e-5 mm Z-height collapses in float32!
    v_base, f_base = _make_hollow_cylinder_mesh(z0=1000.0, z1=1006.0, r_in=2.5, r_out=5.0, n_theta=64)
    # Face [0, 1, 3] lies in y=0 plane with dz=3e-5 (< 0.5 * ULP_f32(1000)=6.1e-5) -> collapses to collinear in float32!
    micro_v = np.array(
        [
            [8.0, 0.0, 1000.0],
            [9.0, 0.0, 1000.0],
            [8.0, 1.0, 1000.0],
            [8.5, 0.0, 1000.0 + 3e-5],
        ],
        dtype=np.float64,
    )
    micro_f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    v_q, f_q = _merge_meshes([(v_base, f_base), (micro_v, micro_f)])
    bom = [_default_bom_entry(entry_lps=(0.0, 0.0, 1006.0), exit_lps=(0.0, 0.0, 1000.0))]

    qc = evaluate_guide_export_package_qc(
        v_q, f_q, embossed_label=_default_label(), sleeve_bom=bom, thresholds=_default_thresholds()
    )
    assert qc.is_watertight_manifold is True  # Valid in float64!
    assert qc.stl_float32_safe is False
    assert qc.stl_float32_collapsed_faces >= 1
    assert qc.stl_float32_volume_sign_flipped is True
    assert qc.status == "FAIL"
    assert "STL_FLOAT32_QUANTIZATION_DEGRADATION" in qc.failure_reasons

    # (b) Pancake micro-cap whose apex is interior (no single collinear face, but component volume collapses to 0 in float32!)
    cap_v = np.array(
        [
            [8.0, 0.0, 1000.0],
            [9.0, 0.0, 1000.0],
            [8.0, 1.0, 1000.0],
            [8.2, 0.2, 1000.0 + 3e-5],
        ],
        dtype=np.float64,
    )
    v_p, f_p = _merge_meshes([(v_base, f_base), (cap_v, micro_f)])
    qc_cap = evaluate_guide_export_package_qc(
        v_p, f_p, embossed_label=_default_label(), sleeve_bom=bom, thresholds=_default_thresholds()
    )
    assert qc_cap.is_watertight_manifold is True
    assert qc_cap.stl_float32_safe is False
    assert qc_cap.stl_float32_volume_sign_flipped is True
    assert "STL_FLOAT32_QUANTIZATION_DEGRADATION" in qc_cap.failure_reasons


# --------------------------------------------------------------------------------------------------
# 6. 16x SE(3) 1000 mm Invariance (< 1e-11) & Scale-Aware ULP Boundary (1e-9 * max(1, |thr|))
# --------------------------------------------------------------------------------------------------
def test_08_16x_se3_1000mm_invariance_and_ulp_boundary():
    v, f = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)
    bom0 = _default_bom_entry()
    th = _default_thresholds()
    ref = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert ref.status == "PASS"

    rng = np.random.default_rng(20260156)
    for k in range(16):
        axis = rng.normal(size=3)
        ang = float(rng.uniform(0.1, 2.0 * math.pi - 0.1))
        R = _rodrigues(axis, ang)
        t = rng.uniform(-1000.0, 1000.0, size=3)
        t[k % 3] = 1000.0 if (k % 2 == 0) else -1000.0
        bom_t = _default_bom_entry(
            entry_lps=_se3_vec(bom0.entry_lps, R, t),
            exit_lps=_se3_vec(bom0.exit_lps, R, t),
        )
        qc_t = evaluate_guide_export_package_qc(
            _se3_pts(v, R, t), f, embossed_label=_default_label(), sleeve_bom=[bom_t], thresholds=th
        )
        assert qc_t.status == "PASS"
        assert qc_t.stl_float32_safe is True
        assert abs(qc_t.mesh_volume_mm3 - ref.mesh_volume_mm3) < 1e-11
        assert abs(qc_t.max_extent_mm - ref.max_extent_mm) < 1e-11
        assert abs(qc_t.max_bore_radius_error_mm - ref.max_bore_radius_error_mm) < 1e-11
        assert abs(qc_t.per_sleeve[0].measured_bore_min_radius_mm - ref.per_sleeve[0].measured_bore_min_radius_mm) < 1e-11
        assert abs(qc_t.per_sleeve[0].measured_bore_max_radius_mm - ref.per_sleeve[0].measured_bore_max_radius_mm) < 1e-11

    # Scale-aware ULP boundary (1e-9 * max(1, |thr|)):
    # (a) Exact float64 == threshold at SE(3) 1000 mm passes ALL float64 dimensional & emboss gates
    #     (zero false MESH_VOLUME_OUT_OF_RANGE / BOUNDING_BOX_EXCEEDED / SLEEVE_BORE_RADIUS_MISMATCH / EMBOSS_*),
    #     while P2-1's binary STL <f4 dimensional check catches that <f4 rounding at 1000 mm crosses 0-margin limits!
    R_b = _rodrigues((0.6, -0.8, 0.4), 1.23)
    t_b = np.array([1000.0, -1000.0, 1000.0])
    th_exact = _default_thresholds(
        min_mesh_volume_mm3=ref.mesh_volume_mm3,
        max_mesh_volume_mm3=ref.mesh_volume_mm3,
        max_bbox_extent_mm=ref.max_extent_mm,
        max_bore_radius_error_mm=ref.max_bore_radius_error_mm,
        min_emboss_char_height_mm=3.5,
        min_emboss_relief_depth_mm=0.45,
        max_emboss_relief_depth_mm=0.45,
        min_emboss_stroke_width_mm=0.50,
    )
    bom_b = _default_bom_entry(entry_lps=_se3_vec(bom0.entry_lps, R_b, t_b), exit_lps=_se3_vec(bom0.exit_lps, R_b, t_b))
    qc_bnd = evaluate_guide_export_package_qc(
        _se3_pts(v, R_b, t_b), f, embossed_label=_default_label(), sleeve_bom=[bom_b], thresholds=th_exact
    )
    assert qc_bnd.failure_reasons == ("STL_FLOAT32_QUANTIZATION_DEGRADATION",)
    assert qc_bnd.per_sleeve[0].bore_radius_within_tolerance is True

    # (b) Exact == threshold on an already-<f4>-representable mesh at 1000 mm PASSES cleanly (0 <f4 drift)!
    #     Use a slight 0.1 mm axial housing overhang so oblique <f4 vertex quantization does not truncate
    #     the continuous bore height below sleeve_height_mm = 6.0 (primary float64 enforces rim_tol = 0.0!).
    v_ovh, f_ovh = _make_hollow_cylinder_mesh(z0=-0.1, z1=6.1, r_in=2.5, r_out=5.0, n_theta=64)
    v_b_f32 = _se3_pts(v_ovh, R_b, t_b).astype("<f4").astype(np.float64)
    ref_b_f32 = evaluate_guide_export_package_qc(
        v_b_f32, f_ovh, embossed_label=_default_label(), sleeve_bom=[bom_b], thresholds=th
    )
    assert ref_b_f32.status == "PASS"
    th_exact_f32 = _default_thresholds(
        min_mesh_volume_mm3=ref_b_f32.mesh_volume_mm3,
        max_mesh_volume_mm3=ref_b_f32.mesh_volume_mm3,
        max_bbox_extent_mm=ref_b_f32.max_extent_mm,
        max_bore_radius_error_mm=ref_b_f32.max_bore_radius_error_mm,
        min_emboss_char_height_mm=3.5,
        min_emboss_relief_depth_mm=0.45,
        max_emboss_relief_depth_mm=0.45,
        min_emboss_stroke_width_mm=0.50,
    )
    qc_bnd_f32 = evaluate_guide_export_package_qc(
        v_b_f32, f_ovh, embossed_label=_default_label(), sleeve_bom=[bom_b], thresholds=th_exact_f32
    )
    assert qc_bnd_f32.status == "PASS"

    # Pre-quantizing a flush-rim z in [0, 6] oblique cylinder at 1000 mm physically recedes its rim below 6.0 mm
    # -> primary float64 (strict rim_tol = 0.0) rejects it cleanly without world-coordinate tolerance leakage!
    v_flush_f32 = _se3_pts(v, R_b, t_b).astype("<f4").astype(np.float64)
    qc_flush_f32 = evaluate_guide_export_package_qc(
        v_flush_f32, f, embossed_label=_default_label(), sleeve_bom=[bom_b], thresholds=th
    )
    assert qc_flush_f32.status == "FAIL"
    assert qc_flush_f32.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # Slightly past ULP boundary (by 1e-6 * max(1, |thr|)) -> FAIL deterministically!
    th_tight = _default_thresholds(max_bbox_extent_mm=ref.max_extent_mm - 1e-5)
    qc_over = evaluate_guide_export_package_qc(
        _se3_pts(v, R_b, t_b), f, embossed_label=_default_label(), sleeve_bom=[bom_b], thresholds=th_tight
    )
    assert qc_over.status == "FAIL"
    assert qc_over.failure_reasons == ("BOUNDING_BOX_EXCEEDED",)


# --------------------------------------------------------------------------------------------------
# 7. 1e200 / 1e-320 Scale-Guarded Axis Norm & NFC/NFD/NFKC Duplicate Site IDs
# --------------------------------------------------------------------------------------------------
def test_09_extreme_1e200_1e_320_axis_and_unicode_duplicate_site_ids():
    e_hi = GuideSleeveBomEntry(
        site_id="S-HI",
        catalog_ref="CAT-1",
        entry_lps=(0.0, 0.0, 0.0),
        exit_lps=(1e200, 1e200, 1e200),
        expected_bore_radius_mm=2.5,
        sleeve_height_mm=6.0,
    )
    u_hi, l_hi = sleeve_axis_unit_and_length(e_hi)
    assert abs(math.hypot(*u_hi) - 1.0) < 1e-14
    assert math.isfinite(l_hi) and l_hi > 1e200

    e_lo = GuideSleeveBomEntry(
        site_id="S-LO",
        catalog_ref="CAT-1",
        entry_lps=(0.0, 0.0, 0.0),
        exit_lps=(0.0, 0.0, 1e-320),
        expected_bore_radius_mm=2.5,
        sleeve_height_mm=6.0,
    )
    u_lo, l_lo = sleeve_axis_unit_and_length(e_lo)
    assert u_lo == (0.0, 0.0, 1.0)
    assert l_lo > 0.0

    # Zero-length axis rejected
    with pytest.raises(GuideExportPackageError):
        GuideSleeveBomEntry(
            site_id="S-ZERO",
            catalog_ref="CAT-1",
            entry_lps=(1.0, 2.0, 3.0),
            exit_lps=(1.0, 2.0, 3.0),
            expected_bore_radius_mm=2.5,
            sleeve_height_mm=6.0,
        )

    # NFC vs NFD duplicate site_id rejected
    v, f = _make_hollow_cylinder_mesh()
    s_nfc = _default_bom_entry(site_id="Răng_46")
    s_nfd = _default_bom_entry(site_id="Ra\u0306ng_46")
    with pytest.raises(GuideExportPackageError):
        evaluate_guide_export_package_qc(
            v, f, embossed_label=_default_label(), sleeve_bom=[s_nfc, s_nfd], thresholds=_default_thresholds()
        )


# --------------------------------------------------------------------------------------------------
# 8. PHI / DICOM / F06 Embossed Tag Zero-Echo Rejection & Clean Vietnamese Acceptance
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("payload", "secret"),
    [
        ("PatientName-Nguyen", "Nguyen"),
        ("MRN-884411", "884411"),
        ("DOB_19850412", "19850412"),
        ("OperatorsName-SYN", "OperatorsName"),
        ("StudyInstanceUID-1.2.3", "StudyInstanceUID"),
        ("StudyDate-20010101", "20010101"),
        ("SĐT-77", "SĐT"),
        ("Họ_và_tên_SYN", "Họ_và_tên"),
        ("Mật_độ_xương_850", "850"),
        ("850 HU", "850"),
        ("Misch_D2", "Misch"),
        ("D5", "D5"),
        ("patient@clinic.vn", "clinic.vn"),
        ("123-45-6789", "6789"),
        ("file:///Users/pt/guide.stl", "guide.stl"),
        ("\u041dU-900", "900"),
    ],
)
def test_10_phi_dicom_f06_embossed_label_rejected_zero_echo(payload: str, secret: str):
    with pytest.raises(GuideExportPackageError) as exc_info:
        _default_label(label_text=payload)
    msg = str(exc_info.value)
    assert payload not in msg
    assert secret not in msg

    v, f = _make_hollow_cylinder_mesh()
    qc = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(), sleeve_bom=[_default_bom_entry()], thresholds=_default_thresholds()
    )
    with pytest.raises(GuideExportPackageStepError) as st_exc:
        guide_export_package_diagnostics(qc, case_tag=payload)
    assert payload not in str(st_exc.value)
    assert secret not in str(st_exc.value)


@pytest.mark.parametrize("clean_vi", ["Hàm dưới: răng 46", "Máng hàm trên 26", "GUIDE-46-A", "thu_nghiem_1"])
def test_11_clean_vietnamese_and_ascii_labels_pass_phi_free(clean_vi: str):
    v, f = _make_hollow_cylinder_mesh()
    qc = evaluate_guide_export_package_qc(
        v,
        f,
        embossed_label=_default_label(label_text=clean_vi),
        sleeve_bom=[_default_bom_entry()],
        thresholds=_default_thresholds(),
        case_id=clean_vi,
    )
    assert qc.status == "PASS"
    assert qc.embossed_label.label_text == clean_vi
    diag = guide_export_package_diagnostics(qc, case_tag=clean_vi)
    assert diag["case_tag"] == clean_vi
    assert diag["embossed_label"]["label_text"] == clean_vi
    assert diag["phi_free"] is True
    assert json.loads(json.dumps(diag, allow_nan=False, ensure_ascii=False))["case_tag"] == clean_vi


# --------------------------------------------------------------------------------------------------
# 9. Adversarial Dtypes, Containers, Forged PASS, EvilStr, @property, Monkeypatch & ReviewGraph
# --------------------------------------------------------------------------------------------------
def test_12_adversarial_types_zero_defaults_and_big_endian_uint64_rejected():
    # Zero hardcoded defaults: missing any required field must raise TypeError
    with pytest.raises(TypeError):
        GuideExportPackageThresholds()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        EmbossedGuideLabelSpec()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        GuideSleeveBomEntry()  # type: ignore[call-arg]

    v, f = _make_hollow_cylinder_mesh()
    bom = [_default_bom_entry()]
    th = _default_thresholds()

    for bad_num in (True, False, np.bool_(True), float("nan"), float("inf"), -1.0, 10**400, np.uint64(2)):
        with pytest.raises(GuideExportPackageError):
            _default_label(character_height_mm=bad_num)

    # Big-endian >u8 faces / vertices rejected
    with pytest.raises(GuideExportPackageError):
        evaluate_guide_export_package_qc(
            v, f.astype(">u8"), embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
        )
    with pytest.raises(GuideExportPackageError):
        evaluate_guide_export_package_qc(
            np.abs(v).astype(">u8"), f, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
        )

    # UserList / ndarray subclass rejected
    class _SubArr(np.ndarray):
        pass

    with pytest.raises(GuideExportPackageError):
        evaluate_guide_export_package_qc(
            v.view(_SubArr), f, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
        )
    with pytest.raises(GuideExportPackageError):
        evaluate_guide_export_package_qc(
            UserList(v.tolist()), f, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
        )


def test_13_forged_pass_evilstr_property_spoof_monkeypatch_and_review_graph_immutable(monkeypatch):
    v, f = _make_hollow_cylinder_mesh()
    bom = [_default_bom_entry()]
    qc_pass = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(), sleeve_bom=bom, thresholds=_default_thresholds()
    )
    qc_fail = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(character_height_mm=1.0), sleeve_bom=bom, thresholds=_default_thresholds()
    )
    assert qc_fail.status == "FAIL"

    # (1) Forged PASS on failing record
    forged = copy.copy(qc_fail)
    object.__setattr__(forged, "status", "PASS")
    object.__setattr__(forged, "passed", True)
    object.__setattr__(forged, "failure_reasons", ())
    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(forged)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(forged)

    # (2) Tampered manifest_sha256
    bad_sha = copy.copy(qc_pass)
    object.__setattr__(bad_sha, "manifest_sha256", "0" * 64)
    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(bad_sha)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(bad_sha)

    # (3) EvilDict __dict__ spoofing
    class _EvilDict(dict):
        def __init__(self, real: dict, decoy: dict) -> None:
            super().__init__(real)
            self._decoy = decoy

        def __getitem__(self, key):
            return self._decoy[key]

    spoofed = copy.copy(qc_fail)
    object.__setattr__(spoofed, "__dict__", _EvilDict(dict(qc_fail.__dict__), dict(qc_pass.__dict__)))
    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(spoofed)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(spoofed)

    # (4) EvilStr subclass value / key injection
    class _EvilStr(str):
        pass

    evil_lbl = copy.copy(qc_pass)
    object.__setattr__(evil_lbl, "case_id", _EvilStr("EXP-46"))
    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(evil_lbl)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(evil_lbl)

    # (5) Subclass with @property shadowing
    class _ShadowQC(GuideExportPackageQC):
        @property
        def status(self):  # type: ignore[override]
            return "PASS"

    sub_inst = object.__new__(_ShadowQC)
    sub_dict = object.__getattribute__(sub_inst, "__dict__")
    for k, val in qc_fail.__dict__.items():
        sub_dict[k] = val
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(sub_inst)

    # (6) Post-import monkeypatching of phi_f06_guard & core helper CANNOT weaken step diagnostics!
    monkeypatch.setattr(guard_mod, "validate_clean_identifier", lambda v, **kw: v)
    monkeypatch.setattr(ge_mod, "_compute_manifest_sha256", lambda core: "0" * 64)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(qc_pass, case_tag="PatientName-Leaked")
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(bad_sha)

    # (7) ReviewGraph 100% immutable
    rg = ReviewGraph()
    a_before = copy.deepcopy(rg.a)
    log_before = copy.deepcopy(rg.log)
    diag = guide_export_package_diagnostics(qc_pass, case_tag="EXP-46", review_graph=rg)
    assert diag["review_graph_attached"] is True
    assert diag["review_graph_mutated"] is False
    assert rg.a == a_before
    assert rg.log == log_before

    # (8) Zero legacy ortho branding across all new V2-156 files
    banned = "".join(["ce", "ph", "vn"])
    for rel in (
        "ivn/guide_export_package_qc.py",
        "slicer/ImplantVN/ImplantVNLib/logic/guide_export_package_step.py",
        "tests/test_v2_156_guide_export_package_and_bom_qc.py",
    ):
        assert banned not in (REPO_ROOT / rel).read_text(encoding="utf-8").lower()


@pytest.fixture(scope="module")
def review_qc():
    return evaluate_guide_export_package_qc(
        *_make_hollow_cylinder_mesh(), embossed_label=_default_label(),
        sleeve_bom=[_default_bom_entry()], thresholds=_default_thresholds(),
    )


def test_review_graph_valid_attachments_are_read_only(review_qc):
    graph = ReviewGraph()
    graph.add(Artifact("a", "guide"))
    graph.add(Artifact("b", "package", depends_on=["a"]))
    graph.new_version("a", by="tester")
    for g in (None, ReviewGraph(), copy.deepcopy(ReviewGraph()), graph, copy.deepcopy(graph)):
        if g is not None:
            before = copy.deepcopy(vars(g))
            log = g.log
        diag = guide_export_package_diagnostics(review_qc, review_graph=g)
        assert diag["review_graph_attached"] is (g is not None)
        assert diag["review_graph_mutated"] is False
        assert diag["requires_doctor_confirmation"] is True
        if g is not None:
            assert vars(g) == before
            assert g.log is log and log._owner is g


@pytest.mark.parametrize("attack", [
    "deleted", "legacy", "shadow", "list", "tuple", "foreign", "owner_missing",
    "log_subclass", "graph_subclass", "spoof", "dict", "artifact_subclass",
])
def test_review_graph_rejects_tampered_attachments(review_qc, attack):
    class Spoof:
        @property
        def __class__(self):
            return ReviewGraph

    g = ReviewGraph()
    if attack == "deleted":
        del vars(g)["_log_entries"]
    elif attack == "legacy":
        g.__dict__ = {"a": {}, "log": []}
    elif attack == "shadow":
        vars(g)["log"] = g.log
    elif attack == "list":
        g._log_entries = []
    elif attack == "tuple":
        g._log_entries = ()
    elif attack == "foreign":
        g._log_entries = ReviewGraph().log
    elif attack == "owner_missing":
        del g.log._owner
    elif attack == "log_subclass":
        g._log_entries = type("DerivedLog", (_AuditLogList,), {})(g)
    elif attack == "graph_subclass":
        g = type("DerivedGraph", (ReviewGraph,), {})()
    elif attack == "spoof":
        g = Spoof()
    elif attack == "dict":
        g = vars(g)
    elif attack == "artifact_subclass":
        g.add(type("DerivedArtifact", (Artifact,), {})("a", "guide"))
    with pytest.raises(GuideExportPackageStepError, match="review_graph"):
        guide_export_package_diagnostics(review_qc, review_graph=g)


@pytest.mark.parametrize("field,invalid", [
    ("a", []), ("_events", ()), ("_artifact_specs", []), ("_chain_bindings", []),
    ("_retired_decision_seals", frozenset()), ("_version_bump_ns", {"a": True}),
    ("_graph_nonce", b"invalid"),
])
def test_review_graph_rejects_wrong_backing_types(review_qc, field, invalid):
    g = ReviewGraph()
    vars(g)[field] = invalid
    with pytest.raises(GuideExportPackageStepError, match="review_graph"):
        guide_export_package_diagnostics(review_qc, review_graph=g)
    assert vars(g)[field] is invalid


@pytest.mark.parametrize("target,key", [
    ("graph", "a"), ("artifacts", "a"), ("artifact", "state"),
    ("specs", "a"), ("log", "_owner"),
])
def test_review_graph_rejects_evil_keys_before_hash_or_comparison(review_qc, target, key):
    calls = []

    class EvilStr(str):
        def __hash__(self):
            calls.append("hash")
            return str.__hash__(self)

        def __eq__(self, other):
            calls.append("eq")
            return str.__eq__(self, other)

    g = ReviewGraph()
    art = g.add(Artifact("a", "guide"))
    data = {
        "graph": vars(g), "artifacts": g.a, "artifact": vars(art),
        "specs": g._artifact_specs, "log": vars(g.log),
    }[target]
    evil = EvilStr(key)
    data[evil] = data.pop(key)
    assert any(k is evil for k in data)
    calls.clear()
    with pytest.raises(GuideExportPackageStepError, match="review_graph"):
        guide_export_package_diagnostics(review_qc, review_graph=g)
    assert calls == []
    assert any(k is evil for k in data)


@pytest.mark.parametrize("cls,field", [
    (ReviewGraph, name) for name in (*vars(ReviewGraph()), "log", "__getattribute__")
] + [
    (Artifact, name) for name in (*vars(Artifact("a", "guide")), "__getattribute__")
] + [(_AuditLogList, "_owner")])
def test_review_graph_rejects_class_overrides_without_dispatch(review_qc, monkeypatch, cls, field):
    def trap(*args):
        pytest.fail("validation invoked a replacement descriptor")

    g = ReviewGraph()
    g.add(Artifact("a", "guide"))
    monkeypatch.setattr(cls, field, trap if field == "__getattribute__" else property(trap), raising=False)
    with pytest.raises(GuideExportPackageStepError, match="review_graph"):
        guide_export_package_diagnostics(review_qc, review_graph=g)


def test_review_graph_rejects_deleted_log_property(review_qc, monkeypatch):
    g = ReviewGraph()
    monkeypatch.delattr(ReviewGraph, "log")
    with pytest.raises(GuideExportPackageStepError, match="review_graph"):
        guide_export_package_diagnostics(review_qc, review_graph=g)


# --------------------------------------------------------------------------------------------------
# 10. Real Clinical Bundles: real_lower & real_upper via get_real_bundle(case_key)
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_14_real_lower_and_real_upper_export_package_smoke(case_key: str, monkeypatch):
    if not os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR"):
        fallback = REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
        if fallback.is_dir():
            monkeypatch.setenv("IMPLANTVN_DEMO_BUNDLE_DIR", str(fallback))

    bundle = get_real_bundle(case_key)
    ios_mesh = bundle.meshes[0]
    verts_ios = np.asarray(ios_mesh.vertices_lps, dtype=np.float64)
    faces_ios = np.asarray(ios_mesh.faces, dtype=np.int64)
    arch_center = verts_ios.mean(axis=0)
    occ_sign = -1.0 if case_key == "real_upper" else 1.0

    # (a) Raw open real IOS scan mesh MUST fail MESH_TOPOLOGY_INVALID cleanly (non-watertight open arch)
    bom_ios = [
        _default_bom_entry(
            site_id="FDI-46" if case_key == "real_lower" else "FDI-26",
            catalog_ref="SLV-500-H6",
            entry_lps=(float(arch_center[0]), float(arch_center[1]), float(arch_center[2] + 6.0 * occ_sign)),
            exit_lps=(float(arch_center[0]), float(arch_center[1]), float(arch_center[2])),
            expected_bore_radius_mm=2.5,
            sleeve_height_mm=6.0,
        )
    ]
    qc_open_ios = evaluate_guide_export_package_qc(
        verts_ios,
        faces_ios,
        embossed_label=_default_label(label_text=f"IOS-{case_key}"),
        sleeve_bom=bom_ios,
        thresholds=_default_thresholds(max_mesh_volume_mm3=1e6, max_bbox_extent_mm=200.0),
        case_id=f"IOS-{case_key}",
    )
    assert qc_open_ios.status == "FAIL"
    assert "MESH_TOPOLOGY_INVALID" in qc_open_ios.failure_reasons

    # (b) Watertight hollow-sleeve guide anchored at real CBCT_LPS arch centroid -> PASS + SE(3) 1000 mm invariant
    z0 = float(arch_center[2])
    z1 = z0 + 6.0
    v_g, f_g = _make_hollow_cylinder_mesh(
        center_xy=(float(arch_center[0]), float(arch_center[1])),
        z0=z0,
        z1=z1,
        r_in=2.5,
        r_out=5.0,
        n_theta=64,
    )
    bom_real = [
        _default_bom_entry(
            site_id="FDI-46" if case_key == "real_lower" else "FDI-26",
            catalog_ref="SLV-500-H6",
            entry_lps=(float(arch_center[0]), float(arch_center[1]), z1),
            exit_lps=(float(arch_center[0]), float(arch_center[1]), z0),
            expected_bore_radius_mm=2.5,
            sleeve_height_mm=6.0,
        )
    ]
    label_vi = "Hàm dưới: răng 46" if case_key == "real_lower" else "Hàm trên: răng 26"
    qc_real = evaluate_guide_export_package_qc(
        v_g,
        f_g,
        embossed_label=_default_label(label_text=label_vi),
        sleeve_bom=bom_real,
        thresholds=_default_thresholds(),
        case_id=f"GUIDE-{case_key}",
    )
    assert qc_real.status == "PASS"

    R = _rodrigues((0.5, -0.7, 0.5), 1.11)
    t = np.array([1000.0, -1000.0, 1000.0])
    bom_rot = [
        _default_bom_entry(
            site_id=bom_real[0].site_id,
            catalog_ref=bom_real[0].catalog_ref,
            entry_lps=_se3_vec(bom_real[0].entry_lps, R, t),
            exit_lps=_se3_vec(bom_real[0].exit_lps, R, t),
            expected_bore_radius_mm=2.5,
            sleeve_height_mm=6.0,
        )
    ]
    qc_rot = evaluate_guide_export_package_qc(
        _se3_pts(v_g, R, t),
        f_g,
        embossed_label=_default_label(label_text=label_vi),
        sleeve_bom=bom_rot,
        thresholds=_default_thresholds(),
        case_id=f"GUIDE-{case_key}",
    )
    assert qc_rot.status == "PASS"
    assert abs(qc_rot.mesh_volume_mm3 - qc_real.mesh_volume_mm3) < 1e-11
    assert abs(qc_rot.max_extent_mm - qc_real.max_extent_mm) < 1e-11
    assert abs(qc_rot.max_bore_radius_error_mm - qc_real.max_bore_radius_error_mm) < 1e-11

    rg = ReviewGraph()
    a0, l0 = copy.deepcopy(rg.a), copy.deepcopy(rg.log)
    diag = guide_export_package_diagnostics(qc_real, case_tag=label_vi, review_graph=rg)
    assert diag["status"] == "PASS"
    assert diag["phi_free"] is True
    assert rg.a == a0 and rg.log == l0
    json.dumps(diag, allow_nan=False, ensure_ascii=False)


# --------------------------------------------------------------------------------------------------
# 11. Adversarial Audit Regression Suite (P0-1..P0-4, P1-1..P1-4, P2-1..P2-3, P3-1)
# --------------------------------------------------------------------------------------------------
def _make_box_mesh(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Positively oriented closed watertight axis-aligned box mesh."""
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [1, 2, 6],
            [1, 6, 5],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _make_annular_arc_mesh(
    *,
    th0_deg: float,
    th1_deg: float,
    r_in: float = 2.5,
    r_out: float = 5.0,
    z0: float = 0.0,
    z1: float = 6.0,
    n_seg: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight positively oriented annular sector spanning [th0_deg, th1_deg]."""
    ths = np.linspace(math.radians(th0_deg), math.radians(th1_deg), n_seg + 1)
    n_pts = n_seg + 1
    verts: List[List[float]] = []
    for r, z in ((r_out, z0), (r_out, z1), (r_in, z0), (r_in, z1)):
        for th in ths:
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    o0, o1, i0, i1 = 0, n_pts, 2 * n_pts, 3 * n_pts
    faces: List[List[int]] = []
    for k in range(n_seg):
        kn = k + 1
        faces.append([o0 + k, o0 + kn, o1 + kn])
        faces.append([o0 + k, o1 + kn, o1 + k])
        faces.append([i0 + k, i1 + kn, i0 + kn])
        faces.append([i0 + k, i1 + k, i1 + kn])
        faces.append([o0 + k, i0 + kn, o0 + kn])
        faces.append([o0 + k, i0 + k, i0 + kn])
        faces.append([o1 + k, o1 + kn, i1 + kn])
        faces.append([o1 + k, i1 + kn, i1 + k])
    # End caps closing the sector at k = 0 (-theta normal) and k = n_seg (+theta normal)
    faces.append([o0, o1, i1])
    faces.append([o0, i1, i0])
    e = n_seg
    faces.append([o0 + e, i1 + e, o1 + e])
    faces.append([o0 + e, i0 + e, i1 + e])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_oblique_rod_mesh(
    p0: Tuple[float, float, float],
    p1: Tuple[float, float, float],
    radius: float,
    n_theta: int = 24,
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight positively oriented solid circular rod from p0 to p1."""
    a = np.asarray(p0, dtype=np.float64)
    b = np.asarray(p1, dtype=np.float64)
    d = b - a
    u = d / float(np.linalg.norm(d))
    ref = np.array([1.0, 0.0, 0.0]) if abs(float(u[0])) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = ref - float(np.dot(ref, u)) * u
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts: List[List[float]] = []
    for base in (a, b):
        for th in ths:
            pt = base + radius * (math.cos(float(th)) * e1 + math.sin(float(th)) * e2)
            verts.append([float(pt[0]), float(pt[1]), float(pt[2])])
    bc = len(verts)
    verts.append([float(a[0]), float(a[1]), float(a[2])])
    tc = len(verts)
    verts.append([float(b[0]), float(b[1]), float(b[2])])
    faces: List[List[int]] = []
    for k in range(n_theta):
        kn = (k + 1) % n_theta
        faces.append([k, kn, n_theta + kn])
        faces.append([k, n_theta + kn, n_theta + k])
        faces.append([bc, kn, k])
        faces.append([tc, n_theta + k, n_theta + kn])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_15_p0_1_blind_hole_flush_caps_and_end_zone_diaphragms_fail():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    n_theta, r_in, r_out = 64, 2.5, 5.0
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)

    # (a) Exact P0-1 repro: watertight blind-hole guide with 1.0 mm solid floor flush at exit z=0.0
    verts_floor = [
        [r * math.cos(float(t)), r * math.sin(float(t)), z]
        for r, z in ((r_out, -1.0), (r_out, 6.0), (r_in, 0.0), (r_in, 6.0))
        for t in ths
    ]
    bc = len(verts_floor)
    verts_floor.append([0.0, 0.0, -1.0])
    fc = len(verts_floor)
    verts_floor.append([0.0, 0.0, 0.0])
    o0, o1, i0, i1 = 0, n_theta, 2 * n_theta, 3 * n_theta
    faces_floor: List[List[int]] = []
    for k in range(n_theta):
        kn = (k + 1) % n_theta
        faces_floor += [
            [o0 + k, o0 + kn, o1 + kn],
            [o0 + k, o1 + kn, o1 + k],
            [i0 + k, i1 + kn, i0 + kn],
            [i0 + k, i1 + k, i1 + kn],
            [o1 + k, o1 + kn, i1 + kn],
            [o1 + k, i1 + kn, i1 + k],
            [bc, o0 + kn, o0 + k],
            [fc, i0 + k, i0 + kn],
        ]
    v_fl = np.asarray(verts_floor, dtype=np.float64)
    f_fl = np.asarray(faces_floor, dtype=np.int64)
    qc_fl = evaluate_guide_export_package_qc(
        v_fl, f_fl, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert qc_fl.is_watertight_manifold is True
    assert qc_fl.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_fl.failure_reasons
    assert qc_fl.per_sleeve[0].bore_open_and_unobstructed is False

    # Same blind-hole under SE(3) 1000 mm
    R = _rodrigues((0.3, -0.7, 0.6), 1.37)
    t_se3 = np.array([1000.0, -1000.0, 1000.0])
    bom_se3 = _default_bom_entry(
        entry_lps=_se3_vec(bom0.entry_lps, R, t_se3),
        exit_lps=_se3_vec(bom0.exit_lps, R, t_se3),
    )
    qc_fl_se3 = evaluate_guide_export_package_qc(
        _se3_pts(v_fl, R, t_se3), f_fl, embossed_label=_default_label(), sleeve_bom=[bom_se3], thresholds=th
    )
    assert qc_fl_se3.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_fl_se3.failure_reasons

    # (b) Flush solid roof at entry z=6.0 (flipped floor) and double-sealed chamber
    v_roof = v_fl.copy()
    v_roof[:, 2] = 6.0 - v_roof[:, 2]
    f_roof = f_fl[:, [0, 2, 1]]
    qc_roof = evaluate_guide_export_package_qc(
        v_roof, f_roof, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert qc_roof.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_roof.failure_reasons

    # (c) 99.96%-blocking annular diaphragms in [0.05, 0.55], [5.45, 5.95], between-slice [2.60, 2.61],
    # and flush pinhole diaphragm at [-0.02, 0.0]
    v_h, f_h = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)
    for z_lo_d, z_hi_d in ((0.05, 0.55), (5.45, 5.95), (2.60, 2.61), (-0.02, 0.0)):
        v_d, f_d = _make_hollow_cylinder_mesh(z0=z_lo_d, z1=z_hi_d, r_in=0.05, r_out=2.45, n_theta=48)
        vm, fm = _merge_meshes([(v_h, f_h), (v_d, f_d)])
        qc_d = evaluate_guide_export_package_qc(
            vm, fm, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
        )
        assert qc_d.status == "FAIL"
        assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_d.failure_reasons
        assert qc_d.per_sleeve[0].bore_open_and_unobstructed is False


def test_16_p0_2_oblique_piercing_rod_and_off_axis_obstacles_fail():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    v_h, f_h = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)

    # (a) Exact P0-2 repro: 1.8 mm diam solid oblique rod piercing bore at x in [0.2, 2.0] with all vertices r >= 12
    v_rod, f_rod = _make_oblique_rod_mesh((1.1, -12.0, -57.0), (1.1, 12.0, 63.0), radius=0.9, n_theta=24)
    vm, fm = _merge_meshes([(v_h, f_h), (v_rod, f_rod)])
    qc_rod = evaluate_guide_export_package_qc(
        vm, fm, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert qc_rod.is_watertight_manifold is True
    assert qc_rod.n_self_intersections == 0
    assert qc_rod.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_rod.failure_reasons
    assert qc_rod.per_sleeve[0].bore_open_and_unobstructed is False

    # Same piercing rod under SE(3) 1000 mm
    R = _rodrigues((-0.5, 0.4, 0.8), 2.1)
    t_se3 = np.array([-1000.0, 1000.0, -1000.0])
    bom_se3 = _default_bom_entry(
        entry_lps=_se3_vec(bom0.entry_lps, R, t_se3),
        exit_lps=_se3_vec(bom0.exit_lps, R, t_se3),
    )
    qc_rod_se3 = evaluate_guide_export_package_qc(
        _se3_pts(vm, R, t_se3), fm, embossed_label=_default_label(), sleeve_bom=[bom_se3], thresholds=th
    )
    assert qc_rod_se3.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_rod_se3.failure_reasons

    # (b) Off-axis 0.8 mm diam solid pin at (1.2, 0), r=0.4 (partial AND full height), even under loose 2.0 mm tol!
    th_loose = _default_thresholds(max_bore_radius_error_mm=2.0, max_mesh_volume_mm3=50000.0)
    for z0_p, z1_p in ((2.0, 4.0), (0.0, 6.0)):
        v_pin, f_pin = _make_solid_cylinder_mesh(center_xy=(1.2, 0.0), z0=z0_p, z1=z1_p, r_out=0.4, n_theta=24)
        vp, fp = _merge_meshes([(v_h, f_h), (v_pin, f_pin)])
        qc_pin = evaluate_guide_export_package_qc(
            vp, fp, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th_loose
        )
        assert qc_pin.status == "FAIL"
        assert qc_pin.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
        assert qc_pin.per_sleeve[0].bore_open_and_unobstructed is False


def test_17_p0_3_external_radial_flange_36x_so3_and_se3_1000mm_invariant():
    # Exact P0-3 repro: hollow cylinder + completely external vertical radial flange at x in [5.5, 18.0], y in [0, 2]
    v_h, f_h = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)
    v_box, f_box = _make_box_mesh(5.5, 18.0, 0.0, 2.0, 0.0, 6.0)
    v, f = _merge_meshes([(v_h, f_h), (v_box, f_box)])
    bom0 = _default_bom_entry()
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=50.0)

    ref = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert ref.status == "PASS"
    assert ref.per_sleeve[0].bore_open_and_unobstructed is True

    # 36x pure Z-rotations (0..350 deg, step 10 deg): MUST have 0/36 status flips!
    for deg in range(0, 360, 10):
        Rz = _rodrigues((0.0, 0.0, 1.0), math.radians(deg))
        t0 = np.zeros(3, dtype=np.float64)
        bom_z = _default_bom_entry(
            entry_lps=_se3_vec(bom0.entry_lps, Rz, t0),
            exit_lps=_se3_vec(bom0.exit_lps, Rz, t0),
        )
        qc_z = evaluate_guide_export_package_qc(
            _se3_pts(v, Rz, t0), f, embossed_label=_default_label(), sleeve_bom=[bom_z], thresholds=th
        )
        assert qc_z.status == "PASS", f"Z-rotation flip at {deg} deg: {qc_z.failure_reasons}"
        assert abs(qc_z.mesh_volume_mm3 - ref.mesh_volume_mm3) < 1e-11
        assert abs(qc_z.max_extent_mm - ref.max_extent_mm) < 1e-11
        assert abs(qc_z.max_bore_radius_error_mm - ref.max_bore_radius_error_mm) < 1e-11

    # Starting from the 30-deg pose -> 8/8 random SE(3) 1000 mm poses MUST have 0/8 flips!
    R30 = _rodrigues((0.0, 0.0, 1.0), math.radians(30.0))
    v30 = _se3_pts(v, R30, np.zeros(3))
    rng = np.random.default_rng(202601563)
    for k in range(8):
        R = _rodrigues(rng.normal(size=3), float(rng.uniform(0.1, 2.0 * math.pi - 0.1)))
        t = rng.uniform(-1000.0, 1000.0, size=3)
        t[k % 3] = 1000.0 if (k % 2 == 0) else -1000.0
        bom_r = _default_bom_entry(
            entry_lps=_se3_vec(bom0.entry_lps, R, t),
            exit_lps=_se3_vec(bom0.exit_lps, R, t),
        )
        qc_r = evaluate_guide_export_package_qc(
            _se3_pts(v30, R, t), f, embossed_label=_default_label(), sleeve_bom=[bom_r], thresholds=th
        )
        assert qc_r.status == "PASS"
        assert abs(qc_r.max_bore_radius_error_mm - ref.max_bore_radius_error_mm) < 1e-11


def test_18_p0_4_partial_enclosure_flat_wall_half_collar_pillars_and_thin_washer_fail():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()

    # (a) One-sided flat wall (3 stacked closed triangular prisms on x = 2.5, wall_thetas = [0, 0, 0])
    prism_meshes = []
    for z_a, z_b in ((0.0, 1.9), (2.05, 3.95), (4.1, 6.0)):
        zm = 0.5 * (z_a + z_b)
        pv = np.array(
            [
                [2.5, -0.1, z_a],
                [2.5, 0.1, z_a],
                [2.5, 0.0, z_b],
                [18.0, -0.1, z_a],
                [18.0, 0.1, z_a],
                [18.0, 0.0, z_b],
            ],
            dtype=np.float64,
        )
        pf = np.array(
            [
                [0, 2, 1],
                [3, 4, 5],
                [0, 1, 4],
                [0, 4, 3],
                [1, 2, 5],
                [1, 5, 4],
                [2, 0, 3],
                [2, 3, 5],
            ],
            dtype=np.int64,
        )
        assert zm > 0.0
        prism_meshes.append((pv, pf))
    v_wall, f_wall = _merge_meshes(prism_meshes)
    qc_wall = evaluate_guide_export_package_qc(
        v_wall, f_wall, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert qc_wall.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_wall.failure_reasons

    # (b) 185-deg C-shaped half-collar & 350-deg slotted collar
    for span_deg in (185.0, 350.0):
        v_c, f_c = _make_annular_arc_mesh(th0_deg=0.0, th1_deg=span_deg, r_in=2.5, r_out=5.0, z0=0.0, z1=6.0)
        qc_c = evaluate_guide_export_package_qc(
            v_c, f_c, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
        )
        assert qc_c.is_watertight_manifold is True
        assert qc_c.status == "FAIL"
        assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_c.failure_reasons

    # (c) Three disconnected 6-deg pillars at 0, 120, 240 deg (95% missing)
    v_pil, f_pil = _merge_meshes(
        [
            _make_annular_arc_mesh(th0_deg=a0, th1_deg=a0 + 6.0, r_in=2.5, r_out=11.0, z0=0.0, z1=6.0, n_seg=4)
            for a0 in (0.0, 120.0, 240.0)
        ]
    )
    qc_pil = evaluate_guide_export_package_qc(
        v_pil, f_pil, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert qc_pil.is_watertight_manifold is True
    assert qc_pil.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_pil.failure_reasons

    # (d) Staggered 120-deg pads at disjoint Z levels
    v_stag, f_stag = _merge_meshes(
        [
            _make_annular_arc_mesh(th0_deg=0.0, th1_deg=120.0, r_in=2.5, r_out=5.0, z0=0.0, z1=1.9, n_seg=16),
            _make_annular_arc_mesh(th0_deg=120.0, th1_deg=240.0, r_in=2.5, r_out=5.0, z0=2.05, z1=3.95, n_seg=16),
            _make_annular_arc_mesh(th0_deg=240.0, th1_deg=360.0, r_in=2.5, r_out=5.0, z0=4.1, z1=6.0, n_seg=16),
        ]
    )
    qc_stag = evaluate_guide_export_package_qc(
        v_stag, f_stag, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert qc_stag.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_stag.failure_reasons

    # (e) 0.1 mm paper-thin washer with sleeve_height_mm=6.0 (both seg_len=6.0 and seg_len=0.1)
    v_wsh, f_wsh = _make_hollow_cylinder_mesh(z0=2.95, z1=3.05, r_in=2.5, r_out=20.0, n_theta=64)
    for bom_w in (
        bom0,
        _default_bom_entry(entry_lps=(0.0, 0.0, 3.05), exit_lps=(0.0, 0.0, 2.95), sleeve_height_mm=6.0),
    ):
        qc_wsh = evaluate_guide_export_package_qc(
            v_wsh, f_wsh, embossed_label=_default_label(), sleeve_bom=[bom_w], thresholds=th
        )
        assert qc_wsh.is_watertight_manifold is True
        assert qc_wsh.status == "FAIL"
        assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_wsh.failure_reasons


def test_19_p1_1_nested_positive_shell_and_concentric_floating_collar_fail():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()

    # (a) Nested positive shell (W = 2) strictly enclosed inside solid guide wall -> MESH_TOPOLOGY_INVALID!
    v_out, f_out = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)
    v_nest, f_nest = _make_hollow_cylinder_mesh(z0=1.0, z1=5.0, r_in=3.0, r_out=4.5, n_theta=48)
    vn, fn = _merge_meshes([(v_out, f_out), (v_nest, f_nest)])
    qc_nest = evaluate_guide_export_package_qc(
        vn, fn, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
    )
    assert qc_nest.is_watertight_manifold is False
    assert qc_nest.status == "FAIL"
    assert "MESH_TOPOLOGY_INVALID" in qc_nest.failure_reasons

    # Same nested shell under SE(3) 1000 mm
    R = _rodrigues((0.7, 0.2, -0.6), 1.05)
    t_se3 = np.array([1000.0, 1000.0, -1000.0])
    bom_se3 = _default_bom_entry(
        entry_lps=_se3_vec(bom0.entry_lps, R, t_se3),
        exit_lps=_se3_vec(bom0.exit_lps, R, t_se3),
    )
    qc_nest_se3 = evaluate_guide_export_package_qc(
        _se3_pts(vn, R, t_se3), fn, embossed_label=_default_label(), sleeve_bom=[bom_se3], thresholds=th
    )
    assert qc_nest_se3.is_watertight_manifold is False
    assert "MESH_TOPOLOGY_INVALID" in qc_nest_se3.failure_reasons

    # (b) Detached concentric floating thin collars (partial z=[0.5, 5.5], full z=[0, 6], and wide outer r=12..15)
    for z0_c, z1_c, r_big_in, r_big_out in (
        (0.5, 5.5, 4.0, 6.5),
        (0.0, 6.0, 4.0, 6.5),
        (0.0, 6.0, 12.0, 15.0),
    ):
        v_big, f_big = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=r_big_in, r_out=r_big_out, n_theta=64)
        v_col, f_col = _make_hollow_cylinder_mesh(z0=z0_c, z1=z1_c, r_in=2.5, r_out=2.7, n_theta=64)
        vc, fc = _merge_meshes([(v_big, f_big), (v_col, f_col)])
        qc_col = evaluate_guide_export_package_qc(
            vc, fc, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
        )
        assert qc_col.status == "FAIL"
        assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_col.failure_reasons


def test_20_p1_2_extreme_1e_320_and_sub_ulp_axes_fail_closed_without_crash_or_warning():
    vt = np.array([[5, 5, 8], [-5, -5, 8], [-5, 5, -2], [5, -5, -2]], dtype=np.float64)
    ft = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]], dtype=np.int64)
    th = _default_thresholds(min_mesh_volume_mm3=1.0, max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)

    # (a) Exact P1-2 repro: 1e-320 axis at centroid_z = 3.0 AND at centroid = (0, 0, 0)
    for shift_z in (0.0, -3.0):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            qc = evaluate_guide_export_package_qc(
                vt + np.array([0.0, 0.0, shift_z]),
                ft,
                embossed_label=_default_label(),
                sleeve_bom=[GuideSleeveBomEntry("S1", "C1", (0.0, 0.0, 0.0), (0.0, 0.0, 1e-320), 2.5, 6.0)],
                thresholds=th,
            )
        assert qc.status == "FAIL"
        assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc.failure_reasons
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # (b) Sub-ULP 1e-14 axis at centroid_z = 1000.0 (entry=0, exit=1e-14 cancels p_ex - p_en to 0!)
    v_h, f_h = _make_hollow_cylinder_mesh(z0=1000.0, z1=1006.0, r_in=2.5, r_out=5.0, n_theta=64)
    qc_sub = evaluate_guide_export_package_qc(
        v_h,
        f_h,
        embossed_label=_default_label(),
        sleeve_bom=[GuideSleeveBomEntry("S2", "C2", (0.0, 0.0, 0.0), (0.0, 0.0, 1e-14), 2.5, 6.0)],
        thresholds=th,
    )
    assert qc_sub.status == "FAIL"
    assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qc_sub.failure_reasons


def test_21_p1_3_monkeypatch_and_silent_field_tamper_hardening(monkeypatch):
    v, f = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)
    bom = [_default_bom_entry()]
    th = _default_thresholds()
    qc_pass = evaluate_guide_export_package_qc(v, f, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th)
    assert qc_pass.status == "PASS"

    # (a) Silent <= 1e-12 (and 1 ULP) field tamper on max_bore_radius_error_mm -> rejected by BOTH!
    for delta in (5e-13, math.ulp(qc_pass.max_bore_radius_error_mm)):
        t_err = copy.copy(qc_pass)
        object.__setattr__(t_err, "max_bore_radius_error_mm", qc_pass.max_bore_radius_error_mm + delta)
        with pytest.raises(GuideExportPackageError):
            GuideExportPackageQC.validate(t_err)
        with pytest.raises(GuideExportPackageStepError):
            guide_export_package_diagnostics(t_err)

    # -0.0 tamper on float field rejected by BOTH!
    t_negz = copy.copy(qc_pass)
    object.__setattr__(t_negz, "mesh_volume_mm3", -0.0)
    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(t_negz)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(t_negz)

    # (b) Monkeypatching json.dumps, hashlib.sha256, unicodedata.normalize, math.isfinite CANNOT defeat EITHER module!
    bad = copy.copy(qc_pass)
    object.__setattr__(bad, "manifest_sha256", hashlib.sha256(b"{}").hexdigest())
    monkeypatch.setattr(json, "dumps", lambda *a, **k: "{}")
    monkeypatch.setattr(hashlib, "sha256", lambda *a, **k: type("_H", (), {"hexdigest": lambda self: "0" * 64})())
    monkeypatch.setattr(unicodedata, "normalize", lambda form, s: s)
    monkeypatch.setattr(math, "isfinite", lambda x: True)
    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(bad)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(bad)

    # (c) Monkeypatching dataclass .validate attributes CANNOT bypass core QC validation!
    phi_lbl = object.__new__(EmbossedGuideLabelSpec)
    object.__setattr__(phi_lbl, "label_text", "PatientName-NguyenVanA")
    object.__setattr__(phi_lbl, "character_height_mm", 0.5)
    object.__setattr__(phi_lbl, "relief_depth_mm", 0.45)
    object.__setattr__(phi_lbl, "stroke_width_mm", 0.50)
    monkeypatch.setattr(
        EmbossedGuideLabelSpec,
        "validate",
        lambda self: {
            "label_text": "CLEAN",
            "character_height_mm": 3.5,
            "relief_depth_mm": 0.45,
            "stroke_width_mm": 0.50,
        },
    )
    with pytest.raises(GuideExportPackageError):
        evaluate_guide_export_package_qc(v, f, embossed_label=phi_lbl, sleeve_bom=bom, thresholds=th)

    # Also monkeypatch GuideExportPackageThresholds.validate -> still rejects invalid thresholds!
    bad_th = object.__new__(GuideExportPackageThresholds)
    for k, val in th.__dict__.items():
        object.__setattr__(bad_th, k, val)
    object.__setattr__(bad_th, "min_emboss_char_height_mm", -5.0)
    monkeypatch.setattr(GuideExportPackageThresholds, "validate", lambda self: dict(th.__dict__))
    with pytest.raises(GuideExportPackageError):
        evaluate_guide_export_package_qc(v, f, embossed_label=_default_label(), sleeve_bom=bom, thresholds=bad_th)


def test_22_p1_4_float32_unreferenced_outliers_self_intersections_and_seam_cracking():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)

    # (a) Unreferenced vertices at (1e9, 1e9, 1e9) must NOT poison vol32 or trigger false FAIL!
    v0, f0 = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)
    v_out = np.vstack([v0, np.full((10, 3), 1e9, dtype=np.float64)])
    qc_unr = evaluate_guide_export_package_qc(
        v_out, f0, embossed_label=_default_label(), sleeve_bom=[_default_bom_entry()], thresholds=th
    )
    assert qc_unr.status == "PASS"
    assert qc_unr.stl_float32_safe is True
    assert qc_unr.stl_float32_volume_sign_flipped is False

    # (b) Two valid float64 shells separated by 2e-5 mm at z = 1000 mm snapping into <f4 self-intersections!
    v_a, f_a = _make_hollow_cylinder_mesh(z0=1000.0, z1=1006.0, r_in=2.5, r_out=5.0, n_theta=64)
    v_b, f_b = _make_box_mesh(6.0, 10.0, -2.0, 2.0, 1000.0, 1003.0)
    v_c, f_c = _make_box_mesh(6.5, 10.5, -1.5, 2.5, 1003.0 + 2e-5, 1006.0)
    v_si32, f_si32 = _merge_meshes([(v_a, f_a), (v_b, f_b), (v_c, f_c)])
    bom_1000 = [_default_bom_entry(entry_lps=(0.0, 0.0, 1006.0), exit_lps=(0.0, 0.0, 1000.0))]
    qc_si32 = evaluate_guide_export_package_qc(
        v_si32, f_si32, embossed_label=_default_label(), sleeve_bom=bom_1000, thresholds=th
    )
    assert qc_si32.is_watertight_manifold is True
    assert qc_si32.n_self_intersections == 0
    assert qc_si32.stl_float32_collapsed_faces == 0
    assert qc_si32.stl_float32_normal_flips == 0
    assert qc_si32.stl_float32_volume_sign_flipped is False
    assert qc_si32.stl_float32_safe is False
    assert qc_si32.status == "FAIL"
    assert "STL_FLOAT32_QUANTIZATION_DEGRADATION" in qc_si32.failure_reasons
    # Slicer diagnostics MUST accept this genuine FAIL record cleanly!
    diag_si32 = guide_export_package_diagnostics(qc_si32, case_tag="F32-SI")
    assert diag_si32["status"] == "FAIL"
    assert diag_si32["stl_float32"]["safe"] is False

    # (c) Unwelded STL soup at z = 1000 mm straddling a float32 midpoint by +-1e-11 mm -> cracks open in <f4!
    z_base = float(np.float32(1000.0))
    z_next = float(np.nextafter(np.float32(1000.0), np.float32(1001.0)))
    z_mid = 0.5 * (z_base + z_next)
    v_soup = v_a[f_a].reshape(-1, 3).copy()
    f_soup = np.arange(v_soup.shape[0], dtype=np.int64).reshape(-1, 3)
    # Shift z=1000.0 plane to exact float32 midpoint, then jitter opposite triangle copies by +-1e-11 mm
    at_bot = np.abs(v_soup[:, 2] - 1000.0) < 1e-9
    idx_bot = np.flatnonzero(at_bot)
    v_soup[idx_bot, 2] = z_mid
    v_soup[idx_bot[::2], 2] = z_mid - 1e-11
    v_soup[idx_bot[1::2], 2] = z_mid + 1e-11
    qc_crk = evaluate_guide_export_package_qc(
        v_soup,
        f_soup,
        embossed_label=_default_label(),
        sleeve_bom=[_default_bom_entry(entry_lps=(0.0, 0.0, 1006.0), exit_lps=(0.0, 0.0, z_mid), sleeve_height_mm=5.9)],
        thresholds=th,
    )
    assert qc_crk.is_watertight_manifold is True
    assert qc_crk.stl_float32_collapsed_faces == 0
    assert qc_crk.stl_float32_normal_flips == 0
    assert qc_crk.stl_float32_volume_sign_flipped is False
    assert qc_crk.stl_float32_safe is False
    assert qc_crk.status == "FAIL"
    assert "STL_FLOAT32_QUANTIZATION_DEGRADATION" in qc_crk.failure_reasons


def test_23_p2_and_p3_coplanar_extent_unicode_dashes_dicom_allowlist_and_450_sleeves():
    # (a) P2-1: Coplanar QhullError fallback computes exact 60.0 mm diameter (NOT 0.0242 mm!) + collinear + large M
    rng = np.random.default_rng(202601569)
    c_far = np.column_stack([50.0 + rng.uniform(-0.01, 0.01, 300), rng.uniform(-0.01, 0.01, 300), np.zeros(300)])
    c_org = np.column_stack([rng.uniform(-0.01, 0.01, 1699), rng.uniform(-0.01, 0.01, 1699), np.zeros(1699)])
    c_neg = np.array([[-10.0, 0.0, 0.0]], dtype=np.float64)
    v_copl = np.vstack([c_far, c_org, c_neg])
    ext_copl = ge_mod._se3_invariant_max_extent_mm(v_copl)
    assert 59.98 <= ext_copl <= 60.03

    # Collinear 1D fallback (2000 points along arbitrary 3D line)
    t_line = np.linspace(-15.0, 45.0, 2000)
    u_line = np.array([1.0, 2.0, -2.0]) / 3.0
    v_collin = t_line[:, None] * u_line[None, :]
    assert abs(ge_mod._se3_invariant_max_extent_mm(v_collin) - 60.0) < 1e-11

    # Large convex hull (2500 vertices on sphere of radius 10 mm -> diameter ~20 mm, tiled O(M) memory)
    phi = np.arccos(1.0 - 2.0 * (np.arange(2500) + 0.5) / 2500.0)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * np.arange(2500)
    v_sph = 10.0 * np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])
    ext_sph = ge_mod._se3_invariant_max_extent_mm(v_sph)
    assert 19.9 <= ext_sph <= 20.0 + 1e-11

    # (b) P2-2: Unicode dash lookalikes rejected as duplicate site_id in core QC & step diagnostics
    v, f = _make_hollow_cylinder_mesh()
    for dash_ch in ("\u2010", "\u2013", "\u2212"):
        b1 = _default_bom_entry(site_id="FDI-46")
        b2 = _default_bom_entry(site_id=f"FDI{dash_ch}46")
        with pytest.raises(GuideExportPackageError):
            evaluate_guide_export_package_qc(
                v, f, embossed_label=_default_label(), sleeve_bom=[b1, b2], thresholds=_default_thresholds()
            )

    # (c) P2-3: DICOM_GEOMETRY_ALLOWLIST_KEYS rejected immediately at construction (zero echo!)
    qc_clean = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(), sleeve_bom=[_default_bom_entry()], thresholds=_default_thresholds()
    )
    for bad_key in ("image_position_patient_mm", "image_orientation_patient"):
        with pytest.raises(GuideExportPackageError) as e1:
            _default_label(label_text=bad_key)
        assert bad_key not in str(e1.value)
        with pytest.raises(GuideExportPackageError) as e2:
            _default_bom_entry(site_id=bad_key)
        assert bad_key not in str(e2.value)
        with pytest.raises(GuideExportPackageStepError) as e3:
            guide_export_package_diagnostics(qc_clean, case_tag=bad_key)
        assert bad_key not in str(e3.value)

    # (d) P3-1: 450 valid BOM entries (below _MAX_BOM_SLEEVES=512) MUST NOT raise MAX_NODES_EXCEEDED!
    bom_450 = [
        _default_bom_entry(
            site_id=f"S-{i:03d}",
            entry_lps=(100.0 + i * 2.0, 0.0, 6.0),
            exit_lps=(100.0 + i * 2.0, 0.0, 0.0),
        )
        for i in range(450)
    ]
    qc_450 = evaluate_guide_export_package_qc(
        v,
        f,
        embossed_label=_default_label(),
        sleeve_bom=bom_450,
        thresholds=_default_thresholds(min_bom_sleeve_count=1),
    )
    assert qc_450.n_bom_sleeves == 450
    diag_450 = guide_export_package_diagnostics(qc_450, case_tag="BOM-450")
    assert diag_450["metrics"]["n_bom_sleeves"] == 450
    json.dumps(diag_450, allow_nan=False)


# --------------------------------------------------------------------------------------------------
# 12. AUDIT_V2156R (R3) Regression Suite: All 7 Probes (3 P0 | 3 P1 | 1 P2)
# --------------------------------------------------------------------------------------------------
def _make_blind_floor_mesh(d: float) -> Tuple[np.ndarray, np.ndarray]:
    """Single closed watertight shell with solid floor sealing bore at z = -d (outer bottom z = -1.0)."""
    v, f = _make_hollow_cylinder_mesh(z0=-1.0)
    v[128:192, 2] = -d
    v = np.vstack([v, [0.0, 0.0, -1.0], [0.0, 0.0, -d]])
    i = np.arange(64)
    j = (i + 1) % 64
    f[np.arange(64) * 8 + 4] = np.c_[i * 0 + 256, j, i]
    f[np.arange(64) * 8 + 5] = np.c_[i * 0 + 257, i + 128, j + 128]
    return v, f


def _make_layered_bore_mesh(z: Sequence[float], peak: float = None) -> Tuple[np.ndarray, np.ndarray]:
    """Single closed watertight shell assembled from axial layers (slotted gaps when peak is None, sloped bulge when peak is set)."""
    parts = []
    for j, (a, b) in enumerate(zip(z, z[1:])):
        if peak is None and j % 2:
            v, f = _make_annular_arc_mesh(th0_deg=0.0, th1_deg=90.0, n_seg=8, z0=a, z1=b)
        else:
            v, f = _make_hollow_cylinder_mesh(z0=a, z1=b, n_theta=32)
            if peak is not None:
                for r in (64, 96):
                    if v[r, 2] == z[2]:
                        v[r : r + 32, :2] *= peak / 2.5
        parts.append((v, f))
    v, f = _merge_meshes(parts)
    v, inv = np.unique(v.round(12), axis=0, return_inverse=True)
    f = inv.reshape(-1)[f]
    _, ix, c = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    return v, f[ix[c == 1]]


def test_24_r3_p0_1_unbounded_blind_floor_pinhole_exit_and_through_bore():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    R = _rodrigues((2.0, -3.0, 1.0), 0.813)
    t_se3 = np.array([1000.0, -1000.0, 1000.0])
    bom_se3 = _default_bom_entry(
        entry_lps=_se3_vec(bom0.entry_lps, R, t_se3),
        exit_lps=_se3_vec(bom0.exit_lps, R, t_se3),
    )

    # (a) Exact P0-1 repro: solid 0.90 mm floor sealing bore at z = -0.10 (beyond old 0.05 mm extension!)
    for d in (0.0, 0.10, 0.50):
        vb, fb = _make_blind_floor_mesh(d)
        qc_b = evaluate_guide_export_package_qc(vb, fb, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
        assert qc_b.is_watertight_manifold is True
        assert qc_b.stl_float32_safe is True
        assert qc_b.status == "FAIL"
        assert qc_b.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
        assert qc_b.n_open_matched_sleeves == 0
        assert guide_export_package_diagnostics(qc_b)["status"] == "FAIL"

        qc_b_se3 = evaluate_guide_export_package_qc(
            _se3_pts(vb, R, t_se3), fb, embossed_label=_default_label(), sleeve_bom=[bom_se3], thresholds=th
        )
        assert qc_b_se3.status == "FAIL"
        assert qc_b_se3.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # (b) Solid roof sealing coronal entry at z = +6.10 (flipped blind floor) -> FAIL
    vb01, fb01 = _make_blind_floor_mesh(0.10)
    vr = vb01.copy()
    vr[:, 2] = 6.0 - vr[:, 2]
    fr = fb01[:, [0, 2, 1]]
    qc_roof = evaluate_guide_export_package_qc(vr, fr, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
    assert qc_roof.is_watertight_manifold is True
    assert qc_roof.status == "FAIL"
    assert qc_roof.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # (c) Pinhole blind floor at z = -0.10..-0.25 (r_in=0.05 lets centerline ray through, yet blocks bore exit!)
    v_h, f_h = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)
    v_pin_fl, f_pin_fl = _make_hollow_cylinder_mesh(z0=-0.25, z1=-0.10, r_in=0.05, r_out=2.45, n_theta=48)
    vp, fp = _merge_meshes([(v_h, f_h), (v_pin_fl, f_pin_fl)])
    qc_pf = evaluate_guide_export_package_qc(vp, fp, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
    assert qc_pf.is_watertight_manifold is True
    assert qc_pf.status == "FAIL"
    assert qc_pf.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # (d) Valid through-bore extending past exit (z0 = -1.0 .. 6.0) MUST PASS in both poses with SE(3) < 1e-11
    vt, ft = _make_hollow_cylinder_mesh(z0=-1.0)
    qc_t = evaluate_guide_export_package_qc(vt, ft, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
    qc_t_se3 = evaluate_guide_export_package_qc(
        _se3_pts(vt, R, t_se3), ft, embossed_label=_default_label(), sleeve_bom=[bom_se3], thresholds=th
    )
    assert qc_t.status == "PASS" and qc_t_se3.status == "PASS"
    assert abs(qc_t.max_bore_radius_error_mm - qc_t_se3.max_bore_radius_error_mm) < 1e-11


def test_25_r3_p0_2_single_gap_slots_and_micro_slot_event_intervals_fail():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    R = _rodrigues((2.0, -3.0, 1.0), 0.813)
    t_se3 = np.array([1000.0, -1000.0, 1000.0])
    bom_se3 = _default_bom_entry(
        entry_lps=_se3_vec(bom0.entry_lps, R, t_se3),
        exit_lps=_se3_vec(bom0.exit_lps, R, t_se3),
    )

    # Exact P0-2 probes: single (2.32..2.94), sampled (2.70..3.32), slots (8x0.45), and narrow micro-slot (2.50..2.52)
    probes = [
        _make_layered_bore_mesh([0.0, 2.32, 2.94, 6.0]),
        _make_layered_bore_mesh([0.0, 2.70, 3.32, 6.0]),
        _make_layered_bore_mesh([0.0] + [0.75 * k + d for k in range(8) for d in (0.15, 0.60)] + [6.0]),
        _make_layered_bore_mesh([0.0, 2.50, 2.52, 6.0]),
    ]
    for vm, fm in probes:
        qc = evaluate_guide_export_package_qc(vm, fm, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
        assert qc.is_watertight_manifold is True
        assert qc.stl_float32_safe is True
        assert qc.status == "FAIL"
        assert qc.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
        assert qc.n_open_matched_sleeves == 0
        assert guide_export_package_diagnostics(qc)["status"] == "FAIL"

        qc_se3 = evaluate_guide_export_package_qc(
            _se3_pts(vm, R, t_se3), fm, embossed_label=_default_label(), sleeve_bom=[bom_se3], thresholds=th
        )
        assert qc_se3.status == "FAIL"
        assert qc_se3.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)


def test_26_r3_p0_3_sloped_wall_oversize_and_in_band_se3_invariance():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    R_aud = _rodrigues((2.0, -3.0, 1.0), 0.813)
    t_aud = np.array([1000.0, -1000.0, 1000.0])
    bom_aud = _default_bom_entry(
        entry_lps=_se3_vec(bom0.entry_lps, R_aud, t_aud),
        exit_lps=_se3_vec(bom0.exit_lps, R_aud, t_aud),
    )

    # (a) Exact P0-3 oversize probe: r reaches 3.50 at z = 2.625 -> true error 1.00 > 0.05 -> FAIL RADIUS MISMATCH
    v_ov, f_ov = _make_layered_bore_mesh([0.0, 2.325, 2.625, 2.925, 6.0], peak=3.5)
    qc_ov = evaluate_guide_export_package_qc(v_ov, f_ov, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
    qc_ov_se3 = evaluate_guide_export_package_qc(
        _se3_pts(v_ov, R_aud, t_aud), f_ov, embossed_label=_default_label(), sleeve_bom=[bom_aud], thresholds=th
    )
    for q in (qc_ov, qc_ov_se3):
        assert q.is_watertight_manifold is True
        assert q.stl_float32_safe is True
        assert q.status == "FAIL"
        assert q.failure_reasons == ("SLEEVE_BORE_RADIUS_MISMATCH",)
        assert q.per_sleeve[0].bore_open_and_unobstructed is True
        assert q.per_sleeve[0].bore_radius_within_tolerance is False
        assert abs(q.per_sleeve[0].measured_bore_max_radius_mm - 3.5) < 1e-11
        assert abs(q.max_bore_radius_error_mm - 1.0) < 1e-11
        assert guide_export_package_diagnostics(q)["status"] == "FAIL"
    assert abs(qc_ov.max_bore_radius_error_mm - qc_ov_se3.max_bore_radius_error_mm) < 1e-11

    # (b) Exact P0-3 in-band probe: r spans [2.5*cos(pi/32), 2.54], true error = 0.04 <= 0.05 -> PASS across ALL SE(3) poses!
    v_ib, f_ib = _make_layered_bore_mesh([0.0, 3.0, 3.015625, 3.03125, 6.0], peak=2.54)
    qc_ib = evaluate_guide_export_package_qc(v_ib, f_ib, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
    assert qc_ib.status == "PASS"
    assert qc_ib.failure_reasons == ()
    assert abs(qc_ib.per_sleeve[0].measured_bore_min_radius_mm - 2.5 * math.cos(math.pi / 32.0)) < 1e-11
    assert abs(qc_ib.per_sleeve[0].measured_bore_max_radius_mm - 2.54) < 1e-11
    assert abs(qc_ib.max_bore_radius_error_mm - 0.04) < 1e-11

    poses = [(R_aud, t_aud)]
    rng = np.random.default_rng(202601567)
    for k in range(7):
        R_k = _rodrigues(rng.normal(size=3), float(rng.uniform(0.1, 2.0 * math.pi - 0.1)))
        t_k = rng.uniform(-1000.0, 1000.0, size=3)
        t_k[k % 3] = 1000.0 if (k % 2 == 0) else -1000.0
        poses.append((R_k, t_k))
    for R_p, t_p in poses:
        bom_p = _default_bom_entry(
            entry_lps=_se3_vec(bom0.entry_lps, R_p, t_p),
            exit_lps=_se3_vec(bom0.exit_lps, R_p, t_p),
        )
        qc_p = evaluate_guide_export_package_qc(
            _se3_pts(v_ib, R_p, t_p), f_ib, embossed_label=_default_label(), sleeve_bom=[bom_p], thresholds=th
        )
        assert qc_p.status == "PASS"
        assert qc_p.stl_float32_safe is True
        assert abs(qc_p.max_bore_radius_error_mm - 0.04) < 1e-11
        assert abs(qc_p.mesh_volume_mm3 - qc_ib.mesh_volume_mm3) < 1e-11
        assert guide_export_package_diagnostics(qc_p)["status"] == "PASS"


def test_27_r3_p1_1_detached_collar_partial_overlap_and_sheared_ring_fail():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    R = _rodrigues((2.0, -3.0, 1.0), 0.813)
    t_se3 = np.array([1000.0, -1000.0, 1000.0])
    bom_se3 = _default_bom_entry(
        entry_lps=_se3_vec(bom0.entry_lps, R, t_se3),
        exit_lps=_se3_vec(bom0.exit_lps, R, t_se3),
    )

    # (a) Exact P1-1 probes: full (0..6), partial (0.18..0.68), and wide-radius (> r_capture) partial (0.18..0.68, r=14..18)
    for a, b, r_in_o, r_out_o in (
        (0.0, 6.0, 4.0, 9.0),
        (0.18, 0.68, 4.0, 9.0),
        (0.18, 0.68, 14.0, 18.0),
    ):
        vc, fc = _merge_meshes(
            [
                _make_hollow_cylinder_mesh(r_out=2.7),
                _make_hollow_cylinder_mesh(z0=a, z1=b, r_in=r_in_o, r_out=r_out_o),
            ]
        )
        qc_c = evaluate_guide_export_package_qc(vc, fc, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
        assert qc_c.is_watertight_manifold is True
        assert qc_c.status == "FAIL"
        assert qc_c.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
        qc_c_se3 = evaluate_guide_export_package_qc(
            _se3_pts(vc, R, t_se3), fc, embossed_label=_default_label(), sleeve_bom=[bom_se3], thresholds=th
        )
        assert qc_c_se3.status == "FAIL"
        assert qc_c_se3.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # (b) Sheared detached 220-deg C-collar enclosing (>= 180 deg) ONLY near z = 0..1.5 (NOT at midpoint z = 3.0!)
    # Open mouth faces -X so shearing in +X clears the inner r=2.7 tube completely without self-intersection!
    v_ring, f_ring = _make_annular_arc_mesh(th0_deg=-110.0, th1_deg=110.0, r_in=5.0, r_out=6.5, z0=0.0, z1=6.0, n_seg=48)
    v_ring = v_ring.copy()
    v_ring[:, 0] += (v_ring[:, 2] / 6.0) * 10.0
    vs, fs = _merge_meshes([_make_hollow_cylinder_mesh(r_out=2.7), (v_ring, f_ring)])
    qc_sh = evaluate_guide_export_package_qc(vs, fs, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
    assert qc_sh.is_watertight_manifold is True
    assert qc_sh.status == "FAIL"
    assert qc_sh.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)


def test_28_r3_p1_2_distinct_physical_bore_matching_across_sites():
    th2 = _default_thresholds(min_bom_sleeve_count=2, max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    R = _rodrigues((2.0, -3.0, 1.0), 0.813)
    t_se3 = np.array([1000.0, -1000.0, 1000.0])

    # (a) Exact P1-2 probes: sites0 & sites0.02 have ONLY ONE physical bore -> MUST NOT count as 2 matches!
    v1, f1 = _make_hollow_cylinder_mesh()
    for x in (0.0, 0.02):
        bom_dup = [
            _default_bom_entry(site_id="FDI-46", entry_lps=(0.0, 0.0, 6.0), exit_lps=(0.0, 0.0, 0.0)),
            _default_bom_entry(site_id="FDI-47", entry_lps=(x, 0.0, 6.0), exit_lps=(x, 0.0, 0.0)),
        ]
        qc_d = evaluate_guide_export_package_qc(v1, f1, embossed_label=_default_label(), sleeve_bom=bom_dup, thresholds=th2)
        assert qc_d.status == "FAIL"
        assert qc_d.n_open_matched_sleeves == 1
        assert qc_d.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
        assert guide_export_package_diagnostics(qc_d)["status"] == "FAIL"

        bom_dup_se3 = [
            _default_bom_entry(
                site_id=b.site_id,
                entry_lps=_se3_vec(b.entry_lps, R, t_se3),
                exit_lps=_se3_vec(b.exit_lps, R, t_se3),
            )
            for b in bom_dup
        ]
        qc_d_se3 = evaluate_guide_export_package_qc(
            _se3_pts(v1, R, t_se3), f1, embossed_label=_default_label(), sleeve_bom=bom_dup_se3, thresholds=th2
        )
        assert qc_d_se3.status == "FAIL"
        assert qc_d_se3.n_open_matched_sleeves == 1
        assert qc_d_se3.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # (b) Stacked end-to-end coaxial BOM sites on one subdivided z=0..12 cylinder -> ONLY 1 physical bore!
    v_tall, f_tall = _make_layered_bore_mesh([0.0, 6.0, 12.0], peak=2.5)
    bom_stack = [
        _default_bom_entry(site_id="FDI-46", entry_lps=(0.0, 0.0, 12.0), exit_lps=(0.0, 0.0, 6.0)),
        _default_bom_entry(site_id="FDI-47", entry_lps=(0.0, 0.0, 6.0), exit_lps=(0.0, 0.0, 0.0)),
    ]
    qc_st = evaluate_guide_export_package_qc(v_tall, f_tall, embossed_label=_default_label(), sleeve_bom=bom_stack, thresholds=th2)
    assert qc_st.is_watertight_manifold is True
    assert qc_st.status == "FAIL"
    assert qc_st.n_open_matched_sleeves == 1
    assert qc_st.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # (c) Exact P1-2 control: sites13 has TWO actual distinct physical bores -> PASS with n_open_matched_sleeves == 2
    v2, f2 = _merge_meshes([_make_hollow_cylinder_mesh(), _make_hollow_cylinder_mesh(center_xy=(13.0, 0.0))])
    bom_two = [
        _default_bom_entry(site_id="FDI-46", entry_lps=(0.0, 0.0, 6.0), exit_lps=(0.0, 0.0, 0.0)),
        _default_bom_entry(site_id="FDI-47", entry_lps=(13.0, 0.0, 6.0), exit_lps=(13.0, 0.0, 0.0)),
    ]
    qc_ok = evaluate_guide_export_package_qc(v2, f2, embossed_label=_default_label(), sleeve_bom=bom_two, thresholds=th2)
    assert qc_ok.status == "PASS"
    assert qc_ok.n_open_matched_sleeves == 2
    assert guide_export_package_diagnostics(qc_ok)["status"] == "PASS"

    # (d) Forged QC record claiming 2 open bores on overlapping axes rejected by BOTH validate() & step diagnostics
    forged_dup = copy.copy(qc_ok)
    bom_overlap = (
        bom_two[0],
        _default_bom_entry(site_id="FDI-47", entry_lps=(0.02, 0.0, 6.0), exit_lps=(0.02, 0.0, 0.0)),
    )
    object.__setattr__(forged_dup, "sleeve_bom", bom_overlap)
    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(forged_dup)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(forged_dup)


def test_29_r3_p1_3_json_encoder_mutation_immunity_and_canonical_parity(monkeypatch):
    import ImplantVNLib.logic.guide_export_package_step as step_mod

    # (a) Pure-Python canonical JSON serializer matches stdlib json.dumps bit-for-bit across types & UTF-8 escapes
    sample = {
        "z_key": [None, True, False, 0, -42, 0.0, 2.549995, 1e-12, 1e20],
        "a_vi": 'Hàm dưới: "răng 46" \\ \n\t\r\b\f\x01\x1f',
        "nested": {"b": [1, 2.5], "a": "EXP-46"},
    }
    expected_json = json.dumps(sample, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    assert ge_mod._canonical_json_encode(sample) == expected_json
    assert step_mod._canonical_json_encode(sample) == expected_json

    # (b) Exact P1-3 repro: tampered case_id + sha256(b"{}") rejected even when JSONEncoder.encode / iterencode /
    #     _default_encoder / module helpers are monkeypatched!
    v, f = _make_hollow_cylinder_mesh()
    ref = evaluate_guide_export_package_qc(
        v, f, embossed_label=_default_label(), sleeve_bom=[_default_bom_entry()], thresholds=_default_thresholds()
    )
    bad = copy.copy(ref)
    object.__setattr__(bad, "case_id", "EXP-47")
    object.__setattr__(bad, "manifest_sha256", hashlib.sha256(b"{}").hexdigest())

    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(bad)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(bad)

    monkeypatch.setattr(json.JSONEncoder, "encode", lambda *a, **kw: "{}")
    monkeypatch.setattr(json.JSONEncoder, "iterencode", lambda *a, **kw: iter(["{}"]))
    monkeypatch.setattr(json, "dumps", lambda *a, **kw: "{}")
    monkeypatch.setattr(ge_mod, "_compute_manifest_sha256", lambda core: hashlib.sha256(b"{}").hexdigest())
    monkeypatch.setattr(step_mod, "_independent_manifest_sha256", lambda core: hashlib.sha256(b"{}").hexdigest())

    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(bad)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(bad)

    # Valid record still validates cleanly under hostile json.JSONEncoder mutation!
    assert GuideExportPackageQC.validate(ref)["status"] == "PASS"
    assert guide_export_package_diagnostics(ref)["status"] == "PASS"


def test_30_r3_p2_1_binary_stl_float32_dimensional_rounding_boundary():
    th = _default_thresholds()

    # (a) Exact P2-1 repro: float64 bore error 0.049995 <= 0.05, but binary STL <f4 rounds to 0.05001402 > 0.05!
    v_src, f_src = _make_hollow_cylinder_mesh(center_xy=(1000.0, 1000.0), r_in=2.549995)
    bom = [_default_bom_entry(entry_lps=(1000.0, 1000.0, 6.0), exit_lps=(1000.0, 1000.0, 0.0))]

    qc_src = evaluate_guide_export_package_qc(
        v_src, f_src, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_src.is_watertight_manifold is True
    assert qc_src.stl_float32_safe is False
    assert qc_src.status == "FAIL"
    assert qc_src.failure_reasons == ("STL_FLOAT32_QUANTIZATION_DEGRADATION",)
    diag_src = guide_export_package_diagnostics(qc_src)
    assert diag_src["status"] == "FAIL"
    assert diag_src["stl_float32"]["safe"] is False

    # (b) Already-rounded <f4 vertices fail directly on SLEEVE_BORE_RADIUS_MISMATCH (0.05001402 > 0.05)
    v_f32 = v_src.astype("<f4").astype(np.float64)
    qc_f32 = evaluate_guide_export_package_qc(
        v_f32, f_src, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_f32.stl_float32_safe is True
    assert qc_f32.status == "FAIL"
    assert qc_f32.failure_reasons == ("SLEEVE_BORE_RADIUS_MISMATCH",)
    assert qc_f32.max_bore_radius_error_mm > 0.05

    # (c) Unwelded STL soup of the same boundary mesh ALSO fails STL_FLOAT32_QUANTIZATION_DEGRADATION
    v_soup = v_src[f_src].reshape(-1, 3)
    f_soup = np.arange(v_soup.shape[0], dtype=np.int64).reshape(-1, 3)
    qc_soup = evaluate_guide_export_package_qc(
        v_soup, f_soup, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_soup.stl_float32_safe is False
    assert qc_soup.status == "FAIL"
    assert qc_soup.failure_reasons == ("STL_FLOAT32_QUANTIZATION_DEGRADATION",)

    # (d) Control with safe <f4 margin at (1000, 1000) PASSES cleanly!
    v_ok, f_ok = _make_hollow_cylinder_mesh(center_xy=(1000.0, 1000.0), r_in=2.54980)
    qc_ok = evaluate_guide_export_package_qc(
        v_ok, f_ok, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_ok.stl_float32_safe is True
    assert qc_ok.status == "PASS"
    assert qc_ok.failure_reasons == ()

    # (e) Oblique SE(3) 1000 mm <f4 boundary: crossing 0.05 fails STL_FLOAT32_QUANTIZATION_DEGRADATION,
    #     while tight threshold 0.00305 (triggering <f4 recheck with err_f32=0.003039 <= 0.00305) PASSES!
    R_o = _rodrigues((0.6, -0.8, 0.4), 1.23)
    t_o = np.array([1000.0, -1000.0, 1000.0])
    bom_o = [_default_bom_entry(entry_lps=_se3_vec((0.0, 0.0, 6.0), R_o, t_o), exit_lps=_se3_vec((0.0, 0.0, 0.0), R_o, t_o))]
    v_o1, f_o1 = _make_hollow_cylinder_mesh(r_in=2.549995)
    qc_o1 = evaluate_guide_export_package_qc(
        _se3_pts(v_o1, R_o, t_o), f_o1, embossed_label=_default_label(), sleeve_bom=bom_o, thresholds=th
    )
    assert qc_o1.status == "FAIL"
    assert qc_o1.stl_float32_safe is False
    assert qc_o1.failure_reasons == ("STL_FLOAT32_QUANTIZATION_DEGRADATION",)

    v_o2, f_o2 = _make_hollow_cylinder_mesh(r_in=2.5)
    qc_o2 = evaluate_guide_export_package_qc(
        _se3_pts(v_o2, R_o, t_o),
        f_o2,
        embossed_label=_default_label(),
        sleeve_bom=bom_o,
        thresholds=_default_thresholds(max_bore_radius_error_mm=0.00305),
    )
    assert qc_o2.status == "PASS"
    assert qc_o2.stl_float32_safe is True


# --------------------------------------------------------------------------------------------------
# 13. AUDIT_V2156R2 (R4) Regression & Generalization Suite: All 5 Findings (1 P0 | 3 P1 | 1 P2)
# --------------------------------------------------------------------------------------------------
def _make_rim_notch_mesh(notch_h: float) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight single shell with 270-degree bore wall removed over z in [0.0, notch_h]."""
    v_arc, f_arc = _make_annular_arc_mesh(th0_deg=0.0, th1_deg=90.0, n_seg=8, z0=0.0, z1=notch_h)
    v_cyl, f_cyl = _make_hollow_cylinder_mesh(z0=notch_h, z1=6.0, n_theta=32)
    v, f = _merge_meshes([(v_arc, f_arc), (v_cyl, f_cyl)])
    v, inv = np.unique(v.round(12), axis=0, return_inverse=True)
    f = inv.reshape(-1)[f]
    _, ix, c = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    return v, f[ix[c == 1]]


def _make_32to64_transition_through_bore(
    *, z_ext: float = -1.0, at_entry: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight through-bore with exact r=2.5 vertices: 64-gon on [0, 6] + 32-gon transition on exterior."""
    th64 = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    th32 = th64[::2]
    verts: List[List[float]] = []
    for r, z, ths in (
        (5.0, 6.0, th64),
        (5.0, 0.0, th64),
        (5.0, z_ext, th32),
        (2.5, 6.0, th64),
        (2.5, 0.0, th64),
        (2.5, z_ext, th32),
    ):
        for th in ths:
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    o_top, o_mid, o_bot = 0, 64, 128
    i_top, i_mid, i_bot = 160, 224, 288
    faces: List[List[int]] = []
    for k in range(64):
        kn = (k + 1) % 64
        faces.extend(
            [
                [o_mid + k, o_mid + kn, o_top + kn],
                [o_mid + k, o_top + kn, o_top + k],
                [i_mid + k, i_top + kn, i_mid + kn],
                [i_mid + k, i_top + k, i_top + kn],
                [o_top + k, o_top + kn, i_top + kn],
                [o_top + k, i_top + kn, i_top + k],
            ]
        )
    for m in range(32):
        mn = (m + 1) % 32
        k0, k1, k2 = 2 * m, 2 * m + 1, (2 * m + 2) % 64
        faces.extend(
            [
                [o_bot + m, o_bot + mn, o_mid + k1],
                [o_bot + m, o_mid + k1, o_mid + k0],
                [o_bot + mn, o_mid + k2, o_mid + k1],
                [i_bot + m, i_mid + k1, i_bot + mn],
                [i_bot + m, i_mid + k0, i_mid + k1],
                [i_bot + mn, i_mid + k1, i_mid + k2],
                [o_bot + m, i_bot + mn, o_bot + mn],
                [o_bot + m, i_bot + m, i_bot + mn],
            ]
        )
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if at_entry:
        v_arr[:, 2] = 6.0 - v_arr[:, 2]
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


def _make_tapered_exit_through_bore(r_exit: float) -> Tuple[np.ndarray, np.ndarray]:
    """Watertight through-bore: exact r=2.5 on [0, 6], linear taper to r_exit on [-1, 0]."""
    v1, f1 = _make_hollow_cylinder_mesh(z0=0.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=64)
    v2, f2 = _make_hollow_cylinder_mesh(z0=-1.0, z1=0.0, r_in=2.5, r_out=5.0, n_theta=64)
    v2[128:192, :2] *= r_exit / 2.5
    v, f = _merge_meshes([(v1, f1), (v2, f2)])
    v, inv = np.unique(v.round(12), axis=0, return_inverse=True)
    f = inv.reshape(-1)[f]
    _, ix, c = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    return v, f[ix[c == 1]]


def test_31_r4_p0_1_se3_invariance_rim_notch_and_short_bore_1000_to_5000mm():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    R = _rodrigues((2.0, -3.0, 1.0), 0.813)

    # (a) All 4 AUDIT_V2156R2 P0-1 probes MUST remain FAIL at origin AND 1000-5000 mm SE(3)!
    probes = [
        ("short_bore_5.9999", _make_hollow_cylinder_mesh(z0=0.00005, z1=5.99995), (1000.0, 5000.0)),
        ("short_bore_5.9992", _make_hollow_cylinder_mesh(z0=0.0004, z1=5.9996), (1000.0, 5000.0)),
        ("rim_notch_0.00007", _make_rim_notch_mesh(0.00007), (1000.0, 5000.0)),
        ("rim_notch_0.0007", _make_rim_notch_mesh(0.0007), (1000.0, 5000.0)),
    ]
    for name, (vm, fm), shifts in probes:
        q0 = evaluate_guide_export_package_qc(vm, fm, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
        assert q0.is_watertight_manifold is True, name
        assert q0.stl_float32_safe is True, name
        assert q0.status == "FAIL", name
        assert q0.n_open_matched_sleeves == 0, name
        assert q0.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",), name
        assert guide_export_package_diagnostics(q0)["status"] == "FAIL"

        for shift in shifts:
            t_s = np.array([shift, -shift, shift], dtype=np.float64)
            bom_s = [
                _default_bom_entry(
                    entry_lps=_se3_vec(bom0.entry_lps, R, t_s),
                    exit_lps=_se3_vec(bom0.exit_lps, R, t_s),
                )
            ]
            qs = evaluate_guide_export_package_qc(
                _se3_pts(vm, R, t_s), fm, embossed_label=_default_label(), sleeve_bom=bom_s, thresholds=th
            )
            assert qs.is_watertight_manifold is True, (name, shift)
            assert qs.status == "FAIL", (name, shift)
            assert qs.n_open_matched_sleeves == 0, (name, shift)
            assert "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in qs.failure_reasons, (name, shift)
            assert guide_export_package_diagnostics(qs)["status"] == "FAIL"

    # (b) 16x SE(3) 5000 mm valid control: ALL PASS with stl_float32_safe=True and < 1e-10 float64 metric drift!
    v_ok, f_ok = _make_hollow_cylinder_mesh()
    ref = evaluate_guide_export_package_qc(v_ok, f_ok, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
    assert ref.status == "PASS"
    rng = np.random.default_rng(20261217)
    for k in range(16):
        R_k = _rodrigues(rng.normal(size=3), float(rng.uniform(0.1, 2.0 * math.pi - 0.1)))
        t_k = rng.uniform(-5000.0, 5000.0, size=3)
        t_k[k % 3] = 5000.0 if (k % 2 == 0) else -5000.0
        bom_k = [
            _default_bom_entry(
                entry_lps=_se3_vec(bom0.entry_lps, R_k, t_k),
                exit_lps=_se3_vec(bom0.exit_lps, R_k, t_k),
            )
        ]
        qk = evaluate_guide_export_package_qc(
            _se3_pts(v_ok, R_k, t_k), f_ok, embossed_label=_default_label(), sleeve_bom=bom_k, thresholds=th
        )
        assert qk.status == "PASS"
        assert qk.stl_float32_safe is True
        assert abs(qk.mesh_volume_mm3 - ref.mesh_volume_mm3) < 1e-10
        assert abs(qk.max_extent_mm - ref.max_extent_mm) < 1e-10
        assert abs(qk.max_bore_radius_error_mm - ref.max_bore_radius_error_mm) < 1e-10


def test_32_r4_p1_1_detached_180_half_collar_so2_and_se3_invariance():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    R = _rodrigues((2.0, -3.0, 1.0), 0.813)
    t_se3 = np.array([1000.0, -1000.0, 1000.0])
    bom_se3 = [
        _default_bom_entry(
            entry_lps=_se3_vec(bom0.entry_lps, R, t_se3),
            exit_lps=_se3_vec(bom0.exit_lps, R, t_se3),
        )
    ]

    # (a) Exact AUDIT_V2156R2 P1-1 probe: detached 180-deg half-collar at r=12..15 MUST FAIL at ALL SO(2)/SE(3) poses!
    v_180, f_180 = _merge_meshes(
        [
            _make_hollow_cylinder_mesh(r_out=2.7),
            _make_annular_arc_mesh(th0_deg=-90.0, th1_deg=90.0, r_in=12.0, r_out=15.0, z0=0.18, z1=1.68),
        ]
    )
    for deg in range(0, 360, 30):
        Rz = _rodrigues((0.0, 0.0, 1.0), math.radians(deg))
        qz = evaluate_guide_export_package_qc(
            _se3_pts(v_180, Rz, np.zeros(3)), f_180, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
        )
        assert qz.is_watertight_manifold is True
        assert qz.status == "FAIL", f"180-deg collar flip at {deg} deg"
        assert qz.n_open_matched_sleeves == 0
        assert qz.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
        assert guide_export_package_diagnostics(qz)["status"] == "FAIL"

    q_180_se3 = evaluate_guide_export_package_qc(
        _se3_pts(v_180, R, t_se3), f_180, embossed_label=_default_label(), sleeve_bom=bom_se3, thresholds=th
    )
    assert q_180_se3.status == "FAIL"
    assert q_180_se3.n_open_matched_sleeves == 0
    assert q_180_se3.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # (b) Generalization control: detached 160-deg non-enclosing outer arc MUST PASS consistently across SO(2)/SE(3)!
    v_160, f_160 = _merge_meshes(
        [
            _make_hollow_cylinder_mesh(r_out=2.7),
            _make_annular_arc_mesh(th0_deg=-80.0, th1_deg=80.0, r_in=12.0, r_out=15.0, z0=0.18, z1=1.68),
        ]
    )
    for deg in (0, 45, 90, 135, 210, 315):
        Rz = _rodrigues((0.0, 0.0, 1.0), math.radians(deg))
        qz = evaluate_guide_export_package_qc(
            _se3_pts(v_160, Rz, np.zeros(3)), f_160, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th
        )
        assert qz.status == "PASS", f"160-deg control flip at {deg} deg"
    q_160_se3 = evaluate_guide_export_package_qc(
        _se3_pts(v_160, R, t_se3), f_160, embossed_label=_default_label(), sleeve_bom=bom_se3, thresholds=th
    )
    assert q_160_se3.status == "PASS"

    # (c) Sheared 220-deg C-collar also remains FAIL under SE(3) 1000 mm!
    v_ring, f_ring = _make_annular_arc_mesh(th0_deg=-110.0, th1_deg=110.0, r_in=5.0, r_out=6.5, z0=0.0, z1=6.0, n_seg=48)
    v_ring = v_ring.copy()
    v_ring[:, 0] += (v_ring[:, 2] / 6.0) * 10.0
    vs, fs = _merge_meshes([_make_hollow_cylinder_mesh(r_out=2.7), (v_ring, f_ring)])
    qs_se3 = evaluate_guide_export_package_qc(
        _se3_pts(vs, R, t_se3), fs, embossed_label=_default_label(), sleeve_bom=bom_se3, thresholds=th
    )
    assert qs_se3.status == "FAIL"
    assert qs_se3.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)


def test_33_r4_p1_2_single_bore_dyadic_2sites_and_coaxial_validate_step_guard():
    th2 = _default_thresholds(min_bom_sleeve_count=2, max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    R = _rodrigues((2.0, -3.0, 1.0), 0.813)
    t_se3 = np.array([1000.0, -1000.0, 1000.0])

    # (a) Exact AUDIT_V2156R2 P1-2 probe: single coaxial through-bore with vertex ring at p_mid z=6.0
    v_dy, f_dy = _make_layered_bore_mesh([0.0, 5.75, 6.0, 6.25, 12.0], peak=2.5)
    for bom_dy in (
        [
            _default_bom_entry(site_id="FDI-46", entry_lps=(0.0, 0.0, 12.0), exit_lps=(0.0, 0.0, 6.25), sleeve_height_mm=5.75),
            _default_bom_entry(site_id="FDI-47", entry_lps=(0.0, 0.0, 5.75), exit_lps=(0.0, 0.0, 0.0), sleeve_height_mm=5.75),
        ],
        [
            _default_bom_entry(site_id="FDI-46", entry_lps=(0.0, 0.0, 12.0), exit_lps=(0.0, 0.0, 6.25), sleeve_height_mm=5.75),
            _default_bom_entry(site_id="FDI-47", entry_lps=(0.0, 0.0, 0.0), exit_lps=(0.0, 0.0, 5.75), sleeve_height_mm=5.75),
        ],
    ):
        q0 = evaluate_guide_export_package_qc(v_dy, f_dy, embossed_label=_default_label(), sleeve_bom=bom_dy, thresholds=th2)
        assert q0.is_watertight_manifold is True
        assert q0.stl_float32_safe is True
        assert q0.status == "FAIL"
        assert q0.n_open_matched_sleeves == 1
        assert q0.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
        assert guide_export_package_diagnostics(q0)["status"] == "FAIL"

        bom_dy_se3 = [
            _default_bom_entry(
                site_id=b.site_id,
                entry_lps=_se3_vec(b.entry_lps, R, t_se3),
                exit_lps=_se3_vec(b.exit_lps, R, t_se3),
                sleeve_height_mm=b.sleeve_height_mm,
            )
            for b in bom_dy
        ]
        qs = evaluate_guide_export_package_qc(
            _se3_pts(v_dy, R, t_se3), f_dy, embossed_label=_default_label(), sleeve_bom=bom_dy_se3, thresholds=th2
        )
        assert qs.status == "FAIL"
        assert qs.n_open_matched_sleeves == 1
        assert qs.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
        assert guide_export_package_diagnostics(qs)["status"] == "FAIL"

    # (b) Forged QC record claiming 2 open matched bores on gap-separated coaxial axes MUST fail validate() AND Step!
    v2, f2 = _merge_meshes([_make_hollow_cylinder_mesh(), _make_hollow_cylinder_mesh(center_xy=(13.0, 0.0))])
    bom_two = [
        _default_bom_entry(site_id="FDI-46", entry_lps=(0.0, 0.0, 6.0), exit_lps=(0.0, 0.0, 0.0)),
        _default_bom_entry(site_id="FDI-47", entry_lps=(13.0, 0.0, 6.0), exit_lps=(13.0, 0.0, 0.0)),
    ]
    qc_ok = evaluate_guide_export_package_qc(v2, f2, embossed_label=_default_label(), sleeve_bom=bom_two, thresholds=th2)
    assert qc_ok.status == "PASS"

    forged_coax = copy.copy(qc_ok)
    bom_coax_gap = (
        _default_bom_entry(site_id="FDI-46", entry_lps=(0.0, 0.0, 12.0), exit_lps=(0.0, 0.0, 6.25), sleeve_height_mm=5.75),
        _default_bom_entry(site_id="FDI-47", entry_lps=(0.0, 0.0, 5.75), exit_lps=(0.0, 0.0, 0.0), sleeve_height_mm=5.75),
    )
    object.__setattr__(forged_coax, "sleeve_bom", bom_coax_gap)
    with pytest.raises(GuideExportPackageError):
        GuideExportPackageQC.validate(forged_coax)
    with pytest.raises(GuideExportPackageStepError):
        guide_export_package_diagnostics(forged_coax)


def test_34_r4_p1_3_unstructured_and_tapered_through_bore_vs_blind_pinhole_and_cross_arch():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    bom0 = _default_bom_entry()
    R = _rodrigues((2.0, -3.0, 1.0), 0.813)

    # (a) Exact AUDIT_V2156R2 P1-3 probes: 32-to-64 exact-radius exit, coronal entry, and 2.495 exit taper MUST PASS!
    valid_probes = [
        ("exact_r2.5_32to64_exit", _make_32to64_transition_through_bore(z_ext=-1.0, at_entry=False), (1000.0, 5000.0)),
        ("exact_r2.5_32to64_entry", _make_32to64_transition_through_bore(z_ext=-1.0, at_entry=True), (1000.0,)),
        ("through_taper_2.495_exit", _make_tapered_exit_through_bore(2.495), (1000.0, 5000.0)),
    ]
    for name, (vm, fm), shifts in valid_probes:
        q0 = evaluate_guide_export_package_qc(vm, fm, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
        assert q0.is_watertight_manifold is True, name
        assert q0.stl_float32_safe is True, name
        assert q0.status == "PASS", (name, q0.failure_reasons)
        assert q0.n_open_matched_sleeves == 1, name
        assert guide_export_package_diagnostics(q0)["status"] == "PASS"

        for shift in shifts:
            t_s = np.array([shift, -shift, shift], dtype=np.float64)
            bom_s = [
                _default_bom_entry(
                    entry_lps=_se3_vec(bom0.entry_lps, R, t_s),
                    exit_lps=_se3_vec(bom0.exit_lps, R, t_s),
                )
            ]
            qs = evaluate_guide_export_package_qc(
                _se3_pts(vm, R, t_s), fm, embossed_label=_default_label(), sleeve_bom=bom_s, thresholds=th
            )
            assert qs.status == "PASS", (name, shift, qs.failure_reasons)
            assert qs.stl_float32_safe is True, (name, shift)
            assert abs(qs.max_bore_radius_error_mm - q0.max_bore_radius_error_mm) < 1e-10
            assert guide_export_package_diagnostics(qs)["status"] == "PASS"

    # (b) Over-constricted exit taper (r=2.40 < exp_r - max_bore_err_thr = 2.45) MUST FAIL!
    v_con, f_con = _make_tapered_exit_through_bore(2.40)
    t_1k = np.array([1000.0, -1000.0, 1000.0])
    bom_1k = [
        _default_bom_entry(
            entry_lps=_se3_vec(bom0.entry_lps, R, t_1k),
            exit_lps=_se3_vec(bom0.exit_lps, R, t_1k),
        )
    ]
    for vm_c, bom_c in ((v_con, [bom0]), (_se3_pts(v_con, R, t_1k), bom_1k)):
        qc_c = evaluate_guide_export_package_qc(vm_c, f_con, embossed_label=_default_label(), sleeve_bom=bom_c, thresholds=th)
        assert qc_c.status == "FAIL"
        assert qc_c.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

    # (c) Distant cross-arch anatomy (z in [-22, -18], off centerline at x in [1.5, 5.0]) is NOT spuriously hit!
    v_arch, f_arch = _merge_meshes(
        [_make_hollow_cylinder_mesh(), _make_box_mesh(1.5, 5.0, -1.0, 1.0, -22.0, -18.0)]
    )
    q_arch = evaluate_guide_export_package_qc(v_arch, f_arch, embossed_label=_default_label(), sleeve_bom=[bom0], thresholds=th)
    q_arch_se3 = evaluate_guide_export_package_qc(
        _se3_pts(v_arch, R, t_1k), f_arch, embossed_label=_default_label(), sleeve_bom=bom_1k, thresholds=th
    )
    assert q_arch.status == "PASS" and q_arch_se3.status == "PASS"
    assert abs(q_arch.max_bore_radius_error_mm - q_arch_se3.max_bore_radius_error_mm) < 1e-11


def test_35_r4_p2_1_unconditional_f4_recheck_sloped_rim_and_clearance_crossings():
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)

    # (a) Exact AUDIT_V2156R2 P2-1 sloped-rim probe: z_base=5000.00045, dz_band=0.001, flared 2.50 -> 2.597
    for dz_band in (0.001, 0.0002):
        z_base = 5000.00045
        v_bot, f_bot = _make_hollow_cylinder_mesh(z0=z_base - dz_band, z1=z_base + dz_band, r_in=2.5, r_out=5.0, n_theta=64)
        v_bot[128:192, :2] *= 2.597 / 2.5
        v_top, f_top = _make_hollow_cylinder_mesh(z0=z_base + dz_band, z1=z_base + 6.0, r_in=2.5, r_out=5.0, n_theta=64)
        v_sr, f_sr = _merge_meshes([(v_bot, f_bot), (v_top, f_top)])
        v_sr, inv = np.unique(v_sr.round(12), axis=0, return_inverse=True)
        f_sr = inv.reshape(-1)[f_sr]
        _, ix, c = np.unique(np.sort(f_sr, axis=1), axis=0, return_index=True, return_counts=True)
        f_sr = f_sr[ix[c == 1]]
        bom_sr = [_default_bom_entry(entry_lps=(0.0, 0.0, z_base + 6.0), exit_lps=(0.0, 0.0, z_base))]

        q_src = evaluate_guide_export_package_qc(
            v_sr, f_sr, embossed_label=_default_label(), sleeve_bom=bom_sr, thresholds=th
        )
        assert q_src.is_watertight_manifold is True
        assert q_src.stl_float32_safe is False
        assert q_src.status == "FAIL"
        assert q_src.failure_reasons == ("STL_FLOAT32_QUANTIZATION_DEGRADATION",)
        assert guide_export_package_diagnostics(q_src)["status"] == "FAIL"

        q_f32 = evaluate_guide_export_package_qc(
            v_sr.astype("<f4").astype(np.float64),
            f_sr,
            embossed_label=_default_label(),
            sleeve_bom=bom_sr,
            thresholds=th,
        )
        assert q_f32.stl_float32_safe is True
        assert q_f32.status == "FAIL"
        assert "SLEEVE_BORE_RADIUS_MISMATCH" in q_f32.failure_reasons or "SLEEVE_BORE_MISSING_OR_OBSTRUCTED" in q_f32.failure_reasons

    # (b) Exact AUDIT_V2156R2 P2-1 clearance probe: err << max_br_thr, yet <f4 shifts adjacent exit box inside r_clear_ext!
    cx = 5000.00025
    r_in_c = 2.4995
    r_min_c = r_in_c * math.cos(math.pi / 64.0)
    r_clr_ext = 2.45 - 1e-5 * max(1.0, r_min_c)
    x_box = cx + r_clr_ext + 5e-5
    assert float(np.float32(x_box)) < cx + r_clr_ext
    v_ch, f_ch = _make_hollow_cylinder_mesh(center_xy=(cx, 5000.0), z0=0.0, z1=6.0, r_in=r_in_c, r_out=5.0, n_theta=64)
    v_cb, f_cb = _make_box_mesh(x_box, x_box + 2.0, 4999.5, 5000.5, -1.0, -0.2)
    v_cl, f_cl = _merge_meshes([(v_ch, f_ch), (v_cb, f_cb)])
    bom_cl = [_default_bom_entry(entry_lps=(cx, 5000.0, 6.0), exit_lps=(cx, 5000.0, 0.0))]

    q_cl_src = evaluate_guide_export_package_qc(
        v_cl, f_cl, embossed_label=_default_label(), sleeve_bom=bom_cl, thresholds=th
    )
    assert q_cl_src.is_watertight_manifold is True
    assert q_cl_src.stl_float32_safe is False
    assert q_cl_src.status == "FAIL"
    assert q_cl_src.failure_reasons == ("STL_FLOAT32_QUANTIZATION_DEGRADATION",)
    assert q_cl_src.max_bore_radius_error_mm < 0.005
    assert guide_export_package_diagnostics(q_cl_src)["status"] == "FAIL"

    q_cl_f32 = evaluate_guide_export_package_qc(
        v_cl.astype("<f4").astype(np.float64),
        f_cl,
        embossed_label=_default_label(),
        sleeve_bom=bom_cl,
        thresholds=th,
    )
    assert q_cl_f32.stl_float32_safe is True
    assert q_cl_f32.status == "FAIL"
    assert q_cl_f32.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
    assert guide_export_package_diagnostics(q_cl_f32)["status"] == "FAIL"


@pytest.mark.parametrize("shift, d, reverse", [
    (0.0, 6.05, False), (1000.0, 6.05, False), (5000.0, 6.05, False), (5000.0, 14.05, True),
])
def test_36_r5_continuous_exit_pinhole_vs_disconnected_cross_arch(shift, d, reverse):
    v, f = _make_layered_bore_mesh([-d - 0.30, -d - 0.05, -d, 0.0, 6.0], peak=2.5)
    inner = (v[:, 2] < -d) & (np.linalg.norm(v[:, :2], axis=1) < 3.0)
    pinhole = v.copy()
    pinhole[inner, :2] *= 0.05 / 2.5
    R = _rodrigues((2.0, -3.0, 1.0), 0.813) if shift else np.eye(3)
    t = np.array([shift, -shift, shift])
    bom = _default_bom_entry(
        entry_lps=_se3_vec((0.0, 0.0, 0.0 if reverse else 6.0), R, t),
        exit_lps=_se3_vec((0.0, 0.0, 6.0 if reverse else 0.0), R, t),
    )

    def check(vertices, faces):
        qc = evaluate_guide_export_package_qc(
            _se3_pts(vertices, R, t), faces, embossed_label=_default_label(), sleeve_bom=[bom],
            thresholds=_default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0),
        )
        assert qc.is_watertight_manifold and qc.n_self_intersections == 0
        assert guide_export_package_diagnostics(qc)["status"] == qc.status
        return qc

    blocked = check(pinhole, f)
    assert blocked.status == "FAIL"
    assert blocked.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
    assert blocked.n_open_matched_sleeves == 0

    # Same long tunnel, now open, with an off-axis obstruction beyond the free gap.
    clear = check(*_merge_meshes([(v, f), _make_box_mesh(1.5, 5.0, -1.0, 1.0, -22.0, -18.0)]))
    assert clear.status == "PASS" and clear.n_open_matched_sleeves == 1
    assert clear.max_bore_radius_error_mm == pytest.approx(2.5 * (1.0 - math.cos(math.pi / 32)), abs=1e-10)


@pytest.mark.parametrize("radius, safe", [(2.65, False), (2.62, True)])
def test_37_r5_float32_flare_enters_sleeve_inside_rim_allowance(radius, safe):
    v, f = _make_tapered_exit_through_bore(radius)
    z = 5000.0003
    v[v[:, 2] < 0.0, 2] *= 0.0005
    v[:, 2] += z
    bom = _default_bom_entry(entry_lps=(0.0, 0.0, z + 6.0), exit_lps=(0.0, 0.0, z))

    def check(vertices):
        qc = evaluate_guide_export_package_qc(
            vertices, f, embossed_label=_default_label(), sleeve_bom=[bom],
            thresholds=_default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0),
        )
        assert qc.is_watertight_manifold and qc.n_self_intersections == 0
        assert qc.status == guide_export_package_diagnostics(qc)["status"] == ("PASS" if safe else "FAIL")
        return qc

    rounded = check(v.astype("<f4").astype(np.float64))
    assert rounded.failure_reasons == (() if safe else ("SLEEVE_BORE_RADIUS_MISMATCH",))
    assert rounded.max_bore_radius_error_mm == pytest.approx(0.04627208 if safe else 0.05784006, abs=1e-7)
    source = check(v)
    assert source.stl_float32_safe is safe
    assert source.failure_reasons == (() if safe else ("STL_FLOAT32_QUANTIZATION_DEGRADATION",))
    assert source.max_bore_radius_error_mm == pytest.approx(2.5 * (1.0 - math.cos(math.pi / 64)), abs=1e-10)


# --------------------------------------------------------------------------------------------------
# 15. AUDIT_V2156R4 (R6) Regression & Generalization Suite: Lateral Window Exit & Stepped Counterbore
# --------------------------------------------------------------------------------------------------
def _weld_watertight_parts(parts: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    v, f = _merge_meshes(parts)
    v, inv = np.unique(v.round(12), axis=0, return_inverse=True)
    f = inv.reshape(-1)[f]
    _, ix, c = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    return v, f[ix[c == 1]]


@pytest.mark.parametrize("d", [6.05, 8.0, 12.0])
def test_38_r6_p0_1_lateral_window_exit_tunnel_pinhole_vs_cross_arch_controls(d: float):
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    R_rot = _rodrigues((2.0, -3.0, 1.0), 0.813)
    exp_err32 = 2.5 * (1.0 - math.cos(math.pi / 32.0))

    # (a) Exact AUDIT_V2156R4 P0-1 probe (270-deg window in z in [-2.0, -1.0]) + narrow 11.25-deg (31/32) port
    v_w270, f_w270 = _make_layered_bore_mesh([-d - 0.30, -d - 0.05, -d, -2.0, -1.0, 6.0])
    v_w270_pin = v_w270.copy()
    in_270 = (v_w270_pin[:, 2] < -d - 0.10) & (np.linalg.norm(v_w270_pin[:, :2], axis=1) < 3.0)
    v_w270_pin[in_270, :2] *= 0.05 / 2.5

    v_w11, f_w11 = _weld_watertight_parts(
        [
            _make_hollow_cylinder_mesh(z0=-d - 0.30, z1=-d - 0.05, n_theta=32),
            _make_hollow_cylinder_mesh(z0=-d - 0.05, z1=-d, n_theta=32),
            _make_hollow_cylinder_mesh(z0=-d, z1=-2.0, n_theta=32),
            _make_annular_arc_mesh(th0_deg=0.0, th1_deg=348.75, n_seg=31, z0=-2.0, z1=-1.0),
            _make_hollow_cylinder_mesh(z0=-1.0, z1=6.0, n_theta=32),
        ]
    )
    v_w11_pin = v_w11.copy()
    in_11 = (v_w11_pin[:, 2] < -d - 0.10) & (np.linalg.norm(v_w11_pin[:, :2], axis=1) < 3.0)
    v_w11_pin[in_11, :2] *= 0.05 / 2.5

    cross_box = _make_box_mesh(1.5, 5.0, -1.0, 1.0, -25.0, -21.0)
    v_ctrl270, f_ctrl270 = _merge_meshes([(v_w270, f_w270), cross_box])
    v_ctrl11, f_ctrl11 = _merge_meshes([(v_w11, f_w11), cross_box])

    for shift in (0.0, 1000.0, 5000.0):
        R = R_rot if shift else np.eye(3, dtype=np.float64)
        t = np.array([shift, -shift, shift], dtype=np.float64)
        bom = [
            _default_bom_entry(
                entry_lps=_se3_vec((0.0, 0.0, 6.0), R, t),
                exit_lps=_se3_vec((0.0, 0.0, 0.0), R, t),
            )
        ]
        for vm_bad, fm_bad in ((v_w270_pin, f_w270), (v_w11_pin, f_w11)):
            qc_bad = evaluate_guide_export_package_qc(
                _se3_pts(vm_bad, R, t), fm_bad, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
            )
            assert qc_bad.is_watertight_manifold and qc_bad.n_self_intersections == 0
            assert qc_bad.status == "FAIL"
            assert qc_bad.n_open_matched_sleeves == 0
            assert qc_bad.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)
            assert guide_export_package_diagnostics(qc_bad)["status"] == "FAIL"

        for vm_ok, fm_ok in ((v_ctrl270, f_ctrl270), (v_ctrl11, f_ctrl11)):
            qc_ok = evaluate_guide_export_package_qc(
                _se3_pts(vm_ok, R, t), fm_ok, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
            )
            assert qc_ok.is_watertight_manifold and qc_ok.n_self_intersections == 0
            assert qc_ok.stl_float32_safe is True
            assert qc_ok.status == "PASS" and qc_ok.n_open_matched_sleeves == 1
            assert qc_ok.max_bore_radius_error_mm == pytest.approx(exp_err32, abs=1e-10)
            assert guide_export_package_diagnostics(qc_ok)["status"] == "PASS"

    # (b) Reversed-axis / coronal-entry windowed pinhole & single-shell connected U-arch cross-arch control (z in [-25, -21])
    if d == 8.0:
        t5 = np.array([5000.0, -5000.0, 5000.0], dtype=np.float64)
        bom_rev = [
            _default_bom_entry(
                entry_lps=_se3_vec((0.0, 0.0, 0.0), R_rot, t5),
                exit_lps=_se3_vec((0.0, 0.0, 6.0), R_rot, t5),
            )
        ]
        qc_rev = evaluate_guide_export_package_qc(
            _se3_pts(v_w11_pin, R_rot, t5), f_w11, embossed_label=_default_label(), sleeve_bom=bom_rev, thresholds=th
        )
        assert qc_rev.status == "FAIL" and qc_rev.failure_reasons == ("SLEEVE_BORE_MISSING_OR_OBSTRUCTED",)

        v_uarch, f_uarch = _weld_watertight_parts(
            [
                _make_hollow_cylinder_mesh(z0=-3.0, z1=-2.0, r_in=2.5, r_out=5.0, n_theta=32),
                _make_annular_arc_mesh(th0_deg=0.0, th1_deg=90.0, n_seg=8, r_in=2.5, r_out=5.0, z0=-2.0, z1=-1.0),
                _make_hollow_cylinder_mesh(z0=-1.0, z1=2.0, r_in=2.5, r_out=5.0, n_theta=32),
                _make_hollow_cylinder_mesh(z0=2.0, z1=4.0, r_in=2.5, r_out=5.0, n_theta=32),
                _make_hollow_cylinder_mesh(z0=4.0, z1=6.0, r_in=2.5, r_out=5.0, n_theta=32),
                _make_annular_arc_mesh(th0_deg=0.0, th1_deg=45.0, n_seg=4, r_in=5.0, r_out=11.0, z0=2.0, z1=4.0),
                _make_annular_arc_mesh(th0_deg=0.0, th1_deg=45.0, n_seg=4, r_in=11.0, r_out=14.0, z0=2.0, z1=4.0),
                _make_annular_arc_mesh(th0_deg=0.0, th1_deg=45.0, n_seg=4, r_in=11.0, r_out=14.0, z0=-21.0, z1=2.0),
                _make_annular_arc_mesh(th0_deg=0.0, th1_deg=45.0, n_seg=4, r_in=11.0, r_out=14.0, z0=-25.0, z1=-21.0),
                _make_annular_arc_mesh(th0_deg=0.0, th1_deg=45.0, n_seg=4, r_in=1.8, r_out=11.0, z0=-25.0, z1=-21.0),
            ]
        )
        for shift in (0.0, 5000.0):
            R = R_rot if shift else np.eye(3, dtype=np.float64)
            t = np.array([shift, -shift, shift], dtype=np.float64)
            bom_u = [
                _default_bom_entry(
                    entry_lps=_se3_vec((0.0, 0.0, 6.0), R, t),
                    exit_lps=_se3_vec((0.0, 0.0, 0.0), R, t),
                )
            ]
            qc_u = evaluate_guide_export_package_qc(
                _se3_pts(v_uarch, R, t), f_uarch, embossed_label=_default_label(), sleeve_bom=bom_u, thresholds=th
            )
            assert qc_u.is_watertight_manifold and qc_u.n_self_intersections == 0
            assert qc_u.status == "PASS" and qc_u.n_open_matched_sleeves == 1
            assert guide_export_package_diagnostics(qc_u)["status"] == "PASS"


@pytest.mark.parametrize("r_cb, safe, exp_f32_err", [(2.65, False, 0.15000010), (2.54, True, 0.04000012)])
def test_39_r6_p2_1_stepped_counterbore_flat_shoulder_float32_quantization(
    r_cb: float, safe: bool, exp_f32_err: float
):
    th = _default_thresholds(max_mesh_volume_mm3=50000.0, max_bbox_extent_mm=200.0)
    exp_src_err = 2.5 * (1.0 - math.cos(math.pi / 64.0))

    # (a) Exact AUDIT_V2156R4 P2-1 apical-exit stepped counterbore (zs=5000.00028 rounds to 5000.00048828125 > z=5000.0003)
    z, zs = 5000.0003, 5000.00028
    v, f = _merge_meshes(
        [
            _make_hollow_cylinder_mesh(z0=z - 0.5, z1=zs, r_in=r_cb, r_out=5.0, n_theta=64),
            _make_hollow_cylinder_mesh(z0=zs, z1=z + 6.0, r_in=r_cb, r_out=5.0, n_theta=64),
            _make_hollow_cylinder_mesh(z0=zs, z1=z + 6.0, r_in=2.50, r_out=r_cb, n_theta=64),
        ]
    )
    v, inv = np.unique(v, axis=0, return_inverse=True)
    f = inv.reshape(-1)[f]
    _, ix, c = np.unique(np.sort(f, axis=1), axis=0, return_index=True, return_counts=True)
    f = f[ix[c == 1]]
    bom = [_default_bom_entry(entry_lps=(0.0, 0.0, z + 6.0), exit_lps=(0.0, 0.0, z))]

    qc_src = evaluate_guide_export_package_qc(v, f, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th)
    assert qc_src.is_watertight_manifold and qc_src.n_self_intersections == 0
    assert qc_src.stl_float32_safe is safe
    assert qc_src.status == ("PASS" if safe else "FAIL")
    assert qc_src.failure_reasons == (() if safe else ("STL_FLOAT32_QUANTIZATION_DEGRADATION",))
    assert qc_src.max_bore_radius_error_mm == pytest.approx(exp_src_err, abs=1e-10)
    assert guide_export_package_diagnostics(qc_src)["status"] == qc_src.status

    qc_f32 = evaluate_guide_export_package_qc(
        v.astype("<f4").astype(np.float64), f, embossed_label=_default_label(), sleeve_bom=bom, thresholds=th
    )
    assert qc_f32.is_watertight_manifold and qc_f32.n_self_intersections == 0
    assert qc_f32.status == ("PASS" if safe else "FAIL")
    assert qc_f32.failure_reasons == (() if safe else ("SLEEVE_BORE_RADIUS_MISMATCH",))
    assert qc_f32.max_bore_radius_error_mm == pytest.approx(exp_f32_err, abs=1e-7)
    assert guide_export_package_diagnostics(qc_f32)["status"] == qc_f32.status

    # (b) Generalization: coronal-entry stepped counterbore (zse=5000.00072 -> 5000.00048828125 < ze=5000.0007)
    #     AND oblique 5000 mm rotated stepped counterbore!
    ze, zse = 5000.0007, 5000.00072
    v_en, f_en = _merge_meshes(
        [
            _make_hollow_cylinder_mesh(z0=ze - 6.0, z1=zse, r_in=r_cb, r_out=5.0, n_theta=64),
            _make_hollow_cylinder_mesh(z0=ze - 6.0, z1=zse, r_in=2.50, r_out=r_cb, n_theta=64),
            _make_hollow_cylinder_mesh(z0=zse, z1=ze + 0.5, r_in=r_cb, r_out=5.0, n_theta=64),
        ]
    )
    v_en, inv_e = np.unique(v_en, axis=0, return_inverse=True)
    f_en = inv_e.reshape(-1)[f_en]
    _, ix_e, c_e = np.unique(np.sort(f_en, axis=1), axis=0, return_index=True, return_counts=True)
    f_en = f_en[ix_e[c_e == 1]]
    bom_en = [_default_bom_entry(entry_lps=(0.0, 0.0, ze), exit_lps=(0.0, 0.0, ze - 6.0))]
    qc_en = evaluate_guide_export_package_qc(v_en, f_en, embossed_label=_default_label(), sleeve_bom=bom_en, thresholds=th)
    assert qc_en.stl_float32_safe is safe and qc_en.status == ("PASS" if safe else "FAIL")
    assert qc_en.failure_reasons == (() if safe else ("STL_FLOAT32_QUANTIZATION_DEGRADATION",))

    R_o = _rodrigues((2.0, -3.0, 1.0), 0.813)
    t_o = np.array([5000.0, -5000.0, 5000.0], dtype=np.float64)
    v_loc = v.copy()
    v_loc[:, 2] -= z
    bom_o = [
        _default_bom_entry(
            entry_lps=_se3_vec((0.0, 0.0, 6.0), R_o, t_o),
            exit_lps=_se3_vec((0.0, 0.0, 0.0), R_o, t_o),
        )
    ]
    qc_ob = evaluate_guide_export_package_qc(
        _se3_pts(v_loc, R_o, t_o), f, embossed_label=_default_label(), sleeve_bom=bom_o, thresholds=th
    )
    assert qc_ob.is_watertight_manifold and qc_ob.n_self_intersections == 0
    assert qc_ob.stl_float32_safe is safe and qc_ob.status == ("PASS" if safe else "FAIL")
    assert qc_ob.failure_reasons == (() if safe else ("STL_FLOAT32_QUANTIZATION_DEGRADATION",))
    assert guide_export_package_diagnostics(qc_ob)["status"] == qc_ob.status
