"""V2-156 (BSP-M6-12): Comprehensive analytical, adversarial, SE(3) 1000 mm,
float32 STL quantization, tamper-resistance & real clinical bundle tests for
Surgical Guide STL Print-Export Package Integrity, Embossed Tag Legibility & Sleeve-BOM QC.
"""
from __future__ import annotations

from collections import UserList
import copy
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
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
from ivn.review import ReviewGraph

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

    # Scale-aware ULP boundary: exact measured == threshold PASSES even under SE(3) 1000 mm!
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
    assert qc_bnd.status == "PASS"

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
