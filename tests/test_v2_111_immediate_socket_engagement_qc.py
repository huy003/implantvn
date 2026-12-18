"""V2-111 (BSP-M5-03 / BSP-M5-04): Tests for Immediate Extraction Socket Engagement QC."""
from __future__ import annotations

from collections import UserList, deque
import copy
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Tuple
import unicodedata

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SLICER_LIB = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB))

from ivn.case_store import _CASE_ID_MATCH_TAGS, _FORBIDDEN_IDENTIFIER_TAGS
from ivn.review import Artifact, ReviewGraph
from ivn.socket_engagement_qc import (
    ImmediateSocketEngagementQC,
    SOCKET_ENGAGEMENT_FAILURE_REASONS,
    SocketEngagementError,
    SocketEngagementThresholds,
    SocketImplantSpec,
    evaluate_immediate_socket_engagement_qc,
)
from ImplantVNLib.logic.real_sample import load_real_bundle
from ImplantVNLib.logic.socket_engagement_step import (
    SocketEngagementStepError,
    immediate_socket_engagement_diagnostics,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate


# --------------------------------------------------------------------------- helpers


def _make_standard_thresholds(
    *,
    min_apical: float = 4.0,
    min_deg: float = 270.0,
    max_gap: float = 2.0,
    min_plate: float = 1.5,
    min_palatal: float = 0.6,
) -> SocketEngagementThresholds:
    return SocketEngagementThresholds(
        min_apical_engagement_mm=min_apical,
        min_circumferential_contact_deg=min_deg,
        max_ungrafted_jumping_gap_mm=max_gap,
        min_buccal_plate_mm=min_plate,
        min_palatal_engagement_fraction=min_palatal,
    )


def _make_analytical_socket_phantom(
    *,
    spacing_mm: float = 0.25,
    # Wave20 SE-1: mesiodistal bone widened (-6, 6) -> (-7.5, 7.5) so the +-90 deg buccal-half plate rays
    # see a 3.0 mm wall past the 9 mm socket void instead of the legacy 1.5 mm box-edge artifact.
    bone_x: Tuple[float, float] = (-7.5, 7.5),
    bone_y: Tuple[float, float] = (-6.0, 5.0),
    bone_z: Tuple[float, float] = (0.0, 14.0),
    void_x: Tuple[float, float] = (-4.5, 4.5),
    void_y: Tuple[float, float] = (0.5, 3.0),
    void_z: Tuple[float, float] = (0.0, 6.0),
    include_void: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Dựng phantom hốc nhổ giải tích với mặt biên ô voxel trùng khít mốc 0.25 mm (0 sai số lượng tử)."""
    s = float(spacing_mm)
    nx, ny, nz = 80, 80, 72
    # Voxel i chiếm [x0 + i*s, x0 + (i+1)*s) khi tâm voxel i là x0 + (i+0.5)*s
    x0, y0, z0 = -10.0, -10.0, -2.0
    origin = np.array([x0 + 0.5 * s, y0 + 0.5 * s, z0 + 0.5 * s], dtype=np.float64)
    spacing = np.array([s, s, s], dtype=np.float64)
    direction = np.eye(3, dtype=np.float64)

    xs = origin[0] + np.arange(nx, dtype=np.float64) * s
    ys = origin[1] + np.arange(ny, dtype=np.float64) * s
    zs = origin[2] + np.arange(nz, dtype=np.float64) * s
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")

    bone = (
        (xx >= bone_x[0]) & (xx < bone_x[1])
        & (yy >= bone_y[0]) & (yy < bone_y[1])
        & (zz >= bone_z[0]) & (zz < bone_z[1])
    )
    if include_void:
        void = (
            (xx >= void_x[0]) & (xx < void_x[1])
            & (yy >= void_y[0]) & (yy < void_y[1])
            & (zz >= void_z[0]) & (zz < void_z[1])
        )
    else:
        void = np.zeros_like(bone, dtype=bool)
    return bone, void, origin, spacing, direction


def _make_standard_spec(
    *,
    site_id: str = "IMP-46",
    length_mm: float = 10.0,
    diameter_mm: float = 4.0,
    collar_diameter_mm: float | None = None,
    collar_height_mm: float = 0.0,
) -> SocketImplantSpec:
    return SocketImplantSpec(
        site_id=site_id,
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        buccal_dir_lps=(0.0, 1.0, 0.0),
        implant_diameter_mm=diameter_mm,
        implant_length_mm=length_mm,
        collar_diameter_mm=collar_diameter_mm,
        collar_height_mm=collar_height_mm,
    )


def _rotation_matrix(axis: Tuple[float, float, float], angle_deg: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    th = math.radians(angle_deg)
    c, s = math.cos(th), math.sin(th)
    ux, uy, uz = float(u[0]), float(u[1]), float(u[2])
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    R = c * np.eye(3) + s * K + (1.0 - c) * np.outer(u, u)
    assert abs(float(np.linalg.det(R)) - 1.0) < 1e-12
    return R


# --------------------------------------------------------------------------- 1. Analytical clinical cases


def test_certified_full_engagement_immediate_socket_passes_analytically() -> None:
    # Bone y in [-6, 5], void y in [0.5, 3.0], z in [0, 6]; implant r=2, L=10 ->
    # apical engagement = 10 - 6 = 4.0 mm exact;
    # min buccal plate (at theta=0 deg) = 5.0 - 3.0 = 2.0 mm exact;
    # max buccal gap (at theta=30 deg) = 3.0 / cos(30 deg) - 2.0 = 1.4641016... mm exact;
    # palatal sector (+/-45 deg around -Y) = 1.0 exact.
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    spec = _make_standard_spec(site_id="IMP-46", length_mm=10.0, diameter_mm=4.0)
    thr = _make_standard_thresholds()

    res = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
        n_angles=36,
        n_depths=32,
        probe_max_mm=6.0,
    )
    expected_max_gap = 3.0 / math.cos(math.radians(30.0)) - 2.0
    assert res.status == "PASS"
    assert res.passed is True
    assert res.failure_reasons == ()
    assert res.graft_recommended_for_jumping_gap is False
    assert res.apex_fenestration_detected is False
    assert abs(res.apical_engagement_mm - 4.0) < 1e-9
    assert abs(res.min_buccal_plate_mm - 2.0) < 1e-9
    assert abs(res.buccal_jumping_gap_mm - expected_max_gap) < 1e-9
    assert abs(res.palatal_engagement_fraction - 1.0) < 1e-9
    assert res.evidence_tier == "ESTIMATED"
    assert res.review_mode == "draft_ai"
    assert res.requires_doctor_confirmation is True


def test_uncertified_bone_geometry_always_returns_unknown_fail_closed() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    spec = _make_standard_spec()
    thr = _make_standard_thresholds()

    # Even when all geometry passes, bone_geometry_certified=False MUST return UNKNOWN
    res_pass_geom = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=False,
    )
    assert res_pass_geom.status == "UNKNOWN"
    assert res_pass_geom.passed is False
    assert res_pass_geom.failure_reasons == ("BONE_GEOMETRY_UNCERTIFIED",)
    assert abs(res_pass_geom.apical_engagement_mm - 4.0) < 1e-9

    # Even when geometry would FAIL (thin plate + fenestration), uncertified remains UNKNOWN
    spec_long = _make_standard_spec(length_mm=16.0)
    res_fail_geom = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec_long,
        thresholds=thr,
        bone_geometry_certified=False,
    )
    assert res_fail_geom.status == "UNKNOWN"
    assert res_fail_geom.passed is False
    assert res_fail_geom.failure_reasons == ("BONE_GEOMETRY_UNCERTIFIED",)
    assert res_fail_geom.apex_fenestration_detected is True


def test_insufficient_apical_engagement_fails_and_coronal_bridge_does_not_inflate() -> None:
    # Socket void reaches z = 7.5 mm on 10 mm implant -> apical engagement = 2.5 mm < 4.0 mm
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(void_z=(0.0, 7.5))
    spec = _make_standard_spec(length_mm=10.0)
    thr = _make_standard_thresholds(min_apical=4.0)

    res = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res.status == "FAIL"
    assert res.passed is False
    assert "APICAL_ENGAGEMENT_INSUFFICIENT" in res.failure_reasons
    assert abs(res.apical_engagement_mm - 2.5) < 1e-9

    # Coronal native bone bridge z in [0, 2.0] above socket void z in [2.0, 7.5] MUST NOT inflate apical engagement!
    bone2, void2, origin2, spacing2, direction2 = _make_analytical_socket_phantom(void_z=(2.0, 7.5))
    res2 = evaluate_immediate_socket_engagement_qc(
        bone2, void2, origin2, spacing2, direction2, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res2.status == "FAIL"
    assert "APICAL_ENGAGEMENT_INSUFFICIENT" in res2.failure_reasons
    assert abs(res2.apical_engagement_mm - 2.5) < 1e-9


def test_wide_buccal_jumping_gap_flags_graft_and_fails() -> None:
    # Buccal socket void y in [0.5, 4.5], outer bone y = 6.5 -> gap(0 deg)=2.5 mm > 2.0 mm, plate=2.0 mm
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        bone_y=(-6.0, 6.5),
        void_y=(0.5, 4.5),
        void_z=(0.0, 6.0),
    )
    spec = _make_standard_spec()
    thr = _make_standard_thresholds(max_gap=2.0, min_plate=1.5)

    res = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
        probe_max_mm=7.0,
    )
    assert res.status == "FAIL"
    assert res.graft_recommended_for_jumping_gap is True
    assert res.failure_reasons == ("JUMPING_GAP_REQUIRES_GRAFT",)
    assert res.buccal_jumping_gap_mm > 2.5
    assert abs(res.min_buccal_plate_mm - 2.0) < 1e-9


def test_direct_buccal_contact_has_zero_jumping_gap() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        bone_y=(-6.0, 5.0),
        include_void=False,
    )
    spec = _make_standard_spec()
    thr = _make_standard_thresholds(max_gap=2.0, min_plate=1.5)

    res = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res.status == "PASS"
    assert abs(res.buccal_jumping_gap_mm - 0.0) < 1e-12
    assert abs(res.min_buccal_plate_mm - 3.0) < 1e-9
    assert abs(res.apical_engagement_mm - 10.0) < 1e-9
    assert res.graft_recommended_for_jumping_gap is False


def test_thin_buccal_plate_and_1voxel_plate_and_dehiscence_caught_without_blind_spots() -> None:
    # 0.5 mm thin buccal plate: void_y=(0.5, 3.0), bone_y=(-6.0, 3.5) -> plate = 0.5 mm < 1.5 mm
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        bone_y=(-6.0, 3.5),
        void_y=(0.5, 3.0),
    )
    spec = _make_standard_spec()
    thr = _make_standard_thresholds(min_plate=1.5)

    res = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res.status == "FAIL"
    assert "BUCCAL_PLATE_THIN_OR_DEHISCENCE" in res.failure_reasons
    assert abs(res.min_buccal_plate_mm - 0.5) < 1e-9

    # 1-voxel (0.25 mm) ultra-thin buccal plate: continuous DDA never misses it
    bone_1v, void_1v, origin_1v, spacing_1v, dir_1v = _make_analytical_socket_phantom(
        bone_y=(-6.0, 3.25),
        void_y=(0.5, 3.0),
    )
    res_1v = evaluate_immediate_socket_engagement_qc(
        bone_1v, void_1v, origin_1v, spacing_1v, dir_1v, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res_1v.status == "FAIL"
    assert abs(res_1v.min_buccal_plate_mm - 0.25) < 1e-9

    # Complete coronal buccal dehiscence (no buccal plate outside socket void) -> plate == 0.0
    bone_deh, void_deh, origin_deh, spacing_deh, dir_deh = _make_analytical_socket_phantom(
        bone_y=(-6.0, 3.0),
        void_y=(0.5, 3.0),
    )
    res_deh = evaluate_immediate_socket_engagement_qc(
        bone_deh, void_deh, origin_deh, spacing_deh, dir_deh, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res_deh.status == "FAIL"
    assert "BUCCAL_PLATE_THIN_OR_DEHISCENCE" in res_deh.failure_reasons
    assert abs(res_deh.min_buccal_plate_mm - 0.0) < 1e-12

    # Focal 1-voxel (0.25 mm) horizontal buccal plate fenestration caught EVEN when caller passes coarse n_depths=8!
    bone_foc, void_foc, origin_foc, spacing_foc, dir_foc = _make_analytical_socket_phantom()
    s = 0.25
    xs = origin_foc[0] + np.arange(bone_foc.shape[2]) * s
    ys = origin_foc[1] + np.arange(bone_foc.shape[1]) * s
    zs = origin_foc[2] + np.arange(bone_foc.shape[0]) * s
    zz, yy, _ = np.meshgrid(zs, ys, xs, indexing="ij")
    # Punch a single 0.25 mm z-layer hole at z in [1.0, 1.25) across the buccal plate y >= 3.0 (between n_depths=8 stations 0.625 & 1.875!)
    bone_foc = bone_foc & ~((zz >= 1.0) & (zz < 1.25) & (yy >= 3.0))
    res_foc = evaluate_immediate_socket_engagement_qc(
        bone_foc, void_foc, origin_foc, spacing_foc, dir_foc, spec,
        thresholds=thr,
        bone_geometry_certified=True,
        n_depths=8,
    )
    assert res_foc.status == "FAIL"
    assert "BUCCAL_PLATE_THIN_OR_DEHISCENCE" in res_foc.failure_reasons
    assert abs(res_foc.min_buccal_plate_mm - 0.0) < 1e-12


def test_wide_socket_void_exceeding_probe_max_is_algebraically_consistent() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        bone_y=(-6.0, 9.5),
        void_y=(0.5, 9.0),
        void_z=(0.0, 6.0),
    )
    spec = _make_standard_spec()
    thr = _make_standard_thresholds(max_gap=2.0, min_plate=1.5)
    res = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
        probe_max_mm=5.0,
    )
    assert res.status == "FAIL"
    assert abs(res.buccal_jumping_gap_mm - 5.0) < 1e-12
    assert abs(res.min_buccal_plate_mm - 0.0) < 1e-12
    assert res.graft_recommended_for_jumping_gap is True
    assert "JUMPING_GAP_REQUIRES_GRAFT" in res.failure_reasons
    assert "BUCCAL_PLATE_THIN_OR_DEHISCENCE" in res.failure_reasons


def test_circumferential_contact_threshold_controls_apical_engagement() -> None:
    # Apical segment z in [6, 10] has native bone only on y < 0 (180 deg palatal half; buccal air, no void)
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        bone_y=(-6.0, 0.0),
        include_void=False,
    )
    spec = _make_standard_spec(length_mm=10.0)
    # 180 deg contact passes threshold 150 deg -> apical=10.0 mm, fails threshold 270 deg -> apical=0.0 mm
    res_150 = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=_make_standard_thresholds(min_apical=4.0, min_deg=150.0, min_plate=0.0),
        bone_geometry_certified=True,
    )
    assert abs(res_150.apical_engagement_mm - 10.0) < 1e-9
    assert "APICAL_ENGAGEMENT_INSUFFICIENT" not in res_150.failure_reasons

    res_270 = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=_make_standard_thresholds(min_apical=4.0, min_deg=270.0, min_plate=0.0),
        bone_geometry_certified=True,
    )
    assert abs(res_270.apical_engagement_mm - 0.0) < 1e-9
    assert "APICAL_ENGAGEMENT_INSUFFICIENT" in res_270.failure_reasons


def test_oblique_implant_anisotropic_spacing_and_se3_1000mm_invariance() -> None:
    # Anisotropic CBCT voxel grid (0.2, 0.25, 0.4) mm with tilted 20 deg implant axis
    nx, ny, nz = 120, 88, 60
    spacing = np.array([0.2, 0.25, 0.4], dtype=np.float64)
    origin = np.array([-12.0, -11.0, -4.0], dtype=np.float64)
    direction = _rotation_matrix((0.2, 0.9, -0.3), 14.0)

    iz, iy, ix = np.indices((nz, ny, nx), dtype=np.float64)
    px = ix * spacing[0] - 12.0
    py = iy * spacing[1] - 11.0
    pz = iz * spacing[2] - 4.0
    bone = (np.abs(px) <= 10.5) & (py >= -7.0) & (py <= 6.0) & (pz >= -3.0) & (pz <= 16.0)
    void = (np.abs(px) <= 7.0) & (py >= 0.5) & (py <= 3.0) & (pz >= -3.0) & (pz <= 5.0)

    plat_local = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ax_local = np.array([math.sin(math.radians(20.0)), 0.0, math.cos(math.radians(20.0))], dtype=np.float64)
    buc_local = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    plat_lps = origin + direction @ (plat_local + np.array([12.0, 11.0, 4.0]))
    ax_lps = direction @ ax_local
    buc_lps = direction @ buc_local
    spec = SocketImplantSpec(
        site_id="IMP-12",
        platform_lps=tuple(plat_lps.tolist()),
        axis_lps=tuple(ax_lps.tolist()),
        buccal_dir_lps=tuple(buc_lps.tolist()),
        implant_diameter_mm=3.5,
        implant_length_mm=10.0,
    )
    thr = _make_standard_thresholds(min_apical=3.0, min_deg=240.0, max_gap=3.0, min_plate=1.0, min_palatal=0.6)
    # Wave20 SE-1: the +-90 deg buccal-half plate rays cross the 14 mm-wide mesiodistal socket void; a 10 mm
    # probe window lets them reach the lateral wall (the 6 mm default truncates them -> fail-closed plate 0).
    ref = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec, thresholds=thr, bone_geometry_certified=True, probe_max_mm=10.0
    )
    assert ref.status == "PASS"

    R = _rotation_matrix((-0.6, 0.5, 0.7), 131.5)
    t = np.array([-1120.0, 1045.0, -990.0], dtype=np.float64)
    spec_t = SocketImplantSpec(
        site_id="IMP-12",
        platform_lps=tuple((R @ plat_lps + t).tolist()),
        axis_lps=tuple((R @ ax_lps).tolist()),
        buccal_dir_lps=tuple((R @ buc_lps).tolist()),
        implant_diameter_mm=3.5,
        implant_length_mm=10.0,
    )
    got = evaluate_immediate_socket_engagement_qc(
        bone, void, R @ origin + t, spacing, R @ direction, spec_t, thresholds=thr, bone_geometry_certified=True,
        probe_max_mm=10.0,
    )
    assert got.status == ref.status
    assert abs(got.apical_engagement_mm - ref.apical_engagement_mm) < 1e-10
    assert abs(got.buccal_jumping_gap_mm - ref.buccal_jumping_gap_mm) < 1e-10
    assert abs(got.min_buccal_plate_mm - ref.min_buccal_plate_mm) < 1e-10
    assert abs(got.palatal_engagement_fraction - ref.palatal_engagement_fraction) < 1e-10


def test_non_orthogonal_buccal_dir_projected_cleanly_to_axis_plane() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    thr = _make_standard_thresholds()
    ref = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, _make_standard_spec(),
        thresholds=thr, bone_geometry_certified=True,
    )
    tilted_buccal_spec = SocketImplantSpec(
        site_id="IMP-46",
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        buccal_dir_lps=(0.0, 2.0, 0.75),  # non-unit & non-orthogonal to axis
        implant_diameter_mm=4.0,
        implant_length_mm=10.0,
    )
    got = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, tilted_buccal_spec,
        thresholds=thr, bone_geometry_certified=True,
    )
    assert abs(got.apical_engagement_mm - ref.apical_engagement_mm) < 1e-12
    assert abs(got.buccal_jumping_gap_mm - ref.buccal_jumping_gap_mm) < 1e-12
    assert abs(got.min_buccal_plate_mm - ref.min_buccal_plate_mm) < 1e-12
    assert abs(got.palatal_engagement_fraction - ref.palatal_engagement_fraction) < 1e-12


def test_exact_boundary_thresholds_equal_pass_and_uncertified_preserves_graft_flag() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        bone_y=(-6.0, 6.5),
        void_y=(0.5, 4.5),
        void_z=(0.0, 6.0),
    )
    spec = _make_standard_spec()
    # Exact apical == 4.0, plate == 2.0, palatal == 1.0; gap > 2.0 -> graft_recommended True even when uncertified!
    thr_strict = _make_standard_thresholds(min_apical=4.0, min_deg=360.0, max_gap=2.0, min_plate=2.0, min_palatal=1.0)
    res_u = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr_strict, bone_geometry_certified=False, probe_max_mm=7.0,
    )
    assert res_u.status == "UNKNOWN"
    assert res_u.failure_reasons == ("BONE_GEOMETRY_UNCERTIFIED",)
    assert res_u.graft_recommended_for_jumping_gap is True

    # Raising max_gap to 3.5 -> exact boundary apical==4.0, plate==2.0, palatal==1.0 -> PASS
    thr_ok = _make_standard_thresholds(min_apical=4.0, min_deg=360.0, max_gap=3.5, min_plate=2.0, min_palatal=1.0)
    res_ok = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr_ok, bone_geometry_certified=True, probe_max_mm=7.0,
    )
    assert res_ok.status == "PASS"
    assert res_ok.graft_recommended_for_jumping_gap is False


def test_diagnostics_rejects_bad_containers_corrupted_fields_and_evil_case_tag() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    qc = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, _make_standard_spec(),
        thresholds=_make_standard_thresholds(), bone_geometry_certified=True,
    )
    for bad_input in ("IMP-46", {"a": qc}, {qc}, 123):
        with pytest.raises(SocketEngagementStepError):
            immediate_socket_engagement_diagnostics(bad_input)

    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(qc, case_tag=EvilStr("QUAD_1"))

    # Forged NaN in apical_engagement_mm
    nan_qc = copy.copy(qc)
    object.__setattr__(nan_qc, "apical_engagement_mm", float("nan"))
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(nan_qc)

    # Forged n_angles < 8
    bad_ang_qc = copy.copy(qc)
    object.__setattr__(bad_ang_qc, "n_angles", 4)
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(bad_ang_qc)

    # Forged unknown failure_reason
    bad_reason_qc = copy.copy(qc)
    object.__setattr__(bad_reason_qc, "failure_reasons", ("CUSTOM_REASON",))
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(bad_reason_qc)


def test_insufficient_palatal_engagement_fails() -> None:
    # Socket void covers palatal wall too for z in [0, 6] -> palatal native engagement = 4/10 = 0.4 < 0.6
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        void_y=(-4.0, 3.0),
        void_z=(0.0, 6.0),
    )
    spec = _make_standard_spec()
    thr = _make_standard_thresholds(min_palatal=0.6)

    res = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res.status == "FAIL"
    assert "PALATAL_ENGAGEMENT_INSUFFICIENT" in res.failure_reasons
    assert abs(res.palatal_engagement_fraction - 0.4) < 1e-9


def test_apex_fenestration_centerline_and_buccal_rim_detected() -> None:
    # 1. Centerline exits below apical bone floor z = 10.0 on 11.0 mm implant
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(bone_z=(0.0, 10.0))
    spec_deep = _make_standard_spec(length_mm=11.0)
    thr = _make_standard_thresholds(min_apical=3.0)

    res_center = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec_deep,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res_center.apex_fenestration_detected is True
    assert res_center.status == "FAIL"
    assert "APEX_FENESTRATION_DETECTED" in res_center.failure_reasons

    # 2. Centerline stays in bone at z=10, but apical labial concavity exposes buccal apex rim (y > 1.5 at z >= 9.0)
    bone2, void2, origin2, spacing2, direction2 = _make_analytical_socket_phantom(bone_z=(0.0, 14.0))
    s = 0.25
    xs = origin2[0] + np.arange(bone2.shape[2]) * s
    ys = origin2[1] + np.arange(bone2.shape[1]) * s
    zs = origin2[2] + np.arange(bone2.shape[0]) * s
    zz, yy, _ = np.meshgrid(zs, ys, xs, indexing="ij")
    bone2 = bone2 & ~((zz >= 9.0) & (yy >= 1.5))

    spec_rim = _make_standard_spec(length_mm=10.0, diameter_mm=4.0)
    res_rim = evaluate_immediate_socket_engagement_qc(
        bone2, void2, origin2, spacing2, direction2, spec_rim,
        thresholds=_make_standard_thresholds(min_apical=2.0, min_plate=0.0),
        bone_geometry_certified=True,
    )
    assert res_rim.apex_fenestration_detected is True
    assert "APEX_FENESTRATION_DETECTED" in res_rim.failure_reasons


def test_stepped_collar_reduces_coronal_jumping_gap_accurately() -> None:
    # Wide collar (D=5.0, r=2.5) for coronal 6 mm vs body D=4.0 (r=2.0) for apical 4 mm
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        bone_y=(-6.0, 5.0),
        void_y=(0.5, 3.0),
        void_z=(0.0, 6.0),
    )
    spec_col = _make_standard_spec(
        diameter_mm=4.0,
        length_mm=10.0,
        collar_diameter_mm=5.0,
        collar_height_mm=6.0,
    )
    thr = _make_standard_thresholds()
    res = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec_col,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    expected_gap_collar = 3.0 / math.cos(math.radians(30.0)) - 2.5
    assert res.status == "PASS"
    assert abs(res.buccal_jumping_gap_mm - expected_gap_collar) < 1e-9
    assert abs(res.apical_engagement_mm - 4.0) < 1e-9
    assert abs(res.min_buccal_plate_mm - 2.0) < 1e-9


# --------------------------------------------------------------------------- 2. SE(3) 1000 mm invariance


@pytest.mark.parametrize(
    "axis,angle_deg,shift",
    [
        ((1.0, 2.0, 3.0), 37.5, (1000.0, -850.0, 1125.0)),
        ((-2.0, 1.0, 0.5), 118.2, (-1050.0, 1200.0, -980.0)),
        ((0.3, -0.7, 0.9), 213.7, (1333.3, 1001.7, -1444.9)),
        ((0.0, 1.0, 0.0), 90.0, (1000.0, 1000.0, 1000.0)),
        ((1.0, -1.0, 1.0), 179.4, (-999.5, -1000.5, 1000.25)),
    ],
)
def test_se3_1000mm_invariance_including_exact_voxel_boundaries(
    axis: Tuple[float, float, float],
    angle_deg: float,
    shift: Tuple[float, float, float],
) -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    spec = _make_standard_spec(
        diameter_mm=4.0,
        length_mm=10.0,
        collar_diameter_mm=4.5,
        collar_height_mm=2.0,
    )
    thr = _make_standard_thresholds()

    # n_depths=40 with L=10.0, s=0.25 intentionally puts depth stations on exact half-voxel boundaries!
    ref = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
        n_angles=36,
        n_depths=40,
        probe_max_mm=6.0,
    )

    R = _rotation_matrix(axis, angle_deg)
    t = np.asarray(shift, dtype=np.float64)
    origin_t = R @ origin + t
    dir_t = R @ direction
    spec_t = SocketImplantSpec(
        site_id=spec.site_id,
        platform_lps=tuple((R @ np.asarray(spec.platform_lps) + t).tolist()),
        axis_lps=tuple((R @ np.asarray(spec.axis_lps)).tolist()),
        buccal_dir_lps=tuple((R @ np.asarray(spec.buccal_dir_lps)).tolist()),
        implant_diameter_mm=spec.implant_diameter_mm,
        implant_length_mm=spec.implant_length_mm,
        collar_diameter_mm=spec.collar_diameter_mm,
        collar_height_mm=spec.collar_height_mm,
    )

    got = evaluate_immediate_socket_engagement_qc(
        bone, void, origin_t, spacing, dir_t, spec_t,
        thresholds=thr,
        bone_geometry_certified=True,
        n_angles=36,
        n_depths=40,
        probe_max_mm=6.0,
    )
    assert got.status == ref.status
    assert got.passed is ref.passed
    assert got.failure_reasons == ref.failure_reasons
    assert got.graft_recommended_for_jumping_gap is ref.graft_recommended_for_jumping_gap
    assert got.apex_fenestration_detected is ref.apex_fenestration_detected
    assert abs(got.apical_engagement_mm - ref.apical_engagement_mm) < 1e-10
    assert abs(got.buccal_jumping_gap_mm - ref.buccal_jumping_gap_mm) < 1e-10
    assert abs(got.min_buccal_plate_mm - ref.min_buccal_plate_mm) < 1e-10
    assert abs(got.palatal_engagement_fraction - ref.palatal_engagement_fraction) < 1e-10


# --------------------------------------------------------------------------- 3. Fail-closed & adversarial types


class EvilFloat(float):
    pass


class EvilInt(int):
    pass


class EvilStr(str):
    pass


class EvilArray(np.ndarray):
    pass


class FakeQCSub(ImmediateSocketEngagementQC):
    pass


class BypassQCSub(ImmediateSocketEngagementQC):
    def __post_init__(self) -> None:
        pass


def test_zero_hardcoded_thresholds_and_invalid_geometry_rejected() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    spec = _make_standard_spec()
    thr = _make_standard_thresholds()

    # thresholds is mandatory keyword-only argument
    with pytest.raises(TypeError):
        evaluate_immediate_socket_engagement_qc(bone, void, origin, spacing, direction, spec)  # type: ignore[call-arg]

    # Invalid thresholds
    with pytest.raises(SocketEngagementError):
        _make_standard_thresholds(min_deg=0.0)
    with pytest.raises(SocketEngagementError):
        _make_standard_thresholds(min_deg=361.0)
    with pytest.raises(SocketEngagementError):
        _make_standard_thresholds(min_palatal=1.1)
    with pytest.raises(SocketEngagementError):
        _make_standard_thresholds(min_apical=-0.1)

    # Collinear buccal_dir & axis
    with pytest.raises(SocketEngagementError):
        SocketImplantSpec("IMP-46", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, -2.0), 4.0, 10.0)

    # Collar height > implant length
    with pytest.raises(SocketEngagementError):
        _make_standard_spec(length_mm=8.0, collar_diameter_mm=4.5, collar_height_mm=9.0)

    # Left-handed direction (det = -1) & non-orthogonal direction
    bad_dir = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(bone, void, origin, spacing, bad_dir, spec, thresholds=thr)
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(bone, void, origin, spacing, np.eye(3) * 2.0, spec, thresholds=thr)

    # Empty bone, shape mismatch, float mask, non-binary int mask, int certified flag
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(np.zeros_like(bone), void, origin, spacing, direction, spec, thresholds=thr)
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(bone, void[:10], origin, spacing, direction, spec, thresholds=thr)
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(bone.astype(np.float32), void, origin, spacing, direction, spec, thresholds=thr)
    bad_int_mask = bone.astype(np.int16) * 2
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(bad_int_mask, void, origin, spacing, direction, spec, thresholds=thr)
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(
            bone, void, origin, spacing, direction, spec, thresholds=thr, bone_geometry_certified=1  # type: ignore[arg-type]
        )

    # Binary uint8 (0/1) mask IS accepted cleanly
    res_u8 = evaluate_immediate_socket_engagement_qc(
        bone.astype(np.uint8), void.astype(np.uint8), origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert res_u8.status == "PASS"


def test_adversarial_containers_scalars_and_standard_numpy_scalars() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    spec = _make_standard_spec()
    thr = _make_standard_thresholds()

    # Reject bool / np.bool_ inside UserList / deque / tuple, NaN, Inf, 10**400, 1e200, uint64, Evil*
    bad_origins = [
        UserList([True, 0.0, 0.0]),
        deque([np.bool_(False), 0.0, 0.0]),
        [float("nan"), 0.0, 0.0],
        [float("inf"), 0.0, 0.0],
        [10**400, 0.0, 0.0],
        [1e200, 0.0, 0.0],
        [np.uint64(1), 0.0, 0.0],
        [EvilFloat(1.0), 0.0, 0.0],
        [EvilInt(1), 0.0, 0.0],
        [[], [], [], [], [], []] * 300,  # > 1024 container nodes (empty nested lists)
        (0.0 for _ in range(10**6)),  # huge generator capped immediately
    ]
    for bad_o in bad_origins:
        with pytest.raises(SocketEngagementError):
            evaluate_immediate_socket_engagement_qc(bone, void, bad_o, spacing, direction, spec, thresholds=thr)

    # EvilArray subclass rejected
    evil_bone = bone.view(EvilArray)
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(evil_bone, void, origin, spacing, direction, spec, thresholds=thr)

    # EvilFloat/EvilInt/EvilStr/bool/uint64/10**400 rejected on spec & thresholds
    with pytest.raises(SocketEngagementError):
        SocketImplantSpec(EvilStr("IMP-46"), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0), 4.0, 10.0)
    with pytest.raises(SocketEngagementError):
        SocketEngagementThresholds(True, 270.0, 2.0, 1.5, 0.6)  # type: ignore[arg-type]
    with pytest.raises(SocketEngagementError):
        SocketEngagementThresholds(10**400, 270.0, 2.0, 1.5, 0.6)  # type: ignore[arg-type]
    with pytest.raises(SocketEngagementError):
        SocketEngagementThresholds(np.uint64(4), 270.0, 2.0, 1.5, 0.6)  # type: ignore[arg-type]
    with pytest.raises(SocketEngagementError):
        SocketEngagementThresholds(EvilFloat(4.0), 270.0, 2.0, 1.5, 0.6)

    # Positive: standard NumPy scalars (np.float32, np.int32) accepted in BOTH ivn and Slicer step!
    spec_np = SocketImplantSpec(
        site_id="IMP-46",
        platform_lps=(np.float32(0.0), np.float32(0.0), np.float32(0.0)),
        axis_lps=(np.float32(0.0), np.float32(0.0), np.float32(1.0)),
        buccal_dir_lps=(np.float32(0.0), np.float32(1.0), np.float32(0.0)),
        implant_diameter_mm=np.float32(4.0),
        implant_length_mm=np.float32(10.0),
    )
    thr_np = SocketEngagementThresholds(
        min_apical_engagement_mm=np.float32(4.0),
        min_circumferential_contact_deg=np.int32(270),
        max_ungrafted_jumping_gap_mm=np.float32(2.0),
        min_buccal_plate_mm=np.float32(1.5),
        min_palatal_engagement_fraction=np.float32(0.6),
    )
    res_np = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec_np,
        thresholds=thr_np,
        bone_geometry_certified=True,
        n_angles=np.int32(36),
        n_depths=np.int32(32),
        probe_max_mm=np.float32(6.0),
    )
    diag_np = immediate_socket_engagement_diagnostics(res_np, case_tag="IMP-46")
    assert diag_np["overall_status"] == "PASS"
    assert diag_np["passed"] is True


# --------------------------------------------------------------------------- 4. Tamper-proof & monkeypatch-proof diagnostics


def test_diagnostics_rejects_forged_dataclasses_evilstr_keys_and_validate_monkeypatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    spec = _make_standard_spec()
    thr = _make_standard_thresholds()
    uncert = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec, thresholds=thr, bone_geometry_certified=False
    )
    valid_pass = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec, thresholds=thr, bone_geometry_certified=True
    )

    # Normal empty / single / multi-site diagnostics
    empty_diag = immediate_socket_engagement_diagnostics(None, case_tag="case")
    assert empty_diag["overall_status"] == "UNKNOWN"
    assert empty_diag["passed"] is False
    assert empty_diag["evidence_tier"] == "ESTIMATED"
    assert empty_diag["review_mode"] == "draft_ai"
    assert empty_diag["requires_doctor_confirmation"] is True
    assert empty_diag["phi_free"] is True

    pass_diag = immediate_socket_engagement_diagnostics([valid_pass], case_tag="QUAD_1")
    assert pass_diag["overall_status"] == "PASS"
    assert pass_diag["n_passed"] == 1
    assert json.loads(json.dumps(pass_diag, allow_nan=False))["overall_status"] == "PASS"

    # Duplicate site_id rejected
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics([valid_pass, valid_pass])

    # 1. Forged PASS on uncertified bone via object.__setattr__
    forged_pass = copy.copy(uncert)
    object.__setattr__(forged_pass, "status", "PASS")
    object.__setattr__(forged_pass, "passed", True)
    object.__setattr__(forged_pass, "failure_reasons", ())
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(forged_pass)

    # 2. Instance-level validate shadowing
    shadowed = copy.copy(valid_pass)
    object.__setattr__(shadowed, "validate", lambda: None)
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(shadowed)

    # 3. Extra attribute injected via object.__setattr__
    extra = copy.copy(valid_pass)
    object.__setattr__(extra, "secret_extra", 123)
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(extra)

    # 4. EvilStr key in __dict__
    evil_key_obj = copy.copy(valid_pass)
    d = object.__getattribute__(evil_key_obj, "__dict__")
    val_site = d.pop("site_id")
    d[EvilStr("site_id")] = val_site
    with pytest.raises(SocketEngagementError):
        ImmediateSocketEngagementQC.validate(evil_key_obj)
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(evil_key_obj)

    # 5. Subclass of ImmediateSocketEngagementQC rejected by BOTH dataclass __post_init__ and diagnostics step
    with pytest.raises(SocketEngagementError):
        FakeQCSub(**object.__getattribute__(valid_pass, "__dict__"))
    sub_obj = BypassQCSub(**object.__getattribute__(valid_pass, "__dict__"))
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(sub_obj)

    # 6. Class-level monkeypatch of validate() STILL caught by independent re-verification in step!
    monkeypatch.setattr(ImmediateSocketEngagementQC, "validate", lambda self: None)
    monkeypatch.setattr(SocketEngagementThresholds, "validate", lambda self: None)
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(forged_pass)

    forged_gap = copy.copy(valid_pass)
    object.__setattr__(forged_gap, "buccal_jumping_gap_mm", 5.0)
    object.__setattr__(forged_gap, "min_buccal_plate_mm", 2.0)  # 5 + 2 > probe_max 6.0
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(forged_gap)

    forged_tier = copy.copy(valid_pass)
    object.__setattr__(forged_tier, "evidence_tier", "VERIFIED")
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(forged_tier)

    # 7. Tampered thresholds inside QC (invalid negative threshold & EvilStr key) STILL caught under validate monkeypatch!
    forged_thr_qc = copy.copy(valid_pass)
    bad_thr = copy.copy(thr)
    object.__setattr__(bad_thr, "min_apical_engagement_mm", -1.0)
    object.__setattr__(forged_thr_qc, "thresholds", bad_thr)
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(forged_thr_qc)

    evil_thr_qc = copy.copy(valid_pass)
    evil_thr = copy.copy(thr)
    td = object.__getattribute__(evil_thr, "__dict__")
    val_ap = td.pop("min_apical_engagement_mm")
    td[EvilStr("min_apical_engagement_mm")] = val_ap
    object.__setattr__(evil_thr_qc, "thresholds", evil_thr)
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(evil_thr_qc)


def test_multi_site_diagnostics_aggregation_pass_unknown_fail() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    thr = _make_standard_thresholds()
    qc_pass = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, _make_standard_spec(site_id="IMP-11"),
        thresholds=thr, bone_geometry_certified=True,
    )
    qc_unk = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, _make_standard_spec(site_id="IMP-21"),
        thresholds=thr, bone_geometry_certified=False,
    )
    bone_fail, void_fail, origin_f, sp_f, dir_f = _make_analytical_socket_phantom(bone_y=(-6.0, 6.5), void_y=(0.5, 4.5))
    qc_fail = evaluate_immediate_socket_engagement_qc(
        bone_fail, void_fail, origin_f, sp_f, dir_f, _make_standard_spec(site_id="IMP-31", length_mm=15.0),
        thresholds=thr, bone_geometry_certified=True, probe_max_mm=7.0,
    )

    d_pu = immediate_socket_engagement_diagnostics([qc_pass, qc_unk], case_tag="QUAD_1")
    assert d_pu["overall_status"] == "UNKNOWN"
    assert d_pu["n_passed"] == 1 and d_pu["n_unknown"] == 1 and d_pu["n_failed"] == 0

    d_all = immediate_socket_engagement_diagnostics([qc_pass, qc_unk, qc_fail], case_tag="QUAD_1")
    assert d_all["overall_status"] == "FAIL"
    assert d_all["n_sites"] == 3
    assert d_all["any_graft_recommended"] is True
    assert d_all["any_apex_fenestration"] is True
    assert "JUMPING_GAP_REQUIRES_GRAFT" in d_all["failure_reasons"]
    assert "APEX_FENESTRATION_DETECTED" in d_all["failure_reasons"]


# --------------------------------------------------------------------------- 5. 47+ DICOM PS3.15 + F06 + PHI zero-echo & clean allowlist


def test_47_dicom_tags_phi_and_f06_blocked_zero_echo_while_clean_vietnamese_allowed() -> None:
    all_47_dicom = sorted(_CASE_ID_MATCH_TAGS | _FORBIDDEN_IDENTIFIER_TAGS)
    assert len(all_47_dicom) == 47

    phi_and_f06_payloads = (
        [f"PRE_{tag}_SYN" for tag in all_47_dicom]
        + [
            "SITE-Pa.tientName-SYN",
            "Pa:tientName",
            '{"PatientName": "NguyenVanA"}',
            "SLV#DOB:1985-04-12",
            "XDOB=2000",
            "XBN=123",
            "MRN:88991",
            "CCCD_079199012345",
            "123:456:7890",
            "123;456;7890",
            "123|456|7890",
            "0912-345-678",
            "bn_NguyenVanA",
            "Ngay_sinh_1988",
            "doctor@clinic.vn",
            "/Users/clinic/pt",
            "C:\\Cases\\pt01",
            # F06 quantitative bone density / HU / GV / D1..D5
            "HU",
            "H_U",
            "CROWNHU",
            "SITE_850HU",
            "SITEhu850",
            "GV_850",
            "SITEgv_850",
            "GRAY_850",
            "GREY_850",
            "CORTICAL_850",
            "TRABECULAR_400",
            "MINERAL_850",
            "CALIBRATED_850",
            "D1",
            "D2",
            "D3",
            "D4",
            "D5",
            "D/2",
            "SITE_D:2",
            "SITED2",
            "SITEd2",
            "Misch_D2",
            "Lekholm-Zarb",
            "Hounsfield_900",
            "BONE_DENSITY_850",
            "mật độ xương",
        ]
    )

    for payload in phi_and_f06_payloads:
        with pytest.raises(SocketEngagementError) as exc_ivn:
            _make_standard_spec(site_id=payload)
        assert payload not in str(exc_ivn.value), f"PHI/F06 echo leaked in ivn: {payload!r}"

        with pytest.raises(SocketEngagementStepError) as exc_step:
            immediate_socket_engagement_diagnostics(None, case_tag=payload)
        assert payload not in str(exc_step.value), f"PHI/F06 echo leaked in step: {payload!r}"

    # Required clean technical & Vietnamese labels MUST PASS in both modules
    clean_labels = (
        "IMP-46",
        "QUAD_1",
        "ID_1",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
    )
    for label in clean_labels:
        spec_ok = _make_standard_spec(site_id=label)
        assert spec_ok.site_id == label
        diag_ok = immediate_socket_engagement_diagnostics(None, case_tag=label)
        assert diag_ok["case_tag"] == label


# --------------------------------------------------------------------------- 6. ReviewGraph / WorkflowGate immutability


def test_review_graph_and_workflow_gate_100_percent_immutable() -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    qc = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, _make_standard_spec(),
        thresholds=_make_standard_thresholds(),
        bone_geometry_certified=True,
    )

    rg = ReviewGraph()
    rg_before_a = copy.deepcopy(rg.a)
    rg_before_log = copy.deepcopy(rg.log)
    out1 = immediate_socket_engagement_diagnostics(qc, case_tag="IMP-46", review_graph=rg)
    assert out1["overall_status"] == "PASS"
    assert rg.a == rg_before_a
    assert rg.log == rg_before_log

    gate = WorkflowGate()
    gate_before_a = copy.deepcopy(gate.graph.a)
    gate_before_log = copy.deepcopy(gate.graph.log)
    out2 = immediate_socket_engagement_diagnostics(qc, case_tag="IMP-46", review_graph=gate)
    assert out2["overall_status"] == "PASS"
    assert gate.graph.a == gate_before_a
    assert gate.graph.log == gate_before_log


# --------------------------------------------------------------------------- 7. Real-case smoke on real_lower & real_upper


def _resolve_demo_bundle_dir() -> Path | None:
    candidates = []
    env_dir = os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(_REPO_ROOT / "outputs" / "demo_bundles")
    candidates.append(_REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles")
    for c in candidates:
        if (c / "real_lower" / "manifest.json").is_file() and (c / "real_upper" / "manifest.json").is_file():
            return c
    return None


@pytest.mark.parametrize("case_key", ["real_lower", "real_upper"])
def test_real_cases_lower_and_upper_uncertified_unknown_and_certified_se3(case_key: str) -> None:
    demo_dir = _resolve_demo_bundle_dir()
    if demo_dir is None:
        pytest.skip("Real demo bundles (real_lower/real_upper) not available locally")

    bundle = load_real_bundle(demo_dir / case_key)
    affine = np.asarray(bundle.volume_affine_lps, dtype=np.float64)
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    direction = affine[:3, :3] / spacing
    if float(np.linalg.det(direction)) < 0.0:
        direction[:, 2] *= -1.0
    origin = affine[:3, 3]

    # Crop a physical ~20x20x20 mm real CBCT subvolume around the center of the real scan grid (spacing-aware!)
    vol = np.asarray(bundle.volume_data)
    cz, cy, cx = vol.shape[0] // 2, vol.shape[1] // 2, vol.shape[2] // 2
    hx = min(cx - 1, max(32, int(math.ceil(10.0 / float(spacing[0])))))
    hy = min(cy - 1, max(32, int(math.ceil(10.0 / float(spacing[1])))))
    hz = min(cz - 1, max(32, int(math.ceil(12.0 / float(spacing[2])))))
    sub_origin = origin + direction @ (np.array([cx - hx, cy - hy, cz - hz], dtype=np.float64) * spacing)
    sub_shape = (2 * hz, 2 * hy, 2 * hx)

    # Local ridge geometry mask on the authentic real CBCT voxel grid (F06: geometry mask only, never HU!)
    iz, iy, ix = np.indices(sub_shape, dtype=np.float64)
    z0_idx = max(4, hz - int(round(4.0 / float(spacing[2]))))
    dx_mm = (ix - hx) * spacing[0]
    dy_mm = (iy - hy) * spacing[1]
    dz_mm = (iz - z0_idx) * spacing[2]
    bone_mask = (np.abs(dx_mm) <= 6.0) & (dy_mm >= -6.0) & (dy_mm <= 5.0) & (dz_mm >= 0.0) & (dz_mm <= 13.0)
    void_mask = (np.abs(dx_mm) <= 4.0) & (dy_mm >= 0.5) & (dy_mm <= 3.0) & (dz_mm >= 0.0) & (dz_mm <= 5.5)

    platform = sub_origin + direction @ (np.array([hx, hy, z0_idx], dtype=np.float64) * spacing)
    u_ax = direction[:, 2]
    u_buc = direction[:, 1]
    spec = SocketImplantSpec(
        site_id=f"SITE_{case_key.upper()}",
        platform_lps=tuple(platform.tolist()),
        axis_lps=tuple(u_ax.tolist()),
        buccal_dir_lps=tuple(u_buc.tolist()),
        implant_diameter_mm=4.0,
        implant_length_mm=10.0,
    )
    thr = _make_standard_thresholds(min_apical=4.0, min_deg=270.0, max_gap=2.0, min_plate=1.5, min_palatal=0.6)

    # Uncertified real CBCT MUST fail-closed to UNKNOWN
    qc_uncert = evaluate_immediate_socket_engagement_qc(
        bone_mask, void_mask, sub_origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=False,
    )
    assert qc_uncert.status == "UNKNOWN"
    assert qc_uncert.failure_reasons == ("BONE_GEOMETRY_UNCERTIFIED",)

    # Certified geometry ROI on real CBCT voxel grid passes cleanly and is SE(3) 1000 mm invariant
    qc_cert = evaluate_immediate_socket_engagement_qc(
        bone_mask, void_mask, sub_origin, spacing, direction, spec,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert qc_cert.status == "PASS"
    assert qc_cert.apical_engagement_mm >= 4.0
    assert qc_cert.min_buccal_plate_mm >= 1.5
    assert qc_cert.palatal_engagement_fraction >= 0.99

    R = _rotation_matrix((0.4, -0.8, 0.5), 67.3)
    t = np.array([1020.0, -980.0, 1150.0], dtype=np.float64)
    spec_t = SocketImplantSpec(
        site_id=spec.site_id,
        platform_lps=tuple((R @ platform + t).tolist()),
        axis_lps=tuple((R @ u_ax).tolist()),
        buccal_dir_lps=tuple((R @ u_buc).tolist()),
        implant_diameter_mm=spec.implant_diameter_mm,
        implant_length_mm=spec.implant_length_mm,
    )
    qc_se3 = evaluate_immediate_socket_engagement_qc(
        bone_mask, void_mask, R @ sub_origin + t, spacing, R @ direction, spec_t,
        thresholds=thr,
        bone_geometry_certified=True,
    )
    assert abs(qc_se3.apical_engagement_mm - qc_cert.apical_engagement_mm) < 1e-10
    assert abs(qc_se3.buccal_jumping_gap_mm - qc_cert.buccal_jumping_gap_mm) < 1e-10
    assert abs(qc_se3.min_buccal_plate_mm - qc_cert.min_buccal_plate_mm) < 1e-10
    assert abs(qc_se3.palatal_engagement_fraction - qc_cert.palatal_engagement_fraction) < 1e-10

    diag = immediate_socket_engagement_diagnostics(qc_cert, case_tag=case_key)
    assert diag["overall_status"] == "PASS"
    assert diag["phi_free"] is True


# --------------------------------------------------------------------------- 8. Zero legacy ortho branding


def test_zero_legacy_ortho_branding_in_v2_111_files() -> None:
    banned = "".join(["ce", "ph", "vn"])
    files = [
        _REPO_ROOT / "ivn" / "socket_engagement_qc.py",
        _REPO_ROOT / "slicer" / "ImplantVN" / "ImplantVNLib" / "logic" / "socket_engagement_step.py",
        Path(__file__).resolve(),
    ]
    for fp in files:
        text = fp.read_text(encoding="utf-8").lower()
        assert banned not in text, f"Legacy ortho branding detected in {fp.name}"


def test_failure_reason_enum_is_closed_and_ascii_technical() -> None:
    expected = {
        "BONE_GEOMETRY_UNCERTIFIED",
        "APICAL_ENGAGEMENT_INSUFFICIENT",
        "BUCCAL_PLATE_THIN_OR_DEHISCENCE",
        "PALATAL_ENGAGEMENT_INSUFFICIENT",
        "APEX_FENESTRATION_DETECTED",
        "JUMPING_GAP_REQUIRES_GRAFT",
    }
    assert set(SOCKET_ENGAGEMENT_FAILURE_REASONS) == expected
    assert len(SOCKET_ENGAGEMENT_FAILURE_REASONS) == 6


# --------------------------------------------------------------------------- 9. AUDIT-V2111 R2 Regression Tests (P1-1..P2-2)


def test_r2_p1_1_subvoxel_shift_and_leading_air_sliver_preserve_gap_and_apical() -> None:
    # Voxel-aligned phantom: void_y=[2.0, 5.0], void_z=[0.0, 6.0], bone_y=[-6.0, 7.0] -> gap>=3.0, plate=2.0, apical=4.0
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom(
        spacing_mm=0.25,
        bone_y=(-6.0, 7.0),
        void_y=(2.0, 5.0),
        void_z=(0.0, 6.0),
    )
    thr = _make_standard_thresholds(min_apical=4.0, max_gap=2.0, min_plate=1.5)

    ref = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, _make_standard_spec(),
        thresholds=thr, bone_geometry_certified=True, probe_max_mm=7.0,
    )
    assert ref.status == "FAIL"
    assert ref.graft_recommended_for_jumping_gap is True
    assert ref.buccal_jumping_gap_mm >= 3.0 - 1e-9
    assert abs(ref.min_buccal_plate_mm - 2.0) < 1e-9
    assert abs(ref.apical_engagement_mm - 4.0) < 1e-9

    # 1. Sub-voxel implant shift dy = -0.010 mm (0.01 mm native sliver before void): MUST NOT erase gap or inflate apical!
    spec_shift = SocketImplantSpec(
        site_id="IMP-46",
        platform_lps=(0.0, -0.010, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        buccal_dir_lps=(0.0, 1.0, 0.0),
        implant_diameter_mm=4.0,
        implant_length_mm=10.0,
    )
    res_shift = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec_shift,
        thresholds=thr, bone_geometry_certified=True, probe_max_mm=7.0,
    )
    assert res_shift.status == "FAIL"
    assert res_shift.graft_recommended_for_jumping_gap is True
    assert "JUMPING_GAP_REQUIRES_GRAFT" in res_shift.failure_reasons
    assert res_shift.buccal_jumping_gap_mm >= 3.0
    assert abs(res_shift.min_buccal_plate_mm - 2.0) < 1e-9
    assert abs(res_shift.apical_engagement_mm - 4.0) < 1e-9

    # 2. Sub-voxel grid shift +0.10 mm (< 0.5 voxel = 0.125 mm) in Y: MUST preserve gap & apical engagement!
    origin_shifted = origin + np.array([0.0, 0.10, 0.0], dtype=np.float64)
    res_gshift = evaluate_immediate_socket_engagement_qc(
        bone, void, origin_shifted, spacing, direction, _make_standard_spec(),
        thresholds=thr, bone_geometry_certified=True, probe_max_mm=7.0,
    )
    assert res_gshift.status == "FAIL"
    assert res_gshift.graft_recommended_for_jumping_gap is True
    assert "JUMPING_GAP_REQUIRES_GRAFT" in res_gshift.failure_reasons
    assert res_gshift.buccal_jumping_gap_mm >= 3.09
    assert abs(res_gshift.min_buccal_plate_mm - 2.0) < 1e-9
    assert abs(res_gshift.apical_engagement_mm - 4.0) < 1e-9

    # 3. Leading air sliver (b0=False, v0=False for y in [2.0, 2.25) before void_y=[2.25, 5.0]): MUST NOT return gap=0!
    bone_air, void_air, origin_a, sp_a, dir_a = _make_analytical_socket_phantom(
        spacing_mm=0.25,
        bone_y=(-6.0, 7.0),
        void_y=(2.25, 5.0),
        void_z=(0.0, 6.0),
    )
    s = 0.25
    xs = origin_a[0] + np.arange(bone_air.shape[2]) * s
    ys = origin_a[1] + np.arange(bone_air.shape[1]) * s
    zs = origin_a[2] + np.arange(bone_air.shape[0]) * s
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    # Punch leading air sliver at y in [2.0, 2.25), z in [0.0, 6.0)
    bone_air = bone_air & ~((yy >= 2.0) & (yy < 2.25) & (zz >= 0.0) & (zz < 6.0) & (np.abs(xx) <= 4.5))
    res_air = evaluate_immediate_socket_engagement_qc(
        bone_air, void_air, origin_a, sp_a, dir_a, _make_standard_spec(),
        thresholds=thr, bone_geometry_certified=True, probe_max_mm=7.0,
    )
    assert res_air.status == "FAIL"
    assert res_air.graft_recommended_for_jumping_gap is True
    assert "JUMPING_GAP_REQUIRES_GRAFT" in res_air.failure_reasons
    assert res_air.buccal_jumping_gap_mm >= 3.0 - 1e-9
    assert abs(res_air.min_buccal_plate_mm - 2.0) < 1e-9
    assert abs(res_air.apical_engagement_mm - 4.0) < 1e-9


def test_r2_p1_2_se3_1000mm_exact_boundary_verdict_invariant_oblique_and_irrational() -> None:
    se3_cases = [
        ((1.0, 2.0, 3.0), 37.5, (1000.0, -850.0, 1125.0)),
        ((-2.0, 1.0, 0.5), 118.2, (-1050.0, 1200.0, -980.0)),
        ((0.3, -0.7, 0.9), 213.7, (1333.3, 1001.7, -1444.9)),
        ((0.0, 1.0, 0.0), 90.0, (1000.0, 1000.0, 1000.0)),
        ((1.0, -1.0, 1.0), 179.4, (-999.5, -1000.5, 1000.25)),
        ((-0.6, 0.5, 0.7), 131.5, (-1120.0, 1045.0, -990.0)),
    ]

    # (a) Axis-aligned irrational gap (3/cos(30 deg) - 2): thresholds set EXACTLY equal to ref metrics
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    spec = _make_standard_spec()
    ref0 = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec,
        thresholds=_make_standard_thresholds(), bone_geometry_certified=True,
    )
    thr_exact = SocketEngagementThresholds(
        min_apical_engagement_mm=ref0.apical_engagement_mm,
        min_circumferential_contact_deg=270.0,
        max_ungrafted_jumping_gap_mm=ref0.buccal_jumping_gap_mm,
        min_buccal_plate_mm=ref0.min_buccal_plate_mm,
        min_palatal_engagement_fraction=ref0.palatal_engagement_fraction,
    )
    ref_b = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec, thresholds=thr_exact, bone_geometry_certified=True,
    )
    assert ref_b.status == "PASS" and ref_b.graft_recommended_for_jumping_gap is False
    for axis, ang, shift in se3_cases:
        R = _rotation_matrix(axis, ang)
        t = np.asarray(shift, dtype=np.float64)
        spec_t = SocketImplantSpec(
            site_id=spec.site_id,
            platform_lps=tuple((R @ np.asarray(spec.platform_lps) + t).tolist()),
            axis_lps=tuple((R @ np.asarray(spec.axis_lps)).tolist()),
            buccal_dir_lps=tuple((R @ np.asarray(spec.buccal_dir_lps)).tolist()),
            implant_diameter_mm=spec.implant_diameter_mm,
            implant_length_mm=spec.implant_length_mm,
        )
        got = evaluate_immediate_socket_engagement_qc(
            bone, void, R @ origin + t, spacing, R @ direction, spec_t,
            thresholds=thr_exact, bone_geometry_certified=True,
        )
        assert got.status == "PASS" and got.passed is True and got.graft_recommended_for_jumping_gap is False
        diag = immediate_socket_engagement_diagnostics(got, case_tag="IMP-46")
        assert diag["overall_status"] == "PASS"

    # (b) Oblique anisotropic (0.15, 0.25, 0.50) tilted implant with exact-boundary thresholds
    nx, ny, nz = 120, 88, 52
    sp_aniso = np.array([0.15, 0.25, 0.50], dtype=np.float64)
    orig_a = np.array([-9.0, -11.0, -4.0], dtype=np.float64)
    dir_a = _rotation_matrix((0.2, 0.9, -0.3), 14.0)
    iz, iy, ix = np.indices((nz, ny, nx), dtype=np.float64)
    px = ix * sp_aniso[0] - 9.0
    py = iy * sp_aniso[1] - 11.0
    pz = iz * sp_aniso[2] - 4.0
    bone_a = (np.abs(px) <= 8.0) & (py >= -7.0) & (py <= 6.0) & (pz >= -3.0) & (pz <= 16.0)
    void_a = (np.abs(px) <= 5.5) & (py >= 0.5) & (py <= 3.0) & (pz >= -3.0) & (pz <= 5.0)
    plat_lps = orig_a + dir_a @ np.array([9.0, 11.0, 4.0], dtype=np.float64)
    ax_lps = dir_a @ np.array([math.sin(math.radians(18.0)), 0.0, math.cos(math.radians(18.0))], dtype=np.float64)
    buc_lps = dir_a @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
    spec_a = SocketImplantSpec("IMP-12", tuple(plat_lps.tolist()), tuple(ax_lps.tolist()), tuple(buc_lps.tolist()), 3.5, 10.0)
    ref_a0 = evaluate_immediate_socket_engagement_qc(
        bone_a, void_a, orig_a, sp_aniso, dir_a, spec_a,
        thresholds=_make_standard_thresholds(min_apical=2.0, max_gap=4.0, min_plate=0.5),
        bone_geometry_certified=True,
    )
    thr_a_exact = SocketEngagementThresholds(
        min_apical_engagement_mm=ref_a0.apical_engagement_mm,
        min_circumferential_contact_deg=240.0,
        max_ungrafted_jumping_gap_mm=ref_a0.buccal_jumping_gap_mm,
        min_buccal_plate_mm=ref_a0.min_buccal_plate_mm,
        min_palatal_engagement_fraction=ref_a0.palatal_engagement_fraction,
    )
    ref_a = evaluate_immediate_socket_engagement_qc(
        bone_a, void_a, orig_a, sp_aniso, dir_a, spec_a, thresholds=thr_a_exact, bone_geometry_certified=True,
    )
    assert ref_a.status == "PASS"
    for axis, ang, shift in se3_cases:
        R = _rotation_matrix(axis, ang)
        t = np.asarray(shift, dtype=np.float64)
        spec_at = SocketImplantSpec(
            "IMP-12",
            tuple((R @ plat_lps + t).tolist()),
            tuple((R @ ax_lps).tolist()),
            tuple((R @ buc_lps).tolist()),
            3.5,
            10.0,
        )
        got_a = evaluate_immediate_socket_engagement_qc(
            bone_a, void_a, R @ orig_a + t, sp_aniso, R @ dir_a, spec_at,
            thresholds=thr_a_exact, bone_geometry_certified=True,
        )
        assert got_a.status == "PASS" and got_a.passed is True and got_a.graft_recommended_for_jumping_gap is False
        assert immediate_socket_engagement_diagnostics(got_a, case_tag="IMP-12")["overall_status"] == "PASS"


def test_r2_p1_3_focal_labial_dehiscence_azimuthal_and_axial_nyquist() -> None:
    thr = _make_standard_thresholds(min_plate=1.5)
    spec = _make_standard_spec()

    # 1. 0.25 mm (1-voxel) x 5 mm labial dehiscence at x in [0.25, 0.50) caught at default n_angles=36!
    bone1, void1, orig1, sp1, dir1 = _make_analytical_socket_phantom()
    s = 0.25
    xs = orig1[0] + np.arange(bone1.shape[2]) * s
    ys = orig1[1] + np.arange(bone1.shape[1]) * s
    zs = orig1[2] + np.arange(bone1.shape[0]) * s
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    bone1 = bone1 & ~((xx >= 0.25) & (xx < 0.50) & (yy >= 3.0) & (zz >= 0.5) & (zz < 5.5))
    res1 = evaluate_immediate_socket_engagement_qc(
        bone1, void1, orig1, sp1, dir1, spec, thresholds=thr, bone_geometry_certified=True, n_angles=36,
    )
    assert res1.status == "FAIL"
    assert "BUCCAL_PLATE_THIN_OR_DEHISCENCE" in res1.failure_reasons
    assert abs(res1.min_buccal_plate_mm - 0.0) < 1e-12

    # 2. 2.0 x 6.0 mm off-center labial dehiscence inside +/-30 deg caught even at coarse n_angles=8!
    bone2, void2, orig2, sp2, dir2 = _make_analytical_socket_phantom()
    bone2 = bone2 & ~((xx >= 0.50) & (xx < 2.50) & (yy >= 3.0) & (zz >= 0.0) & (zz < 6.0))
    res2 = evaluate_immediate_socket_engagement_qc(
        bone2, void2, orig2, sp2, dir2, spec, thresholds=thr, bone_geometry_certified=True, n_angles=8,
    )
    assert res2.status == "FAIL"
    assert "BUCCAL_PLATE_THIN_OR_DEHISCENCE" in res2.failure_reasons
    assert abs(res2.min_buccal_plate_mm - 0.0) < 1e-12

    # 3. Long implant L=30.0 with sz=0.10 (> 256 slices): 1-voxel z-hole at [11.9, 12.0) MUST be caught!
    nx3, ny3, nz3 = 64, 64, 340
    sp3 = np.array([0.25, 0.25, 0.10], dtype=np.float64)
    orig3 = np.array([-8.0 + 0.125, -8.0 + 0.125, -1.0 + 0.05], dtype=np.float64)
    dir3 = np.eye(3, dtype=np.float64)
    x3 = orig3[0] + np.arange(nx3, dtype=np.float64) * sp3[0]
    y3 = orig3[1] + np.arange(ny3, dtype=np.float64) * sp3[1]
    z3 = orig3[2] + np.arange(nz3, dtype=np.float64) * sp3[2]
    zz3, yy3, xx3 = np.meshgrid(z3, y3, x3, indexing="ij")
    bone3 = (np.abs(xx3) < 6.0) & (yy3 >= -6.0) & (yy3 < 5.0) & (zz3 >= 0.0) & (zz3 < 32.0)
    void3 = (np.abs(xx3) < 4.5) & (yy3 >= 0.5) & (yy3 < 3.0) & (zz3 >= 0.0) & (zz3 < 15.0)
    # Punch single 0.10 mm z-slice dehiscence at [11.9, 12.0) across buccal plate y >= 3.0
    bone3 = bone3 & ~((zz3 >= 11.9) & (zz3 < 12.0) & (yy3 >= 3.0))
    spec3 = _make_standard_spec(length_mm=30.0)
    res3 = evaluate_immediate_socket_engagement_qc(
        bone3, void3, orig3, sp3, dir3, spec3, thresholds=thr, bone_geometry_certified=True, n_depths=32,
    )
    assert res3.status == "FAIL"
    assert "BUCCAL_PLATE_THIN_OR_DEHISCENCE" in res3.failure_reasons
    assert abs(res3.min_buccal_plate_mm - 0.0) < 1e-12


def test_r2_p1_4_all_36_phi_dicom_unicode_homoglyph_f06_bypasses_and_19_clean_labels() -> None:
    bypasses_36 = [
        "RequestedProcedureID-Q7",
        "AdmissionID-Q7",
        "D.O.B",
        "D.O.B=20000101",
        "D_O_B=20000101",
        "S.D.T=0912345",
        "B.N=Nguyen",
        "Điện thoại",
        unicodedata.normalize("NFD", "Điện thoại"),
        "Căn cước",
        "Chứng minh",
        "1\u20dd23456789",
        "1\u090323456789",
        "D\u20ddO\u20ddB=20000101",
        "M\u20ddR\u20ddN=8899",
        "H\u20ddU",
        "D\u20dd2",
        "G\u20ddV_850",
        "SITE\u20dd46",
        "SITE\u090346",
        "SITE\u202846",
        "SITE\u202946",
        "pa\u03c4ient",
        "patie\u03b7t",
        "H\u03bfu\u03b7sfield_850",
        "850g\u03bd",
        "850\u0261v",
        "\u05012",
        "\u043dU_850",
        "SITE_\u03b146",
        "HUvalue850",
        "GVvalue850",
        "CRNd2",
        "c.o.r.t",
        "b.m.d",
        "t.r.a.b.e.c",
        "m.i.n.e.r.a.l",
    ]
    for payload in bypasses_36:
        with pytest.raises(SocketEngagementError) as e1:
            _make_standard_spec(site_id=payload)
        assert payload not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(SocketEngagementStepError) as e2:
            immediate_socket_engagement_diagnostics(None, case_tag=payload)
        assert payload not in str(e2.value) and e2.value.__cause__ is None

    clean_19 = (
        "IMP-46",
        "QUAD_1",
        "QUAD1",
        "QUAD-1",
        "ID_1",
        "CAD2",
        "MOD1",
        "END4",
        "GUIDED2",
        "mand_1",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
        "Site-11.A",
        "BUILD_1",
        "GRID_3",
        "FIELD_1",
        "SEED_2",
    )
    for label in clean_19:
        assert _make_standard_spec(site_id=label).site_id == label
        diag = immediate_socket_engagement_diagnostics(None, case_tag=label)
        assert diag["case_tag"] == label and diag["phi_free"] is True


def test_r2_p2_1_overlapping_and_disjoint_masks_agree_identically_including_apex_fenestration() -> None:
    thr = _make_standard_thresholds(min_apical=2.0)
    spec = _make_standard_spec(length_mm=10.0)

    # Deep extraction socket void_z=[0, 10.5] reaching past apex z=10.0: overlapping & disjoint MUST agree!
    bone_ov, void_ov, origin, spacing, direction = _make_analytical_socket_phantom(
        bone_z=(0.0, 14.0), void_y=(-4.5, 4.5), void_z=(0.0, 10.5),
    )
    bone_disj = bone_ov & (~void_ov)
    res_ov = evaluate_immediate_socket_engagement_qc(
        bone_ov, void_ov, origin, spacing, direction, spec, thresholds=thr, bone_geometry_certified=True,
    )
    res_disj = evaluate_immediate_socket_engagement_qc(
        bone_disj, void_ov, origin, spacing, direction, spec, thresholds=thr, bone_geometry_certified=True,
    )
    assert res_ov.apex_fenestration_detected is True
    assert res_disj.apex_fenestration_detected is True
    assert "APEX_FENESTRATION_DETECTED" in res_ov.failure_reasons
    assert res_ov == res_disj

    # Standard socket void_z=[0, 6.0]: overlapping & disjoint also match bit-for-bit
    bone_n, void_n, orig_n, sp_n, dir_n = _make_analytical_socket_phantom()
    r1 = evaluate_immediate_socket_engagement_qc(
        bone_n, void_n, orig_n, sp_n, dir_n, spec, thresholds=_make_standard_thresholds(), bone_geometry_certified=True,
    )
    r2 = evaluate_immediate_socket_engagement_qc(
        bone_n & (~void_n), void_n, orig_n, sp_n, dir_n, spec, thresholds=_make_standard_thresholds(), bone_geometry_certified=True,
    )
    assert r1 == r2 and r1.status == "PASS"


def test_r2_p2_2_mro_property_descriptor_and_evaluate_spec_validate_monkeypatch_blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    spec = _make_standard_spec()
    thr = _make_standard_thresholds()
    valid_qc = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, spec, thresholds=thr, bone_geometry_certified=True,
    )

    # 1. Class-level @property descriptor on ImmediateSocketEngagementQC.site_id MUST be rejected by BOTH layers!
    monkeypatch.setattr(ImmediateSocketEngagementQC, "site_id", property(lambda self: "PatientName=Nguyen"), raising=False)
    with pytest.raises(SocketEngagementError):
        ImmediateSocketEngagementQC.validate(valid_qc)
    with pytest.raises(SocketEngagementStepError):
        immediate_socket_engagement_diagnostics(valid_qc, case_tag="IMP-46")
    monkeypatch.undo()

    # 2. Monkeypatching SocketImplantSpec.validate MUST NOT allow invalid collar_height > length or PHI into evaluate()!
    monkeypatch.setattr(SocketImplantSpec, "validate", lambda self: None)
    forged_spec = SocketImplantSpec(
        site_id="IMP-46",
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        buccal_dir_lps=(0.0, 1.0, 0.0),
        implant_diameter_mm=4.0,
        implant_length_mm=10.0,
        collar_diameter_mm=4.5,
        collar_height_mm=25.0,
    )
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(
            bone, void, origin, spacing, direction, forged_spec, thresholds=thr, bone_geometry_certified=True,
        )

    forged_phi_spec = SocketImplantSpec(
        site_id="PatientName=Nguyen",
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        buccal_dir_lps=(0.0, 1.0, 0.0),
        implant_diameter_mm=4.0,
        implant_length_mm=10.0,
    )
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(
            bone, void, origin, spacing, direction, forged_phi_spec, thresholds=thr, bone_geometry_certified=True,
        )

    # 3. Monkeypatching SocketEngagementThresholds.validate MUST NOT allow negative threshold into evaluate()!
    monkeypatch.setattr(SocketEngagementThresholds, "validate", lambda self: None)
    forged_thr = SocketEngagementThresholds(-5.0, 270.0, 2.0, 1.5, 0.6)
    with pytest.raises(SocketEngagementError):
        evaluate_immediate_socket_engagement_qc(
            bone, void, origin, spacing, direction, spec, thresholds=forged_thr, bone_geometry_certified=True,
        )


def test_r3_p1_1r_interpunct_bullet_and_vietnamese_gray_value_f06_blocked() -> None:
    """Close AUDIT-V2111R P1-1R: interpunct/bullet F06 spoofs and Vietnamese gray-value phrases blocked 0-echo."""
    r3_blocked = (
        "850 H\u00b7U",
        "\u0110\u1ed9 x\u00e1m: 850",
        "H\u2022U",
        "G\u00b7V_850",
        "D\u00b72",
        "Gi\u00e1 tr\u1ecb x\u00e1m 850",
        "\u0111\u1ed9 x\u00e1m",
        "do_xam_850",
        "xam 850",
        "850 H\u2219U",
        "H\u2027U",
        "H\u30fbU",
        "H\uff65U",
    )
    for payload in r3_blocked:
        with pytest.raises(SocketEngagementError) as e1:
            _make_standard_spec(site_id=payload)
        assert payload not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(SocketEngagementStepError) as e2:
            immediate_socket_engagement_diagnostics(None, case_tag=payload)
        assert payload not in str(e2.value) and e2.value.__cause__ is None

    clean_19 = (
        "IMP-46", "QUAD_1", "QUAD1", "QUAD-1", "ID_1", "CAD2", "MOD1", "END4", "GUIDED2",
        "mand_1", "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh", "thu_nghiem_1", "chu_vi_1", "adobe",
        "Site-11.A", "BUILD_1", "GRID_3", "FIELD_1", "SEED_2",
    )
    for label in clean_19:
        assert _make_standard_spec(site_id=label).site_id == label
        diag = immediate_socket_engagement_diagnostics(None, case_tag=label)
        assert diag["case_tag"] == label and diag["phi_free"] is True


def test_r4_p1_1r_prime_opus55_dot_eq_ipa_phonetic_small_capital_f06_blocked() -> None:
    """Close AUDIT-V2111R2 P1-1R': all 7 Opus 5.5 F06 payloads + siblings blocked 0-echo; 19/19 clean pass."""
    r4_blocked = (
        "850 H\u22c5U",
        "H=U_850",
        "\u1d052",
        "\u029c\u1d1c_850",
        "D\u22c52",
        "H\u2981U",
        "\u1d05-2",
        # Sibling dot, equals-separator, IPA/Phonetic, and Unicode SMALL CAPITAL evasions:
        "H\u2e31U",
        "H\ufe52U",
        "H\u0387U",
        "G=V_850",
        "D=2",
        "do=xam",
        "gia=tri=xam",
        "SITE_\u1d05",
        "SITE_\u0259",
        "SITE_\ua730",
    )
    for payload in r4_blocked:
        with pytest.raises(SocketEngagementError) as e1:
            _make_standard_spec(site_id=payload)
        assert payload not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(SocketEngagementStepError) as e2:
            immediate_socket_engagement_diagnostics(None, case_tag=payload)
        assert payload not in str(e2.value) and e2.value.__cause__ is None

    clean_audit_19 = (
        "IMP-46", "QUAD_1", "H\u00e0m d\u01b0\u1edbi", "H\u00e0m tr\u00ean",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh", "thu_nghiem_1", "chu_vi_1", "adobe",
        "IMP-36", "site_46", "case_A", "real_lower", "real_upper", "R\u0103ng_46",
        "socket_11", "implant-21", "Q2-site", "thu_nghiem_2", "Lower-36",
    )
    for label in clean_audit_19:
        assert _make_standard_spec(site_id=label).site_id == label
        diag = immediate_socket_engagement_diagnostics(None, case_tag=label)
        assert diag["case_tag"] == label and diag["phi_free"] is True


# --------------------------------------------------------------------------- 10. AUDIT-V2111R3 R5 Regression Tests (P1-1R3, P1-2R3, P1-3R3)


def test_r5_p1_1r3_all_f06_huraw_vn_grey_ascii_op_unicode_extended_latin_blocked_and_clean_pass() -> None:
    """Close AUDIT-V2111R3 P1-1R3: HUraw/GVraw, VN grey/bone-type, ASCII ops, Unicode symbols/ext-Latin & PHI blocked 0-echo; 38+ clean labels pass."""
    r5_blocked = (
        # 18/18 HUraw/GVraw & uppercase-acronym compounds + lowercase/calc variants
        "HUraw",
        "GVraw",
        "SITE_HUraw",
        "SITE_GVraw",
        "850HUraw",
        "850GVraw",
        "HUraw850",
        "GVraw850",
        "HUdata",
        "GVdata",
        "HUest",
        "GVest",
        "HUmap",
        "GVmap",
        "HUgrid",
        "GVgrid",
        "HUstats",
        "GVstats",
        "HUcalc",
        "GVcalc",
        "huraw",
        "gvraw",
        "SITEHUraw",
        "H+Uraw",
        # 5 Vietnamese CBCT gray-value & unaccented bone-type phrases + siblings
        "m\u1ee9c x\u00e1m",
        "thang x\u00e1m",
        "thang_xam",
        "xam+850",
        "loai_xuong_2",
        "m\u1ee9c_x\u00e1m",
        "muc+xam",
        "ch\u1ec9 s\u1ed1 x\u00e1m",
        "loai_xuong_IV",
        "loai+xuong+II",
        "xuong_loai_III",
        "850+xam",
        # ASCII operator spoofs
        "H+U",
        "H~U",
        "H*U",
        "H,U",
        "G+V_850",
        "D+2",
        "D~2",
        "H!U",
        "H#U",
        "H%U",
        "H&U",
        "H?U",
        "D*2",
        "D,2",
        # Unicode dot/operator/slash symbols
        "H\u2218U",
        "H\u2236U",
        "H\u25cfU",
        "H\u25e6U",
        "H\u3002U",
        "H\u2215U",
        "H\u2044U",
        "H\u2248U",
        "D\u22182",
        "D\u25cf2",
        "G\u2218V_850",
        # Enclosed symbols (category So)
        "\U0001f157\U0001f164_850",
        # Non-Vietnamese extended-Latin lookalikes
        "\u0126U_850",
        "\u00d02",
        "\u01892",
        "\u018a2",
        "\u2c67U_850",
        "\ua7aaU_850",
        "\u01412",
        "\u00d82",
        # Fullwidth / superscript / ligature / Unicode dash rejected by strict allowlist
        "\uff29\uff2d\uff30-46",
        "IMP-\u00b2",
        "\ufb01le_1",
        "IMP\u201046",
        "IMP\u201346",
        # Canonical ivn.phi_f06_guard PHI/person-name/DICOM-PN/geometry-key protections
        "Nguyen Van A",
        "Tr\u1ea7n Th\u1ecb B\u00ecnh",
        "Smith, John",
        "Nguyen^Van^A",
        "D   O   B",
        "+84 912 345 678",
        "123-45-6789",
        "image_position_patient_mm",
        "image_orientation_patient",
        "QUAD1_HU",
        "QUAD1_HUraw",
        "QUAD1_PatientName",
        "QUAD1_D2",
        "SITED2",
        "FOOBARD2",
    )
    for payload in r5_blocked:
        with pytest.raises(SocketEngagementError) as e1:
            _make_standard_spec(site_id=payload)
        assert payload not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(SocketEngagementStepError) as e2:
            immediate_socket_engagement_diagnostics(None, case_tag=payload)
        assert payload not in str(e2.value) and e2.value.__cause__ is None

    # All 38+ clean Vietnamese & clinical labels MUST PASS end-to-end with 0 mutation
    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    thr = _make_standard_thresholds()
    clean_38_plus = (
        "H\u00e0m d\u01b0\u1edbi: r\u0103ng 46",
        "H\u00e0m tr\u00ean: r\u0103ng 11",
        "H\u00e0m d\u01b0\u1edbi",
        "H\u00e0m tr\u00ean",
        "R\u0103ng_46",
        "Ra\u0306ng_46",
        "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
        "v\u00f9ng b\u00ean:1",
        "nguy\u00ean nh\u00e2n:1",
        "t\u00ean:46",
        "\u0111\u01a1n:46",
        "IMP-46",
        "QUAD_1",
        "QUAD1",
        "QUAD-1",
        "ID_1",
        "CAD2",
        "MOD1",
        "END4",
        "GUIDED2",
        "mand_1",
        "Site-11.A",
        "BUILD_1",
        "GRID_3",
        "FIELD_1",
        "SEED_2",
        "IMP-36",
        "site_46",
        "case_A",
        "real_lower",
        "real_upper",
        "socket_11",
        "implant-21",
        "Q2-site",
        "thu_nghiem_2",
        "Lower-36",
        "ARCH-U1",
        "SITE_ID_4",
        "record",
        "coord",
        "accord",
        "3D",
    )
    for label in clean_38_plus:
        spec_ok = _make_standard_spec(site_id=label)
        assert spec_ok.site_id == label
        diag_ok = immediate_socket_engagement_diagnostics(None, case_tag=label)
        assert diag_ok["case_tag"] == label and diag_ok["phi_free"] is True

    # End-to-end certified PASS check on representative Vietnamese & technical labels
    for e2e_label in ("H\u00e0m d\u01b0\u1edbi: r\u0103ng 46", "hu\u1ea5n_luy\u1ec7n_m\u00f4_h\u00ecnh", "QUAD1", "GUIDED2"):
        qc_ok = evaluate_immediate_socket_engagement_qc(
            bone, void, origin, spacing, direction, _make_standard_spec(site_id=e2e_label),
            thresholds=thr, bone_geometry_certified=True,
        )
        diag_e2e = immediate_socket_engagement_diagnostics(qc_ok, case_tag=e2e_label)
        assert diag_e2e["overall_status"] == "PASS"
        assert diag_e2e["phi_free"] is True
        assert diag_e2e["case_tag"] == e2e_label
        assert diag_e2e["sites"][0]["site_id"] == e2e_label


def test_r5_p1_2r3_dicom_numeric_tags_all_groups_blocked_zero_echo() -> None:
    """Close AUDIT-V2111R3 P1-2R3: 8-hex DICOM numeric tags across groups 0008..0040 blocked 0-echo in BOTH modules."""
    dicom_numeric_payloads = (
        "(0010,0010)",
        "0010,0010",
        "00100010",
        "0010_0010",
        "0010-0010",
        "0010:0010",
        "0010/0010",
        "0010|0010",
        "0010,0020",
        "00100020",
        "0010,0030",
        "0010,0040",
        "0008,0020",
        "00080020",
        "0008,0050",
        "0008,0080",
        "0008,0090",
        "0008,0018",
        "0020,0010",
        "0020,000D",
        "0020,000E",
        "TAG_00100010",
        "DICOM_0010_0010",
        "00100010=Nguyen",
        "TAG0020000D",
        # Remaining required DICOM identifier/acquisition/visit/workflow groups: 0012, 0018, 0032, 0038, 0040
        "(0012,0010)",
        "00120010",
        "0012-0020",
        "(0018,1000)",
        "00181000",
        "0018:1000",
        "0018/1000",
        "0018-1000",
        "(0032,1032)",
        "00321032",
        "(0038,0010)",
        "00380010",
        "(0040,0244)",
        "00400244",
        "0040:0244",
        "0040/0244",
        "0040-0244",
    )
    for payload in dicom_numeric_payloads:
        with pytest.raises(SocketEngagementError) as e1:
            _make_standard_spec(site_id=payload)
        assert payload not in str(e1.value) and e1.value.__cause__ is None

        with pytest.raises(SocketEngagementStepError) as e2:
            immediate_socket_engagement_diagnostics(None, case_tag=payload)
        assert payload not in str(e2.value) and e2.value.__cause__ is None


def test_r5_p1_3r3_canonical_site_id_dedup_and_v2_138_review_graph_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Close AUDIT-V2111R3 P1-3R3: NFC/NFD/NFKC/dash/case duplicate site_id rejected & #134 V2-138 ReviewGraph untouched."""
    import ImplantVNLib.logic.socket_engagement_step as step_mod

    bone, void, origin, spacing, direction = _make_analytical_socket_phantom()
    thr = _make_standard_thresholds()

    # 1. Valid NFC/NFD Vietnamese & case-equivalent duplicates MUST raise SocketEngagementStepError
    valid_dup_pairs = (
        ("R\u0103ng_46", "Ra\u0306ng_46"),
        ("H\u00e0m d\u01b0\u1edbi", "Ha\u0300m du\u031bo\u031b\u0301i"),
        ("IMP-46", "imp-46"),
        ("R\u0103ng_46", "r\u0103ng_46"),
        ("H\u00e0m d\u01b0\u1edbi", "H\u00c0M D\u01af\u1edaI"),
    )
    for sid_a, sid_b in valid_dup_pairs:
        qc_a = evaluate_immediate_socket_engagement_qc(
            bone, void, origin, spacing, direction, _make_standard_spec(site_id=sid_a),
            thresholds=thr, bone_geometry_certified=True,
        )
        qc_b = evaluate_immediate_socket_engagement_qc(
            bone, void, origin, spacing, direction, _make_standard_spec(site_id=sid_b),
            thresholds=thr, bone_geometry_certified=False,
        )
        with pytest.raises(SocketEngagementStepError) as exc_dup:
            immediate_socket_engagement_diagnostics([qc_a, qc_b], case_tag="case")
        assert sid_a not in str(exc_dup.value) and sid_b not in str(exc_dup.value)
        assert exc_dup.value.__cause__ is None

    # Single NFC or NFD label stays intact in sites[0]["site_id"]
    qc_nfd = evaluate_immediate_socket_engagement_qc(
        bone, void, origin, spacing, direction, _make_standard_spec(site_id="Ra\u0306ng_46"),
        thresholds=thr, bone_geometry_certified=True,
    )
    diag_nfd = immediate_socket_engagement_diagnostics([qc_nfd], case_tag="H\u00e0m d\u01b0\u1edbi: r\u0103ng 46")
    assert diag_nfd["overall_status"] == "PASS"
    assert diag_nfd["sites"][0]["site_id"] == "Ra\u0306ng_46"

    # 2. NFKC compatibility & Unicode dash duplicate pairs: rejected BOTH by allowlist AND by canonical dedup key
    nfkc_dash_pairs = (
        ("IMP-46", "\uff29\uff2d\uff30-46"),
        ("IMP-2", "IMP-\u00b2"),
        ("file_1", "\ufb01le_1"),
        ("IMP-46", "IMP\u201046"),
        ("IMP-46", "IMP\u201346"),
    )
    for base_id, spoof_id in nfkc_dash_pairs:
        assert step_mod._ui_canonical_site_key(base_id) == step_mod._ui_canonical_site_key(spoof_id)
        qc_base = evaluate_immediate_socket_engagement_qc(
            bone, void, origin, spacing, direction, _make_standard_spec(site_id=base_id),
            thresholds=thr, bone_geometry_certified=True,
        )
        qc_spoof = copy.copy(qc_base)
        object.__setattr__(qc_spoof, "site_id", spoof_id)
        # Blocked under normal validation (strict allowlist + canonical dedup)
        with pytest.raises(SocketEngagementStepError) as exc_norm:
            immediate_socket_engagement_diagnostics([qc_base, qc_spoof], case_tag="case")
        assert spoof_id not in str(exc_norm.value) and exc_norm.value.__cause__ is None

    # Defense-in-depth: even if label validation were stubbed out, seen_site_ids STILL collides on all 5 NFKC/dash pairs
    with monkeypatch.context() as mp:
        mp.setattr(ImmediateSocketEngagementQC, "validate", lambda self: None)
        mp.setattr(step_mod, "_ui_validate_label", lambda value, name: value)
        for base_id, spoof_id in nfkc_dash_pairs:
            qc_base = evaluate_immediate_socket_engagement_qc(
                bone, void, origin, spacing, direction, _make_standard_spec(site_id=base_id),
                thresholds=thr, bone_geometry_certified=True,
            )
            qc_spoof = copy.copy(qc_base)
            object.__setattr__(qc_spoof, "site_id", spoof_id)
            with pytest.raises(SocketEngagementStepError):
                immediate_socket_engagement_diagnostics([qc_base, qc_spoof], case_tag="case")

    # 3. #134 V2-138 ReviewGraph (_AuditLogList / @property log / history_digest) 100% compatible & immutable
    rg = ReviewGraph()
    rg.add(Artifact(id="bone_mask", kind="mask"))
    rg.transition("bone_mask", "under_review", by="BS. Tran Minh", note="kiem tra hinh thai")
    rg.transition("bone_mask", "approved", by="BS. Tran Minh", note="duyet hinh hoc")
    assert type(rg.log).__name__ == "_AuditLogList"
    digest_before = rg.history_digest()
    events_before = rg.events()
    log_before = [dict(x) for x in rg.log]
    assert digest_before is not None

    diag_rg = immediate_socket_engagement_diagnostics(qc_nfd, case_tag="H\u00e0m d\u01b0\u1edbi: r\u0103ng 46", review_graph=rg)
    assert diag_rg["overall_status"] == "PASS"
    assert type(rg.log).__name__ == "_AuditLogList"
    assert rg.history_digest() == digest_before
    assert rg.events() == events_before
    assert [dict(x) for x in rg.log] == log_before
