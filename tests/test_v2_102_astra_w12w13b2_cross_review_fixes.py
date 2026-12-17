"""V2-102 regression suite closing all 6 GPT-6.3 Astra cross-review findings (XA-W12W13B2).

Covers 1 P0, 4 P1, and 1 P2 findings with exact Astra reproducers plus adversarial SE(3),
narrow-slot, skew-edge, face-interior needle/beam, multi-shell, PHI/F06/allowlist, and
micro-radian KKT dual-balance stress tests.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Tuple

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.crown_axis import evaluate_screw_channel_emergence
from ivn.crown_eval import compute_prosthetic_contact_map
from ivn.guide_hug import (
    GuideTripodStabilityReport,
    HuggingError,
    TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN,
    TRIPOD_FAIL_REASON_AP_SPREAD_BELOW_MIN,
    TRIPOD_FAIL_REASON_SUPPORT_POLYGON_AREA_BELOW_MIN,
    evaluate_guide_seating_tripod_stability,
)
from ivn.insertion import (
    InsertionError,
    RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX,
    RETENTION_FAIL_REASON_RETENTION_BELOW_MIN,
    RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX,
    RetentionUndercutBalanceQC,
    evaluate_insertion_retention_undercut_balance,
)
from ivn.multi_implant import (
    ImplantParallelismInput,
    MultiImplantError,
    MultiImplantParallelismReport,
    evaluate_multi_implant_parallelism_and_crestal_spacing,
)
import sys
from pathlib import Path

_SLICER_MOD_DIR = str(Path(__file__).resolve().parents[1] / "slicer" / "ImplantVN")
if _SLICER_MOD_DIR not in sys.path:
    sys.path.insert(0, _SLICER_MOD_DIR)

from ImplantVNLib.logic.guide_window_step import (
    GuideWindowStepError,
    guide_seating_stability_diagnostics,
)
from ImplantVNLib.logic.prosthetic_step import prosthetic_contact_and_channel_qc
from ImplantVNLib.logic.real_plan import multi_implant_parallelism_summary


def make_box(low: Tuple[float, float, float], high: Tuple[float, float, float]) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, z0 = low
    x1, y1, z1 = high
    v = np.array(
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
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
            [4, 5, 6],
            [4, 6, 7],
        ],
        dtype=np.int64,
    )
    return v, f


def make_hollow_box(
    outer_half_xy: float,
    inner_half_xy: float,
    z0: float,
    z_cavity_top: float,
    z_outer_top: float,
) -> Tuple[np.ndarray, np.ndarray]:
    o = outer_half_xy
    i = inner_half_xy
    v = np.array(
        [
            [-o, -o, z0],
            [o, -o, z0],
            [o, o, z0],
            [-o, o, z0],
            [-o, -o, z_outer_top],
            [o, -o, z_outer_top],
            [o, o, z_outer_top],
            [-o, o, z_outer_top],
            [-i, -i, z0],
            [i, -i, z0],
            [i, i, z0],
            [-i, i, z0],
            [-i, -i, z_cavity_top],
            [i, -i, z_cavity_top],
            [i, i, z_cavity_top],
            [-i, i, z_cavity_top],
        ],
        dtype=np.float64,
    )
    faces = [
        [4, 5, 6],
        [4, 6, 7],
        [12, 14, 13],
        [12, 15, 14],
    ]
    for k in range(4):
        kn = (k + 1) % 4
        faces.append([k, kn, 4 + kn])
        faces.append([k, 4 + kn, 4 + k])
        faces.append([8 + k, 12 + kn, 8 + kn])
        faces.append([8 + k, 12 + k, 12 + kn])
        faces.append([k, 8 + kn, kn])
        faces.append([k, 8 + k, 8 + kn])
    return v, np.asarray(faces, dtype=np.int64)


def random_se3_1000mm(seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    direction = rng.normal(size=3)
    direction /= float(np.linalg.norm(direction))
    return rot, 1000.0 * direction


def transform_mesh(
    mesh: Tuple[np.ndarray, np.ndarray],
    rot: np.ndarray,
    trans: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    v, f = mesh
    return (v @ rot.T) + trans[None, :], f.copy()


def _equilateral_tripod(side: float = 30.0) -> Tuple[np.ndarray, np.ndarray]:
    h = side * math.sqrt(3.0) / 2.0
    v = np.array([[0.0, 0.0, 0.0], [side, 0.0, 0.0], [0.5 * side, h, 0.0]], dtype=np.float64)
    f = np.array([[0, 1, 2]], dtype=np.int64)
    return v, f


def _valid_pass_tripod() -> GuideTripodStabilityReport:
    v, f = _equilateral_tripod(30.0)
    return evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[15.0, 30.0 * math.sqrt(3.0) / 6.0, 5.0]],
        min_support_margin_mm=4.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=200.0,
        sleeve_ids=("SLV-46",),
    )


def _valid_fail_tripod() -> GuideTripodStabilityReport:
    v, f = _equilateral_tripod(30.0)
    return evaluate_guide_seating_tripod_stability(
        v,
        f,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[40.0, -5.0, 5.0]],
        min_support_margin_mm=2.0,
        min_support_polygon_area_mm2=200.0,
        min_ap_spread_mm=20.0,
        min_active_contact_area_mm2=200.0,
        sleeve_ids=("SLV-47",),
    )


def _valid_fail_retention() -> RetentionUndercutBalanceQC:
    # Asymmetric arch: left wall tilted 20 deg undercut, right wall vertical (0 deg) -> bilateral asymmetry FAIL only.
    ang_l = math.radians(20.0)
    dx_l = 6.0 * math.tan(ang_l)
    verts = np.array(
        [
            # Left wall around x=-20, normal pointing (-cos 20, 0, -sin 20) -> n . (0,0,-1) = +sin 20 > 0 (undercut)
            [-20.0, -4.0, 0.0],
            [-20.0, 4.0, 0.0],
            [-20.0 - dx_l, 4.0, 6.0],
            [-20.0 - dx_l, -4.0, 6.0],
            # Right wall around x=+20, vertical normal (+1, 0, 0) -> n . (0,0,-1) = 0 (retention)
            [20.0, -4.0, 0.0],
            [20.0, 4.0, 0.0],
            [20.0, 4.0, 6.0],
            [20.0, -4.0, 6.0],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]], dtype=np.int64)
    return evaluate_insertion_retention_undercut_balance(
        verts,
        faces,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        min_retention_area_fraction=0.40,
        max_undercut_area_fraction=0.60,
        max_bilateral_asymmetry=0.20,
    )


def _cone_axis_rad(ref: np.ndarray, theta_rad: float, az_deg: float) -> np.ndarray:
    r = np.asarray(ref, dtype=np.float64)
    r = r / float(np.linalg.norm(r))
    trial = np.array([1.0, 0.0, 0.0]) if abs(float(r[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
    e1 = trial - float(np.dot(trial, r)) * r
    e1 /= float(np.linalg.norm(e1))
    e2 = np.cross(r, e1)
    az = math.radians(az_deg)
    u = math.cos(theta_rad) * r + math.sin(theta_rad) * (math.cos(az) * e1 + math.sin(az) * e2)
    return u / float(np.linalg.norm(u))


def _make_slotted_overhang_crown(slot_half_width: float = 0.2, back_x: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Astra P0 #96 slotted crown under a z=[8,10] overhang with a 2*slot_half_width exterior slot."""
    p = [
        (-5.0, -5.0),
        (5.0, -5.0),
        (5.0, -slot_half_width),
        (back_x, -2.0),
        (back_x, 2.0),
        (5.0, slot_half_width),
        (5.0, 5.0),
        (-5.0, 5.0),
    ]
    outer_ring = [0, 1, 2, 5, 6, 7]
    verts = np.array(
        [[*p[i], h] for h in (0.0, 8.0, 10.0) for i in (outer_ring if h == 10.0 else range(8))],
        dtype=np.float64,
    )
    faces = [
        [0, 3, 1],
        [1, 3, 2],
        [0, 7, 3],
        [3, 7, 4],
        [4, 7, 6],
        [4, 6, 5],
        [10, 11, 12],
        [10, 12, 13],
    ] + [[16, i, i + 1] for i in range(17, 21)]
    for a, b in [(list(range(8)), list(range(8, 16))), ([i + 8 for i in outer_ring], list(range(16, 22)))]:
        for i in range(len(a)):
            faces.extend([[a[i - 1], a[i], b[i]], [a[i - 1], b[i], b[i - 1]]])
    return verts, np.asarray(faces, dtype=np.int64)


# =============================================================================
# 1. P0 #96: Continuous 360-deg horizontal enclosure (zero discrete-ray blind spot)
# =============================================================================


@pytest.mark.parametrize("deg", [0.0, 7.5, 15.0, 22.5, 37.3, 90.0, 179.9, 180.0, 180.1, 273.5])
def test_01_p0_96_narrow_04mm_exterior_slot_caught_at_every_rotation(deg: float) -> None:
    v, f = _make_slotted_overhang_crown(slot_half_width=0.2, back_x=0.8)
    rot_z = Rotation.from_euler("z", deg, degrees=True).as_matrix()
    v_rot = v @ rot_z.T
    qc = evaluate_screw_channel_emergence(
        (v_rot, f),
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
    )
    assert qc.outer_radial_clearance_mm == pytest.approx(0.8, abs=1e-9)
    assert qc.lateral_wall_perforation is True
    assert qc.min_wall_thickness_mm == pytest.approx(-0.2, abs=1e-9)
    assert qc.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(None, qc)["status"] == "FAIL"


@pytest.mark.parametrize("seed", [11, 102, 777])
def test_02_p0_96_ultranarrow_0001mm_slot_caught_under_arbitrary_se3_1000mm(seed: int) -> None:
    v, f = _make_slotted_overhang_crown(slot_half_width=0.0005, back_x=0.8)
    rot, trans = random_se3_1000mm(seed)
    z_rot = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    qc = evaluate_screw_channel_emergence(
        transform_mesh((v, f), rot, trans),
        implant_platform_lps=trans,
        implant_axis_lps=z_rot,
        crown_occlusal_axis_lps=z_rot,
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
    )
    assert qc.outer_radial_clearance_mm == pytest.approx(0.8, abs=1e-7)
    assert qc.lateral_wall_perforation is True
    assert qc.min_wall_thickness_mm == pytest.approx(-0.2, abs=1e-7)
    assert qc.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(None, qc)["status"] == "FAIL"


# =============================================================================
# 2. P1 #96a: Symmetric bidirectional outer-vs-inner wall thickness + edge-edge
# =============================================================================


def test_03_p1_96a_outer_dent_opposite_flat_inner_wall_reports_exact_02mm_fail() -> None:
    v, f = make_hollow_box(5.0, 2.0, 0.0, 6.0, 10.0)
    v_dent = np.vstack([v, [2.2, 0.0, 3.0]])
    f_dent = np.vstack([np.delete(f, [10, 11], axis=0), [[1, 2, 16], [2, 6, 16], [6, 5, 16], [5, 1, 16]]])

    qc = evaluate_screw_channel_emergence(
        (v_dent, f_dent),
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
    )
    assert qc.outer_radial_clearance_mm == pytest.approx(2.2, abs=1e-9)
    assert qc.lateral_wall_perforation is False
    assert qc.min_wall_thickness_mm == pytest.approx(0.2, abs=1e-9)
    assert qc.wall_thickness_ok is False
    assert qc.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(None, qc)["status"] == "FAIL"

    # SE(3) 1000 mm invariance on the dented hollow crown.
    rot, trans = random_se3_1000mm(2026)
    z_rot = rot @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    qc_moved = evaluate_screw_channel_emergence(
        transform_mesh((v_dent, f_dent), rot, trans),
        implant_platform_lps=trans,
        implant_axis_lps=z_rot,
        crown_occlusal_axis_lps=z_rot,
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
    )
    assert qc_moved.min_wall_thickness_mm == pytest.approx(0.2, abs=1e-7)
    assert qc_moved.status == "FAIL"


def test_04_p1_96a_skew_outer_ridge_edge_near_inner_corner_edge_caught() -> None:
    # Hollow box outer [-5,5]^2x[0,10], inner [-2,2]^2x[0,6]; pinch outer x=+5/+y=+5 corner diagonally
    # so an outer edge passes within ~0.28 mm of the vertical inner corner edge (2, 2, z in [0,6])
    # while outer vertices stay away from inner vertices.
    v, f = make_hollow_box(5.0, 2.0, 0.0, 6.0, 10.0)
    v_mod = v.copy()
    # Replace outer +x wall (indices 1,2,6,5) with a ridge edge from (2.25, -0.5, 1.5) to (2.25, 0.5, 4.5)
    # Wait: even sharper skew-edge test: put ridge edge on x=+5 face from (2.2, -3.0, 3.0) to (2.2, 3.0, 3.0)
    # crossing opposite inner vertical edge (2.0, 2.0, z) at (2.2, 2.0, 3.0) -> exact 0.2 mm!
    # All outer vertices are at y=+-3 (dist >= 1.0 from inner wall y=+-2 at x=2? At (2.2,3,3) dist to (2,2,3) is sqrt(1.04)=1.02 mm!),
    # while all inner vertices are at z=0 or z=6 (dist >= 3.0 from z=3)!
    # So BOTH vertex->tri checks see >= 1.02 mm, ONLY edge-edge clearance sees exact 0.20 mm!
    v_ridge = np.vstack([v_mod, [[2.2, -3.0, 3.0], [2.2, 3.0, 3.0]]])
    # Indices: 1=(5,-5,0), 2=(5,5,0), 6=(5,5,10), 5=(5,-5,10); new 16=(2.2,-3,3), 17=(2.2,3,3)
    new_faces = [
        [1, 2, 16],
        [2, 17, 16],
        [2, 6, 17],
        [6, 5, 17],
        [5, 16, 17],
        [5, 1, 16],
    ]
    f_ridge = np.vstack([np.delete(f, [10, 11], axis=0), new_faces])
    qc = evaluate_screw_channel_emergence(
        (v_ridge, f_ridge),
        implant_platform_lps=(0.0, 0.0, 0.0),
        implant_axis_lps=(0.0, 0.0, 1.0),
        crown_occlusal_axis_lps=(0.0, 0.0, 1.0),
        channel_radius_mm=1.0,
        max_angulation_deg=20.0,
        min_wall_thickness_mm=0.5,
    )
    assert qc.min_wall_thickness_mm == pytest.approx(0.2, abs=1e-9)
    assert qc.wall_thickness_ok is False
    assert qc.status == "FAIL"


# =============================================================================
# 3. P1 #96b: Face-interior crown-antagonist overlap detection & summary consistency
# =============================================================================


def test_05_p1_96b_astra_face_interior_box_overlap_reports_depth_area_and_fail() -> None:
    crown = make_box((-1.0, -1.0, -1.0), (1.0, 1.0, 0.0))
    antag = make_box((-0.9, -0.9, -0.5), (0.9, 0.9, 1.0))

    c = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
    )
    assert c.min_occlusal_clearance_mm == pytest.approx(-0.5, abs=1e-9)
    assert c.occlusal_penetration_area_mm2 is not None
    assert c.occlusal_penetration_area_mm2 == pytest.approx(3.24, rel=0.02)
    assert c.occlusal_status == "FAIL"
    assert c.status == "FAIL"

    summary = prosthetic_contact_and_channel_qc(c)
    assert summary["status"] == "FAIL"
    assert summary["contact_map"]["occlusal_status"] == "FAIL"
    assert summary["contact_map"]["min_occlusal_clearance_mm"] == pytest.approx(-0.5, abs=1e-9)

    # SE(3) 1000 mm invariance on face-interior overlap.
    rot, trans = random_se3_1000mm(96)
    c_moved = compute_prosthetic_contact_map(
        transform_mesh(crown, rot, trans),
        antagonist_mesh=transform_mesh(antag, rot, trans),
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
    )
    assert c_moved.min_occlusal_clearance_mm == pytest.approx(c.min_occlusal_clearance_mm, abs=1e-9)
    assert c_moved.occlusal_penetration_area_mm2 == pytest.approx(c.occlusal_penetration_area_mm2, abs=1e-9)
    assert c_moved.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(c_moved)["status"] == "FAIL"


def test_06_p1_96b_ultranarrow_needle_and_proximal_face_interior_overlap_fail() -> None:
    # Ultra-narrow 0.02 mm x 0.02 mm needle offset between 1/20 grid lines poking 0.5 mm into top face.
    crown = make_box((-1.0, -1.0, -1.0), (1.0, 1.0, 0.0))
    needle = make_box((0.02, 0.02, -0.5), (0.04, 0.04, 1.0))
    c_needle = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=needle,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
    )
    assert c_needle.min_occlusal_clearance_mm == pytest.approx(-0.5, abs=1e-6)
    assert c_needle.occlusal_penetration_area_mm2 is not None and c_needle.occlusal_penetration_area_mm2 > 0.0
    assert c_needle.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(c_needle)["status"] == "FAIL"

    # Proximal (mesial) face-interior overlap where crown vertices stay outside mesial block.
    mesial_block = make_box((-2.0, -0.8, -0.8), (-0.6, 0.8, -0.2))
    c_mes = compute_prosthetic_contact_map(
        crown,
        mesial_mesh=mesial_block,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
    )
    assert c_mes.min_mesial_clearance_mm == pytest.approx(-0.4, abs=1e-6)
    assert c_mes.mesial_penetration_area_mm2 is not None and c_mes.mesial_penetration_area_mm2 > 0.0
    assert c_mes.mesial_status == "FAIL"
    assert c_mes.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(c_mes)["status"] == "FAIL"

    # Shallow face-interior overlap within penetration_tol_mm=0.05 passes when inside band (-0.05, 0.15).
    shallow_antag = make_box((-0.9, -0.9, -0.02), (0.9, 0.9, 1.0))
    c_tol = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=shallow_antag,
        occlusal_contact_band_mm=(-0.05, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.05,
    )
    assert c_tol.min_occlusal_clearance_mm == pytest.approx(-0.02, abs=1e-6)
    assert c_tol.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert c_tol.status == "PASS"
    assert prosthetic_contact_and_channel_qc(c_tol)["status"] == "PASS"


# =============================================================================
# 4. P1 #97: Per-component closed-manifold signed volume check
# =============================================================================


def test_07_p1_97_large_outward_box_cannot_mask_separate_inverted_frustum() -> None:
    z = (0.0, 0.0, 1.0)
    v, f = make_box((-3.0, -3.0, 0.0), (3.0, 3.0, 6.0))
    frustum_v = 0.75 * v * np.array([[1.0, 1.0, 1.0]] * 4 + [[0.75, 0.75, 1.0]] * 4, dtype=np.float64)
    v_both = np.vstack([v, frustum_v + np.array([10.0, 0.0, 0.0])])

    # Both outward -> runs normally and reports exact 33.16% undercut FAIL.
    q_ok = evaluate_insertion_retention_undercut_balance(
        v_both,
        np.vstack([f, f + 8]),
        insertion_axis_lps=z,
        min_retention_area_fraction=0.8,
        max_undercut_area_fraction=0.1,
        max_bilateral_asymmetry=1.0,
    )
    assert q_ok.status == "FAIL"
    assert q_ok.undercut_area_fraction == pytest.approx(0.33155876029228265, abs=1e-9)
    assert q_ok.failure_reasons == (
        RETENTION_FAIL_REASON_RETENTION_BELOW_MIN,
        RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX,
    )

    # Outward box + inverted frustum -> MUST fail closed with InsertionError.
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(
            v_both,
            np.vstack([f, f[:, ::-1] + 8]),
            insertion_axis_lps=z,
            min_retention_area_fraction=0.8,
            max_undercut_area_fraction=0.1,
            max_bilateral_asymmetry=1.0,
        )

    # Open shell + separate inverted closed shell -> MUST STILL fail closed with InsertionError.
    f_open_box = f[:-2]  # remove top cap so first shell is open (boundary edges exist)
    with pytest.raises(InsertionError):
        evaluate_insertion_retention_undercut_balance(
            v_both,
            np.vstack([f_open_box, f[:, ::-1] + 8]),
            insertion_axis_lps=z,
            min_retention_area_fraction=0.1,
            max_undercut_area_fraction=0.9,
            max_bilateral_asymmetry=1.0,
        )

    # Open shell + separate outward closed shell -> preserves open IOS shells cleanly.
    q_mixed = evaluate_insertion_retention_undercut_balance(
        v_both,
        np.vstack([f_open_box, f + 8]),
        insertion_axis_lps=z,
        min_retention_area_fraction=0.1,
        max_undercut_area_fraction=0.9,
        max_bilateral_asymmetry=1.0,
    )
    assert q_mixed.status == "PASS"


# =============================================================================
# 5. P1 #95/#97: PHI/CamelCase/quoted/pipe/>=9-digit/F06 + strict reason allowlist
# =============================================================================


@pytest.mark.parametrize(
    ("bad_payload", "secret_tokens"),
    [
        ("PatientBirthDate=20000101", ("PatientBirthDate", "20000101")),
        ('"PatientID":"QA"', ("PatientID", "QA")),
        ("IMP-PatientName|TEST", ("PatientName", "TEST")),
        ("MyPatientBirthDate20000101", ("MyPatientBirthDate", "20000101")),
        ("IMP-BirthDate|20000101", ("BirthDate", "20000101")),
        ("IMP-DateOfBirth:20000101", ("DateOfBirth", "20000101")),
        ("IMP-123456789", ("123456789",)),
        ("IMP-1234567890123", ("1234567890123",)),
        ("IMP-2000010112", ("2000010112",)),
        ("HU_CALIBRATED", ("HU_CALIBRATED",)),
        ("IMP_850HU", ("850HU",)),
        ("Misch_D2", ("Misch",)),
        ("Lekholm-Zarb", ("Lekholm", "Zarb")),
        ("gray-values", ("gray-values",)),
        ("IMP|RAW_PIPE", ("RAW_PIPE",)),
        ("IMP=RAW_EQ", ("RAW_EQ",)),
        ('"QUOTED_ID"', ("QUOTED_ID",)),
    ],
)
def test_08_p1_95_97_all_five_modules_block_phi_f06_and_disallowed_punctuation_zero_echo(
    bad_payload: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # 1. ivn/multi_implant.py (ImplantParallelismInput)
    with pytest.raises(MultiImplantError) as exc_mi:
        ImplantParallelismInput(bad_payload, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    for tok in secret_tokens:
        assert tok not in str(exc_mi.value)

    # 2. slicer/.../real_plan.py (multi_implant_parallelism_summary via mutated report)
    rep_clean = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("IMP-46", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep_clean.implants[0], "implant_id", bad_payload)
    with pytest.raises(ValueError) as exc_rp:
        multi_implant_parallelism_summary(rep_clean)
    for tok in secret_tokens:
        assert tok not in str(exc_rp.value)

    # 3. ivn/guide_hug.py (sleeve_id)
    v_tri, f_tri = _equilateral_tripod()
    with pytest.raises(HuggingError) as exc_gh:
        evaluate_guide_seating_tripod_stability(
            v_tri,
            f_tri,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(bad_payload,),
        )
    for tok in secret_tokens:
        assert tok not in str(exc_gh.value)

    # 4. ivn/insertion.py (RetentionUndercutBalanceQC.validate)
    qc_fail = _valid_fail_retention()
    object.__setattr__(qc_fail, "failure_reasons", (bad_payload,))
    with pytest.raises(InsertionError) as exc_ins:
        RetentionUndercutBalanceQC.validate(qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc_ins.value)

    # 5. slicer/.../guide_window_step.py (both tripod sleeve_id and retention failure_reasons)
    t_mut = _valid_pass_tripod()
    object.__setattr__(t_mut.sleeve_margins[0], "sleeve_id", bad_payload)
    with pytest.raises(GuideWindowStepError) as exc_gws1:
        guide_seating_stability_diagnostics(tripod_report=t_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_gws1.value)

    with pytest.raises(GuideWindowStepError) as exc_gws2:
        guide_seating_stability_diagnostics(retention_qc=qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc_gws2.value)

    # Also test mutated tripod failure_reasons directly.
    tf_mut = _valid_fail_tripod()
    object.__setattr__(tf_mut, "failure_reasons", (bad_payload,))
    with pytest.raises(HuggingError) as exc_gh2:
        GuideTripodStabilityReport.validate(tf_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_gh2.value)
    with pytest.raises(GuideWindowStepError) as exc_gws3:
        guide_seating_stability_diagnostics(tripod_report=tf_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_gws3.value)


def test_09_p1_95_97_strict_reason_code_allowlist_blocks_arbitrary_and_mismatched_reasons() -> None:
    # Genuine FAIL reports carry strictly allowlisted technical reason codes.
    qc_fail = _valid_fail_retention()
    assert qc_fail.failure_reasons == (RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX,)
    diag_ok = guide_seating_stability_diagnostics(retention_qc=qc_fail)
    assert diag_ok["phi_free"] is True
    assert diag_ok["blocking_reasons"] == [RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX]

    t_fail = _valid_fail_tripod()
    assert t_fail.failure_reasons == ("CANTILEVER_SLEEVE[SLV-47]",)
    diag_t = guide_seating_stability_diagnostics(tripod_report=t_fail)
    assert diag_t["phi_free"] is True
    assert diag_t["blocking_reasons"] == ["CANTILEVER_SLEEVE[SLV-47]"]

    # Arbitrary benign-looking free text OR mismatched enum code is rejected in BOTH validate() and diagnostics().
    for bad_reasons in (
        ("arbitrary free text note",),
        ("John Doe",),
        (RETENTION_FAIL_REASON_UNDERCUT_EXCEEDS_MAX,),  # mismatched with actual failure flag
        (RETENTION_FAIL_REASON_RETENTION_BELOW_MIN, RETENTION_FAIL_REASON_BILATERAL_ASYMMETRY_EXCEEDS_MAX),
    ):
        qc_bad = _valid_fail_retention()
        object.__setattr__(qc_bad, "failure_reasons", bad_reasons)
        with pytest.raises(InsertionError) as exc_r:
            RetentionUndercutBalanceQC.validate(qc_bad)
        for item in bad_reasons:
            assert item not in str(exc_r.value)
        with pytest.raises(GuideWindowStepError) as exc_g:
            guide_seating_stability_diagnostics(retention_qc=qc_bad)
        for item in bad_reasons:
            assert item not in str(exc_g.value)

    for bad_tripod_reasons in (
        ("arbitrary tripod note",),
        (TRIPOD_FAIL_REASON_AP_SPREAD_BELOW_MIN,),
        (TRIPOD_FAIL_REASON_SUPPORT_POLYGON_AREA_BELOW_MIN,),
        (TRIPOD_FAIL_REASON_ACTIVE_CONTACT_AREA_BELOW_MIN,),
        ("SLEEVE_MARGIN_BELOW_MIN[SLV-47]",),  # mismatched: sleeve is cantilever, not inside-below-min
    ):
        t_bad = _valid_fail_tripod()
        object.__setattr__(t_bad, "failure_reasons", bad_tripod_reasons)
        with pytest.raises(HuggingError):
            GuideTripodStabilityReport.validate(t_bad)
        with pytest.raises(GuideWindowStepError):
            guide_seating_stability_diagnostics(tripod_report=t_bad)


# =============================================================================
# 6. P2 #95: Cone-scaled KKT dual-balance tolerance in validate()
# =============================================================================


@pytest.mark.parametrize("cone_rad", [1e-12, 1e-10, 1e-8, 1e-6, math.radians(15.0)])
def test_10_p2_95_forged_two_point_support_on_equilateral_triple_rejected_in_validate(cone_rad: float) -> None:
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    sites = [
        ImplantParallelismInput(tag, (8.0 * i, 0.0, 0.0), _cone_axis_rad(z, cone_rad, 120.0 * i), 4.0)
        for i, tag in enumerate(("A", "B", "C"))
    ]
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        sites,
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=20.0,
        min_inter_implant_edge_mm=3.0,
    )
    assert rep.support_indices == (0, 1, 2)
    rep.validate()
    summ = multi_implant_parallelism_summary(rep)
    assert summ["support_indices"] == [0, 1, 2]

    # Forged 2-point support (0, 1), (0, 2), (1, 2) MUST be rejected directly inside validate() AND replace().
    for forged_sup in ((0, 1), (0, 2), (1, 2), (0,)):
        with pytest.raises(MultiImplantError):
            replace(rep, support_indices=forged_sup)
        rep_mut = replace(rep)
        object.__setattr__(rep_mut, "support_indices", forged_sup)
        with pytest.raises(MultiImplantError):
            MultiImplantParallelismReport.validate(rep_mut)
        with pytest.raises(ValueError):
            multi_implant_parallelism_summary(rep_mut)


# =============================================================================
# 7. AUDIT-V2102 R2 Regression Tests: P1-1 (open crown + tol>0 BnB) & P1-2 (22/22 PHI/F06)
# =============================================================================


def test_11_r2_p1_1a_open_crown_closed_tetrahedron_offgrid_penetration_caught() -> None:
    # Open-bottom crown [-5, 5]^2 x [-1, 0] (crown_closed=False) vs closed convex tetrahedron
    # antagonist poking 0.20 mm through z=0 between 20x20 grid lines.
    cv, cf = make_box((-5.0, -5.0, -1.0), (5.0, 5.0, 0.0))
    cf_open = cf[2:]  # remove bottom cap faces [0,2,1], [0,3,2]
    tv = np.array(
        [
            [5.0, 5.0, 0.05],
            [0.14, 0.24, -0.20],
            [0.14, 0.26, 1.0],
            [0.16, 0.24, 1.0],
        ],
        dtype=np.float64,
    )
    tf = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64)
    if sum(float(np.linalg.det(tv[tri])) for tri in tf) < 0.0:
        tf = tf[:, ::-1]

    c_open = compute_prosthetic_contact_map(
        (cv, cf_open),
        antagonist_mesh=(tv, tf),
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
    )
    assert c_open.min_occlusal_clearance_mm is not None and c_open.min_occlusal_clearance_mm < -1e-3
    assert c_open.occlusal_penetration_area_mm2 is not None and c_open.occlusal_penetration_area_mm2 > 0.0
    assert c_open.occlusal_status == "FAIL"
    assert c_open.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(c_open)["status"] == "FAIL"

    # SE(3) 1000 mm invariance on the open-crown off-grid penetration.
    rot, trans = random_se3_1000mm(1021)
    c_moved = compute_prosthetic_contact_map(
        transform_mesh((cv, cf_open), rot, trans),
        antagonist_mesh=transform_mesh((tv, tf), rot, trans),
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
    )
    assert c_moved.min_occlusal_clearance_mm == pytest.approx(c_open.min_occlusal_clearance_mm, abs=1e-4)
    assert c_moved.occlusal_penetration_area_mm2 is not None and c_moved.occlusal_penetration_area_mm2 > 0.0
    assert c_moved.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(c_moved)["status"] == "FAIL"

    # Non-penetrating flush-touching closed boxes on the same open crown must have 0 penetration (and PASS when in band).
    flush_inner = make_box((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0))
    c_flush_inner = compute_prosthetic_contact_map(
        (cv, cf_open),
        antagonist_mesh=flush_inner,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
    )
    assert c_flush_inner.min_occlusal_clearance_mm is not None and c_flush_inner.min_occlusal_clearance_mm >= 0.0
    assert c_flush_inner.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)

    flush_full = make_box((-5.0, -5.0, 0.0), (5.0, 5.0, 1.0))
    c_flush = compute_prosthetic_contact_map(
        (cv, cf_open),
        antagonist_mesh=flush_full,
        occlusal_contact_band_mm=(0.0, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
    )
    assert c_flush.min_occlusal_clearance_mm == pytest.approx(0.0, abs=1e-9)
    assert c_flush.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert c_flush.status == "PASS"
    assert prosthetic_contact_and_channel_qc(c_flush)["status"] == "PASS"


def test_12_r2_p1_1b_closed_crown_permitted_pad_cannot_mask_offgrid_crossed_bar() -> None:
    # Closed crown bar [-5, 5] x [-0.10, 0.10] x [-1, 0], permitted -0.01 mm contact pad
    # (within penetration_tol_mm=0.05), PLUS off-grid 0.20 mm-wide crossed bar poking -0.100 mm.
    crown = make_box((-5.0, -0.10, -1.0), (5.0, 0.10, 0.0))
    pad = make_box((-5.1, -0.20, -0.01), (-4.0, 0.20, 1.0))
    bar = make_box((0.14, -5.0, -0.10), (0.34, 5.0, 1.0))
    antag = (np.vstack([bar[0], pad[0]]), np.vstack([bar[1], pad[1] + len(bar[0])]))

    # Permitted pad alone passes with penetration_tol_mm=0.05.
    c_pad = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=pad,
        occlusal_contact_band_mm=(-0.05, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.05,
    )
    assert c_pad.min_occlusal_clearance_mm == pytest.approx(-0.01, abs=1e-6)
    assert c_pad.occlusal_penetration_area_mm2 == pytest.approx(0.0, abs=1e-12)
    assert c_pad.status == "PASS"
    assert prosthetic_contact_and_channel_qc(c_pad)["status"] == "PASS"

    # Adding the off-grid crossed bar (true sd=-0.100 mm < -0.05 tol) MUST FAIL in both map & summary.
    c_both = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag,
        occlusal_contact_band_mm=(-0.05, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.05,
    )
    assert c_both.min_occlusal_clearance_mm == pytest.approx(-0.10, abs=1e-4)
    assert c_both.occlusal_penetration_area_mm2 is not None and c_both.occlusal_penetration_area_mm2 > 0.0
    assert c_both.occlusal_status == "FAIL"
    assert c_both.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(c_both)["status"] == "FAIL"

    # SE(3) 1000 mm invariance on the pad + off-grid crossed bar repro.
    rot, trans = random_se3_1000mm(1022)
    c_moved = compute_prosthetic_contact_map(
        transform_mesh(crown, rot, trans),
        antagonist_mesh=transform_mesh(antag, rot, trans),
        occlusal_contact_band_mm=(-0.05, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.05,
    )
    assert c_moved.min_occlusal_clearance_mm == pytest.approx(-0.10, abs=1e-4)
    assert c_moved.occlusal_penetration_area_mm2 is not None and c_moved.occlusal_penetration_area_mm2 > 0.0
    assert c_moved.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(c_moved)["status"] == "FAIL"

    # Ultra-narrow 0.02 mm-wide crossed bar where only target->crown depth reaches -0.10 mm alongside pad.
    thin_bar = make_box((0.14, -5.0, -0.10), (0.16, 5.0, 1.0))
    antag_thin = (np.vstack([thin_bar[0], pad[0]]), np.vstack([thin_bar[1], pad[1] + len(thin_bar[0])]))
    c_thin = compute_prosthetic_contact_map(
        crown,
        antagonist_mesh=antag_thin,
        occlusal_contact_band_mm=(-0.05, 0.15),
        interproximal_contact_band_mm=(0.0, 0.15),
        penetration_tol_mm=0.05,
    )
    assert c_thin.min_occlusal_clearance_mm == pytest.approx(-0.10, abs=1e-4)
    assert c_thin.occlusal_penetration_area_mm2 is not None and c_thin.occlusal_penetration_area_mm2 > 0.0
    assert c_thin.status == "FAIL"
    assert prosthetic_contact_and_channel_qc(c_thin)["status"] == "FAIL"


@pytest.mark.parametrize(
    ("bad_payload", "secret_tokens"),
    [
        # All 22 AUDIT-V2102 P1-2 bypass payloads
        ("MRN12345", ("MRN12345", "12345")),
        ("DOB19850412", ("DOB19850412", "19850412")),
        ("CCCD012345", ("CCCD012345", "012345")),
        ("SSN12345", ("SSN12345", "12345")),
        ("R16MRN12345", ("R16MRN12345", "12345")),
        ("R16DOB19850412", ("R16DOB19850412", "19850412")),
        ("SITEPatientName", ("SITEPatientName", "PatientName")),
        ("SITEPatientID", ("SITEPatientID", "PatientID")),
        ("SITEPATIENTNAME", ("SITEPATIENTNAME", "PATIENTNAME")),
        ("SITEPATIENTID", ("SITEPATIENTID", "PATIENTID")),
        ("SITEPATIENTBIRTHDATE", ("SITEPATIENTBIRTHDATE", "BIRTHDATE")),
        ("H_U", ("H_U",)),
        ("H-U", ("H-U",)),
        ("SITE_H_U", ("SITE_H_U",)),
        ("SITEHU_CALIBRATED", ("SITEHU_CALIBRATED", "CALIBRATED")),
        ("SITEHU850", ("SITEHU850", "850")),
        ("SITED2", ("SITED2",)),
        ("SITEMISCH", ("SITEMISCH", "MISCH")),
        ("SITELEKHOLM", ("SITELEKHOLM", "LEKHOLM")),
        ("SITEZARB", ("SITEZARB", "ZARB")),
        ("GV_850", ("GV_850", "850")),
        ("SITEGV850", ("SITEGV850", "850")),
        # Additional required variants (OtherPatientNames, PatientBirthDate, CMND/SDT, Unicode dash, CamelCase)
        ("OtherPatientNames", ("OtherPatientNames",)),
        ("PatientBirthDate", ("PatientBirthDate",)),
        ("CMND012345", ("CMND012345", "012345")),
        ("SDT09123", ("SDT09123", "09123")),
        ("SITEMRN12345", ("SITEMRN12345", "12345")),
        ("SITEBIRTHDATE", ("SITEBIRTHDATE",)),
        ("SITEHOUNSFIELD", ("SITEHOUNSFIELD",)),
        ("SITED_2", ("SITED_2",)),
        ("SiteD2", ("SiteD2",)),
        ("G_V", ("G_V",)),
        ("G-V", ("G-V",)),
        ("SITE_G_V", ("SITE_G_V",)),
        ("H\u2013U", ("H\u2013U",)),
        # R3 closure of AUDIT-V2102R residual P1-1 (4 sibling patterns)
        ("123:456:7890", ("123:456:7890", "7890")),
        ("012:345:6789", ("012:345:6789", "6789")),
        ("123_456_7890", ("123_456_7890", "7890")),
        ("123.456.7890", ("123.456.7890", "7890")),
        ("123;456;7890", ("123;456;7890", "7890")),
        ("123|456|7890", ("123|456|7890", "7890")),
        ("StudyID-SYN", ("StudyID", "SYN")),
        ("AccessionNumber-TEST", ("AccessionNumber", "TEST")),
        ("SeriesInstanceUID-1", ("SeriesInstanceUID",)),
        ("SITEhu_850", ("SITEhu_850", "850")),
        ("SITEgv_850", ("SITEgv_850", "850")),
        ("SITEgv_calibrated", ("SITEgv_calibrated", "calibrated")),
        ("D__2", ("D__2",)),
        ("D - 2", ("D - 2",)),
        ("D. 2", ("D. 2",)),
        ("SITEd2", ("SITEd2",)),
    ],
)
def test_13_r2_p1_2_all_22_phi_and_f06_bypasses_blocked_zero_echo_across_all_5_modules(
    bad_payload: str,
    secret_tokens: Tuple[str, ...],
) -> None:
    # 1. ivn/multi_implant.py
    with pytest.raises(MultiImplantError) as exc_mi:
        ImplantParallelismInput(bad_payload, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0)
    for tok in secret_tokens:
        assert tok not in str(exc_mi.value)

    # 2. slicer/.../real_plan.py
    rep_clean = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput("IMP-45", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("IMP-46", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    object.__setattr__(rep_clean.implants[0], "implant_id", bad_payload)
    with pytest.raises(ValueError) as exc_rp:
        multi_implant_parallelism_summary(rep_clean)
    for tok in secret_tokens:
        assert tok not in str(exc_rp.value)

    # 3. ivn/guide_hug.py
    v_tri, f_tri = _equilateral_tripod()
    with pytest.raises(HuggingError) as exc_gh:
        evaluate_guide_seating_tripod_stability(
            v_tri,
            f_tri,
            insertion_axis_lps=(0.0, 0.0, -1.0),
            sleeve_centers_lps=[[15.0, 8.0, 0.0]],
            min_support_margin_mm=1.0,
            min_support_polygon_area_mm2=10.0,
            min_ap_spread_mm=5.0,
            min_active_contact_area_mm2=10.0,
            sleeve_ids=(bad_payload,),
        )
    for tok in secret_tokens:
        assert tok not in str(exc_gh.value)

    # 4. ivn/insertion.py
    qc_fail = _valid_fail_retention()
    object.__setattr__(qc_fail, "failure_reasons", (bad_payload,))
    with pytest.raises(InsertionError) as exc_ins:
        RetentionUndercutBalanceQC.validate(qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc_ins.value)

    # 5. slicer/.../guide_window_step.py (sleeve_id, tripod failure_reasons, retention failure_reasons)
    t_mut = _valid_pass_tripod()
    object.__setattr__(t_mut.sleeve_margins[0], "sleeve_id", bad_payload)
    with pytest.raises(GuideWindowStepError) as exc_gws1:
        guide_seating_stability_diagnostics(tripod_report=t_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_gws1.value)

    with pytest.raises(GuideWindowStepError) as exc_gws2:
        guide_seating_stability_diagnostics(retention_qc=qc_fail)
    for tok in secret_tokens:
        assert tok not in str(exc_gws2.value)

    tf_mut = _valid_fail_tripod()
    object.__setattr__(tf_mut, "failure_reasons", (bad_payload,))
    with pytest.raises(HuggingError) as exc_gh2:
        GuideTripodStabilityReport.validate(tf_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_gh2.value)
    with pytest.raises(GuideWindowStepError) as exc_gws3:
        guide_seating_stability_diagnostics(tripod_report=tf_mut)
    for tok in secret_tokens:
        assert tok not in str(exc_gws3.value)


@pytest.mark.parametrize(
    "clean_label",
    [
        "vùng bên:1",
        "nguyên nhân:1",
        "tên:46",
        "đơn:46",
        "IMP-46",
        "Guide-16",
        "ARCH-U1",
        "QUAD-1",
        "FDI-16",
        "Site-11.A",
        "3D",
        "huấn_luyện_mô_hình",
        "thu_nghiem_1",
        "chu_vi_1",
        "adobe",
    ],
)
def test_14_r2_p1_2_legitimate_vietnamese_and_clinical_labels_stay_clean(clean_label: str) -> None:
    # Multi-implant + real_plan summary accept clean label
    rep = evaluate_multi_implant_parallelism_and_crestal_spacing(
        [
            ImplantParallelismInput(clean_label, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
            ImplantParallelismInput("IMP-47", (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0),
        ],
        max_straight_half_angle_deg=8.0,
        max_angled_half_angle_deg=17.0,
        min_inter_implant_edge_mm=3.0,
    )
    summ = multi_implant_parallelism_summary(rep)
    assert summ["phi_free"] is True
    assert clean_label in summ["implant_ids"]

    # Guide tripod + guide_window_step diagnostics accept clean label
    v_tri, f_tri = _equilateral_tripod()
    t_rep = evaluate_guide_seating_tripod_stability(
        v_tri,
        f_tri,
        insertion_axis_lps=(0.0, 0.0, -1.0),
        sleeve_centers_lps=[[15.0, 8.0, 0.0]],
        min_support_margin_mm=1.0,
        min_support_polygon_area_mm2=10.0,
        min_ap_spread_mm=5.0,
        min_active_contact_area_mm2=10.0,
        sleeve_ids=(clean_label,),
    )
    diag = guide_seating_stability_diagnostics(tripod_report=t_rep)
    assert diag["phi_free"] is True
    assert diag["overall_status"] == "PASS"
