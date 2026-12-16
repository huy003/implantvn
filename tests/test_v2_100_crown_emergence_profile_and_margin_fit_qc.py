"""V2-100 (BSP-M7): Crown emergence profile angle, cervical margin fit & margin-line continuity QC tests."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
from collections import UserList, deque
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import pytest

from ivn.crown_bottom import (
    CrownBottomError,
    EmergenceProfileQC,
    evaluate_crown_emergence_profile_and_margin_fit,
)
from ivn.margin_line import (
    MarginLineContinuityQC,
    MarginLineError,
    evaluate_margin_line_continuity_and_curvature,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_MOD = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_MOD) not in sys.path:
    sys.path.insert(0, str(SLICER_MOD))

from ImplantVNLib.logic.real_sample import load_real_bundle
from ImplantVNLib.logic.tooth_seg_step import (
    EmergenceMarginQCError,
    emergence_and_margin_qc_summary,
)
from ImplantVNLib.logic.workflow_gate import WorkflowGate


# --------------------------------------------------------------------------------------------------
# Synthetic analytical builders
# --------------------------------------------------------------------------------------------------
def _make_closed_crown_mesh(
    z_levels: Tuple[float, ...],
    radius_fn: Callable[[float, float], float],
    *,
    n_theta: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a watertight outward-oriented lofted crown mesh centered on +Z axis."""
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    n_rings = len(z_levels)
    verts = []
    for z in z_levels:
        for th in thetas:
            r = float(radius_fn(float(z), float(th)))
            verts.append([r * math.cos(th), r * math.sin(th), float(z)])
    bot_center_idx = len(verts)
    verts.append([0.0, 0.0, float(z_levels[0])])
    top_center_idx = len(verts)
    verts.append([0.0, 0.0, float(z_levels[-1])])

    faces = []
    # Side walls (outward normals)
    for k in range(n_rings - 1):
        base0 = k * n_theta
        base1 = (k + 1) * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            v00 = base0 + i
            v01 = base0 + j
            v10 = base1 + i
            v11 = base1 + j
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])
    # Bottom cap (outward normal = -Z)
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([bot_center_idx, j, i])
    # Top cap (outward normal = +Z)
    top_base = (n_rings - 1) * n_theta
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([top_center_idx, top_base + i, top_base + j])

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_circle_loop(
    radius_mm: float,
    z_mm: float = 0.5,
    *,
    n_pts: int = 48,
    scallop_amp_mm: float = 0.0,
) -> np.ndarray:
    thetas = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    xs = radius_mm * np.cos(thetas)
    ys = radius_mm * np.sin(thetas)
    zs = z_mm + scallop_amp_mm * np.cos(2.0 * thetas)
    return np.column_stack((xs, ys, zs))


def _rodrigues_matrix(axis: Tuple[float, float, float], angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    kx, ky, kz = a
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


def _se3_transform(pts: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    return pts @ R.T + t[None, :]


def _smooth_20deg_case(
    *,
    gap_radial_mm: float = 0.02,
    collar_z_mm: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r0 = 2.0
    tan20 = math.tan(math.radians(20.0))
    v, f = _make_closed_crown_mesh(
        (0.0, 1.5, 3.0, 6.0),
        lambda z, _th: r0 + z * tan20,
        n_theta=48,
    )
    r_margin = r0 + collar_z_mm * tan20 + gap_radial_mm
    margin = _make_circle_loop(r_margin, z_mm=collar_z_mm, n_pts=48)
    return v, f, margin


def _default_emergence_kwargs(**overrides):
    kw = dict(
        implant_platform_lps=(0.0, 0.0, 0.0),
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        max_emergence_angle_deg=35.0,
        max_margin_gap_mm=0.10,
        min_cervical_collar_height_mm=0.30,
        emergence_zone_height_mm=3.0,
        crown_id="CRN-36",
    )
    kw.update(overrides)
    return kw


def _default_margin_kwargs(**overrides):
    kw = dict(
        occlusal_axis_lps=(0.0, 0.0, 1.0),
        max_segment_length_mm=1.0,
        max_curvature_inv_mm=0.60,
        min_loop_perimeter_mm=10.0,
        max_vertical_step_mm=0.50,
    )
    kw.update(overrides)
    return kw


class _EvilFloat(float):
    pass


class _EvilInt(int):
    pass


class _EvilStr(str):
    pass


# --------------------------------------------------------------------------------------------------
# 1. Emergence Profile Angle & Cervical Margin Adaptation QC Tests
# --------------------------------------------------------------------------------------------------
def test_smooth_20deg_conical_emergence_passes_exact():
    v, f, margin = _smooth_20deg_case(gap_radial_mm=0.02, collar_z_mm=0.5)
    qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    assert qc.status == "PASS"
    assert qc.passed is True
    assert qc.failure_reasons == ()
    assert qc.crown_id == "CRN-36"
    assert abs(qc.max_emergence_angle_deg_measured - 20.0) < 1e-9
    assert qc.mean_emergence_angle_deg_measured <= qc.max_emergence_angle_deg_measured + 1e-12
    assert qc.mean_emergence_angle_deg_measured > 19.5
    # Normal distance from radially-offset point to 20-deg cone is dr * cos(20 deg)
    expected_gap = 0.02 * math.cos(math.radians(20.0))
    assert abs(qc.max_margin_gap_mm_measured - expected_gap) < 2e-3
    assert 0.0 <= qc.rms_margin_gap_mm_measured <= qc.max_margin_gap_mm_measured + 1e-12
    assert abs(qc.cervical_collar_height_mm_measured - 0.5) < 1e-12
    assert qc.measurement_label == "ESTIMATED"
    assert qc.review_status == "draft_ai"
    assert qc.requires_doctor_confirmation is True


def test_convex_55deg_mushroom_flare_fails():
    r0 = 2.0
    tan55 = math.tan(math.radians(55.0))

    def mushroom_r(z: float, _th: float) -> float:
        if z <= 1.5:
            return r0 + z * tan55
        # Curves back inward occlusally (convex mushroom)
        return r0 + 1.5 * tan55 - 0.15 * (z - 1.5)

    v, f = _make_closed_crown_mesh((0.0, 0.75, 1.5, 3.0, 5.5), mushroom_r, n_theta=48)
    margin = _make_circle_loop(r0 + 0.5 * tan55, z_mm=0.5, n_pts=48)
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert "emergence_angle_exceeds_max" in qc.failure_reasons
    assert abs(qc.max_emergence_angle_deg_measured - 55.0) < 1e-6


def test_localized_one_quadrant_buccal_flare_fails_not_averaged():
    r0 = 2.0
    tan15 = math.tan(math.radians(15.0))
    tan52 = math.tan(math.radians(52.0))

    def one_quadrant_r(z: float, th: float) -> float:
        # Only narrow buccal arc [-pi/6, +pi/6] flares to 52 deg; rest is smooth 15 deg
        ang = math.atan2(math.sin(th), math.cos(th))
        if abs(ang) <= math.pi / 6.0:
            blend = math.cos(3.0 * ang)  # 1.0 at buccal apex (th=0), 0 at +/-30 deg
            slope = tan15 + blend * (tan52 - tan15)
        else:
            slope = tan15
        return r0 + z * slope

    v, f = _make_closed_crown_mesh((0.0, 1.0, 2.0, 3.0, 5.0), one_quadrant_r, n_theta=72)
    thetas = np.linspace(0.0, 2.0 * math.pi, 72, endpoint=False)
    margin = np.column_stack(
        (
            [one_quadrant_r(0.5, float(t)) * math.cos(float(t)) for t in thetas],
            [one_quadrant_r(0.5, float(t)) * math.sin(float(t)) for t in thetas],
            np.full(72, 0.5),
        )
    )
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.failure_reasons == ("emergence_angle_exceeds_max",)
    assert qc.max_emergence_angle_deg_measured > 51.5
    assert qc.mean_emergence_angle_deg_measured < 30.0  # Azimuth mean stayed low, localized flare caught!


def test_tight_margin_pass_vs_gaping_margin_fail():
    v_ok, f_ok, m_ok = _smooth_20deg_case(gap_radial_mm=0.02, collar_z_mm=0.5)
    qc_ok = evaluate_crown_emergence_profile_and_margin_fit(
        v_ok, f_ok, m_ok, **_default_emergence_kwargs(max_margin_gap_mm=0.08)
    )
    assert qc_ok.status == "PASS"
    assert qc_ok.max_margin_gap_mm_measured < 0.025

    v_bad, f_bad, m_bad = _smooth_20deg_case(gap_radial_mm=0.35, collar_z_mm=0.5)
    qc_bad = evaluate_crown_emergence_profile_and_margin_fit(
        v_bad, f_bad, m_bad, **_default_emergence_kwargs(max_margin_gap_mm=0.08)
    )
    assert qc_bad.status == "FAIL"
    assert qc_bad.failure_reasons == ("margin_gap_exceeds_max",)
    assert qc_bad.max_margin_gap_mm_measured > 0.30
    assert qc_bad.rms_margin_gap_mm_measured <= qc_bad.max_margin_gap_mm_measured + 1e-12


def test_cervical_collar_height_pass_fail_and_negative_fail_closed():
    v, f, m_hi = _smooth_20deg_case(gap_radial_mm=0.01, collar_z_mm=0.8)
    qc_hi = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, m_hi, **_default_emergence_kwargs(min_cervical_collar_height_mm=0.5)
    )
    assert qc_hi.status == "PASS"
    assert abs(qc_hi.cervical_collar_height_mm_measured - 0.8) < 1e-12

    _, _, m_lo = _smooth_20deg_case(gap_radial_mm=0.01, collar_z_mm=0.2)
    qc_lo = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, m_lo, **_default_emergence_kwargs(min_cervical_collar_height_mm=0.5)
    )
    assert qc_lo.status == "FAIL"
    assert qc_lo.failure_reasons == ("cervical_collar_height_below_min",)
    assert abs(qc_lo.cervical_collar_height_mm_measured - 0.2) < 1e-12

    # Margin below platform (z < 0) must fail closed with CrownBottomError
    m_neg = _make_circle_loop(2.0, z_mm=-0.25, n_pts=32)
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v, f, m_neg, **_default_emergence_kwargs())


def test_inverted_closed_crown_and_degenerate_face_rejected():
    v, f, margin = _smooth_20deg_case()
    f_inv = f[:, [0, 2, 1]]
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v, f_inv, margin, **_default_emergence_kwargs())

    # Degenerate zero-area triangle appended
    v_deg = np.vstack((v, v[0], v[0] + np.array([1.0, 0.0, 0.0]), v[0] + np.array([2.0, 0.0, 0.0])))
    n0 = len(v)
    f_deg = np.vstack((f, [[n0, n0 + 1, n0 + 2]]))
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v_deg, f_deg, margin, **_default_emergence_kwargs())


def test_crown_outside_emergence_zone_rejected():
    v, f, margin = _smooth_20deg_case()
    # Shift crown wholly above emergence_zone_height_mm=3.0
    v_high = v + np.array([0.0, 0.0, 5.0])
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v_high, f, margin, **_default_emergence_kwargs(emergence_zone_height_mm=3.0)
        )


def test_emergence_rejects_self_intersecting_margin_loop():
    v, f, _ = _smooth_20deg_case()
    bowtie = np.array(
        [[-2.0, -2.0, 0.5], [2.0, 2.0, 0.5], [2.0, -2.0, 0.5], [-2.0, 2.0, 0.5]],
        dtype=np.float64,
    )
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v, f, bowtie, **_default_emergence_kwargs())


def test_emergence_zero_hardcoded_thresholds_and_bounds():
    v, f, margin = _smooth_20deg_case()
    with pytest.raises(TypeError):
        evaluate_crown_emergence_profile_and_margin_fit(  # type: ignore[call-arg]
            v, f, margin, implant_platform_lps=(0, 0, 0), occlusal_axis_lps=(0, 0, 1)
        )
    for bad in (
        {"max_emergence_angle_deg": 0.0},
        {"max_emergence_angle_deg": 90.0},
        {"max_emergence_angle_deg": -10.0},
        {"max_margin_gap_mm": 0.0},
        {"max_margin_gap_mm": -0.05},
        {"min_cervical_collar_height_mm": -0.1},
        {"emergence_zone_height_mm": 0.0},
        {"occlusal_axis_lps": (0.0, 0.0, 0.0)},
    ):
        with pytest.raises(CrownBottomError):
            evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs(**bad))


def test_emergence_se3_1000mm_invariance_multi_rotation():
    r0 = 2.0
    tan18 = math.tan(math.radians(18.0))
    tan48 = math.tan(math.radians(48.0))

    def asymmetric_r(z: float, th: float) -> float:
        slope = tan18 + 0.5 * (1.0 + math.cos(th - 0.7)) * (tan48 - tan18) * 0.45
        return r0 + z * slope

    v, f = _make_closed_crown_mesh((0.0, 1.0, 2.0, 3.0, 5.5), asymmetric_r, n_theta=48)
    thetas = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
    margin = np.column_stack(
        (
            [(asymmetric_r(0.6, float(t)) + 0.04) * math.cos(float(t)) for t in thetas],
            [(asymmetric_r(0.6, float(t)) + 0.04) * math.sin(float(t)) for t in thetas],
            0.6 + 0.15 * np.sin(2.0 * thetas),
        )
    )
    platform = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref = evaluate_crown_emergence_profile_and_margin_fit(
        v,
        f,
        margin,
        **_default_emergence_kwargs(
            implant_platform_lps=platform,
            occlusal_axis_lps=axis,
            max_emergence_angle_deg=40.0,
        ),
    )

    transforms = [
        ((1.0, 2.0, 3.0), 0.73, (1000.0, -1000.0, 1000.0)),
        ((-2.0, 0.5, 1.0), 1.91, (-1250.0, 880.0, -940.0)),
        ((0.3, -1.7, 0.9), 2.47, (1100.0, 1100.0, -1100.0)),
        ((1.0, 0.0, 0.0), math.pi / 2.0, (0.0, 1500.0, -1500.0)),
        ((0.0, 1.0, -1.0), 1.11, (-1000.0, -1000.0, 1000.0)),
    ]
    for rot_axis, ang, shift in transforms:
        R = _rodrigues_matrix(rot_axis, ang)
        t = np.asarray(shift, dtype=np.float64)
        qc = evaluate_crown_emergence_profile_and_margin_fit(
            _se3_transform(v, R, t),
            f,
            _se3_transform(margin, R, t),
            **_default_emergence_kwargs(
                implant_platform_lps=R @ platform + t,
                occlusal_axis_lps=R @ axis,
                max_emergence_angle_deg=40.0,
            ),
        )
        assert qc.status == ref.status
        assert qc.passed is ref.passed
        assert qc.failure_reasons == ref.failure_reasons
        assert abs(qc.max_emergence_angle_deg_measured - ref.max_emergence_angle_deg_measured) < 1e-11
        assert abs(qc.mean_emergence_angle_deg_measured - ref.mean_emergence_angle_deg_measured) < 1e-11
        assert abs(qc.max_margin_gap_mm_measured - ref.max_margin_gap_mm_measured) < 1e-11
        assert abs(qc.rms_margin_gap_mm_measured - ref.rms_margin_gap_mm_measured) < 1e-11
        assert abs(qc.cervical_collar_height_mm_measured - ref.cervical_collar_height_mm_measured) < 1e-11


def test_emergence_accepts_standard_numpy_scalars():
    v, f, margin = _smooth_20deg_case()
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        v.astype(np.float32),
        f.astype(np.int32),
        margin.astype(np.float32),
        implant_platform_lps=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        occlusal_axis_lps=np.array([0, 0, 1], dtype=np.int32),
        max_emergence_angle_deg=np.float32(35.0),
        max_margin_gap_mm=np.float64(0.10),
        min_cervical_collar_height_mm=np.float32(0.30),
        emergence_zone_height_mm=np.int32(3),
        crown_id="CRN-36",
    )
    assert qc.status == "PASS"
    assert type(qc.max_emergence_angle_deg_measured) is float
    assert type(qc.n_margin_samples) is int


# --------------------------------------------------------------------------------------------------
# 2. Margin-Line Continuity & Discrete Menger Curvature QC Tests
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("radius_mm", "n_pts", "non_uniform"),
    [
        (2.5, 16, False),
        (4.0, 48, False),
        (7.5, 24, True),
        (3.2, 5, True),
    ],
)
def test_circle_menger_curvature_exact_1_over_r(radius_mm: float, n_pts: int, non_uniform: bool):
    if non_uniform:
        base = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
        thetas = base + 0.15 * np.sin(2.0 * base)
    else:
        thetas = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    loop = np.column_stack((radius_mm * np.cos(thetas), radius_mm * np.sin(thetas), np.zeros(n_pts)))
    # Tilt circle in 3D and translate by 1000 mm
    R = _rodrigues_matrix((1.0, -0.5, 0.2), 0.35)
    t = np.array([1000.0, -1000.0, 1000.0])
    loop_3d = _se3_transform(loop, R, t)
    qc = evaluate_margin_line_continuity_and_curvature(
        loop_3d,
        occlusal_axis_lps=R @ np.array([0.0, 0.0, 1.0]),
        max_segment_length_mm=20.0,
        max_curvature_inv_mm=10.0,
        min_loop_perimeter_mm=1.0,
        max_vertical_step_mm=1.0,
    )
    expected_kappa = 1.0 / radius_mm
    assert abs(qc.max_curvature_inv_mm_measured - expected_kappa) < 1e-12
    assert abs(qc.mean_curvature_inv_mm_measured - expected_kappa) < 1e-12
    assert qc.n_points == n_pts
    assert qc.status == "PASS"


def test_margin_continuity_pass_and_all_four_fail_modes():
    loop = _make_circle_loop(4.0, z_mm=1.0, n_pts=48, scallop_amp_mm=0.6)
    qc_ok = evaluate_margin_line_continuity_and_curvature(loop, **_default_margin_kwargs())
    assert qc_ok.status == "PASS"
    assert qc_ok.passed is True
    assert qc_ok.failure_reasons == ()

    qc_seg = evaluate_margin_line_continuity_and_curvature(
        loop, **_default_margin_kwargs(max_segment_length_mm=0.2)
    )
    assert qc_seg.status == "FAIL"
    assert qc_seg.failure_reasons == ("segment_length_exceeds_max",)

    qc_kap = evaluate_margin_line_continuity_and_curvature(
        loop, **_default_margin_kwargs(max_curvature_inv_mm=0.10)
    )
    assert qc_kap.status == "FAIL"
    assert qc_kap.failure_reasons == ("curvature_exceeds_max",)

    qc_per = evaluate_margin_line_continuity_and_curvature(
        loop, **_default_margin_kwargs(min_loop_perimeter_mm=40.0)
    )
    assert qc_per.status == "FAIL"
    assert qc_per.failure_reasons == ("loop_perimeter_below_min",)

    qc_vstep = evaluate_margin_line_continuity_and_curvature(
        loop, **_default_margin_kwargs(max_vertical_step_mm=0.02)
    )
    assert qc_vstep.status == "FAIL"
    assert qc_vstep.failure_reasons == ("vertical_step_exceeds_max",)


def test_margin_rejects_bowtie_figure8_foldback_zero_edge_collinear():
    # Bowtie / figure-8 in XY
    bowtie = np.array([[-3.0, -3.0, 0.0], [3.0, 3.0, 0.0], [3.0, -3.0, 0.0], [-3.0, 3.0, 0.0]])
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(bowtie, **_default_margin_kwargs())

    # Smooth lemniscate figure-8
    t = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    lem = np.column_stack((4.0 * np.sin(t), 4.0 * np.sin(t) * np.cos(t), np.zeros_like(t)))
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(lem, **_default_margin_kwargs())

    # 180-degree hairpin foldback
    foldback = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 3.0, 0.0], [0.0, 3.0, 0.0]]
    )
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(foldback, **_default_margin_kwargs())

    # Zero-length edge (duplicate adjacent vertex)
    zero_edge = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(zero_edge, **_default_margin_kwargs())

    # Non-adjacent duplicate pinch vertex
    pinch = np.array(
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [3.0, 3.0, 0.0], [0.0, 0.0, 0.0], [-3.0, 3.0, 0.0]]
    )
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(pinch, **_default_margin_kwargs())

    # Collinear points
    collinear = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(collinear, **_default_margin_kwargs())

    # Fewer than 3 points
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature([[0, 0, 0], [1, 0, 0]], **_default_margin_kwargs())


def test_margin_se3_1000mm_invariance_multi_rotation():
    loop = _make_circle_loop(3.8, z_mm=0.7, n_pts=40, scallop_amp_mm=0.8)
    axis = np.array([0.0, 0.0, 1.0])
    ref = evaluate_margin_line_continuity_and_curvature(loop, **_default_margin_kwargs(occlusal_axis_lps=axis))
    for rot_axis, ang, shift in [
        ((1.0, 2.0, -1.0), 0.91, (1000.0, -1000.0, 1000.0)),
        ((-0.5, 1.3, 2.1), 2.13, (-1200.0, 950.0, -800.0)),
        ((0.0, 1.0, 0.0), math.pi / 2.0, (1500.0, 1500.0, 1500.0)),
    ]:
        R = _rodrigues_matrix(rot_axis, ang)
        t = np.asarray(shift, dtype=np.float64)
        qc = evaluate_margin_line_continuity_and_curvature(
            _se3_transform(loop, R, t),
            **_default_margin_kwargs(occlusal_axis_lps=R @ axis),
        )
        assert qc.status == ref.status
        assert qc.failure_reasons == ref.failure_reasons
        assert abs(qc.perimeter_mm - ref.perimeter_mm) < 1e-12
        assert abs(qc.max_segment_length_mm_measured - ref.max_segment_length_mm_measured) < 1e-12
        assert abs(qc.max_curvature_inv_mm_measured - ref.max_curvature_inv_mm_measured) < 1e-12
        assert abs(qc.mean_curvature_inv_mm_measured - ref.mean_curvature_inv_mm_measured) < 1e-12
        assert abs(qc.max_vertical_step_mm_measured - ref.max_vertical_step_mm_measured) < 1e-12


def test_margin_zero_hardcoded_thresholds_and_numpy_scalars():
    loop = _make_circle_loop(4.0, z_mm=0.5, n_pts=32)
    with pytest.raises(TypeError):
        evaluate_margin_line_continuity_and_curvature(loop, occlusal_axis_lps=(0, 0, 1))  # type: ignore[call-arg]
    for bad in (
        {"max_segment_length_mm": 0.0},
        {"max_curvature_inv_mm": 0.0},
        {"min_loop_perimeter_mm": 0.0},
        {"max_vertical_step_mm": -0.01},
        {"occlusal_axis_lps": (0.0, 0.0, 0.0)},
    ):
        with pytest.raises(MarginLineError):
            evaluate_margin_line_continuity_and_curvature(loop, **_default_margin_kwargs(**bad))

    qc = evaluate_margin_line_continuity_and_curvature(
        loop.astype(np.float32),
        occlusal_axis_lps=np.array([0, 0, 1], dtype=np.int32),
        max_segment_length_mm=np.float32(2.0),
        max_curvature_inv_mm=np.float64(0.5),
        min_loop_perimeter_mm=np.int32(10),
        max_vertical_step_mm=np.float32(0.2),
    )
    assert qc.status == "PASS"


# --------------------------------------------------------------------------------------------------
# 3. Adversarial Containers, Numeric Overflows, uint64, Evil Subclasses
# --------------------------------------------------------------------------------------------------
def test_adversarial_bool_userlist_deque_rejected_both_modules():
    v, f, margin = _smooth_20deg_case()
    # UserList & deque hiding bools
    bad_axis_ul = UserList([0.0, 0.0, True])
    bad_axis_dq = deque([0.0, False, 1.0])
    bad_margin_ul = UserList([deque([2.0, 0.0, 0.5]), deque([0.0, 2.0, True]), deque([-2.0, 0.0, 0.5])])

    for kw in (
        {"occlusal_axis_lps": bad_axis_ul},
        {"occlusal_axis_lps": bad_axis_dq},
        {"implant_platform_lps": UserList([0.0, np.bool_(False), 0.0])},
        {"max_emergence_angle_deg": True},
        {"max_margin_gap_mm": np.bool_(True)},
        {"min_cervical_collar_height_mm": False},
        {"emergence_zone_height_mm": True},
    ):
        with pytest.raises(CrownBottomError):
            evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs(**kw))

    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v, f, bad_margin_ul, **_default_emergence_kwargs())
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, np.ones((4, 3), dtype=bool), margin, **_default_emergence_kwargs()
        )

    for kw in (
        {"occlusal_axis_lps": bad_axis_ul},
        {"occlusal_axis_lps": bad_axis_dq},
        {"max_segment_length_mm": True},
        {"max_curvature_inv_mm": np.bool_(True)},
        {"min_loop_perimeter_mm": True},
        {"max_vertical_step_mm": False},
    ):
        with pytest.raises(MarginLineError):
            evaluate_margin_line_continuity_and_curvature(margin, **_default_margin_kwargs(**kw))
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(bad_margin_ul, **_default_margin_kwargs())


def test_adversarial_nan_inf_10e400_1e200_rejected_both_modules():
    v, f, margin = _smooth_20deg_case()
    for bad_val in (float("nan"), float("inf"), float("-inf"), 10**400, 1e200, sys.float_info.max):
        with pytest.raises(CrownBottomError):
            evaluate_crown_emergence_profile_and_margin_fit(
                v, f, margin, **_default_emergence_kwargs(max_margin_gap_mm=bad_val)
            )
        with pytest.raises(CrownBottomError):
            evaluate_crown_emergence_profile_and_margin_fit(
                v, f, margin, **_default_emergence_kwargs(occlusal_axis_lps=(bad_val, 0.0, 1.0))
            )
        with pytest.raises(CrownBottomError):
            evaluate_crown_emergence_profile_and_margin_fit(
                v, f, margin, **_default_emergence_kwargs(implant_platform_lps=(bad_val, 0.0, 0.0))
            )
        with pytest.raises(MarginLineError):
            evaluate_margin_line_continuity_and_curvature(
                margin, **_default_margin_kwargs(max_segment_length_mm=bad_val)
            )
        with pytest.raises(MarginLineError):
            evaluate_margin_line_continuity_and_curvature(
                margin, **_default_margin_kwargs(occlusal_axis_lps=(bad_val, 0.0, 1.0))
            )

    # Huge finite coordinates inside mesh / margin
    v_huge = v.copy()
    v_huge[0, 0] = 1e200
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v_huge, f, margin, **_default_emergence_kwargs())
    m_huge = margin.copy()
    m_huge[0, 0] = 1e200
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(m_huge, **_default_margin_kwargs())


def test_adversarial_uint64_rejected_both_modules():
    v, f, margin = _smooth_20deg_case()
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, f.astype(np.uint64), margin, **_default_emergence_kwargs()
        )
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=np.uint64(35))
        )
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, f, margin, **_default_emergence_kwargs(occlusal_axis_lps=np.array([0, 0, 1], dtype=np.uint64))
        )
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(
            margin, **_default_margin_kwargs(min_loop_perimeter_mm=np.uint64(10))
        )
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(
            np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], dtype=np.uint64), **_default_margin_kwargs()
        )


def test_adversarial_evil_subclasses_rejected_both_modules():
    v, f, margin = _smooth_20deg_case()
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=_EvilFloat(35.0))
        )
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, f, margin, **_default_emergence_kwargs(emergence_zone_height_mm=_EvilInt(3))
        )
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, f, margin, **_default_emergence_kwargs(crown_id=_EvilStr("CRN-36"))
        )
    f_evil = f.tolist()
    f_evil[0][0] = _EvilInt(f_evil[0][0])
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v, f_evil, margin, **_default_emergence_kwargs())

    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(
            margin, **_default_margin_kwargs(max_curvature_inv_mm=_EvilFloat(0.6))
        )
    m_evil = margin.tolist()
    m_evil[0][0] = _EvilFloat(m_evil[0][0])
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(m_evil, **_default_margin_kwargs())


# --------------------------------------------------------------------------------------------------
# 4. Zero-Echo Strict ASCII PHI / PII / F06 Guard (30+ payloads)
# --------------------------------------------------------------------------------------------------
_ADVERSARIAL_CROWN_IDS = (
    # CamelCase PHI
    ("CrownPatientNameNguyen", "Nguyen"),
    ("casePatientId123", "PatientId"),
    ("myDOB1985", "1985"),
    ("CrownBirthDate1990", "1990"),
    ("CrownDateOfBirth", "Birth"),
    ("FirstNameJohn", "John"),
    ("LastNameDoe", "Doe"),
    ("FullNameTran", "Tran"),
    ("BenhNhanTran", "Tran"),
    ("HoTenNguyen", "Nguyen"),
    ("NgaySinh1985", "1985"),
    ("CrownMrn88991", "88991"),
    ("crownpatientname", "patientname"),
    ("CRN_84+912+345+678", "912+345"),
    # Quoted / JSON / XML / Delimited PHI
    ('{"PatientName": "NguyenVanA"}', "NguyenVanA"),
    ('"PatientName:NguyenVanA"', "NguyenVanA"),
    ("'DOB: 1985-04-12'", "1985-04-12"),
    ("<PatientName:NguyenVanA>", "NguyenVanA"),
    ("SLV-PatientName:NguyenVanA", "NguyenVanA"),
    ("SLV_PatientID=PT-12345", "PT-12345"),
    ("SLV#DOB:1985-04-12", "1985-04-12"),
    ("SLV_BN:TranVanB", "TranVanB"),
    ("SLV+SSN=4421", "4421"),
    ("CRN_CCCD_9981", "9981"),
    # >= 9 digits after stripping [_-. ]
    ("CRN_123_456_789_0123", "123_456"),
    ("CRN-079.091.001.234", "079.091"),
    ("091 234 5678", "234 5678"),
    ("CRN-123456789", "123456789"),
    # Paths, email, non-ASCII, control chars
    ("C:\\Users\\pt\\scan.stl", "scan.stl"),
    ("/Users/pt/scan.stl", "scan.stl"),
    ("~/scan.stl", "scan.stl"),
    ("file://pt/scan.stl", "scan.stl"),
    ("patient@clinic.vn", "clinic.vn"),
    ("Ngày sinh: 1985-04-12", "1985-04-12"),
    # F06 quantitative bone density markers
    ("CRN_850HU", "850HU"),
    ("CrownHounsfield", "Hounsfield"),
    ("Misch_D2", "Misch"),
    ("Misch-D2", "Misch"),
    ("Lekholm-Zarb", "Lekholm"),
    ("gray-values", "gray"),
    ("CrownD3", "CrownD3"),
)


def test_emergence_cylinder_zero_deg_and_inward_taper_passes():
    v_cyl, f_cyl = _make_closed_crown_mesh((0.0, 2.0, 5.0), lambda _z, _th: 2.5, n_theta=36)
    m_cyl = _make_circle_loop(2.5, z_mm=0.5, n_pts=36)
    qc_cyl = evaluate_crown_emergence_profile_and_margin_fit(v_cyl, f_cyl, m_cyl, **_default_emergence_kwargs())
    assert qc_cyl.status == "PASS"
    assert qc_cyl.max_emergence_angle_deg_measured < 1e-9

    # Inward-tapering crown (negative radial flare -> clamped to 0 deg)
    v_in, f_in = _make_closed_crown_mesh((0.0, 2.0, 5.0), lambda z, _th: 3.0 - 0.1 * z, n_theta=36)
    m_in = _make_circle_loop(2.95, z_mm=0.5, n_pts=36)
    qc_in = evaluate_crown_emergence_profile_and_margin_fit(v_in, f_in, m_in, **_default_emergence_kwargs())
    assert qc_in.status == "PASS"
    assert qc_in.max_emergence_angle_deg_measured < 1e-9


def test_emergence_hollow_crown_uses_outer_cameo_not_inner_bore():
    """Hollow crown with inner screw channel bore (r=1.0) and 20-deg outer cameo (r0=2.2) measures 20 deg."""
    tan20 = math.tan(math.radians(20.0))
    n_theta = 48
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    z_levels = (0.0, 3.0, 5.0)
    verts = []
    # Outer wall rings (0..2)
    for z in z_levels:
        r_out = 2.2 + z * tan20
        for th in thetas:
            verts.append([r_out * math.cos(th), r_out * math.sin(th), z])
    # Inner screw channel bore rings (3..5)
    for z in z_levels:
        for th in thetas:
            verts.append([1.0 * math.cos(th), 1.0 * math.sin(th), z])
    faces = []
    for k in range(2):
        b0, b1 = k * n_theta, (k + 1) * n_theta
        ib0, ib1 = (3 + k) * n_theta, (4 + k) * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
            # Inner bore faces point inward toward screw axis
            faces.append([ib0 + i, ib1 + j, ib0 + j])
            faces.append([ib0 + i, ib1 + i, ib1 + j])
    # Bottom & top annular caps
    for i in range(n_theta):
        j = (i + 1) % n_theta
        # Bottom ring connects outer ring 0 to inner ring 3 (-Z normal)
        faces.append([i, 3 * n_theta + j, j])
        faces.append([i, 3 * n_theta + i, 3 * n_theta + j])
        # Top ring connects outer ring 2 to inner ring 5 (+Z normal)
        o2, i5 = 2 * n_theta, 5 * n_theta
        faces.append([o2 + i, o2 + j, i5 + j])
        faces.append([o2 + i, i5 + j, i5 + i])

    v_h = np.asarray(verts, dtype=np.float64)
    f_h = np.asarray(faces, dtype=np.int64)
    margin = _make_circle_loop(2.2 + 0.5 * tan20, z_mm=0.5, n_pts=48)
    qc = evaluate_crown_emergence_profile_and_margin_fit(v_h, f_h, margin, **_default_emergence_kwargs())
    assert qc.status == "PASS"
    assert abs(qc.max_emergence_angle_deg_measured - 20.0) < 1e-6


def test_emergence_open_partial_crown_shell_accepted():
    """Open shell (with boundary edges) must be accepted cleanly without closed-manifold rejection."""
    v, f, margin = _smooth_20deg_case()
    # Strip bottom & top caps (last 2 * 48 faces) -> open tube shell
    f_open = f[:-96]
    qc = evaluate_crown_emergence_profile_and_margin_fit(v, f_open, margin, **_default_emergence_kwargs())
    assert qc.status == "PASS"
    assert abs(qc.max_emergence_angle_deg_measured - 20.0) < 1e-9


def test_emergence_simultaneous_multi_failure_canonical_order():
    v, f, margin = _smooth_20deg_case(gap_radial_mm=0.35, collar_z_mm=0.2)
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        v,
        f,
        margin,
        **_default_emergence_kwargs(
            max_emergence_angle_deg=15.0,
            max_margin_gap_mm=0.10,
            min_cervical_collar_height_mm=0.50,
        ),
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.failure_reasons == (
        "emergence_angle_exceeds_max",
        "margin_gap_exceeds_max",
        "cervical_collar_height_below_min",
    )


def test_emergence_margin_at_platform_z_zero_se3_stable():
    v, f, _ = _smooth_20deg_case(gap_radial_mm=0.0, collar_z_mm=0.0)
    margin_z0 = _make_circle_loop(2.0, z_mm=0.0, n_pts=48)
    R = _rodrigues_matrix((1.0, -2.0, 0.5), 1.37)
    t = np.array([1000.0, -1000.0, 1000.0])
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        _se3_transform(v, R, t),
        f,
        _se3_transform(margin_z0, R, t),
        **_default_emergence_kwargs(
            implant_platform_lps=t,
            occlusal_axis_lps=R @ np.array([0.0, 0.0, 1.0]),
            min_cervical_collar_height_mm=0.0,
        ),
    )
    assert qc.status == "PASS"
    assert abs(qc.cervical_collar_height_mm_measured) < 1e-9


def test_margin_3d_tilted_bowtie_and_vertical_loop_rejected():
    tilted_bowtie = np.array(
        [[-2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [2.0, -2.0, 0.4], [-2.0, 2.0, 0.4]],
        dtype=np.float64,
    )
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(tilted_bowtie, **_default_margin_kwargs())

    # Vertical planar loop containing occlusal axis -> projects to zero-area line on u_occ^perp
    vertical_loop = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 0.0, 4.0], [0.0, 0.0, 4.0]],
        dtype=np.float64,
    )
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(vertical_loop, **_default_margin_kwargs())


def test_margin_high_scallop_saddle_passes():
    saddle = _make_circle_loop(4.0, z_mm=1.0, n_pts=64, scallop_amp_mm=1.5)
    qc = evaluate_margin_line_continuity_and_curvature(
        saddle,
        **_default_margin_kwargs(
            max_segment_length_mm=1.0,
            max_curvature_inv_mm=1.2,
            min_loop_perimeter_mm=20.0,
            max_vertical_step_mm=0.5,
        ),
    )
    assert qc.status == "PASS"
    assert qc.max_vertical_step_mm_measured > 0.2


def test_margin_simultaneous_multi_failure_canonical_order():
    loop = _make_circle_loop(2.0, z_mm=0.5, n_pts=8, scallop_amp_mm=0.5)
    qc = evaluate_margin_line_continuity_and_curvature(
        loop,
        **_default_margin_kwargs(
            max_segment_length_mm=0.5,
            max_curvature_inv_mm=0.1,
            min_loop_perimeter_mm=50.0,
            max_vertical_step_mm=0.01,
        ),
    )
    assert qc.status == "FAIL"
    assert qc.passed is False
    assert qc.failure_reasons == (
        "segment_length_exceeds_max",
        "curvature_exceeds_max",
        "loop_perimeter_below_min",
        "vertical_step_exceeds_max",
    )


def test_adversarial_bad_containers_and_dtypes_rejected():
    v, f, margin = _smooth_20deg_case()

    class _SubArray(np.ndarray):
        pass

    v_sub = v.view(_SubArray)
    v_obj = np.array(v.tolist(), dtype=object)
    v_cplx = v.astype(np.complex128)
    for bad_pts in (None, "pts", b"pts", {"a": 1}, {(0, 0, 0)}, v_sub, v_obj, v_cplx, [[1.0, 2.0]]):
        with pytest.raises(CrownBottomError):
            evaluate_crown_emergence_profile_and_margin_fit(bad_pts, f, margin, **_default_emergence_kwargs())
        with pytest.raises(MarginLineError):
            evaluate_margin_line_continuity_and_curvature(bad_pts, **_default_margin_kwargs())

    # Generator smuggling a bool
    gen_bool = ([float(i), 0.0, True] for i in range(4))
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(gen_bool, **_default_margin_kwargs())


def test_summary_rejects_tampered_margin_and_safety_labels():
    v, f, margin = _smooth_20deg_case()
    em = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    ml = evaluate_margin_line_continuity_and_curvature(margin, **_default_margin_kwargs())

    for field_name, bad_val in (
        ("max_vertical_step_mm_measured", ml.max_segment_length_mm_measured + 0.5),
        ("mean_curvature_inv_mm_measured", ml.max_curvature_inv_mm_measured + 0.5),
        ("requires_doctor_confirmation", False),
        ("measurement_label", "MEASURED"),
        ("review_status", "approved"),
        ("failure_reasons", ("invented_reason",)),
        ("max_curvature_inv_mm_measured", float("nan")),
        ("perimeter_mm", 1e200),
        ("n_points", 10**400),
    ):
        tampered_ml = copy.copy(ml)
        object.__setattr__(tampered_ml, field_name, bad_val)
        with pytest.raises(EmergenceMarginQCError):
            emergence_and_margin_qc_summary(margin_qc=tampered_ml)

    for field_name, bad_val in (
        ("mean_emergence_angle_deg_measured", em.max_emergence_angle_deg_measured + 2.0),
        ("measurement_label", "MEASURED"),
        ("review_status", "approved"),
        ("failure_reasons", ("forged_reason",)),
        ("max_margin_gap_mm_measured", float("nan")),
        ("max_margin_gap_mm_measured", 1e200),
    ):
        tampered_em = copy.copy(em)
        object.__setattr__(tampered_em, field_name, bad_val)
        with pytest.raises(EmergenceMarginQCError):
            emergence_and_margin_qc_summary(emergence_qc=tampered_em)


def test_public_exports_and_zero_legacy_ortho_branding():
    import ivn.crown_bottom as cb
    import ivn.margin_line as ml

    assert "EmergenceProfileQC" in cb.__all__
    assert "evaluate_crown_emergence_profile_and_margin_fit" in cb.__all__
    assert "MarginLineContinuityQC" in ml.__all__
    assert "evaluate_margin_line_continuity_and_curvature" in ml.__all__

    banned = "".join(["ce", "ph", "vn"])
    for rel in (
        "ivn/crown_bottom.py",
        "ivn/margin_line.py",
        "slicer/ImplantVN/ImplantVNLib/logic/tooth_seg_step.py",
        "tests/test_v2_100_crown_emergence_profile_and_margin_fit_qc.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
        assert banned not in text


def test_crown_id_blocks_35plus_phi_pii_f06_payloads_zero_echo():
    assert len(_ADVERSARIAL_CROWN_IDS) >= 30
    v, f, margin = _smooth_20deg_case()
    valid_qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())

    for payload, secret in _ADVERSARIAL_CROWN_IDS:
        with pytest.raises(CrownBottomError) as exc_info:
            evaluate_crown_emergence_profile_and_margin_fit(
                v, f, margin, **_default_emergence_kwargs(crown_id=payload)
            )
        msg = str(exc_info.value)
        assert secret not in msg
        assert payload not in msg

        # Also verify tooth_seg_step summary independently blocks tampered crown_id with 0 echo
        tampered = copy.copy(valid_qc)
        object.__setattr__(tampered, "crown_id", payload)
        with pytest.raises(EmergenceMarginQCError) as ui_exc:
            emergence_and_margin_qc_summary(emergence_qc=tampered)
        ui_msg = str(ui_exc.value)
        assert secret not in ui_msg
        assert payload not in ui_msg


@pytest.mark.parametrize(
    "clean_id",
    [None, "CRN-36", "crown_46_buccal", "FDI-11", "tooth_26_v2", "CRN-2026-01", "CRN_3D_A1"],
)
def test_valid_clean_crown_ids_accepted(clean_id):
    v, f, margin = _smooth_20deg_case()
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(crown_id=clean_id)
    )
    assert qc.crown_id == clean_id
    summary = emergence_and_margin_qc_summary(emergence_qc=qc)
    assert summary["crown_id"] == clean_id
    assert summary["phi_free"] is True


# --------------------------------------------------------------------------------------------------
# 5. Tamper-Proof Self-Verification, Summary & ReviewGraph Immutability
# --------------------------------------------------------------------------------------------------
def test_summary_unknown_pass_fail_and_json_clean():
    empty = emergence_and_margin_qc_summary()
    assert empty["overall_status"] == "UNKNOWN"
    assert empty["passed"] is False
    assert empty["label"] == "ESTIMATED"
    assert empty["measurement_label"] == "ESTIMATED"
    assert empty["review_status"] == "draft_ai"
    assert empty["requires_doctor_confirmation"] is True
    assert empty["phi_free"] is True
    json.dumps(empty, allow_nan=False)

    v, f, margin = _smooth_20deg_case(gap_radial_mm=0.02)
    em_pass = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    em_fail = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=15.0)
    )
    ml_pass = evaluate_margin_line_continuity_and_curvature(margin, **_default_margin_kwargs())
    ml_fail = evaluate_margin_line_continuity_and_curvature(
        margin, **_default_margin_kwargs(max_curvature_inv_mm=0.10)
    )

    s_pp = emergence_and_margin_qc_summary(emergence_qc=em_pass, margin_qc=ml_pass)
    assert s_pp["overall_status"] == "PASS"
    assert s_pp["passed"] is True
    assert s_pp["failure_reasons"] == []
    json.dumps(s_pp, allow_nan=False)

    s_pf = emergence_and_margin_qc_summary(emergence_qc=em_pass, margin_qc=ml_fail)
    assert s_pf["overall_status"] == "FAIL"
    assert s_pf["passed"] is False
    assert "curvature_exceeds_max" in s_pf["failure_reasons"]

    s_fp = emergence_and_margin_qc_summary(emergence_qc=em_fail, margin_qc=ml_pass)
    assert s_fp["overall_status"] == "FAIL"
    assert s_fp["passed"] is False
    assert "emergence_angle_exceeds_max" in s_fp["failure_reasons"]


def test_forged_pass_fail_and_algebraic_contradictions_rejected():
    v, f, margin = _smooth_20deg_case(gap_radial_mm=0.02)
    em_fail = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=15.0)
    )
    ml_fail = evaluate_margin_line_continuity_and_curvature(
        margin, **_default_margin_kwargs(max_curvature_inv_mm=0.10)
    )

    # Forge FAIL -> PASS on EmergenceProfileQC
    forged_em = copy.copy(em_fail)
    object.__setattr__(forged_em, "status", "PASS")
    object.__setattr__(forged_em, "passed", True)
    object.__setattr__(forged_em, "failure_reasons", ())
    with pytest.raises(CrownBottomError):
        EmergenceProfileQC.validate(forged_em)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=forged_em)

    # Forge rms > max on EmergenceProfileQC
    em_pass = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    bad_rms = copy.copy(em_pass)
    object.__setattr__(bad_rms, "rms_margin_gap_mm_measured", em_pass.max_margin_gap_mm_measured + 0.05)
    with pytest.raises(CrownBottomError):
        EmergenceProfileQC.validate(bad_rms)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=bad_rms)

    # Forge FAIL -> PASS on MarginLineContinuityQC
    forged_ml = copy.copy(ml_fail)
    object.__setattr__(forged_ml, "status", "PASS")
    object.__setattr__(forged_ml, "passed", True)
    object.__setattr__(forged_ml, "failure_reasons", ())
    with pytest.raises(MarginLineError):
        MarginLineContinuityQC.validate(forged_ml)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(margin_qc=forged_ml)

    # Forge perimeter > n_points * max_segment_length
    ml_pass = evaluate_margin_line_continuity_and_curvature(margin, **_default_margin_kwargs())
    bad_perim = copy.copy(ml_pass)
    object.__setattr__(bad_perim, "perimeter_mm", float(ml_pass.n_points) * ml_pass.max_segment_length_mm_measured + 5.0)
    with pytest.raises(MarginLineError):
        MarginLineContinuityQC.validate(bad_perim)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(margin_qc=bad_perim)

    # Forge requires_doctor_confirmation=False
    bad_doc = copy.copy(em_pass)
    object.__setattr__(bad_doc, "requires_doctor_confirmation", False)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=bad_doc)


def test_validate_shadowing_extra_attrs_and_subclasses_rejected():
    v, f, margin = _smooth_20deg_case()
    em_fail = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=15.0)
    )
    ml_pass = evaluate_margin_line_continuity_and_curvature(margin, **_default_margin_kwargs())

    # Shadow instance .validate() with no-op while forging PASS
    shadowed = copy.copy(em_fail)
    object.__setattr__(shadowed, "status", "PASS")
    object.__setattr__(shadowed, "passed", True)
    object.__setattr__(shadowed, "failure_reasons", ())
    object.__setattr__(shadowed, "validate", lambda: None)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=shadowed)

    # Extra attribute via object.__setattr__
    em_pass = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    extra_em = copy.copy(em_pass)
    object.__setattr__(extra_em, "injected_field", "sneaky")
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=extra_em)

    extra_ml = copy.copy(ml_pass)
    object.__setattr__(extra_ml, "validate", lambda: None)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(margin_qc=extra_ml)

    # Subclass rejection
    class _FakeEmergence(EmergenceProfileQC):
        def validate(self) -> None:
            return None

    class _FakeMargin(MarginLineContinuityQC):
        def validate(self) -> None:
            return None

    with pytest.raises(CrownBottomError):
        _FakeEmergence(**object.__getattribute__(em_pass, "__dict__"))
    with pytest.raises(MarginLineError):
        _FakeMargin(**object.__getattribute__(ml_pass, "__dict__"))

    # Bypassing __post_init__ via __new__ on subclass still rejected by summary
    fake_em = object.__new__(_FakeEmergence)
    for k, val in object.__getattribute__(em_pass, "__dict__").items():
        object.__setattr__(fake_em, k, val)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=fake_em)

    fake_ml = object.__new__(_FakeMargin)
    for k, val in object.__getattribute__(ml_pass, "__dict__").items():
        object.__setattr__(fake_ml, k, val)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(margin_qc=fake_ml)

    # Non-dataclass dicts rejected
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc={"status": "PASS"})  # type: ignore[arg-type]
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(margin_qc={"status": "PASS"})  # type: ignore[arg-type]


def test_review_graph_and_workflow_gate_100pct_immutable():
    gate = WorkflowGate()
    a_before = copy.deepcopy(gate.graph.a)
    log_before = copy.deepcopy(gate.graph.log)

    v, f, margin = _smooth_20deg_case()
    em = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    ml = evaluate_margin_line_continuity_and_curvature(margin, **_default_margin_kwargs())
    summary = emergence_and_margin_qc_summary(emergence_qc=em, margin_qc=ml)

    assert summary["overall_status"] == "PASS"
    assert gate.graph.a == a_before
    assert gate.graph.log == log_before


# --------------------------------------------------------------------------------------------------
# 6. Real Clinical IOS Cases: real_lower & real_upper
# --------------------------------------------------------------------------------------------------
def _extract_real_tooth_crown_roi(
    verts_lps: np.ndarray, faces: np.ndarray, *, upper: bool
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Crop a single-tooth crown ROI from a real full-arch IOS mesh and extract a clean cervical margin loop."""
    occlusal = np.array([0.0, 0.0, -1.0 if upper else 1.0], dtype=np.float64)
    z_all = verts_lps @ occlusal
    # Pick a high-occlusal posterior tooth cusp cluster around the 92nd percentile
    z_hi = float(np.percentile(z_all, 92.0))
    hi_pts = verts_lps[z_all >= z_hi]
    # Select deterministic tooth seed with largest lateral |x| near the posterior arch
    seed_idx = int(np.argmax(np.abs(hi_pts[:, 0])))
    cusp = hi_pts[seed_idx]
    # Radial crop of 5.5 mm around cusp in horizontal plane
    rel = verts_lps - cusp[None, :]
    rel_z = rel @ occlusal
    rel_h = rel - rel_z[:, None] * occlusal[None, :]
    r_h = np.linalg.norm(rel_h, axis=1)
    v_keep = (r_h <= 5.5) & (rel_z >= -6.5) & (rel_z <= 2.0)
    f_mask = v_keep[faces[:, 0]] & v_keep[faces[:, 1]] & v_keep[faces[:, 2]]
    sub_f_orig = faces[f_mask]
    # Remove any degenerate faces from real scan
    e1 = verts_lps[sub_f_orig[:, 1]] - verts_lps[sub_f_orig[:, 0]]
    e2 = verts_lps[sub_f_orig[:, 2]] - verts_lps[sub_f_orig[:, 0]]
    good_f = np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-10
    sub_f_orig = sub_f_orig[good_f]
    used_v, inv = np.unique(sub_f_orig.ravel(), return_inverse=True)
    roi_v = verts_lps[used_v]
    roi_f = inv.reshape(-1, 3).astype(np.int64)

    # Platform at cervical base of cropped tooth ROI (25th percentile axial height)
    roi_z = roi_v @ occlusal
    z_plat = float(np.percentile(roi_z, 25.0))
    base_pts = roi_v[np.abs(roi_z - z_plat) <= 1.0]
    xy_center = base_pts.mean(axis=0)
    platform = xy_center + (z_plat - float(xy_center @ occlusal)) * occlusal

    # Build a clean 36-point cervical margin loop hugging the real ROI at z = +0.6 mm above platform
    rel_roi = roi_v - platform[None, :]
    z_rel_roi = rel_roi @ occlusal
    band = rel_roi[(z_rel_roi >= 0.2) & (z_rel_roi <= 1.2)]
    band_h = band - (band @ occlusal)[:, None] * occlusal[None, :]
    r_med = float(np.clip(np.median(np.linalg.norm(band_h, axis=1)), 1.8, 4.5))
    thetas = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    margin_pts = np.empty((36, 3), dtype=np.float64)
    for idx, th in enumerate(thetas):
        margin_pts[idx] = platform + np.array([r_med * math.cos(th), r_med * math.sin(th), 0.0]) + 0.6 * occlusal
    return roi_v, roi_f, margin_pts, platform, occlusal


@pytest.mark.parametrize(("sample_name", "upper"), [("real_lower", False), ("real_upper", True)])
def test_real_lower_and_real_upper_emergence_and_margin_qc(sample_name: str, upper: bool):
    default_demo_dir = REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
    demo_dir = Path(os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", str(default_demo_dir)))
    if not (demo_dir / sample_name).exists():
        pytest.skip(f"Demo bundle {sample_name} not available at {demo_dir}")
    bundle = load_real_bundle(demo_dir / sample_name)
    mesh = bundle.meshes[0]
    roi_v, roi_f, margin_pts, platform, occlusal = _extract_real_tooth_crown_roi(
        mesh.vertices_lps, mesh.faces, upper=upper
    )
    em_qc = evaluate_crown_emergence_profile_and_margin_fit(
        roi_v,
        roi_f,
        margin_pts,
        implant_platform_lps=platform,
        occlusal_axis_lps=occlusal,
        max_emergence_angle_deg=45.0,
        max_margin_gap_mm=2.5,
        min_cervical_collar_height_mm=0.3,
        emergence_zone_height_mm=3.0,
        crown_id=f"{sample_name}_tooth_qc",
    )
    ml_qc = evaluate_margin_line_continuity_and_curvature(
        margin_pts,
        occlusal_axis_lps=occlusal,
        max_segment_length_mm=1.5,
        max_curvature_inv_mm=1.0,
        min_loop_perimeter_mm=8.0,
        max_vertical_step_mm=0.5,
    )
    summary = emergence_and_margin_qc_summary(emergence_qc=em_qc, margin_qc=ml_qc)

    assert math.isfinite(em_qc.max_emergence_angle_deg_measured)
    assert 0.0 <= em_qc.max_emergence_angle_deg_measured <= 90.0
    assert math.isfinite(em_qc.max_margin_gap_mm_measured)
    assert em_qc.rms_margin_gap_mm_measured <= em_qc.max_margin_gap_mm_measured + 1e-12
    assert ml_qc.status == "PASS"
    assert summary["overall_status"] in ("PASS", "FAIL")
    assert summary["phi_free"] is True
    json.dumps(summary, allow_nan=False)

    # SE(3) 1000 mm invariance directly on real clinical mesh
    R = _rodrigues_matrix((0.6, -0.8, 0.4), 1.23)
    t = np.array([1000.0, -1000.0, 1000.0])
    em_rot = evaluate_crown_emergence_profile_and_margin_fit(
        _se3_transform(roi_v, R, t),
        roi_f,
        _se3_transform(margin_pts, R, t),
        implant_platform_lps=R @ platform + t,
        occlusal_axis_lps=R @ occlusal,
        max_emergence_angle_deg=45.0,
        max_margin_gap_mm=2.5,
        min_cervical_collar_height_mm=0.3,
        emergence_zone_height_mm=3.0,
        crown_id=f"{sample_name}_tooth_qc",
    )
    assert abs(em_rot.max_emergence_angle_deg_measured - em_qc.max_emergence_angle_deg_measured) < 1e-10
    assert abs(em_rot.max_margin_gap_mm_measured - em_qc.max_margin_gap_mm_measured) < 1e-10
    assert abs(em_rot.cervical_collar_height_mm_measured - em_qc.cervical_collar_height_mm_measured) < 1e-10


# --------------------------------------------------------------------------------------------------
# 7. AUDIT-V2100 R2 Regression Tests (P1-1..P1-4, P2-1..P2-3, P3-1..P3-2)
# --------------------------------------------------------------------------------------------------
def _r_ellipse(th: float, a_x: float = 2.0, b_y: float = 4.0) -> float:
    return 1.0 / math.hypot(math.cos(th) / a_x, math.sin(th) / b_y)


def _make_scalloped_crown_mesh(
    n_theta: int,
    z_m_fn: Callable[[float], float],
    r_m_fn: Callable[[float], float],
    r_wall_fn: Callable[[float, float, float, float], float],
    *,
    z_top: float = 4.0,
    mode: str = "open",
    wall_t: float = 0.4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    s_vals = np.linspace(0.0, 1.0, 5)
    verts = []
    for s in s_vals:
        for th in ths:
            zm = float(z_m_fn(float(th)))
            z = zm + float(s) * (z_top - zm)
            r = float(r_wall_fn(z, float(th), zm, float(r_m_fn(float(th)))))
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    faces = []
    for k in range(4):
        b0, b1 = k * n_theta, (k + 1) * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
    if mode == "closed_flat_bot":
        bc = len(verts)
        verts.append([0.0, 0.0, min(float(z_m_fn(float(t))) for t in ths)])
        tc = len(verts)
        verts.append([0.0, 0.0, z_top])
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([bc, j, i])
            faces.append([tc, 4 * n_theta + i, 4 * n_theta + j])
    elif mode in ("watertight_intaglio", "watertight_cup"):
        in_base = len(verts)
        z_in_top = z_top - 0.8 if mode == "watertight_cup" else z_top
        for s in s_vals:
            for th in ths:
                zm = float(z_m_fn(float(th)))
                z = zm + float(s) * (z_in_top - zm)
                r = max(0.3, float(r_wall_fn(z, float(th), zm, float(r_m_fn(float(th))))) - wall_t)
                verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
        for k in range(4):
            b0, b1 = in_base + k * n_theta, in_base + (k + 1) * n_theta
            for i in range(n_theta):
                j = (i + 1) % n_theta
                faces.append([b0 + i, b1 + j, b0 + j])
                faces.append([b0 + i, b1 + i, b1 + j])
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([i, in_base + j, j])
            faces.append([i, in_base + i, in_base + j])
        if mode == "watertight_intaglio":
            o_top, i_top = 4 * n_theta, in_base + 4 * n_theta
            for i in range(n_theta):
                j = (i + 1) % n_theta
                faces.append([o_top + i, o_top + j, i_top + j])
                faces.append([o_top + i, i_top + j, i_top + i])
        else:
            tc_out = len(verts)
            verts.append([0.0, 0.0, z_top])
            tc_in = len(verts)
            verts.append([0.0, 0.0, z_in_top])
            o_top, i_top = 4 * n_theta, in_base + 4 * n_theta
            for i in range(n_theta):
                j = (i + 1) % n_theta
                faces.append([tc_out, o_top + i, o_top + j])
                faces.append([tc_in, i_top + j, i_top + i])
    margin = np.asarray(
        [[float(r_m_fn(float(t))) * math.cos(float(t)), float(r_m_fn(float(t))) * math.sin(float(t)), float(z_m_fn(float(t)))] for t in ths],
        dtype=np.float64,
    )
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), margin


def _make_profile_crown(zr_pairs: Tuple[Tuple[float, float], ...], n_theta: int = 48) -> Tuple[np.ndarray, np.ndarray]:
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts = []
    for z, r in zr_pairs:
        for th in ths:
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    bc = len(verts)
    verts.append([0.0, 0.0, zr_pairs[0][0]])
    tc = len(verts)
    verts.append([0.0, 0.0, zr_pairs[-1][0]])
    faces = []
    for k in range(len(zr_pairs) - 1):
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([k * n_theta + i, k * n_theta + j, (k + 1) * n_theta + j])
            faces.append([k * n_theta + i, (k + 1) * n_theta + j, (k + 1) * n_theta + i])
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([bc, j, i])
        faces.append([tc, (len(zr_pairs) - 1) * n_theta + i, (len(zr_pairs) - 1) * n_theta + j])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


@pytest.mark.parametrize("mode", ["open", "closed_flat_bot", "watertight_intaglio", "watertight_cup"])
def test_r2_p1_1_scalloped_margins_and_rounded_bottom(mode: str):
    """P1-1: Scalloped elliptical/circular crowns + flares & 0 deg vertical ellipse across all 4 shell topologies."""
    def buccal_60(z: float, th: float, zm: float, rm: float) -> float:
        ang = math.atan2(math.sin(th), math.cos(th))
        slope = math.tan(math.radians(60.0)) * max(0.0, math.cos(2.0 * ang)) if abs(ang) < math.pi / 4.0 else 0.0
        return rm + (z - zm) * slope

    def mesial_55(z: float, th: float, zm: float, rm: float) -> float:
        ang = math.atan2(math.sin(th - math.pi / 2.0), math.cos(th - math.pi / 2.0))
        slope = math.tan(math.radians(55.0)) * max(0.0, math.cos(2.0 * ang)) if abs(ang) < math.pi / 4.0 else 0.0
        return rm + (z - zm) * slope

    # (a) Scalloped ellipse (a_x=2, b_y=4, z_m=0.5+0.5*cos^2) + 60 deg buccal flare -> FAIL (>= 55 deg)
    va, fa, ma = _make_scalloped_crown_mesh(
        64, lambda t: 0.5 + 0.5 * math.cos(t) ** 2, lambda t: _r_ellipse(t, 2.0, 4.0), buccal_60, mode=mode
    )
    qca = evaluate_crown_emergence_profile_and_margin_fit(
        va, fa, ma, **_default_emergence_kwargs(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.2)
    )
    assert qca.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qca.failure_reasons
    assert 55.0 <= qca.max_emergence_angle_deg_measured <= 61.0

    # (b) Scalloped circular crown (r=2, z_m=0.5+sin^2) + 55 deg mesial flare -> FAIL (>= 50 deg)
    vb, fb, mb = _make_scalloped_crown_mesh(
        64, lambda t: 0.5 + math.sin(t) ** 2, lambda _t: 2.0, mesial_55, mode=mode
    )
    qcb = evaluate_crown_emergence_profile_and_margin_fit(
        vb, fb, mb, **_default_emergence_kwargs(max_emergence_angle_deg=40.0, max_margin_gap_mm=0.2)
    )
    assert qcb.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qcb.failure_reasons
    assert 50.0 <= qcb.max_emergence_angle_deg_measured <= 56.0

    # (c) 0 deg vertical scalloped ellipse -> PASS (~0 deg)
    vc, fc, mc = _make_scalloped_crown_mesh(
        64, lambda t: 0.5 + 0.5 * math.cos(t) ** 2, lambda t: _r_ellipse(t, 2.0, 4.0), lambda _z, _th, _zm, rm: rm, mode=mode
    )
    qcc = evaluate_crown_emergence_profile_and_margin_fit(
        vc, fc, mc, **_default_emergence_kwargs(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.2)
    )
    assert qcc.status == "PASS"
    assert qcc.max_emergence_angle_deg_measured < 1e-6


def test_r2_p1_1d_rounded_bottom_20deg_cone_passes():
    """P1-1(d): 20 deg cone (z >= 0.5) with 0.05 mm rounded bottom center (z = 0.45) must PASS at ~20 deg."""
    n_th = 48
    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    tan20 = math.tan(math.radians(20.0))
    verts = []
    for z in (0.5, 2.0, 4.0):
        r = 2.0 + (z - 0.5) * tan20
        for th in ths:
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    bc = len(verts)
    verts.append([0.0, 0.0, 0.45])
    tc = len(verts)
    verts.append([0.0, 0.0, 4.0])
    faces = []
    for k in range(2):
        for i in range(n_th):
            j = (i + 1) % n_th
            faces.append([k * n_th + i, k * n_th + j, (k + 1) * n_th + j])
            faces.append([k * n_th + i, (k + 1) * n_th + j, (k + 1) * n_th + i])
    for i in range(n_th):
        j = (i + 1) % n_th
        faces.append([bc, j, i])
        faces.append([tc, 2 * n_th + i, 2 * n_th + j])
    margin = _make_circle_loop(2.0, z_mm=0.5, n_pts=n_th)
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        np.asarray(verts), np.asarray(faces), margin, **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
    )
    assert qc.status == "PASS"
    assert abs(qc.max_emergence_angle_deg_measured - 20.0) < 1e-6


def test_r2_p1_2_horizontal_ledges_collar_flares_and_concave_overhang_fail():
    """P1-2: Catch 90 deg stepped horizontal ledges, 55 deg collar flares, and 70 deg overhang after concave waist."""
    # (a1) 90 deg horizontal shelf r: 2.0 -> 3.0 at z = 2.0
    v1, f1 = _make_profile_crown(((0.0, 2.0), (2.0, 2.0), (2.0, 3.0), (5.0, 3.0)))
    m1 = _make_circle_loop(2.0, z_mm=0.5, n_pts=48)
    qc1 = evaluate_crown_emergence_profile_and_margin_fit(
        v1, f1, m1, **_default_emergence_kwargs(max_emergence_angle_deg=30.0)
    )
    assert qc1.status == "FAIL"
    assert qc1.max_emergence_angle_deg_measured >= 89.9

    # (a2) 90 deg horizontal shelf r: 2.0 -> 2.3 at z = 0.5 (for both zm=0.2 and zm=0.5)
    v2, f2 = _make_profile_crown(((0.0, 2.0), (0.5, 2.0), (0.5, 2.3), (5.0, 2.3)))
    for zm in (0.2, 0.5):
        m2 = _make_circle_loop(2.0, z_mm=zm, n_pts=48)
        qc2 = evaluate_crown_emergence_profile_and_margin_fit(
            v2,
            f2,
            m2,
            **_default_emergence_kwargs(max_emergence_angle_deg=35.0, min_cervical_collar_height_mm=0.1),
        )
        assert qc2.status == "FAIL"
        assert qc2.max_emergence_angle_deg_measured >= 89.9

    # (b) Vertical collar 0..0.5 + 55 deg collar flare 0.5..0.8
    r_top_b = 2.0 + 0.3 * math.tan(math.radians(55.0))
    vb, fb = _make_profile_crown(((0.0, 2.0), (0.5, 2.0), (0.8, r_top_b), (5.0, r_top_b)))
    mb = _make_circle_loop(2.0, z_mm=0.3, n_pts=48)
    qcb = evaluate_crown_emergence_profile_and_margin_fit(
        vb, fb, mb, **_default_emergence_kwargs(max_emergence_angle_deg=35.0, min_cervical_collar_height_mm=0.1)
    )
    assert qcb.status == "FAIL"
    assert qcb.max_emergence_angle_deg_measured >= 54.5

    # (c) Concave waist r: 2.0 -> 1.5 (0..0.5) + 70 deg overhang flare 0.5..0.75
    r_top_c = 1.5 + 0.25 * math.tan(math.radians(70.0))
    vc, fc = _make_profile_crown(((0.0, 2.0), (0.5, 1.5), (0.75, r_top_c), (5.0, r_top_c)))
    mc = _make_circle_loop(1.75, z_mm=0.25, n_pts=48)
    qcc = evaluate_crown_emergence_profile_and_margin_fit(
        vc, fc, mc, **_default_emergence_kwargs(max_emergence_angle_deg=30.0, min_cervical_collar_height_mm=0.1)
    )
    assert qcc.status == "FAIL"
    assert qcc.max_emergence_angle_deg_measured >= 69.5


def test_r2_p1_3_topology_multicomponent_flipped_nonmanifold_selfint_rejected():
    """P1-3: Reject inverted closed component, inverted crown + stray open tri, flipped faces, non-manifold & self-int."""
    v, f, margin = _smooth_20deg_case()

    # (a) Outward 20 deg crown + inverted closed box
    box_v = np.array(
        [[10, 10, 0], [12, 10, 0], [12, 12, 0], [10, 12, 0], [10, 10, 2], [12, 10, 2], [12, 12, 2], [10, 12, 2]],
        dtype=np.float64,
    )
    box_f = np.array(
        [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]],
        dtype=np.int64,
    )
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            np.vstack((v, box_v)), np.vstack((f, box_f[:, [0, 2, 1]] + len(v))), margin, **_default_emergence_kwargs()
        )

    # (b) 100% inverted closed crown + 1 stray open triangle
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            np.vstack((v, [[10.0, 10.0, 0.0], [11.0, 10.0, 0.0], [10.0, 11.0, 0.0]])),
            np.vstack((f[:, [0, 2, 1]], [[len(v), len(v) + 1, len(v) + 2]])),
            margin,
            **_default_emergence_kwargs(),
        )

    # (c) Closed crown with 10 locally flipped faces (duplicate directed half-edge)
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, np.vstack((f[:10, [0, 2, 1]], f[10:])), margin, **_default_emergence_kwargs()
        )

    # (d1) Non-manifold edge shared by 3 triangles
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            np.vstack((v, [[5.0, 0.0, 1.0]])), np.vstack((f, [[0, 1, len(v)]])), margin, **_default_emergence_kwargs()
        )

    # (d2) Self-intersecting folded closed crown (z: 0 -> 3 -> 2.5 -> 4)
    v_si, f_si = _make_profile_crown(((0.0, 2.0), (3.0, 3.0), (2.5, 2.0 + 2.5 / 3.0), (4.0, 3.5)))
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v_si, f_si, margin, **_default_emergence_kwargs())


def test_r2_p1_4_all_audit_f06_and_phi_bypasses_blocked_zero_echo():
    """P1-4: Block all 25 AUDIT-V2100 F06/PHI bypasses plus bone-density terms with 0 echo in both modules."""
    bypasses = (
        "H_U", "GV_850", "H-U", "H U", "GV-850", "GV850", "850GV", "850_GV", "GV_MEAN",
        "D.2", "D.1", "CROWNHU", "GRAY_850", "GREY_850", "BONE_DENSITY_850", "DENSITY_850",
        "XDOB=2000", "XMRN=123", "XSSN=123", "XCCCD=123", "XBN=123",
        "123:456:7890", "0912:345:678", "123;456;7890", "123|456|7890",
        "CRN_CORT_1", "CRN_TRABEC_1", "CRN_MINERAL", "CRN_BMD_1", "CRN_CALIBRATED",
    )
    v, f, margin = _smooth_20deg_case()
    valid_qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    for payload in bypasses:
        with pytest.raises(CrownBottomError) as cb_exc:
            evaluate_crown_emergence_profile_and_margin_fit(
                v, f, margin, **_default_emergence_kwargs(crown_id=payload)
            )
        assert payload not in str(cb_exc.value)
        tampered = copy.copy(valid_qc)
        object.__setattr__(tampered, "crown_id", payload)
        with pytest.raises(EmergenceMarginQCError) as ui_exc:
            emergence_and_margin_qc_summary(emergence_qc=tampered)
        assert payload not in str(ui_exc.value)


@pytest.mark.parametrize("r_in", [1.0, 1.5])
def test_r2_p2_1_hollow_screw_bore_does_not_dilute_mean_angle(r_in: float):
    """P2-1: Hollow 20 deg cone mean angle measures outer cameo (~20 deg), undiluted by inner bore."""
    tan20 = math.tan(math.radians(20.0))
    n_theta = 48
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts = []
    for z in (0.0, 3.0, 5.0):
        r_out = 2.2 + z * tan20
        for th in thetas:
            verts.append([r_out * math.cos(float(th)), r_out * math.sin(float(th)), z])
    for z in (0.0, 3.0, 5.0):
        for th in thetas:
            verts.append([r_in * math.cos(float(th)), r_in * math.sin(float(th)), z])
    faces = []
    for k in range(2):
        b0, b1 = k * n_theta, (k + 1) * n_theta
        ib0, ib1 = (3 + k) * n_theta, (4 + k) * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces += [[b0 + i, b0 + j, b1 + j], [b0 + i, b1 + j, b1 + i]]
            faces += [[ib0 + i, ib1 + j, ib0 + j], [ib0 + i, ib1 + i, ib1 + j]]
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces += [[i, 3 * n_theta + j, j], [i, 3 * n_theta + i, 3 * n_theta + j]]
        faces += [[2 * n_theta + i, 2 * n_theta + j, 5 * n_theta + j], [2 * n_theta + i, 5 * n_theta + j, 5 * n_theta + i]]
    margin = _make_circle_loop(2.2 + 0.5 * tan20, z_mm=0.5, n_pts=n_theta)
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        np.asarray(verts), np.asarray(faces), margin, **_default_emergence_kwargs()
    )
    assert qc.status == "PASS"
    assert abs(qc.max_emergence_angle_deg_measured - 20.0) < 1e-6
    assert abs(qc.mean_emergence_angle_deg_measured - 20.0) < 0.1


def test_r2_p2_2_orphan_vertices_ignored_without_spike_or_crash():
    """P2-2: Unreferenced orphan vertices ([50,0,0.5] and [0,0,0] below z>=1.0 crown) cause no spike and no crash."""
    v, f, margin = _smooth_20deg_case()
    qc1 = evaluate_crown_emergence_profile_and_margin_fit(
        np.vstack((v, [[50.0, 0.0, 0.5]])), f, margin, **_default_emergence_kwargs()
    )
    assert qc1.status == "PASS"
    assert abs(qc1.max_emergence_angle_deg_measured - 20.0) < 1e-9

    tan20 = math.tan(math.radians(20.0))
    v_hi, f_hi = _make_profile_crown(((1.0, 2.0), (3.0, 2.0 + 2.0 * tan20), (5.0, 2.0 + 4.0 * tan20)))
    m_hi = _make_circle_loop(2.0 + 0.5 * tan20, z_mm=1.5, n_pts=48)
    qc2 = evaluate_crown_emergence_profile_and_margin_fit(
        np.vstack((v_hi, [[0.0, 0.0, 0.0]])), f_hi, m_hi, **_default_emergence_kwargs()
    )
    assert qc2.status == "PASS"
    assert abs(qc2.max_emergence_angle_deg_measured - 20.0) < 1e-9


def test_r2_p2_3_evil_str_dict_keys_rejected():
    """P2-3: EvilStr keys in dataclass __dict__ rejected by both validate() and summary."""
    v, f, margin = _smooth_20deg_case()
    em = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    ml = evaluate_margin_line_continuity_and_curvature(margin, **_default_margin_kwargs())

    em_bad = copy.copy(em)
    d_em = object.__getattribute__(em_bad, "__dict__")
    st_val = d_em.pop("status")
    d_em[_EvilStr("status")] = st_val
    with pytest.raises(CrownBottomError):
        EmergenceProfileQC.validate(em_bad)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=em_bad)

    ml_bad = copy.copy(ml)
    d_ml = object.__getattribute__(ml_bad, "__dict__")
    st_ml = d_ml.pop("status")
    d_ml[_EvilStr("status")] = st_ml
    with pytest.raises(MarginLineError):
        MarginLineContinuityQC.validate(ml_bad)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(margin_qc=ml_bad)


def test_r2_p3_1_closed_loop_triangle_inequality_enforced():
    """P3-1: Closed loop with max_seg > 0.5 * perimeter (e.g., perimeter=10.0, max_seg=9.99) rejected."""
    _, _, margin = _smooth_20deg_case()
    ml = evaluate_margin_line_continuity_and_curvature(margin, **_default_margin_kwargs())
    bad = copy.copy(ml)
    object.__setattr__(bad, "perimeter_mm", 10.0)
    object.__setattr__(bad, "max_segment_length_mm_measured", 9.99)
    object.__setattr__(bad, "max_segment_length_mm_threshold", 20.0)
    with pytest.raises(MarginLineError):
        MarginLineContinuityQC.validate(bad)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(margin_qc=bad)


def test_r2_p3_2_nested_empty_containers_counted_against_node_cap(monkeypatch):
    """P3-2: Every visited container node (including empty lists) counts toward _MAX_CONTAINER_NODES."""
    import ivn.crown_bottom as cb_mod
    import ivn.margin_line as ml_mod

    monkeypatch.setattr(cb_mod, "_EM_MAX_CONTAINER_NODES", 50)
    monkeypatch.setattr(ml_mod, "_ML_MAX_CONTAINER_NODES", 50)
    empty_bomb = [[] for _ in range(100)]
    v, f, margin = _smooth_20deg_case()
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(empty_bomb, f, margin, **_default_emergence_kwargs())
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v, empty_bomb, margin, **_default_emergence_kwargs())
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(empty_bomb, **_default_margin_kwargs())


def test_r2_narrow_10deg_buccal_flare_z_rotation_invariance():
    """Narrow 10-deg-wide buccal flare stays < 1e-11 deg invariant across arbitrary Z rotations."""
    def narrow_10_r(z: float, th: float) -> float:
        ang = math.atan2(math.sin(th), math.cos(th))
        slope = (
            math.tan(math.radians(52.0)) * max(0.0, math.cos(18.0 * ang))
            if abs(ang) < math.radians(5.0)
            else math.tan(math.radians(15.0))
        )
        return 2.0 + (z - 0.5) * slope

    v, f = _make_closed_crown_mesh((0.5, 1.5, 2.5, 3.5), narrow_10_r, n_theta=180)
    margin = _make_circle_loop(2.0, z_mm=0.5, n_pts=180)
    ref = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
    )
    assert ref.status == "FAIL"
    assert abs(ref.max_emergence_angle_deg_measured - 52.0) < 0.1
    for deg in (3.7, 7.5, 23.1, 137.4):
        Rz = _rodrigues_matrix((0.0, 0.0, 1.0), math.radians(deg))
        qc = evaluate_crown_emergence_profile_and_margin_fit(
            v @ Rz.T, f, margin @ Rz.T, **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
        )
        assert abs(qc.max_emergence_angle_deg_measured - ref.max_emergence_angle_deg_measured) < 1e-11
        assert abs(qc.mean_emergence_angle_deg_measured - ref.mean_emergence_angle_deg_measured) < 1e-11


# --------------------------------------------------------------------------------------------------
# 8. AUDIT-V2100R R3 Regression Tests (P1-1R, P1-2R, P1-3R, P2-1R)
# --------------------------------------------------------------------------------------------------
def _make_hollow_profile_crown(
    zr_pairs: Tuple[Tuple[float, float], ...],
    *,
    r_in: float = 1.0,
    n_theta: int = 48,
) -> Tuple[np.ndarray, np.ndarray]:
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts = [[r * math.cos(float(th)), r * math.sin(float(th)), z] for z, r in zr_pairs for th in ths]
    in_base = len(verts)
    for z, _ in zr_pairs:
        for th in ths:
            verts.append([r_in * math.cos(float(th)), r_in * math.sin(float(th)), z])
    faces = []
    n_rings = len(zr_pairs)
    for k in range(n_rings - 1):
        b0, b1 = k * n_theta, (k + 1) * n_theta
        ib0, ib1 = in_base + k * n_theta, in_base + (k + 1) * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
            faces.append([ib0 + i, ib1 + j, ib0 + j])
            faces.append([ib0 + i, ib1 + i, ib1 + j])
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([i, in_base + j, j])
        faces.append([i, in_base + i, in_base + j])
        o_t, i_t = (n_rings - 1) * n_theta, in_base + (n_rings - 1) * n_theta
        faces.append([o_t + i, o_t + j, i_t + j])
        faces.append([o_t + i, i_t + j, i_t + i])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_r3_p1_1r_subgingival_mushrooms_collar_shelf_and_gaping_margin_fail():
    """P1-1R: Bottom-cap exclusion never swallows subgingival emergence walls or 90-deg shelves."""
    # (a) Subgingival 55 deg mushroom (z=0..1.5, r: 2.0->4.142), vertical 1.5..5.0, margin z=1.5 (closed & hollow)
    r55 = 2.0 + 1.5 * math.tan(math.radians(55.0))
    prof_a = ((0.0, 2.0), (1.5, r55), (5.0, r55))
    margin_a = _make_circle_loop(r55, z_mm=1.5, n_pts=48)
    for v_a, f_a in (_make_profile_crown(prof_a), _make_hollow_profile_crown(prof_a, r_in=1.0)):
        qc_a = evaluate_crown_emergence_profile_and_margin_fit(
            v_a, f_a, margin_a, **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
        )
        assert qc_a.status == "FAIL"
        assert "emergence_angle_exceeds_max" in qc_a.failure_reasons
        assert abs(qc_a.max_emergence_angle_deg_measured - 55.0) < 0.25

    # (b) Subgingival 55 deg collar (z=0..0.5) + supragingival 20 deg cone (z=0.5..5.0, margin z=0.5)
    r_c = 2.0 + 0.5 * math.tan(math.radians(55.0))
    r_top = r_c + 4.5 * math.tan(math.radians(20.0))
    v_b, f_b = _make_profile_crown(((0.0, 2.0), (0.5, r_c), (5.0, r_top)))
    qc_b = evaluate_crown_emergence_profile_and_margin_fit(
        v_b, f_b, _make_circle_loop(r_c, z_mm=0.5, n_pts=48), **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
    )
    assert qc_b.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qc_b.failure_reasons
    assert abs(qc_b.max_emergence_angle_deg_measured - 55.0) < 0.25

    # (c) 0.2 deg collar (0..0.5) + exact 90 deg shelf (r: 2->3 at z=0.5, margin z=0.5)
    r_02 = 2.0 + 0.5 * math.tan(math.radians(0.2))
    v_c, f_c = _make_profile_crown(((0.0, 2.0), (0.5, r_02), (0.5, 3.0), (5.0, 3.0)))
    qc_c = evaluate_crown_emergence_profile_and_margin_fit(
        v_c, f_c, _make_circle_loop(3.0, z_mm=0.5, n_pts=48), **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
    )
    assert qc_c.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qc_c.failure_reasons
    assert qc_c.max_emergence_angle_deg_measured >= 89.9

    # (d) 55 deg mushroom (0..3.0) + gaping margin (z=1.2, thr_gap=3.0)
    r55_3 = 2.0 + 3.0 * math.tan(math.radians(55.0))
    v_d, f_d = _make_profile_crown(((0.0, 2.0), (3.0, r55_3), (5.0, r55_3)))
    qc_d = evaluate_crown_emergence_profile_and_margin_fit(
        v_d,
        f_d,
        _make_circle_loop(1.0, z_mm=1.2, n_pts=48),
        **_default_emergence_kwargs(max_emergence_angle_deg=35.0, max_margin_gap_mm=3.0),
    )
    assert qc_d.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qc_d.failure_reasons
    assert abs(qc_d.max_emergence_angle_deg_measured - 55.0) < 0.25


@pytest.mark.parametrize("z_rings", [(-1.5, 0.7, 3.0, 5.0), (-1.0, 1.5, 3.0, 5.0)])
def test_r3_p1_3r_subgingival_crown_straddling_z0_linear_clip_exact(z_rings: Tuple[float, ...]):
    """P1-3R: Subgingival 20-deg cones straddling z=0 clip linearly onto z=0 -> exact 20.000 deg PASS (+ SE(3))."""
    tan20 = math.tan(math.radians(20.0))
    v, f = _make_profile_crown(tuple((z, 2.0 + z * tan20) for z in z_rings))
    margin = _make_circle_loop(2.0 + 0.5 * tan20, z_mm=0.5, n_pts=48)
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(max_emergence_angle_deg=35.0)
    )
    assert qc.status == "PASS"
    assert abs(qc.max_emergence_angle_deg_measured - 20.0) < 1e-6

    # Verify SE(3) 1000 mm invariance on z=0 linear clipping
    R = _rodrigues_matrix((0.3, -0.7, 0.6), 1.05)
    t = np.array([1000.0, -1000.0, 1000.0])
    qc_se3 = evaluate_crown_emergence_profile_and_margin_fit(
        _se3_transform(v, R, t),
        f,
        _se3_transform(margin, R, t),
        **_default_emergence_kwargs(
            implant_platform_lps=t,
            occlusal_axis_lps=R @ np.array([0.0, 0.0, 1.0]),
            max_emergence_angle_deg=35.0,
        ),
    )
    assert qc_se3.status == "PASS"
    assert abs(qc_se3.max_emergence_angle_deg_measured - qc.max_emergence_angle_deg_measured) < 1e-10


def test_r3_p1_2r_dicom_phi_and_prefixed_f06_blocked_zero_echo():
    """P1-2R: All 9 AUDIT-V2100R DICOM PHI & prefixed F06 payloads plus Unicode PHI/homoglyphs blocked with 0 echo."""
    payloads = (
        "AccessionNumber-TEST",
        "StudyID-SYN",
        "Accession_12345",
        "Study_ID_99",
        "StudyInstanceUID_1",
        "SeriesInstanceUID_1",
        "XDOB_2000",
        "SITEd2",
        "CRNd2",
        "SITEhu_850",
        "XBN_123",
        "SOPInstanceUID_1",
        "Be\u0323nh nha\u0302n",
        "Địa_chỉ_1",
        "\u202eCRN-36",
        "\u041dU",
    )
    v, f, margin = _smooth_20deg_case()
    valid_qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_default_emergence_kwargs())
    for payload in payloads:
        with pytest.raises(CrownBottomError) as cb_exc:
            evaluate_crown_emergence_profile_and_margin_fit(
                v, f, margin, **_default_emergence_kwargs(crown_id=payload)
            )
        assert payload not in str(cb_exc.value)
        tampered = copy.copy(valid_qc)
        object.__setattr__(tampered, "crown_id", payload)
        with pytest.raises(EmergenceMarginQCError) as ui_exc:
            emergence_and_margin_qc_summary(emergence_qc=tampered)
        assert payload not in str(ui_exc.value)


@pytest.mark.parametrize(
    "clean_vi_id",
    [
        "thu_nghiem_1",
        "chu_vi_1",
        "huấn_luyện_mô_hình",
        "Thử_nghiệm_1",
        "mão_răng_46",
        "IMP-46",
        "tooth_16",
    ],
)
def test_r3_p2_1r_clean_vietnamese_and_ascii_crown_ids_pass(clean_vi_id: str):
    """P2-1R: Clean ASCII/UTF-8 Vietnamese crown IDs pass both crown_bottom & tooth_seg_step with phi_free=True."""
    v, f, margin = _smooth_20deg_case()
    qc = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_default_emergence_kwargs(crown_id=clean_vi_id)
    )
    assert qc.crown_id == clean_vi_id
    summary = emergence_and_margin_qc_summary(emergence_qc=qc)
    assert summary["crown_id"] == clean_vi_id
    assert summary["phi_free"] is True
    encoded = json.dumps(summary, allow_nan=False, ensure_ascii=False)
    assert json.loads(encoded)["crown_id"] == clean_vi_id
