"""V2-118: Regression tests closing all 13 Astra XA-W14B3 findings (G01-G13) on #105 V2-100."""
from __future__ import annotations

import copy
import dataclasses
import json
import math
import os
import sys
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pytest

import ivn.crown_bottom as crown_bottom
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
from ivn.phi_f06_guard import DICOM_FORBIDDEN_IDENTIFIER_TAGS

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
# Fixtures matching XA_W14B3_ASTRA.md verbatim
# --------------------------------------------------------------------------------------------------
def _rodrigues(axis: Sequence[float], angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / float(np.linalg.norm(a))
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle_rad) * K + (1.0 - math.cos(angle_rad)) * (K @ K)


_RIGID_R = _rodrigues((0.6, -0.8, 0.4), 1.23)
_RIGID_T = np.array([1000.0, -1000.0, 1000.0], dtype=np.float64)
_Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_ORIGIN = np.zeros(3, dtype=np.float64)


def _pose(pts: np.ndarray) -> np.ndarray:
    return pts @ _RIGID_R.T + _RIGID_T[None, :]


def _em_defaults(**overrides) -> Dict[str, object]:
    kw: Dict[str, object] = {
        "implant_platform_lps": _ORIGIN.copy(),
        "occlusal_axis_lps": _Z_AXIS.copy(),
        "max_emergence_angle_deg": 35.0,
        "max_margin_gap_mm": 0.10,
        "min_cervical_collar_height_mm": 0.30,
        "emergence_zone_height_mm": 3.0,
    }
    kw.update(overrides)
    return kw


def _ml_defaults(**overrides) -> Dict[str, object]:
    kw: Dict[str, object] = {
        "occlusal_axis_lps": _Z_AXIS.copy(),
        "max_segment_length_mm": 1.0,
        "max_curvature_inv_mm": 0.60,
        "min_loop_perimeter_mm": 10.0,
        "max_vertical_step_mm": 0.50,
    }
    kw.update(overrides)
    return kw


def _circle(r: float, z: float, n: int = 48) -> np.ndarray:
    th = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack((r * np.cos(th), r * np.sin(th), np.full(n, z, dtype=np.float64)))


def _rings(zr_pairs: Sequence[Tuple[float, float]], n_theta: int = 48) -> Tuple[np.ndarray, np.ndarray]:
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts: List[List[float]] = []
    for z, r in zr_pairs:
        for th in ths:
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    bc = len(verts)
    verts.append([0.0, 0.0, zr_pairs[0][0]])
    tc = len(verts)
    verts.append([0.0, 0.0, zr_pairs[-1][0]])
    faces: List[List[int]] = []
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


def _hollow_rings(
    zr_pairs: Sequence[Tuple[float, float]], *, r_in: float = 1.0, n_theta: int = 48
) -> Tuple[np.ndarray, np.ndarray]:
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    verts = [[r * math.cos(float(th)), r * math.sin(float(th)), z] for z, r in zr_pairs for th in ths]
    in_base = len(verts)
    n_rings = len(zr_pairs)
    # Build monotone non-degenerate inner bore from z_bot to z_top
    z_bot, z_top = float(zr_pairs[0][0]), float(zr_pairs[-1][0])
    in_zs = np.linspace(z_bot, z_top, n_rings)
    for z_in in in_zs:
        for th in ths:
            verts.append([r_in * math.cos(float(th)), r_in * math.sin(float(th)), float(z_in)])
    faces: List[List[int]] = []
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


def _open_loft(ring_list: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    n = int(ring_list[0].shape[0])
    verts = np.vstack(ring_list).astype(np.float64)
    faces: List[List[int]] = []
    for k in range(len(ring_list) - 1):
        b0, b1 = k * n, (k + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
    return verts, np.asarray(faces, dtype=np.int64)


def _cylinder() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    v, f = _rings(((0.5, 2.0), (4.5, 2.0)))
    return v, f, _circle(2.0, 0.5)


# --------------------------------------------------------------------------------------------------
# G01 (P1): Reentrant downward outer wall + 90-deg shelf must FAIL at 90 deg
# --------------------------------------------------------------------------------------------------
def test_g01_reentrant_downward_outer_wall_and_90deg_shelf_fail():
    prof = ((0.5, 2.0), (2.5, 2.0), (2.3, 2.7), (2.3, 3.0), (4.5, 3.0))
    margin = _circle(3.0, 2.6)
    for v, f in (_rings(prof), _hollow_rings(prof, r_in=1.0)):
        qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults())
        assert qc.status == "FAIL"
        assert "emergence_angle_exceeds_max" in qc.failure_reasons
        assert qc.max_emergence_angle_deg_measured >= 89.9

        qc_p = evaluate_crown_emergence_profile_and_margin_fit(
            _pose(v),
            f,
            _pose(margin),
            **_em_defaults(implant_platform_lps=_RIGID_T, occlusal_axis_lps=_RIGID_R @ _Z_AXIS),
        )
        assert qc_p.status == "FAIL"
        assert qc_p.max_emergence_angle_deg_measured >= 89.9
        assert abs(qc_p.max_emergence_angle_deg_measured - qc.max_emergence_angle_deg_measured) < 1e-10


# --------------------------------------------------------------------------------------------------
# G02 (P1): Multi-hit non-convex walls & exterior slot flare (SE(3) 1000 mm invariant)
# --------------------------------------------------------------------------------------------------
def test_g02_multihit_nonconvex_vertical_wall_and_75deg_flare():
    poly = [
        (-3.0, -3.0),
        (4.0, -3.0),
        (4.0, 0.2),
        (3.0, 0.2),
        (3.0, 0.9),
        (4.0, 0.9),
        (4.0, 3.0),
        (-3.0, 3.0),
    ]
    rings_v = [np.array([[x, y, z] for x, y in poly], dtype=np.float64) for z in (0.5, 1.5, 1.6, 5.0)]
    v1, f1 = _open_loft(rings_v)
    m1 = rings_v[0]

    qc1 = evaluate_crown_emergence_profile_and_margin_fit(v1, f1, m1, **_em_defaults())
    qc1_p = evaluate_crown_emergence_profile_and_margin_fit(
        _pose(v1),
        f1,
        _pose(m1),
        **_em_defaults(implant_platform_lps=_RIGID_T, occlusal_axis_lps=_RIGID_R @ _Z_AXIS),
    )
    assert qc1.status == "PASS"
    assert qc1_p.status == "PASS"
    assert qc1.max_emergence_angle_deg_measured < 1e-9
    assert qc1_p.max_emergence_angle_deg_measured < 1e-9

    # Second loft: y=0.9 lowered to 0.5 on last two rings -> exterior atan(4)=75.963757 deg flare
    poly_hi = [
        (-3.0, -3.0),
        (4.0, -3.0),
        (4.0, 0.2),
        (3.0, 0.2),
        (3.0, 0.5),
        (4.0, 0.5),
        (4.0, 3.0),
        (-3.0, 3.0),
    ]
    rings_f = [
        np.array([[x, y, 0.5] for x, y in poly], dtype=np.float64),
        np.array([[x, y, 2.7] for x, y in poly], dtype=np.float64),
        np.array([[x, y, 2.8] for x, y in poly_hi], dtype=np.float64),
        np.array([[x, y, 5.0] for x, y in poly_hi], dtype=np.float64),
    ]
    v2, f2 = _open_loft(rings_f)
    m2 = rings_f[0]
    expected_deg = math.degrees(math.atan(4.0))

    qc2 = evaluate_crown_emergence_profile_and_margin_fit(v2, f2, m2, **_em_defaults())
    qc2_p = evaluate_crown_emergence_profile_and_margin_fit(
        _pose(v2),
        f2,
        _pose(m2),
        **_em_defaults(implant_platform_lps=_RIGID_T, occlusal_axis_lps=_RIGID_R @ _Z_AXIS),
    )
    assert qc2.status == "FAIL"
    assert qc2_p.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qc2.failure_reasons
    assert abs(qc2.max_emergence_angle_deg_measured - expected_deg) < 1e-6
    assert abs(qc2_p.max_emergence_angle_deg_measured - expected_deg) < 1e-6
    assert abs(qc2_p.max_emergence_angle_deg_measured - qc2.max_emergence_angle_deg_measured) < 1e-10


# --------------------------------------------------------------------------------------------------
# G03 (P1): Quarter-edge 0.176777 mm margin gap caught by 1-Lipschitz bisection + arc-length RMS
# --------------------------------------------------------------------------------------------------
def test_g03_quarter_edge_margin_gap_caught_and_arclength_rms():
    # Margin: square [-2, 2]^2 sampled each 1 mm at z = 0.5
    sq_pts: List[Tuple[float, float]] = []
    for x in (-2.0, -1.0, 0.0, 1.0):
        sq_pts.append((x, -2.0))
    for y in (-2.0, -1.0, 0.0, 1.0):
        sq_pts.append((2.0, y))
    for x in (2.0, 1.0, 0.0, -1.0):
        sq_pts.append((x, 2.0))
    for y in (2.0, 1.0, 0.0, -1.0):
        sq_pts.append((-2.0, y))
    margin = np.array([[x, y, 0.5] for x, y in sq_pts], dtype=np.float64)

    # Crown polygon: insert (0.25, -1.75), (0.5, -2.0) between (0, -2) and (1, -2)
    crown_xy: List[Tuple[float, float]] = []
    for x, y in sq_pts:
        crown_xy.append((x, y))
        if x == 0.0 and y == -2.0:
            crown_xy.append((0.25, -1.75))
            crown_xy.append((0.5, -2.0))
    r0 = np.array([[x, y, 0.5] for x, y in crown_xy], dtype=np.float64)
    r1 = np.array([[x, y, 4.5] for x, y in crown_xy], dtype=np.float64)
    v, f = _open_loft([r0, r1])

    exact_gap = 0.25 / math.sqrt(2.0)
    exact_rms = exact_gap / math.sqrt(96.0)

    qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults())
    assert qc.status == "FAIL"
    assert qc.failure_reasons == ("margin_gap_exceeds_max",)
    assert abs(qc.max_margin_gap_mm_measured - exact_gap) < 1e-6
    assert abs(qc.rms_margin_gap_mm_measured - exact_rms) < 1e-4

    # SE(3) 1000 mm invariance
    qc_p = evaluate_crown_emergence_profile_and_margin_fit(
        _pose(v),
        f,
        _pose(margin),
        **_em_defaults(implant_platform_lps=_RIGID_T, occlusal_axis_lps=_RIGID_R @ _Z_AXIS),
    )
    assert qc_p.status == "FAIL"
    assert abs(qc_p.max_margin_gap_mm_measured - qc.max_margin_gap_mm_measured) < 1e-10
    assert abs(qc_p.rms_margin_gap_mm_measured - qc.rms_margin_gap_mm_measured) < 1e-10

    # Combined summary with matching MarginLineContinuityQC validates G03 + G12 harmony
    ml = evaluate_margin_line_continuity_and_curvature(
        margin, **_ml_defaults(max_segment_length_mm=1.5, max_curvature_inv_mm=1.0)
    )
    summary = emergence_and_margin_qc_summary(emergence_qc=qc, margin_qc=ml)
    assert summary["overall_status"] == "FAIL"
    assert "margin_gap_exceeds_max" in summary["failure_reasons"]
    assert summary["phi_free"] is True


# --------------------------------------------------------------------------------------------------
# G04 (P2): Margin on flat bottom cap or inner bore must FAIL (cervical cameo correspondence)
# --------------------------------------------------------------------------------------------------
def test_g04_margin_on_flat_cap_or_inner_bore_fails():
    # (1) Margin on flat bottom cap (r=2 vs 48-gon outer wall r=3 -> exact 1.0*cos(pi/48) = 0.997859 mm gap)
    v_cap, f_cap = _rings(((0.5, 3.0), (4.5, 3.0)))
    m_cap = _circle(2.0, 0.5)
    qc_cap = evaluate_crown_emergence_profile_and_margin_fit(v_cap, f_cap, m_cap, **_em_defaults())
    assert qc_cap.status == "FAIL"
    assert "margin_gap_exceeds_max" in qc_cap.failure_reasons
    assert abs(qc_cap.max_margin_gap_mm_measured - 1.0 * math.cos(math.pi / 48.0)) < 1e-4

    # (2) Margin on inner bore (r_in=1.5 vs 48-gon outer wall r=3.0 -> exact 1.5*cos(pi/48) = 1.496788 mm gap)
    v_hol, f_hol = _hollow_rings(((0.5, 3.0), (4.5, 3.0)), r_in=1.5)
    m_hol = _circle(1.5, 1.0)
    qc_hol = evaluate_crown_emergence_profile_and_margin_fit(v_hol, f_hol, m_hol, **_em_defaults())
    assert qc_hol.status == "FAIL"
    assert "margin_gap_exceeds_max" in qc_hol.failure_reasons
    assert abs(qc_hol.max_margin_gap_mm_measured - 1.5 * math.cos(math.pi / 48.0)) < 1e-4


# --------------------------------------------------------------------------------------------------
# G05 (P1): Split-vertex inverted cylinder must be rejected via coincident-vertex canonicalization
# --------------------------------------------------------------------------------------------------
def test_g05_split_vertex_inverted_cylinder_rejected():
    v, f, margin = _cylinder()
    f_rev = f[:, [0, 2, 1]].copy()
    v_split = np.vstack((v, v[96:97]))
    f_rev[96, 2] = 98
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v_split, f_rev, margin, **_em_defaults())
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            _pose(v_split),
            f_rev,
            _pose(margin),
            **_em_defaults(implant_platform_lps=_RIGID_T, occlusal_axis_lps=_RIGID_R @ _Z_AXIS),
        )


# --------------------------------------------------------------------------------------------------
# G06 (P1): Pinch vertex (two disjoint link cycles) & non-incident point/edge contact rejected
# --------------------------------------------------------------------------------------------------
def test_g06_pinch_vertex_and_nonincident_contacts_rejected():
    v, f, margin = _cylinder()

    # (1) Outward tetrahedron sharing only top center vertex 97 (two disjoint link cycles)
    tet_v = np.array([[0.4, 0.0, 5.0], [0.0, 0.4, 5.0], [-0.3, -0.3, 5.0]], dtype=np.float64)
    v_pinch = np.vstack((v, tet_v))
    tet_f = np.array([[97, 99, 98], [97, 100, 99], [97, 98, 100], [98, 99, 100]], dtype=np.int64)
    f_pinch = np.vstack((f, tet_f))
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v_pinch, f_pinch, margin, **_em_defaults())
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            _pose(v_pinch),
            f_pinch,
            _pose(margin),
            **_em_defaults(implant_platform_lps=_RIGID_T, occlusal_axis_lps=_RIGID_R @ _Z_AXIS),
        )

    # (2) Separate triangle touching top cap interior at (0.6, 0.3, 4.5)
    tri_v = np.array([[0.6, 0.3, 4.5], [0.6, 0.4, 5.0], [0.8, 0.3, 5.0]], dtype=np.float64)
    v_touch = np.vstack((v, tri_v))
    f_touch = np.vstack((f, np.array([[len(v), len(v) + 1, len(v) + 2]], dtype=np.int64)))
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v_touch, f_touch, margin, **_em_defaults())
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            _pose(v_touch),
            f_touch,
            _pose(margin),
            **_em_defaults(implant_platform_lps=_RIGID_T, occlusal_axis_lps=_RIGID_R @ _Z_AXIS),
        )


# --------------------------------------------------------------------------------------------------
# G07 (P2): Exact rim-relative 3D clipping & area weighting (mesh/split invariant)
# --------------------------------------------------------------------------------------------------
def test_g07_scalloped_zone_clipping_and_coplanar_split_invariance():
    # (1) Scalloped base z_base = 1 + 0.55*cos(2*theta), flare starts strictly above 3.0 mm (at 3.05 mm)
    for n_th in (48, 96):
        ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
        z_base = 1.0 + 0.55 * np.cos(2.0 * ths)
        spec = ((0.0, 2.0), (3.05, 2.0), (3.25, 2.4), (5.0, 2.4))
        ring_arrs = [
            np.column_stack((r * np.cos(ths), r * np.sin(ths), z_base + h)) for h, r in spec
        ]
        v_s, f_s = _open_loft(ring_arrs)
        m_s = ring_arrs[0]
        qc_s = evaluate_crown_emergence_profile_and_margin_fit(v_s, f_s, m_s, **_em_defaults())
        assert qc_s.status == "PASS"
        assert qc_s.max_emergence_angle_deg_measured < 1e-6

    # (2) Coplanar split at (3.5, 4.0) must preserve exact mean emergence angle
    v_a, f_a = _rings(((0.5, 2.0), (1.5, 2.0), (9.5, 10.0)))
    v_b, f_b = _rings(((0.5, 2.0), (1.5, 2.0), (3.5, 4.0), (9.5, 10.0)))
    m_ab = _circle(2.0, 0.5)
    qc_a = evaluate_crown_emergence_profile_and_margin_fit(v_a, f_a, m_ab, **_em_defaults(max_emergence_angle_deg=50.0))
    qc_b = evaluate_crown_emergence_profile_and_margin_fit(v_b, f_b, m_ab, **_em_defaults(max_emergence_angle_deg=50.0))
    assert abs(qc_a.mean_emergence_angle_deg_measured - qc_b.mean_emergence_angle_deg_measured) < 1e-9
    assert abs(qc_a.mean_emergence_angle_deg_measured - 36.359420) < 1e-4


# --------------------------------------------------------------------------------------------------
# G08 (P2): Forward-error-aware boundary decision rule (zero PASS -> FAIL flips under SE(3) 1000 mm)
# --------------------------------------------------------------------------------------------------
def test_g08_boundary_equality_indeterminate_both_poses():
    v, f, margin = _cylinder()

    # (1) Cylinder collar minimum == 0.5 -> indeterminate in BOTH local and rigid pose
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, f, margin, **_em_defaults(min_cervical_collar_height_mm=0.5)
        )
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            _pose(v),
            f,
            _pose(margin),
            **_em_defaults(
                implant_platform_lps=_RIGID_T,
                occlusal_axis_lps=_RIGID_R @ _Z_AXIS,
                min_cervical_collar_height_mm=0.5,
            ),
        )

    # (2) Circle vertical-step maximum == 0.0 -> indeterminate in BOTH poses
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(margin, **_ml_defaults(max_vertical_step_mm=0.0))
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(
            _pose(margin), **_ml_defaults(occlusal_axis_lps=_RIGID_R @ _Z_AXIS, max_vertical_step_mm=0.0)
        )

    # (3) 4 cardinal points on radius 2, segment limit 3, curvature limit 0.5 -> indeterminate in BOTH poses
    cardinal = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [-2.0, 0.0, 0.5], [0.0, -2.0, 0.5]], dtype=np.float64)
    kw_c = _ml_defaults(max_segment_length_mm=3.0, max_curvature_inv_mm=0.5)
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(cardinal, **kw_c)
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(
            _pose(cardinal), **_ml_defaults(occlusal_axis_lps=_RIGID_R @ _Z_AXIS, max_segment_length_mm=3.0, max_curvature_inv_mm=0.5)
        )


# --------------------------------------------------------------------------------------------------
# G09 (P2): Nearly coincident triplet curvature blow-up rejected in BOTH poses
# --------------------------------------------------------------------------------------------------
def test_g09_nearly_coincident_triplet_curvature_uncertainty_rejected():
    ths = [0.0, 1e-7, 2e-7] + [k * math.pi / 12.0 for k in range(1, 24)]
    loop = np.array([[2.0 * math.cos(t), 2.0 * math.sin(t), 0.5] for t in ths], dtype=np.float64)
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(loop, **_ml_defaults(max_curvature_inv_mm=0.6))
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(
            _pose(loop), **_ml_defaults(occlusal_axis_lps=_RIGID_R @ _Z_AXIS, max_curvature_inv_mm=0.6)
        )


# --------------------------------------------------------------------------------------------------
# G10 (P2): Big-endian uint64 (>u8) rejected across all array paths
# --------------------------------------------------------------------------------------------------
def test_g10_big_endian_uint64_rejected_both_modules():
    v, f, margin = _cylinder()
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(v, f.astype(">u8"), margin, **_em_defaults())
    with pytest.raises(CrownBottomError):
        evaluate_crown_emergence_profile_and_margin_fit(
            v, f, margin, **_em_defaults(occlusal_axis_lps=np.array([0, 0, 1], dtype=">u8"))
        )

    loop_u8 = np.array([[4, 2, 1], [2, 4, 1], [0, 2, 1], [2, 0, 1]], dtype=">u8")
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(
            loop_u8, **_ml_defaults(max_segment_length_mm=3.0, min_loop_perimeter_mm=5.0)
        )
    with pytest.raises(MarginLineError):
        evaluate_margin_line_continuity_and_curvature(
            loop_u8.astype(np.float64),
            **_ml_defaults(
                occlusal_axis_lps=np.array([0, 0, 1], dtype=">u8"),
                max_segment_length_mm=3.0,
                min_loop_perimeter_mm=5.0,
            ),
        )


# --------------------------------------------------------------------------------------------------
# G11 (P1): Dict-subclass __dict__ spoofing rejected before any lookup
# --------------------------------------------------------------------------------------------------
def test_g11_dict_subclass_spoofing_rejected():
    v, f, margin = _cylinder()
    em_pass = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults())
    em_fail = evaluate_crown_emergence_profile_and_margin_fit(
        v, f, margin, **_em_defaults(min_cervical_collar_height_mm=0.6)
    )
    ml_pass = evaluate_margin_line_continuity_and_curvature(margin, **_ml_defaults())
    ml_fail = evaluate_margin_line_continuity_and_curvature(margin, **_ml_defaults(max_curvature_inv_mm=0.4))

    class _SpoofDict(dict):
        def __init__(self, real: dict, decoy: dict) -> None:
            super().__init__(real)
            self._decoy = decoy

        def __getitem__(self, key):
            return self._decoy[key]

    em_spoof = copy.copy(em_fail)
    object.__setattr__(em_spoof, "__dict__", _SpoofDict(dict(em_fail.__dict__), dict(em_pass.__dict__)))
    with pytest.raises(CrownBottomError):
        EmergenceProfileQC.validate(em_spoof)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=em_spoof)

    ml_spoof = copy.copy(ml_fail)
    object.__setattr__(ml_spoof, "__dict__", _SpoofDict(dict(ml_fail.__dict__), dict(ml_pass.__dict__)))
    with pytest.raises(MarginLineError):
        MarginLineContinuityQC.validate(ml_spoof)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(margin_qc=ml_spoof)


# --------------------------------------------------------------------------------------------------
# G12 (P2): Algebraic invariants (RMS > 0 / 1-Lipschitz LB, even N, N=2n, mean_k >= max_k/n)
# --------------------------------------------------------------------------------------------------
def test_g12_algebraic_invariants_enforced():
    v, f, margin = _cylinder()
    em_pass = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults())
    ml_pass = evaluate_margin_line_continuity_and_curvature(margin, **_ml_defaults())

    # (1) max_gap=0.08 with rms=0.0 -> rejected
    with pytest.raises(CrownBottomError):
        dataclasses.replace(em_pass, max_margin_gap_mm_measured=0.08, rms_margin_gap_mm_measured=0.0)

    # (2) odd sample count 7 -> rejected
    with pytest.raises(CrownBottomError):
        dataclasses.replace(em_pass, n_margin_samples=7)

    # (3) mean_kappa=0.0 with max_kappa=0.5 -> rejected
    with pytest.raises(MarginLineError):
        dataclasses.replace(ml_pass, mean_curvature_inv_mm_measured=0.0, max_curvature_inv_mm_measured=0.5)

    # (4) Combined records with N != 2n -> rejected
    ml_36 = evaluate_margin_line_continuity_and_curvature(_circle(2.0, 0.5, n=36), **_ml_defaults())
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=em_pass, margin_qc=ml_36)

    # (5) Combined records violating continuous 1-Lipschitz RMS lower bound -> rejected
    em_tiny_rms = dataclasses.replace(em_pass, max_margin_gap_mm_measured=0.08, rms_margin_gap_mm_measured=0.001)
    with pytest.raises(EmergenceMarginQCError):
        emergence_and_margin_qc_summary(emergence_qc=em_tiny_rms, margin_qc=ml_pass)


# --------------------------------------------------------------------------------------------------
# G13 (P1): Canonical PHI/DICOM/F06 unification across crown_bottom & tooth_seg_step (0 echo)
# --------------------------------------------------------------------------------------------------
def test_g13_canonical_phi_dicom_f06_all_47_keywords_and_examples_blocked_zero_echo():
    v, f, margin = _cylinder()
    valid_qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults())

    payloads = [f"{kw}-SYN" for kw in sorted(DICOM_FORBIDDEN_IDENTIFIER_TAGS)] + [
        "StudyDate-20010101",
        "SĐT-77",
        "Họ_và_tên_SYN",
        "Mật_độ_xương_850",
        "D5",
        "Accession_12345",
        "SOPInstanceUID_1",
        "XBN_123",
        "CRN_84+912+345+678",
    ]
    assert len(payloads) >= 56
    for payload in payloads:
        with pytest.raises(CrownBottomError) as cb_exc:
            evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults(crown_id=payload))
        assert payload not in str(cb_exc.value)

        tampered = copy.copy(valid_qc)
        object.__setattr__(tampered, "crown_id", payload)
        with pytest.raises(EmergenceMarginQCError) as ui_exc:
            emergence_and_margin_qc_summary(emergence_qc=tampered)
        assert payload not in str(ui_exc.value)

    # Clean IDs still pass with phi_free=True and ReviewGraph immutable
    gate = WorkflowGate()
    a_before = copy.deepcopy(gate.graph.a)
    log_before = copy.deepcopy(gate.graph.log)
    for clean_id in ("CRN-36", "thu_nghiem_1", "chu_vi_1", "huấn_luyện_mô_hình", "Thử_nghiệm_1"):
        em = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults(crown_id=clean_id))
        ml = evaluate_margin_line_continuity_and_curvature(margin, **_ml_defaults())
        summary = emergence_and_margin_qc_summary(emergence_qc=em, margin_qc=ml)
        assert summary["crown_id"] == clean_id
        assert summary["phi_free"] is True
        json.dumps(summary, allow_nan=False, ensure_ascii=False)
    assert gate.graph.a == a_before
    assert gate.graph.log == log_before


# --------------------------------------------------------------------------------------------------
# Real Clinical IOS Bundles: SE(3) 1000 mm invariance after V2-118 fixes
# --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(("sample_name", "upper"), [("real_lower", False), ("real_upper", True)])
def test_v2_118_real_bundles_se3_invariance(sample_name: str, upper: bool):
    default_demo_dir = REPO_ROOT.parent.parent / "implantvn" / "outputs" / "demo_bundles"
    demo_dir = Path(os.environ.get("IMPLANTVN_DEMO_BUNDLE_DIR", str(default_demo_dir)))
    if not (demo_dir / sample_name).exists():
        pytest.skip(f"Demo bundle {sample_name} not available")
    bundle = load_real_bundle(demo_dir / sample_name)
    mesh = bundle.meshes[0]
    occlusal = np.array([0.0, 0.0, -1.0 if upper else 1.0], dtype=np.float64)
    z_all = mesh.vertices_lps @ occlusal
    hi_pts = mesh.vertices_lps[z_all >= float(np.percentile(z_all, 92.0))]
    cusp = hi_pts[int(np.argmax(np.abs(hi_pts[:, 0])))]
    rel = mesh.vertices_lps - cusp[None, :]
    rel_z = rel @ occlusal
    r_h = np.linalg.norm(rel - rel_z[:, None] * occlusal[None, :], axis=1)
    v_keep = (r_h <= 5.5) & (rel_z >= -6.5) & (rel_z <= 2.0)
    sub_f = mesh.faces[v_keep[mesh.faces[:, 0]] & v_keep[mesh.faces[:, 1]] & v_keep[mesh.faces[:, 2]]]
    e1 = mesh.vertices_lps[sub_f[:, 1]] - mesh.vertices_lps[sub_f[:, 0]]
    e2 = mesh.vertices_lps[sub_f[:, 2]] - mesh.vertices_lps[sub_f[:, 0]]
    sub_f = sub_f[np.linalg.norm(np.cross(e1, e2), axis=1) > 1e-10]
    used_v, inv = np.unique(sub_f.ravel(), return_inverse=True)
    roi_v = mesh.vertices_lps[used_v]
    roi_f = inv.reshape(-1, 3).astype(np.int64)
    roi_z = roi_v @ occlusal
    z_plat = float(np.percentile(roi_z, 25.0))
    xy_c = roi_v[np.abs(roi_z - z_plat) <= 1.0].mean(axis=0)
    platform = xy_c + (z_plat - float(xy_c @ occlusal)) * occlusal
    rel_roi = roi_v - platform[None, :]
    band = rel_roi[(rel_roi @ occlusal >= 0.2) & (rel_roi @ occlusal <= 1.2)]
    r_med = float(np.clip(np.median(np.linalg.norm(band - (band @ occlusal)[:, None] * occlusal[None, :], axis=1)), 1.8, 4.5))
    ths = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False)
    margin = np.array(
        [platform + np.array([r_med * math.cos(float(t)), r_med * math.sin(float(t)), 0.0]) + 0.6 * occlusal for t in ths],
        dtype=np.float64,
    )

    em0 = evaluate_crown_emergence_profile_and_margin_fit(
        roi_v, roi_f, margin,
        implant_platform_lps=platform, occlusal_axis_lps=occlusal,
        max_emergence_angle_deg=45.0, max_margin_gap_mm=2.5,
        min_cervical_collar_height_mm=0.3, emergence_zone_height_mm=3.0,
        crown_id=f"{sample_name}_v2118",
    )
    em1 = evaluate_crown_emergence_profile_and_margin_fit(
        _pose(roi_v), roi_f, _pose(margin),
        implant_platform_lps=_RIGID_R @ platform + _RIGID_T, occlusal_axis_lps=_RIGID_R @ occlusal,
        max_emergence_angle_deg=45.0, max_margin_gap_mm=2.5,
        min_cervical_collar_height_mm=0.3, emergence_zone_height_mm=3.0,
        crown_id=f"{sample_name}_v2118",
    )
    assert abs(em1.max_emergence_angle_deg_measured - em0.max_emergence_angle_deg_measured) < 1e-10
    assert abs(em1.max_margin_gap_mm_measured - em0.max_margin_gap_mm_measured) < 1e-10
    assert abs(em1.rms_margin_gap_mm_measured - em0.rms_margin_gap_mm_measured) < 1e-10


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118 P1-1: Eccentric / Cantilevered Crowns (BVH Intaglio 3-Ray Enclosure Gate)
# --------------------------------------------------------------------------------------------------
def _eccentric_flared_box(
    z_xnear: tuple[tuple[float, float], ...],
    x_far: float,
    y_half: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a closed outward-oriented rectangular crown prism with near-wall flare."""
    verts: list[list[float]] = []
    for z_val, x_near in z_xnear:
        verts.extend(
            [
                [x_near, -y_half, z_val],
                [x_far, -y_half, z_val],
                [x_far, y_half, z_val],
                [x_near, y_half, z_val],
            ]
        )
    v = np.asarray(verts, dtype=np.float64)
    faces: list[list[int]] = []
    n_rings = len(z_xnear)
    for k in range(n_rings - 1):
        b0 = 4 * k
        b1 = 4 * (k + 1)
        for i in range(4):
            j = (i + 1) % 4
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
    # Bottom cap (outward normal -z) and top cap (outward normal +z)
    faces.append([0, 2, 1])
    faces.append([0, 3, 2])
    top = 4 * (n_rings - 1)
    faces.append([top + 0, top + 1, top + 2])
    faces.append([top + 0, top + 2, top + 3])
    f = np.asarray(faces, dtype=np.int64)

    # Dense perimeter margin loop on the bottom rim
    z0, x0 = z_xnear[0]
    corners = [
        np.array([x0, -y_half, z0]),
        np.array([x_far, -y_half, z0]),
        np.array([x_far, y_half, z0]),
        np.array([x0, y_half, z0]),
    ]
    m_pts: list[np.ndarray] = []
    for c_idx in range(4):
        p_a = corners[c_idx]
        p_b = corners[(c_idx + 1) % 4]
        for s in range(4):
            m_pts.append(p_a + (s / 4.0) * (p_b - p_a))
    return v, f, np.asarray(m_pts, dtype=np.float64)


def test_audit_v2118_p1_1_eccentric_cantilever_crowns_preserve_near_cameo_wall():
    # (1) 60.0 deg overhang (> 35 deg) on eccentric box x in [3, 7], y in [-2, 2], z in [0.5, 4.5]
    x_60 = 3.0 - 0.5 * math.tan(math.radians(60.0))
    v1, f1, m1 = _eccentric_flared_box(((0.5, 3.0), (1.0, 3.0), (1.5, x_60), (4.5, x_60)), 7.0, 2.0)
    kw1 = dict(
        implant_platform_lps=[0.0, 0.0, 0.0],
        occlusal_axis_lps=[0.0, 0.0, 1.0],
        max_emergence_angle_deg=35.0,
        max_margin_gap_mm=5.0,
        min_cervical_collar_height_mm=0.2,
        emergence_zone_height_mm=3.0,
    )
    qc1 = evaluate_crown_emergence_profile_and_margin_fit(v1, f1, m1, **kw1)
    assert qc1.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qc1.failure_reasons
    assert qc1.max_emergence_angle_deg_measured == pytest.approx(60.0, abs=1e-5)
    qc1_se3 = evaluate_crown_emergence_profile_and_margin_fit(
        _pose(v1), f1, _pose(m1),
        **{**kw1, "implant_platform_lps": _RIGID_T, "occlusal_axis_lps": _RIGID_R @ _Z_AXIS},
    )
    assert qc1_se3.status == "FAIL"
    assert abs(qc1_se3.max_emergence_angle_deg_measured - qc1.max_emergence_angle_deg_measured) < 1e-10

    # (2) 28.0 deg flare (> 20 deg, nz = -0.469 >= -0.5) on eccentric box x in [3, 7]
    x_28 = 3.0 - 1.0 * math.tan(math.radians(28.0))
    v2, f2, m2 = _eccentric_flared_box(((0.5, 3.0), (1.0, 3.0), (2.0, x_28), (4.5, x_28)), 7.0, 2.0)
    kw2 = {**kw1, "max_emergence_angle_deg": 20.0}
    qc2 = evaluate_crown_emergence_profile_and_margin_fit(v2, f2, m2, **kw2)
    assert qc2.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qc2.failure_reasons
    assert qc2.max_emergence_angle_deg_measured == pytest.approx(28.0, abs=1e-5)
    qc2_se3 = evaluate_crown_emergence_profile_and_margin_fit(
        _pose(v2), f2, _pose(m2),
        **{**kw2, "implant_platform_lps": _RIGID_T, "occlusal_axis_lps": _RIGID_R @ _Z_AXIS},
    )
    assert qc2_se3.status == "FAIL"
    assert abs(qc2_se3.max_emergence_angle_deg_measured - qc2.max_emergence_angle_deg_measured) < 1e-10

    # (3) 63.435 deg cantilever overhang (0.5 mm platform offset, x=0.5 -> 0.1 over z=1.0 -> 1.2)
    v3, f3, m3 = _eccentric_flared_box(((0.5, 0.5), (1.0, 0.5), (1.2, 0.1), (4.5, 0.1)), 5.5, 3.0)
    qc3 = evaluate_crown_emergence_profile_and_margin_fit(v3, f3, m3, **kw1)
    expected_63 = math.degrees(math.atan2(0.4, 0.2))
    assert qc3.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qc3.failure_reasons
    assert qc3.max_emergence_angle_deg_measured == pytest.approx(expected_63, abs=1e-5)
    qc3_se3 = evaluate_crown_emergence_profile_and_margin_fit(
        _pose(v3), f3, _pose(m3),
        **{**kw1, "implant_platform_lps": _RIGID_T, "occlusal_axis_lps": _RIGID_R @ _Z_AXIS},
    )
    assert qc3_se3.status == "FAIL"
    assert abs(qc3_se3.max_emergence_angle_deg_measured - qc3.max_emergence_angle_deg_measured) < 1e-10

    # (4) Clean vertical cylinder R=2.0 centered at x=+5.0 with margin on bottom rim (0.000 mm gap -> PASS)
    v_cyl, f_cyl = _rings(((0.5, 2.0), (4.5, 2.0)), n_theta=48)
    m_cyl = _circle(2.0, 0.5, n=48)
    shift = np.array([5.0, 0.0, 0.0], dtype=np.float64)
    v4 = v_cyl + shift[None, :]
    m4 = m_cyl + shift[None, :]
    kw4 = {**kw1, "max_margin_gap_mm": 0.2}
    qc4 = evaluate_crown_emergence_profile_and_margin_fit(v4, f_cyl, m4, **kw4)
    assert qc4.status == "PASS"
    assert qc4.passed is True
    assert qc4.failure_reasons == ()
    assert qc4.max_margin_gap_mm_measured < 1e-6
    assert qc4.rms_margin_gap_mm_measured < 1e-6
    assert qc4.max_emergence_angle_deg_measured < 1e-6
    qc4_se3 = evaluate_crown_emergence_profile_and_margin_fit(
        _pose(v4), f_cyl, _pose(m4),
        **{**kw4, "implant_platform_lps": _RIGID_T, "occlusal_axis_lps": _RIGID_R @ _Z_AXIS},
    )
    assert qc4_se3.status == "PASS"
    assert abs(qc4_se3.max_margin_gap_mm_measured - qc4.max_margin_gap_mm_measured) < 1e-10


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118 P1-2: Minimal TitleCase Vietnamese Syllable Exemption Blocks All 8 F06 Bypasses
# --------------------------------------------------------------------------------------------------
def test_audit_v2118_p1_2_titlecase_vi_exemption_blocks_all_8_f06_bypasses_and_allows_clean_vi():
    v, f, margin = _cylinder()
    valid_qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults())
    ml = evaluate_margin_line_continuity_and_curvature(margin, **_ml_defaults())

    bypasses = (
        "Thử_SITEhu",
        "Thử_SITEgv",
        "Thử_CRNhu",
        "Thử_BONEgv",
        "Chủ_SITEhu",
        "Phủ_SITEgv",
        "Thử_SITEhU",
        "Thử_SITEgV",
        "Thu\u031b\u0309_SITEhu",  # NFD decomposed Vietnamese syllable + uppercase-prefixed F06
    )
    for payload in bypasses:
        with pytest.raises(CrownBottomError) as cb_exc:
            evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults(crown_id=payload))
        assert payload not in str(cb_exc.value)

        tampered = copy.copy(valid_qc)
        object.__setattr__(tampered, "crown_id", payload)
        with pytest.raises(EmergenceMarginQCError) as ui_exc:
            emergence_and_margin_qc_summary(emergence_qc=tampered)
        assert payload not in str(ui_exc.value)

    clean_vi_labels = (
        "Thử_răng_46",
        "Chủ_hàm_dưới_46",
        "Hàm dưới: răng 46",
        "Thử_nghiệm_1",
        "Chủ_Răng_46",
    )
    for clean_id in clean_vi_labels:
        em = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults(crown_id=clean_id))
        assert em.crown_id == clean_id
        summary = emergence_and_margin_qc_summary(emergence_qc=em, margin_qc=ml)
        assert summary["crown_id"] == clean_id
        assert summary["phi_free"] is True
        json.dumps(summary, allow_nan=False, ensure_ascii=False)


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118R P1-1: Scalloped Solid Crowns, Tilted Solid Cylinder & C-Shaped Solid Crowns
# --------------------------------------------------------------------------------------------------
def _extrude_xz_polygon(
    xz_poly: Sequence[Tuple[float, float]], y_half: float = 2.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Extrude a simple 2D (x, z) polygon across y in [-y_half, +y_half] into a closed outward genus-0 solid."""
    n = len(xz_poly)
    verts = [[x, -y_half, z] for x, z in xz_poly] + [[x, y_half, z] for x, z in xz_poly]
    faces: List[List[int]] = []
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, n + i, n + j])
        faces.append([i, n + j, j])
    pts2 = np.asarray(xz_poly, dtype=np.float64)
    area = 0.5 * sum(
        float(pts2[i, 0] * pts2[(i + 1) % n, 1] - pts2[(i + 1) % n, 0] * pts2[i, 1]) for i in range(n)
    )
    idxs = list(range(n))
    if area < 0.0:
        idxs.reverse()
    tris: List[Tuple[int, int, int]] = []
    rem = idxs[:]
    while len(rem) > 3:
        for k in range(len(rem)):
            a, b, c = rem[k - 1], rem[k], rem[(k + 1) % len(rem)]
            pa, pb, pc = pts2[a], pts2[b], pts2[c]
            if (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) <= 1e-12:
                continue
            ear_ok = True
            for m in rem:
                if m in (a, b, c):
                    continue
                pm = pts2[m]
                c1 = (pb[0] - pa[0]) * (pm[1] - pa[1]) - (pb[1] - pa[1]) * (pm[0] - pa[0])
                c2 = (pc[0] - pb[0]) * (pm[1] - pb[1]) - (pc[1] - pb[1]) * (pm[0] - pb[0])
                c3 = (pa[0] - pc[0]) * (pm[1] - pc[1]) - (pa[1] - pc[1]) * (pm[0] - pc[0])
                if c1 >= -1e-12 and c2 >= -1e-12 and c3 >= -1e-12:
                    ear_ok = False
                    break
            if ear_ok:
                tris.append((a, b, c))
                rem.pop(k)
                break
    tris.append((rem[0], rem[1], rem[2]))
    for a, b, c in tris:
        faces.append([a, b, c])
        faces.append([n + a, n + c, n + b])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    vol6 = float(np.sum(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))))
    if vol6 < 0.0:
        f = f[:, [0, 2, 1]]
    return v, f


def _scalloped_prism_margin(
    x_lo: float, x_hi: float, y_half: float, z_lo: float, z_hi: float, n_per_side: int = 8
) -> np.ndarray:
    corners = [
        np.array([x_hi, -y_half, z_lo], dtype=np.float64),
        np.array([x_hi, y_half, z_lo], dtype=np.float64),
        np.array([x_lo, y_half, z_hi], dtype=np.float64),
        np.array([x_lo, -y_half, z_hi], dtype=np.float64),
    ]
    pts: List[np.ndarray] = []
    for k in range(4):
        pa, pb = corners[k], corners[(k + 1) % 4]
        for s in range(n_per_side):
            pts.append(pa + (float(s) / float(n_per_side)) * (pb - pa))
    return np.asarray(pts, dtype=np.float64)


def _c_shaped_solid_crown(
    z_rin_pairs: Sequence[Tuple[float, float]], *, r_out: float = 3.5, n_arc: int = 48
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a watertight C-shaped solid crown open across theta in (30 deg, 60 deg) with margin on bottom rim."""
    ths = np.linspace(math.radians(60.0), math.radians(390.0), n_arc)
    n_rings = len(z_rin_pairs)
    n_loop = 2 * n_arc
    verts: List[List[float]] = []
    for z, r_in in z_rin_pairs:
        for th in ths:
            verts.append([r_out * math.cos(float(th)), r_out * math.sin(float(th)), z])
        for th in reversed(ths):
            verts.append([r_in * math.cos(float(th)), r_in * math.sin(float(th)), z])
    faces: List[List[int]] = []
    for k in range(n_rings - 1):
        b0, b1 = k * n_loop, (k + 1) * n_loop
        for i in range(n_loop):
            j = (i + 1) % n_loop
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
    top_b = (n_rings - 1) * n_loop
    for i in range(n_arc - 1):
        o0, o1 = i, i + 1
        i0, i1 = n_loop - 1 - i, n_loop - 2 - i
        faces.append([o0, i1, o1])
        faces.append([o0, i0, i1])
        faces.append([top_b + o0, top_b + o1, top_b + i1])
        faces.append([top_b + o0, top_b + i1, top_b + i0])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return v, f, v[:n_loop].copy()


def _origin_and_se3(
    v: np.ndarray, f: np.ndarray, m: np.ndarray, **kw
) -> Tuple[EmergenceProfileQC, EmergenceProfileQC]:
    qc0 = evaluate_crown_emergence_profile_and_margin_fit(v, f, m, **kw)
    plat0 = np.asarray(kw["implant_platform_lps"], dtype=np.float64)
    axis0 = np.asarray(kw["occlusal_axis_lps"], dtype=np.float64)
    kw_se3 = dict(kw)
    kw_se3["implant_platform_lps"] = _RIGID_R @ plat0 + _RIGID_T
    kw_se3["occlusal_axis_lps"] = _RIGID_R @ axis0
    qc1 = evaluate_crown_emergence_profile_and_margin_fit(_pose(v), f, _pose(m), **kw_se3)
    return qc0, qc1


def _assert_origin_and_se3_match(
    v: np.ndarray, f: np.ndarray, m: np.ndarray, **kw
) -> EmergenceProfileQC:
    qc0, qc1 = _origin_and_se3(v, f, m, **kw)
    assert qc1.status == qc0.status
    assert qc1.passed is qc0.passed
    assert qc1.failure_reasons == qc0.failure_reasons
    assert qc1.n_emergence_samples == qc0.n_emergence_samples
    assert abs(qc1.max_emergence_angle_deg_measured - qc0.max_emergence_angle_deg_measured) < 1e-10
    assert abs(qc1.mean_emergence_angle_deg_measured - qc0.mean_emergence_angle_deg_measured) < 1e-10
    assert abs(qc1.max_margin_gap_mm_measured - qc0.max_margin_gap_mm_measured) < 1e-10
    assert abs(qc1.rms_margin_gap_mm_measured - qc0.rms_margin_gap_mm_measured) < 1e-10
    return qc0


def test_audit_v2118r_p1_1_scalloped_solid_tilted_cylinder_and_c_shaped_crowns():
    # (1) 60.0 deg scalloped solid crown (genus-0, NO bore, margin_encloses_axis=True, true gap=0.000 mm)
    z60 = 1.0 + 0.9 / math.tan(math.radians(60.0))
    v1, f1 = _extrude_xz_polygon(
        [(3.5, 0.5), (3.5, 4.5), (-0.3, 4.5), (-0.3, z60), (0.6, 1.0), (0.6, 0.5)], y_half=2.0
    )
    m1 = _scalloped_prism_margin(-0.3, 3.5, 2.0, 0.5, 1.6)
    qc1 = _assert_origin_and_se3_match(
        v1, f1, m1, **_em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.10)
    )
    assert qc1.status == "FAIL"
    assert qc1.failure_reasons == ("emergence_angle_exceeds_max",)
    assert qc1.max_emergence_angle_deg_measured == pytest.approx(60.0, abs=1e-6)
    assert qc1.max_margin_gap_mm_measured < 1e-6

    # (2) 28.0 deg scalloped solid crown (28 deg lower flare + 18 deg upper transition, threshold 20 deg / 0.10 mm)
    x28 = 1.0 - 0.8 * math.tan(math.radians(28.0))
    z18 = 1.8 + (x28 - (-0.2)) / math.tan(math.radians(18.0))
    v2, f2 = _extrude_xz_polygon(
        [(3.5, 0.5), (3.5, 5.2), (-0.2, 5.2), (-0.2, z18), (x28, 1.8), (1.0, 1.0), (1.0, 0.5)], y_half=2.0
    )
    m2 = _scalloped_prism_margin(-0.2, 3.5, 2.0, 0.5, 4.3)
    qc2 = _assert_origin_and_se3_match(
        v2, f2, m2, **_em_defaults(max_emergence_angle_deg=20.0, max_margin_gap_mm=0.10)
    )
    assert qc2.status == "FAIL"
    assert qc2.failure_reasons == ("emergence_angle_exceeds_max",)
    assert qc2.max_emergence_angle_deg_measured == pytest.approx(28.0, abs=1e-6)
    assert qc2.max_margin_gap_mm_measured < 1e-6

    # (3) 15 deg tilted solid cylinder (R=1.5, cx(z)=1.9-(z-0.5)*tan(15 deg), scalloped margin enclosing r=0):
    # 0 of 384 side-wall cameo faces deleted (n_emergence_samples == 555 across full zone_h=5.0, gap == 0.000 mm)
    n_th = 48
    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    zs = (0.5, 1.5, 2.5, 3.5, 4.5)
    t15 = math.tan(math.radians(15.0))
    verts3 = [
        [1.9 - (z - 0.5) * t15 + 1.5 * math.cos(float(th)), 1.5 * math.sin(float(th)), z]
        for z in zs
        for th in ths
    ]
    bc3 = len(verts3)
    verts3.append([1.9, 0.0, 0.5])
    tc3 = len(verts3)
    verts3.append([1.9 - 4.0 * t15, 0.0, 4.5])
    faces3: List[List[int]] = []
    for k in range(4):
        b0, b1 = k * n_th, (k + 1) * n_th
        for i in range(n_th):
            j = (i + 1) % n_th
            faces3.append([b0 + i, b0 + j, b1 + j])
            faces3.append([b0 + i, b1 + j, b1 + i])
    for i in range(n_th):
        j = (i + 1) % n_th
        faces3.append([bc3, j, i])
        faces3.append([tc3, 4 * n_th + i, 4 * n_th + j])
    v3 = np.asarray(verts3, dtype=np.float64)
    f3 = np.asarray(faces3, dtype=np.int64)
    m3 = np.asarray(
        [
            [
                1.9 - (2.7 * 0.5 * (1.0 - math.cos(float(th)))) * t15 + 1.5 * math.cos(float(th)),
                1.5 * math.sin(float(th)),
                0.5 + 2.7 * 0.5 * (1.0 - math.cos(float(th))),
            ]
            for th in ths
        ],
        dtype=np.float64,
    )
    qc3 = _assert_origin_and_se3_match(
        v3, f3, m3, **_em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.10, emergence_zone_height_mm=5.0)
    )
    assert qc3.status == "PASS"
    assert qc3.n_emergence_samples == 555  # 384/384 side cameo faces + 171 active vertices -> 0 deleted cameo faces
    assert qc3.max_margin_gap_mm_measured < 1e-12

    # (4) C-shaped closed solid crown open at theta in (30 deg, 60 deg) (margin_encloses_axis=False, NO bore)
    dth_half = 0.5 * math.radians(330.0) / 47.0
    vc28, fc28, mc28 = _c_shaped_solid_crown(
        [(0.5, 1.5), (1.0, 1.5), (2.0, 1.5 - math.tan(math.radians(28.0))), (4.5, 1.5 - math.tan(math.radians(28.0)))]
    )
    qcc28 = _assert_origin_and_se3_match(
        vc28, fc28, mc28, **_em_defaults(max_emergence_angle_deg=20.0, max_margin_gap_mm=5.0)
    )
    exp28 = math.degrees(math.atan(math.tan(math.radians(28.0)) * math.cos(dth_half)))
    assert qcc28.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qcc28.failure_reasons
    assert qcc28.max_emergence_angle_deg_measured == pytest.approx(exp28, abs=1e-6)

    vc60, fc60, mc60 = _c_shaped_solid_crown(
        [
            (0.5, 1.5),
            (1.0, 1.5),
            (1.5, 1.5 - 0.5 * math.tan(math.radians(60.0))),
            (4.5, 1.5 - 0.5 * math.tan(math.radians(60.0))),
        ]
    )
    qcc60 = _assert_origin_and_se3_match(
        vc60, fc60, mc60, **_em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=5.0)
    )
    exp60 = math.degrees(math.atan(math.tan(math.radians(60.0)) * math.cos(dth_half)))
    assert qcc60.status == "FAIL"
    assert "emergence_angle_exceeds_max" in qcc60.failure_reasons
    assert qcc60.max_emergence_angle_deg_measured == pytest.approx(exp60, abs=1e-6)

    vc0, fc0, mc0 = _c_shaped_solid_crown([(0.5, 1.5), (4.5, 1.5)])
    qcc0 = _assert_origin_and_se3_match(
        vc0, fc0, mc0, **_em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.20)
    )
    assert qcc0.status == "PASS"
    assert qcc0.failure_reasons == ()
    assert qcc0.max_margin_gap_mm_measured < 1e-6
    assert qcc0.rms_margin_gap_mm_measured < 1e-6


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118R P1-2: Knife-Edge / Feather-Edge Hollow Cup Monotonicity (80, 81, 82, 85, 88 deg)
# --------------------------------------------------------------------------------------------------
def _build_knife_edge_hollow_cup(
    theta_deg: float, *, dr_mm: float = 0.08, n_theta: int = 48
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    dz = dr_mm / math.tan(math.radians(theta_deg))
    r_out = 2.0 + dr_mm
    verts = [
        [r * math.cos(float(th)), r * math.sin(float(th)), z]
        for z, r in ((0.5, 2.0), (0.5 + dz, r_out), (4.5, r_out), (1.5, 1.8), (3.5, 1.6))
        for th in ths
    ]
    tc_out = len(verts)
    verts.append([0.0, 0.0, 4.5])
    tc_in = len(verts)
    verts.append([0.0, 0.0, 3.5])
    faces: List[List[int]] = []
    for b0, b1 in ((0, n_theta), (n_theta, 2 * n_theta)):
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
    for b0, b1 in ((0, 3 * n_theta), (3 * n_theta, 4 * n_theta)):
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([b0 + i, b1 + j, b0 + j])
            faces.append([b0 + i, b1 + i, b1 + j])
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([tc_out, 2 * n_theta + i, 2 * n_theta + j])
        faces.append([tc_in, 4 * n_theta + j, 4 * n_theta + i])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return v, f, v[:n_theta].copy()


def test_audit_v2118r_p1_2_knife_edge_hollow_cup_monotonicity_80_to_88_deg():
    measured_angles: List[float] = []
    for theta in (80.0, 81.0, 82.0, 85.0, 88.0):
        vk, fk, mk = _build_knife_edge_hollow_cup(theta, dr_mm=0.08, n_theta=48)
        qck = _assert_origin_and_se3_match(
            vk,
            fk,
            mk,
            **_em_defaults(
                max_emergence_angle_deg=35.0,
                max_margin_gap_mm=0.10,
                min_cervical_collar_height_mm=0.30,
                emergence_zone_height_mm=3.0,
            ),
        )
        assert qck.status == "FAIL"
        assert qck.passed is False
        assert qck.failure_reasons == ("emergence_angle_exceeds_max",)
        assert qck.max_margin_gap_mm_measured < 1e-6
        assert qck.rms_margin_gap_mm_measured < 1e-6
        dz = 0.08 / math.tan(math.radians(theta))
        expected_ang = (
            theta
            if dz >= 0.003
            else math.degrees(math.atan(math.tan(math.radians(theta)) * math.cos(math.pi / 48.0)))
        )
        assert qck.max_emergence_angle_deg_measured == pytest.approx(expected_ang, abs=1e-6)
        assert qck.max_emergence_angle_deg_measured == pytest.approx(theta, abs=5e-3)
        measured_angles.append(qck.max_emergence_angle_deg_measured)

    for idx in range(len(measured_angles) - 1):
        assert measured_angles[idx] < measured_angles[idx + 1]

    # Also verify dr = 1.0 mm wide shelf at 85.0 deg and 88.0 deg -> exact theta & 0.000 mm gap
    for theta_wide in (85.0, 88.0):
        vw, fw, mw = _build_knife_edge_hollow_cup(theta_wide, dr_mm=1.0, n_theta=48)
        qcw = _assert_origin_and_se3_match(vw, fw, mw, **_em_defaults())
        assert qcw.status == "FAIL"
        assert qcw.failure_reasons == ("emergence_angle_exceeds_max",)
        assert qcw.max_emergence_angle_deg_measured == pytest.approx(theta_wide, abs=1e-6)
        assert qcw.max_margin_gap_mm_measured < 1e-6


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118R P1-3: Combining-Mark, Digit-Glued & Non-Vietnamese [A-Z]h<u-diacritic> Bypasses
# --------------------------------------------------------------------------------------------------
def test_audit_v2118r_p1_3_combining_mark_digit_and_non_vi_onset_bypasses_blocked():
    v, f, margin = _cylinder()
    valid_qc = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults())
    ml = evaluate_margin_line_continuity_and_curvature(margin, **_ml_defaults())

    new_10_bypasses = (
        "SIT\u0301Ehú",
        "SIT\u0301Ehu\u0301",
        "SIT\u0301Ehü",
        "CRN\u0302Xhủ",
        "SITE\u0300\u0301Ehú",
        "BONE\u0301\u0302Ehú",
        "SITE1Ehú",
        "850Ehú",
        "SITE_Hhủ",
        "CRN_Hhú",
    )
    prior_8_nfc = (
        "Thử_SITEhu",
        "Thử_SITEgv",
        "Thử_CRNhu",
        "Thử_BONEgv",
        "Chủ_SITEhu",
        "Phủ_SITEgv",
        "Thử_SITEhU",
        "Thử_SITEgV",
    )
    prior_16_bypasses = prior_8_nfc + tuple(unicodedata.normalize("NFD", s) for s in prior_8_nfc)
    extra_adversarial = ("BONE_Xhú", "SITÉThú", "Thu\u031b\u0309_SIT\u0301Ehu", "Thử:850", "Thử(850)")

    for payload in new_10_bypasses + prior_16_bypasses + extra_adversarial:
        with pytest.raises(CrownBottomError) as cb_exc:
            evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults(crown_id=payload))
        assert payload not in str(cb_exc.value)

        tampered = copy.copy(valid_qc)
        object.__setattr__(tampered, "crown_id", payload)
        with pytest.raises(EmergenceMarginQCError) as ui_exc:
            emergence_and_margin_qc_summary(emergence_qc=tampered)
        assert payload not in str(ui_exc.value)

    clean_vi_6 = (
        "Thử_răng_46",
        "Chủ_hàm_dưới_46",
        "Hàm dưới: răng 46",
        "Thử_nghiệm_1",
        "Chủ_Răng_46",
        "Phủ_sứ_răng_21",
    )
    for base_label in clean_vi_6:
        for norm_form in ("NFC", "NFD"):
            clean_id = unicodedata.normalize(norm_form, base_label)
            em = evaluate_crown_emergence_profile_and_margin_fit(v, f, margin, **_em_defaults(crown_id=clean_id))
            assert em.crown_id == clean_id
            summary = emergence_and_margin_qc_summary(emergence_qc=em, margin_qc=ml)
            assert summary["crown_id"] == clean_id
            assert summary["phi_free"] is True
            encoded = json.dumps(summary, allow_nan=False, ensure_ascii=False)
            assert json.loads(encoded)["crown_id"] == clean_id


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118R2 P1-1: Staggered / Remeshed & Multi-Ring Scalloped Hollow Crowns + 80..89.5 Knife-Edge
# --------------------------------------------------------------------------------------------------
def _r_ellipse_r2(theta: float, a: float, b: float) -> float:
    return 1.0 / math.hypot(math.cos(theta) / a, math.sin(theta) / b)


def _build_staggered_scalloped_hollow(
    *,
    n_theta: int = 48,
    stagger: float = 0.5,
    mode: str = "watertight_cup",
    cone_deg: float = 0.0,
    a: float = 2.0,
    b: float = 4.0,
    amp: float = 0.5,
    wall_t: float = 0.4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ths_o = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ths_i = ths_o + stagger * (2.0 * math.pi / float(n_theta))
    s_vals = np.linspace(0.0, 1.0, 5)
    z_top = 4.0
    tan_c = math.tan(math.radians(cone_deg))
    verts: List[List[float]] = []
    for s in s_vals:
        for th in ths_o:
            zm = 0.5 + amp * math.cos(float(th)) ** 2
            z = zm + float(s) * (z_top - zm)
            r = _r_ellipse_r2(float(th), a, b) + (z - zm) * tan_c
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    in_base = len(verts)
    z_in_top = z_top - 0.8 if mode == "watertight_cup" else z_top
    for s in s_vals:
        for th in ths_i:
            zm = 0.5 + amp * math.cos(float(th)) ** 2
            z = zm + float(s) * (z_in_top - zm)
            r = max(0.3, _r_ellipse_r2(float(th), a, b) + (z - zm) * tan_c - wall_t)
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    faces: List[List[int]] = []
    for k in range(4):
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
        faces.append([i, in_base + i, j])
        faces.append([j, in_base + i, in_base + j])
    if mode == "watertight_intaglio":
        o_t, i_t = 4 * n_theta, in_base + 4 * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([o_t + i, o_t + j, i_t + i])
            faces.append([o_t + j, i_t + j, i_t + i])
    else:
        tc_o = len(verts)
        verts.append([0.0, 0.0, z_top])
        tc_i = len(verts)
        verts.append([0.0, 0.0, z_in_top])
        o_t, i_t = 4 * n_theta, in_base + 4 * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([tc_o, o_t + i, o_t + j])
            faces.append([tc_i, i_t + j, i_t + i])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return v, f, v[:n_theta].copy()


def _build_two_ring_scalloped_hollow(
    *, n_theta: int = 48, stagger_mid: float = 0.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    ths_m = ths + stagger_mid * (2.0 * math.pi / float(n_theta))
    z_top, z_in_top = 4.0, 3.2
    verts: List[List[float]] = []
    for r, is_top, th_arr in (
        (2.5, False, ths),
        (2.5, True, ths),
        (1.85, False, ths_m),
        (1.2, False, ths),
        (1.2, True, ths),
    ):
        for th in th_arr:
            z = (z_top if r > 2.0 else z_in_top) if is_top else (0.5 + 0.5 * math.cos(float(th)) ** 2)
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    tc_o = len(verts)
    verts.append([0.0, 0.0, z_top])
    tc_i = len(verts)
    verts.append([0.0, 0.0, z_in_top])
    faces: List[List[int]] = []
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([i, j, n_theta + j])
        faces.append([i, n_theta + j, n_theta + i])
        faces.append([3 * n_theta + i, 4 * n_theta + j, 3 * n_theta + j])
        faces.append([3 * n_theta + i, 4 * n_theta + i, 4 * n_theta + j])
        faces.append([i, 2 * n_theta + i, j])
        faces.append([j, 2 * n_theta + i, 2 * n_theta + j])
        faces.append([2 * n_theta + i, 3 * n_theta + j, 2 * n_theta + j])
        faces.append([2 * n_theta + i, 3 * n_theta + i, 3 * n_theta + j])
        faces.append([tc_o, n_theta + i, n_theta + j])
        faces.append([tc_i, 4 * n_theta + j, 4 * n_theta + i])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return v, f, v[:n_theta].copy()


def _build_scalloped_knife_edge_cup(
    theta_deg: float, *, dr_mm: float = 0.08, n_theta: int = 48, amp: float = 0.5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ths = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    dz = dr_mm / math.tan(math.radians(theta_deg))
    verts: List[List[float]] = []
    for z_off, r, fixed_top in (
        (0.0, 2.0, False),
        (dz, 2.0 + dr_mm, False),
        (4.5, 2.0 + dr_mm, True),
        (1.0, 1.8, False),
        (3.5, 1.6, True),
    ):
        for th in ths:
            z = z_off if fixed_top else (0.5 + amp * math.cos(float(th)) ** 2 + z_off)
            verts.append([r * math.cos(float(th)), r * math.sin(float(th)), z])
    tc_out = len(verts)
    verts.append([0.0, 0.0, 4.5])
    tc_in = len(verts)
    verts.append([0.0, 0.0, 3.5])
    faces: List[List[int]] = []
    for b0, b1 in ((0, n_theta), (n_theta, 2 * n_theta)):
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
    for b0, b1 in ((0, 3 * n_theta), (3 * n_theta, 4 * n_theta)):
        for i in range(n_theta):
            j = (i + 1) % n_theta
            faces.append([b0 + i, b1 + j, b0 + j])
            faces.append([b0 + i, b1 + i, b1 + j])
    for i in range(n_theta):
        j = (i + 1) % n_theta
        faces.append([tc_out, 2 * n_theta + i, 2 * n_theta + j])
        faces.append([tc_in, 4 * n_theta + j, 4 * n_theta + i])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return v, f, v[:n_theta].copy()


def test_audit_v2118r2_p1_1_staggered_multiring_scalloped_hollow_and_knife_edge_89_5():
    kw = _em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.20)

    # (1) & (2) Staggered V2-100 watertight_intaglio & watertight_cup (0 deg scalloped ellipse)
    for mode in ("watertight_intaglio", "watertight_cup"):
        v_s, f_s, m_s = _build_staggered_scalloped_hollow(n_theta=48, stagger=0.5, mode=mode)
        qc_s = _assert_origin_and_se3_match(v_s, f_s, m_s, **kw)
        assert qc_s.status == "PASS"
        assert qc_s.passed is True
        assert qc_s.failure_reasons == ()
        assert qc_s.max_emergence_angle_deg_measured < 1e-6
        assert qc_s.max_margin_gap_mm_measured < 1e-6

    # (3) Staggered clinical 20.0 deg conical scalloped watertight_cup
    v_c, f_c, m_c = _build_staggered_scalloped_hollow(
        n_theta=48, stagger=0.5, mode="watertight_cup", cone_deg=20.0, a=2.0, b=2.0
    )
    qc_c = _assert_origin_and_se3_match(v_c, f_c, m_c, **kw)
    assert qc_c.status == "PASS"
    assert qc_c.max_emergence_angle_deg_measured == pytest.approx(20.0, abs=1e-6)
    assert qc_c.max_margin_gap_mm_measured < 1e-6

    # (4) Tiny 0.1 mm physiological scallop (stagger=0.5, n=64) & stagger=0.25 (n=48, amp=0.5)
    for n_th, stag, amp_v in ((64, 0.5, 0.1), (48, 0.25, 0.5)):
        v_p, f_p, m_p = _build_staggered_scalloped_hollow(
            n_theta=n_th, stagger=stag, mode="watertight_cup", a=2.5, b=2.5, amp=amp_v, wall_t=1.3
        )
        qc_p = _assert_origin_and_se3_match(v_p, f_p, m_p, **kw)
        assert qc_p.status == "PASS"
        assert qc_p.max_emergence_angle_deg_measured < 1e-6
        assert qc_p.max_margin_gap_mm_measured < 1e-6

    # (5) 2-ring radially subdivided scalloped bottom annulus (aligned & staggered middle ring)
    for stag_mid in (0.0, 0.5):
        v_2r, f_2r, m_2r = _build_two_ring_scalloped_hollow(n_theta=48, stagger_mid=stag_mid)
        qc_2r = _assert_origin_and_se3_match(v_2r, f_2r, m_2r, **kw)
        assert qc_2r.status == "PASS"
        assert qc_2r.max_emergence_angle_deg_measured < 1e-6
        assert qc_2r.max_margin_gap_mm_measured < 1e-6

    # (6) Knife-edge monotonicity preserved all the way through 89.0 & 89.5 deg (dr=0.08 & dr=1.0 + scalloped)
    for dr_val in (0.08, 1.0):
        prev_ang = -1.0
        for th_k in (80.0, 81.0, 82.0, 85.0, 88.0, 89.0, 89.5):
            vk, fk, mk = _build_knife_edge_hollow_cup(th_k, dr_mm=dr_val, n_theta=48)
            qck = _assert_origin_and_se3_match(vk, fk, mk, **kw)
            assert qck.status == "FAIL"
            assert qck.failure_reasons == ("emergence_angle_exceeds_max",)
            assert qck.max_margin_gap_mm_measured < 1e-6
            assert qck.max_emergence_angle_deg_measured > prev_ang
            assert qck.max_emergence_angle_deg_measured == pytest.approx(th_k, abs=5e-3)
            prev_ang = qck.max_emergence_angle_deg_measured

    prev_ang = -1.0
    for th_sc in (80.0, 81.0, 82.0, 85.0, 88.0, 89.0, 89.5):
        vs, fs, ms = _build_scalloped_knife_edge_cup(th_sc, dr_mm=0.08, n_theta=48, amp=0.5)
        qcs = _assert_origin_and_se3_match(vs, fs, ms, **kw)
        assert qcs.status == "FAIL"
        assert qcs.failure_reasons == ("emergence_angle_exceeds_max",)
        assert qcs.max_margin_gap_mm_measured < 1e-6
        assert qcs.max_emergence_angle_deg_measured > prev_ang
        prev_ang = qcs.max_emergence_angle_deg_measured


def _refine_annulus(v, f, split):
    """Retain the original surface, shared edges, winding and both rim polylines."""
    verts = list(v)
    faces = []
    midpoints = {}

    def midpoint(i, j):
        edge = tuple(sorted((i, j)))
        if edge not in midpoints:
            midpoints[edge] = len(verts)
            verts.append((v[i] + v[j]) * 0.5)
        return midpoints[edge]

    assert f[778].tolist() == [5, 245, 6]
    for i, (a, b, c) in enumerate(f.tolist()):
        if not (i == 778 if split == "single" else 768 <= i < 864):
            faces.append([a, b, c])
        elif split == "midpoints":
            # Rotate the lone vertex on the opposite rim into position b.
            if i % 2:
                a, b, c = c, a, b
            p, q = midpoint(a, b), midpoint(b, c)
            faces.extend([[p, b, q], [a, p, q], [a, q, c]])
        else:
            k = len(verts)
            verts.append(v[[a, b, c]].mean(axis=0))
            faces.extend([[a, b, k], [b, c, k], [c, a, k]])
    assert len(faces) == len(f) + (2 if split == "single" else 192)
    return np.asarray(verts), np.asarray(faces)


@pytest.mark.parametrize("mode", ["watertight_cup", "watertight_intaglio"])
@pytest.mark.parametrize("stagger", [0.25, 0.5])
@pytest.mark.parametrize("angle", [0.0, 20.0])
def test_audit_v2118r3_coplanar_annulus_subdivision(mode, stagger, angle):
    v, f, m = _build_staggered_scalloped_hollow(
        stagger=stagger, mode=mode, cone_deg=angle, b=4.0 if angle == 0 else 2.0
    )
    kw = _em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.20)
    base = evaluate_crown_emergence_profile_and_margin_fit(v, f, m, **kw)
    assert base.status == "PASS"
    for split in ("single", "centroids", "midpoints"):
        vr, fr = _refine_annulus(v, f, split)
        qc = _assert_origin_and_se3_match(vr, fr, m, **kw)
        assert qc.status == "PASS", split
        assert qc.max_emergence_angle_deg_measured == pytest.approx(angle, abs=1e-6)
        assert qc.max_margin_gap_mm_measured < 1e-6
        assert qc.n_emergence_samples == base.n_emergence_samples
        assert abs(qc.mean_emergence_angle_deg_measured - base.mean_emergence_angle_deg_measured) < 1e-10


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118R2 P1-2: Bounded axis_bottom_fan Preserves Subdivided Overhangs Touching r = 0
# --------------------------------------------------------------------------------------------------
def _build_subdivided_axis_overhang_solid(theta_deg: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if theta_deg == 90.0:
        poly = [(3.5, 0.5), (3.5, 4.5), (-0.3, 4.5), (-0.3, 1.5), (0.6, 1.5), (0.6, 0.5)]
        z_mid = 1.5
        m_zhi = 2.0
    else:
        z_hi = 1.0 + 0.9 / math.tan(math.radians(theta_deg))
        poly = [(3.5, 0.5), (3.5, 4.5), (-0.3, 4.5), (-0.3, z_hi), (0.6, 1.0), (0.6, 0.5)]
        z_mid = 1.0 + (0.6 / 0.9) * (z_hi - 1.0)
        m_zhi = z_hi + 0.1
    y_half = 2.0
    n_p = len(poly)
    verts: List[List[float]] = [[x, -y_half, z] for x, z in poly] + [[x, y_half, z] for x, z in poly]
    vc = len(verts)
    verts.append([0.0, 0.0, z_mid])
    faces: List[List[int]] = []
    for i in range(n_p):
        j = (i + 1) % n_p
        if i == 3:
            a, b, c, d = 3, 4, n_p + 4, n_p + 3
            faces.extend([[a, b, vc], [b, c, vc], [c, d, vc], [d, a, vc]])
        else:
            faces.append([i, j, n_p + j])
            faces.append([i, n_p + j, n_p + i])
    vf = len(verts)
    verts.append([1.5, -y_half, 2.5])
    vb = len(verts)
    verts.append([1.5, y_half, 2.5])
    for i in range(n_p):
        j = (i + 1) % n_p
        faces.append([vf, j, i])
        faces.append([vb, n_p + i, n_p + j])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v[f[:, 0]], np.cross(v[f[:, 1]], v[f[:, 2]]))) / 6.0)
    if signed_vol < 0.0:
        f = f[:, [0, 2, 1]]
    m = _scalloped_prism_margin(-0.3, 3.5, y_half, 0.5, m_zhi)
    return v, f, m


def test_audit_v2118r2_p1_2_subdivided_axis_overhangs_never_flip_to_false_pass():
    for theta in (28.0, 35.0, 45.0, 60.0):
        v_o, f_o, m_o = _build_subdivided_axis_overhang_solid(theta)
        qc_o = _assert_origin_and_se3_match(
            v_o, f_o, m_o, **_em_defaults(max_emergence_angle_deg=20.0, max_margin_gap_mm=0.10)
        )
        assert qc_o.status == "FAIL"
        assert qc_o.passed is False
        assert qc_o.failure_reasons == ("emergence_angle_exceeds_max",)
        assert qc_o.max_emergence_angle_deg_measured == pytest.approx(theta, abs=1e-6)
        assert qc_o.max_margin_gap_mm_measured < 1e-6

    # 90.0 deg horizontal cantilever shelf subdivided at (0, 0, 1.50)
    v90, f90, m90 = _build_subdivided_axis_overhang_solid(90.0)
    qc90 = _assert_origin_and_se3_match(
        v90, f90, m90, **_em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.10)
    )
    assert qc90.status == "FAIL"
    assert qc90.failure_reasons == ("emergence_angle_exceeds_max",)
    assert qc90.max_emergence_angle_deg_measured == pytest.approx(90.0, abs=1e-6)
    # Horizontal shelf contributes 90 degrees times its fraction of the active area.
    assert abs(qc90.mean_emergence_angle_deg_measured - 5.121227115289461) < 1e-10
    assert qc90.max_margin_gap_mm_measured < 1e-6


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118R2 P2-1: Continuous 360-deg Slice Closes <15 deg Slot Blind Gaps & Cuts 2304-Face Time
# --------------------------------------------------------------------------------------------------
def _build_slotted_c_crown_with_circular_margin(
    *, slot_deg: float = 10.0, n_arc: int = 72
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ths = np.linspace(math.radians(42.0), math.radians(360.0 + 42.0 - slot_deg), n_arc)
    r_in_top = 1.5 - 0.5 * math.tan(math.radians(60.0))
    zr = ((0.5, 1.5), (1.0, 1.5), (1.5, r_in_top), (4.5, r_in_top))
    r_out = 3.5
    n_loop = 2 * n_arc
    verts: List[List[float]] = []
    for z, r_in in zr:
        for th in ths:
            verts.append([r_out * math.cos(float(th)), r_out * math.sin(float(th)), z])
        for th in reversed(ths):
            verts.append([r_in * math.cos(float(th)), r_in * math.sin(float(th)), z])
    faces: List[List[int]] = []
    for k in range(len(zr) - 1):
        b0, b1 = k * n_loop, (k + 1) * n_loop
        for i in range(n_loop):
            j = (i + 1) % n_loop
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
    top_b = (len(zr) - 1) * n_loop
    for i in range(n_arc - 1):
        o0, o1 = i, i + 1
        i0, i1 = n_loop - 1 - i, n_loop - 2 - i
        faces.append([o0, i1, o1])
        faces.append([o0, i0, i1])
        faces.append([top_b + o0, top_b + o1, top_b + i1])
        faces.append([top_b + o0, top_b + i1, top_b + i0])
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    return v, f, _circle(1.5, 0.5, n=48)


def test_audit_v2118r2_p2_1_narrow_slot_blind_gap_closed_and_2304_face_speed():
    # (1) 350 deg C-crown with 10 deg slot (and 2 deg, 0.5 deg slots) + circular margin enclosing r=0
    for slot_deg in (10.0, 2.0, 0.5):
        v_sl, f_sl, m_sl = _build_slotted_c_crown_with_circular_margin(slot_deg=slot_deg, n_arc=72)
        qc_sl = _assert_origin_and_se3_match(
            v_sl, f_sl, m_sl, **_em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=5.0)
        )
        assert qc_sl.status == "FAIL"
        assert "emergence_angle_exceeds_max" in qc_sl.failure_reasons
        assert qc_sl.max_emergence_angle_deg_measured > 59.0

    # (2) 2,304-face hollow cup (n_theta=96, 5 axial strips, 960 inner faces) must finish well under 3.0s
    v_2304, f_2304, m_2304 = _six_level_cup(96)
    assert int(f_2304.shape[0]) == 2304
    t0 = time.perf_counter()
    qc_2304 = _assert_origin_and_se3_match(
        v_2304, f_2304, m_2304, **_em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.20)
    )
    elapsed_both = time.perf_counter() - t0
    assert qc_2304.status == "PASS"
    assert qc_2304.max_emergence_angle_deg_measured < 1e-6
    assert qc_2304.max_margin_gap_mm_measured < 1e-6
    assert elapsed_both < 6.0  # < 3.0s per call (origin + SE(3) combined < 6.0s; was 28.63s per call!)


def _six_level_cup(n_th):
    ths = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    zs_o = np.linspace(0.5, 4.5, 6)
    zs_i = np.linspace(0.5, 3.5, 6)
    verts_b = [[2.0 * math.cos(float(t)), 2.0 * math.sin(float(t)), float(z)] for z in zs_o for t in ths]
    ib = len(verts_b)
    verts_b += [[1.5 * math.cos(float(t)), 1.5 * math.sin(float(t)), float(z)] for z in zs_i for t in ths]
    tco = len(verts_b)
    verts_b.append([0.0, 0.0, 4.5])
    tci = len(verts_b)
    verts_b.append([0.0, 0.0, 3.5])
    faces_b: List[List[int]] = []
    for k in range(5):
        b0, b1 = k * n_th, (k + 1) * n_th
        i0, i1 = ib + k * n_th, ib + (k + 1) * n_th
        for i in range(n_th):
            j = (i + 1) % n_th
            faces_b.append([b0 + i, b0 + j, b1 + j])
            faces_b.append([b0 + i, b1 + j, b1 + i])
            faces_b.append([i0 + i, i1 + j, i0 + j])
            faces_b.append([i0 + i, i1 + i, i1 + j])
    for i in range(n_th):
        j = (i + 1) % n_th
        faces_b.append([i, ib + j, j])
        faces_b.append([i, ib + i, ib + j])
        faces_b.append([tco, 5 * n_th + i, 5 * n_th + j])
        faces_b.append([tci, ib + 5 * n_th + j, ib + 5 * n_th + i])
    v = np.asarray(verts_b, dtype=np.float64)
    return v, np.asarray(faces_b, dtype=np.int64), v[:n_th].copy()


def test_audit_v2118r3_height_index_half_open_spans():
    levels = np.array([-1., 0., 0., 0.5, 1., 1., 2., 3.])
    lo, hi = np.triu_indices(len(levels))
    index = crown_bottom._EmHeightIndex(levels, levels[lo], levels[hi])
    for z in np.arange(-1.25, 3.5, 0.25):
        got = index.active(int(np.searchsorted(levels, z, side="right")))
        expected = np.flatnonzero((levels[lo] <= z) & (z < levels[hi]))
        np.testing.assert_array_equal(np.sort(got), expected)


@pytest.mark.parametrize("n", [20, 40, 80, 96])
def test_audit_v2118r3_irregular_ring_slice_work(monkeypatch, n):
    v, f, m = _six_level_cup(n)
    v[7*n:11*n, 2] += np.random.default_rng(118).uniform(-0.01, 0.01, 4*n)
    kw = _em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.20)
    slice_sizes, ray_sizes = [], []
    slice_plane = crown_bottom._em_slice_horizontal_plane_2d
    radial = crown_bottom._em_slice_check_radial_inner_face

    def count_slice(*args):
        slice_sizes.append(len(args[3]))
        return slice_plane(*args)

    def count_ray(*args):
        ray_sizes.append(len(args[5]))
        return radial(*args)

    monkeypatch.setattr(crown_bottom, "_em_slice_horizontal_plane_2d", count_slice)
    monkeypatch.setattr(crown_bottom, "_em_slice_check_radial_inner_face", count_ray)
    qc = _assert_origin_and_se3_match(v, f, m, **kw)
    assert qc.status == "PASS"
    assert qc.max_emergence_angle_deg_measured < 1e-6
    assert qc.max_margin_gap_mm_measured < 1e-6
    # At most four intersected triangles per azimuth and a bounded number
    # of distinct vertex-free intervals, despite 10*n different query heights.
    assert slice_sizes and max(slice_sizes) <= 4*n
    assert sum(slice_sizes) + sum(ray_sizes) <= 2 * 10 * 4*n
    if n == 20:
        monkeypatch.setattr(crown_bottom, "_em_simple_bore_slab", lambda *args: False)
        assert evaluate_crown_emergence_profile_and_margin_fit(v, f, m, **kw) == qc


# --------------------------------------------------------------------------------------------------
# AUDIT-V2118R4 P1-1: Coplanar Inner-Rim Edge Subdivision & Uniform 1-to-4 Midpoint Subdivision
# --------------------------------------------------------------------------------------------------
def _split_mesh_edge_collinear(
    v: np.ndarray, f: np.ndarray, u_id: int, w_id: int, alphas: Sequence[float] = (0.5,)
) -> Tuple[np.ndarray, np.ndarray]:
    """Subdivide manifold edge (u_id, w_id) across all incident triangles at strict collinear points."""
    verts = v.tolist()
    new_ids: List[int] = []
    for alpha in alphas:
        new_ids.append(len(verts))
        verts.append(((1.0 - float(alpha)) * v[u_id] + float(alpha) * v[w_id]).tolist())
    chain_fwd = [u_id] + new_ids + [w_id]
    chain_rev = list(reversed(chain_fwd))
    faces_out: List[List[int]] = []
    for row in f.tolist():
        if u_id in row and w_id in row:
            iu = row.index(u_id)
            iw = row.index(w_id)
            other = row[3 - iu - iw]
            chain = chain_fwd if (iu + 1) % 3 == iw else chain_rev
            for idx in range(len(chain) - 1):
                faces_out.append([chain[idx], chain[idx + 1], other])
        else:
            faces_out.append(row)
    return np.asarray(verts, dtype=np.float64), np.asarray(faces_out, dtype=np.int64)


def _uniform_1to4_midpoint_subdivide(v: np.ndarray, f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Uniform 1-to-4 coplanar midpoint subdivision of every triangle in the mesh."""
    verts = v.tolist()
    midpoints: Dict[Tuple[int, int], int] = {}

    def _mid(a: int, b: int) -> int:
        edge = (a, b) if a < b else (b, a)
        if edge not in midpoints:
            midpoints[edge] = len(verts)
            verts.append((0.5 * (v[a] + v[b])).tolist())
        return midpoints[edge]

    faces_out: List[List[int]] = []
    for a, b, c in f.tolist():
        ab, bc, ca = _mid(a, b), _mid(b, c), _mid(c, a)
        faces_out.extend([[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces_out, dtype=np.int64)


def _exact_u1to4_conical_cameo_max_deg(v: np.ndarray, *, n_theta: int = 48, zone_h: float = 3.0) -> float:
    """Analytical polyhedral emergence angle of 1-to-4 subdivided scalloped conical cameo wall."""
    best = 0.0
    for k in range(4):
        b0, b1 = k * n_theta, (k + 1) * n_theta
        for i in range(n_theta):
            j = (i + 1) % n_theta
            for pt in (v[b1 + i], 0.5 * (v[b0 + i] + v[b1 + j])):
                r_d = math.hypot(float(pt[0]), float(pt[1]))
                z_d = float(pt[2])
                d_x, d_y = float(pt[0]) / r_d, float(pt[1]) / r_d
                a_x, a_y = float(v[i, 0]), float(v[i, 1])
                e_x, e_y = float(v[j, 0] - v[i, 0]), float(v[j, 1] - v[i, 1])
                denom = d_x * e_y - d_y * e_x
                s_hit = min(1.0, max(0.0, (a_x * d_y - a_y * d_x) / denom))
                r_b = (a_x * e_y - a_y * e_x) / denom
                z_b = float(v[i, 2]) + s_hit * float(v[j, 2] - v[i, 2])
                if 1e-6 < z_d - z_b <= zone_h + 1e-9:
                    best = max(best, math.degrees(math.atan2(max(0.0, r_d - r_b), z_d - z_b)))
    return best


def test_audit_v2118r4_p1_1_collapse_collinear_rim_edges_unit():
    # Closed square with unequal monotone collinear subdivisions on 3 sides -> collapses to 4 true corners
    corners = np.array(
        [[0.0, 0.0, 0.5], [2.0, 0.0, 0.9], [2.0, 2.0, 0.5], [0.0, 2.0, 0.9]], dtype=np.float64
    )
    pts = [
        corners[0],
        0.9998 * corners[0] + 0.0002 * corners[1],
        0.63 * corners[0] + 0.37 * corners[1],
        0.17 * corners[0] + 0.83 * corners[1],
        corners[1],
        0.5 * (corners[1] + corners[2]),
        corners[2],
        corners[3],
        0.25 * corners[3] + 0.75 * corners[0],
    ]
    v_sq = np.asarray(pts, dtype=np.float64)
    n_sq = v_sq.shape[0]
    va = np.arange(n_sq, dtype=np.int64)
    vb = (va + 1) % n_sq
    ca, cb_idx = crown_bottom._em_collapse_collinear_rim_edges(v_sq, va, vb, 1e-9)
    assert ca.size == 4 and cb_idx.size == 4
    assert set(zip(ca.tolist(), cb_idx.tolist())) == {(0, 4), (4, 6), (6, 7), (7, 0)}

    # Backtracking fold along the first chord (t: 0 -> 0.0002 -> 0.63 -> 0.17 -> 1.0) must NOT collapse turnaround vertices
    v_fold = v_sq.copy()
    v_fold[2], v_fold[3] = v_sq[3].copy(), v_sq[2].copy()
    ca_f, cb_f = crown_bottom._em_collapse_collinear_rim_edges(v_fold, va, vb, 1e-9)
    assert ca_f.size == 6 and cb_f.size == 6

    # Finely sampled curved circle (n = 360, R = 2.0 mm) preserves all 360 curved chords
    v_circ = _circle(2.0, 0.5, n=360)
    va_c = np.arange(360, dtype=np.int64)
    vb_c = (va_c + 1) % 360
    ca_c, cb_c = crown_bottom._em_collapse_collinear_rim_edges(v_circ, va_c, vb_c, 1e-9)
    assert ca_c.size == 360 and cb_c.size == 360


def _split_face_at_centroid(v, f, index):
    a, b, c = f[index]
    k = len(v)
    children = [[a, b, k], [b, c, k], [c, a, k]]
    return np.vstack((v, v[f[index]].mean(axis=0))), np.vstack((f[:index], children, f[index + 1:]))


@pytest.mark.parametrize("mode", ["watertight_cup", "watertight_intaglio"])
@pytest.mark.parametrize("stagger", [0.25, 0.5])
@pytest.mark.parametrize("angle", [0.0, 20.0])
def test_audit_v2118r4_p1_1_inner_rim_bisection_and_uniform_1to4_subdivision(mode, stagger, angle):
    v, f, m = _build_staggered_scalloped_hollow(
        stagger=stagger, mode=mode, cone_deg=angle, b=4.0 if angle == 0.0 else 2.0
    )
    assert int(f.shape[0]) == 960
    kw = _em_defaults(max_emergence_angle_deg=35.0, max_margin_gap_mm=0.20)
    base = _assert_origin_and_se3_match(v, f, m, **kw)
    assert base.status == "PASS"

    # (1) Single inner-rim edge bisection (240, 241): 960 -> 962 faces at origin AND SE(3) 1000 mm
    vb, fb = _split_mesh_edge_collinear(v, f, 240, 241, alphas=(0.5,))
    assert int(fb.shape[0]) == 962
    qc_b = _assert_origin_and_se3_match(vb, fb, m, **kw)
    assert qc_b.status == "PASS"
    assert qc_b.passed is True
    assert qc_b.failure_reasons == ()
    assert qc_b.max_emergence_angle_deg_measured == pytest.approx(angle, abs=1e-6)
    assert qc_b.max_margin_gap_mm_measured < 1e-6
    assert qc_b.n_emergence_samples == base.n_emergence_samples
    assert abs(qc_b.mean_emergence_angle_deg_measured - base.mean_emergence_angle_deg_measured) < 1e-10

    # Two and three interior points, plus mixed centroid and edge refinement.
    vc, fc = _split_face_at_centroid(v, f, 769)
    for vv, ff, alphas in (
        (v, f, (0.25, 0.75)),
        (v, f, (2e-4, 0.37, 0.83)),
        (vc, fc, (2e-4, 0.26, 0.92)),
    ):
        vs, fs = _split_mesh_edge_collinear(vv, ff, 240, 241, alphas=alphas)
        perm = np.random.default_rng(118).permutation(fs.shape[0])
        qc_s = _assert_origin_and_se3_match(vs, fs[perm], m, **kw)
        assert qc_s.status == "PASS"
        assert qc_s.max_emergence_angle_deg_measured == pytest.approx(angle, abs=1e-6)
        assert qc_s.max_margin_gap_mm_measured < 1e-6
        assert qc_s.n_emergence_samples == base.n_emergence_samples

    # (2) Uniform 1-to-4 midpoint subdivision of all faces: 960 -> 3,840 faces at origin AND SE(3) 1000 mm
    vu, fu = _uniform_1to4_midpoint_subdivide(v, f)
    assert int(fu.shape[0]) == 3840
    qc_u = _assert_origin_and_se3_match(vu, fu, m, **kw)
    exp_u = 0.0 if angle == 0.0 else _exact_u1to4_conical_cameo_max_deg(v)
    assert qc_u.status == "PASS"
    assert qc_u.passed is True
    assert qc_u.failure_reasons == ()
    assert qc_u.max_emergence_angle_deg_measured == pytest.approx(exp_u, abs=1e-9)
    assert qc_u.max_emergence_angle_deg_measured == pytest.approx(angle, abs=0.1)
    assert qc_u.max_margin_gap_mm_measured < 1e-6


@pytest.mark.parametrize("mode", ["watertight_cup", "watertight_intaglio"])
@pytest.mark.parametrize(
    "edge, stagger, angle, extra, centroid",
    [
        (243, 0.25, 0.0, (), False),
        (265, 0.25, 0.0, (0.37, 0.83), False),
        (265, 0.25, 20.0, (0.37, 0.83), False),
        (243, 0.50, 20.0, (0.37, 0.83), False),
        (243, 0.25, 0.0, (0.26, 0.92), True),
    ],
)
def test_audit_v2118r5_near_endpoint_annulus_splits(mode, edge, stagger, angle, extra, centroid):
    v, f, m = _build_staggered_scalloped_hollow(
        mode=mode, stagger=stagger, cone_deg=angle, b=4.0 if angle == 0.0 else 2.0
    )
    if centroid:
        assert f[775].tolist() == [4, 243, 244]
        v, f = _split_face_at_centroid(v, f, 775)
    kw = _em_defaults(max_margin_gap_mm=0.20)
    for alpha in (2e-4, 1e-4, 1e-5, 1.0 - 2e-4, 1.0 - 1e-4, 1.0 - 1e-5):
        alphas = sorted((alpha,) + extra)
        vs, fs = _split_mesh_edge_collinear(v, f, edge, edge + 1, alphas)
        assert len(fs) == 960 + 2 * (len(alphas) + int(centroid))
        origin = evaluate_crown_emergence_profile_and_margin_fit(vs, fs, m, **kw)
        assert origin.status == "PASS", alpha
        assert abs(origin.max_emergence_angle_deg_measured - angle) < 1e-6
        assert origin.max_margin_gap_mm_measured < 1e-6
        for t in (_RIGID_T, 5.0 * _RIGID_T):
            moved = evaluate_crown_emergence_profile_and_margin_fit(
                vs @ _RIGID_R.T + t, fs, m @ _RIGID_R.T + t,
                **_em_defaults(implant_platform_lps=t, occlusal_axis_lps=_RIGID_R @ _Z_AXIS, max_margin_gap_mm=0.20)
            )
            assert moved.status == "PASS", (alpha, t)
            assert moved.n_emergence_samples == origin.n_emergence_samples
            assert abs(moved.max_emergence_angle_deg_measured - origin.max_emergence_angle_deg_measured) < 1e-6
            assert moved.max_margin_gap_mm_measured < 1e-6


@pytest.mark.parametrize("scalloped, dr", [(False, 0.08), (False, 1.0), (True, 0.08), (True, 1.0)])
def test_audit_v2118r5_knife_edges_strictly_increasing_each_pose_and_refinement(scalloped, dr):
    build = _build_scalloped_knife_edge_cup if scalloped else _build_knife_edge_hollow_cup
    kw = _em_defaults(max_margin_gap_mm=0.20)
    previous = np.zeros((3, 2))
    for theta in (80.0, 81.0, 82.0, 85.0, 88.0, 89.0, 89.5):
        v, f, m = build(theta, dr_mm=dr)
        meshes = ((v, f), _split_mesh_edge_collinear(v, f, 0, 1), _uniform_1to4_midpoint_subdivide(v, f))
        for i, (vr, fr) in enumerate(meshes):
            q0, q1 = _origin_and_se3(vr, fr, m, **kw)
            assert q0.n_emergence_samples == q1.n_emergence_samples
            if i == 1:
                assert abs(q0.mean_emergence_angle_deg_measured - q1.mean_emergence_angle_deg_measured) < 1e-10
                assert abs(q0.max_margin_gap_mm_measured - q1.max_margin_gap_mm_measured) < 1e-10
                assert abs(q0.rms_margin_gap_mm_measured - q1.rms_margin_gap_mm_measured) < 1e-10
            tol = 1e-10 if i == 1 else 5e-10
            assert abs(q0.max_emergence_angle_deg_measured - q1.max_emergence_angle_deg_measured) < tol
            for j, qc in enumerate((q0, q1)):
                assert qc.status == "FAIL" and qc.passed is False
                assert qc.failure_reasons == ("emergence_angle_exceeds_max",)
                assert qc.max_margin_gap_mm_measured < 1e-6
                measured = qc.max_emergence_angle_deg_measured
                assert measured > previous[i, j], (theta, i, j)
                previous[i, j] = measured
                if i == 1:
                    assert measured == pytest.approx(previous[0, j], abs=1e-9)
                if not scalloped:
                    assert measured == pytest.approx(theta, abs=5e-3)


def test_audit_v2118r5_c_slots_strictly_increasing_each_pose_and_refinement():
    kw = _em_defaults(max_margin_gap_mm=5.0)
    previous = np.zeros((3, 2))
    for slot, expected in ((0.5, 59.975766), (2.0, 59.975968), (10.0, 59.977031)):
        v, f, m = _build_slotted_c_crown_with_circular_margin(slot_deg=slot)
        meshes = ((v, f), _split_mesh_edge_collinear(v, f, 72, 73), _uniform_1to4_midpoint_subdivide(v, f))
        for i, (vr, fr) in enumerate(meshes):
            q0, q1 = _origin_and_se3(vr, fr, m, **kw)
            assert q0.n_emergence_samples == q1.n_emergence_samples
            assert abs(q0.max_emergence_angle_deg_measured - q1.max_emergence_angle_deg_measured) < 1e-10
            assert abs(q0.mean_emergence_angle_deg_measured - q1.mean_emergence_angle_deg_measured) < 1e-10
            assert abs(q0.max_margin_gap_mm_measured - q1.max_margin_gap_mm_measured) < 1e-10
            assert abs(q0.rms_margin_gap_mm_measured - q1.rms_margin_gap_mm_measured) < 1e-10
            for j, qc in enumerate((q0, q1)):
                assert qc.status == "FAIL" and qc.passed is False
                assert "emergence_angle_exceeds_max" in qc.failure_reasons
                assert qc.max_emergence_angle_deg_measured == pytest.approx(expected, abs=1e-6)
                assert qc.max_emergence_angle_deg_measured > previous[i, j]
                previous[i, j] = qc.max_emergence_angle_deg_measured
