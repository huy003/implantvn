"""Wave20-Geom P1 regressions: metal scatter cone (P1-1), locator tilt (P1-2), socket 45 deg
dehiscence (SE-1) and mesh_qc SE(3) weld (P1-4).

RESEARCH ONLY — synthetic analytic phantoms with closed-form oracles; not clinical validation.
Every old-bug scenario from the Opus 5.5 batch-4 / gultra3 batch-2 audits is replayed and must now
return the geometrically correct verdict, at identity and under SE(3) poses translated ~1000 mm.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SLICER_LIB_PARENT = _REPO_ROOT / "slicer" / "ImplantVN"
if str(_SLICER_LIB_PARENT) not in sys.path:
    sys.path.insert(0, str(_SLICER_LIB_PARENT))

from ivn.mesh_qc import check_mesh
from ivn.metal_artifact_qc import (
    ArtifactTargetCorridorSpec,
    CbctScanAxisSpec,
    MetalArtifactThresholds,
    MetalSourceSpec,
    evaluate_metal_artifact_qc,
)
from ivn.overdenture_locator_qc import (
    LocatorAttachmentSpec,
    OverdentureArchFrameSpec,
    OverdentureLocatorThresholds,
    evaluate_overdenture_locator_qc,
)
from ivn.socket_engagement_qc import (
    SocketEngagementThresholds,
    SocketImplantSpec,
    evaluate_immediate_socket_engagement_qc,
)


def _load_step(mod_name: str, attr: str):
    """Import a Slicer step helper; fall back to a standalone load when pydicom is absent."""
    try:
        mod = __import__(f"ImplantVNLib.logic.{mod_name}", fromlist=[attr])
    except ModuleNotFoundError as exc:
        if exc.name != "pydicom":
            raise
        import importlib.util as _ilu

        path = _SLICER_LIB_PARENT / "ImplantVNLib" / "logic" / f"{mod_name}.py"
        spec = _ilu.spec_from_file_location(f"{mod_name}_wave20_standalone", path)
        assert spec is not None and spec.loader is not None
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return getattr(mod, attr)


metal_artifact_diagnostics = _load_step("metal_artifact_step", "metal_artifact_diagnostics")
overdenture_locator_diagnostics = _load_step("overdenture_locator_step", "overdenture_locator_diagnostics")
immediate_socket_engagement_diagnostics = _load_step(
    "socket_engagement_step", "immediate_socket_engagement_diagnostics"
)

Vec3 = Tuple[float, float, float]
_T1000 = np.array([1000.0, -1000.0, 1000.0], dtype=np.float64)


def _random_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    assert abs(float(np.linalg.det(q)) - 1.0) < 1e-12
    return q


def _poses(n_random: int, base_seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    poses = [(np.eye(3), np.zeros(3)), (np.eye(3), _T1000.copy())]
    for k in range(n_random):
        rng = np.random.default_rng(base_seed + k)
        t = rng.normal(size=3)
        t = 1000.0 * t / np.linalg.norm(t)
        poses.append((_random_rotation(base_seed + 7919 + k), t))
    return poses


def _pt(rot: np.ndarray, t: np.ndarray, p) -> Vec3:
    return tuple(float(x) for x in (rot @ np.asarray(p, dtype=np.float64) + t))  # type: ignore[return-value]


def _vec(rot: np.ndarray, d) -> Vec3:
    return tuple(float(x) for x in (rot @ np.asarray(d, dtype=np.float64)))  # type: ignore[return-value]


# =============================================================================
# P1-1 metal_artifact_qc — Lipschitz-normalised Euclidean clearance to the flared scatter cone
# =============================================================================

_SRC_R = 1.0
_SRC_H = 1.0
_T_RAD = 2.0
_GAP = 0.97 * _T_RAD


def _metal_sphere_case(half_angle_deg: float) -> Tuple[Vec3, float]:
    """Sphere centre at Euclidean distance 0.97 * t from the flare surface, at rho = 11 mm.

    Flare surface ``z = h + k (rho - r)`` has outward unit normal ``(-k, 1) / L`` in the (rho, z)
    half-plane, so centre = foot + d * normal with ``rho_c = 11`` gives ``phi = d * L`` exactly and
    the true Euclidean clearance ``phi / L - t = d - t = -0.06 mm`` (sphere penetrates Z).
    """
    k = math.tan(math.radians(half_angle_deg))
    lip = math.sqrt(1.0 + k * k)
    rho_f = 11.0 + k * _GAP / lip
    z_c = _SRC_H + k * (rho_f - _SRC_R) + _GAP / lip
    phi = z_c - _SRC_H - k * (11.0 - _SRC_R)
    assert phi == pytest.approx(_GAP * lip, abs=1e-12)
    return (11.0, 0.0, z_c), phi


def _sphere_points_inside_zone(center: Vec3, k: float, n: int = 3200) -> int:
    """Independent oracle: Fibonacci samples of the sphere surface tested for membership in Z."""
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi_ang = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * idx
    pts = np.asarray(center)[None, :] + _T_RAD * np.stack(
        [np.cos(theta) * np.sin(phi_ang), np.sin(theta) * np.sin(phi_ang), np.cos(phi_ang)], axis=1
    )
    rho = np.hypot(pts[:, 0], pts[:, 1])
    limit = _SRC_H + k * np.maximum(0.0, rho - _SRC_R)
    return int(np.sum(np.abs(pts[:, 2]) <= limit))


@pytest.mark.parametrize("half_angle_deg", [10.0, 20.0, 30.0, 44.0])
def test_p1_1_metal_sphere_penetrating_flared_cone_fails_at_all_half_angles_and_se3(half_angle_deg: float) -> None:
    k = math.tan(math.radians(half_angle_deg))
    center, phi = _metal_sphere_case(half_angle_deg)
    # Independent oracle: the sphere really penetrates the flared scatter zone.
    assert _sphere_points_inside_zone(center, k) > 0
    # Legacy vertical offset (phi - t) reported a false positive clearance from ~13.9 deg upward.
    legacy_clearance = phi - _T_RAD
    if half_angle_deg >= 20.0:
        assert legacy_clearance > 0.0

    thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)
    for rot, t in _poses(3, 20_110 + int(half_angle_deg)):
        src = MetalSourceSpec("CROWN_W20", _pt(rot, t, (0.0, 0.0, 0.0)), _SRC_R, _SRC_H)
        axis = CbctScanAxisSpec(_pt(rot, t, (0.0, 0.0, 0.0)), _vec(rot, (0.0, 0.0, 1.0)), half_angle_deg)
        c_lps = _pt(rot, t, center)
        tgt = ArtifactTargetCorridorSpec("IMP_W20", "planned_implant", c_lps, c_lps, _T_RAD)
        qc = evaluate_metal_artifact_qc([src], scan_axis=axis, targets=[tgt], thresholds=thr, case_id="W20-MAR")
        assert qc.status == "FAIL" and qc.passed is False
        assert "PLANNED_IMPLANT_IN_SCATTER_SLAB" in qc.failure_reasons
        m = qc.per_target[0]
        assert m.min_scatter_slab_clearance_mm is not None
        # Exact Euclidean clearance in the flare region: d - t = -0.06 mm.
        assert m.min_scatter_slab_clearance_mm == pytest.approx(_GAP - _T_RAD, abs=1e-9)
        assert m.min_scatter_slab_clearance_mm < 0.0
        assert m.scatter_overlap_fraction > 0.0
        assert m.contaminated is True
        # Slicer step independently re-derives the same scatter geometry (core <-> step in sync).
        diag = metal_artifact_diagnostics([qc], case_tag="wave20_metal")
        assert diag["status"] == "FAIL"
        assert diag["min_scatter_slab_clearance_mm_overall"] == pytest.approx(_GAP - _T_RAD, abs=1e-9)


def test_p1_1_metal_sphere_clear_of_cone_still_passes_and_zero_angle_unchanged() -> None:
    # Sphere at Euclidean gap 1.03 * t (outside Z) must PASS with exact clearance +0.06 mm.
    half_angle = 30.0
    k = math.tan(math.radians(half_angle))
    lip = math.sqrt(1.0 + k * k)
    d = 1.03 * _T_RAD
    rho_f = 11.0 + k * d / lip
    center = (11.0, 0.0, _SRC_H + k * (rho_f - _SRC_R) + d / lip)
    assert _sphere_points_inside_zone(center, k) == 0
    thr = MetalArtifactThresholds(0.0, 0.0, 0.25, 0, 50.0)
    src = MetalSourceSpec("CROWN_W20", (0.0, 0.0, 0.0), _SRC_R, _SRC_H)
    axis = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), half_angle)
    tgt = ArtifactTargetCorridorSpec("IMP_W20", "planned_implant", center, center, _T_RAD)
    qc = evaluate_metal_artifact_qc([src], scan_axis=axis, targets=[tgt], thresholds=thr)
    assert qc.status == "PASS"
    assert qc.min_scatter_slab_clearance_mm == pytest.approx(d - _T_RAD, abs=1e-12)

    # Zero cone angle: L == 1, clearance is the legacy exact slab gap |zeta| - h - t.
    axis0 = CbctScanAxisSpec((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0)
    tgt0 = ArtifactTargetCorridorSpec("IMP_W20", "planned_implant", (11.0, 0.0, 4.5), (11.0, 0.0, 4.5), _T_RAD)
    qc0 = evaluate_metal_artifact_qc([src], scan_axis=axis0, targets=[tgt0], thresholds=thr)
    assert qc0.min_scatter_slab_clearance_mm == pytest.approx(4.5 - _SRC_H - _T_RAD, abs=1e-15)


# =============================================================================
# P1-2 overdenture_locator_qc — tilt-aware housing rim overhead & flange wall
# =============================================================================


def _ovd_case(theta_deg: float, rot: np.ndarray, t: np.ndarray):
    th = math.radians(theta_deg)
    frame = OverdentureArchFrameSpec(
        origin_lps=_pt(rot, t, (0.0, 0.0, 0.0)),
        anterior_dir_lps=_vec(rot, (0.0, -1.0, 0.0)),
        occlusal_normal_lps=_vec(rot, (0.0, 0.0, 1.0)),
        opposing_occlusal_plane_offset_mm=8.0,
        available_flange_half_width_mm=4.0,
    )
    atts = [
        LocatorAttachmentSpec(
            "LOC_33", _pt(rot, t, (11.0, -10.0, 0.0)), _vec(rot, (math.sin(th), 0.0, math.cos(th))),
            "left", 2.0, 3.0, 2.75,
        ),
        LocatorAttachmentSpec(
            "LOC_43", _pt(rot, t, (-11.0, -10.0, 0.0)), _vec(rot, (-math.sin(th), 0.0, math.cos(th))),
            "right", 2.0, 3.0, 2.75,
        ),
    ]
    thr = OverdentureLocatorThresholds(
        min_attachment_count=2,
        max_individual_divergence_deg=30.0,
        max_pairwise_divergence_deg=60.0,
        min_inter_attachment_span_mm=12.0,
        max_inter_attachment_span_mm=35.0,
        max_hinge_line_tilt_deg=10.0,
        max_platform_height_step_mm=2.0,
        min_acrylic_overhead_clearance_mm=2.5,
        min_housing_flange_wall_mm=1.0,
    )
    return atts, frame, thr


# theta -> (oracle overhead, oracle flange wall, expected failure reasons)
_OVD_ORACLE = {
    0.0: (3.0, 1.25, ()),
    10.0: (2.5984287463549016, 0.4235377908817761, ("HOUSING_FLANGE_WALL_TOO_THIN",)),
    20.0: (2.3609815019248686, -0.2942554237895916, ("INSUFFICIENT_HOUSING_VERTICAL_SPACE", "HOUSING_FLANGE_WALL_TOO_THIN")),
    25.0: (2.3062608450298274, -0.6054377230542851, ("INSUFFICIENT_HOUSING_VERTICAL_SPACE", "HOUSING_FLANGE_WALL_TOO_THIN")),
}


@pytest.mark.parametrize("theta_deg", [0.0, 10.0, 20.0, 25.0])
def test_p1_2_tilted_locator_housing_overhead_and_flange_wall_match_rim_oracle_se3(theta_deg: float) -> None:
    th = math.radians(theta_deg)
    exp_over, exp_wall, exp_reasons = _OVD_ORACLE[theta_deg]
    # Closed-form oracle: rim top = stack cos + r sin; worst horizontal reach = stack sin + r cos.
    assert exp_over == pytest.approx(8.0 - (5.0 * math.cos(th) + 2.75 * math.sin(th)), abs=1e-12)
    assert exp_wall == pytest.approx(4.0 - (5.0 * math.sin(th) + 2.75 * math.cos(th)), abs=1e-12)

    for rot, t in _poses(3, 20_120 + int(theta_deg)):
        atts, frame, thr = _ovd_case(theta_deg, rot, t)
        qc = evaluate_overdenture_locator_qc(atts, arch_frame=frame, thresholds=thr, case_id="W20-OVD")
        assert qc.min_acrylic_overhead_clearance_mm == pytest.approx(exp_over, abs=1e-9)
        assert qc.min_housing_flange_wall_mm == pytest.approx(exp_wall, abs=1e-9)
        assert qc.max_individual_divergence_deg == pytest.approx(theta_deg, abs=1e-9)
        assert qc.failure_reasons == exp_reasons
        assert qc.status == ("PASS" if not exp_reasons else "FAIL")
        for m in qc.per_attachment:
            assert m.total_stack_height_mm == pytest.approx(5.0, abs=1e-12)
        # Slicer step independent recompute accepts the tilt-aware geometry (core <-> step in sync).
        diag = overdenture_locator_diagnostics([qc], case_tag="wave20_ovd")
        assert diag["status"] == qc.status
        assert diag["summary"]["min_acrylic_overhead_clearance_mm"] == pytest.approx(exp_over, abs=1e-9)
        assert diag["summary"]["min_housing_flange_wall_mm"] == pytest.approx(exp_wall, abs=1e-9)


def test_p1_2_audit_20deg_case_overhead_fails_and_flange_wall_negative() -> None:
    atts, frame, thr = _ovd_case(20.0, np.eye(3), np.zeros(3))
    qc = evaluate_overdenture_locator_qc(atts, arch_frame=frame, thresholds=thr)
    # Legacy vertical stack reported overhead 3.0 / wall 1.25 -> PASS; the tilted housing actually
    # rises to 5.639 mm and pokes through the 4.0 mm flange half-width.
    assert qc.status == "FAIL"
    assert qc.min_acrylic_overhead_clearance_mm is not None and qc.min_acrylic_overhead_clearance_mm < 2.5
    assert qc.min_acrylic_overhead_clearance_mm == pytest.approx(2.361, abs=1e-3)
    assert qc.min_housing_flange_wall_mm is not None and qc.min_housing_flange_wall_mm < 0.0
    assert "INSUFFICIENT_HOUSING_VERTICAL_SPACE" in qc.failure_reasons
    assert "HOUSING_FLANGE_WALL_TOO_THIN" in qc.failure_reasons


# =============================================================================
# SE-1 socket_engagement_qc — full +-90 deg buccal-half plate sampling (45 deg dehiscence)
# =============================================================================


def _socket_phantom(dehiscence: bool):
    s = 0.25
    nx, ny, nz = 80, 80, 72
    x0, y0, z0 = -10.0, -10.0, -2.0
    origin = np.array([x0 + 0.5 * s, y0 + 0.5 * s, z0 + 0.5 * s], dtype=np.float64)
    spacing = np.array([s, s, s], dtype=np.float64)
    xs = origin[0] + np.arange(nx) * s
    ys = origin[1] + np.arange(ny) * s
    zs = origin[2] + np.arange(nz) * s
    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    bone = (xx >= -7.5) & (xx < 7.5) & (yy >= -6.0) & (yy < 5.0) & (zz >= 0.0) & (zz < 14.0)
    void = (xx >= -4.5) & (xx < 4.5) & (yy >= 0.5) & (yy < 3.0) & (zz >= 0.0) & (zz < 6.0)
    if dehiscence:
        # Full-thickness coronal buccal dehiscence: azimuth 36-54 deg from +buccal (+Y) toward +X.
        az = np.degrees(np.arctan2(xx, yy))
        wedge = (az >= 36.0) & (az <= 54.0) & (np.hypot(xx, yy) >= 2.0) & (zz < 6.0)
        bone = bone & ~wedge
    return bone, void, origin, spacing


_SOCKET_THR = SocketEngagementThresholds(
    min_apical_engagement_mm=4.0,
    min_circumferential_contact_deg=270.0,
    max_ungrafted_jumping_gap_mm=2.0,
    min_buccal_plate_mm=1.5,
    min_palatal_engagement_fraction=0.6,
)


def _eval_socket(bone, void, origin, spacing, rot: np.ndarray, t: np.ndarray, site_id: str):
    spec = SocketImplantSpec(
        site_id=site_id,
        platform_lps=_pt(rot, t, (0.0, 0.0, 0.0)),
        axis_lps=_vec(rot, (0.0, 0.0, 1.0)),
        buccal_dir_lps=_vec(rot, (0.0, 1.0, 0.0)),
        implant_diameter_mm=4.0,
        implant_length_mm=10.0,
    )
    return evaluate_immediate_socket_engagement_qc(
        bone, void, rot @ origin + t, spacing, rot.copy(), spec,
        thresholds=_SOCKET_THR, bone_geometry_certified=True,
    )


def test_se_1_intact_socket_passes_and_45deg_buccal_dehiscence_fails_identity_and_10_se3_poses() -> None:
    bone_ok, void, origin, spacing = _socket_phantom(dehiscence=False)
    bone_dh, _, _, _ = _socket_phantom(dehiscence=True)

    poses = [(np.eye(3), np.zeros(3))] + _poses(8, 20_130)  # identity + 10 SE(3) poses at ~1000 mm
    assert len(poses) == 11
    ref_ok = None
    for rot, t in poses:
        ok = _eval_socket(bone_ok, void, origin, spacing, rot, t, "IMP-W20-OK")
        assert ok.status == "PASS" and ok.failure_reasons == ()
        assert ok.min_buccal_plate_mm == pytest.approx(2.0, abs=1e-9)
        if ref_ok is None:
            ref_ok = ok
        assert ok.buccal_jumping_gap_mm == pytest.approx(ref_ok.buccal_jumping_gap_mm, abs=1e-9)
        assert ok.apical_engagement_mm == pytest.approx(ref_ok.apical_engagement_mm, abs=1e-9)

        dh = _eval_socket(bone_dh, void, origin, spacing, rot, t, "IMP-W20-DH")
        # Legacy +-30 deg arc never sampled 36-54 deg -> PASS with plate 2.0; the buccal half is now covered.
        assert dh.status == "FAIL" and dh.passed is False
        assert "BUCCAL_PLATE_THIN_OR_DEHISCENCE" in dh.failure_reasons
        assert dh.min_buccal_plate_mm == pytest.approx(0.0, abs=1e-12)
        # The +-30 deg jumping-gap definition is untouched by the wider plate arc.
        assert dh.buccal_jumping_gap_mm == pytest.approx(ok.buccal_jumping_gap_mm, abs=1e-9)
        assert dh.apical_engagement_mm == pytest.approx(ok.apical_engagement_mm, abs=1e-9)

        diag = immediate_socket_engagement_diagnostics([ok, dh], case_tag="wave20_socket")
        assert diag["overall_status"] == "FAIL" and diag["passed"] is False
        assert diag["n_passed"] == 1 and diag["n_failed"] == 1


# =============================================================================
# P1-4 mesh_qc — translation-invariant vertex weld (SE(3) verdict stability)
# =============================================================================


def _sliver_mesh() -> Tuple[np.ndarray, np.ndarray]:
    v = np.array([[0.0, 0.0, 0.0], [5e-7, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    f = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    return v, f


def test_p1_4_mesh_qc_sliver_edge_verdict_translation_and_se3_invariant() -> None:
    v, f = _sliver_mesh()
    ref = check_mesh(v, f)
    assert ref["degenerate_faces"] == 0 and ref["non_manifold_edges"] == 0 and ref["ok"] is True
    shifted = [np.array([1000.0, -1000.0, 1000.0]), np.array([1000.0, 1000.0, 1000.0]), np.array([-1000.0, 0.0, 0.0])]
    for t in shifted:
        rep = check_mesh(v + t, f)
        assert rep["degenerate_faces"] == ref["degenerate_faces"]
        assert rep["non_manifold_edges"] == ref["non_manifold_edges"]
        assert rep["ok"] is ref["ok"]
    for rot, t in _poses(6, 20_140):
        rep = check_mesh(v @ rot.T + t, f)
        assert rep["degenerate_faces"] == ref["degenerate_faces"]
        assert rep["non_manifold_edges"] == ref["non_manifold_edges"]
        assert rep["ok"] is ref["ok"]


def test_p1_4_mesh_qc_near_coincident_seam_weld_is_translation_invariant() -> None:
    # 3-sheet T-junction soup whose duplicated seam vertices sit 1.5e-8 mm apart (<= 1e-9 * extent):
    # the non-manifold seam must be detected identically at the origin and 1000 mm away.
    eps = 0.5e-9 * 30.0
    v = np.array(
        [
            [0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [10.0, 15.0, 0.0],
            [eps, 0.0, 0.0], [20.0 - eps, 0.0, 0.0], [10.0, -15.0, 0.0],
            [0.0, eps, 0.0], [20.0, -eps, 0.0], [10.0, 0.0, 15.0],
        ],
        dtype=np.float64,
    )
    f = np.array([[0, 1, 2], [4, 3, 5], [6, 7, 8]], dtype=np.int64)
    ref = check_mesh(v, f)
    assert ref["non_manifold_edges"] == 1 and ref["ok"] is False
    for rot, t in _poses(4, 20_150):
        rep = check_mesh(v @ rot.T + t, f)
        assert rep["non_manifold_edges"] == 1
        assert rep["degenerate_faces"] == ref["degenerate_faces"]
        assert rep["ok"] is False
