"""Comprehensive tests for ivn.bone_graft_reduction_sim (S3-DOD4 / DoD #4 & #6).

Covers:
- Python 3.9 AST cleanliness, zero Qt/VTK/network imports, zero bare except:pass.
- Exact analytic volume accuracy (< 2%) for cylinder, box, frustum, hemisphere,
  paraboloid, and clipped-sinus fixtures.
- Non-destructive mask immutability (read-only inputs, conservation identities).
- Strict SE(3) rigid-transform invariance (verified via ivn.frames.assert_rigid)
  plus tangential 1e8 mm plane-origin sliding invariance.
- Cross-check with ivn.bone_reduction_qc, ivn.sinus_lift, and ivn.graft_region conventions.
- Adversarial fail-closed input validation & zero-PHI/zero-F06 checks via ivn.phi_f06_guard.
"""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest

import ivn.bone_graft_reduction_sim as sim
from ivn.bone_graft_reduction_sim import (
    BoneGraftReductionError,
    DEFAULT_PROSTHETIC_SPACE_MM,
    estimate_sinus_graft_dome_volume,
    estimate_socket_jumping_gap_volume,
    simulate_bone_reduction_plane,
)
from ivn.bone_reduction_qc import (
    BoneReductionThresholds,
    ReductionSiteSpec,
    VitalStructurePolylineSpec,
    evaluate_bone_reduction_qc,
)
from ivn.frames import assert_rigid
from ivn.geom.dicom_io import Volume
from ivn.geom.geometry import planned_augmentation
from ivn.geom.grid import LabelMap
from ivn.phi_f06_guard import (
    has_dicom_numeric_tag,
    has_explicit_phi_text,
    validate_clean_identifier,
)
from ivn.sinus_lift import SinusLiftPlanSpec, simulate_sinus_lift


_REPO_ROOT = Path(__file__).resolve().parents[1]
_MODULE_PATH = _REPO_ROOT / "ivn" / "bone_graft_reduction_sim.py"


def _make_affine(
    spacing: Tuple[float, float, float] = (0.25, 0.25, 0.25),
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    aff = np.eye(4, dtype=np.float64)
    aff[0, 0] = spacing[0]
    aff[1, 1] = spacing[1]
    aff[2, 2] = spacing[2]
    aff[:3, 3] = origin
    return aff


def _make_se3(
    axis: Tuple[float, float, float] = (0.37, -0.51, 0.78),
    angle_deg: float = 43.0,
    translation: Tuple[float, float, float] = (1000.0, -750.0, 420.0),
) -> np.ndarray:
    """Rodrigues rotation + translation matrix verified via ivn.frames.assert_rigid."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / np.linalg.norm(k)
    th = math.radians(angle_deg)
    K = np.array(
        [
            [0.0, -k[2], k[1]],
            [k[2], 0.0, -k[0]],
            [-k[1], k[0], 0.0],
        ],
        dtype=np.float64,
    )
    R = np.eye(3) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = translation
    assert_rigid(T, name="test_se3")
    return T


def _transform_point(T: np.ndarray, p: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = T[:3, :3] @ np.asarray(p, dtype=np.float64) + T[:3, 3]
    return (float(out[0]), float(out[1]), float(out[2]))


def _transform_dir(T: np.ndarray, v: Tuple[float, float, float]) -> Tuple[float, float, float]:
    out = T[:3, :3] @ np.asarray(v, dtype=np.float64)
    return (float(out[0]), float(out[1]), float(out[2]))


def _grid_lps_coords(shape_kji: Tuple[int, int, int], aff: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    nk, nj, ni = shape_kji
    ks = np.arange(nk, dtype=np.float64)
    js = np.arange(nj, dtype=np.float64)
    is_ = np.arange(ni, dtype=np.float64)
    x = aff[0, 3] + is_[None, None, :] * aff[0, 0]
    y = aff[1, 3] + js[None, :, None] * aff[1, 1]
    z = aff[2, 3] + ks[:, None, None] * aff[2, 2]
    return x, y, z


def _closed_box_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Closed outward-oriented 2-manifold box mesh matching ivn.bone_reduction_qc."""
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
            [0, 2, 1], [0, 3, 2],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # top (+z)
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [1, 2, 6], [1, 6, 5],  # +x
            [3, 0, 4], [3, 4, 7],  # -x
        ],
        dtype=np.int64,
    )
    return verts, faces


def _collect_strings(obj) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            out.extend(_collect_strings(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_collect_strings(item))
    return out


# =============================================================================
# 1. Static hygiene, Py3.9 AST, imports & zero-PHI/F06
# =============================================================================


def test_py39_ast_clean_and_no_forbidden_imports_or_bare_except() -> None:
    src = _MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(_MODULE_PATH), feature_version=(3, 9))

    forbidden_tops = {
        "PyQt5", "PyQt6", "PySide2", "PySide6", "qt", "PythonQt",
        "vtk", "slicer", "socket", "urllib", "http", "requests", "ssl", "ftplib",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".", 1)[0] not in forbidden_tops
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".", 1)[0] not in forbidden_tops
        elif isinstance(node, ast.ExceptHandler):
            assert node.type is not None, "bare except is forbidden"
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                raise AssertionError("except: pass is forbidden")


def test_all_summary_payloads_zero_phi_and_json_serializable() -> None:
    aff = _make_affine((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    shape = (40, 24, 32)
    x, y, z = _grid_lps_coords(shape, aff)

    bone = (x >= 2.0) & (x <= 14.0) & (y >= 2.0) & (y <= 10.0) & (z >= 0.0) & (z <= 18.0)
    r_red = simulate_bone_reduction_plane(
        bone, aff, (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), hazard_points_lps=[(8.0, 6.0, 2.0)]
    )
    r_gap = estimate_socket_jumping_gap_volume(
        ((x - 8.0) ** 2 + (y - 6.0) ** 2 <= 4.5 ** 2) & (z >= 0.0) & (z <= 10.0),
        aff, (8.0, 6.0, 0.0), (0.0, 0.0, 1.0), 4.0, 3.2, 10.0,
    )
    r_sin = estimate_sinus_graft_dome_volume(
        np.ones(shape, dtype=bool), aff, (8.0, 6.0, 11.0), (0.0, 0.0, 1.0), 11.0, 6.0,
    )

    for res in (r_red, r_gap, r_sin):
        payload = res.to_summary_dict()
        roundtrip = json.loads(json.dumps(payload, allow_nan=False))
        assert roundtrip["draft_ai"] is True
        assert roundtrip["clinician_approval_required"] is True
        assert roundtrip["phi_free"] is True
        assert roundtrip["frame"] == "CBCT_LPS"
        for text in _collect_strings(payload):
            assert not has_explicit_phi_text(text), f"PHI detected in {text!r}"
            assert not has_dicom_numeric_tag(text), f"DICOM tag detected in {text!r}"
        for flag in res.flags:
            validate_clean_identifier(flag, field_name="flag")


# =============================================================================
# 2. Bone Reduction Plane Simulator
# =============================================================================


def test_bone_reduction_cylinder_analytic_volume_and_non_destructive() -> None:
    sp = 0.25
    aff = _make_affine((sp, sp, sp), (-8.0 + 0.5 * sp, -8.0 + 0.5 * sp, 0.5 * sp))
    shape = (80, 64, 64)  # z: 0..20, x,y: -8..8
    x, y, z = _grid_lps_coords(shape, aff)

    radius = 6.0
    height = 20.0
    cut_z = 12.0
    bone = (x * x + y * y <= radius * radius) & (z <= height)
    snapshot = bone.copy()
    bone.flags.writeable = False

    res = simulate_bone_reduction_plane(
        bone,
        aff,
        plane_origin_lps_mm=(0.0, 0.0, cut_z),
        plane_normal_occlusal_lps=(0.0, 0.0, 1.0),
        hazard_points_lps=[(0.0, 0.0, 2.0)],
    )

    # Non-destructive guarantee & exact voxel conservation.
    assert np.array_equal(bone, snapshot)
    assert res.reduced_bone_mask is not bone
    assert res.original_voxel_count == res.reduced_voxel_count + res.resected_voxel_count
    assert math.isclose(
        res.original_bone_volume_mm3,
        res.reduced_bone_volume_mm3 + res.resected_bone_volume_mm3,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    assert math.isclose(res.resected_bone_volume_cc, res.resected_bone_volume_mm3 / 1000.0, rel_tol=1e-12)

    analytic_resected = math.pi * radius * radius * (height - cut_z)
    rel_err = abs(res.resected_bone_volume_mm3 - analytic_resected) / analytic_resected
    assert rel_err < 0.02, f"resected vol err={rel_err:.4%}"

    assert res.target_prosthetic_space_mm == DEFAULT_PROSTHETIC_SPACE_MM
    assert math.isclose(res.min_height_to_hazard_mm or 0.0, cut_z - 2.0, abs_tol=1e-12)
    assert res.passed is True
    assert res.status == "PASS"
    assert res.frozen_cut_plane.origin_lps_mm[2] == pytest.approx(cut_z, abs=1e-12)
    assert res.frozen_cut_plane.normal_occlusal_lps == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
    assert res.frozen_cut_plane.normal_apical_lps == pytest.approx((0.0, 0.0, -1.0), abs=1e-12)
    assert res.plateau_width_profile is not None
    assert abs(res.plateau_width_profile.max_mm - 2.0 * radius) < 0.5


def test_bone_reduction_rectangular_ridge_width_and_qc_crosscheck() -> None:
    sp = 0.5
    # Voxel centers land at 0.25, 0.75, ... so [0, 40] x [0, 8] x [0, 20] is exact!
    aff = _make_affine((sp, sp, sp), (0.5 * sp, 0.5 * sp, 0.5 * sp))
    shape = (40, 16, 80)  # z=20, y=8, x=40 mm
    x, y, z = _grid_lps_coords(shape, aff)
    bone = (x >= 0.0) & (x <= 40.0) & (y >= 0.0) & (y <= 8.0) & (z >= 0.0) & (z <= 20.0)

    cut_z = 12.0
    ian_z = 2.0
    res = simulate_bone_reduction_plane(
        bone,
        aff,
        plane_origin_lps_mm=(20.0, 4.0, cut_z),
        plane_normal_occlusal_lps=(0.0, 0.0, 1.0),
        hazard_points_lps=[(10.0, 4.0, ian_z), (30.0, 4.0, ian_z)],
        buccolingual_dir_lps=(0.0, 1.0, 0.0),
        guide_plane_id="GUIDE-ARCH-1",
    )

    assert math.isclose(res.resected_bone_volume_mm3, 40.0 * 8.0 * 8.0, abs_tol=1e-6)
    assert res.plateau_width_profile is not None
    assert res.plateau_width_profile.method == "explicit_buccolingual_stations"
    assert res.plateau_width_profile.min_mm == pytest.approx(8.0, abs=1e-9)
    assert res.plateau_width_profile.median_mm == pytest.approx(8.0, abs=1e-9)
    assert res.plateau_width_profile.max_mm == pytest.approx(8.0, abs=1e-9)
    assert res.min_height_to_hazard_mm == pytest.approx(10.0, abs=1e-12)

    # Cross-check against ivn.bone_reduction_qc.evaluate_bone_reduction_qc on exact box mesh.
    verts, faces = _closed_box_mesh(0.0, 40.0, 0.0, 8.0, 0.0, 20.0)
    plane_spec = res.frozen_cut_plane.to_alveoloplasty_plane_spec()
    qc = evaluate_bone_reduction_qc(
        verts,
        faces,
        plane_spec=plane_spec,
        sites=[
            ReductionSiteSpec(
                site_id="SITE-1",
                platform_lps=(20.0, 4.0, cut_z),
                buccolingual_dir_lps=(0.0, 1.0, 0.0),
                planned_implant_diameter_mm=4.0,
                planned_implant_length_mm=8.0,
            )
        ],
        vital_structures=[
            VitalStructurePolylineSpec(
                structure_id="IAN-1",
                structure_kind="ian_canal",
                points_lps=((10.0, 4.0, ian_z), (30.0, 4.0, ian_z)),
                safety_radius_mm=0.0,
            )
        ],
        thresholds=BoneReductionThresholds(
            min_plateau_width_mm=6.0,
            min_buccolingual_wall_margin_mm=1.0,
            min_plateau_area_mm2=100.0,
            min_residual_bone_height_mm=8.0,
            min_vital_structure_clearance_mm=2.0,
            max_plane_occlusal_tilt_deg=5.0,
            max_bone_reduction_depth_mm=10.0,
        ),
        case_id="SIM-CROSS-1",
    )
    assert qc.passed is True
    assert qc.min_plateau_width_mm == pytest.approx(res.plateau_width_profile.min_mm, abs=1e-6)
    assert qc.max_bone_reduction_depth_mm == pytest.approx(20.0 - cut_z, abs=1e-6)
    assert abs(res.max_resection_depth_mm - (20.0 - cut_z - 0.5 * sp)) < 1e-9
    assert qc.min_vital_structure_clearance_mm == pytest.approx(2.0, abs=1e-6)  # 8mm implant ends at z=4, IAN at z=2


def test_bone_reduction_horseshoe_arch_edt_width_profile() -> None:
    sp = 0.5
    aff = _make_affine((sp, sp, sp), (-32.0, -4.0, 0.0))
    shape = (24, 72, 128)  # z: 0..12, y: -4..32, x: -32..32
    x, y, z = _grid_lps_coords(shape, aff)
    r = np.hypot(x, y)
    # Semicircular mandibular arch: centerline R=24 mm, uniform width 8 mm (R in [20, 28]), height 10 mm.
    bone = (y >= 0.0) & (r >= 20.0) & (r <= 28.0) & (z <= 10.0)

    res = simulate_bone_reduction_plane(
        bone,
        aff,
        plane_origin_lps_mm=(0.0, 24.0, 6.0),
        plane_normal_occlusal_lps=(0.0, 0.0, 1.0),
        hazard_points_lps=[(24.0, 10.0, -3.0)],
    )
    assert res.plateau_width_profile is not None
    assert res.plateau_width_profile.method == "arch_edt_medial_ridge"
    assert abs(res.plateau_width_profile.min_mm - 8.0) < 0.75
    assert abs(res.plateau_width_profile.median_mm - 8.0) < 0.75
    assert abs(res.plateau_width_profile.max_mm - 8.0) < 0.75

    # Verify SE(3) invariance on the curved horseshoe arch EDT path too.
    T = _make_se3(axis=(0.25, -0.65, 0.72), angle_deg=31.0, translation=(-600.0, 900.0, 250.0))
    res_t = simulate_bone_reduction_plane(
        bone,
        T @ aff,
        plane_origin_lps_mm=_transform_point(T, (0.0, 24.0, 6.0)),
        plane_normal_occlusal_lps=_transform_dir(T, (0.0, 0.0, 1.0)),
        hazard_points_lps=[_transform_point(T, (24.0, 10.0, -3.0))],
    )
    assert res_t.plateau_width_profile is not None
    assert res_t.plateau_width_profile.method == "arch_edt_medial_ridge"
    assert math.isclose(res_t.plateau_width_profile.median_mm, res.plateau_width_profile.median_mm, abs_tol=1e-9)
    assert math.isclose(res_t.resected_bone_volume_mm3, res.resected_bone_volume_mm3, rel_tol=1e-11)


@pytest.mark.parametrize(
    ("hazard_z", "expected_status", "expected_passed", "must_contain", "must_exclude"),
    [
        (4.0, "PASS", True, (), ("INSUFFICIENT_RESIDUAL_BONE", "HAZARD_BREACH")),       # 8.0 mm exact
        (4.01, "FAIL", False, ("INSUFFICIENT_RESIDUAL_BONE",), ("HAZARD_BREACH",)),     # 7.99 mm
        (10.0, "FAIL", False, ("INSUFFICIENT_RESIDUAL_BONE",), ("HAZARD_BREACH",)),     # 2.0 mm exact
        (10.5, "FAIL", False, ("INSUFFICIENT_RESIDUAL_BONE", "HAZARD_BREACH"), ()),     # 1.5 mm
        (13.0, "FAIL", False, ("INSUFFICIENT_RESIDUAL_BONE", "HAZARD_BREACH"), ()),     # -1.0 mm breach
    ],
)
def test_bone_reduction_hazard_thresholds_and_fail_closed(
    hazard_z: float,
    expected_status: str,
    expected_passed: bool,
    must_contain: Tuple[str, ...],
    must_exclude: Tuple[str, ...],
) -> None:
    aff = _make_affine((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    bone = np.ones((36, 16, 16), dtype=bool)
    res = simulate_bone_reduction_plane(
        bone, aff, (4.0, 4.0, 12.0), (0.0, 0.0, 1.0), hazard_points_lps=[(4.0, 4.0, hazard_z)]
    )
    assert res.status == expected_status
    assert res.passed is expected_passed
    for f in must_contain:
        assert f in res.flags
    for f in must_exclude:
        assert f not in res.flags


def test_bone_reduction_missing_hazard_all_cut_and_missed_plane() -> None:
    aff = _make_affine((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    bone = np.ones((20, 12, 12), dtype=bool)  # z in [0.25, 9.75]

    r_no_haz = simulate_bone_reduction_plane(bone, aff, (0.0, 0.0, 5.0), (0.0, 0.0, 1.0))
    assert r_no_haz.min_height_to_hazard_mm is None
    assert r_no_haz.status == "UNKNOWN"
    assert r_no_haz.passed is False
    assert "HAZARD_POINTS_NOT_PROVIDED" in r_no_haz.flags

    r_all_cut = simulate_bone_reduction_plane(
        bone, aff, (0.0, 0.0, -5.0), (0.0, 0.0, 1.0), hazard_points_lps=[(0.0, 0.0, -15.0)]
    )
    assert r_all_cut.reduced_voxel_count == 0
    assert r_all_cut.status == "FAIL"
    assert "NO_REDUCED_BONE_REMAINING" in r_all_cut.flags

    r_miss = simulate_bone_reduction_plane(
        bone, aff, (0.0, 0.0, 25.0), (0.0, 0.0, 1.0), hazard_points_lps=[(0.0, 0.0, 0.0)]
    )
    assert r_miss.resected_voxel_count == 0
    assert r_miss.status == "UNKNOWN"
    assert "NO_BONE_RESECTED" in r_miss.flags
    assert "NO_REDUCTION_PLANE_INTERSECTION" in r_miss.flags


# =============================================================================
# 3. Immediate-Implant Jumping-Gap Estimator
# =============================================================================


def test_socket_jumping_gap_cylinder_and_frustum_analytic() -> None:
    sp = 0.2
    aff = _make_affine((sp, sp, sp), (-5.0 + 0.5 * sp, -5.0 + 0.5 * sp, 0.5 * sp))
    shape = (50, 50, 50)  # z: 0..10 mm, x,y: -5..5 mm
    x, y, z = _grid_lps_coords(shape, aff)

    r_sock = 4.5
    length = 10.0
    socket = (x * x + y * y <= r_sock * r_sock) & (z <= length)
    socket_snap = socket.copy()
    socket.flags.writeable = False

    # Case A: cylinder implant d=4.0 -> gap=2.5 mm >= 2.0 mm -> GRAFT_RECOMMENDED
    res_cyl = estimate_socket_jumping_gap_volume(
        socket,
        aff,
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        diameter_mm=4.0,
        apex_diameter_mm=4.0,
        length_mm=length,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert np.array_equal(socket, socket_snap)
    assert res_cyl.jumping_gap_mask is not socket
    assert res_cyl.socket_voxel_count == res_cyl.implant_overlap_voxel_count + res_cyl.jumping_gap_voxel_count
    v_sock_an = math.pi * r_sock * r_sock * length
    v_imp_an = math.pi * 2.0 * 2.0 * length
    v_gap_an = v_sock_an - v_imp_an
    assert abs(res_cyl.jumping_gap_volume_mm3 - v_gap_an) / v_gap_an < 0.02
    assert res_cyl.buccal_gap_1mm_mm == pytest.approx(2.5, abs=0.25)
    assert res_cyl.buccal_gap_3mm_mm == pytest.approx(2.5, abs=0.25)
    assert res_cyl.graft_recommendation == "GRAFT_RECOMMENDED"
    assert "GRAFT_RECOMMENDED" in res_cyl.flags
    assert "GRAFT_RECOMMENDED" in res_cyl.recommendation_vi

    # Case B: tapered frustum d_top=4.2, d_apex=3.0, L=10.0
    res_fr = estimate_socket_jumping_gap_volume(
        socket,
        aff,
        platform_lps=(0.0, 0.0, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        diameter_mm=4.2,
        apex_diameter_mm=3.0,
        length_mm=length,
        buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    r_top, r_apex = 2.1, 1.5
    v_fr_an = (math.pi * length / 3.0) * (r_top ** 2 + r_top * r_apex + r_apex ** 2)
    v_gap_fr = v_sock_an - v_fr_an
    assert math.isclose(res_fr.implant_analytic_volume_mm3, v_fr_an, rel_tol=1e-12)
    assert abs(res_fr.jumping_gap_volume_mm3 - v_gap_fr) / v_gap_fr < 0.02
    assert abs((res_fr.buccal_gap_1mm_mm or 0.0) - (r_sock - 2.04)) < 0.25
    assert abs((res_fr.buccal_gap_3mm_mm or 0.0) - (r_sock - 1.92)) < 0.25
    assert (res_fr.buccal_gap_3mm_mm or 0.0) > (res_fr.buccal_gap_1mm_mm or 0.0)


def test_socket_asymmetric_auto_buccal_and_below_threshold_and_shallow() -> None:
    sp = 0.25
    aff = _make_affine((sp, sp, sp), (-5.0 + 0.5 * sp, -5.0 + 0.5 * sp, 0.5 * sp))
    shape = (40, 40, 40)  # z: 0..10 mm
    x, y, z = _grid_lps_coords(shape, aff)

    # Asymmetric socket: center (0, 0), r=4.0; implant shifted palatally (+Y = 0.8 mm)
    # -> buccal (-Y) gap = 4.0 + 0.8 - 2.0 = 2.8 mm >= 2.0 mm!
    socket = (x * x + y * y <= 4.0 ** 2) & (z <= 10.0)
    res_asym = estimate_socket_jumping_gap_volume(
        socket,
        aff,
        platform_lps=(0.0, 0.8, 0.0),
        axis_lps=(0.0, 0.0, 1.0),
        diameter_mm=4.0,
        apex_diameter_mm=4.0,
        length_mm=10.0,
    )
    assert res_asym.buccal_dir_source == "inferred_max_gap_centroid"
    assert res_asym.buccal_dir_lps[1] == pytest.approx(-1.0, abs=1e-6)
    assert res_asym.buccal_gap_1mm_mm == pytest.approx(2.8, abs=0.25)
    assert res_asym.graft_recommendation == "GRAFT_RECOMMENDED"

    # Narrow socket: r=3.5, d=4.0 -> gap = 1.5 mm < 2.0 mm -> BELOW_GRAFT_THRESHOLD
    narrow = (x * x + y * y <= 3.5 ** 2) & (z <= 10.0)
    res_narrow = estimate_socket_jumping_gap_volume(
        narrow, aff, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 4.0, 10.0, buccal_dir_lps=(0.0, -1.0, 0.0)
    )
    assert res_narrow.buccal_gap_1mm_mm == pytest.approx(1.5, abs=0.25)
    assert res_narrow.graft_recommendation == "BELOW_GRAFT_THRESHOLD"
    assert "GRAFT_RECOMMENDED" not in res_narrow.flags

    # Shallow socket: z <= 2.0 mm -> 3 mm subcrestal slice empty -> None (fail closed)
    shallow = (x * x + y * y <= 4.0 ** 2) & (z <= 2.0)
    res_shallow = estimate_socket_jumping_gap_volume(
        shallow, aff, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 4.0, 10.0, buccal_dir_lps=(0.0, -1.0, 0.0)
    )
    assert res_shallow.buccal_gap_1mm_mm is not None
    assert res_shallow.buccal_gap_3mm_mm is None


# =============================================================================
# 4. Sinus-Lift Graft Dome Estimator & sinus_lift / graft_region cross-check
# =============================================================================


def test_sinus_graft_dome_hemisphere_vials_clipping_and_perf_risk() -> None:
    sp = 0.25
    aff = _make_affine((sp, sp, sp), (-12.0 + 0.5 * sp, -12.0 + 0.5 * sp, 0.5 * sp))
    shape = (64, 96, 96)  # z: 0..16, x,y: -12..12
    x, y, z = _grid_lps_coords(shape, aff)

    sinus_full = np.ones(shape, dtype=bool)
    sinus_snap = sinus_full.copy()
    sinus_full.flags.writeable = False

    # Hemisphere R=5, H=5 -> V = 2/3 pi 125 = 261.799 mm3 = 0.262 cc -> vial 0.5 cc
    res5 = estimate_sinus_graft_dome_volume(
        sinus_full, aff, apex_lps=(0.0, 0.0, 5.0), axis_lps=(0.0, 0.0, 1.0),
        elevation_height_mm=5.0, tenting_radius_mm=5.0,
    )
    assert np.array_equal(sinus_full, sinus_snap)
    assert res5.graft_mask.shape == shape
    v5 = (2.0 / 3.0) * math.pi * (5.0 ** 3)
    assert abs(res5.graft_volume_mm3 - v5) / v5 < 0.02
    assert res5.suggested_vial_cc == 0.5
    assert res5.suggested_vial_combo_cc == (0.5,)
    assert res5.perforation_risk is False
    assert res5.dome_clipped_by_cavity is False

    # Small hemisphere R=4, H=4 -> 0.134 cc -> vial 0.25 cc
    res4 = estimate_sinus_graft_dome_volume(
        sinus_full, aff, (0.0, 0.0, 4.0), (0.0, 0.0, 1.0), 4.0, 4.0,
    )
    assert res4.suggested_vial_cc == 0.25
    assert res4.perforation_risk is False

    # Exact 10.0 mm boundary -> NOT flagged perforation risk (> 10.0 mm strictly)
    res10 = estimate_sinus_graft_dome_volume(
        sinus_full, aff, (0.0, 0.0, 10.0), (0.0, 0.0, 1.0), 10.0, 6.0,
    )
    assert res10.perforation_risk is False
    assert "MEMBRANE_PERFORATION_RISK" not in res10.flags
    assert res10.suggested_vial_cc == 1.0  # 2/3 pi 360 = 0.754 cc

    # 11.0 mm elevation -> flagged MEMBRANE_PERFORATION_RISK!
    res11 = estimate_sinus_graft_dome_volume(
        sinus_full, aff, (0.0, 0.0, 11.0), (0.0, 0.0, 1.0), 11.0, 8.0,
    )
    assert res11.perforation_risk is True
    assert "MEMBRANE_PERFORATION_RISK" in res11.flags
    assert res11.suggested_vial_cc == 2.0  # 2/3 pi 64*11 = 1.474 cc

    # > 2.0 cc -> multi-vial combo, suggested_vial_cc is None
    res_big = estimate_sinus_graft_dome_volume(
        sinus_full, aff, (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), 12.0, 10.0,
    )
    assert res_big.graft_volume_cc > 2.0
    assert res_big.suggested_vial_cc is None
    assert res_big.suggested_vial_combo_cc == (2.0, 1.0)
    assert "EXCEEDS_SINGLE_STANDARD_VIAL" in res_big.flags
    assert "MEMBRANE_PERFORATION_RISK" in res_big.flags

    # Clipped real sinus cavity (x >= 0 half-space) -> ~50% hemisphere volume
    sinus_half = np.broadcast_to(x >= 0.0, shape).copy()
    res_clip = estimate_sinus_graft_dome_volume(
        sinus_half, aff, (0.0, 0.0, 5.0), (0.0, 0.0, 1.0), 5.0, 5.0,
    )
    assert res_clip.dome_clipped_by_cavity is True
    assert "DOME_CLIPPED_BY_SINUS_WALL" in res_clip.flags
    assert abs(res_clip.graft_volume_mm3 - 0.5 * v5) / (0.5 * v5) < 0.02

    # Completely missed sinus cavity -> 0 volume, no vial suggested (fail closed)
    res_miss = estimate_sinus_graft_dome_volume(
        sinus_half, aff, (-9.0, 0.0, 5.0), (0.0, 0.0, 1.0), 5.0, 3.0,
    )
    assert res_miss.graft_voxel_count == 0
    assert res_miss.suggested_vial_cc is None
    assert res_miss.suggested_vial_combo_cc == ()
    assert res_miss.status == "NO_SINUS_CAVITY_INTERSECTION"
    assert "NO_SINUS_CAVITY_INTERSECTION" in res_miss.flags


def test_sinus_dome_crosscheck_with_sinus_lift_and_graft_region_planned_augmentation() -> None:
    sp = 0.5
    aff = _make_affine((sp, sp, sp), (-10.0, -10.0, 0.0))
    shape = (48, 40, 40)  # z: 0..23.5 mm
    vol = Volume(np.zeros(shape, dtype=np.float32), aff, (sp, sp, sp), "SYN-SINUS-1")
    _, _, z = _grid_lps_coords(shape, aff)
    x, y, _ = _grid_lps_coords(shape, aff)

    # Flat alveolar bone floor z in [2, 6]; closed sinus cavity z in [6.5, 20] inside x,y in [-8, 8]
    bone_arr = np.broadcast_to((z >= 2.0) & (z <= 6.0), shape).copy()
    sinus_arr = np.broadcast_to((z >= 6.5) & (z <= 20.0) & (np.abs(x) <= 8.0) & (np.abs(y) <= 8.0), shape).copy()
    bone_lm = LabelMap(bone_arr, aff)
    sinus_lm = LabelMap(sinus_arr, aff)

    # Run canonical ivn.sinus_lift paraboloid dome (H=5.0, R=4.0)
    sl_res = simulate_sinus_lift(
        bone_lm,
        sinus_lm,
        vol,
        SinusLiftPlanSpec(
            site_lps=(0.0, 0.0, 4.0),
            axis_lps=(0.0, 0.0, 1.0),
            elevation_height_mm=5.0,
            lift_radius_mm=4.0,
            approach="crestal",
            shape="dome",
        ),
        error_budget_mm=0.5,
        supersample=3,
    )
    floor_z = 6.25  # midpoint between bone top (6.0) and air bottom (6.5)
    dome_res = estimate_sinus_graft_dome_volume(
        sinus_arr,
        aff,
        apex_lps=(0.0, 0.0, floor_z + 5.0),
        axis_lps=(0.0, 0.0, 1.0),
        elevation_height_mm=5.0,
        tenting_radius_mm=4.0,
        dome_profile="paraboloid",
    )
    analytic_parab = 0.5 * math.pi * (4.0 ** 2) * 5.0
    assert abs(sl_res.planned_volume_mm3 - analytic_parab) / analytic_parab < 0.05
    assert abs(dome_res.graft_volume_mm3 - analytic_parab) / analytic_parab < 0.05

    # Cross-check planned_augmentation from ivn.geom.geometry (delegated by ivn.graft_region)
    target_occ = (dome_res.graft_mask.to_dense() | bone_arr).astype(np.float32)
    _, aug_info = planned_augmentation(target_occ, bone_lm, vol, target_affine=aff)
    assert math.isclose(aug_info["planned_volume_mm3"], dome_res.graft_volume_mm3, rel_tol=1e-6)


# =============================================================================
# 5. Strict SE(3) Invariance & Tangential Sliding Invariance
# =============================================================================


def test_se3_invariance_across_all_three_functions() -> None:
    T = _make_se3(axis=(-0.41, 0.63, 0.66), angle_deg=57.0, translation=(1000.0, -820.0, 610.0))
    sp = 0.5
    aff = _make_affine((sp, sp, sp), (-6.0 + 0.5 * sp, -6.0 + 0.5 * sp, 0.5 * sp))
    aff_t = T @ aff
    shape = (40, 24, 24)
    x, y, z = _grid_lps_coords(shape, aff)

    # 1) Bone reduction + tangential 1e8 mm origin slide
    bone = (np.abs(x) <= 5.0) & (np.abs(y) <= 4.0) & (z <= 18.0)
    origin = (0.0, 0.0, 11.0)
    normal = (0.0, 0.0, 1.0)
    bl = (0.0, 1.0, 0.0)
    haz = [(0.0, 0.0, 2.0), (2.0, -1.0, 2.5)]
    haz_t = [_transform_point(T, p) for p in haz]

    r0 = simulate_bone_reduction_plane(bone, aff, origin, normal, hazard_points_lps=haz, buccolingual_dir_lps=bl)
    rt = simulate_bone_reduction_plane(
        bone, aff_t, _transform_point(T, origin), _transform_dir(T, normal),
        hazard_points_lps=haz_t, buccolingual_dir_lps=_transform_dir(T, bl),
    )
    r_slide = simulate_bone_reduction_plane(
        bone, aff, (1e8, -5e7, 11.0), normal, hazard_points_lps=haz, buccolingual_dir_lps=bl
    )
    assert rt.resected_voxel_count == r0.resected_voxel_count
    assert math.isclose(rt.resected_bone_volume_mm3, r0.resected_bone_volume_mm3, rel_tol=1e-11, abs_tol=1e-11)
    assert math.isclose(rt.min_height_to_hazard_mm or 0.0, r0.min_height_to_hazard_mm or 0.0, abs_tol=1e-11)
    assert math.isclose(
        rt.min_euclidean_hazard_distance_mm or 0.0, r0.min_euclidean_hazard_distance_mm or 0.0, abs_tol=1e-11
    )
    assert r0.plateau_width_profile is not None and rt.plateau_width_profile is not None
    assert math.isclose(rt.plateau_width_profile.min_mm, r0.plateau_width_profile.min_mm, abs_tol=1e-11)
    assert math.isclose(rt.plateau_width_profile.median_mm, r0.plateau_width_profile.median_mm, abs_tol=1e-11)
    assert math.isclose(rt.plateau_width_profile.max_mm, r0.plateau_width_profile.max_mm, abs_tol=1e-11)
    assert r_slide.resected_voxel_count == r0.resected_voxel_count
    assert math.isclose(r_slide.min_height_to_hazard_mm or 0.0, r0.min_height_to_hazard_mm or 0.0, abs_tol=1e-9)

    # 2) Socket jumping gap (asymmetric, auto-inferred buccal dir)
    socket = (x * x + y * y <= 4.0 ** 2) & (z <= 10.0)
    plat = (0.0, 0.7, 0.0)
    axis = (0.0, 0.0, 1.0)
    g0 = estimate_socket_jumping_gap_volume(socket, aff, plat, axis, 4.0, 3.2, 10.0)
    gt = estimate_socket_jumping_gap_volume(
        socket, aff_t, _transform_point(T, plat), _transform_dir(T, axis), 4.0, 3.2, 10.0
    )
    assert gt.jumping_gap_voxel_count == g0.jumping_gap_voxel_count
    assert math.isclose(gt.jumping_gap_volume_mm3, g0.jumping_gap_volume_mm3, rel_tol=1e-11)
    assert math.isclose(gt.buccal_gap_1mm_mm or 0.0, g0.buccal_gap_1mm_mm or 0.0, abs_tol=1e-11)
    assert math.isclose(gt.buccal_gap_3mm_mm or 0.0, g0.buccal_gap_3mm_mm or 0.0, abs_tol=1e-11)
    assert gt.graft_recommendation == g0.graft_recommendation

    # 3) Sinus graft dome (clipped real cavity)
    sinus = np.broadcast_to(x >= -1.0, shape).copy()
    apex = (0.0, 0.0, 5.0)
    d0 = estimate_sinus_graft_dome_volume(sinus, aff, apex, axis, 5.0, 5.0)
    dt = estimate_sinus_graft_dome_volume(
        sinus, aff_t, _transform_point(T, apex), _transform_dir(T, axis), 5.0, 5.0
    )
    assert dt.graft_voxel_count == d0.graft_voxel_count
    assert math.isclose(dt.graft_volume_mm3, d0.graft_volume_mm3, rel_tol=1e-11)
    assert math.isclose(dt.cavity_fill_ratio, d0.cavity_fill_ratio, abs_tol=1e-12)
    assert dt.suggested_vial_cc == d0.suggested_vial_cc


# =============================================================================
# 6. Adversarial & Fail-Closed Domain Validation
# =============================================================================


def test_adversarial_inputs_fail_closed() -> None:
    aff = _make_affine((0.5, 0.5, 0.5))
    mask = np.ones((10, 10, 10), dtype=bool)

    reflected = aff.copy()
    reflected[0, 0] = -0.5

    sheared = aff.copy()
    sheared[0, 1] = 0.2

    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(np.zeros((4, 4, 4), dtype=bool), aff, (0, 0, 0), (0, 0, 1))
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask.astype(np.uint8), aff, (0, 0, 0), (0, 0, 1))
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, reflected, (0, 0, 0), (0, 0, 1))
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, sheared, (0, 0, 0), (0, 0, 1))
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, aff, (0, 0, 0), (0, 0, 0))
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, aff, (0, 0, math.nan), (0, 0, 1))
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, aff, (0, 0, 0), (0, 0, 1), target_prosthetic_space_mm=True)  # type: ignore[arg-type]
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, aff, (0, 0, 0), (0, 0, 1), buccolingual_dir_lps=(0, 0, 1))
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, aff, (0, 0, 0), (0, 0, 1), hazard_points_lps=[])
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, aff, (0, 0, 0), (0, 0, 1), hazard_points_lps=[(0, 0, math.inf)])
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(mask, aff, (0, 0, 10 ** 400), (0, 0, 1))

    with pytest.raises(BoneGraftReductionError):
        estimate_socket_jumping_gap_volume(mask, aff, (0, 0, 0), (0, 0, 1), 0.0, 3.0, 10.0)
    with pytest.raises(BoneGraftReductionError):
        estimate_socket_jumping_gap_volume(mask, aff, (0, 0, 0), (0, 0, 1), 4.0, -1.0, 10.0)
    with pytest.raises(BoneGraftReductionError):
        estimate_socket_jumping_gap_volume(mask, aff, (0, 0, 0), (0, 0, 1), 4.0, 3.0, False)  # type: ignore[arg-type]
    with pytest.raises(BoneGraftReductionError):
        estimate_socket_jumping_gap_volume(mask, aff, (0, 0, 0), (0, 0, 1), 4.0, 3.0, 10.0, subcrestal_depths_mm=())
    with pytest.raises(BoneGraftReductionError):
        estimate_socket_jumping_gap_volume(mask, aff, (0, 0, 0), (0, 0, 1), 4.0, 3.0, 10.0, buccal_dir_lps=(0, 0, 1))

    with pytest.raises(BoneGraftReductionError):
        estimate_sinus_graft_dome_volume(mask, aff, (0, 0, 5), (0, 0, 1), -2.0, 4.0)
    with pytest.raises(BoneGraftReductionError):
        estimate_sinus_graft_dome_volume(mask, aff, (0, 0, 5), (0, 0, 1), 5.0, 0.0)
    with pytest.raises(BoneGraftReductionError):
        estimate_sinus_graft_dome_volume(mask, aff, (0, 0, 5), (0, 0, 1), 5.0, 4.0, dome_profile="cone")
    with pytest.raises(BoneGraftReductionError):
        estimate_sinus_graft_dome_volume(mask, aff, (0, 0, 5), (0, 0, 1), 5.0, 1000.0)


# =============================================================================
# 7. Adversarial pre-audit regression tests (S3-DOD4 R2)
# =============================================================================


def test_centered_non_circular_socket_se3_invariance() -> None:
    sp = 0.25
    aff = _make_affine((sp, sp, sp), (-6.0, -6.0, 0.0))
    shape = (44, 48, 48)
    x, y, z = _grid_lps_coords(shape, aff)

    # Centered elliptical socket: major radius 5.0 mm (X), minor 3.0 mm (Y), implant d=4.0 mm.
    ell = ((x / 5.0) ** 2 + (y / 3.0) ** 2 <= 1.0) & (z <= 10.0)
    g0 = estimate_socket_jumping_gap_volume(ell, aff, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 4.0, 10.0)
    assert g0.buccal_dir_source == "inferred_max_gap_radial"
    assert g0.graft_recommendation == "GRAFT_RECOMMENDED"

    for axis, deg, trans in (
        ((0.0, 0.0, 1.0), 90.0, (1000.0, -500.0, 300.0)),
        ((0.37, -0.51, 0.78), 37.0, (-800.0, 1200.0, -400.0)),
    ):
        T = _make_se3(axis=axis, angle_deg=deg, translation=trans)
        gt = estimate_socket_jumping_gap_volume(
            ell, T @ aff, _transform_point(T, (0.0, 0.0, 0.0)), _transform_dir(T, (0.0, 0.0, 1.0)), 4.0, 4.0, 10.0
        )
        assert gt.buccal_dir_source == "inferred_max_gap_radial"
        assert gt.graft_recommendation == g0.graft_recommendation
        assert math.isclose(gt.buccal_gap_1mm_mm or 0.0, g0.buccal_gap_1mm_mm or 0.0, abs_tol=1e-11)

    # Centered square socket rotated 45 deg around Z.
    sq = (np.abs(x) <= 4.0) & (np.abs(y) <= 4.0) & (z <= 10.0)
    gs0 = estimate_socket_jumping_gap_volume(sq, aff, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 4.0, 10.0)
    T45 = _make_se3(axis=(0.0, 0.0, 1.0), angle_deg=45.0, translation=(500.0, -500.0, 200.0))
    gs45 = estimate_socket_jumping_gap_volume(
        sq, T45 @ aff, _transform_point(T45, (0.0, 0.0, 0.0)), _transform_dir(T45, (0.0, 0.0, 1.0)), 4.0, 4.0, 10.0
    )
    assert math.isclose(gs45.buccal_gap_1mm_mm or 0.0, gs0.buccal_gap_1mm_mm or 0.0, abs_tol=1e-11)


def test_anisotropic_horseshoe_arch_and_plateau_bbox_frame_alignment() -> None:
    # Thick slice (1.0 mm) lying in the cut plane must not collapse arch_edt_medial_ridge width.
    aff_a = _make_affine((0.2, 0.2, 1.0), (-30.0, 0.0, -4.0))
    xa, ya, za = _grid_lps_coords((36, 40, 300), aff_a)
    r = np.hypot(xa, za)
    arch_xz = (za >= 0.0) & (r >= 20.0) & (r <= 28.0) & (ya <= 6.0)
    res_a = simulate_bone_reduction_plane(
        arch_xz, aff_a, (0.0, 4.0, 24.0), (0.0, 1.0, 0.0), hazard_points_lps=[(24.0, -6.0, 10.0)]
    )
    assert res_a.plateau_width_profile is not None
    assert res_a.plateau_width_profile.method == "arch_edt_medial_ridge"
    assert abs(res_a.plateau_width_profile.median_mm - 8.0) < 0.75
    assert abs(res_a.plateau_width_profile.min_mm - 8.0) < 1.0

    # Asymmetric ridge: plateau_bbox_uv_mm must be expressed relative to frozen_cut_plane.origin_lps_mm.
    aff3 = _make_affine((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    x3, y3, z3 = _grid_lps_coords((40, 24, 60), aff3)
    bone3 = ((x3 <= 28.0) & (y3 >= 2.0) & (y3 <= 10.0) & (z3 <= 8.0)) | (
        (x3 >= 18.0) & (x3 <= 28.0) & (y3 >= 2.0) & (y3 <= 10.0) & (z3 <= 16.0)
    )
    res3 = simulate_bone_reduction_plane(
        bone3, aff3, (0.0, 6.0, 12.0), (0.0, 0.0, 1.0),
        hazard_points_lps=[(23.0, 6.0, 2.0)], buccolingual_dir_lps=(0.0, 1.0, 0.0),
    )
    ox = res3.frozen_cut_plane.origin_lps_mm[0]
    assert res3.frozen_cut_plane.plateau_bbox_uv_mm is not None
    u0, u1, v0, v1 = res3.frozen_cut_plane.plateau_bbox_uv_mm
    assert u0 == pytest.approx(18.25 - ox, abs=1e-9)
    assert u1 == pytest.approx(27.75 - ox, abs=1e-9)
    assert v0 == pytest.approx(-3.75, abs=1e-9)
    assert v1 == pytest.approx(3.75, abs=1e-9)


def test_sinus_fov_truncation_and_oblique_analytic_profiles() -> None:
    aff = _make_affine((0.5, 0.5, 0.5), (-10.0, -10.0, 0.0))
    sinus = np.ones((20, 40, 40), dtype=bool)
    for prof in ("ellipsoid", "paraboloid", "cylinder"):
        d_out = estimate_sinus_graft_dome_volume(sinus, aff, (0.0, 0.0, 12.0), (0.0, 0.0, 1.0), 8.0, 5.0, dome_profile=prof)
        assert "DOME_TRUNCATED_BY_FOV" in d_out.flags
        assert "FOV" in d_out.note_vi
        d_in = estimate_sinus_graft_dome_volume(sinus, aff, (0.0, 0.0, 8.0), (0.0, 0.0, 1.0), 6.0, 5.0, dome_profile=prof)
        assert "DOME_TRUNCATED_BY_FOV" not in d_in.flags

    d_miss = estimate_sinus_graft_dome_volume(sinus, aff, (100.0, 100.0, 100.0), (0.0, 0.0, 1.0), 5.0, 5.0)
    assert d_miss.status == "NO_SINUS_CAVITY_INTERSECTION"
    assert "DOME_TRUNCATED_BY_FOV" in d_miss.flags
    assert "NO_SINUS_CAVITY_INTERSECTION" in d_miss.flags

    # All three dome profiles < 2% error along an oblique axis inside an axis-aligned grid.
    aff_o = _make_affine((0.25, 0.25, 0.25), (-10.0 + 0.125, -10.0 + 0.125, -10.0 + 0.125))
    sin_o = np.ones((80, 80, 80), dtype=bool)
    ax = (1.0, 1.0, 1.0)
    ax_u = np.asarray(ax) / math.sqrt(3.0)
    for prof in ("ellipsoid", "paraboloid", "cylinder"):
        d_obl = estimate_sinus_graft_dome_volume(sin_o, aff_o, tuple(6.0 * ax_u), ax, 6.0, 5.0, dome_profile=prof)
        rel_err = abs(d_obl.graft_volume_mm3 - d_obl.analytic_unclipped_dome_volume_mm3) / d_obl.analytic_unclipped_dome_volume_mm3
        assert rel_err < 0.02, f"{prof} oblique err={rel_err:.4%}"
        assert "DOME_TRUNCATED_BY_FOV" not in d_obl.flags


def test_socket_edge_flags_threshold_and_input_hardening() -> None:
    aff = _make_affine((0.25, 0.25, 0.25), (-6.0, -6.0, 0.0))
    x, y, z = _grid_lps_coords((44, 48, 48), aff)
    sock = (x * x + y * y <= 3.0 ** 2) & (z <= 10.0)

    # Displaced implant with zero socket overlap must fail closed to UNKNOWN.
    g_out = estimate_socket_jumping_gap_volume(
        sock, aff, (10.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 4.0, 10.0, buccal_dir_lps=(-1.0, 0.0, 0.0)
    )
    assert g_out.implant_overlap_voxel_count == 0
    assert g_out.graft_recommendation == "UNKNOWN"
    assert "NO_IMPLANT_SOCKET_OVERLAP" in g_out.flags

    # Subcrestal depth above implant platform warns DEPTH_OUTSIDE_IMPLANT_LENGTH.
    g_sub = estimate_socket_jumping_gap_volume(
        sock, aff, (0.0, 0.0, 3.0), (0.0, 0.0, 1.0), 4.0, 4.0, 10.0,
        crest_origin_lps=(0.0, 0.0, 0.0), buccal_dir_lps=(0.0, -1.0, 0.0),
    )
    assert "DEPTH_OUTSIDE_IMPLANT_LENGTH" in g_sub.flags

    # Custom empty depths echo actual depths rather than hardcoded "1 mm và 3 mm".
    g_custom = estimate_socket_jumping_gap_volume(
        sock & (z <= 0.5), aff, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 4.0, 4.0, 10.0,
        subcrestal_depths_mm=(2.0, 5.0),
    )
    assert "SUBCRESTAL_SLICE_EMPTY" in g_custom.flags
    assert "2 mm, 5 mm" in g_custom.recommendation_vi

    # Independent HAZARD_BREACH vs INSUFFICIENT_RESIDUAL_BONE when caller overrides min_haz_thr > min_rbh_thr.
    bone = np.ones((24, 16, 16), dtype=bool)
    aff_b = _make_affine((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    r_ind = simulate_bone_reduction_plane(
        bone, aff_b, (4.0, 4.0, 10.0), (0.0, 0.0, 1.0),
        hazard_points_lps=[(4.0, 4.0, 6.0)], min_hazard_clearance_mm=5.0, min_residual_bone_height_mm=3.0,
    )
    assert r_ind.status == "FAIL"
    assert r_ind.flags == ("HAZARD_BREACH",)

    # Reject ndarray subclass & unbounded generators cleanly; reject PHI/F06 in guide_plane_id.
    class _SubArr(np.ndarray):
        pass

    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(bone.view(_SubArr), aff_b, (4.0, 4.0, 10.0), (0.0, 0.0, 1.0))

    class _CountingGen:
        def __init__(self, n: int) -> None:
            self.n = n
            self.count = 0

        def __iter__(self):
            return self

        def __next__(self) -> float:
            self.count += 1
            if self.count > self.n:
                raise StopIteration
            return 1.0

    gen = _CountingGen(10_000)
    with pytest.raises(BoneGraftReductionError):
        simulate_bone_reduction_plane(bone, aff_b, gen, (0.0, 0.0, 1.0))
    assert gen.count == 4

    for bad_id in ("PATIENT_NAME_NGUYEN", "BONE-HU-1200", "D1-ARCH", "PatientID:123"):
        with pytest.raises(BoneGraftReductionError) as exc_info:
            simulate_bone_reduction_plane(bone, aff_b, (4.0, 4.0, 10.0), (0.0, 0.0, 1.0), guide_plane_id=bad_id)
        assert bad_id not in str(exc_info.value)

    # Large hazard set exercises cKDTree fast path and preserves exact Euclidean distance.
    rng = np.random.default_rng(7)
    big_bone = np.ones((20, 80, 80), dtype=bool)
    pts_h = rng.uniform(0.0, 30.0, size=(2000, 3))
    pts_h[:, 2] = -2.0
    pts_h[0] = (10.25, 10.25, -2.0)  # directly beneath plateau voxel at z=7.75
    r_big = simulate_bone_reduction_plane(big_bone, aff_b, (4.0, 4.0, 8.0), (0.0, 0.0, 1.0), hazard_points_lps=pts_h)
    assert math.isclose(r_big.min_euclidean_hazard_distance_mm or 0.0, 9.75, abs_tol=1e-9)
