"""Comprehensive unit, geometry, topology, SE(3), and adversarial tests for S3-AI-8."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from ivn.ai_virtual_waxup import (
    FDI_ANATOMICAL_PRIORS,
    ProstheticAxisAnalysis,
    VirtualWaxupError,
    VirtualWaxupProposal,
    compute_prosthetic_target_axis,
    contralateral_fdi,
    get_fdi_prior,
    propose_virtual_waxup,
    verify_watertight_manifold,
)
from ivn.asc_emergence_qc import (
    AscEmergenceThresholds,
    AscImplantSiteSpec,
    evaluate_asc_emergence_qc,
)
from ivn.frames import assert_rigid
from ivn.mesh_ops import mesh_topology_report
from ivn.mesh_qc import check_mesh
from ivn.mesh_selfint import self_intersections
from ivn.phi_f06_guard import validate_clean_nested_payload


def _make_box_mesh(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    dims: tuple[float, float, float] = (10.0, 9.0, 7.5),
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float64,
    )
    f = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # bottom (-z)
            [4, 5, 6], [4, 6, 7],  # top (+z)
            [0, 1, 5], [0, 5, 4],  # -y
            [2, 3, 7], [2, 7, 6],  # +y
            [0, 4, 7], [0, 7, 3],  # -x
            [1, 2, 6], [1, 6, 5],  # +x
        ],
        dtype=np.int32,
    )
    return v, f


def _make_asymmetric_crown_mesh(center: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Chiral genus-0 closed mesh whose mirror image differs from every proper rotation."""
    v, f = _make_box_mesh(center=center, dims=(10.0, 9.0, 7.0))
    # Break bilateral and reflection symmetry along all 3 axes.
    v[6] += np.array([0.8, 1.1, 1.5], dtype=np.float64)
    v[5] += np.array([0.4, -0.3, 0.7], dtype=np.float64)
    v[3] += np.array([-0.2, 0.5, -0.4], dtype=np.float64)
    return v, f


def _make_torus_mesh(major_r: float = 5.0, minor_r: float = 1.5, n_u: int = 16, n_v: int = 12):
    us = np.linspace(0.0, 2.0 * math.pi, n_u, endpoint=False)
    vs = np.linspace(0.0, 2.0 * math.pi, n_v, endpoint=False)
    verts = []
    for u in us:
        cu, su = math.cos(u), math.sin(u)
        for vv in vs:
            r = major_r + minor_r * math.cos(vv)
            verts.append([r * cu, r * su, minor_r * math.sin(vv)])
    faces = []
    for i in range(n_u):
        i1 = (i + 1) % n_u
        for j in range(n_v):
            j1 = (j + 1) % n_v
            a = i * n_v + j
            b = i1 * n_v + j
            c = i1 * n_v + j1
            d = i * n_v + j1
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _random_se3(seed: int, trans_scale_mm: float = 1000.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rot = Rotation.random(random_state=rng).as_matrix()
    t = rng.uniform(-trans_scale_mm, trans_scale_mm, size=(3,))
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = t
    assert_rigid(mat)
    return rot, t, mat


def _xform_pts(pts: np.ndarray, rot: np.ndarray, t: np.ndarray) -> np.ndarray:
    return pts @ rot.T + t[None, :]


def _xform_vec(vec: np.ndarray | tuple[float, float, float], rot: np.ndarray) -> np.ndarray:
    return rot @ np.asarray(vec, dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. FDI Anatomical Priors & Contralateral Lookup
# ---------------------------------------------------------------------------


def test_fdi_anatomical_priors_complete_and_symmetric() -> None:
    expected = {q * 10 + s for q in (1, 2, 3, 4) for s in range(1, 9)}
    assert set(FDI_ANATOMICAL_PRIORS.keys()) == expected
    assert len(FDI_ANATOMICAL_PRIORS) == 32

    for fdi in sorted(expected):
        p = get_fdi_prior(fdi)
        contra = contralateral_fdi(fdi)
        assert contralateral_fdi(contra) == fdi
        assert contra != fdi
        pc = get_fdi_prior(contra)
        assert p.arch == pc.arch
        assert p.tooth_class == pc.tooth_class
        assert p.md_width_mm == pc.md_width_mm
        assert p.bl_width_mm == pc.bl_width_mm
        assert p.crown_height_mm == pc.crown_height_mm
        assert p.emergence_profile_offset_mm == pc.emergence_profile_offset_mm
        assert p.screw_lingual_offset_ratio == pc.screw_lingual_offset_ratio
        if p.tooth_class in ("incisor", "canine"):
            assert p.screw_lingual_offset_ratio > 0.0
        else:
            assert p.screw_lingual_offset_ratio == 0.0

    assert contralateral_fdi(11) == 21
    assert contralateral_fdi(28) == 18
    assert contralateral_fdi(36) == 46
    assert contralateral_fdi(41) == 31
    assert get_fdi_prior(46).md_width_mm > get_fdi_prior(44).md_width_mm
    assert get_fdi_prior(11).crown_height_mm > get_fdi_prior(16).crown_height_mm


@pytest.mark.parametrize("bad_fdi", [True, False, 0, 10, 19, 20, 29, 30, 51, 99, -11, 11.0, "11", None])
def test_invalid_fdi_rejected(bad_fdi: object) -> None:
    with pytest.raises(VirtualWaxupError):
        contralateral_fdi(bad_fdi)  # type: ignore[arg-type]
    with pytest.raises(VirtualWaxupError):
        get_fdi_prior(bad_fdi)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Mode B — Parametric Anatomical Crowns (All 32 FDI teeth + Morphology)
# ---------------------------------------------------------------------------


def test_mode_b_all_32_fdi_watertight_manifold_and_dimensions() -> None:
    for fdi, prior in sorted(FDI_ANATOMICAL_PRIORS.items()):
        prop = propose_virtual_waxup(
            fdi=fdi,
            site_center_lps_mm=(10.0, -5.0, 2.0),
            arch_tangent_lps=(1.0, 0.0, 0.0),
            buccal_normal_lps=(0.0, 1.0, 0.0),
            occlusal_normal_lps=(0.0, 0.0, 1.0),
        )
        assert isinstance(prop, VirtualWaxupProposal)
        assert prop.source == "parametric_anatomical"
        assert prop.frame == "CBCT_LPS"
        assert prop.draft_ai is True
        assert prop.clinician_approval_required is True
        assert prop.vertices_mm.dtype == np.float64
        assert prop.faces.dtype == np.int32
        assert prop.vertices_mm.flags.writeable is False
        assert prop.faces.flags.writeable is False
        assert prop.signed_volume_mm3 > 0.0
        assert prop.md_width_mm == pytest.approx(prior.md_width_mm, abs=1e-12)
        assert prop.bl_width_mm == pytest.approx(prior.bl_width_mm, abs=1e-12)
        assert prop.crown_height_mm == pytest.approx(prior.crown_height_mm, abs=1e-12)
        assert prop.occlusal_clearance_mm is None
        assert prop.mesial_distal_clearance_mm is None

        # Unused-vertex-free and watertight genus-0 manifold.
        assert len(np.unique(prop.faces)) == len(prop.vertices_mm)
        vol = verify_watertight_manifold(prop.vertices_mm, prop.faces)
        assert vol == pytest.approx(prop.signed_volume_mm3, rel=1e-12)

        # Anterior teeth must always exit palatally/lingually, never labially.
        if prior.tooth_class in ("incisor", "canine"):
            ax = compute_prosthetic_target_axis(
                fdi,
                prop.vertices_mm,
                prop.faces,
                (10.0, -5.0, 2.0),
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
            )
            assert ax.exit_buccal_offset_mm < -0.5
            assert ax.exit_normal_lps[1] < -0.5

        # Cross-check with repo's canonical mesh QC and topology report.
        assert check_mesh(prop.vertices_mm, prop.faces)["ok"] is True
        topo = mesh_topology_report(prop.vertices_mm, prop.faces)
        assert topo.is_closed_manifold is True
        assert topo.is_oriented is True
        assert topo.n_components == 1
        assert topo.euler_characteristic == 2
        assert topo.signed_volume > 0.0


@pytest.mark.parametrize("fdi", [11, 31, 13, 33, 14, 35, 16, 46])
def test_mode_b_zero_self_intersections_and_class_anatomy(fdi: int) -> None:
    prop = propose_virtual_waxup(
        fdi=fdi,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    n_si, _ = self_intersections(prop.vertices_mm, prop.faces, check_patch=True)
    assert n_si == 0

    v = prop.vertices_mm
    tooth_class = get_fdi_prior(fdi).tooth_class
    ax = compute_prosthetic_target_axis(
        fdi, v, prop.faces, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    )
    if tooth_class == "incisor":
        mid = v[(v[:, 2] > -0.25 * prop.crown_height_mm) & (v[:, 2] < 0.0)]
        inc = v[v[:, 2] > 0.40 * prop.crown_height_mm]
        mid_bl = float(mid[:, 1].max() - mid[:, 1].min())
        inc_bl = float(inc[:, 1].max() - inc[:, 1].min())
        assert inc_bl < 0.45 * mid_bl
        # Screw exit MUST sit on palatal/lingual cingulum, NEVER labial.
        assert ax.exit_buccal_offset_mm < -0.5
        assert ax.screw_exit_lps_mm[1] < -0.5
        assert ax.exit_normal_lps[1] < 0.0
    elif tooth_class == "canine":
        pk_z = float(v[:, 2].max())
        shoulders = v[(np.abs(v[:, 0]) > 0.3 * prop.md_width_mm) & (v[:, 2] > 0.0)]
        assert pk_z > float(shoulders[:, 2].max()) + 0.8
        assert ax.exit_buccal_offset_mm < -0.5
        assert ax.exit_normal_lps[1] < 0.0
    elif tooth_class == "premolar":
        b_pk = float(v[(v[:, 1] > 0.5) & (v[:, 2] > 0.0), 2].max())
        l_pk = float(v[(v[:, 1] < -0.5) & (v[:, 2] > 0.0), 2].max())
        assert b_pk > l_pk + 0.1
        assert ax.screw_exit_lps_mm[2] < min(b_pk, l_pk) - 0.5
        assert ax.exit_buccal_offset_mm == 0.0
        assert ax.restoration_mode == "straight_screw_retained"
    else:
        cusp_peaks = [
            float(v[(v[:, 0] < 0) & (v[:, 1] > 0) & (v[:, 2] > 0), 2].max()),  # MB
            float(v[(v[:, 0] > 0) & (v[:, 1] > 0) & (v[:, 2] > 0), 2].max()),  # DB
            float(v[(v[:, 0] < 0) & (v[:, 1] < 0) & (v[:, 2] > 0), 2].max()),  # ML
            float(v[(v[:, 0] > 0) & (v[:, 1] < 0) & (v[:, 2] > 0), 2].max()),  # DL
        ]
        # Central fossa depressed strictly below all 4 cusps!
        assert all(ax.screw_exit_lps_mm[2] < pk - 0.6 for pk in cusp_peaks)
        assert ax.exit_buccal_offset_mm == 0.0
        assert ax.restoration_mode == "straight_screw_retained"


def test_mode_b_bounds_fitting_and_vertical_space_warning() -> None:
    # Asymmetric adjacent tooth clouds: mesial edge at -4.2, distal edge at +6.4 => gap = 10.6 mm.
    mesial_pts = np.array([[-6.0, 0.0, 0.0], [-4.2, 1.0, 1.0], [-4.5, -1.0, -1.0]])
    distal_pts = np.array([[6.4, 0.0, 0.0], [8.5, 1.0, -1.0], [7.0, -1.0, 1.0]])
    prop = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mesial_points_lps_mm=mesial_pts,
        distal_points_lps_mm=distal_pts,
        buccolingual_width_mm=8.5,
        available_height_mm=4.6,
        occlusal_clearance_mm=0.5,
        target_contact_clearance_mm=0.05,
    )
    assert prop.md_width_mm == pytest.approx(10.6 - 0.1, abs=1e-12)
    assert prop.bl_width_mm == pytest.approx(8.5, abs=1e-12)
    assert prop.crown_height_mm == pytest.approx(4.1, abs=1e-12)
    assert prop.mesial_clearance_mm == pytest.approx(0.05, abs=1e-12)
    assert prop.distal_clearance_mm == pytest.approx(0.05, abs=1e-12)
    assert prop.mesial_distal_clearance_mm == pytest.approx(0.05, abs=1e-12)
    assert any("5.0 mm" in w for w in prop.warnings_vi)
    assert any("ngoài-trong" in w for w in prop.warnings_vi)

    # Exact boundary: available_height_mm == 5.0 should NOT trigger "< 5.0 mm" warning.
    prop_ok = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        available_height_mm=5.0,
    )
    assert prop_ok.crown_height_mm == pytest.approx(4.5, abs=1e-12)
    assert not any("5.0 mm" in w for w in prop_ok.warnings_vi)


def test_mode_b_antagonist_fitting_and_distant_antagonist_none() -> None:
    # For molar 46, prior height = 7.5 mm => cervical base at -3.75 mm.
    # Antagonist at z = +1.0 => vertical space = 4.75 mm (< 5.0 mm warning), crown height = 4.25 mm.
    antag = np.array([[0.0, 0.0, 1.0], [1.0, -1.0, 1.5], [-1.0, 1.0, 1.2]])
    prop = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        antagonist_points_lps_mm=antag,
        occlusal_clearance_mm=0.5,
    )
    assert prop.crown_height_mm == pytest.approx(4.25, abs=1e-12)
    assert prop.occlusal_clearance_mm == pytest.approx(0.5, abs=1e-12)
    assert any("5.0 mm" in w for w in prop.warnings_vi)

    # Distant antagonist outside crown footprint returns None (fail closed, never 0.0).
    far_antag = np.array([[40.0, 0.0, 1.0], [42.0, 0.0, 1.2]])
    prop_far = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        antagonist_points_lps_mm=far_antag,
    )
    assert prop_far.occlusal_clearance_mm is None
    assert any("răng đối diện" in w for w in prop_far.warnings_vi)


# ---------------------------------------------------------------------------
# 3. Mode A — Contralateral Mirror Wax-Up
# ---------------------------------------------------------------------------


def test_mode_a_mirror_preserves_volume_flips_winding_and_normal_sign_invariant() -> None:
    v_c, f_c = _make_asymmetric_crown_mesh(center=(25.0, 10.0, 3.0))
    vol_src = verify_watertight_manifold(v_c, f_c)

    p_pos = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(-25.0, 10.0, 3.0),
        arch_tangent_lps=(0.0, 1.0, 0.0),
        buccal_normal_lps=(-1.0, 0.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        contralateral_mesh=(v_c, f_c.astype(np.int64)),
        plane_origin_lps_mm=(0.0, 0.0, 0.0),
        plane_normal_lps=(1.0, 0.0, 0.0),
    )
    p_neg = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(-25.0, 10.0, 3.0),
        arch_tangent_lps=(0.0, 1.0, 0.0),
        buccal_normal_lps=(-1.0, 0.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        contralateral_mesh=(v_c, f_c),
        plane_origin_lps_mm=(0.0, 0.0, 0.0),
        plane_normal_lps=(-3.5, 0.0, 0.0),
    )
    assert p_pos.source == "contralateral_mirror"
    assert p_pos.faces.dtype == np.int32
    assert p_pos.signed_volume_mm3 == pytest.approx(vol_src, rel=1e-12)
    assert p_pos.md_scale_factor == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(p_pos.vertices_mm, p_neg.vertices_mm, atol=1e-12)
    np.testing.assert_array_equal(p_pos.faces, p_neg.faces)

    # Check chirality was genuinely mirrored across x = 0 (offset along x reversed sign)
    # and triangle winding was flipped (0, 2, 1) with outward face normals preserved.
    np.testing.assert_array_equal(p_pos.faces, f_c[:, [0, 2, 1]])
    v_ref_expected = v_c.copy()
    v_ref_expected[:, 0] *= -1.0
    # Center alignment shifts reflected bbox center to (-25, 10, 3).
    bbox_mid = 0.5 * (v_ref_expected.min(axis=0) + v_ref_expected.max(axis=0))
    v_ref_expected += np.array([-25.0, 10.0, 3.0]) - bbox_mid
    np.testing.assert_allclose(p_pos.vertices_mm, v_ref_expected, atol=1e-12)
    src_n = np.cross(
        v_c[f_c[:, 1]] - v_c[f_c[:, 0]],
        v_c[f_c[:, 2]] - v_c[f_c[:, 0]],
    )
    src_n /= np.linalg.norm(src_n, axis=1, keepdims=True)
    src_n_mir = src_n.copy()
    src_n_mir[:, 0] *= -1.0
    out_n = np.cross(
        p_pos.vertices_mm[p_pos.faces[:, 1]] - p_pos.vertices_mm[p_pos.faces[:, 0]],
        p_pos.vertices_mm[p_pos.faces[:, 2]] - p_pos.vertices_mm[p_pos.faces[:, 0]],
    )
    out_n /= np.linalg.norm(out_n, axis=1, keepdims=True)
    np.testing.assert_allclose(out_n, src_n_mir, atol=1e-12)
    assert verify_watertight_manifold(p_pos.vertices_mm, p_pos.faces) > 0.0
    assert self_intersections(p_pos.vertices_mm, p_pos.faces, check_patch=True)[0] == 0


def test_mode_a_md_scaling_and_clamping_bounds() -> None:
    v_c, f_c = _make_box_mesh(center=(20.0, 0.0, 0.0), dims=(10.0, 9.0, 7.5))
    vol_src = verify_watertight_manifold(v_c, f_c)

    # 1. Exact scaling within [0.75, 1.25]: gap 9.1 mm - 0.1 mm clearance => 9.0 mm (0.90x).
    p_fit = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(-20.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        contralateral_mesh=(v_c, f_c),
        plane_origin_lps_mm=(0.0, 0.0, 0.0),
        plane_normal_lps=(1.0, 0.0, 0.0),
        mesial_points_lps_mm=np.array([[-24.55, 0.0, 0.0]]),
        distal_points_lps_mm=np.array([[-15.45, 0.0, 0.0]]),
        target_contact_clearance_mm=0.05,
    )
    assert p_fit.md_scale_factor == pytest.approx(0.90, abs=1e-12)
    assert p_fit.md_width_mm == pytest.approx(9.0, abs=1e-12)
    assert p_fit.signed_volume_mm3 == pytest.approx(0.90 * vol_src, rel=1e-12)
    assert p_fit.mesial_clearance_mm == pytest.approx(0.05, abs=1e-12)
    assert p_fit.distal_clearance_mm == pytest.approx(0.05, abs=1e-12)
    assert p_fit.warnings_vi == ()

    # 2. Narrow gap clamped to 0.75x with negative clearance warning.
    p_narrow = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(-20.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        contralateral_mesh=(v_c, f_c),
        plane_origin_lps_mm=(0.0, 0.0, 0.0),
        plane_normal_lps=(1.0, 0.0, 0.0),
        mesial_points_lps_mm=np.array([[-23.0, 0.0, 0.0]]),
        distal_points_lps_mm=np.array([[-17.0, 0.0, 0.0]]),
    )
    assert p_narrow.md_scale_factor == pytest.approx(0.75, abs=1e-12)
    assert p_narrow.md_width_mm == pytest.approx(7.5, abs=1e-12)
    assert p_narrow.mesial_distal_clearance_mm == pytest.approx(-0.75, abs=1e-12)
    assert any("0.75x" in w for w in p_narrow.warnings_vi)
    assert any("xâm lấn" in w for w in p_narrow.warnings_vi)

    # 3. Wide gap clamped to 1.25x with warning.
    p_wide = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(-20.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        contralateral_mesh=(v_c, f_c),
        plane_origin_lps_mm=(0.0, 0.0, 0.0),
        plane_normal_lps=(1.0, 0.0, 0.0),
        mesiodistal_span_mm=16.0,
    )
    assert p_wide.md_scale_factor == pytest.approx(1.25, abs=1e-12)
    assert p_wide.md_width_mm == pytest.approx(12.5, abs=1e-12)
    assert any("1.25x" in w for w in p_wide.warnings_vi)


def test_mode_a_single_side_free_end_shift() -> None:
    v_c, f_c = _make_box_mesh(center=(20.0, 0.0, 0.0), dims=(10.0, 9.0, 7.5))
    prop = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(-20.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        contralateral_mesh=(v_c, f_c),
        plane_origin_lps_mm=(0.0, 0.0, 0.0),
        plane_normal_lps=(1.0, 0.0, 0.0),
        mesial_points_lps_mm=np.array([[-24.0, 0.0, 0.0]]),
        target_contact_clearance_mm=0.05,
    )
    assert prop.md_scale_factor == pytest.approx(1.0, abs=1e-12)
    assert prop.mesial_clearance_mm == pytest.approx(0.05, abs=1e-12)
    assert prop.distal_clearance_mm is None
    assert prop.mesial_distal_clearance_mm == pytest.approx(0.05, abs=1e-12)

    # Mode B single adjacent tooth + mesiodistal_span_mm must also shift cleanly (no collision).
    p_mb_neg = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mesiodistal_span_mm=8.0,
        mesial_points_lps_mm=np.array([[-3.0, 0.0, 0.0]]),
        target_contact_clearance_mm=0.05,
    )
    assert p_mb_neg.md_width_mm == pytest.approx(7.9, abs=1e-12)
    assert p_mb_neg.mesial_clearance_mm == pytest.approx(0.05, abs=1e-12)

    p_mb_pos = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        mesiodistal_span_mm=8.0,
        distal_points_lps_mm=np.array([[3.0, 0.0, 0.0]]),
        target_contact_clearance_mm=0.05,
    )
    assert p_mb_pos.md_width_mm == pytest.approx(7.9, abs=1e-12)
    assert p_mb_pos.distal_clearance_mm == pytest.approx(0.05, abs=1e-12)

    # Stray unreferenced vertex in contralateral_mesh must not skew bbox, scale, volume, or clearances.
    v_stray = np.vstack((v_c, [[999.0, -999.0, 999.0]]))
    p_stray = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(-20.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
        contralateral_mesh=(v_stray, f_c),
        plane_origin_lps_mm=(0.0, 0.0, 0.0),
        plane_normal_lps=(1.0, 0.0, 0.0),
        mesial_points_lps_mm=np.array([[-24.0, 0.0, 0.0]]),
        target_contact_clearance_mm=0.05,
    )
    assert p_stray.md_width_mm == pytest.approx(prop.md_width_mm, abs=1e-12)
    assert p_stray.bl_width_mm == pytest.approx(prop.bl_width_mm, abs=1e-12)
    assert p_stray.crown_height_mm == pytest.approx(prop.crown_height_mm, abs=1e-12)
    assert p_stray.md_scale_factor == pytest.approx(prop.md_scale_factor, abs=1e-12)
    assert p_stray.signed_volume_mm3 == pytest.approx(prop.signed_volume_mm3, rel=1e-12)
    assert p_stray.mesial_clearance_mm == pytest.approx(0.05, abs=1e-12)
    np.testing.assert_allclose(p_stray.screw_exit_lps_mm, prop.screw_exit_lps_mm, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Prosthetic Screw-Channel Target Axis & ASC Integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("angle_deg", "expected_mode", "expect_warning"),
    [
        (0.0, "straight_screw_retained", False),
        (5.0, "straight_screw_retained", False),
        (5.0 + 1e-11, "angulated_screw_channel_asc", True),
        (5.0001, "angulated_screw_channel_asc", True),
        (5.01, "angulated_screw_channel_asc", True),
        (15.0, "angulated_screw_channel_asc", True),
        (25.0, "angulated_screw_channel_asc", True),
        (25.0 + 1e-11, "cement_or_custom_abutment_required", True),
        (25.0001, "cement_or_custom_abutment_required", True),
        (25.01, "cement_or_custom_abutment_required", True),
        (38.0, "cement_or_custom_abutment_required", True),
    ],
)
def test_restoration_mode_exact_boundaries_and_sign_invariance(
    angle_deg: float, expected_mode: str, expect_warning: bool
) -> None:
    prop = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    rad = math.radians(angle_deg)
    bone_coronal = np.array([0.0, math.sin(rad), math.cos(rad)], dtype=np.float64)
    bone_apical = -bone_coronal

    res_cor = compute_prosthetic_target_axis(
        46, prop.vertices_mm, prop.faces, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), bone_coronal
    )
    res_api = compute_prosthetic_target_axis(
        46, prop.vertices_mm, prop.faces, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), bone_apical
    )
    assert isinstance(res_cor, ProstheticAxisAnalysis)
    assert res_cor.angulation_vs_bone_deg == pytest.approx(angle_deg, abs=1e-9)
    assert res_api.angulation_vs_bone_deg == pytest.approx(angle_deg, abs=1e-9)
    assert res_cor.restoration_mode == expected_mode
    assert res_api.restoration_mode == expected_mode
    assert bool(res_cor.warnings_vi) is expect_warning
    if angle_deg > 25.0:
        assert any("xi-măng" in w for w in res_cor.warnings_vi)


def test_anterior_incisor_screw_axis_exits_palatal_and_matches_asc_qc() -> None:
    prop_inc = propose_virtual_waxup(
        fdi=11,
        site_center_lps_mm=(5.0, -35.0, 10.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, -1.0),
    )
    ax_inc = compute_prosthetic_target_axis(
        11, prop_inc.vertices_mm, prop_inc.faces, (5.0, -35.0, 10.0), (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)
    )
    # Palatal shift is strictly opposite buccal_normal_lps=(0, -1, 0), so +y!
    exit_offset_along_buccal = float(
        np.dot(np.asarray(ax_inc.screw_exit_lps_mm) - np.array([5.0, -35.0, 10.0]), np.array([0.0, -1.0, 0.0]))
    )
    assert exit_offset_along_buccal < -0.5
    assert float(np.dot(np.asarray(ax_inc.exit_normal_lps), np.array([0.0, -1.0, 0.0]))) < 0.0
    assert 5.0 < ax_inc.angulation_vs_bone_deg <= 25.0
    assert ax_inc.restoration_mode == "angulated_screw_channel_asc"

    # Cross-module ASC QC on anterior incisor 11 confirms non-labial palatal emergence.
    spec_inc = AscImplantSiteSpec(
        site_id="SITE_11",
        platform_lps=ax_inc.cervical_anchor_lps_mm,
        implant_axis_lps=ax_inc.prosthetic_axis_lps,
        facial_normal_lps=(0.0, -1.0, 0.0),
        screw_channel_radius_mm=1.0,
        pivot_offset_coronal_mm=1.0,
        asc_angle_deg=0.0,
        is_esthetic_zone=True,
    )
    thr_inc = AscEmergenceThresholds(
        max_allowed_asc_angle_deg=25.0,
        min_facial_margin_from_incisal_mm=1.0,
        min_ceramic_wall_thickness_mm=0.4,
        max_exit_facial_cos=0.0,
        min_channel_length_mm=2.0,
    )
    qc_inc = evaluate_asc_emergence_qc(
        spec_inc, prop_inc.vertices_mm, prop_inc.faces, thresholds=thr_inc, case_id="CASE_SYN_11"
    )
    assert qc_inc.mesh_topology_valid is True
    assert qc_inc.channel_exits_crown is True
    assert qc_inc.exit_facial_cos is not None and qc_inc.exit_facial_cos < -0.5
    assert "FACIAL_ESTHETIC_EXIT_VIOLATION" not in qc_inc.failure_reasons

    # Cross-module compatibility with ivn.asc_emergence_qc on synthesized molar 46 crown.
    prop_mol = propose_virtual_waxup(
        fdi=46,
        site_center_lps_mm=(0.0, 0.0, 0.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, 1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, 1.0),
    )
    ax_mol = compute_prosthetic_target_axis(
        46, prop_mol.vertices_mm, prop_mol.faces, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    )
    spec = AscImplantSiteSpec(
        site_id="SITE_46",
        platform_lps=ax_mol.cervical_anchor_lps_mm,
        implant_axis_lps=ax_mol.prosthetic_axis_lps,
        facial_normal_lps=(0.0, 1.0, 0.0),
        screw_channel_radius_mm=1.1,
        pivot_offset_coronal_mm=1.0,
        asc_angle_deg=0.0,
        is_esthetic_zone=False,
    )
    thr = AscEmergenceThresholds(
        max_allowed_asc_angle_deg=25.0,
        min_facial_margin_from_incisal_mm=0.0,
        min_ceramic_wall_thickness_mm=0.5,
        max_exit_facial_cos=0.5,
        min_channel_length_mm=2.0,
    )
    qc = evaluate_asc_emergence_qc(
        spec, prop_mol.vertices_mm, prop_mol.faces, thresholds=thr, case_id="CASE_SYN_01"
    )
    assert qc.mesh_topology_valid is True
    assert qc.channel_exits_crown is True
    assert qc.exit_point_lps is not None
    np.testing.assert_allclose(qc.exit_point_lps, ax_mol.screw_exit_lps_mm, atol=1e-6)
    assert qc.channel_length_mm is not None and qc.channel_length_mm > 3.5
    assert qc.exit_facial_cos is not None and abs(qc.exit_facial_cos) < 0.05
    for forbidden in (
        "ASC_ANGLE_EXCEEDED",
        "FACIAL_ESTHETIC_EXIT_VIOLATION",
        "CHANNEL_BLIND_OR_NO_EXIT",
        "CHANNEL_TOO_SHORT",
        "MESH_TOPOLOGY_INVALID",
    ):
        assert forbidden not in qc.failure_reasons


def test_anterior_retroclined_never_labial_and_bone_axis_continuous() -> None:
    base = propose_virtual_waxup(
        11, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
    )
    # Retrocline incisal edge palatally (-y) so naive vertical ray at cingulum hits labial face.
    for tilt_deg in (15.0, 20.0, 25.0, 30.0):
        th = math.radians(tilt_deg)
        rx = np.array(
            [[1.0, 0.0, 0.0], [0.0, math.cos(th), -math.sin(th)], [0.0, math.sin(th), math.cos(th)]],
            dtype=np.float64,
        )
        v_retro = base.vertices_mm @ rx.T
        ax = compute_prosthetic_target_axis(
            11, v_retro, base.faces, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        )
        assert ax.exit_buccal_offset_mm < 0.0
        assert ax.exit_normal_lps[1] < 0.0

    # Extreme retroclination where no palatal vertical exit exists must fail closed.
    th40 = math.radians(40.0)
    rx40 = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(th40), -math.sin(th40)], [0.0, math.sin(th40), math.cos(th40)]],
        dtype=np.float64,
    )
    with pytest.raises(VirtualWaxupError, match="labially"):
        compute_prosthetic_target_axis(
            11, base.vertices_mm @ rx40.T, base.faces, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        )

    # Undirected bone ridge line angle stays continuous in [0, 90] across dot(bone, occlusal) == 0.
    vals = []
    for deg in (89.0, 89.99, 90.01, 91.0):
        rad = math.radians(deg)
        bone_pos = (0.0, math.sin(rad), math.cos(rad))
        bone_neg = (0.0, -math.sin(rad), -math.cos(rad))
        ax_p = compute_prosthetic_target_axis(
            11, base.vertices_mm, base.faces, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), bone_pos
        )
        ax_n = compute_prosthetic_target_axis(
            11, base.vertices_mm, base.faces, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), bone_neg
        )
        assert 0.0 <= ax_p.angulation_vs_bone_deg <= 90.0
        assert ax_p.angulation_vs_bone_deg == pytest.approx(ax_n.angulation_vs_bone_deg, abs=1e-12)
        vals.append(ax_p.angulation_vs_bone_deg)
    assert abs(vals[1] - vals[2]) < 0.05


# ---------------------------------------------------------------------------
# 5. SE(3) Rigid Invariance (Rotation + 1000 mm Translation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [7, 42, 123])
@pytest.mark.parametrize("fdi", [11, 46])
def test_se3_invariance_mode_b(seed: int, fdi: int) -> None:
    rot, t, _ = _random_se3(seed, trans_scale_mm=1000.0)
    c0 = np.array([12.0, -8.0, 5.0], dtype=np.float64)
    t0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    b0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    bone0 = np.array([0.1, 0.2, 0.97], dtype=np.float64)
    antag0 = np.array([[12.0, -8.0, 10.5], [13.0, -7.0, 11.0]], dtype=np.float64)
    mes0 = np.array([[6.0, -8.0, 5.0]], dtype=np.float64)
    dis0 = np.array([[18.0, -8.0, 5.0]], dtype=np.float64)

    p0 = propose_virtual_waxup(
        fdi, c0, t0, b0, u0,
        bone_axis_lps=bone0,
        antagonist_points_lps_mm=antag0,
        mesial_points_lps_mm=mes0,
        distal_points_lps_mm=dis0,
    )
    p1 = propose_virtual_waxup(
        fdi,
        _xform_pts(c0[None, :], rot, t)[0],
        _xform_vec(t0, rot),
        _xform_vec(b0, rot),
        _xform_vec(u0, rot),
        bone_axis_lps=_xform_vec(bone0, rot),
        antagonist_points_lps_mm=_xform_pts(antag0, rot, t),
        mesial_points_lps_mm=_xform_pts(mes0, rot, t),
        distal_points_lps_mm=_xform_pts(dis0, rot, t),
    )
    np.testing.assert_allclose(p1.vertices_mm, _xform_pts(p0.vertices_mm, rot, t), atol=1e-9)
    np.testing.assert_array_equal(p1.faces, p0.faces)
    np.testing.assert_allclose(
        p1.screw_exit_lps_mm, _xform_pts(np.asarray(p0.screw_exit_lps_mm)[None, :], rot, t)[0], atol=1e-9
    )
    np.testing.assert_allclose(p1.prosthetic_axis_lps, _xform_vec(p0.prosthetic_axis_lps, rot), atol=1e-9)
    assert p1.signed_volume_mm3 == pytest.approx(p0.signed_volume_mm3, rel=1e-9)
    assert p1.md_width_mm == pytest.approx(p0.md_width_mm, abs=1e-9)
    assert p1.bl_width_mm == pytest.approx(p0.bl_width_mm, abs=1e-9)
    assert p1.crown_height_mm == pytest.approx(p0.crown_height_mm, abs=1e-9)
    assert p1.angulation_vs_bone_deg == pytest.approx(p0.angulation_vs_bone_deg, abs=1e-9)
    assert p1.occlusal_clearance_mm == pytest.approx(p0.occlusal_clearance_mm, abs=1e-9)
    assert p1.mesial_distal_clearance_mm == pytest.approx(p0.mesial_distal_clearance_mm, abs=1e-9)
    assert p1.restoration_mode == p0.restoration_mode
    assert verify_watertight_manifold(p1.vertices_mm, p1.faces) > 0.0


@pytest.mark.parametrize("seed", [19, 99])
def test_se3_invariance_mode_a_contralateral_mirror(seed: int) -> None:
    rot, t, _ = _random_se3(seed, trans_scale_mm=1000.0)
    v_c, f_c = _make_asymmetric_crown_mesh(center=(25.0, 10.0, 3.0))
    plane_o = np.array([1.0, 2.0, -3.0], dtype=np.float64)
    plane_n = np.array([0.8, 0.5, -0.3], dtype=np.float64)
    plane_n /= np.linalg.norm(plane_n)
    c0 = np.array([-23.0, 10.0, 3.0], dtype=np.float64)
    t0 = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    b0 = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    u0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    mes0 = np.array([[-23.0, 5.0, 3.0]], dtype=np.float64)
    dis0 = np.array([[-23.0, 15.0, 3.0]], dtype=np.float64)
    antag0 = np.array([[-23.0, 10.0, 8.2]], dtype=np.float64)

    p0 = propose_virtual_waxup(
        46, c0, t0, b0, u0,
        contralateral_mesh=(v_c, f_c),
        plane_origin_lps_mm=plane_o,
        plane_normal_lps=plane_n,
        mesial_points_lps_mm=mes0,
        distal_points_lps_mm=dis0,
        antagonist_points_lps_mm=antag0,
    )
    p1 = propose_virtual_waxup(
        46,
        _xform_pts(c0[None, :], rot, t)[0],
        _xform_vec(t0, rot),
        _xform_vec(b0, rot),
        _xform_vec(u0, rot),
        contralateral_mesh=(_xform_pts(v_c, rot, t), f_c),
        plane_origin_lps_mm=_xform_pts(plane_o[None, :], rot, t)[0],
        plane_normal_lps=_xform_vec(plane_n, rot),
        mesial_points_lps_mm=_xform_pts(mes0, rot, t),
        distal_points_lps_mm=_xform_pts(dis0, rot, t),
        antagonist_points_lps_mm=_xform_pts(antag0, rot, t),
    )
    np.testing.assert_allclose(p1.vertices_mm, _xform_pts(p0.vertices_mm, rot, t), atol=1e-9)
    np.testing.assert_array_equal(p1.faces, p0.faces)
    np.testing.assert_array_equal(p1.faces, f_c[:, [0, 2, 1]])
    np.testing.assert_allclose(
        p1.screw_exit_lps_mm, _xform_pts(np.asarray(p0.screw_exit_lps_mm)[None, :], rot, t)[0], atol=1e-9
    )
    np.testing.assert_allclose(p1.prosthetic_axis_lps, _xform_vec(p0.prosthetic_axis_lps, rot), atol=1e-9)
    assert p1.signed_volume_mm3 == pytest.approx(p0.signed_volume_mm3, rel=1e-9)
    assert p1.md_scale_factor == pytest.approx(p0.md_scale_factor, rel=1e-9)
    assert p1.occlusal_clearance_mm == pytest.approx(p0.occlusal_clearance_mm, abs=1e-9)
    assert p1.mesial_distal_clearance_mm == pytest.approx(p0.mesial_distal_clearance_mm, abs=1e-9)
    assert verify_watertight_manifold(p1.vertices_mm, p1.faces) > 0.0


# ---------------------------------------------------------------------------
# 6. Summary JSON, PHI/F06 Cleanliness, Determinism & Governance
# ---------------------------------------------------------------------------


def test_summary_dict_json_clean_phi_safe_and_deterministic() -> None:
    kwargs = dict(
        fdi=21,
        site_center_lps_mm=(-4.0, -34.0, 11.0),
        arch_tangent_lps=(1.0, 0.0, 0.0),
        buccal_normal_lps=(0.0, -1.0, 0.0),
        occlusal_normal_lps=(0.0, 0.0, -1.0),
        available_height_mm=4.2,
        bone_axis_lps=(0.0, 0.6, -0.8),
    )
    p1 = propose_virtual_waxup(**kwargs)
    p2 = propose_virtual_waxup(**kwargs)
    np.testing.assert_array_equal(p1.vertices_mm, p2.vertices_mm)
    np.testing.assert_array_equal(p1.faces, p2.faces)
    assert p1.to_summary_dict() == p2.to_summary_dict()

    summary = p1.to_summary_dict()
    encoded = json.dumps(summary, allow_nan=False, ensure_ascii=False)
    decoded = json.loads(encoded)
    assert decoded["draft_ai"] is True
    assert decoded["clinician_approval_required"] is True
    assert decoded["evidence_label"] == "ESTIMATED"
    assert "vertices_mm" not in decoded
    assert "faces" not in decoded
    validate_clean_nested_payload(decoded)

    # Cannot forge an approved proposal.
    with pytest.raises(VirtualWaxupError):
        VirtualWaxupProposal(
            fdi=46,
            source="parametric_anatomical",
            vertices_mm=p1.vertices_mm,
            faces=p1.faces,
            signed_volume_mm3=p1.signed_volume_mm3,
            md_width_mm=p1.md_width_mm,
            bl_width_mm=p1.bl_width_mm,
            crown_height_mm=p1.crown_height_mm,
            prosthetic_axis_lps=p1.prosthetic_axis_lps,
            screw_exit_lps_mm=p1.screw_exit_lps_mm,
            restoration_mode=p1.restoration_mode,
            angulation_vs_bone_deg=p1.angulation_vs_bone_deg,
            occlusal_clearance_mm=None,
            draft_ai=False,
        )


# ---------------------------------------------------------------------------
# 7. Topology Verifier & Adversarial Fail-Closed Tests
# ---------------------------------------------------------------------------


def test_verify_watertight_manifold_rejects_all_bad_topologies() -> None:
    v, f = _make_box_mesh()
    assert verify_watertight_manifold(v, f) == pytest.approx(10.0 * 9.0 * 7.5, rel=1e-12)

    # Open mesh (missing face)
    with pytest.raises(VirtualWaxupError, match="open / non-watertight"):
        verify_watertight_manifold(v, f[:-1])

    # Inverted normals (negative volume)
    with pytest.raises(VirtualWaxupError, match="strictly positive"):
        verify_watertight_manifold(v, f[:, [0, 2, 1]])

    # Single flipped triangle (inconsistent winding)
    f_flip = f.copy()
    f_flip[0] = f_flip[0, [0, 2, 1]]
    with pytest.raises(VirtualWaxupError, match="inconsistent|non-manifold"):
        verify_watertight_manifold(v, f_flip)

    # Non-manifold edge (extra triangle sharing edge [0, 1])
    v_nm = np.vstack((v, [[0.0, 0.0, -10.0]]))
    f_nm = np.vstack((f, [[0, 1, 8]]))
    with pytest.raises(VirtualWaxupError, match="non-manifold|open"):
        verify_watertight_manifold(v_nm, f_nm)

    # Pinched vertex / multi-component (two tetrahedra sharing vertex 0)
    vt = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    ft = np.array(
        [
            [0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3],
            [0, 5, 4], [0, 4, 6], [0, 6, 5], [4, 5, 6],
        ],
        dtype=np.int32,
    )
    with pytest.raises(VirtualWaxupError, match="connected|pinched"):
        verify_watertight_manifold(vt, ft)

    # Genus-1 torus (watertight manifold, but Euler == 0 != 2)
    v_tor, f_tor = _make_torus_mesh()
    with pytest.raises(VirtualWaxupError, match="Euler characteristic"):
        verify_watertight_manifold(v_tor, f_tor)

    # Two disconnected closed cubes
    v2, f2 = _make_box_mesh(center=(30.0, 0.0, 0.0))
    with pytest.raises(VirtualWaxupError, match="connected"):
        verify_watertight_manifold(np.vstack((v, v2)), np.vstack((f, f2 + len(v))))

    # Degenerate zero-area triangle (including collinear triangle on large mesh after SE(3) 1000 mm)
    v_deg = v.copy()
    v_deg[1] = 0.5 * (v_deg[0] + v_deg[2])
    with pytest.raises(VirtualWaxupError, match="degenerate"):
        verify_watertight_manifold(v_deg, f)
    v_big, f_big = _make_box_mesh(dims=(100.0, 100.0, 100.0))
    v_big[1] = 0.5 * (v_big[0] + v_big[2])
    rot_b, t_b, _ = _random_se3(7, trans_scale_mm=1000.0)
    with pytest.raises(VirtualWaxupError, match="degenerate"):
        verify_watertight_manifold(_xform_pts(v_big, rot_b, t_b), f_big)

    # Self-intersecting closed genus-0 box (corner pushed through opposite face)
    v_si = v.copy()
    v_si[6] = [0.0, 0.0, -10.0]
    with pytest.raises(VirtualWaxupError, match="self-intersecting"):
        verify_watertight_manifold(v_si, f)
    with pytest.raises(VirtualWaxupError, match="self-intersecting"):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            contralateral_mesh=(v_si, f),
            plane_origin_lps_mm=(0.0, 0.0, 0.0),
            plane_normal_lps=(1.0, 0.0, 0.0),
        )
    with pytest.raises(VirtualWaxupError, match="self-intersecting"):
        compute_prosthetic_target_axis(
            46, v_si, f, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        )

    # Coplanar folded-corner closed genus-0 box
    v_cop = v.copy()
    v_cop[6] = [0.0, 0.0, -3.75]
    with pytest.raises(VirtualWaxupError, match="self-intersecting"):
        verify_watertight_manifold(v_cop, f)

    # Non-finite vertex, out-of-range face, duplicate index, float faces
    v_nan = v.copy()
    v_nan[0, 0] = math.nan
    with pytest.raises(VirtualWaxupError):
        verify_watertight_manifold(v_nan, f)
    f_oob = f.copy()
    f_oob[0, 0] = 99
    with pytest.raises(VirtualWaxupError):
        verify_watertight_manifold(v, f_oob)
    f_dup = f.copy()
    f_dup[0] = [0, 0, 1]
    with pytest.raises(VirtualWaxupError):
        verify_watertight_manifold(v, f_dup)
    with pytest.raises(VirtualWaxupError):
        verify_watertight_manifold(v, f.astype(np.float64))


def test_adversarial_parameters_fail_closed() -> None:
    v_c, f_c = _make_box_mesh(center=(20.0, 0.0, 0.0))
    # Mode A missing plane args
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (-20.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            contralateral_mesh=(v_c, f_c),
        )
    # Collinear buccal and occlusal normals
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 1.0)
        )
    # Arch tangent in buccal-occlusal plane
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (0.0, 1.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
        )
    # Zero vector & NaN & bool inputs
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(46, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(46, (math.nan, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            occlusal_clearance_mm=True,  # type: ignore[arg-type]
        )
    # Negative clearances, invalid scale bounds, height <= clearance
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            target_contact_clearance_mm=-0.1,
        )
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            available_height_mm=0.4, occlusal_clearance_mm=0.5,
        )
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            min_md_scale=1.3, max_md_scale=1.1,
        )
    # Overlapping adjacent teeth
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            mesial_points_lps_mm=np.array([[-4.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            distal_points_lps_mm=np.array([[0.5, 0.0, 0.0], [4.0, 0.0, 0.0]]),
        )
    # Adjacent teeth on the same side
    with pytest.raises(VirtualWaxupError):
        propose_virtual_waxup(
            46, (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
            mesial_points_lps_mm=np.array([[-4.0, 0.0, 0.0]]),
            distal_points_lps_mm=np.array([[-2.0, 0.0, 0.0]]),
        )


# ---------------------------------------------------------------------------
# 8. Python 3.9 AST & Static Safety Audit
# ---------------------------------------------------------------------------


def test_python39_ast_and_static_hygiene() -> None:
    root = Path(__file__).resolve().parents[1]
    forbidden_imports = {
        "urllib", "requests", "httpx", "socket", "http", "ftplib", "smtplib",
        "qt", "PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy",
        "vtk", "vtkmodules", "slicer", "pydicom", "nibabel", "SimpleITK", "subprocess",
    }
    for rel in ("ivn/ai_virtual_waxup.py", "tests/test_s3_ai_8_virtual_waxup.py"):
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel, feature_version=(3, 9))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except found in {rel}:{node.lineno}"
                if (
                    isinstance(node.type, ast.Name)
                    and node.type.id in ("Exception", "BaseException")
                    and len(node.body) == 1
                    and isinstance(node.body[0], ast.Pass)
                ):
                    raise AssertionError(f"Broad except-pass found in {rel}:{node.lineno}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports
