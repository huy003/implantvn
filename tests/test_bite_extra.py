"""Extra independent unit, edge-case, determinism, and adversarial tests for ivn.bite (WP A3-05).

100% SYNTHETIC — NOT patient data.
All thresholds marked ``THAM_SO_MO`` are synthetic test values ONLY.
"""
from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import ivn.bite as bite_mod
from ivn.bite import (
    BiteAlignmentResult,
    BiteConfig,
    BiteError,
    align_bite,
    evaluate_bite_gates,
)
from ivn.frames import apply, assert_rigid
from ivn.geom import phantom_bite as PB
from ivn.mesh_qc import check_mesh, check_units

# THAM_SO_MO: synthetic test thresholds ONLY (NOT clinical values).
_SYNTH_CFG = BiteConfig(
    max_upper_residual_mm=0.35,
    max_lower_residual_mm=0.35,
    max_upper_p95_residual_mm=0.65,
    max_lower_p95_residual_mm=0.65,
    min_overlap_ratio_upper=0.12,
    min_overlap_ratio_lower=0.12,
    inlier_distance_mm=0.80,
    max_scale_deviation=0.03,
    max_interpenetration_mm=0.50,
    min_unit_extent_mm=15.0,
    max_unit_extent_mm=200.0,
)

_NOISY_CFG = dataclasses.replace(
    _SYNTH_CFG,
    max_upper_residual_mm=0.45,
    max_lower_residual_mm=0.45,
    max_upper_p95_residual_mm=0.80,
    max_lower_p95_residual_mm=0.80,
)

_UNILATERAL_CFG = dataclasses.replace(
    _NOISY_CFG,
    min_overlap_ratio_upper=0.08,
    min_overlap_ratio_lower=0.08,
)

_LOOSE_RESIDUAL_CFG = dataclasses.replace(
    _SYNTH_CFG,
    max_upper_residual_mm=5.00,
    max_lower_residual_mm=5.00,
    max_upper_p95_residual_mm=10.00,
    max_lower_p95_residual_mm=10.00,
)


def _rms_tre(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.sum((pred - target) ** 2, axis=1))))


def _make_anchors(
    p: dict[str, Any],
    *,
    upper_in_ios: bool,
    noise_sd_mm: float = 0.25,
    seed: int = 900,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    bv_cbct = p["bite_cbct_vertices_gt"]
    du = cKDTree(p["upper_cbct_vertices"]).query(bv_cbct)[0]
    dl = cKDTree(p["lower_cbct_vertices_gt"]).query(bv_cbct)[0]
    u_idxs = np.flatnonzero(du <= 0.6)
    l_idxs = np.flatnonzero(dl <= 0.6)
    sel_u = u_idxs[np.linspace(0, len(u_idxs) - 1, 4, dtype=int)]
    sel_l = l_idxs[np.linspace(0, len(l_idxs) - 1, 4, dtype=int)]

    rng = np.random.default_rng(seed)
    inv_u = np.linalg.inv(p["gt_T_upper_to_cbct"])
    inv_l = np.linalg.inv(p["gt_T_lower_to_cbct"])
    inv_b = np.linalg.inv(p["gt_T_bite_to_cbct"])

    pts_u_cbct = bv_cbct[sel_u]
    pts_l_cbct = bv_cbct[sel_l]
    u_arch_pts = apply(inv_u, pts_u_cbct) if upper_in_ios else pts_u_cbct.copy()

    anc_u = (
        apply(inv_b, pts_u_cbct) + rng.normal(0.0, noise_sd_mm, size=(4, 3)),
        u_arch_pts + rng.normal(0.0, noise_sd_mm, size=(4, 3)),
    )
    anc_l = (
        apply(inv_b, pts_l_cbct) + rng.normal(0.0, noise_sd_mm, size=(4, 3)),
        apply(inv_l, pts_l_cbct) + rng.normal(0.0, noise_sd_mm, size=(4, 3)),
    )
    return anc_u, anc_l


def _open_gingival_caps(vertices: np.ndarray, faces: np.ndarray, *, keep_upper: bool) -> tuple[np.ndarray, np.ndarray]:
    """Remove gingival cap triangles so each tooth becomes a valid 2-manifold open shell."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    tri_n = np.cross(v1 - v0, v2 - v0)
    tri_n /= np.linalg.norm(tri_n, axis=1, keepdims=True)
    # Upper arch gingival caps face +Z (superior); lower arch gingival caps face -Z (inferior)
    if keep_upper:
        keep = tri_n[:, 2] < 0.70
    else:
        keep = tri_n[:, 2] > -0.70
    return vertices.copy(), faces[keep].copy()


# ===========================================================================
# 1. Multi-seed oblique poses (including 180-deg flips) & strict determinism
# ===========================================================================


@pytest.mark.parametrize(
    ("upper_rot", "lower_rot", "bite_rot", "crop_mode", "seed"),
    [
        ((27.0, -34.0, 141.0), (179.0, 5.0, -175.0), (-165.0, 82.0, 178.0), "bilateral", 41),
        ((-31.0, 18.0, -96.0), (-122.0, -68.0, 154.0), (133.0, -49.0, -162.0), "unilateral", 42),
    ],
)
def test_oblique_180deg_poses_with_upper_transform_and_determinism(
    upper_rot: tuple[float, float, float],
    lower_rot: tuple[float, float, float],
    bite_rot: tuple[float, float, float],
    crop_mode: str,
    seed: int,
) -> None:
    """Verify extreme oblique 180-deg poses + T_upper_to_cbct align accurately and deterministically."""
    p = PB.make_bite_phantom(
        upper_rotation_deg=upper_rot,
        upper_translation_mm=(-14.5, 22.0, -9.5),
        lower_rotation_deg=lower_rot,
        lower_translation_mm=(41.0, -33.5, 26.0),
        bite_rotation_deg=bite_rot,
        bite_translation_mm=(-29.0, -18.0, 37.5),
        bite_noise_sd_mm=0.08,
        arch_noise_sd_mm=0.02,
        bite_crop_mode=crop_mode,
        occlusal_gap_mm=0.40,
        seed=seed,
    )
    cfg = _UNILATERAL_CFG if crop_mode == "unilateral" else _NOISY_CFG

    res1 = align_bite(
        p["upper_ios_vertices"],
        p["upper_ios_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        T_upper_to_cbct=p["gt_T_upper_to_cbct"],
        config=cfg,
    )
    res2 = align_bite(
        p["upper_ios_vertices"],
        p["upper_ios_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        T_upper_to_cbct=p["gt_T_upper_to_cbct"],
        config=cfg,
    )

    assert isinstance(res1, BiteAlignmentResult)
    assert res1.passed is True
    assert res1.reasons == ()
    assert res1.frame == "CBCT_LPS"
    assert res1.review_status == "draft_ai"
    assert_rigid(res1.T_lower_to_cbct, name="oblique_T_lower")
    assert_rigid(res1.T_bite_to_cbct, name="oblique_T_bite")

    # Bit-for-bit determinism across repeated invocations
    assert np.array_equal(res1.T_lower_to_cbct, res2.T_lower_to_cbct)
    assert np.array_equal(res1.T_bite_to_cbct, res2.T_bite_to_cbct)
    assert res1.provenance == res2.provenance

    lower_tre = _rms_tre(apply(res1.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"])
    bite_tre = _rms_tre(apply(res1.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"])
    assert lower_tre <= 0.35
    assert bite_tre <= 0.25
    assert res1.occlusal_clearance_mm is not None and res1.occlusal_clearance_mm == pytest.approx(0.40, abs=0.20)
    assert res1.provenance["upper_input_frame"] == "ios_upper"
    assert res1.provenance["occlusal_distance_method"] == "crown_sdf"


# ===========================================================================
# 2. Adversarial probes: subtle scale, loose-config mirror, single-arch, collision
# ===========================================================================


@pytest.mark.parametrize("factor", [1.06, 0.94, 1.15, 0.85])
def test_adversarial_subtle_and_gross_lower_scale_fail_closed(factor: float) -> None:
    """Subtle (6%) and gross (15%) isotropic scale distortions MUST fail closed."""
    p = PB.make_bite_phantom(lower_scale_factor=factor, seed=51)
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=_SYNTH_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name=f"scale_{factor}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"scale_{factor}_T_bite")
    assert res.passed is False
    assert len(res.reasons) >= 1
    assert res.review_status == "draft_ai"


@pytest.mark.parametrize("scenario", ["reflect_lower", "reflect_bite"])
def test_adversarial_mirror_detected_even_under_loose_residual_config(scenario: str) -> None:
    """Chiral reflection (det=-1) MUST fail closed on det_rotation even with loose residual gates."""
    p = PB.make_adversarial_bite_phantom(scenario, seed=52)
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=_LOOSE_RESIDUAL_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name=f"{scenario}_loose_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"{scenario}_loose_T_bite")
    assert res.passed is False
    assert res.det_rotation_lower < 0.0 or res.det_rotation_bite < 0.0
    assert ("det_rotation_lower" in res.reasons) or ("det_rotation_bite" in res.reasons)
    if scenario == "reflect_bite":
        assert res.det_rotation_bite < -0.99
        assert res.det_rotation_lower < -0.99


@pytest.mark.parametrize("seed", [0, 23, 889])
def test_a305r_reflect_upper_under_loose_residual_config_fails_with_det_minus_one(seed: int) -> None:
    """A3-05R Blocker 1a: Reflected upper arch MUST fail with det_rotation_bite == -1.0 under LOOSE_RES."""
    p = PB.make_clean_bite_phantom(seed=seed)
    uv_ref = p["upper_cbct_vertices"] * np.array([-1.0, 1.0, 1.0], dtype=np.float64)
    uf_ref = p["upper_cbct_faces"][:, [0, 2, 1]]
    res = align_bite(
        uv_ref,
        uf_ref,
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=_LOOSE_RESIDUAL_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name=f"refl_upper_{seed}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"refl_upper_{seed}_T_bite")
    assert res.passed is False
    assert res.det_rotation_bite < -0.99
    assert "det_rotation_bite" in res.reasons


def test_a305r_three_anchor_planar_reflect_lower_fails_with_det_minus_one() -> None:
    """A3-05R Blocker 1b: 3-point planar anchors on reflect_lower MUST still trigger surface chirality."""
    p = PB.make_adversarial_bite_phantom("reflect_lower", seed=61)
    bv_cbct = p["bite_cbct_vertices_gt"]
    dl = cKDTree(p["lower_cbct_vertices_gt"]).query(bv_cbct)[0]
    l_idx = np.flatnonzero(dl <= 0.6)
    sel = l_idx[np.linspace(0, len(l_idx) - 1, 3, dtype=int)]
    inv_b = np.linalg.inv(p["gt_T_bite_to_cbct"])
    inv_l = np.linalg.inv(p["gt_T_lower_to_cbct"])
    anc_b = apply(inv_b, bv_cbct[sel])
    anc_l = apply(inv_l, bv_cbct[sel]) * np.array([-1.0, 1.0, 1.0], dtype=np.float64)

    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        bite_anchors_lower=(anc_b, anc_l),
        config=_LOOSE_RESIDUAL_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name="planar_3anc_refl_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="planar_3anc_refl_T_bite")
    assert res.passed is False
    assert res.det_rotation_lower < -0.99
    assert "det_rotation_lower" in res.reasons


@pytest.mark.parametrize("factor", [1.06, 0.94])
def test_a305r_subtle_isotropic_scale_fails_under_loose_residual_config(factor: float) -> None:
    """A3-05R Blocker 2a: 1.06x / 0.94x lower scale MUST fail closed even under LOOSE_RES."""
    p = PB.make_bite_phantom(lower_scale_factor=factor, seed=22)
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=_LOOSE_RESIDUAL_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name=f"loose_scale_{factor}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"loose_scale_{factor}_T_bite")
    assert res.passed is False
    assert "estimated_scale_lower" in res.reasons


@pytest.mark.parametrize("which", ["lower", "bite"])
def test_a305r_anisotropic_stretch_fails_under_loose_residual_config(which: str) -> None:
    """A3-05R Blocker 2b: Anisotropic (1.0, 1.12, 1.0) stretch on lower or bite MUST fail under LOOSE_RES."""
    p = PB.make_clean_bite_phantom(seed=22)
    aniso = np.array([1.0, 1.12, 1.0], dtype=np.float64)
    if which == "lower":
        p["lower_ios_vertices"] = apply(
            np.linalg.inv(p["gt_T_lower_to_cbct"]), p["lower_cbct_vertices_gt"] * aniso
        )
    else:
        p["bite_ios_vertices"] = apply(
            np.linalg.inv(p["gt_T_bite_to_cbct"]), p["bite_cbct_vertices_gt"] * aniso
        )
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=_LOOSE_RESIDUAL_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name=f"aniso_{which}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"aniso_{which}_T_bite")
    assert res.passed is False
    assert ("estimated_scale_lower" in res.reasons) or ("estimated_scale_upper" in res.reasons)


def test_a305r_shifted_rotated_world_frame_unilateral_se3_equivariance() -> None:
    """A3-05R Blocker 3: Unilateral seed=999 in shifted (+500, -400, +300) mm CBCT world frame."""
    p = PB.make_bite_phantom(bite_crop_mode="unilateral", occlusal_gap_mm=0.25, seed=999)
    world_mat = np.eye(4, dtype=np.float64)
    world_mat[:3, :3] = Rotation.from_euler("xyz", (-112.0, 48.0, -79.0), degrees=True).as_matrix()
    world_mat[:3, 3] = np.array([500.0, -400.0, 300.0], dtype=np.float64)
    assert_rigid(world_mat, name="shifted_world")

    uv_world = apply(world_mat, p["upper_cbct_vertices"])
    eval_l_world = apply(world_mat, p["eval_points_lower_cbct"])
    res = align_bite(
        uv_world,
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=_UNILATERAL_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name="world999_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="world999_T_bite")
    assert res.passed is True
    assert res.reasons == ()
    l_tre = _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), eval_l_world)
    assert l_tre < 1e-6
    assert res.occlusal_clearance_mm is not None
    assert res.occlusal_clearance_mm == pytest.approx(0.25, abs=1e-4)


def test_a305r_object_dtype_and_python_list_bool_elements_raise_bite_error() -> None:
    """A3-05R Should-Fix: Bool elements inside object arrays or Python lists MUST raise BiteError."""
    p = PB.make_clean_bite_phantom(seed=62)
    u_v, u_f = p["upper_cbct_vertices"], p["upper_cbct_faces"]
    l_v, l_f = p["lower_ios_vertices"], p["lower_ios_faces"]
    b_v, b_f = p["bite_ios_vertices"], p["bite_ios_faces"]

    u_v_obj = u_v.astype(object)
    u_v_obj[0, 0] = True
    with pytest.raises(BiteError):
        align_bite(u_v_obj, u_f, l_v, l_f, b_v, b_f, config=_SYNTH_CFG)

    l_f_obj = l_f.astype(object)
    l_f_obj[0, 0] = False
    with pytest.raises(BiteError):
        align_bite(u_v, u_f, l_v, l_f_obj, b_v, b_f, config=_SYNTH_CFG)

    b_v_list = b_v.tolist()
    b_v_list[0][1] = True
    with pytest.raises(BiteError):
        align_bite(u_v, u_f, l_v, l_f, b_v_list, b_f, config=_SYNTH_CFG)  # type: ignore[arg-type]

    t_list_bool = [
        [True, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    with pytest.raises(BiteError):
        align_bite(
            u_v,
            u_f,
            l_v,
            l_f,
            b_v,
            b_f,
            T_upper_to_cbct=t_list_bool,  # type: ignore[arg-type]
            config=_SYNTH_CFG,
        )


def test_adversarial_single_arch_reports_zero_missing_arch_overlap() -> None:
    """Single-arch-only bite scans MUST yield 0.0 overlap on the missing arch and fail closed."""
    p_u = PB.make_adversarial_bite_phantom("upper_only_bite", seed=53)
    res_u = align_bite(
        p_u["upper_cbct_vertices"],
        p_u["upper_cbct_faces"],
        p_u["lower_ios_vertices"],
        p_u["lower_ios_faces"],
        p_u["bite_ios_vertices"],
        p_u["bite_ios_faces"],
        config=_SYNTH_CFG,
    )
    assert res_u.passed is False
    assert res_u.lower_overlap_ratio == 0.0
    assert "lower_overlap_ratio" in res_u.reasons

    p_l = PB.make_adversarial_bite_phantom("lower_only_bite", seed=54)
    res_l = align_bite(
        p_l["upper_cbct_vertices"],
        p_l["upper_cbct_faces"],
        p_l["lower_ios_vertices"],
        p_l["lower_ios_faces"],
        p_l["bite_ios_vertices"],
        p_l["bite_ios_faces"],
        config=_SYNTH_CFG,
    )
    assert res_l.passed is False
    assert res_l.upper_overlap_ratio is not None and res_l.upper_overlap_ratio < 0.02
    assert "upper_overlap_ratio" in res_l.reasons


def test_adversarial_moderate_interpenetration_fails_closed() -> None:
    """A -0.80 mm occlusal collision MUST fail closed on interpenetration_mm despite tight bite fit."""
    p = PB.make_bite_phantom(occlusal_gap_mm=-0.80, seed=55)
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=_SYNTH_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name="pen08_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="pen08_T_bite")
    assert res.passed is False
    assert "interpenetration_mm" in res.reasons
    assert res.interpenetration_mm is not None and res.interpenetration_mm > 0.60
    assert res.occlusal_clearance_mm is not None and res.occlusal_clearance_mm < -0.60


# ===========================================================================
# 3. Optional anchors: partial-side, reflected, collinear, non-tuple
# ===========================================================================


@pytest.mark.parametrize("mode", ["upper_only_anc", "lower_only_anc", "both_anc"])
def test_optional_anchors_modes_with_non_identity_upper_transform(mode: str) -> None:
    """Verify upper-only, lower-only, and dual optional anchor initialization with T_upper_to_cbct."""
    p = PB.make_bite_phantom(
        upper_rotation_deg=(-22.0, 17.0, -51.0),
        upper_translation_mm=(-12.0, 19.0, 8.5),
        lower_rotation_deg=(61.0, -38.0, 134.0),
        lower_translation_mm=(29.0, -21.0, -17.0),
        bite_rotation_deg=(-72.0, 41.0, 96.0),
        bite_translation_mm=(14.0, 26.0, -22.0),
        bite_noise_sd_mm=0.08,
        arch_noise_sd_mm=0.02,
        occlusal_gap_mm=0.25,
        seed=60,
    )
    anc_u, anc_l = _make_anchors(p, upper_in_ios=True, noise_sd_mm=0.30, seed=600)
    kw: dict[str, Any] = {
        "T_upper_to_cbct": p["gt_T_upper_to_cbct"],
        "config": _NOISY_CFG,
    }
    if mode in ("upper_only_anc", "both_anc"):
        kw["bite_anchors_upper"] = anc_u
    if mode in ("lower_only_anc", "both_anc"):
        kw["bite_anchors_lower"] = anc_l

    res = align_bite(
        p["upper_ios_vertices"],
        p["upper_ios_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        **kw,
    )
    assert res.passed is True
    assert res.reasons == ()
    assert_rigid(res.T_lower_to_cbct, name=f"{mode}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"{mode}_T_bite")
    assert _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"]) <= 0.25
    assert _rms_tre(apply(res.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"]) <= 0.25


def test_optional_anchors_validation_collinear_list_and_reflected() -> None:
    """Collinear or list anchors raise BiteError; reflected anchors fail closed with det=-1."""
    p = PB.make_clean_bite_phantom(seed=61)
    u_v, u_f = p["upper_cbct_vertices"], p["upper_cbct_faces"]
    l_v, l_f = p["lower_ios_vertices"], p["lower_ios_faces"]
    b_v, b_f = p["bite_ios_vertices"], p["bite_ios_faces"]

    collinear = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float64)
    non_col = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float64)

    with pytest.raises(BiteError):
        align_bite(u_v, u_f, l_v, l_f, b_v, b_f, bite_anchors_upper=(collinear, non_col), config=_SYNTH_CFG)
    with pytest.raises(BiteError):
        align_bite(u_v, u_f, l_v, l_f, b_v, b_f, bite_anchors_lower=(non_col, collinear), config=_SYNTH_CFG)
    # Non-tuple (list) rejected
    with pytest.raises(BiteError):
        align_bite(
            u_v,
            u_f,
            l_v,
            l_f,
            b_v,
            b_f,
            bite_anchors_upper=[non_col, non_col],  # type: ignore[arg-type]
            config=_SYNTH_CFG,
        )

    # Reflected anchor pair -> fails closed on det_rotation_bite with rigid matrix returned
    anc_u, anc_l = _make_anchors(p, upper_in_ios=False, noise_sd_mm=0.0, seed=610)
    mirror_pts = anc_u[1].copy()
    mirror_pts[:, 0] = -mirror_pts[:, 0]
    res_ref = align_bite(
        u_v,
        u_f,
        l_v,
        l_f,
        b_v,
        b_f,
        bite_anchors_upper=(anc_u[0], mirror_pts),
        bite_anchors_lower=anc_l,
        config=_SYNTH_CFG,
    )
    assert_rigid(res_ref.T_bite_to_cbct, name="ref_anc_T_bite")
    assert_rigid(res_ref.T_lower_to_cbct, name="ref_anc_T_lower")
    assert res_ref.passed is False
    assert res_ref.det_rotation_bite < -0.99
    assert "det_rotation_bite" in res_ref.reasons


# ===========================================================================
# 4. Open IOS shell fallback for occlusal clearance & interpenetration
# ===========================================================================


def test_open_ios_shell_occlusal_clearance_and_interpenetration_fallback() -> None:
    """Open (non-watertight) 2-manifold IOS shells use opposing-normal fallback accurately."""
    p_gap = PB.make_clean_bite_phantom(occlusal_gap_mm=0.80, seed=70)
    u_v_open, u_f_open = _open_gingival_caps(
        p_gap["upper_cbct_vertices"], p_gap["upper_cbct_faces"], keep_upper=True
    )
    l_v_open, l_f_open = _open_gingival_caps(
        p_gap["lower_ios_vertices"], p_gap["lower_ios_faces"], keep_upper=False
    )
    assert check_mesh(u_v_open, u_f_open)["ok"] is True
    assert check_mesh(l_v_open, l_f_open)["ok"] is True
    assert check_units(u_v_open, min_extent_mm=15.0, max_extent_mm=200.0) == "mm"

    res_gap = align_bite(
        u_v_open,
        u_f_open,
        l_v_open,
        l_f_open,
        p_gap["bite_ios_vertices"],
        p_gap["bite_ios_faces"],
        config=_SYNTH_CFG,
    )
    assert res_gap.passed is True
    assert res_gap.provenance["occlusal_distance_method"] == "open_shell_normal"
    assert res_gap.interpenetration_mm == pytest.approx(0.0, abs=1e-6)
    assert res_gap.occlusal_clearance_mm is not None
    assert res_gap.occlusal_clearance_mm == pytest.approx(0.80, abs=0.10)

    p_pen = PB.make_clean_bite_phantom(occlusal_gap_mm=-1.20, seed=71)
    u_vp, u_fp = _open_gingival_caps(
        p_pen["upper_cbct_vertices"], p_pen["upper_cbct_faces"], keep_upper=True
    )
    l_vp, l_fp = _open_gingival_caps(
        p_pen["lower_ios_vertices"], p_pen["lower_ios_faces"], keep_upper=False
    )
    res_pen = align_bite(
        u_vp,
        u_fp,
        l_vp,
        l_fp,
        p_pen["bite_ios_vertices"],
        p_pen["bite_ios_faces"],
        config=_SYNTH_CFG,
    )
    assert res_pen.passed is False
    assert res_pen.provenance["occlusal_distance_method"] == "open_shell_normal"
    assert "interpenetration_mm" in res_pen.reasons
    assert res_pen.interpenetration_mm is not None and res_pen.interpenetration_mm > 0.50


# ===========================================================================
# 5. evaluate_bite_gates exact boundaries, 0-d numpy bool, and AST hygiene
# ===========================================================================


def test_evaluate_bite_gates_exact_boundaries_and_numpy_0d_bool() -> None:
    """Verify exact equality passes, tiny exceedance fails, and 0-d np.array(True) is rejected."""
    # Use binary-exact scale tolerance (0.0625 = 1/16) to test exact boundary without IEEE-754 ULP drift
    cfg_exact = dataclasses.replace(_SYNTH_CFG, max_scale_deviation=0.0625)
    exact_boundary = dict(
        config=cfg_exact,
        upper_residual_mm=cfg_exact.max_upper_residual_mm,
        lower_residual_mm=cfg_exact.max_lower_residual_mm,
        upper_p95_residual_mm=cfg_exact.max_upper_p95_residual_mm,
        lower_p95_residual_mm=cfg_exact.max_lower_p95_residual_mm,
        upper_overlap_ratio=cfg_exact.min_overlap_ratio_upper,
        lower_overlap_ratio=1.0,
        estimated_scale_upper=1.0 + cfg_exact.max_scale_deviation,
        estimated_scale_lower=1.0 / (1.0 + cfg_exact.max_scale_deviation),
        det_rotation_lower=1.0 + 5e-5,
        det_rotation_bite=1.0 - 5e-5,
        interpenetration_mm=cfg_exact.max_interpenetration_mm,
    )
    passed, reasons = evaluate_bite_gates(**exact_boundary)
    assert passed is True
    assert reasons == ()

    # Just outside each boundary MUST fail with the matching gate name
    eps = 1e-6
    exceeds = [
        ("upper_residual_mm", cfg_exact.max_upper_residual_mm + eps),
        ("lower_residual_mm", cfg_exact.max_lower_residual_mm + eps),
        ("upper_p95_residual_mm", cfg_exact.max_upper_p95_residual_mm + eps),
        ("lower_p95_residual_mm", cfg_exact.max_lower_p95_residual_mm + eps),
        ("upper_overlap_ratio", cfg_exact.min_overlap_ratio_upper - eps),
        ("lower_overlap_ratio", cfg_exact.min_overlap_ratio_lower - eps),
        ("estimated_scale_upper", 1.0 + cfg_exact.max_scale_deviation + 1e-5),
        ("estimated_scale_lower", 1.0 / (1.0 + cfg_exact.max_scale_deviation + 1e-5)),
        ("det_rotation_lower", 1.0 + 2e-4),
        ("det_rotation_bite", 1.0 - 2e-4),
        ("interpenetration_mm", cfg_exact.max_interpenetration_mm + eps),
    ]
    for key, val in exceeds:
        kw = dict(exact_boundary)
        kw[key] = val
        p_out, r_out = evaluate_bite_gates(**kw)
        assert p_out is False
        assert key in r_out

    # 0-d numpy bool array rejected on every metric & in BiteConfig
    np_bool_true = np.array(True)
    for key in (
        "upper_residual_mm",
        "lower_residual_mm",
        "upper_p95_residual_mm",
        "lower_p95_residual_mm",
        "upper_overlap_ratio",
        "lower_overlap_ratio",
        "estimated_scale_upper",
        "estimated_scale_lower",
        "det_rotation_lower",
        "det_rotation_bite",
        "interpenetration_mm",
    ):
        kw = dict(exact_boundary)
        kw[key] = np_bool_true  # type: ignore[assignment]
        p_out, r_out = evaluate_bite_gates(**kw)
        assert p_out is False
        assert key in r_out

    bad_cfg = dataclasses.replace(cfg_exact, max_upper_residual_mm=np_bool_true)  # type: ignore[arg-type]
    with pytest.raises(BiteError):
        evaluate_bite_gates(**{**exact_boundary, "config": bad_cfg})


def test_bite_module_py39_ast_and_no_lps_sign_flips() -> None:
    """Verify ivn/bite.py parses cleanly under Python 3.9 AST and has zero ad-hoc LPS sign flips in code."""
    src_path = Path(bite_mod.__file__)  # type: ignore[arg-type]
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(src_path), feature_version=(3, 9))
    # Verify no executable AST calls np.diag([-1, ...]) or multiplies coordinates by -1
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "diag":
            raise AssertionError("ivn/bite.py must not construct diag() sign-flip matrices")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            for operand in (node.left, node.right):
                if (
                    isinstance(operand, ast.UnaryOp)
                    and isinstance(operand.op, ast.USub)
                    and isinstance(operand.operand, ast.Constant)
                    and operand.operand.value in (1, 1.0)
                ):
                    raise AssertionError("ivn/bite.py must not multiply values by -1 outside ivn.frames")


# ===========================================================================
# 6. A3-05 FIX: Cross-platform global pose robustness, seed sweep 0-39,
#    1e-9 mm perturbation & vertex/face permutation invariance
# ===========================================================================


def _permute_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a topologically identical mesh with randomly permuted vertices and faces."""
    v_perm = rng.permutation(len(vertices))
    inv_v = np.empty_like(v_perm)
    inv_v[v_perm] = np.arange(len(vertices), dtype=v_perm.dtype)
    f_perm = rng.permutation(len(faces))
    return vertices[v_perm].copy(), inv_v[faces[f_perm]].copy()


def test_a305_fix_fps_and_dense_samples_unique_and_permutation_invariant() -> None:
    """Verify _fps_indices is permutation-invariant and _dense_surface_samples has zero duplicate points."""
    from ivn.crown import _MeshQueryAccel
    from ivn.reg import _compute_vertex_normals

    p = PB.make_noisy_bite_phantom(bite_noise_sd_mm=0.15, arch_noise_sd_mm=0.03, seed=2)
    uv, uf = p["upper_cbct_vertices"], p["upper_cbct_faces"]
    bv, bf = p["bite_ios_vertices"], p["bite_ios_faces"]
    rng = np.random.default_rng(3052026)

    # 1. FPS geometric point sequence MUST match identically under random vertex permutation
    bv_p, _ = _permute_mesh(bv, bf, rng)
    idx_orig = bite_mod._fps_indices(bv, 200)
    idx_perm = bite_mod._fps_indices(bv_p, 200)
    assert np.allclose(bv[idx_orig], bv_p[idx_perm], atol=1e-12)

    # 2. _dense_surface_samples MUST have strictly unique 3D sample points (no duplicate edge midpoints)
    un = _compute_vertex_normals(uv, uf)
    ua = _MeshQueryAccel(uv, uf)
    dpts, dnrm = bite_mod._dense_surface_samples(uv, uf, un, ua)
    nn2, _ = cKDTree(dpts).query(dpts, k=2)
    assert float(np.min(nn2[:, 1])) > 1e-6

    # 3. Permuting vertices + faces produces the exact same dense sample set and normals
    uv_p, uf_p = _permute_mesh(uv, uf, rng)
    un_p = _compute_vertex_normals(uv_p, uf_p)
    ua_p = _MeshQueryAccel(uv_p, uf_p)
    dpts_p, dnrm_p = bite_mod._dense_surface_samples(uv_p, uf_p, un_p, ua_p)
    assert dpts_p.shape == dpts.shape
    dists, match_idx = cKDTree(dpts).query(dpts_p, k=1)
    assert float(np.max(dists)) < 1e-12
    assert float(np.min(np.einsum("ij,ij->i", dnrm_p, dnrm[match_idx]))) > 1.0 - 1e-12


@pytest.mark.parametrize("seed", [2, 3, 0, 18])
def test_a305_fix_perturbation_1e9_and_vertex_face_permutation_invariance(seed: int) -> None:
    """A3-05 FIX: 1e-9 mm vertex noise + random vertex/face permutations yield identical pass and lTRE delta <= 1e-3 mm."""
    p = PB.make_noisy_bite_phantom(
        bite_noise_sd_mm=0.15,
        arch_noise_sd_mm=0.03,
        bite_crop_mode="bilateral",
        occlusal_gap_mm=0.25,
        seed=seed,
    )
    res_base = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        p["bite_ios_vertices"],
        p["bite_ios_faces"],
        config=_NOISY_CFG,
    )
    assert res_base.passed is True
    assert res_base.reasons == ()
    ltre_base = _rms_tre(apply(res_base.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"])
    btre_base = _rms_tre(apply(res_base.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"])
    assert ltre_base <= 0.40

    rng = np.random.default_rng(10_000 + seed)
    n_trials = 2 if seed == 2 else 1
    for trial in range(n_trials):
        uv_p, uf_p = _permute_mesh(p["upper_cbct_vertices"], p["upper_cbct_faces"], rng)
        lv_j = p["lower_ios_vertices"] + rng.normal(0.0, 1e-9, size=p["lower_ios_vertices"].shape)
        bv_j = p["bite_ios_vertices"] + rng.uniform(-1e-9, 1e-9, size=p["bite_ios_vertices"].shape)
        lv_p, lf_p = _permute_mesh(lv_j, p["lower_ios_faces"], rng)
        bv_p, bf_p = _permute_mesh(bv_j, p["bite_ios_faces"], rng)

        res_pert = align_bite(
            uv_p,
            uf_p,
            lv_p,
            lf_p,
            bv_p,
            bf_p,
            config=_NOISY_CFG,
        )
        assert_rigid(res_pert.T_lower_to_cbct, name=f"pert_s{seed}_t{trial}_T_lower")
        assert_rigid(res_pert.T_bite_to_cbct, name=f"pert_s{seed}_t{trial}_T_bite")
        assert res_pert.passed == res_base.passed
        assert res_pert.reasons == res_base.reasons == ()

        ltre_pert = _rms_tre(apply(res_pert.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"])
        btre_pert = _rms_tre(apply(res_pert.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"])
        assert abs(ltre_pert - ltre_base) <= 1e-3
        assert abs(btre_pert - btre_base) <= 1e-3


def test_a305_fix_perturbation_and_permutation_preserves_fail_closed() -> None:
    """A3-05 FIX: 1e-9 mm noise + vertex/face permutations preserve fail-closed rejection on mirror & scale."""
    rng = np.random.default_rng(20_502)

    p_ref = PB.make_adversarial_bite_phantom("reflect_lower", seed=52)
    uv_p, uf_p = _permute_mesh(p_ref["upper_cbct_vertices"], p_ref["upper_cbct_faces"], rng)
    lv_p, lf_p = _permute_mesh(
        p_ref["lower_ios_vertices"] + rng.normal(0.0, 1e-9, size=p_ref["lower_ios_vertices"].shape),
        p_ref["lower_ios_faces"],
        rng,
    )
    bv_p, bf_p = _permute_mesh(
        p_ref["bite_ios_vertices"] + rng.uniform(-1e-9, 1e-9, size=p_ref["bite_ios_vertices"].shape),
        p_ref["bite_ios_faces"],
        rng,
    )
    res_ref = align_bite(uv_p, uf_p, lv_p, lf_p, bv_p, bf_p, config=_LOOSE_RESIDUAL_CFG)
    assert_rigid(res_ref.T_lower_to_cbct, name="pert_refl_T_lower")
    assert_rigid(res_ref.T_bite_to_cbct, name="pert_refl_T_bite")
    assert res_ref.passed is False
    assert res_ref.det_rotation_lower < -0.99
    assert "det_rotation_lower" in res_ref.reasons

    p_sc = PB.make_bite_phantom(lower_scale_factor=1.06, seed=22)
    uv_s, uf_s = _permute_mesh(p_sc["upper_cbct_vertices"], p_sc["upper_cbct_faces"], rng)
    lv_s, lf_s = _permute_mesh(
        p_sc["lower_ios_vertices"] + rng.normal(0.0, 1e-9, size=p_sc["lower_ios_vertices"].shape),
        p_sc["lower_ios_faces"],
        rng,
    )
    bv_s, bf_s = _permute_mesh(
        p_sc["bite_ios_vertices"] + rng.uniform(-1e-9, 1e-9, size=p_sc["bite_ios_vertices"].shape),
        p_sc["bite_ios_faces"],
        rng,
    )
    res_sc = align_bite(uv_s, uf_s, lv_s, lf_s, bv_s, bf_s, config=_LOOSE_RESIDUAL_CFG)
    assert_rigid(res_sc.T_lower_to_cbct, name="pert_scale_T_lower")
    assert_rigid(res_sc.T_bite_to_cbct, name="pert_scale_T_bite")
    assert res_sc.passed is False
    assert "estimated_scale_lower" in res_sc.reasons


def test_a305_fix_noisy_bilateral_seed_sweep_0_to_39() -> None:
    """A3-05 FIX: 40-seed sweep (0-39) on noisy 0.15 mm bilateral phantom MUST pass 40/40 within contract lTRE."""
    for seed in range(40):
        p = PB.make_noisy_bite_phantom(
            bite_noise_sd_mm=0.15,
            arch_noise_sd_mm=0.03,
            bite_crop_mode="bilateral",
            occlusal_gap_mm=0.25,
            seed=seed,
        )
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            p["lower_ios_vertices"],
            p["lower_ios_faces"],
            p["bite_ios_vertices"],
            p["bite_ios_faces"],
            config=_NOISY_CFG,
        )
        assert_rigid(res.T_lower_to_cbct, name=f"sweep_{seed}_T_lower")
        assert_rigid(res.T_bite_to_cbct, name=f"sweep_{seed}_T_bite")
        assert res.passed is True, f"seed={seed} failed: reasons={res.reasons}, u={res.upper_residual_mm}, l={res.lower_residual_mm}"
        assert res.reasons == ()
        assert res.review_status == "draft_ai"
        lower_tre = _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"])
        assert lower_tre <= 0.40, f"seed={seed} lTRE={lower_tre:.4f} mm exceeded contract limit 0.40 mm"
        assert res.occlusal_clearance_mm is not None
        assert res.occlusal_clearance_mm == pytest.approx(0.25, abs=0.20)


# ===========================================================================
# 7. A3-07F: 2-tooth left/right buccal crop pose ambiguity & 3-axis anisotropic scale
# ===========================================================================


def _slice_bite_patches(
    bite_vertices: np.ndarray,
    bite_faces: np.ndarray,
    patch_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract selected buccal tooth patches from a bilateral phantom bite mesh."""
    n_patch_v = 11 * 9
    n_patch_f = 10 * 8 * 2
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0
    for pid in patch_indices:
        verts_list.append(bite_vertices[pid * n_patch_v : (pid + 1) * n_patch_v])
        faces_list.append(bite_faces[pid * n_patch_f : (pid + 1) * n_patch_f] - pid * n_patch_v + v_off)
        v_off += n_patch_v
    return np.vstack(verts_list).copy(), np.vstack(faces_list).copy()


@pytest.mark.parametrize(
    ("side_label", "patch_ids", "missing_lower", "noise_sd", "seed", "expect_ambiguous"),
    [
        ("left_2u2l_clean_s0", [8, 9, 17, 18], (1,), 0.0, 0, True),
        ("left_2u2l_noisy_s1", [8, 9, 17, 18], (1,), 0.10, 1, True),
        ("right_2u2l_adj_clean_s0", [0, 1, 10, 11], (), 0.0, 0, True),
        ("right_2u2l_adj_noisy_s0", [0, 1, 10, 11], (), 0.10, 0, True),
        ("right_2u2l_gap_clean_s0", [0, 2, 10, 11], (1,), 0.0, 0, False),
    ],
)
def test_a307f_two_tooth_left_and_right_buccal_crops_never_false_pass(
    side_label: str,
    patch_ids: list[int],
    missing_lower: tuple[int, ...],
    noise_sd: float,
    seed: int,
    expect_ambiguous: bool,
) -> None:
    """A3-07F: 2-tooth left & right molar crops MUST fail closed (ambiguous_pose) or recover exact pose."""
    p = PB.make_bite_phantom(
        bite_noise_sd_mm=noise_sd,
        arch_noise_sd_mm=0.02 if noise_sd > 0.0 else 0.0,
        missing_lower_teeth=missing_lower,
        occlusal_gap_mm=0.25,
        seed=seed,
    )
    bv, bf = _slice_bite_patches(p["bite_ios_vertices"], p["bite_ios_faces"], patch_ids)
    res = align_bite(
        p["upper_cbct_vertices"],
        p["upper_cbct_faces"],
        p["lower_ios_vertices"],
        p["lower_ios_faces"],
        bv,
        bf,
        config=_UNILATERAL_CFG,
    )
    assert_rigid(res.T_lower_to_cbct, name=f"{side_label}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"{side_label}_T_bite")
    assert res.frame == "CBCT_LPS"
    assert res.review_status == "draft_ai"

    lower_tre = _rms_tre(apply(res.T_lower_to_cbct, p["eval_points_lower_ios"]), p["eval_points_lower_cbct"])
    bite_tre = _rms_tre(apply(res.T_bite_to_cbct, p["eval_points_bite_ios"]), p["eval_points_bite_cbct"])
    if expect_ambiguous:
        assert res.passed is False, f"{side_label}: expected fail-closed, got passed=True (lTRE={lower_tre:.3f}mm)"
        assert "ambiguous_pose" in res.reasons
        assert res.provenance.get("pose_ambiguous") is True
    elif res.passed:
        assert res.reasons == ()
        assert lower_tre <= 0.40
        assert bite_tre <= 0.40
        assert res.occlusal_clearance_mm is not None
        assert res.occlusal_clearance_mm == pytest.approx(0.25, abs=0.20)
    else:
        assert len(res.reasons) >= 1


@pytest.mark.parametrize(
    "scale_vec",
    [
        (1.03, 0.97, 1.0),
        (0.97, 1.03, 1.0),
        (1.0, 1.03, 0.97),
    ],
)
@pytest.mark.parametrize("target", ["lower", "bite"])
def test_a307f_trace_preserving_anisotropic_scale_3axis_fails_closed(
    scale_vec: tuple[float, float, float],
    target: str,
) -> None:
    """A3-07F: Trace-preserving 3-axis anisotropic scale fails closed on estimated_scale_* under strict & loose gates."""
    p = PB.make_clean_bite_phantom(occlusal_gap_mm=0.25, seed=0)
    sv = np.array([scale_vec], dtype=np.float64)
    lv = p["lower_ios_vertices"] * sv if target == "lower" else p["lower_ios_vertices"]
    bv = p["bite_ios_vertices"] * sv if target == "bite" else p["bite_ios_vertices"]

    for cfg_tag, cfg in (("synth", _SYNTH_CFG), ("loose_res", _LOOSE_RESIDUAL_CFG)):
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            lv,
            p["lower_ios_faces"],
            bv,
            p["bite_ios_faces"],
            config=cfg,
        )
        assert_rigid(res.T_lower_to_cbct, name=f"aniso3_{target}_{cfg_tag}_T_lower")
        assert_rigid(res.T_bite_to_cbct, name=f"aniso3_{target}_{cfg_tag}_T_bite")
        assert res.passed is False, f"aniso3 {scale_vec} on {target} ({cfg_tag}) falsely passed!"
        if target == "lower":
            assert "estimated_scale_lower" in res.reasons
            assert res.estimated_scale_lower is None or res.estimated_scale_lower == pytest.approx(0.97, abs=1e-3)
        else:
            assert "estimated_scale_upper" in res.reasons
            assert "estimated_scale_lower" in res.reasons


def test_a307f_noisy_and_permuted_trace_preserving_anisotropic_scale_fails_closed() -> None:
    """A3-07F: Noisy + vertex/face-permuted (1.03, 0.97, 1.0) distortion MUST still fail closed deterministically."""
    rng = np.random.default_rng(307_2026)
    p = PB.make_noisy_bite_phantom(bite_noise_sd_mm=0.10, arch_noise_sd_mm=0.02, seed=3)
    sv = np.array([[1.03, 0.97, 1.0]], dtype=np.float64)

    uv, uf = _permute_mesh(p["upper_cbct_vertices"], p["upper_cbct_faces"], rng)
    lv, lf = _permute_mesh(p["lower_ios_vertices"] * sv, p["lower_ios_faces"], rng)
    bv, bf = _permute_mesh(p["bite_ios_vertices"], p["bite_ios_faces"], rng)

    res = align_bite(uv, uf, lv, lf, bv, bf, config=_NOISY_CFG)
    assert_rigid(res.T_lower_to_cbct, name="noisy_perm_aniso_T_lower")
    assert_rigid(res.T_bite_to_cbct, name="noisy_perm_aniso_T_bite")
    assert res.passed is False
    assert "estimated_scale_lower" in res.reasons


def _apply_linear_around_centroid(
    vertices: np.ndarray,
    mat_3x3: np.ndarray,
) -> np.ndarray:
    c = np.mean(vertices, axis=0, keepdims=True)
    return (vertices - c) @ mat_3x3.T + c


@pytest.mark.parametrize(
    ("case_id", "crop_mode", "noise_sd", "seed", "target", "mode"),
    [
        ("repro_a_unilat_n15_aniso_lower", "unilateral", 0.15, 7, "lower", "diag_103_1_097"),
        ("repro_b_unilat_n10_z104_lower", "unilateral", 0.10, 8, "lower", "diag_1_1_104"),
        ("repro_c_bilat_n15_lps_z108_lower", "bilateral", 0.15, 7, "lower", "lps_z108"),
        ("repro_d1_bilat_n15_yz_shear_upper", "bilateral", 0.15, 7, "upper", "yz_shear_006"),
        ("repro_d2_bilat_n15_lps_xz_shear_lower", "bilateral", 0.15, 7, "lower", "lps_xz_shear_006"),
        ("extra_unilat_n15_z104_lower", "unilateral", 0.15, 7, "lower", "diag_1_1_104"),
        ("extra_unilat_n10_z105_upper", "unilateral", 0.10, 7, "upper", "lps_z105"),
        ("extra_bilat_n15_z108_upper", "bilateral", 0.15, 7, "upper", "lps_z108"),
    ],
)
def test_a307fr_noisy_anisotropic_z_stretch_and_shear_fail_closed(
    case_id: str,
    crop_mode: str,
    noise_sd: float,
    seed: int,
    target: str,
    mode: str,
) -> None:
    """A3-07FR: Noisy anisotropic stretch, out-of-plane Z-stretch, and 6% shear MUST fail closed."""
    p = PB.make_bite_phantom(
        bite_crop_mode=crop_mode,
        bite_noise_sd_mm=noise_sd,
        arch_noise_sd_mm=0.02,
        occlusal_gap_mm=0.25,
        seed=seed,
    )
    uv = p["upper_cbct_vertices"].copy()
    lv = p["lower_ios_vertices"].copy()
    bv = p["bite_ios_vertices"].copy()
    r_l = p["gt_T_lower_to_cbct"][:3, :3]

    if mode == "diag_103_1_097":
        lv = lv * np.array([[1.03, 1.0, 0.97]], dtype=np.float64)
    elif mode == "diag_1_1_104":
        lv = lv * np.array([[1.0, 1.0, 1.04]], dtype=np.float64)
    elif mode == "lps_z108":
        m_lps = np.diag([1.0, 1.0, 1.08])
        if target == "lower":
            lv = _apply_linear_around_centroid(lv, r_l.T @ m_lps @ r_l)
        else:
            uv = _apply_linear_around_centroid(uv, m_lps)
    elif mode == "lps_z105":
        uv = _apply_linear_around_centroid(uv, np.diag([1.0, 1.0, 1.05]))
    elif mode == "yz_shear_006":
        m_yz = np.eye(3, dtype=np.float64)
        m_yz[1, 2] = 0.06
        uv = _apply_linear_around_centroid(uv, m_yz)
    elif mode == "lps_xz_shear_006":
        m_xz = np.eye(3, dtype=np.float64)
        m_xz[0, 2] = 0.06
        lv = _apply_linear_around_centroid(lv, r_l.T @ m_xz @ r_l)

    cfg = _UNILATERAL_CFG if crop_mode == "unilateral" else _NOISY_CFG
    res = align_bite(
        uv,
        p["upper_cbct_faces"],
        lv,
        p["lower_ios_faces"],
        bv,
        p["bite_ios_faces"],
        config=cfg,
    )
    assert_rigid(res.T_lower_to_cbct, name=f"{case_id}_T_lower")
    assert_rigid(res.T_bite_to_cbct, name=f"{case_id}_T_bite")
    assert res.passed is False, f"{case_id}: FALSE PASS (s_u={res.estimated_scale_upper}, s_l={res.estimated_scale_lower})"
    expected_gate = "estimated_scale_upper" if target == "upper" else "estimated_scale_lower"
    assert expected_gate in res.reasons


def test_a307fr_affine_p2pl_step_non_finite_fails_closed() -> None:
    """A3-07FR: Direct NaN/Inf inputs to _affine_p2pl_step return None instead of raising LinAlgError."""
    n_pts = 40
    eye3 = np.eye(3, dtype=np.float64)
    zeros3 = np.zeros(3, dtype=np.float64)
    nrm_ok = np.tile(np.array([1.0, 0.0, 0.0], dtype=np.float64), (n_pts, 1))
    q_ok = np.zeros((n_pts, 3), dtype=np.float64)
    d_ok = np.zeros(n_pts, dtype=np.float64)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        p_bad = np.ones((n_pts, 3), dtype=np.float64)
        p_bad[0, 0] = bad_val
        assert bite_mod._affine_p2pl_step(zeros3, eye3, zeros3, q_ok, nrm_ok, d_ok, p_bad, nrm_ok) is None

        q_bad = np.zeros((n_pts, 3), dtype=np.float64)
        q_bad[1, 2] = bad_val
        p_ok = np.ones((n_pts, 3), dtype=np.float64)
        assert bite_mod._affine_p2pl_step(zeros3, eye3, zeros3, q_bad, nrm_ok, d_ok, p_ok, nrm_ok) is None


def test_a307fr_noisy_unilateral_rigid_sweep_zero_false_rejections() -> None:
    """A3-07FR: Rigid noisy unilateral scans (sigma=0.15 mm) MUST pass with 0 false scale rejections."""
    for seed in (0, 1, 2, 4, 6, 7, 8, 11, 16, 23):
        p = PB.make_bite_phantom(
            bite_crop_mode="unilateral",
            bite_noise_sd_mm=0.15,
            arch_noise_sd_mm=0.02,
            occlusal_gap_mm=0.25,
            seed=seed,
        )
        res = align_bite(
            p["upper_cbct_vertices"],
            p["upper_cbct_faces"],
            p["lower_ios_vertices"],
            p["lower_ios_faces"],
            p["bite_ios_vertices"],
            p["bite_ios_faces"],
            config=_UNILATERAL_CFG,
        )
        assert_rigid(res.T_lower_to_cbct, name=f"uni15_{seed}_T_lower")
        assert_rigid(res.T_bite_to_cbct, name=f"uni15_{seed}_T_bite")
        assert res.passed is True, (
            f"unilateral rigid seed={seed} falsely rejected: reasons={res.reasons}, "
            f"s_u={res.estimated_scale_upper}, s_l={res.estimated_scale_lower}"
        )
        assert res.reasons == ()
        assert res.occlusal_clearance_mm is not None
        assert res.occlusal_clearance_mm == pytest.approx(0.25, abs=0.20)


