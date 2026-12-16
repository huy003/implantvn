"""V2-62: Regression tests for exposed-crown auto-registration band & reg_auto P2/P3 cleanups.

All geometry is 100% synthetic (CBCT_LPS, mm; RESEARCH ONLY, zero PHI).
"""
from __future__ import annotations

import ast
from collections import UserList, deque
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SLICER_PKG = REPO_ROOT / "slicer" / "ImplantVN"
if str(SLICER_PKG) not in sys.path:
    sys.path.insert(0, str(SLICER_PKG))

from ImplantVNLib.logic import reg_step as step  # noqa: E402
from ivn import guide_pipeline as gp, reg, reg_auto  # noqa: E402
from ivn.geom.grid import LabelMap  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic 14-tooth arch with exposed crowns + roots submerged in alveolar bone
# ---------------------------------------------------------------------------

def _make_crown_dome_mesh(cx: float, cy: float, rx: float, ry: float, z_neck: float, z_tip: float, *, lower: bool):
    """Smooth open-neck clinical crown dome mesh (outward normals, zero root faces)."""
    n_rings = 7
    n_az = 16
    verts = []
    for ir in range(n_rings):
        # t=0 at cervical neck, t=1 near occlusal apex
        t = ir / float(n_rings)
        scale = math.sqrt(max(1.0 - (0.85 * t) ** 2, 0.04))
        z = z_neck + t * (z_tip - z_neck)
        for ia in range(n_az):
            ang = 2.0 * math.pi * ia / float(n_az)
            verts.append([cx + rx * scale * math.cos(ang), cy + ry * scale * math.sin(ang), z])
    apex_idx = len(verts)
    verts.append([cx, cy, z_tip])
    faces = []
    for ir in range(n_rings - 1):
        for ia in range(n_az):
            ia2 = (ia + 1) % n_az
            a = ir * n_az + ia
            b = ir * n_az + ia2
            c = (ir + 1) * n_az + ia2
            d = (ir + 1) * n_az + ia
            if lower:
                faces.extend([[a, b, c], [a, c, d]])
            else:
                faces.extend([[a, c, b], [a, d, c]])
    top_ring = (n_rings - 1) * n_az
    for ia in range(n_az):
        ia2 = (ia + 1) % n_az
        a = top_ring + ia
        b = top_ring + ia2
        if lower:
            faces.append([a, b, apex_idx])
        else:
            faces.append([a, apex_idx, b])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _build_synthetic_jaw_with_roots_and_bone(*, pathway: str = "mandible", sp: float = 0.5):
    """Build a 14-tooth horseshoe CBCT voxel phantom (crowns exposed, roots deep in bone) + crown-only IOS mesh.

    Asymmetry in arch width & crown heights breaks mirror/rotational ambiguity just like a real dentition.
    """
    lower = pathway == "mandible"
    z_sign = 1.0 if lower else -1.0
    xs = np.arange(-34.0, 34.0 + 1e-9, sp)
    ys = np.arange(-34.0, 24.0 + 1e-9, sp)
    zs = np.arange(-16.0, 10.0 + 1e-9, sp) if lower else np.arange(-10.0, 16.0 + 1e-9, sp)

    zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
    teeth_mask = np.zeros(zz.shape, dtype=bool)
    bone_arch = np.zeros(zz.shape, dtype=bool)

    crown_v_parts = []
    crown_f_parts = []
    per_tooth_face_ranges = []
    per_tooth_vert_ranges = []
    v_off = 0
    f_off = 0

    for k in range(14):
        th = -1.85 + k * (3.70 / 13.0)
        rx_arch = 24.5 + (1.6 if k >= 7 else 0.0)
        ry_arch = 22.0 + 0.28 * k
        cx = rx_arch * math.sin(th)
        cy = -ry_arch * math.cos(th)
        hx = 3.1 + 0.22 * (k % 3)
        hy = 2.9 + 0.18 * ((k + 1) % 3)
        crown_h = 5.6 + 0.16 * k
        root_d = 12.8  # roots ~70% of total tooth area -> unfiltered crown coverage ~0.31 < 0.50!

        dx_n = (xx - cx) / hx
        dy_n = (yy - cy) / hy
        r2_xy = dx_n * dx_n + dy_n * dy_n

        if lower:
            in_crown = (zz >= 0.0) & (zz <= crown_h) & (
                r2_xy + (0.85 * np.clip(zz, 0.0, crown_h) / crown_h) ** 2 <= 1.0
            )
            root_taper = np.clip(1.0 + 0.25 * (zz / root_d), 0.55, 1.0)
            in_root = (zz >= -root_d) & (zz < 0.0) & (r2_xy <= root_taper * root_taper)
            z_bone_lo, z_bone_hi = -root_d - 1.5, 0.0
            vb, fb = _make_crown_dome_mesh(cx, cy, hx, hy, 0.4, crown_h, lower=True)
        else:
            in_crown = (zz <= 0.0) & (zz >= -crown_h) & (
                r2_xy + (0.85 * np.clip(-zz, 0.0, crown_h) / crown_h) ** 2 <= 1.0
            )
            root_taper = np.clip(1.0 - 0.25 * (zz / root_d), 0.55, 1.0)
            in_root = (zz <= root_d) & (zz > 0.0) & (r2_xy <= root_taper * root_taper)
            z_bone_lo, z_bone_hi = 0.0, root_d + 1.5
            vb, fb = _make_crown_dome_mesh(cx, cy, hx, hy, -0.4, -crown_h, lower=False)

        teeth_mask |= in_crown | in_root
        in_xy_bone = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (max(hx, hy) + 3.0) ** 2
        in_z_bone = (zz >= z_bone_lo) & (zz <= z_bone_hi)
        bone_arch |= in_xy_bone & in_z_bone

        v_start = v_off
        f_start = f_off
        crown_v_parts.append(vb)
        crown_f_parts.append(fb + v_off)
        v_off += len(vb)
        f_off += len(fb)
        per_tooth_vert_ranges.append((v_start, v_off))
        per_tooth_face_ranges.append((f_start, f_off))

    # DentalSegmentator classes are disjoint: bone socket surrounds roots without overlapping tooth voxels.
    bone_mask = bone_arch & ~teeth_mask
    assert not (teeth_mask & bone_mask).any()

    affine = np.diag([sp, sp, sp, 1.0])
    affine[:3, 3] = [float(xs[0]), float(ys[0]), float(zs[0])]

    ios_cbct_v = np.vstack(crown_v_parts)
    ios_f = np.vstack(crown_f_parts)
    return {
        "pathway": pathway,
        "jaw": "lower" if lower else "upper",
        "z_sign": z_sign,
        "teeth_mask": teeth_mask,
        "bone_mask": bone_mask,
        "affine": affine,
        "ios_cbct_v": ios_cbct_v,
        "ios_f": ios_f,
        "vert_ranges": per_tooth_vert_ranges,
        "face_ranges": per_tooth_face_ranges,
    }


@pytest.fixture(scope="module")
def preset():
    base = step.load_registration_preset()
    fast_cfg = dict(
        base.auto["config"],
        use_bsr_triplet=False,
        check_mirror=False,
        yaw_step_deg=10.0,
        n_stage_b=20,
        n_stage_c=3,
        coarse_ios_points=500,
        coarse_target_points=4000,
        final_ios_points=1600,
    )
    return step.RegistrationPreset(**{**base.__dict__, "auto": {**base.auto, "config": fast_cfg}})


@pytest.fixture(scope="module")
def mandible_phantom():
    return _build_synthetic_jaw_with_roots_and_bone(pathway="mandible", sp=0.5)


@pytest.fixture(scope="module")
def maxilla_phantom():
    return _build_synthetic_jaw_with_roots_and_bone(pathway="maxilla", sp=0.5)


def _make_bundle(ph: dict, truth_ios_to_cbct: np.ndarray, *, include_bone: bool = True, bone_override=None):
    inv = np.linalg.inv(truth_ios_to_cbct)
    ios_v = ph["ios_cbct_v"] @ inv[:3, :3].T + inv[:3, 3]
    mesh_name = "Mandibular_Jaw_Scan" if ph["pathway"] == "mandible" else "Maxillary_Jaw_Scan"
    mesh = SimpleNamespace(name=mesh_name, vertices_lps=ios_v, faces=ph["ios_f"])
    teeth_key = "lower_teeth" if ph["pathway"] == "mandible" else "upper_teeth"
    bone_key = "mandible" if ph["pathway"] == "mandible" else "maxilla_skull"
    masks = {teeth_key: ph["teeth_mask"]}
    if include_bone:
        masks[bone_key] = ph["bone_mask"] if bone_override is None else bone_override
    return SimpleNamespace(
        pathway=ph["pathway"],
        masks=masks,
        volume_affine_lps=ph["affine"].copy(),
        meshes=[mesh],
    )


def _subset_ios_mesh(ph: dict, tooth_indices: list[int], truth_ios_to_cbct: np.ndarray):
    inv = np.linalg.inv(truth_ios_to_cbct)
    v_parts = []
    f_parts = []
    v_off = 0
    for idx in tooth_indices:
        v0, v1 = ph["vert_ranges"][idx]
        f0, f1 = ph["face_ranges"][idx]
        vb = ph["ios_cbct_v"][v0:v1]
        fb = ph["ios_f"][f0:f1] - v0
        v_parts.append(vb)
        f_parts.append(fb + v_off)
        v_off += len(vb)
    v_sub = np.vstack(v_parts) @ inv[:3, :3].T + inv[:3, 3]
    f_sub = np.vstack(f_parts)
    return v_sub, f_sub


# ===========================================================================
# 1. Exposed-crown band restores 1-Click auto-reg & strict SE(3) invariance
# ===========================================================================

@pytest.mark.parametrize("jaw_kind", ["mandible", "maxilla"])
def test_exposed_crown_band_restores_estimated_pose_and_preserves_occlusal_default(
    jaw_kind, mandible_phantom, maxilla_phantom, preset
):
    ph = mandible_phantom if jaw_kind == "mandible" else maxilla_phantom
    truth = np.eye(4)
    truth[:3, :3] = Rotation.from_euler("xyz", [75.0, -25.0, 110.0], degrees=True).as_matrix()
    truth[:3, 3] = [18.0, -24.0, 31.0]

    # (a) Without bone mask, full teeth+roots has ~68% submerged root area -> coverage < 0.50 -> UNKNOWN.
    bundle_no_bone = _make_bundle(ph, truth, include_bone=False)
    prop_no_bone = step.propose_auto_registration(bundle_no_bone, 0, preset)
    assert prop_no_bone.status == reg_auto.STATUS_UNKNOWN
    assert prop_no_bone.transform_ios_to_cbct is None
    assert prop_no_bone.metrics["target_coverage"] < 0.45

    # (b) With alveolar bone mask:
    #     - Default teeth_target_from_bundle(bundle, preset) MUST preserve full teeth+roots (>= 18 mm height)
    #       so guide_pipeline.occlusal_axis never regresses!
    bundle = _make_bundle(ph, truth, include_bone=True)
    pts_default, nrm_default, info_default = step.teeth_target_from_bundle(bundle, preset)
    assert not info_default.get("exposed_crown_filtered", False)
    assert float(np.ptp(pts_default[:, 2])) >= 17.5
    up = gp.occlusal_axis(pts_default, ph["jaw"])
    expected_up = np.array([0.0, 0.0, 1.0 if jaw_kind == "mandible" else -1.0])
    assert float(np.dot(up, expected_up)) >= math.cos(math.radians(5.0))

    #     - propose_auto_registration filters submerged roots -> ESTIMATED with target_coverage >= 0.50!
    prop = step.propose_auto_registration(bundle, 0, preset)
    assert prop.review_status == "draft_ai"
    assert prop.status == reg_auto.STATUS_ESTIMATED, prop.reasons
    assert prop.transform_ios_to_cbct is not None
    assert prop.metrics["target_surface"]["exposed_crown_filtered"] is True
    for cov_key in ("target_coverage", "spatial_target_coverage", "area_target_coverage", "effective_target_coverage"):
        assert prop.metrics[cov_key] >= 0.50, (cov_key, prop.metrics[cov_key])

    pose = prop.transform_ios_to_cbct
    ios_v = bundle.meshes[0].vertices_lps
    err = np.linalg.norm((ios_v @ pose[:3, :3].T + pose[:3, 3]) - (ios_v @ truth[:3, :3].T + truth[:3, 3]), axis=1)
    assert float(np.sqrt(np.mean(err ** 2))) < 0.45


def test_exposed_crown_band_strict_se3_invariance_at_1000mm(mandible_phantom, preset):
    """Filtering submerged roots must have zero hard-coded Z assumption and be 100% SE(3)-invariant at ||t||=1000mm."""
    truth0 = np.eye(4)
    truth0[:3, :3] = Rotation.from_euler("xz", [85.0, -40.0], degrees=True).as_matrix()
    truth0[:3, 3] = [-10.0, 15.0, -12.0]
    bundle0 = _make_bundle(mandible_phantom, truth0, include_bone=True)
    pts0, nrm0, info0 = step.teeth_target_from_bundle(bundle0, preset, exposed_crowns_only=True)
    assert info0["exposed_crown_filtered"] is True

    # Apply upside-down oblique rotation (>130 deg tilt, Z inverted!) + 1000 mm translation to CBCT world frame!
    r_se3 = Rotation.from_euler("xyz", [137.0, -48.0, 63.0], degrees=True).as_matrix()
    t_se3 = np.array([600.0, -500.0, 624.5], dtype=np.float64)
    assert math.isclose(float(np.linalg.norm(t_se3)), 1000.0, abs_tol=0.1)
    t_world = np.eye(4)
    t_world[:3, :3] = r_se3
    t_world[:3, 3] = t_se3

    bundle_se3 = SimpleNamespace(
        pathway=bundle0.pathway,
        masks=bundle0.masks,
        volume_affine_lps=t_world @ bundle0.volume_affine_lps,
        meshes=bundle0.meshes,
    )
    pts1, nrm1, info1 = step.teeth_target_from_bundle(bundle_se3, preset, exposed_crowns_only=True)
    assert info1["exposed_crown_filtered"] is True
    assert len(pts1) == len(pts0)
    np.testing.assert_allclose(pts1, pts0 @ r_se3.T + t_se3, atol=1e-10, rtol=0.0)
    np.testing.assert_allclose(nrm1, nrm0 @ r_se3.T, atol=1e-10, rtol=0.0)

    prop_se3 = step.propose_auto_registration(bundle_se3, 0, preset)
    assert prop_se3.status == reg_auto.STATUS_ESTIMATED, prop_se3.reasons
    truth_se3 = t_world @ truth0
    ios_v = bundle_se3.meshes[0].vertices_lps
    pose = prop_se3.transform_ios_to_cbct
    err = np.linalg.norm(
        (ios_v @ pose[:3, :3].T + pose[:3, 3]) - (ios_v @ truth_se3[:3, :3].T + truth_se3[:3, 3]),
        axis=1,
    )
    assert float(np.sqrt(np.mean(err ** 2))) < 0.45


# ===========================================================================
# 2. V2-57 R-1 preservation: 4/14 partial IOS fragment MUST remain UNKNOWN
# ===========================================================================

@pytest.mark.parametrize("subset", [[0, 1, 2, 3], [0, 4, 9, 13]])
def test_partial_4_of_14_fragment_still_rejected_unknown(subset, mandible_phantom, preset):
    """Exposed-crown filtering keeps 100% of the 14-crown arch perimeter, so 4/14 (~28.6%) stays < 0.50 -> UNKNOWN."""
    truth = np.eye(4)
    v_frag, f_frag = _subset_ios_mesh(mandible_phantom, subset, truth)
    bundle = _make_bundle(mandible_phantom, truth, include_bone=True)
    bundle.meshes = [SimpleNamespace(name="Mandibular_Fragment", vertices_lps=v_frag, faces=f_frag)]

    prop = step.propose_auto_registration(bundle, 0, preset)
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None
    assert prop.metrics["target_surface"]["exposed_crown_filtered"] is True
    assert prop.metrics["target_coverage"] < 0.36
    assert prop.metrics["area_target_coverage"] < 0.36
    assert any("coverage" in r for r in prop.reasons), prop.reasons


def test_corrupted_bone_mask_truncating_arch_perimeter_falls_back_to_full_teeth(mandible_phantom, preset):
    """Adversarial guard: if bone_mask covers 10 of 14 crowns, fallback to full surface so 4-tooth IOS stays UNKNOWN."""
    truth = np.eye(4)
    # Corrupt bone_mask so it swallows X > -12 mm (covering ~10 of the 14 crowns as well as roots).
    aff = mandible_phantom["affine"]
    shape = mandible_phantom["teeth_mask"].shape
    xs = aff[0, 3] + np.arange(shape[2]) * aff[0, 0]
    swallow = np.broadcast_to(xs[None, None, :] > -12.0, shape)
    bad_bone = (mandible_phantom["bone_mask"] | swallow) & ~np.zeros_like(swallow)

    pts, _, info = step.teeth_target_from_bundle(
        _make_bundle(mandible_phantom, truth, include_bone=True, bone_override=bad_bone),
        preset,
        exposed_crowns_only=True,
    )
    pts_full, _, _ = step.teeth_target_from_bundle(
        _make_bundle(mandible_phantom, truth, include_bone=False),
        preset,
    )
    assert info["exposed_crown_filtered"] is False
    assert info["exposed_crown_reason"] in ("arch_perimeter_truncated", "insufficient_exposed_points")
    assert len(pts) == len(pts_full)

    v_frag, f_frag = _subset_ios_mesh(mandible_phantom, [0, 1, 2, 3], truth)
    bundle_adv = _make_bundle(mandible_phantom, truth, include_bone=True, bone_override=bad_bone)
    bundle_adv.meshes = [SimpleNamespace(name="Mandibular_Fragment", vertices_lps=v_frag, faces=f_frag)]
    prop = step.propose_auto_registration(bundle_adv, 0, preset)
    assert prop.status == reg_auto.STATUS_UNKNOWN
    assert prop.transform_ios_to_cbct is None


# ===========================================================================
# 3. Safe fallbacks when bone_mask is absent, empty, or buries almost all points
# ===========================================================================

def test_safe_fallbacks_when_bone_mask_missing_empty_or_all_buried(mandible_phantom, preset):
    truth = np.eye(4)
    pts_full, nrm_full, _ = step.teeth_target_from_bundle(
        _make_bundle(mandible_phantom, truth, include_bone=False), preset, exposed_crowns_only=True
    )
    # Empty bone mask -> graceful fallback to full surface
    empty_bone = np.zeros_like(mandible_phantom["bone_mask"])
    pts_emp, nrm_emp, info_emp = step.teeth_target_from_bundle(
        _make_bundle(mandible_phantom, truth, include_bone=True, bone_override=empty_bone),
        preset,
        exposed_crowns_only=True,
    )
    assert info_emp["exposed_crown_filtered"] is False
    assert info_emp["exposed_crown_reason"] == "empty_bone_mask"
    np.testing.assert_array_equal(pts_emp, pts_full)
    np.testing.assert_array_equal(nrm_emp, nrm_full)

    # Fully buried teeth (< min_pts exposed) -> graceful fallback without crashing
    all_bone = np.ones_like(mandible_phantom["bone_mask"])
    pts_bur, _, info_bur = step.teeth_target_from_bundle(
        _make_bundle(mandible_phantom, truth, include_bone=True, bone_override=all_bone),
        preset,
        exposed_crowns_only=True,
    )
    assert info_bur["exposed_crown_filtered"] is False
    assert info_bur["exposed_crown_reason"] == "insufficient_exposed_points"
    np.testing.assert_array_equal(pts_bur, pts_full)

    # LabelMap with mismatched affine must still fail closed with RegistrationError
    bad_aff = mandible_phantom["affine"].copy()
    bad_aff[0, 3] += 5.0
    bad_lm = LabelMap(empty_bone, bad_aff)
    with pytest.raises(reg.RegistrationError):
        step.teeth_target_from_bundle(
            _make_bundle(mandible_phantom, truth, include_bone=True, bone_override=bad_lm),
            preset,
            exposed_crowns_only=True,
        )

    # Direct validation errors in reg_auto.teeth_surface_from_mask
    t_mask = mandible_phantom["teeth_mask"]
    aff = mandible_phantom["affine"]
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.teeth_surface_from_mask(
            t_mask, aff, bone_mask=empty_bone, bone_clearance_mm=None, **preset.auto["surface"]
        )
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.teeth_surface_from_mask(
            t_mask, aff, bone_mask=empty_bone.astype(np.int8), bone_clearance_mm=1.0, **preset.auto["surface"]
        )
    with pytest.raises(reg_auto.AutoRegError):
        reg_auto.teeth_surface_from_mask(
            t_mask, aff, bone_mask=empty_bone, bone_clearance_mm=True, **preset.auto["surface"]
        )


# ===========================================================================
# 4. AST check: no duplicate _orient_axis_invariant + P2/P3 _contains_bool tests
# ===========================================================================

def test_reg_auto_has_no_duplicate_orient_axis_invariant_definition():
    src = (REPO_ROOT / "ivn" / "reg_auto.py").read_text(encoding="utf-8")
    tree = ast.parse(src, filename="ivn/reg_auto.py")
    top_defs = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
    assert top_defs.count("_orient_axis_invariant") == 1
    assert len(top_defs) == len(set(top_defs)), f"Duplicate top-level definitions in reg_auto.py: {top_defs}"

    rng = np.random.default_rng(62)
    q = rng.exponential(scale=2.0, size=(200, 3))
    q -= q.mean(axis=0)
    r2 = np.sum(q * q, axis=1)
    ax = np.array([0.6, -0.8, 0.0])
    np.testing.assert_allclose(
        reg_auto._orient_axis_invariant(q, ax, r2),
        reg_auto._orient_axis_invariant(q, -ax, r2),
        atol=1e-12,
    )


def test_contains_bool_and_single_pass_generator_preservation():
    # Scalar bool / np.bool_
    assert reg_auto._contains_bool(True) is True
    assert reg_auto._contains_bool(False) is True
    assert reg_auto._contains_bool(np.bool_(True)) is True
    assert reg_auto._contains_bool(np.bool_(False)) is True
    assert reg_auto._contains_bool(1) is False
    assert reg_auto._contains_bool(0.0) is False
    assert reg_auto._contains_bool("True") is False
    assert reg_auto._contains_bool(b"False") is False

    # list, tuple, UserList, deque, ndarray, generator
    assert reg_auto._contains_bool([1.0, 2.0, 3.0]) is False
    assert reg_auto._contains_bool((1.0, 2.0, 3.0)) is False
    assert reg_auto._contains_bool([1.0, (2.0, False)]) is True
    assert reg_auto._contains_bool((1.0, [2.0, np.bool_(True)])) is True
    assert reg_auto._contains_bool(UserList([1.0, deque([2.0, True])])) is True
    assert reg_auto._contains_bool((x for x in [1.0, 2.0, 3.0])) is False
    assert reg_auto._contains_bool((x for x in [1.0, True, 3.0])) is True
    assert reg_auto._contains_bool((x for x in [1.0, np.bool_(False), 3.0])) is True
    assert reg_auto._contains_bool({0: 1.0, 1: True}) is True

    # Single-pass generators passed to _pts_nrm (which checks _contains_bool AND then builds ndarray!)
    # must NOT be destructively exhausted when clean, and MUST still reject embedded bools!
    rng = np.random.default_rng(262)
    pts_arr = rng.normal(size=(120, 3))
    nrm_arr = np.tile([0.0, 0.0, 1.0], (120, 1))

    pts_gen = (row.tolist() for row in pts_arr)
    nrm_gen = ((float(v) for v in row) for row in nrm_arr)
    p_out, n_out, ok_out = reg_auto._pts_nrm(pts_gen, nrm_gen, "target")
    np.testing.assert_allclose(p_out, pts_arr, atol=1e-12)
    np.testing.assert_allclose(n_out, nrm_arr, atol=1e-12)
    assert bool(ok_out.all()) is True

    # Single-pass generator containing bool / np.bool_ at end must still raise AutoRegError fail-closed
    for bad_val in (True, False, np.bool_(True), np.bool_(False)):
        rows = pts_arr.tolist()
        rows[-1] = [1.0, bad_val, 3.0]
        bad_gen = ((v for v in row) for row in rows)
        with pytest.raises(reg_auto.AutoRegError):
            reg_auto._pts_nrm(bad_gen, (r.tolist() for r in nrm_arr), "target")
